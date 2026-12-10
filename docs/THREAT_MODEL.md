# Threat model

Round 19 security review of the SAI Platform (SaaS and single-customer installs). What the platform protects, who
it protects it from, where the trust boundaries are, the threats at each boundary (STRIDE: **S**poofing,
**T**ampering, **R**epudiation, **I**nformation disclosure, **D**enial of service, **E**levation of privilege), the
mitigations with code pointers, and the risks that remain. Keep it current when a boundary or an entry point is added:
`tests/test_round19_security.py` fails for every new route until it is classified (see "Route authorisation").
Round 20 closed five residual risks of round 19 (idle sessions, API tokens after a password change, expiring
agent / VPC-worker tokens, atomic rate limits, unproven SSO domains): `tests/test_round20_security.py`.

## Assets

| Asset | Where | Why it matters |
| --- | --- | --- |
| Customer data: datasets, recordings, connector imports | `DATA_DIR/datasets`, `recordings/`, object store, `datasets` table | confidential sensor data of a customer |
| Trained models and compiled C packages | `DATA_DIR/jobs/<id>/`, object store | the product; downloads gated by manager approval and plan |
| The SAI compiler | its own repository (`SAI_REPO`), run in place by `bin/sai` | SAI's IP: never copied into the platform, image or packages |
| Credentials | sessions, API tokens (`sai_pat_`), lab-agent tokens (`sai_agent_`), VPC-worker tokens, SCIM tokens (`sai_scim_`), capture tokens, MFA challenges | each authenticates a principal |
| Secrets at rest | connector secrets, OIDC client secrets, TOTP secrets (Fernet, `secret.key` / `SAI_PLATFORM_SECRET_KEY`); package signing key (Ed25519) | decrypt customer clouds / forge packages |
| Identity configuration | SSO / SAML / SCIM / IP allowlist / 2FA policy per organisation | controls who can sign in as whom |
| Audit log and usage | `audit`, `usage` tables | non-repudiation, billing |
| Availability | API processes, job workers, board farm, database | paid service |

## Actors

- **Anonymous internet client** — reaches the sign-in routes, probes and the static SPA.
- **Customer user** (engineer / researcher / manager / admin of one organisation) — honest, curious or malicious
  towards *other* organisations; may hold a personal API token for CI.
- **Customer identity provider** (OIDC / SAML IdP, SCIM client) — trusted for its own organisation only.
- **Lab agent** (SAI or a board partner's lab PC) — trusted to run boards; not trusted with customer data beyond the
  runs it is given.
- **Customer VPC worker** — runs inside a customer's network with that customer's secrets; trusted for its own
  organisation only.
- **SAI staff** — platform admins (admins of `org_sai`) and SAI researchers.
- **Infrastructure operator** — shell on the API / worker machines, database, object store.

## Trust boundaries

```
 browser (SPA) ──HTTPS── reverse proxy / LB ──── API processes (FastAPI) ───── database (SQLite | PostgreSQL)
 CI (API token) ─┘          (TRUSTED_PROXIES)        │   │   │                    object store (S3)
 IdP (OIDC/SAML/SCIM) ──────────────────────────────┘   │   └── job workers ── SAI runner (bin/sai, SAI_REPO)
 lab agents (agent token) ──────────────────────────────┤                     MCU toolchains / QEMU
 VPC workers (worker token) ── customer network ────────┤
 capture devices (capture token) ───────────────────────┘     outbound: connector clouds, IdP discovery/metadata,
                                                                         HTTPS dataset URLs (SSRF-guarded)
```

## Threats and mitigations per boundary

### 1. Browser ↔ API

| STRIDE | Threat | Mitigation (code) |
| --- | --- | --- |
| S | password guessing, credential stuffing, password spraying | scrypt (`backend/auth.py` `hash_pw`), one scrypt also for unknown accounts (`_DUMMY_HASH`: no timing oracle); 10 failures per account+client per 15 min (`verify_password`, DB-backed); 50 failures per client across accounts (`ratelimit` rule `login_fail_ip`; **round 20**: the slot is reserved atomically before the password is checked and given back when it was right, so parallel guesses cannot pass it); 20 sign-in requests per client per minute (`login`); 429 + Retry-After; 2FA (TOTP, replay-safe steps, `backend/mfa.py`) and SSO policy |
| S | 2FA code guessing | challenge: 5 minutes, 5 tries (`mfa._redeem`); 10 wrong codes per user per 15 min (`mfa._throttle`); 30 second-step requests per client per minute (`mfa` rule) |
| S | session fixation | every sign-in mints a new random 256-bit id (`auth.new_session`) and never promotes an id the browser held; turning 2FA on and changing the password end the user's other sessions (`auth.end_other_sessions`) |
| S | session theft | cookie `HttpOnly`, `SameSite=Lax`, `Secure` on HTTPS (`api/accounts.py` `set_session_cookie`, `SAI_PLATFORM_COOKIE_SECURE`); only SHA-256 of the id stored; strict CSP against XSS (below) |
| S | an unattended signed-in browser | **round 20**: sessions end after `SAI_PLATFORM_SESSION_IDLE_MINUTES` (default 12 h) without activity, or less per organisation (Security & SSO policy, stricter only); 7 days after sign-in in any case (`auth.touch_session`). Activity is written at most every 5 minutes; the web app sends `X-SAI-Idle` (seconds since the user's last input) so its background polls do not keep an idle tab signed in, and on the 401 (`X-SAI-Session-Ended: idle`) returns to the sign-in form with the reason |
| S | a password known to someone else | **round 20**: changing it ends the other sessions and revokes the user's API tokens (opt-out per change); an admin's password reset (`POST /api/admin/users/{uid}/password`) and disabling a user end every session, API token and pending second step (`auth.cut_access`, also used by SCIM de-provisioning) |
| T | CSRF on cookie-authenticated state changes | SameSite=Lax; JSON bodies (a cross-site form cannot send `application/json`); `backend/httpsec.py` refuses unsafe methods without `Authorization` when `Sec-Fetch-Site` is cross-site/same-site or `Origin` is not the platform (SAML ACS exempt, protected by its RelayState cookie) |
| T | XSS | SPA escapes every interpolation (`esc` in `frontend/app.js`); CSP `script-src 'self'` with no inline script, no inline handlers, no `<style>` elements (`tests/test_round19_security.py::test_the_spa_has_nothing_inline_that_the_csp_would_block`); `object-src 'none'`, `base-uri 'none'`, `form-action 'self'` |
| T | clickjacking | `frame-ancestors 'none'`, `X-Frame-Options: DENY` |
| I | cross-organisation access (IDOR) | every object route loads the object and checks `auth.can_see` (`web._own`, `web._job`, `_ds`, `_rec`, `_con`, `_own_arch`, …); lists filter by `auth.scope`; **tested for every route** (below) |
| I | leaking server paths / stack traces | `_strip_paths`; 500s carry a reference id only (`api/static.py` `_unhandled`); `Cache-Control: no-store` on API answers; `Referrer-Policy: no-referrer` |
| I | API surface discovery | OpenAPI schema, `/docs`, `/redoc` off unless `SAI_PLATFORM_API_DOCS=1` |
| E | role bypass | `auth.require(perm)` per route, `PERMS` table; platform-only permissions need `org_sai`; roles are read from the database on every request (a demotion applies at once) |
| D | request floods, huge bodies | rate limits on the abuse-prone routes (`backend/ratelimit.py`; **round 20**: check and count are one transaction under a per-key lock, so concurrent processes cannot overshoot); body limits before parsing (`httpsec`: 32 MB for JSON/forms, `SAI_PLATFORM_MAX_UPLOAD` for multipart, streamed counting for chunked bodies); uploads streamed to disk in 1 MB chunks |
| R | denial of an action | audit log for sign-ins (ok / failed / throttled), credential changes, admin actions, downloads, every state change made with an API token (`apitokens.authenticate`) |

### 2. CI / scripts (personal API tokens) ↔ API

| STRIDE | Threat | Mitigation |
| --- | --- | --- |
| S | stolen token | hashed at rest, shown once, expiry ≤ 365 days, revocable by the user and the org admin, last use and address recorded, IP allowlist applies (`backend/apitokens.py`) |
| E | token doing more than intended | scopes per path (`apitokens._RULES`), never more than the user's role, never credential/security/admin routes (`auth.session_only`); creation limited to 20 per user per hour (`credential`) |

### 3. Identity providers (OIDC, SAML, SCIM) ↔ API

| STRIDE | Threat | Mitigation |
| --- | --- | --- |
| S | forged ID token / assertion | OIDC: discovery + JWKS over HTTPS, signature, `iss`, `aud`, `exp`, nonce, PKCE, state bound to a browser cookie (`backend/sso.py`); SAML: XML-DSig with the configured certificate only, audience, recipient, `InResponseTo` single-use request bound to the RelayState cookie, assertion replay cache (`backend/saml.py`) |
| S | login CSRF through SSO | state / RelayState must match the browser's cookie |
| E | IdP of organisation A signs in a user of organisation B | `sso.provision`: allowed email domains, link by (issuer, subject), refuses a user of another organisation |
| S | organisation A claims organisation B's email domain so the sign-in page sends B's people to A's IdP, or its IdP creates accounts with B's addresses | **round 20**: a domain is used for discovery, just-in-time accounts and "require SSO" only once proven by a DNS TXT record `_sai-verify.<domain>` holding the organisation's own token (`backend/ssodomains.py`, lookup `backend/dnstxt.py`); one organisation per verified domain (unique index); unproven claims grant nothing and do not block the real owner; platform admins can verify by hand or move a domain (audit-logged in the customer's log). Domains enabled before round 20 keep working for `SAI_PLATFORM_SSO_LEGACY_DOMAIN_DAYS` (30); `SAI_PLATFORM_SSO_UNVERIFIED_DOMAINS=allow` restores round 19 (first enabled organisation owns the domain) for single-customer installs |
| S/E | SCIM token of A provisioning into B | tokens hashed and bound to one organisation (`scim.authenticate`); every SCIM object lookup is scoped to it (tested); 600 SCIM requests per client per minute (`scim`) |
| I | open redirect after sign-in | `next` only `/` or `/#…` (`sso._safe_next`, ACS / callback handlers) |

### 4. Lab agents ↔ API

| STRIDE | Threat | Mitigation |
| --- | --- | --- |
| S | fake agent | per-agent random tokens, hashed; the shared dev token only with `SAI_PLATFORM_ALLOW_DEV_AGENT_TOKEN=1` (compared with `hmac.compare_digest`); registration 30 per client per minute |
| S | a leaked agent / VPC-worker token used for ever | **round 20**: tokens expire (`SAI_PLATFORM_MACHINE_TOKEN_DAYS`, 90); rotation by an admin (Admin > Lab agents / VPC workers) or by the client itself with its current token keeps the old token for an overlap (`SAI_PLATFORM_MACHINE_TOKEN_OVERLAP_HOURS`, 168) and then ends it; answers carry `X-SAI-Token-Expires` and, 14 days before, `X-SAI-Token-Rotate: due` (clients with a token file rotate on their own, `backend/tokenkeeper.py`); the admin console flags tokens close to expiry; every rotation is audit-logged. A token rotated by someone else shows as `replaced` to the agent still using it |
| T/E | agent claims another agent's boards or runs | board ids belong to the first agent (`boards.register`); result and package routes check `board_agent(run) == agent` (tested) |
| T | wrong results | the server checks outputs bit-exactly against the expected vectors it never sends (`boards.agent_view`) |
| I | agent sees customer data | gets only the build and HIL vectors of the runs it is handed; partner labs run only allowed board kinds per plan |

### 5. Customer VPC workers ↔ API

| STRIDE | Threat | Mitigation |
| --- | --- | --- |
| S/E | worker of A reads or completes tasks of B | tasks bound to organisation and worker (`api/vpc_api._worker_task`, tested) |
| T | malicious results | results allow-listed and truncated (`vpc_complete`, `automl_bridge.site_report`); files size-limited and streamed; ingest through the normal parsers |
| D | compiler abuse through `/api/vpc/profile` | 120 per worker per minute (`vpc_profile`), at most 4 targets |
| I | customer secrets | stay in the worker's local secrets file; the platform sends connection config without secrets |

### 6. API ↔ job workers ↔ SAI runner

| STRIDE | Threat | Mitigation |
| --- | --- | --- |
| E | code execution from customer files | NPZ with `allow_pickle=False`; ONNX / TFLite parsed by onnx / the compiler, never executed; zip read in memory with size budgets (`data.from_wav_zip`), never extracted; no customer-supplied code or plugins |
| I | SAI compiler leaves the platform | only `bin/sai` runs it, from `SAI_REPO`; packages contain generated C and the runtime SAI emits, never compiler sources (`tests/test_sai_contract.py`) |
| D | runaway builds | queue with priorities and one-at-a-time guards (`web._busy`, `_one_start`), timeouts on compiler calls (`sai_engine`) |

### 7. API ↔ object store, database, disk

| STRIDE | Threat | Mitigation |
| --- | --- | --- |
| I | secrets readable from a database dump | sessions/tokens hashed; connector, OIDC and TOTP secrets Fernet-encrypted with a key outside the database (`SAI_PLATFORM_SECRET_KEY` or `secret.key`, 0600) |
| T | path traversal | job ids validated before file access (`automl._file`), downloads from a fixed name list, uploads stored under random names, backups restored with `tarfile` `filter="data"` |
| I | signing key theft | 0600 file or mounted secret (`commercial._key`); public key published at `/api/signing/public-key` |

### 8. API → the internet (SSRF)

Dataset URL imports (`data.safe_fetch`), connectors (`connectors.https`), OIDC discovery / JWKS / token endpoint and
SAML metadata (`sso._get_json`, `saml.fetch_metadata`): HTTPS only, the host must resolve to public addresses only
(private, loopback, link-local, multicast refused unless the install is single-customer or
`SAI_PLATFORM_ALLOW_PRIVATE_CONNECTORS=1`), the connection goes to the checked address (no DNS rebinding), no
redirects, size limits. 30 outbound requests per user per minute (`fetch`).

## Route authorisation (round 19)

`tests/test_round19_security.py` enumerates `app.routes`:

1. every route is on a reviewed allowlist with its reason (`PUBLIC`: sign-in steps, probes, the public signing key;
   `MACHINE`: metrics, capture, lab agent, VPC worker, SCIM) or depends on `auth.current` (static check of the
   dependency tree), and answers 401 without credentials (machine routes: without their credential, a user session
   included);
2. two organisations are created with one of each object (job, AutoML study, dataset, project, recording, capture,
   connection, VPC worker and task, API token, SCIM token / user / group, architecture, lab agent, board, board run);
   every route with a path parameter is called by organisation B's admin — or B's agent / worker / SCIM / capture
   token — on A's object and must answer 403/404 (a 404 of the router itself does not count);
3. every route whose query or body carries an id-like field (`*_id`, `*_ids`) must be in the `BODY_REFS` table,
   which calls it with A's ids as B, or be reviewed (`SHARED_ID_FIELDS`, `ID_FIELD_REVIEWED`).

A new route, path parameter or id field fails the test until it is classified there.

## Rate limits

`backend/ratelimit.py` (table in its docstring and in `docs/OPERATIONS.md`): sliding windows counted in the
`rate_hits` table, so every API process and machine shares them; the client address comes from `backend/ipallow.py`
(trusted-proxy aware; IPv6 by /64); over the limit: 429 with `Retry-After`, nothing counted. Round 20: the count and
the insert run in one transaction after taking a lock on the key (PostgreSQL `pg_advisory_xact_lock`, SQLite
`BEGIN IMMEDIATE`), so concurrent threads, processes and machines never overshoot a limit
(`tests/test_round20_security.py`: 32 threads, and 6 processes x 4 threads, against SQLite and PostgreSQL).

## Residual risks

| Risk | Rating | Notes / what would remove it |
| --- | --- | --- |
| Distributed password guessing (botnet, many addresses, one account) | Medium | per account+client and per client limits do not stop it; no per-account lockout on purpose (a stranger could lock a victim out). Mitigate with 2FA / SSO policy; add breached-password checks or a per-account CAPTCHA step later |
| SSO domains during the migration window / in `allow` mode | Low | domains enabled before round 20 work unproven until their deadline (30 days by default), and indefinitely with `SAI_PLATFORM_SSO_UNVERIFIED_DOMAINS=allow` (meant for single-customer installs). A verified domain is not re-checked later: a domain that changes hands keeps its verification until SAI support moves it |
| Per account+client failure throttle | Low | the 10-failures-per-account+client counter (`auth.throttled` / `record_failure`) is still check-then-insert: parallel guesses can pass it by the number in flight; the atomic per-client `login_fail_ip` and `login` limits bound them |
| `style-src-attr 'unsafe-inline'` | Low | the SPA builds markup with `style=""`; injected style attributes could restyle the page (no script). Moving the ~350 inline styles to classes would remove it |
| Email addresses are unique across organisations | Low | user creation and SCIM answer "exists" for an email of another organisation (cross-tenant existence oracle for admins / IdPs only) |
| Idle timeout trusts the browser's `X-SAI-Idle` | Low | the web app reports the user's idle time; a client that lies only keeps its own session alive (it could also just send requests). Scripts using a session cookie count every request as activity |
| Compiler and toolchains parse customer models | Medium | ONNX / TFLite parsing bugs in the compiler or onnx run on workers; isolate workers (containers without network, seccomp) |
| AutoML resume checkpoints load with `weights_only=False` | Low | only the study's own files (`automl/sai_automl/adapters/deep.py`); anyone able to write them already runs code on the worker |
| Keys in backups | Medium | backups hold `secret.key` and the signing key (marked sensitive): encrypt and restrict backups |
| `NAT64` / exotic address mappings in SSRF checks | Low | addresses are checked with `ipaddress.is_global`; a NAT64 gateway inside the platform's network could map to private space |
| Machine tokens installed through the environment | Low | an agent / worker whose token comes from `SAI_AGENT_TOKEN` / `SAI_VPC_TOKEN` (not a file) cannot store a rotated token, so it only warns; an admin must rotate and install the new token before expiry (the admin console warns 14 days ahead). `agent/install.sh` now uses a token file |
| Single-customer installs allow private endpoints for connectors and IdP fetches | by design | the install lives inside the customer's network |

### Closed in round 20

| Round-19 residual risk | Now |
| --- | --- |
| Rate-limit counting is not atomic across processes | atomic check-and-count per key (above) |
| SSO domain ownership is not verified | DNS TXT proof per organisation, manual verification by platform admins, legacy grace period (boundary 3) |
| Sessions: 7 days, no idle timeout | idle timeout, 12 h by default, stricter per organisation (boundary 1) |
| API tokens survive a password change | revoked by a password change (opt-out), an admin's reset and disabling the user (boundary 1) |
| Agent and VPC-worker tokens never expire | 90-day expiry, rotation with overlap, self-rotation with a token file, warnings (boundary 4) |
| Dependencies | Low | `pip-audit -r requirements.txt` (round 19): no known vulnerabilities; a long-lived venv had old transitive `filelock` / `setuptools` (fixed in a fresh build) |
