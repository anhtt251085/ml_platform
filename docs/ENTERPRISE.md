# Enterprise access

Single sign-on per organisation, two-factor sign-in, scoped API tokens for CI, and audit-log export.

| Part | Code | API | UI |
|---|---|---|---|
| Single sign-on (OpenID Connect) | `backend/sso.py` | `/api/org/sso*`, `/api/org/security`, `/api/auth/sso/*` | Admin → Security & SSO; sign-in page "Sign in with SSO" |
| Two-factor sign-in (TOTP) | `backend/mfa.py` | `/api/auth/2fa*`, `/api/me/2fa/*` | Security page; second step of the sign-in page |
| API tokens | `backend/apitokens.py` | `/api/me/tokens*`, `/api/admin/tokens*` | Security page; Admin → Security & SSO |
| Audit export | `backend/auth.py` `audit_rows`, `backend/api/security.py` | `GET /api/admin/audit/export` | Admin → Audit log → Export |

Schema: one migration (the "enterprise access" entry in `backend/db.py`) adds `org_security`, `sso_states`,
`sso_identities`, `user_mfa`, `mfa_recovery`, `mfa_challenges` and `api_tokens`.
New dependency: `PyJWT` (ID-token verification; its RSA / EC support uses the `cryptography` package already required).

Secrets at rest (the SSO client secret, the TOTP secrets) are encrypted with the same Fernet key as connector
credentials (`SAI_PLATFORM_SECRET_KEY`, or `secret.key` in the data directory on a single machine; see
docs/OPERATIONS.md). Session tokens, recovery codes and API tokens are stored only as SHA-256 hashes.

## Single sign-on (OpenID Connect)

### Set-up (organisation admin)

1. At the identity provider (Okta, Microsoft Entra ID, Google Workspace, Keycloak, Auth0, …) register a *web
   application* (confidential client, authorization-code flow) with the redirect URI shown on Admin → Security & SSO:
   `<public URL>/api/auth/sso/callback`. Set `SAI_PLATFORM_PUBLIC_URL=https://sai.example.com` on the API so the URI
   does not depend on the request's Host header (without it the URL each request came in on is used; behind a proxy
   run uvicorn with `--proxy-headers`).
2. In Admin → Security & SSO enter the issuer URL (`https://…`, the `iss` of the provider: its discovery document must
   be at `<issuer>/.well-known/openid-configuration`), the client id and secret, the allowed email domains and the role
   new members get (engineer, researcher or manager; never admin). "Test connection" fetches the discovery document
   and the signing keys.
3. Optionally tick *Require single sign-on* (policy): password sign-in is then refused for every member of the
   organisation, its admins included. **Platform admins (admins of the SAI organisation) are excepted**: the
   break-glass path when an identity provider is down. Turning SSO off (`enabled: false`) lifts the requirement.

`PUT /api/org/sso` `{issuer, client_id, client_secret, domains: ["example.com"], default_role, enabled}`;
`GET /api/org/security` (config without the secret, policy, redirect URI); `PUT /api/org/security`
`{require_2fa, sso_required}`; `POST /api/org/sso/test`. Platform admins manage any organisation with `?org_id=`.
The secret is never returned ("client_secret_set": true) and is dropped when the issuer changes: a stored secret is
never sent to a new provider, it has to be entered again.

### Sign-in flow

1. The sign-in page asks `GET /api/auth/sso/discover?email=` which organisation's SSO covers the email's domain and
   sends the browser to `GET /api/auth/sso/{org_id}/start`.
2. `start` creates a random `state`, `nonce` and PKCE `code_verifier` (stored server-side, hashed state, single use,
   10 minutes), sets a browser-binding cookie (`sai_sso_state`, HttpOnly, SameSite=Lax) and redirects to the
   provider's authorization endpoint with `response_type=code`, `scope=openid email profile`, `code_challenge`
   (S256).
3. `GET /api/auth/sso/callback?code&state` requires the cookie to equal `state` (no login CSRF), consumes the stored
   state, exchanges the code at the token endpoint (`client_secret_basic`, or `client_secret_post` when that is all
   the provider supports, plus the `code_verifier`) and verifies the ID token:
   - signature: **RS256 or ES256 only** (`none`, HS256 and others are refused), key from the provider's JWKS by `kid`;
   - `iss` = the issuer of the discovery document (which must equal the configured issuer), `aud` contains the client
     id (`azp` must be the client id when there are several audiences), `exp` / `iat` present and valid (60 s
     leeway), `nonce` = the stored nonce;
   - `email` present, not `email_verified: false`, and its domain in the allowed list.
4. The identity (`iss`, `sub`) is linked to a user: an existing link; else the organisation's existing user with that
   email; else a new user is created **just in time** with the default role and no password. An email that belongs
   to another organisation is refused; disabled users stay out. A session cookie is set and the browser goes back
   to the page it came from. Failures come back to the sign-in page as `/?sso_error=…` and are audited
   (`login_sso_failed`).

### Network and caching

The discovery document, the JWKS and the token request go through the connectors' SSRF-safe HTTPS client
(`backend/connectors.py` `https`/`_resolve`): HTTPS only, public addresses only (the checked address is the one
connected to), no redirects, responses limited to 1 MB. Discovery documents and JWKS are cached for an hour per
process; a token signed with an unknown `kid` refetches the JWKS at most once a minute (key rotation). A provider on
a private network needs a single-customer install (`SAI_PLATFORM_MODE=single`) or
`SAI_PLATFORM_ALLOW_PRIVATE_CONNECTORS=1`, as for connectors.

### SSO and the other parts

- Sign-ins through SSO do not ask for the platform's TOTP code: the identity provider is responsible for the second
  factor (configure MFA there). "Require two-factor sign-in" applies to password sign-ins.
- SSO-required does not end sessions that already exist (they expire after 7 days) and does not disable API tokens a
  member created earlier; revoke those in Admin → Security & SSO if needed.

### SAML 2.0 — not done

SAML is not implemented in this build. The requirement was a maintained *pure-Python* library that can be tested
offline. There is none: `python3-saml` (OneLogin) and `pysaml2` both rely on xmlsec — `python3-saml` through the
`xmlsec` C extension (manylinux wheels now bundle libxmlsec1, and it does install in our venv, but it is a native
dependency with a known libxml2 version coupling to `lxml` that breaks at import time when the two wheels disagree),
`pysaml2` by shelling out to the `xmlsec1` binary. Hand-rolling SAML response validation over a pure-Python XML-DSig
library (`signxml`) would put XML-signature-wrapping defences in our code, which is the classic source of SAML
authentication bypasses. Every major IdP that speaks SAML also speaks OpenID Connect; if a customer needs SAML, the
recommended route is `python3-saml` with the `xmlsec` wheel pinned together with `lxml` (built against the same
libxml2), behind the same `org_security` configuration and the same provisioning function (`sso.provision`).

## Two-factor sign-in (TOTP)

- RFC 6238: HMAC-SHA1, 6 digits, 30-second steps; a code is accepted for the current step and one step either side.
  **A step that was accepted once is never accepted again** (the last accepted step is stored and advanced
  atomically), so an observed code cannot be replayed, not even within its 30 seconds.
- Enrolment (Security page, `POST /api/me/2fa/enrol`): a new secret and an `otpauth://totp/…` URI (render it as a QR
  code or type the secret); `POST /api/me/2fa/confirm {code}` switches 2FA on and returns **10 recovery codes**, shown
  once, stored hashed, each usable once in place of a TOTP code. `POST /api/me/2fa/recovery-codes {code}` makes a new
  set; `POST /api/me/2fa/disable {code}` turns 2FA off (refused while the organisation requires it).
- Sign-in: with 2FA on, `POST /api/auth/login` answers `{"mfa_required": true, "mfa_token": "mfa_…"}` instead of a
  session; `POST /api/auth/2fa {mfa_token, code}` (TOTP or recovery code) returns the session. The ticket lives 5
  minutes and allows 5 tries.
- Organisation policy "Require two-factor sign-in" (`PUT /api/org/security {"require_2fa": true}`): a member without
  2FA gets `{"mfa_enrol_required": true, "mfa_token"}` at sign-in, enrols with `POST /api/auth/2fa/enrol {mfa_token}`
  and `POST /api/auth/2fa/enrol/confirm {mfa_token, code}`, and receives the session and the recovery codes.
- Rate limiting: wrong codes count in the database-backed sign-in throttle (`login_failures`, shared by all API
  processes and machines) per user: after 10 failures in 15 minutes every code is refused (HTTP 429) until the window
  passes. The password step keeps its own throttle per (email, client address).
- Credential routes (`/api/me/password`, `/api/me/2fa/*`, `/api/me/tokens*`, `/api/org/security`, `/api/org/sso*`)
  need a browser session; API tokens are refused there.

## API tokens (CI)

Create on the Security page or `POST /api/me/tokens {"name": "nightly CI", "scopes": ["read", "jobs:write"],
"days": 90}`; the answer holds the token (`sai_pat_…`) once. Use it as `Authorization: Bearer sai_pat_…`.

| Scope | Allows |
|---|---|
| `read` | GET requests (projects, datasets, jobs, reports, catalog, …) |
| `jobs:write` | changes under `/api/projects`, `/api/jobs`, `/api/automl`, `/api/multimodel`, `/api/boards/runs`, `/api/benchmarks/run` |
| `datasets:write` | changes under `/api/datasets`, `/api/recordings`, `/api/connectors/{id}/import` |
| `packages:download` | `GET /api/jobs/{id}/download/package.zip|model.onnx`, `GET /api/automl/studies/{id}/c-package.zip`, `POST /api/packages/{id}/request` (the manager approval still applies) |
| `audit:read` | `GET /api/admin/audit` and `/api/admin/audit/export` (organisation admins only) |

- A token acts as its user and every route's role check still applies: **a token never does more than the user's
  role** (an engineer's `jobs:write` token cannot start AutoML studies, which need the research permission); when the
  role changes, the token follows; a disabled user's tokens stop at once. `audit:read` can only be given by an admin.
- Never with a token: sign-in / sign-out, password, 2FA, tokens, organisation security / SSO, the rest of the admin
  console, approving / rejecting / revoking package downloads (people's decisions).
- Expiry 1–365 days (default 90); at most 50 active tokens per user. `last_used` and the last client address are
  recorded on every use. Revoke with `POST /api/me/tokens/{id}/revoke`; organisation admins see and revoke every
  token of the organisation (`GET /api/admin/tokens`, `POST /api/admin/tokens/{id}/revoke`).
- Audit: `api_token_created`, `api_token_revoked`, and `api_token_used` (method, path, scope, token name, client
  address) for **every request with a token that changes something** (any method but GET / HEAD / OPTIONS).

Example (CI):

    curl -fsS -H "Authorization: Bearer $SAI_TOKEN" https://sai.example.com/api/jobs/$JOB
    curl -fsS -H "Authorization: Bearer $SAI_TOKEN" -o package.zip https://sai.example.com/api/jobs/$JOB/download/package.zip

## Audit-log export

`GET /api/admin/audit/export?format=csv|jsonl&from=2026-03-01&to=2026-03-31[&org_id=…]`

- Organisation admins export their own organisation (another `org_id` answers 404); platform admins any organisation
  (`org_id=…`) or all (`org_id=*`). Also usable with an `audit:read` API token (SIEM import).
- `from` / `to` (aliases `start` / `end`): `YYYY-MM-DD` (UTC; `to` includes that whole day), an ISO date-time (UTC
  unless it has an offset) or epoch seconds (`to` exclusive). Default: everything up to now.
- Oldest first, streamed: rows are read in batches of 1000 over short connections (rows sharing a timestamp are never
  split between batches), so the export runs in constant memory whatever the range.
- CSV columns: `time` (ISO 8601 UTC), `ts` (epoch seconds), `org_id`, `user_id`, `email`, `action`, `target`,
  `detail` (JSON). Cells that start like a spreadsheet formula (`= + - @`) are prefixed with `'`. JSON Lines: one
  object per row with the same fields (`detail` as an object).
- Each export is itself audited (`audit_exported`, with the range and format).

Audit actions added by this work: `login` (detail `method: sso` or `second_factor`), `login_password_ok` (first
step of a 2FA sign-in), `login_2fa_failed`, `login_sso_failed`, `user_provisioned_sso`, `sso_configured`,
`security_policy_changed`, `mfa_enabled`, `mfa_disabled`, `mfa_recovery_codes_regenerated`, `api_token_created`,
`api_token_revoked`, `api_token_used`, `audit_exported`.

## Tests

`tests/test_round17_enterprise.py`: a mock OpenID provider (its own RSA / EC key, discovery, JWKS and token endpoint
served through a monkeypatched `connectors.https`; no network) for the full flow with PKCE, JIT provisioning, domain
restriction and organisation isolation, rejected ID tokens (bad signature, aud, nonce, iss, expired, HS256, unknown
key, unverified email), state / cookie binding and single use, SSO-required with the platform-admin exception; TOTP
RFC 6238 vectors, enrolment, replay of the same code, recovery codes, ticket tries and the throttle, the organisation
2FA policy; API-token scopes, role limits, audit of mutating uses, expiry and revocation; audit export in both formats
with date filtering, formula escaping, organisation isolation and batch boundaries.
