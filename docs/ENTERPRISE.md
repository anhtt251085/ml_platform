# Enterprise access

Single sign-on per organisation (OpenID Connect and SAML 2.0), SCIM 2.0 provisioning, an IP allowlist per
organisation, two-factor sign-in, scoped API tokens for CI, and audit-log export.

| Part | Code | API | UI |
|---|---|---|---|
| Single sign-on (OpenID Connect) | `backend/sso.py` | `/api/org/sso*`, `/api/org/security`, `/api/auth/sso/*` | Admin → Security & SSO; sign-in page "Sign in with SSO" |
| Single sign-on (SAML 2.0) | `backend/saml.py`, `backend/api/enterprise.py` | `/api/org/saml`, `/api/auth/saml/{org}/{start,acs,metadata}` | Admin → Security & SSO; sign-in page "Sign in with SSO" |
| Provisioning (SCIM 2.0) | `backend/scim.py`, `backend/api/enterprise.py` | `/scim/v2/*`, `/api/org/scim*` | Admin → Security & SSO |
| IP allowlist | `backend/ipallow.py` (checked in `auth.current`, `apitokens.authenticate`, every sign-in) | `/api/org/ip-allowlist` | Admin → Security & SSO |
| Two-factor sign-in (TOTP) | `backend/mfa.py` | `/api/auth/2fa*`, `/api/me/2fa/*` | Security page; second step of the sign-in page |
| API tokens | `backend/apitokens.py` | `/api/me/tokens*`, `/api/admin/tokens*` | Security page; Admin → Security & SSO |
| Audit export | `backend/auth.py` `audit_rows`, `backend/api/security.py` | `GET /api/admin/audit/export` | Admin → Audit log → Export |

Schema: the "enterprise access" migration in `backend/db.py` (round 17) adds `org_security`, `sso_states`,
`sso_identities`, `user_mfa`, `mfa_recovery`, `mfa_challenges` and `api_tokens`; the "enterprise v2" migration
(round 18) adds the `org_security` columns `saml_enabled`, `saml_config`, `ip_allowlist`, `scim_config` and the tables
`saml_requests`, `saml_assertions`, `scim_tokens`, `scim_users`, `scim_groups`, `scim_members`.
Dependencies: `PyJWT` (ID-token verification; its RSA / EC support uses the `cryptography` package already required);
`signxml` + `lxml` (SAML signatures and XML; pure Python over wheels, no system packages — see *Library choice*).
New settings: `SAI_PLATFORM_TRUSTED_PROXIES`, `SAI_PLATFORM_IP_ALLOWLIST_BYPASS` (see *IP allowlist*).

Secrets at rest (the SSO client secret, the TOTP secrets) are encrypted with the same Fernet key as connector
credentials (`SAI_PLATFORM_SECRET_KEY`, or `secret.key` in the data directory on a single machine; see
docs/OPERATIONS.md). Session tokens, recovery codes, API tokens and SCIM tokens are stored only as SHA-256 hashes.
SAML needs no secret (the IdP certificates are public).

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

### Verified domains (round 20)

An organisation must **prove it owns an email domain** before single sign-on uses it. Every domain listed in the
OIDC or SAML configuration (or added with `POST /api/org/sso/domains {"domain"}`) gets a random token; Admin →
Security & SSO → *Verified domains* shows the record to publish:

    _sai-verify.example.com.  TXT  "sai-domain-verification=<token>"

*Verify* (`POST /api/org/sso/domains/verify {"domain"}`, rate-limited like other outbound fetches) looks the record
up in DNS (stdlib resolver over UDP with TCP fallback, or `dnspython` when installed; servers from
`/etc/resolv.conf` or `SAI_PLATFORM_DNS_SERVERS`). Audit: `sso_domain_verified`, `sso_domain_verify_failed`.

- Only a verified domain is used for SSO discovery on the sign-in page, for just-in-time creation of new members
  (an unverified domain answers 403 "is not a verified domain of this organisation"; existing members already
  linked or matched by email can still sign in) and for *Require single sign-on* (it needs at least one usable
  domain).
- A domain is verified by **one organisation at most** (unique in the database). Configuring a domain another
  organisation has verified is refused (409); unproven claims by several organisations can coexist and route
  nobody.
- Platform admins can mark a domain verified by hand (`POST /api/admin/sso-domains/verify {"org_id", "domain",
  "move", "note"}`, session only); moving a domain verified by another organisation needs `"move": true`. Audited
  as `sso_domain_verified` (`by_platform_admin`) in the target organisation and `sso_domain_moved` in the previous
  owner's log.
- **Migration**: domains of SSO configurations that were enabled before the upgrade are kept as *legacy* and keep
  working for `SAI_PLATFORM_SSO_LEGACY_DOMAIN_DAYS` (default 30) days, so admins can publish the record; after that
  they stop routing until verified. `SAI_PLATFORM_SSO_UNVERIFIED_DOMAINS=allow` restores the old behaviour (an
  unverified domain works if no other organisation verified it); the default is `deny`.
- A verified domain is not re-checked later: removing the TXT record does not un-verify it.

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

## Single sign-on (SAML 2.0)

Round 18. Service-provider initiated Web Browser SSO: an unsigned `AuthnRequest` over HTTP-Redirect, the `Response`
back over HTTP-POST. An organisation can have OIDC and SAML configured at the same time; the sign-in page picks SAML
for a domain covered by both. IdP-initiated sign-in is refused (see below); people start from the platform.

### Library choice

`signxml` (XML-DSig in pure Python over `lxml` + `cryptography`, both shipped as wheels; no system package, no CI
change). Evaluated:

- `python3-saml` (OneLogin) needs the `xmlsec` C extension. Its manylinux wheel installs and works here, but only while
  `lxml` and `xmlsec` are built against the same libxml2: the two wheels are released independently and the import
  fails ("libxml2 library version mismatch") when they drift, so both would have to be pinned together forever.
- `pysaml2` shells out to the `xmlsec1` binary (an apt package on every machine and in the Docker image).
- `signxml` has the "see what is signed" API this needs: `verify()` returns the XML the signature covers
  (`signed_xml`, re-parsed from the canonical form, comments excised), takes the expected signature location, the
  allowed algorithms and the exact number of references, refuses ambiguous ID references, and checks the pinned
  certificate's validity period. The SAML checks around it are ours (`backend/saml.py`) and are
  covered by the test IdP in `tests/test_round18_enterprise.py`, including signature-wrapping attacks.

### Set-up (organisation admin)

1. Admin → Security & SSO → *Single sign-on (SAML 2.0)* shows this organisation's service-provider values: the SP
   entity ID (= its metadata URL) `<public URL>/api/auth/saml/<org>/metadata` and the ACS URL (HTTP-POST)
   `<public URL>/api/auth/saml/<org>/acs`. Set `SAI_PLATFORM_PUBLIC_URL` so they do not depend on the Host header. At
   the IdP create a SAML application from these values (or import the SP metadata URL); NameID format
   emailAddress (or send the email as an `email` / `mail` / Microsoft `emailaddress` attribute); **sign the
   assertion** (signing only the response is not enough); no assertion encryption.
2. Give the IdP's metadata: upload the XML file or enter its https URL (fetched with the SSRF-safe client, as for
   OIDC), or enter the IdP entity ID, SSO URL (HTTP-Redirect binding) and signing certificate (PEM) by hand. Up to 4
   signing certificates are kept (rotation). Enter the allowed email domains and the role of new members (engineer,
   researcher, manager; never admin).
3. *Require single sign-on* (policy) works with SAML as with OIDC; it is lifted when neither is enabled any more.

`PUT /api/org/saml {metadata_xml | metadata_url | idp_entity_id, idp_sso_url, idp_cert, domains, default_role,
enabled}`, `GET /api/org/saml` (configuration with certificate subjects, fingerprints and expiry; SP values). A new
IdP entity ID needs its certificate again: a stored certificate is never trusted for another IdP. Metadata and
responses are parsed without DTDs (any `<!DOCTYPE` / `<!ENTITY` is refused: no XXE, no entity expansion), no network
access, at most 512 KiB. The metadata's own signature is not checked: it comes from the admin or over HTTPS.

### Sign-in flow and what is checked

1. `GET /api/auth/saml/{org}/start?next=` stores a random request ID (single use, 10 minutes) with the hash of a
   random RelayState, sets the RelayState as a browser-binding cookie (`sai_saml_relay`, HttpOnly, **SameSite=None;
   Secure**: the IdP posts back cross-site, so the platform must be served over HTTPS for SAML), and redirects to the
   IdP with the deflated `AuthnRequest` (`ID`, `Destination`, `AssertionConsumerServiceURL`, `Issuer` = SP entity
   ID, NameIDPolicy emailAddress).
2. `POST /api/auth/saml/{org}/acs` (`SAMLResponse`, `RelayState`):
   - the RelayState must equal the cookie (login CSRF: a response obtained in another browser is refused);
   - the Response's `InResponseTo` must name a stored, unexpired request of this organisation whose RelayState hash
     matches; it is deleted at once (**single use**). A response without `InResponseTo` (IdP-initiated,
     **unsolicited**) or with an unknown one is refused;
   - `Destination` (when present) = this ACS URL; the Response `Issuer` (when present) = the IdP; status Success;
     no `EncryptedAssertion`;
   - **exactly one `Assertion` element in the whole document, a direct child of the Response**, and no duplicate
     `ID` attributes anywhere;
   - the assertion's enveloped signature must verify against one of the configured certificates: RSA or ECDSA with
     SHA-256/384/512 (SHA-1 is refused), exactly one reference, the signature a child of that assertion; an expired
     certificate is refused. **Every value used afterwards is read from signxml's `signed_xml`** (what the signature
     covers), never from the received document, and its `ID` must be the direct child's `ID` — signature-wrapping
     (XSW) variants have nothing to point the reader at;
   - assertion `Issuer` = the IdP entity ID; `Conditions` present, `NotBefore` / `NotOnOrAfter` with **90 s clock
     skew**; every `AudienceRestriction` names this SP's entity ID;
   - a bearer `SubjectConfirmation` whose `Recipient` = the ACS URL, `NotOnOrAfter` in the future and `InResponseTo`
     = the consumed request ID;
   - **replay**: the assertion ID is recorded (per organisation, `saml_assertions`) until the assertion expires; a
     second use is refused even if the request binding were bypassed.
3. Provisioning is `sso.provision`, the OIDC function: the identity (`saml:<IdP entity ID>`, NameID) is linked to an
   existing link, else the organisation's user with that email, else a new user just in time (default role, no
   password); the email's domain must be allowed; another organisation's account and disabled users are refused. The
   organisation's IP allowlist is checked before the session is created. Success: a session cookie and a 303 to the
   page the sign-in started from; failure: `/?sso_error=…` and the audit action `login_saml_failed`.

Audit: `saml_configured`, `login` (`method: saml`), `login_saml_failed`, `user_provisioned_sso`.

Not supported: IdP-initiated sign-in, encrypted assertions, signed AuthnRequests (the SP has no key; IdPs accept
unsigned requests by default), Single Logout, the HTTP-POST binding for the request, Artifact binding.

## User provisioning (SCIM 2.0)

Round 18. `backend/scim.py`, routes in `backend/api/enterprise.py`. RFC 7643 / 7644, the subset Okta and Microsoft
Entra ID use. Base URL `<public URL>/scim/v2` (shown on Admin → Security & SSO).

### Tokens (organisation admin, signed-in session only)

`POST /api/org/scim/tokens {name}` answers the token (`sai_scim_…`) once; only its SHA-256 is stored.
`GET /api/org/scim` (base URL, tokens with last use and client address, mapping), `POST
/api/org/scim/tokens/{id}/rotate` (a new token with the same name; the old one stops at once), `POST
/api/org/scim/tokens/{id}/revoke`. At most 10 active tokens per organisation. A SCIM token reaches only its own
organisation; personal API tokens are not SCIM tokens and SCIM tokens are not API tokens. Audit:
`scim_token_created`, `scim_token_rotated`, `scim_token_revoked`.

### Endpoints

| | |
|---|---|
| `GET /scim/v2/Users?filter=userName eq "a@b.com"&startIndex=&count=` | ListResponse; filters `userName` (case-insensitive), `externalId`, `id`, `emails.value` with `eq` only (others: 400 `invalidFilter`); count ≤ 200 |
| `POST /scim/v2/Users` | 201 + `Location`; `userName` must be the email address; 409 `uniqueness` when it exists |
| `GET / PUT / PATCH / DELETE /scim/v2/Users/{id}` | PATCH ops add / replace / remove (case-insensitive, Entra's `"False"` strings accepted) on `active`, `userName`, `displayName`, `name.*`, `externalId`, or a value object without path; other attributes are ignored |
| `GET /scim/v2/Groups?filter=displayName eq "…"&excludedAttributes=members` | ListResponse |
| `POST /scim/v2/Groups`, `GET / PUT / PATCH / DELETE /scim/v2/Groups/{id}` | PATCH: `members` add / remove (value list, or `members[value eq "id"]`) / replace, `displayName`, `externalId` |
| `GET /scim/v2/ServiceProviderConfig`, `/ResourceTypes`, `/Schemas` | discovery (patch and filter supported; bulk, sort, etag, password change not) |

Responses are `application/scim+json` with `schemas`, `id`, `meta` (`resourceType`, `created`, `lastModified`,
`location`); errors have the RFC 7644 §3.12 shape `{"schemas": ["urn:ietf:params:scim:api:messages:2.0:Error"],
"status": "409", "scimType": "uniqueness", "detail": "…"}` (401 without / with a bad token, 404 unknown or another
organisation's resource, 400 `invalidSyntax` / `invalidFilter` / `invalidValue` / `mutability` / `invalidPath`).

### Users and de-provisioning

- A SCIM user is a platform user of the organisation; `userName` is its sign-in email. Members created by hand or by
  SSO are listed too, so the IdP's "match by userName" links them; a user the IdP writes to becomes SCIM-managed. New
  users have no password: they sign in with the organisation's SSO (the SSO link is made by email at first sign-in).
- **De-provisioning** — `active: false` (PATCH or PUT) or `DELETE` — disables the user and, in the same
  transaction, deletes all their sessions, revokes all their API tokens and drops pending 2FA sign-in tickets: the
  next request with any of them is 401. `DELETE` also removes the group memberships and hides the user from SCIM (404
  afterwards); the account row stays for the audit trail and a later `POST` with the same userName re-provisions
  (re-enables) it. `active: true` re-enables (revoked API tokens stay revoked).
- Audit: `scim_user_created`, `scim_user_updated`, `scim_user_deprovisioned`, `scim_user_reactivated`,
  `scim_user_deleted`, `scim_user_reprovisioned` — each with the SCIM token id.

### Groups → roles

`PUT /api/org/scim/mapping {"mapping": {"SAI Managers": "manager", "SAI Admins": "admin"}, "default_role":
"engineer"}` (group display names, case-insensitive; any of the four roles; the default role cannot be admin). A
user in mapped groups gets the most privileged mapped role, a user in none the default role. Membership changes,
group renames / deletions and mapping changes re-apply it at once (`scim_role_changed`). Without any mapping SCIM
never changes roles. **The organisation's last enabled admin is never demoted by SCIM** (the change is skipped and
audited as `scim_role_kept_last_admin`). Audit: `scim_group_created`, `scim_group_updated`, `scim_group_deleted`,
`scim_mapping_changed`.

## IP allowlist

Round 18. `backend/ipallow.py`; `GET` / `PUT /api/org/ip-allowlist {"entries": ["203.0.113.0/24", "2001:db8::/32"],
"confirm_lockout": false}` (organisation admins, signed-in session; platform admins any organisation with
`?org_id=`). Up to 200 IPv4 / IPv6 addresses or CIDR networks (normalised; IPv4-mapped IPv6 is treated as IPv4). An
empty list switches the check off.

- With a list set, **every request of a member — browser session or API token — and every sign-in (password, OIDC,
  SAML)** must come from a listed network; otherwise 403 (`your organisation does not allow access from this
  network (<address>)`), or the sign-in fails with that message. The session query reads the list in the same
  database round trip. SCIM is not subject to it (the IdP calls from its own addresses with an organisation SCIM
  token).
- **Client address**: the TCP peer. Behind a load balancer / reverse proxy set `SAI_PLATFORM_TRUSTED_PROXIES`
  (comma-separated addresses or CIDRs of the proxies): when the peer is one of them, `X-Forwarded-For` is read right
  to left, skipping trusted proxies, and the first other address is the client — what a client writes into its own
  `X-Forwarded-For` sits to the left and is never reached. `X-Forwarded-For` from any other peer is ignored. An
  unparseable address fails every non-empty list. Do not also let uvicorn rewrite the client address
  (`--proxy-headers` with a wide `--forwarded-allow-ips`): use one mechanism, this one.
- **No silent lock-out**: saving a list that does not contain the saving admin's current address (shown on the page)
  is refused with 409 and the reason; the UI asks for confirmation and resends with `confirm_lockout: true`. The
  change is audited (`ip_allowlist_changed`: before, after, the admin's address, whether it excludes them).
- **Break-glass**: platform admins manage every organisation's list and can clear it. If the SAI organisation's own
  list locks the platform admins out, set `SAI_PLATFORM_IP_ALLOWLIST_BYPASS=1` on the API servers and restart: platform
  admins (admins of the SAI organisation, nobody else) then pass every list; each bypassed use is audited
  (`ip_allowlist_bypassed`, at most once a minute per admin). Fix the list and unset the variable again. Without
  shell access to the servers there is no bypass, by design.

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
- Credential routes (`/api/me/password`, `/api/me/2fa/*`, `/api/me/tokens*`, `/api/org/security`, `/api/org/sso*`,
  `/api/org/saml`, `/api/org/scim*`, `/api/org/ip-allowlist`) need a browser session; API tokens are refused there.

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
- Round 20: **changing your password** ends your other sessions and, by default, revokes all your API tokens
  (`POST /api/me/password {"old", "new", "revoke_tokens": true}`; untick *Also revoke my API tokens* to keep them).
  An organisation admin's **password reset** (`POST /api/admin/users/{uid}/password {"password"}`, audited
  `password_reset_by_admin`), **disabling a user** and **SCIM de-provisioning** always end every session and revoke
  every API token of the user.
- Sessions end after `SAI_PLATFORM_SESSION_IDLE_MINUTES` (default 720 = 12 h) without activity, and after 7 days in
  any case; an organisation can set a stricter idle limit in Admin → Security & SSO (`session_idle_minutes`, 5 min
  to the platform value). The web app returns to the sign-in page with the reason.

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
`api_token_revoked`, `api_token_used`, `audit_exported`. Round 18: `saml_configured`, `login` (`method: saml`),
`login_saml_failed`, `scim_token_created`, `scim_token_rotated`, `scim_token_revoked`, `scim_mapping_changed`,
`scim_user_created`, `scim_user_updated`, `scim_user_deprovisioned`, `scim_user_reactivated`, `scim_user_deleted`,
`scim_user_reprovisioned`, `scim_group_created`, `scim_group_updated`, `scim_group_deleted`, `scim_role_changed`,
`scim_role_kept_last_admin`, `ip_allowlist_changed`, `ip_allowlist_bypassed`.

## Tests

`tests/test_round17_enterprise.py`: a mock OpenID provider (its own RSA / EC key, discovery, JWKS and token endpoint
served through a monkeypatched `connectors.https`; no network) for the full flow with PKCE, JIT provisioning, domain
restriction and organisation isolation, rejected ID tokens (bad signature, aud, nonce, iss, expired, HS256, unknown
key, unverified email), state / cookie binding and single use, SSO-required with the platform-admin exception; TOTP
RFC 6238 vectors, enrolment, replay of the same code, recovery codes, ticket tries and the throttle, the organisation
2FA policy; API-token scopes, role limits, audit of mutating uses, expiry and revocation; audit export in both formats
with date filtering, formula escaping, organisation isolation and batch boundaries.

`tests/test_round18_enterprise.py`: a test SAML IdP (a generated RSA key and self-signed certificate; assertions
signed with `signxml`'s signer; no network) for set-up from metadata (file and URL), SP metadata, validation (http
SSO URL, bad certificate, DTD / XXE in metadata, entity change without certificate); a good login with JIT
provisioning, linking and attribute mapping; the OIDC provisioning rules (domains, other organisations, existing and
disabled members); rejected responses: bad signature, another key claiming the right certificate, tampering after
signing, unsigned, only the Response signed, SHA-1, wrong audience, expired, not yet valid, expired confirmation,
wrong recipient, confirmation for another request, no bearer method, wrong issuer, wrong destination, failed status,
DOCTYPE, not base64; clock skew tolerated; replay of a used response and of a used assertion in a new response, the
assertion-ID cache; unsolicited (no / unknown InResponseTo), another browser (login CSRF), another organisation's
ACS, an expired request; six signature-wrapping (XSW) layouts, each refused, and the verifier shown to return only
the genuine signed assertion; SSO-required and its release. SCIM: token hashing, session-only management, rotation
and revocation, RFC 7644 shapes (ListResponse, errors, Location, meta), filters and paging, PATCH in Okta and Entra
styles, PUT, DELETE and re-provisioning, de-provisioning ending sessions and revoking API tokens at once,
organisation isolation, group membership and the group → role mapping (most privileged role, default role, renames,
deletes, mapping changes, the last-admin guard), and a de-provisioned user refused at SAML sign-in. IP allowlist:
client address with and without trusted proxies (forged X-Forwarded-For, IPv6, ports, mapped IPv4), normalisation,
enforcement for sessions, API tokens and password / SAML sign-in, the lock-out confirmation, platform-admin clearing
and the break-glass switch.

`tests/test_round20_security.py`: idle session timeout (idle / expired 401 headers, the last-seen refresh
throttle, the client idle hint, stricter organisation limits), password change and admin reset revoking API tokens,
disabling and SCIM de-provisioning cutting tokens, lab-agent and VPC-worker token expiry, warnings, migration and
rotation with an overlap window (including a real agent rotating itself over HTTP), the atomic rate-limit counter
under threads and processes, and SSO domain verification with a fake DNS resolver and a fake DNS server (UDP, TCP
fallback, CNAME), verified-domain exclusivity, manual verification and the legacy-domain migration.
