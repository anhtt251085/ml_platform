# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Single sign-on per organisation: OpenID Connect (authorization-code flow with PKCE). SAML 2.0: backend/saml.py
(shares `provision`, the identity links and the just-in-time rules).

An organisation admin configures the identity provider (issuer URL, client id, client secret, allowed email domains,
the role of new members). The platform's redirect URI is `<public URL>/api/auth/sso/callback` (SAI_PLATFORM_PUBLIC_URL,
else the URL the request came in on).

Flow
  start      a random `state` (stored hashed with the org, a `nonce` and the PKCE code verifier; single use, 10
             minutes) and a browser-binding cookie; redirect to the IdP's authorization endpoint with
             code_challenge = S256(verifier).
  callback   the state must exist, be unexpired, and match the browser's cookie (no login CSRF); the code is
             exchanged at the token endpoint (client_secret_basic, or client_secret_post when that is all the IdP
             offers) with the verifier; the ID token is verified: signature (RS256 / ES256 only, key from the IdP's
             JWKS by `kid`), iss = the discovered issuer, aud contains the client id (azp when several), exp / iat
             (60 s leeway), nonce = the stored nonce; email present, not marked unverified, and in an allowed domain.
  provision  the IdP identity (iss, sub) is linked to a user: an existing link, else an existing user of this
             organisation with that email, else a new user (just-in-time) with the default role. An email that
             belongs to another organisation is refused. Disabled users stay out.
Network
  The discovery document and the JWKS are fetched over HTTPS with the connectors' SSRF-safe client (public addresses
  only, no redirects, size-limited) and cached (discovery 1 h, JWKS 1 h; an unknown `kid` refetches the JWKS at most
  once a minute: key rotation). The client secret is encrypted at rest with the connector Fernet key and never
  returned by the API; it is dropped when the issuer changes (never sent to a new IdP).
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import re
import secrets
import threading
import time
from urllib.parse import urlencode, urlsplit

from . import auth, connectors, db

STATE_S = 600
CACHE_S, JWKS_MIN_REFRESH_S = 3600, 60
LEEWAY_S = 60
ALGS = {"RS256": "RSA", "ES256": "EC"}
JIT_ROLES = ("engineer", "researcher", "manager")        # never admin by default
_DOMAIN = re.compile(r"^(?=.{1,253}$)([a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z]{2,63}$")
_cache: dict[str, tuple[float, dict]] = {}
_refetched: dict[str, float] = {}
_cache_lock = threading.Lock()


class SSOError(Exception):
    def __init__(self, msg: str, status: int = 400):
        super().__init__(msg)
        self.status = status


# ---- configuration ------------------------------------------------------------------------------------------------
def _row(org_id: str) -> dict:
    with db.conn() as c:
        r = db.row(c.execute("SELECT * FROM org_security WHERE org_id=?", (org_id,)).fetchone())
    return r or {}


def config(org_id: str) -> dict:
    """The organisation's SSO configuration as the API shows it (the secret only as `client_secret_set`)."""
    r = _row(org_id)
    cfg = db.uj(r.get("sso_config"), {}) or {}
    return {"kind": r.get("sso_kind") or "oidc", "enabled": bool(r.get("sso_enabled")),
            "sso_required": bool(r.get("sso_required")), "issuer": cfg.get("issuer", ""),
            "client_id": cfg.get("client_id", ""), "domains": cfg.get("domains", []),
            "default_role": cfg.get("default_role", "engineer"), "client_secret_set": bool(r.get("sso_secret"))}


def _secret(org_id: str) -> str:
    blob = _row(org_id).get("sso_secret")
    if not blob:
        return ""
    from .connectors import _fernet
    return _fernet().decrypt(blob.encode()).decode()


def _clean_domains(v) -> list[str]:
    items = v if isinstance(v, list) else re.split(r"[\s,;]+", str(v or ""))
    out = []
    for d in items:
        d = str(d).strip().lower().lstrip("@")
        if not d:
            continue
        if not _DOMAIN.match(d):
            raise SSOError(f"not an email domain: {d}")
        out.append(d)
    return sorted(set(out))


def check_domains_free(org_id: str, domains: list[str]):
    """An email domain routes sign-in (`for_email`) to one organisation's identity provider: refuse a domain that
    another organisation has verified (backend/ssodomains.py). With unverified domains allowed
    (SAI_PLATFORM_SSO_UNVERIFIED_DOMAINS=allow), also a domain another organisation already uses for enabled single
    sign-on (OIDC or SAML), as before round 20. Without this, a second organisation could list a victim
    organisation's domain and the sign-in page could send its members to an attacker's IdP."""
    from . import ssodomains
    owned = sorted(d for d in domains if (ssodomains.verified_owner(d) or org_id) != org_id)
    if owned:
        raise SSOError(f"{', '.join(owned)} is verified by another organisation; ask SAI support to move the domain",
                       409)
    if not ssodomains.allow_unverified():
        return
    with db.conn() as c:
        rows = [db.row(r) for r in c.execute("SELECT org_id, sso_enabled, sso_config, saml_enabled, saml_config"
                                             " FROM org_security WHERE org_id<>? AND (sso_enabled=1 OR saml_enabled=1)",
                                             (org_id,))]
    taken = sorted({d for r in rows for en, col in (("sso_enabled", "sso_config"), ("saml_enabled", "saml_config"))
                    if r[en] for d in (db.uj(r[col], {}) or {}).get("domains", []) if d in domains})
    if taken:
        raise SSOError(f"{', '.join(taken)} already used for single sign-on by another organisation; ask SAI "
                       "support to move the domain", 409)


def set_config(org_id: str, by: str, body: dict) -> dict:
    """Save the OIDC configuration. A new client secret is needed when the issuer changes."""
    issuer = str(body.get("issuer") or "").strip()
    u = urlsplit(issuer)
    if u.scheme != "https" or not u.hostname or u.query or u.fragment:
        raise SSOError("the issuer must be an https:// URL without query or fragment")
    client_id = str(body.get("client_id") or "").strip()[:300]
    if not client_id:
        raise SSOError("client id is required")
    domains = _clean_domains(body.get("domains"))
    if not domains:
        raise SSOError("give at least one allowed email domain (e.g. example.com)")
    role = str(body.get("default_role") or "engineer")
    if role not in JIT_ROLES:
        raise SSOError(f"the default role must be one of {', '.join(JIT_ROLES)}")
    enabled = bool(body.get("enabled", True))
    if enabled:
        check_domains_free(org_id, domains)
    old = config(org_id)
    from .connectors import _fernet
    blob = _row(org_id).get("sso_secret")
    if body.get("client_secret"):
        blob = _fernet().encrypt(str(body["client_secret"]).encode()).decode()
    elif old["issuer"] and old["issuer"] != issuer:
        if blob:
            raise SSOError("the issuer changed: enter the client secret again (a stored secret is never sent to a "
                           "new identity provider)")
    if enabled and not blob:
        raise SSOError("the client secret is required")
    cfg = {"issuer": issuer, "client_id": client_id, "domains": domains, "default_role": role}
    from . import ssodomains
    ssodomains.ensure(org_id, domains, by)          # each domain gets its DNS proof token (claims grant nothing)
    with db.conn() as c:
        c.execute("INSERT INTO org_security (org_id, require_2fa, sso_required, sso_kind, sso_enabled, sso_config,"
                  " sso_secret, updated, updated_by) VALUES (?,0,0,?,?,?,?,?,?) ON CONFLICT(org_id) DO UPDATE SET"
                  " sso_kind=excluded.sso_kind, sso_enabled=excluded.sso_enabled, sso_config=excluded.sso_config,"
                  " sso_secret=excluded.sso_secret, updated=excluded.updated, updated_by=excluded.updated_by",
                  (org_id, "oidc", int(enabled), db.j(cfg), blob, db.now(), by))
        if not enabled:        # SSO off (and SAML not on): password sign-in must work again
            c.execute("UPDATE org_security SET sso_required=0 WHERE org_id=? AND COALESCE(saml_enabled, 0)=0",
                      (org_id,))
    return config(org_id)


def for_email(email: str) -> dict | None:
    """The organisation whose enabled SSO covers this email's domain (sign-in page: 'Sign in with SSO'), and its
    method: SAML when the organisation has SAML enabled for the domain, else OIDC. Only a domain the organisation may
    use counts: verified by it (backend/ssodomains.py), or legacy / allowed while nobody has verified it."""
    from . import ssodomains
    dom = email.strip().lower().rpartition("@")[2]
    if not dom:
        return None
    with db.conn() as c:
        rows = [db.row(r) for r in c.execute("SELECT org_id, sso_enabled, sso_config, saml_enabled, saml_config"
                                             " FROM org_security WHERE sso_enabled=1 OR saml_enabled=1")]
    ok = ssodomains.usable_map(dom)
    unclaimed = ssodomains.allow_unverified() and ssodomains.verified_owner(dom) is None   # a row may be missing
    for kind, en, col in (("saml", "saml_enabled", "saml_config"), ("oidc", "sso_enabled", "sso_config")):
        for r in rows:
            if r[en] and ok.get(r["org_id"], unclaimed) and dom in (db.uj(r[col], {}) or {}).get("domains", []):
                o = auth.org(r["org_id"])
                return {"org_id": r["org_id"], "org_name": o["name"] if o else r["org_id"], "kind": kind}
    return None


# ---- discovery and keys -------------------------------------------------------------------------------------------
def _get_json(url: str, what: str) -> dict:
    if urlsplit(url).scheme != "https":
        raise SSOError(f"{what}: only https:// URLs are accepted", 502)
    try:
        st, _, raw = connectors.https("GET", url, {"Accept": "application/json"}, limit=1 << 20)
    except connectors.ConnectorError as e:
        raise SSOError(f"{what}: {e}", 502) from None
    if st != 200:
        raise SSOError(f"{what}: HTTP {st}", 502)
    try:
        d = json.loads(raw)
    except ValueError:
        raise SSOError(f"{what}: not JSON", 502) from None
    if not isinstance(d, dict):
        raise SSOError(f"{what}: not a JSON object", 502)
    return d


def _cached(url: str, what: str, force: bool = False) -> dict:
    now = time.time()
    with _cache_lock:
        hit = _cache.get(url)
    if hit and not force and now - hit[0] < CACHE_S:
        return hit[1]
    d = _get_json(url, what)
    with _cache_lock:
        _cache[url] = (now, d)
    return d


def clear_cache():
    with _cache_lock:
        _cache.clear()
        _refetched.clear()


def discovery(issuer: str) -> dict:
    d = _cached(issuer.rstrip("/") + "/.well-known/openid-configuration", "discovery document")
    if str(d.get("issuer", "")).rstrip("/") != issuer.rstrip("/"):
        raise SSOError("the discovery document names a different issuer", 502)
    for k in ("authorization_endpoint", "token_endpoint", "jwks_uri"):
        if urlsplit(str(d.get(k, ""))).scheme != "https":
            raise SSOError(f"the discovery document has no https {k}", 502)
    return d


def _jwk(jwks_uri: str, kid: str | None, alg: str) -> dict:
    def pick(keys):
        cand = [k for k in keys if isinstance(k, dict) and k.get("kty") == ALGS[alg]
                and k.get("use", "sig") == "sig" and k.get("alg", alg) == alg]
        if kid is not None:
            cand = [k for k in cand if k.get("kid") == kid]
        return cand[0] if len(cand) == 1 or (cand and kid is not None) else None

    k = pick(_cached(jwks_uri, "JWKS").get("keys", []))
    if k is None:                          # a rotated key: refetch, at most once a minute
        now = time.time()
        with _cache_lock:
            recent = now - _refetched.get(jwks_uri, 0) < JWKS_MIN_REFRESH_S
            if not recent:
                _refetched[jwks_uri] = now
        if not recent:
            k = pick(_cached(jwks_uri, "JWKS", force=True).get("keys", []))
    if k is None:
        raise SSOError("the ID token is signed with a key the identity provider does not publish", 401)
    return k


def validate_id_token(id_token: str, doc: dict, client_id: str, nonce: str) -> dict:
    import jwt
    try:
        header = jwt.get_unverified_header(id_token)
    except jwt.PyJWTError:
        raise SSOError("malformed ID token", 401) from None
    alg = header.get("alg")
    if alg not in ALGS:
        raise SSOError(f"ID token algorithm {alg!r} is not accepted (RS256 or ES256)", 401)
    key = jwt.PyJWK(_jwk(doc["jwks_uri"], header.get("kid"), alg), algorithm=alg)
    try:
        claims = jwt.decode(id_token, key.key, algorithms=[alg], audience=client_id, issuer=doc["issuer"],
                            leeway=LEEWAY_S, options={"require": ["exp", "iat", "iss", "aud", "sub"]})
    except jwt.ExpiredSignatureError:
        raise SSOError("the ID token has expired", 401) from None
    except jwt.InvalidAudienceError:
        raise SSOError("the ID token is for another client (aud)", 401) from None
    except jwt.InvalidIssuerError:
        raise SSOError("the ID token comes from another issuer (iss)", 401) from None
    except jwt.InvalidSignatureError:
        raise SSOError("the ID token signature is invalid", 401) from None
    except jwt.PyJWTError as e:
        raise SSOError(f"the ID token is invalid: {e}", 401) from None
    aud = claims.get("aud")
    if isinstance(aud, list) and len(aud) > 1 and claims.get("azp") != client_id:
        raise SSOError("the ID token is for several clients and not authorised for this one (azp)", 401)
    if not hmac.compare_digest(str(claims.get("nonce", "")), nonce):
        raise SSOError("the ID token nonce does not match this sign-in", 401)
    return claims


# ---- the flow -----------------------------------------------------------------------------------------------------
def _b64(b: bytes) -> str:
    return base64.urlsafe_b64encode(b).decode().rstrip("=")


def _safe_next(nxt: str | None) -> str:
    nxt = str(nxt or "/")
    return nxt if nxt.startswith("/") and not nxt.startswith("//") and "\\" not in nxt and len(nxt) < 300 else "/"


def start(org_id: str, redirect_uri: str, nxt: str | None = None) -> tuple[str, str]:
    """(authorization URL, state). The state also goes into the browser-binding cookie."""
    cfg = config(org_id)
    if not cfg["enabled"] or not cfg["issuer"]:
        raise SSOError("single sign-on is not set up for this organisation", 404)
    doc = discovery(cfg["issuer"])
    state, nonce, verifier = secrets.token_urlsafe(32), secrets.token_urlsafe(32), secrets.token_urlsafe(48)
    now = db.now()
    with db.conn() as c:
        c.execute("DELETE FROM sso_states WHERE expires<?", (now,))
        c.execute("INSERT INTO sso_states (state_hash, org_id, nonce, verifier, next, created, expires)"
                  " VALUES (?,?,?,?,?,?,?)", (auth._th(state), org_id, nonce, verifier, _safe_next(nxt), now,
                                              now + STATE_S))
    q = {"response_type": "code", "client_id": cfg["client_id"], "redirect_uri": redirect_uri,
         "scope": "openid email profile", "state": state, "nonce": nonce,
         "code_challenge": _b64(hashlib.sha256(verifier.encode()).digest()), "code_challenge_method": "S256"}
    ep = doc["authorization_endpoint"]
    return ep + ("&" if "?" in ep else "?") + urlencode(q), state


def _take_state(state: str) -> dict:
    th = auth._th(state or "")
    with db.conn() as c:
        r = db.row(c.execute("SELECT * FROM sso_states WHERE state_hash=?", (th,)).fetchone())
        c.execute("DELETE FROM sso_states WHERE state_hash=?", (th,))          # single use
    if not r or r["expires"] < db.now():
        raise SSOError("this sign-in link expired or was already used; start again", 400)
    return r


def _exchange(doc: dict, cfg: dict, secret: str, code: str, redirect_uri: str, verifier: str) -> dict:
    form = {"grant_type": "authorization_code", "code": code, "redirect_uri": redirect_uri, "code_verifier": verifier}
    hdr = {"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"}
    methods = doc.get("token_endpoint_auth_methods_supported") or ["client_secret_basic"]
    if "client_secret_basic" not in methods and "client_secret_post" in methods:
        form.update(client_id=cfg["client_id"], client_secret=secret)
    else:
        from urllib.parse import quote_plus
        cred = f"{quote_plus(cfg['client_id'])}:{quote_plus(secret)}".encode()
        hdr["Authorization"] = "Basic " + base64.b64encode(cred).decode()
        form["client_id"] = cfg["client_id"]
    try:
        st, _, raw = connectors.https("POST", doc["token_endpoint"], hdr, urlencode(form).encode(), limit=1 << 20)
    except connectors.ConnectorError as e:
        raise SSOError(f"token endpoint: {e}", 502) from None
    try:
        d = json.loads(raw)
    except ValueError:
        d = {}
    if st != 200 or not isinstance(d, dict) or not d.get("id_token"):
        err = d.get("error_description") or d.get("error") if isinstance(d, dict) else None
        raise SSOError(f"the identity provider refused the code (HTTP {st}{': ' + str(err)[:200] if err else ''})", 401)
    return d


def finish(state: str, code: str, redirect_uri: str, cookie_state: str | None,
           client: str | None = None) -> tuple[str, dict, str]:
    """The IdP redirected back: (session token, user, next path). `client`: the browser's address (IP allowlist)."""
    if not cookie_state or not hmac.compare_digest(cookie_state, state or ""):
        raise SSOError("this sign-in was not started in this browser; start again", 400)
    st = _take_state(state)
    cfg = config(st["org_id"])
    if not cfg["enabled"]:
        raise SSOError("single sign-on is not set up for this organisation", 404)
    doc = discovery(cfg["issuer"])
    tok = _exchange(doc, cfg, _secret(st["org_id"]), code, redirect_uri, st["verifier"])
    claims = validate_id_token(tok["id_token"], doc, cfg["client_id"], st["nonce"])
    u = provision(st["org_id"], cfg, doc["issuer"], claims)
    check_network(u, client)
    return auth.new_session(u["id"]), u, st["next"] or "/"


def check_network(u: dict, client: str | None):
    """The organisation's IP allowlist, before a single sign-on session is created."""
    from . import ipallow
    try:
        ipallow.check(u, ipallow.get(u["org_id"]), ipallow.parse_ip(client))
    except PermissionError as e:
        raise SSOError(str(e), 403) from None


def provision(org_id: str, cfg: dict, issuer: str, claims: dict) -> dict:
    """Map the verified identity to a user of the organisation (just-in-time provisioning)."""
    email = str(claims.get("email") or "").strip().lower()
    if not email or "@" not in email:
        raise SSOError("the identity provider did not send an email address (add the 'email' scope / claim)", 403)
    if claims.get("email_verified") is False:
        raise SSOError("the identity provider says this email address is not verified", 403)
    if email.rpartition("@")[2] not in cfg["domains"]:
        raise SSOError(f"{email.rpartition('@')[2]} is not an allowed email domain of this organisation", 403)
    sub = str(claims["sub"])
    with db.conn() as c:
        link = db.row(c.execute("SELECT user_id, org_id FROM sso_identities WHERE issuer=? AND subject=?",
                                (issuer, sub)).fetchone())
    u = auth.user(link["user_id"]) if link else None
    if u is None:
        with db.conn() as c:
            r = c.execute("SELECT id FROM users WHERE email=?", (email,)).fetchone()
        u = auth.user(r["id"]) if r else None
    created = False
    if u is None:
        from . import ssodomains
        dom = email.rpartition("@")[2]
        if not ssodomains.usable(org_id, dom):
            raise SSOError(f"{dom} is not a verified domain of this organisation: new accounts are not created at "
                           "sign-in until an admin verifies it (Admin > Security & SSO > Verified domains)", 403)
        name = str(claims.get("name") or claims.get("preferred_username") or email.split("@")[0])[:120]
        u = auth.create_user(org_id, email, name, cfg["default_role"], None)
        created = True
    if u["org_id"] != org_id:
        raise SSOError("this account belongs to another organisation", 403)
    if u["disabled"]:
        raise SSOError("account disabled", 403)
    with db.conn() as c:
        if link:
            c.execute("UPDATE sso_identities SET last_login=? WHERE issuer=? AND subject=?", (db.now(), issuer, sub))
        else:
            c.execute("INSERT INTO sso_identities (issuer, subject, user_id, org_id, created, last_login)"
                      " VALUES (?,?,?,?,?,?)", (issuer, sub, u["id"], org_id, db.now(), db.now()))
    if created:
        auth.audit(u, "user_provisioned_sso", u["id"], {"email": email, "role": u["role"], "issuer": issuer})
    from . import mail                         # the welcome email: a just-in-time user now, a SCIM-provisioned user
    if created:                                # at their first single sign-on (once per user: dedupe key)
        mail.welcome(u, "sso")
    elif link is None:
        with db.conn() as c:
            scim_user = c.execute("SELECT 1 FROM scim_users WHERE user_id=? AND deleted=0", (u["id"],)).fetchone()
        if scim_user:
            mail.welcome(u, "scim")
    return u


def test(org_id: str) -> dict:
    """Fetch and check the discovery document and the JWKS (the 'Test' button of the settings page)."""
    cfg = config(org_id)
    if not cfg["issuer"]:
        raise SSOError("save the issuer first")
    doc = discovery(cfg["issuer"])
    keys = _cached(doc["jwks_uri"], "JWKS").get("keys", [])
    return {"ok": True, "issuer": doc["issuer"], "authorization_endpoint": doc["authorization_endpoint"],
            "token_endpoint": doc["token_endpoint"], "signing_keys": len([k for k in keys if isinstance(k, dict)]),
            "algorithms": doc.get("id_token_signing_alg_values_supported", [])}
