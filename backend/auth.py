# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Identity: organisations, users, roles, sessions, lab-agent tokens, audit log, usage metering.

Roles (every organisation has the same four; the SAI organisation's admins are the platform admins)
  engineer    projects, datasets, jobs, board runs; requests compiled-package downloads. No research pages.
  researcher  + Model Studio and Plan Explorer (fit checks, model analysis); in the SAI organisation also pool
              templates, drafts and publishing
  manager     + research pages; approves or rejects compiled-package downloads (never their own request)
  admin       everything in the organisation, including the Admin console (users, audit, branding); in the SAI
              organisation also every organisation, the board farm, lab agents, the job queue and retention
Legacy role names are accepted and mapped: platform_admin / org_admin -> admin, member / lab -> engineer.

Org tiers (commercial edition, M6): free (pool, fit check, estimates; no package download), standard, professional.
Passwords: scrypt. Sessions: random 32-byte tokens, only their SHA-256 is stored; they end 7 days after sign-in and
(round 20) after SAI_PLATFORM_SESSION_IDLE_MINUTES (default 12 h; an organisation may set less) without activity. Enterprise access (docs/ENTERPRISE.md):
single sign-on per organisation (backend/sso.py) maps an ID token to a user and calls `new_session`; a TOTP second
step (backend/mfa.py) sits between the password and the session; personal API tokens (backend/apitokens.py) are
accepted as `Authorization: Bearer sai_pat_...` by `current`, limited to their scopes and to the user's role.
Round 18: SAML 2.0 sign-in (backend/saml.py) next to OIDC, SCIM 2.0 provisioning (backend/scim.py), and the
organisation IP allowlist (backend/ipallow.py), checked by `current` for sessions and API tokens and at every sign-in.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import time
import uuid

from fastapi import Depends, Header, HTTPException, Request

from . import config, db

ROLES = ("engineer", "researcher", "manager", "admin")
LEGACY_ROLES = {"platform_admin": "admin", "org_admin": "admin", "member": "engineer", "lab": "engineer"}
TIERS = ("free", "standard", "professional")
SESSION_S = 7 * 24 * 3600
PLATFORM_ORG = "org_sai"

# permission -> (roles that have it, only inside the SAI organisation?)
PERMS = {
    "research": (("researcher", "manager", "admin"), False),   # Model Studio + Plan Explorer pages, fit checks
    "studio": (("researcher", "admin"), True),                 # pool templates and drafts
    "publish": (("researcher", "admin"), True),                # publish to the pool, base weights, benchmarks
    "approve": (("manager", "admin"), False),                  # approve compiled-package downloads
    "org_admin": (("admin",), False),                          # Admin console of the organisation
    "farm_admin": (("admin",), True),                          # board farm, lab agents, regression
    "platform_admin": (("admin",), True),                      # every organisation, queue, retention
}


def norm_role(role: str) -> str:
    role = LEGACY_ROLES.get(role, role)
    if role not in ROLES:
        raise ValueError(f"role must be one of {', '.join(ROLES)}")
    return role


def has(u: dict, perm: str) -> bool:
    roles, platform_only = PERMS[perm]
    return u.get("role") in roles and (not platform_only or u.get("org_id") == PLATFORM_ORG)


def perms(u: dict) -> dict:
    return {k: has(u, k) for k in PERMS}


def hash_pw(pw: str) -> str:
    salt = os.urandom(16)
    h = hashlib.scrypt(pw.encode(), salt=salt, n=2 ** 14, r=8, p=1, dklen=32)
    return f"scrypt${salt.hex()}${h.hex()}"


def check_pw(pw: str, stored: str | None) -> bool:
    try:
        _, salt, h = (stored or "").split("$")
    except ValueError:
        return False
    got = hashlib.scrypt(pw.encode(), salt=bytes.fromhex(salt), n=2 ** 14, r=8, p=1, dklen=32)
    return hmac.compare_digest(got.hex(), h)


def _th(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


# ---- orgs & users ------------------------------------------------------------------------------------------------
def create_org(name: str, tier: str = "free", oid: str | None = None) -> dict:
    if tier not in TIERS:
        raise ValueError(f"tier must be one of {TIERS}")
    oid = oid or "org_" + uuid.uuid4().hex[:10]
    with db.conn() as c:
        c.execute("INSERT INTO orgs (id, name, tier, created, branding) VALUES (?,?,?,?,?)",
                  (oid, name, tier, db.now(), None))
    return org(oid)


def org(oid: str) -> dict | None:
    with db.conn() as c:
        r = db.row(c.execute("SELECT * FROM orgs WHERE id=?", (oid,)).fetchone())
    if r:
        r["branding"] = db.uj(r["branding"], {})
    return r


def orgs() -> list[dict]:
    with db.conn() as c:
        return [db.row(r) for r in c.execute("SELECT id, name, tier, created FROM orgs ORDER BY created")]


def set_tier(oid: str, tier: str):
    if tier not in TIERS:
        raise ValueError(f"tier must be one of {TIERS}")
    with db.conn() as c:
        c.execute("UPDATE orgs SET tier=? WHERE id=?", (tier, oid))


NO_PASSWORD = "!sso"        # a user provisioned by single sign-on: no password can match this hash


def create_user(org_id: str, email: str, name: str, role: str, password: str | None) -> dict:
    """`password=None`: an SSO-provisioned account without a usable password (signs in through its IdP only)."""
    role = norm_role(role)
    if password is not None and len(password) < 8:
        raise ValueError("password must have at least 8 characters")
    uid = "usr_" + uuid.uuid4().hex[:10]
    try:
        with db.conn() as c:
            c.execute("INSERT INTO users (id, org_id, email, name, role, pw_hash, created, disabled)"
                      " VALUES (?,?,?,?,?,?,?,0)", (uid, org_id, email.strip().lower(), name, role,
                                                    hash_pw(password) if password is not None else NO_PASSWORD,
                                                    db.now()))
    except Exception:
        raise ValueError("a user with this email exists") from None
    return user(uid)


def user(uid: str) -> dict | None:
    with db.conn() as c:
        r = db.row(c.execute("SELECT id, org_id, email, name, role, created, disabled FROM users WHERE id=?",
                             (uid,)).fetchone())
    return r


def users(org_id: str | None = None) -> list[dict]:
    with db.conn() as c:
        q = "SELECT id, org_id, email, name, role, created, disabled FROM users"
        return [db.row(r) for r in (c.execute(q + " WHERE org_id=? ORDER BY created", (org_id,)) if org_id
                                     else c.execute(q + " ORDER BY created"))]


FAIL_WINDOW_S, FAIL_MAX = 15 * 60, 10
FAIL_ROWS_MAX = 100_000            # the throttle table stays bounded (oldest rows dropped)
_DUMMY_HASH = hash_pw(secrets.token_urlsafe(16))      # unknown accounts cost one scrypt too (no timing oracle)


def _fail_key(email: str, client: str | None) -> str:
    """Failures count per account *and* client address: a stranger failing from elsewhere cannot lock a victim out."""
    return hashlib.sha256(f"{email}\n{client or '-'}".encode()).hexdigest()


def throttled(key: str, max_fails: int = FAIL_MAX) -> bool:
    """True when `key` has max_fails failures in the current window (the DB-backed throttle shared by every process)."""
    with db.conn() as c:
        n = c.execute("SELECT COUNT(*) FROM login_failures WHERE key=? AND ts>?",
                      (key, time.time() - FAIL_WINDOW_S)).fetchone()[0]
    return n >= max_fails


def record_failure(key: str):
    now = time.time()
    with db.conn() as c:
        c.execute("INSERT INTO login_failures (key, ts) VALUES (?,?)", (key, now))
        c.execute("DELETE FROM login_failures WHERE ts<?", (now - FAIL_WINDOW_S,))
        if c.execute("SELECT COUNT(*) FROM login_failures").fetchone()[0] > FAIL_ROWS_MAX:
            c.execute("DELETE FROM login_failures WHERE ts < (SELECT ts FROM login_failures ORDER BY ts DESC"
                      " LIMIT 1 OFFSET ?)", (FAIL_ROWS_MAX // 2,))


def clear_failures(key: str):
    with db.conn() as c:
        c.execute("DELETE FROM login_failures WHERE key=?", (key,))


class Throttled(PermissionError):
    """Too many failed sign-ins: the API answers 429 with Retry-After."""

    def __init__(self, msg: str, retry_after: int):
        super().__init__(msg)
        self.retry_after = retry_after


def _client_subject(client: str | None) -> str:
    """The per-client key of backend/ratelimit.py for an address string (IPv6 by /64)."""
    import ipaddress
    try:
        ip = ipaddress.ip_address(client or "")
    except ValueError:
        return "unknown"
    return str(ipaddress.ip_network(f"{ip}/64", strict=False)) if ip.version == 6 else str(ip)


def verify_password(email: str, password: str, client: str | None = None) -> dict:
    """Check credentials without creating a session. Throttled: FAIL_MAX failures per (email, client address) per
    FAIL_WINDOW_S, and ratelimit's `login_fail_ip` failures per client address across accounts (password spraying),
    both counted in the database (shared by every API process and machine)."""
    from . import ratelimit
    email = email.strip().lower()
    key = _fail_key(email, client)
    if throttled(key):
        raise Throttled("too many failed sign-ins; try again in 15 minutes", FAIL_WINDOW_S)
    ip_subject = _client_subject(client)
    wait, ticket = ratelimit.acquire("login_fail_ip", ip_subject)      # a failure slot, reserved atomically
    if wait is not None:
        raise Throttled(f"too many failed sign-ins from your network; try again in {wait} s", wait)
    with db.conn() as c:
        r = db.row(c.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone())
    ok = check_pw(password, r["pw_hash"] if r else _DUMMY_HASH)     # always one scrypt
    if not r or r["disabled"] or not ok:
        record_failure(key)
        raise PermissionError("wrong email or password")
    ratelimit.release("login_fail_ip", ip_subject, ticket)            # not a failure: the slot goes back
    clear_failures(key)
    return r


# ---- organisation security policy ---------------------------------------------------------------------------------
def security(org_id: str | None) -> dict:
    """The organisation's policy: require_2fa, sso_required, and whether single sign-on (OIDC or SAML) is enabled."""
    r = None
    if org_id:
        with db.conn() as c:
            r = db.row(c.execute("SELECT require_2fa, sso_required, sso_kind, sso_enabled, saml_enabled,"
                                 " session_idle_minutes FROM org_security WHERE org_id=?", (org_id,)).fetchone())
    r = r or {}
    oidc, saml = bool(r.get("sso_enabled")), bool(r.get("saml_enabled"))
    return {"require_2fa": bool(r.get("require_2fa")), "sso_required": bool(r.get("sso_required")),
            "sso_kind": r.get("sso_kind"), "sso_enabled": oidc or saml, "oidc_enabled": oidc, "saml_enabled": saml,
            "session_idle_minutes": r.get("session_idle_minutes") or None,
            "platform_idle_minutes": int(config.SESSION_IDLE_MINUTES) or None,
            "effective_idle_minutes": round(idle_seconds(r.get("session_idle_minutes")) / 60) or None}


IDLE_MIN_MINUTES = 5


def idle_seconds(org_minutes) -> float:
    """The idle timeout of a session in seconds (0: none): the platform's, or the organisation's when stricter."""
    vals = [float(v) * 60 for v in (config.SESSION_IDLE_MINUTES, org_minutes) if v]
    return min(vals) if vals else 0.0


def set_policy(org_id: str, by: str, require_2fa: bool | None = None, sso_required: bool | None = None,
               session_idle_minutes: int | None = None) -> dict:
    """`session_idle_minutes`: the organisation's idle timeout (5 minutes to 7 days; 0 clears it). It can only make
    the platform's SAI_PLATFORM_SESSION_IDLE_MINUTES stricter, never longer."""
    cur = security(org_id)
    if sso_required and not cur["sso_enabled"]:
        raise ValueError("configure and enable single sign-on before requiring it")
    if sso_required and not cur["sso_required"]:
        from . import ssodomains
        if not ssodomains.usable_domains(org_id):
            raise ValueError("verify an email domain of your single sign-on (DNS TXT record) before requiring it")
    idle = cur["session_idle_minutes"]
    if session_idle_minutes is not None:
        try:
            idle = int(session_idle_minutes)
        except (TypeError, ValueError):
            raise ValueError("the idle timeout is a number of minutes") from None
        if idle and not IDLE_MIN_MINUTES <= idle <= 7 * 24 * 60:
            raise ValueError(f"the idle timeout must be {IDLE_MIN_MINUTES} minutes to 7 days (0: the platform's)")
        if idle and config.SESSION_IDLE_MINUTES and idle > config.SESSION_IDLE_MINUTES:
            raise ValueError("the idle timeout can only be stricter than the platform's "
                             f"({int(config.SESSION_IDLE_MINUTES)} minutes)")
        idle = idle or None
    with db.conn() as c:
        c.execute("INSERT INTO org_security (org_id, require_2fa, sso_required, session_idle_minutes, updated,"
                  " updated_by) VALUES (?,?,?,?,?,?)"
                  " ON CONFLICT(org_id) DO UPDATE SET require_2fa=excluded.require_2fa,"
                  " sso_required=excluded.sso_required, session_idle_minutes=excluded.session_idle_minutes,"
                  " updated=excluded.updated, updated_by=excluded.updated_by",
                  (org_id, int(cur["require_2fa"] if require_2fa is None else bool(require_2fa)),
                   int(cur["sso_required"] if sso_required is None else bool(sso_required)), idle, db.now(), by))
    return security(org_id)


def password_login_allowed(u: dict) -> bool:
    """SSO required by the organisation disables password sign-in for its members; platform admins are excepted (the
    break-glass path when an identity provider is down)."""
    return has(u, "platform_admin") or not security(u["org_id"])["sso_required"]


def login(email: str, password: str, client: str | None = None) -> dict:
    """Password sign-in. Returns {"token", "user"} (a session), or, when a second factor is due, {"mfa_required":
    True, "mfa_token"} (enrolled user) or {"mfa_enrol_required": True, "mfa_token"} (the organisation requires 2FA
    and the user has none yet): backend/mfa.py creates the session once the second step succeeds."""
    from . import mfa
    from . import ipallow
    r = verify_password(email, password, client)
    if not password_login_allowed(r):
        raise PermissionError("your organisation signs in with single sign-on (SSO): use 'Sign in with SSO'")
    ipallow.check(r, ipallow.get(r["org_id"]), ipallow.parse_ip(client))
    with db.conn() as c:
        c.execute("DELETE FROM sessions WHERE expires<?", (db.now(),))
    if mfa.enabled(r["id"]):
        return {"mfa_required": True, "mfa_token": mfa.challenge(r["id"], "verify"), "user_id": r["id"]}
    if security(r["org_id"])["require_2fa"]:
        return {"mfa_enrol_required": True, "mfa_token": mfa.challenge(r["id"], "enrol"), "user_id": r["id"]}
    return {"token": new_session(r["id"]), "user": user(r["id"])}


def new_session(uid: str) -> str:
    token = secrets.token_urlsafe(32)
    now = db.now()
    with db.conn() as c:
        c.execute("INSERT INTO sessions (token_hash, user_id, created, expires, last_seen) VALUES (?,?,?,?,?)",
                  (_th(token), uid, now, now + SESSION_S, now))
    return token


def logout(token: str):
    with db.conn() as c:
        c.execute("DELETE FROM sessions WHERE token_hash=?", (_th(token),))


def end_other_sessions(uid: str, keep_token: str | None) -> int:
    """Sign the user out everywhere except the session `keep_token` (credential changes: new password, 2FA on)."""
    with db.conn() as c:
        return c.execute("DELETE FROM sessions WHERE user_id=? AND token_hash<>?",
                         (uid, _th(keep_token or ""))).rowcount


def revoke_api_tokens(uid: str) -> int:
    """Revoke every active personal API token of the user (own password change)."""
    with db.conn() as c:
        return c.execute("UPDATE api_tokens SET revoked=? WHERE user_id=? AND revoked IS NULL AND expires>?",
                         (db.now(), uid, db.now())).rowcount


def cut_access(uid: str, disable: bool = False) -> dict:
    """End every way in of a user at once: sessions, API tokens, pending second-step sign-ins (and, with `disable`,
    the account itself). Disabling a user (admin console, SCIM de-provisioning) and an admin's password reset."""
    now = db.now()
    with db.conn() as c:
        if disable:
            c.execute("UPDATE users SET disabled=1 WHERE id=?", (uid,))
        ended = c.execute("DELETE FROM sessions WHERE user_id=?", (uid,)).rowcount
        revoked = c.execute("UPDATE api_tokens SET revoked=? WHERE user_id=? AND revoked IS NULL AND expires>?",
                            (now, uid, now)).rowcount
        c.execute("DELETE FROM mfa_challenges WHERE user_id=?", (uid,))
    return {"sessions_ended": ended, "api_tokens_revoked": revoked}


def set_password(uid: str, password: str):
    if len(password or "") < 8:
        raise ValueError("password must have at least 8 characters")
    with db.conn() as c:
        c.execute("UPDATE users SET pw_hash=? WHERE id=?", (hash_pw(password), uid))


def bootstrap():
    """First start: the SAI organisation and a platform admin. The password comes from SAI_PLATFORM_ADMIN_PASSWORD
    or is generated and written to <data>/ADMIN_PASSWORD (mode 600)."""
    if org(PLATFORM_ORG) is None:
        create_org("SAI", "professional", PLATFORM_ORG)
    if users():
        return
    email = os.environ.get("SAI_PLATFORM_ADMIN_EMAIL", "admin@sai.local")
    pw = os.environ.get("SAI_PLATFORM_ADMIN_PASSWORD") or secrets.token_urlsafe(12)
    create_user(PLATFORM_ORG, email, "Platform admin", "admin", pw)
    if not os.environ.get("SAI_PLATFORM_ADMIN_PASSWORD"):
        p = config.DATA_DIR / "ADMIN_PASSWORD"
        fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            f.write(f"{email}\n{pw}\n")
        print(f"[sai-platform] created {email}; password in {p}")


# ---- request context ---------------------------------------------------------------------------------------------
def _token(request: Request, authorization: str | None) -> str | None:
    if authorization and authorization.startswith("Bearer "):
        return authorization[7:]
    return request.cookies.get("sai_session")


def current(request: Request, authorization: str | None = Header(None)) -> dict:
    token = _token(request, authorization)
    if not token:
        raise HTTPException(401, "sign in required")
    if token.startswith("sai_pat_"):                 # a personal API token (CI): its scopes, never more than the role
        from . import apitokens
        return apitokens.authenticate(token, request)
    th = _th(token)
    with db.conn() as c:                    # session, user, organisation and its IP allowlist in one query
        r = c.execute("SELECT s.expires, s.last_seen, u.id, u.org_id, u.email, u.name, u.role, u.created, u.disabled,"
                      " o.id AS o_id, o.name AS o_name, o.tier AS o_tier, sec.ip_allowlist, sec.session_idle_minutes"
                      " FROM sessions s LEFT JOIN users u ON u.id = s.user_id LEFT JOIN orgs o ON o.id = u.org_id"
                      " LEFT JOIN org_security sec ON sec.org_id = u.org_id"
                      " WHERE s.token_hash=?", (th,)).fetchone()
    now = db.now()
    if not r or r["expires"] < now:
        raise HTTPException(401, "session expired; sign in again",
                            headers={"X-SAI-Session-Ended": "expired"} if r else None)
    if r["id"] is None or r["disabled"]:
        raise HTTPException(401, "account disabled")
    touch_session(th, r["last_seen"], r["session_idle_minutes"], request, now)
    u = {k: r[k] for k in ("id", "org_id", "email", "name", "role", "created", "disabled")}
    if r["ip_allowlist"]:
        from . import ipallow
        try:
            ipallow.check(u, r["ip_allowlist"], ipallow.client_ip(request))
        except PermissionError as e:
            raise HTTPException(403, str(e)) from None
    return context(u, token, {"id": r["o_id"], "name": r["o_name"], "tier": r["o_tier"]})


REFRESH_MAX_S = 300           # last activity is written at most every 5 minutes per session (not on every request)


def _client_idle(request: Request) -> float:
    """Seconds since the user last used the web app, which it sends with every request (X-SAI-Idle), so that a tab
    left open with its background polls does not keep the session alive. Clients without the header (scripts using a
    session token) count every request as activity."""
    try:
        headers = getattr(request, "headers", None)       # internal callers may pass a request-like object
        v = float((headers.get("x-sai-idle") if headers is not None else None) or 0)
    except (TypeError, ValueError):
        return 0.0
    return min(max(v, 0.0), 366 * 86400.0) if v == v else 0.0


def touch_session(th: str, last_seen, org_idle_minutes, request: Request, now: float):
    """The idle timeout: a session without activity for longer than the limit is refused (and deleted); otherwise its
    last activity is recorded, at most every REFRESH_MAX_S (a quarter of the limit when that is shorter), so reads
    do not turn into a database write per request. Sessions from before round 20 (no last_seen) start counting now."""
    idle = idle_seconds(org_idle_minutes)
    if idle and last_seen is not None and now - last_seen > idle:
        with db.conn() as c:
            c.execute("DELETE FROM sessions WHERE token_hash=?", (th,))
        mins = round(idle / 60)
        span = f"{mins // 60} h" if mins >= 60 and mins % 60 == 0 else f"{mins} minutes"
        raise HTTPException(401, f"signed out after {span} without activity; sign in again",
                            headers={"X-SAI-Session-Ended": "idle"})
    active = now - _client_idle(request)
    refresh = min(REFRESH_MAX_S, idle / 4) if idle else REFRESH_MAX_S
    if last_seen is None or active - last_seen > refresh:
        with db.conn() as c:
            c.execute("UPDATE sessions SET last_seen=? WHERE token_hash=? AND (last_seen IS NULL OR last_seen<?)",
                      (active if last_seen is not None else now, th, active))


def context(u: dict, token: str, o: dict | None = None) -> dict:
    """The request's user as every route sees it (`o`: the organisation, when the caller already has it)."""
    o = o if o is not None else (org(u["org_id"]) or {})
    return {**u, "org": {"id": o.get("id"), "name": o.get("name"), "tier": o.get("tier")}, "token": token,
            "staff": u["org_id"] == PLATFORM_ORG}


def session_only(u: dict = Depends(current)) -> dict:
    """Routes that manage credentials (password, 2FA, API tokens, SSO set-up): a signed-in browser session only, never
    an API token."""
    if u.get("api_token"):
        raise HTTPException(403, "API tokens cannot manage credentials or security settings; sign in")
    return u


def require(perm: str):
    def dep(u: dict = Depends(current)) -> dict:
        if not has(u, perm):
            raise HTTPException(403, f"your role ({u['role']}) cannot do this")
        return u
    return dep


def can_see(u: dict, org_id: str | None) -> bool:
    return has(u, "platform_admin") or org_id == u["org_id"] or (org_id is None and u["staff"])


def scope(u: dict) -> str | None:
    """org filter for list queries; None = all orgs (platform admin)."""
    return None if has(u, "platform_admin") else u["org_id"]


# ---- agents ------------------------------------------------------------------------------------------------------
def create_agent(name: str, partner: str | None = None) -> tuple[dict, str]:
    """A lab agent; `partner` marks a lab hosted by a board partner (their boards appear as partner boards)."""
    aid = "agt_" + uuid.uuid4().hex[:8]
    token = "sai_agent_" + secrets.token_urlsafe(32)
    with db.conn() as c:
        c.execute("INSERT INTO agents (id, name, token_hash, created, last_seen, disabled, partner, expires)"
                  " VALUES (?,?,?,?,?,0,?,?)", (aid, name, _th(token), db.now(), None, partner, machine_expiry()))
    return {"id": aid, "name": name, "partner": partner}, token


def agents() -> list[dict]:
    with db.conn() as c:
        rows = [db.row(r) for r in c.execute("SELECT id, name, created, last_seen, disabled, partner, expires,"
                                             " prev_expires, rotated FROM agents ORDER BY created")]
    return [machine_status(r) for r in rows]


def disable_agent(aid: str):
    with db.conn() as c:
        c.execute("UPDATE agents SET disabled=1 WHERE id=?", (aid,))


# ---- machine credentials: lab-agent and VPC-worker tokens (round 20) -----------------------------------------------
# A token expires after config.MACHINE_TOKEN_DAYS. Rotating it (an admin, or the agent / worker itself while its
# token is current) issues a new token and keeps the old one working for config.MACHINE_TOKEN_OVERLAP_HOURS, so a
# running agent switches without downtime. Every authenticated machine request answers with X-SAI-Token-Expires
# (epoch seconds) and, from config.MACHINE_TOKEN_WARN_DAYS before the end, X-SAI-Token-Rotate: due (the clients in
# agent/ and tools/ rotate on their own when they keep their token in a file); a request made with the previous token
# after a rotation gets X-SAI-Token-Rotate: replaced. Tokens from before round 20 get an expiry when first seen.
MACHINE_TABLES = {"agents", "vpc_workers"}
TOKEN_PREFIX = {"agents": "sai_agent_", "vpc_workers": "sai_vpc_"}


def machine_expiry(now: float | None = None) -> float:
    return (now or db.now()) + config.MACHINE_TOKEN_DAYS * 86400


def machine_status(r: dict) -> dict:
    """Expiry fields of an agents / vpc_workers row as the admin console shows them."""
    now = db.now()
    exp = r.get("expires")
    r["expires_in_days"] = None if exp is None else round((exp - now) / 86400, 1)
    r["expiring_soon"] = bool(exp is not None and exp - now < config.MACHINE_TOKEN_WARN_DAYS * 86400)
    r["expired"] = bool(exp is not None and exp < now)
    r["previous_token_until"] = r.get("prev_expires") if (r.get("prev_expires") or 0) > now else None
    r.pop("prev_expires", None)
    return r


def machine_token(table: str, token: str) -> dict | None:
    """The agents / vpc_workers row this token opens, with `which` = "current" or "previous", or None (unknown,
    disabled or expired). Marks the row as seen and puts the expiry headers on the response."""
    assert table in MACHINE_TABLES
    if not token:
        return None
    th, now = _th(token), db.now()
    with db.conn() as c:
        r = db.row(c.execute(f"SELECT * FROM {table} WHERE token_hash=? OR prev_token_hash=?", (th, th)).fetchone())
        if not r or r["disabled"]:
            return None
        which = "current" if hmac.compare_digest(r["token_hash"] or "", th) else "previous"
        if which == "current":
            if r["expires"] is None:                 # a token from before expiry existed: its lifetime starts now
                r["expires"] = machine_expiry(now)
                c.execute(f"UPDATE {table} SET expires=? WHERE id=? AND expires IS NULL", (r["expires"], r["id"]))
            if r["expires"] < now:
                return None
        elif (r["prev_expires"] or 0) < now:
            return None
        c.execute(f"UPDATE {table} SET last_seen=? WHERE id=?", (now, r["id"]))
    r["which"] = which
    hdr = {"X-SAI-Token-Expires": str(int(r["expires"] if which == "current" else r["prev_expires"]))}
    if which == "previous":
        hdr["X-SAI-Token-Rotate"] = "replaced"
    elif r["expires"] - now < config.MACHINE_TOKEN_WARN_DAYS * 86400:
        hdr["X-SAI-Token-Rotate"] = "due"
    from . import httpsec
    httpsec.add_response_headers(hdr)
    return r


def rotate_machine_token(table: str, mid: str, overlap_hours: float | None = None) -> tuple[dict, str]:
    """A new token for an agent / worker; the current one keeps working for the overlap (hours; 0: ends now).
    Returns ({id, expires, previous_token_until}, new token)."""
    assert table in MACHINE_TABLES
    overlap = config.MACHINE_TOKEN_OVERLAP_HOURS if overlap_hours is None else float(overlap_hours)
    if not 0 <= overlap <= 30 * 24:
        raise ValueError("the overlap must be 0 to 720 hours")
    token = TOKEN_PREFIX[table] + secrets.token_urlsafe(32)
    now = db.now()
    with db.conn() as c:
        r = c.execute(f"SELECT token_hash, expires FROM {table} WHERE id=? AND disabled=0", (mid,)).fetchone()
        if not r:
            raise LookupError(mid)
        prev_until = min(now + overlap * 3600, r["expires"] or now + overlap * 3600) if overlap else None
        c.execute(f"UPDATE {table} SET token_hash=?, expires=?, prev_token_hash=?, prev_expires=?, rotated=?"
                  " WHERE id=?", (_th(token), machine_expiry(now), r["token_hash"] if overlap else None, prev_until,
                                 now, mid))
    return {"id": mid, "expires": machine_expiry(now), "previous_token_until": prev_until}, token


def backfill_machine_expiry() -> int:
    """Start-up: tokens from before round 20 get an expiry from now (never instant breakage)."""
    n = 0
    with db.conn() as c:
        for t in sorted(MACHINE_TABLES):
            n += c.execute(f"UPDATE {t} SET expires=? WHERE expires IS NULL", (machine_expiry(),)).rowcount
    return n


def agent_from_token(authorization: str | None, full: bool = False):
    """Per-agent tokens (current, or the previous one during a rotation's overlap); the shared dev token
    (SAI_PLATFORM_AGENT_TOKEN) is accepted only when explicitly enabled. `full`: the agents row, not only its id."""
    token = authorization[7:] if authorization and authorization.startswith("Bearer ") else ""
    r = machine_token("agents", token)
    if r:
        return r if full else r["id"]
    if config.ALLOW_DEV_AGENT_TOKEN and token and hmac.compare_digest(token, config.AGENT_TOKEN):
        return {"id": "dev-agent", "which": "dev"} if full else "dev-agent"
    raise HTTPException(401, "bad agent token")


# ---- audit & usage -----------------------------------------------------------------------------------------------
def audit(u: dict | None, action: str, target: str = "", detail: dict | None = None):
    with db.conn() as c:
        c.execute("INSERT INTO audit VALUES (?,?,?,?,?,?)", (db.now(), (u or {}).get("org_id"), (u or {}).get("id"),
                                                             action, target, db.j(detail)))


def audit_log(org_id: str | None, limit: int = 200) -> list[dict]:
    with db.conn() as c:
        q = "SELECT a.*, u.email FROM audit a LEFT JOIN users u ON u.id = a.user_id"
        rows = (c.execute(q + " WHERE a.org_id=? ORDER BY ts DESC LIMIT ?", (org_id, limit)) if org_id
                else c.execute(q + " ORDER BY ts DESC LIMIT ?", (limit,)))
        out = [db.row(r) for r in rows]
    for r in out:
        r["detail"] = db.uj(r["detail"])
    return out


def audit_for(target: str, org_id: str | None, limit: int = 1000) -> list[dict]:
    """A package's history (requests, decisions, downloads): an indexed query on the target (audit_target_i)."""
    q = ("SELECT a.*, u.email FROM audit a LEFT JOIN users u ON u.id = a.user_id WHERE a.target=?"
         " AND (a.action LIKE 'package!_%' ESCAPE '!' OR a.action='download')")
    args: list = [target]
    if org_id:
        q += " AND a.org_id=?"
        args.append(org_id)
    with db.conn() as c:
        out = [db.row(r) for r in c.execute(q + " ORDER BY a.ts DESC LIMIT ?", (*args, limit))]
    for r in out:
        r["detail"] = db.uj(r["detail"])
    return out


def meter(org_id: str | None, kind: str, qty: float, ref: str = ""):
    with db.conn() as c:
        c.execute("INSERT INTO usage VALUES (?,?,?,?,?)", (db.now(), org_id, kind, float(qty), ref))


def usage(org_id: str | None, since: float = 0) -> dict:
    with db.conn() as c:
        q = "SELECT kind, SUM(qty) AS qty, COUNT(*) AS n FROM usage WHERE ts>=?"
        rows = (c.execute(q + " AND org_id=? GROUP BY kind", (since, org_id)) if org_id
                else c.execute(q + " GROUP BY kind", (since,)))
        return {r["kind"]: {"qty": round(r["qty"], 3), "events": r["n"]} for r in rows}


EXPORT_BATCH = 1000


def audit_rows(org_id: str | None, since: float, until: float, batch: int = EXPORT_BATCH):
    """Every audit row of an organisation (None: all organisations) with since <= ts < until, oldest first, read in
    batches of `batch` rows (one short connection each, constant memory). Rows sharing a timestamp are never split
    across batches, so none is skipped or repeated."""
    q = ("SELECT a.ts, a.org_id, a.user_id, u.email, a.action, a.target, a.detail FROM audit a"
         " LEFT JOIN users u ON u.id = a.user_id WHERE ")
    cond, args = "a.ts>=? AND a.ts<?", [since, until]
    if org_id is not None:
        cond += " AND a.org_id=?"
        args.append(org_id)
    lo, strict = since, False
    while True:
        with db.conn() as c:
            rows = [db.row(r) for r in c.execute(
                q + cond + (" AND a.ts>?" if strict else "") + " ORDER BY a.ts LIMIT ?",
                (*args, *((lo,) if strict else ()), batch))]
            full = len(rows) == batch
            if full:                            # the last timestamp may continue past the batch: take all of it
                edge = rows[-1]["ts"]
                rows = [r for r in rows if r["ts"] != edge]
                rows += [db.row(r) for r in c.execute(q + cond + " AND a.ts=?", (*args, edge))]
        for r in rows:
            r["detail"] = db.uj(r["detail"])
            yield r
        if not full or not rows:
            return
        lo, strict = rows[-1]["ts"], True
