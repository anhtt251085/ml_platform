# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Personal API tokens for CI and scripts: `Authorization: Bearer sai_pat_...`.

A token belongs to one user, has a name, scopes and an expiry (at most a year), records when and from where it was
last used, and can be revoked. Only its SHA-256 is stored; the token is shown once. A request made with a token acts
as its user — the role checks of every route still apply, so a token never does more than the user's own role — and
is further limited to the token's scopes:

  read               GET requests (projects, datasets, jobs, reports, catalog ...)
  jobs:write         create and control projects, jobs, AutoML studies, multi-model and board runs
  datasets:write     upload, import and change datasets and recordings
  packages:download  download compiled packages / models (still subject to the manager approval) and request it
  audit:read         the organisation's audit log and its export (organisation admins only)

Tokens never reach credential and security settings (password, 2FA, tokens, SSO, sign-out), the admin console
(except audit:read) or the sign-in routes. Every request with a token that changes something (any method other than
GET / HEAD / OPTIONS) is written to the audit log as `api_token_used`. A disabled user's tokens stop working at once (SCIM de-provisioning
also revokes them), and the organisation's IP allowlist (backend/ipallow.py) applies to tokens as to sessions.
"""

from __future__ import annotations

import re
import secrets
import uuid

from fastapi import HTTPException, Request

from . import auth, db

SCOPES = {
    "read": "Read projects, datasets, jobs and reports",
    "jobs:write": "Create and control projects, jobs, AutoML studies and board runs",
    "datasets:write": "Upload, import and change datasets and recordings",
    "packages:download": "Download compiled packages and models (manager approval still applies)",
    "audit:read": "Read and export the organisation's audit log (organisation admins)",
}
MAX_DAYS, DEFAULT_DAYS, MAX_PER_USER = 365, 90, 50
SAFE = ("GET", "HEAD", "OPTIONS")

# path rules, first match wins: (method set or None for any, regex, scope or None = never with a token)
_RULES: list[tuple[tuple | None, re.Pattern, str | None]] = [(m, re.compile(p), s) for m, p, s in [
    (None, r"^/api/(auth|me/(password|tokens|2fa|security))(/|$)", None),
    (None, r"^/api/org/(security|sso|saml|scim|ip-allowlist)(/|$)", None),
    (SAFE, r"^/api/admin/audit(/export)?$", "audit:read"),
    (None, r"^/api/admin(/|$)", None),
    (SAFE, r"^/api/jobs/[^/]+/download/(package\.zip|model\.onnx)$", "packages:download"),
    (SAFE, r"^/api/automl/studies/[^/]+/c-package\.zip$", "packages:download"),
    (("POST",), r"^/api/packages/[^/]+/request$", "packages:download"),
    (None, r"^/api/packages/[^/]+/(approve|reject|revoke)$", None),      # decisions are people's, not CI's
    (SAFE, r"^/api/", "read"),
    (None, r"^/api/(projects|jobs|automl|multimodel|boards/runs|benchmarks/run)(/|$)", "jobs:write"),
    (None, r"^/api/(datasets|recordings|connectors/[^/]+/import)(/|$)", "datasets:write"),
]]


def required_scope(method: str, path: str) -> str | None:
    """The scope a token needs for this request; None: tokens may not make it."""
    for methods, rx, scope in _RULES:
        if (methods is None or method in methods) and rx.search(path):
            return scope
    return None


def _clean_scopes(u: dict, scopes) -> list[str]:
    out = sorted({str(s) for s in (scopes or [])})
    if not out:
        raise ValueError("choose at least one scope")
    bad = [s for s in out if s not in SCOPES]
    if bad:
        raise ValueError(f"unknown scope(s): {', '.join(bad)}; scopes are {', '.join(SCOPES)}")
    if "audit:read" in out and not auth.has(u, "org_admin"):
        raise ValueError(f"your role ({u['role']}) cannot read the audit log, so a token cannot either")
    return out


def create(u: dict, name: str, scopes, days: int | None = DEFAULT_DAYS) -> tuple[dict, str]:
    name = (name or "").strip()[:80]
    if not name:
        raise ValueError("give the token a name (what uses it, e.g. 'nightly CI')")
    scopes = _clean_scopes(u, scopes)
    try:
        days = int(days if days is not None else DEFAULT_DAYS)
    except (TypeError, ValueError):
        raise ValueError("expiry must be a number of days") from None
    if not 1 <= days <= MAX_DAYS:
        raise ValueError(f"expiry must be 1 to {MAX_DAYS} days")
    with db.conn() as c:
        n = c.execute("SELECT COUNT(*) FROM api_tokens WHERE user_id=? AND revoked IS NULL AND expires>?",
                      (u["id"], db.now())).fetchone()[0]
    if n >= MAX_PER_USER:
        raise ValueError(f"at most {MAX_PER_USER} active tokens per user; revoke unused ones")
    tid = "tok_" + uuid.uuid4().hex[:10]
    token = "sai_pat_" + secrets.token_urlsafe(32)
    now = db.now()
    with db.conn() as c:
        c.execute("INSERT INTO api_tokens (id, user_id, org_id, name, token_hash, prefix, scopes, created, expires,"
                  " last_used, last_ip, revoked) VALUES (?,?,?,?,?,?,?,?,?,NULL,NULL,NULL)",
                  (tid, u["id"], u["org_id"], name, auth._th(token), token[:12], db.j(scopes), now,
                   now + days * 86400))
    return get(tid), token


def _pub(r) -> dict:
    r = db.row(r)
    r.pop("token_hash", None)
    r["scopes"] = db.uj(r["scopes"], [])
    r["active"] = not r["revoked"] and r["expires"] > db.now()
    return r


def get(tid: str) -> dict | None:
    with db.conn() as c:
        r = c.execute("SELECT * FROM api_tokens WHERE id=?", (tid,)).fetchone()
    return _pub(r) if r else None


def list_for(uid: str) -> list[dict]:
    with db.conn() as c:
        return [_pub(r) for r in c.execute("SELECT * FROM api_tokens WHERE user_id=? ORDER BY created DESC", (uid,))]


def list_org(org_id: str | None) -> list[dict]:
    q = "SELECT t.*, u.email FROM api_tokens t LEFT JOIN users u ON u.id = t.user_id"
    with db.conn() as c:
        rows = (c.execute(q + " WHERE t.org_id=? ORDER BY t.created DESC", (org_id,)) if org_id
                else c.execute(q + " ORDER BY t.created DESC"))
        return [_pub(r) for r in rows]


def revoke(tid: str):
    with db.conn() as c:
        c.execute("UPDATE api_tokens SET revoked=? WHERE id=? AND revoked IS NULL", (db.now(), tid))


def authenticate(token: str, request: Request) -> dict:
    """auth.current for `Bearer sai_pat_...`: the token's user, limited to the token's scopes."""
    with db.conn() as c:
        r = db.row(c.execute("SELECT * FROM api_tokens WHERE token_hash=?", (auth._th(token),)).fetchone())
    if not r or r["revoked"] or r["expires"] < db.now():
        raise HTTPException(401, "API token unknown, expired or revoked")
    u = auth.user(r["user_id"])
    if not u or u["disabled"]:
        raise HTTPException(401, "account disabled")
    from . import ipallow
    ip = ipallow.client_ip(request)
    try:
        ipallow.check(u, ipallow.get(u["org_id"]), ip)
    except PermissionError as e:
        raise HTTPException(403, str(e)) from None
    scopes = db.uj(r["scopes"], [])
    method, path = request.method.upper(), request.url.path
    need = required_scope(method, path)
    if need is None or need not in scopes:
        raise HTTPException(403, f"this API token cannot {method} {path}"
                                 + (f" (needs the {need} scope)" if need else " (sign in for this)"))
    client = str(ip) if ip is not None else (request.client.host if request.client else None)
    with db.conn() as c:
        c.execute("UPDATE api_tokens SET last_used=?, last_ip=? WHERE id=?", (db.now(), client, r["id"]))
    ctx = {**auth.context(u, ""), "api_token": r["id"], "scopes": scopes}
    if method not in SAFE:
        auth.audit(ctx, "api_token_used", r["id"], {"method": method, "path": path, "scope": need,
                                                    "token": r["name"], "ip": client})
    return ctx
