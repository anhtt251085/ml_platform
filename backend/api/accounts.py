# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform API: auth."""

from __future__ import annotations

from fastapi import Depends, HTTPException, Request, Response
from pydantic import BaseModel
from .. import auth, commercial, config, db, ipallow, ratelimit
from ..web import _bad, app

# ---- auth --------------------------------------------------------------------------------------------------------
class LoginIn(BaseModel):
    email: str
    password: str


@app.get("/api/health")
def health():
    return {"ok": True, "version": config.PLATFORM_VERSION, "schema": db.version(), "mode": config.MODE}


def _secure(request: Request) -> bool:
    if config.COOKIE_SECURE in ("1", "true", "yes"):
        return True
    if config.COOKIE_SECURE in ("0", "false", "no"):
        return False
    return request.url.scheme == "https"


def set_session_cookie(response: Response, request: Request, token: str):
    """A new session's cookie. Every sign-in (password, second step, OIDC, SAML) mints a fresh random id with
    auth.new_session and never promotes an id the browser already held, so a planted id cannot become a signed-in
    one (no session fixation)."""
    response.set_cookie("sai_session", token, httponly=True, samesite="lax", secure=_secure(request),
                        max_age=auth.SESSION_S, path="/")


@app.post("/api/auth/login", dependencies=[Depends(ratelimit.per_client("login", "sign-in attempts"))])
def login(body: LoginIn, response: Response, request: Request):
    """Password sign-in. With two-factor sign-in on (or required by the organisation) the answer is a second-step
    ticket instead of a session: {"mfa_required": true, "mfa_token"} -> POST /api/auth/2fa, or
    {"mfa_enrol_required": true, "mfa_token"} -> POST /api/auth/2fa/enrol and /api/auth/2fa/enrol/confirm."""
    try:
        r = auth.login(body.email, body.password, ipallow.client_str(request))
    except auth.Throttled as e:
        auth.audit(None, "login_throttled", body.email.strip().lower()[:200], {"ip": ipallow.client_str(request)})
        raise ratelimit.too_many(e.retry_after, "failed sign-ins") from None
    except PermissionError as e:
        auth.audit(None, "login_failed", body.email.lower())
        raise HTTPException(401, str(e)) from None
    if "token" not in r:
        u = auth.user(r.pop("user_id"))
        auth.audit(u, "login_password_ok", u["id"], {"second_step": "verify" if r.get("mfa_required") else "enrol"})
        return r
    set_session_cookie(response, request, r["token"])
    auth.audit(r["user"], "login")
    return {"user": r["user"], "token": r["token"]}


@app.post("/api/auth/logout")
def logout(response: Response, u: dict = Depends(auth.current)):
    auth.logout(u["token"])
    response.delete_cookie("sai_session")
    return {"ok": True}


@app.get("/api/me")
def me(u: dict = Depends(auth.current)):
    perms = auth.perms(u)
    s = commercial.settings(u["org_id"])
    return {**{k: v for k, v in u.items() if k != "token"}, "perms": perms, "mode": config.MODE,
            "brand": {"product_name": config.BRAND_NAME, **s["brand"]}, "plan": commercial.plan_of(u),
            "deployment": s["deployment"]}


class PasswordIn(BaseModel):
    old: str
    new: str
    revoke_tokens: bool = True      # also revoke the user's API tokens (the default: a new password often means a leak)


@app.post("/api/me/password")
def change_password(body: PasswordIn, request: Request, u: dict = Depends(auth.session_only)):
    """A new password signs the user out everywhere else and, unless `revoke_tokens` is false, revokes their personal
    API tokens (anyone who had the password could have made one)."""
    ratelimit.enforce("password", u["id"], "password changes")
    try:
        auth.verify_password(u["email"], body.old, ipallow.client_str(request))
        auth.set_password(u["id"], body.new)
    except auth.Throttled as e:
        raise ratelimit.too_many(e.retry_after, "failed attempts") from None
    except (PermissionError, ValueError) as e:
        _bad(e)
    ended = auth.end_other_sessions(u["id"], u["token"])
    revoked = auth.revoke_api_tokens(u["id"]) if body.revoke_tokens else 0
    auth.audit(u, "password_changed", u["id"], {"other_sessions_ended": ended, "api_tokens_revoked": revoked})
    return {"ok": True, "other_sessions_ended": ended, "api_tokens_revoked": revoked}
