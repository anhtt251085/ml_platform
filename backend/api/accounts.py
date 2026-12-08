# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform API: auth."""

from __future__ import annotations

from fastapi import Depends, HTTPException, Request, Response
from pydantic import BaseModel
from .. import auth, commercial, config, db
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
    response.set_cookie("sai_session", token, httponly=True, samesite="lax", secure=_secure(request),
                        max_age=auth.SESSION_S)


@app.post("/api/auth/login")
def login(body: LoginIn, response: Response, request: Request):
    """Password sign-in. With two-factor sign-in on (or required by the organisation) the answer is a second-step
    ticket instead of a session: {"mfa_required": true, "mfa_token"} -> POST /api/auth/2fa, or
    {"mfa_enrol_required": true, "mfa_token"} -> POST /api/auth/2fa/enrol and /api/auth/2fa/enrol/confirm."""
    try:
        r = auth.login(body.email, body.password, request.client.host if request.client else None)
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


@app.post("/api/me/password")
def change_password(body: PasswordIn, request: Request, u: dict = Depends(auth.session_only)):
    try:
        auth.verify_password(u["email"], body.old, request.client.host if request.client else None)
        if len(body.new) < 8:
            raise ValueError("password must have at least 8 characters")
    except (PermissionError, ValueError) as e:
        _bad(e)
    with db.conn() as c:     # new password; every other session of this user is signed out
        c.execute("UPDATE users SET pw_hash=? WHERE id=?", (auth.hash_pw(body.new), u["id"]))
        c.execute("DELETE FROM sessions WHERE user_id=? AND token_hash<>?", (u["id"], auth._th(u["token"])))
    auth.audit(u, "password_changed")
    return {"ok": True}
