# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform API: admin."""

from __future__ import annotations

from fastapi import Depends, HTTPException
from pydantic import BaseModel
from .. import auth, commercial, config, db, pipeline, ratelimit
from ..web import _bad, app

# ---- admin -------------------------------------------------------------------------------------------------------
class OrgIn(BaseModel):
    name: str
    tier: str = "free"


class UserIn(BaseModel):
    email: str
    name: str
    role: str = "engineer"
    password: str
    org_id: str | None = None


@app.get("/api/admin/orgs")
def admin_orgs(u: dict = Depends(auth.require("org_admin"))):
    rows = auth.orgs() if auth.has(u, "platform_admin") else [auth.org(u["org_id"])]
    for r in rows:
        r["usage"] = auth.usage(r["id"])
        r["deployment"] = commercial.settings(r["id"])["deployment"]
        r.pop("branding", None)
        r["users"] = len(auth.users(r["id"]))
    return rows


@app.post("/api/admin/orgs")
def admin_org_create(body: OrgIn, u: dict = Depends(auth.require("platform_admin"))):
    if config.MODE == "single":
        raise HTTPException(400, "single-organisation install: organisations are fixed")
    try:
        o = auth.create_org(body.name, body.tier)
    except ValueError as e:
        _bad(e)
    auth.audit(u, "org_created", o["id"], {"tier": body.tier})
    return o


@app.post("/api/admin/orgs/{oid}/tier")
def admin_org_tier(oid: str, body: dict, u: dict = Depends(auth.require("platform_admin"))):
    try:
        auth.set_tier(oid, body.get("tier", ""))
    except ValueError as e:
        _bad(e)
    auth.audit(u, "tier_changed", oid, {"tier": body.get("tier")})
    return auth.org(oid)


@app.post("/api/admin/orgs/{oid}/deployment")
def admin_org_deployment(oid: str, body: dict, u: dict = Depends(auth.require("platform_admin"))):
    try:
        commercial.set_deployment(oid, body.get("model", "none"), body.get("units"), body.get("contract"))
    except ValueError as e:
        _bad(e)
    auth.audit(u, "deployment_rights_set", oid, body)
    return commercial.settings(oid)["deployment"]


@app.get("/api/plan")
def plan_usage(u: dict = Depends(auth.current)):
    plan = commercial.plan_of(u)
    return {"plan": plan, "usage": commercial.counts(u["org_id"]), "plans": commercial.PLANS,
            "deployment": commercial.settings(u["org_id"])["deployment"], "metered": auth.usage(u["org_id"]),
            "quotas": commercial.quota_status(u["org_id"], plan["tier"]), "allowances": commercial.ALLOWANCES,
            "quota_exempt": bool(u.get("staff"))}


@app.put("/api/org/brand")
def org_brand(body: dict, u: dict = Depends(auth.require("org_admin"))):
    b = commercial.set_brand(u["org_id"], body)
    auth.audit(u, "branding_changed", u["org_id"], b)
    return b


@app.get("/api/signing/public-key")
def signing_key():
    return {"key_id": commercial.key_id(), "algorithm": "Ed25519", "public_key_pem": commercial.public_key_pem()}


@app.get("/api/admin/users")
def admin_users(u: dict = Depends(auth.require("org_admin"))):
    return auth.users(auth.scope(u))


@app.post("/api/admin/users", dependencies=[Depends(ratelimit.per_user("user_create"))])
def admin_user_create(body: UserIn, u: dict = Depends(auth.require("org_admin"))):
    org_id = body.org_id if auth.has(u, "platform_admin") and body.org_id else u["org_id"]
    if not auth.org(org_id):
        raise HTTPException(400, "unknown organisation")
    try:
        nu = auth.create_user(org_id, body.email, body.name, body.role, body.password)
    except ValueError as e:
        _bad(e)
    auth.audit(u, "user_created", nu["id"], {"email": nu["email"], "role": nu["role"], "org": org_id})
    from .. import mail
    mail.welcome(nu, "admin")                  # queued (never sent here); nothing when email is off
    return nu


@app.post("/api/admin/users/{uid}/disable")
def admin_user_disable(uid: str, u: dict = Depends(auth.require("org_admin"))):
    t = auth.user(uid)
    if not t or not auth.can_see(u, t["org_id"]) or uid == u["id"]:
        raise HTTPException(404, "unknown user")
    cut = auth.cut_access(uid, disable=True)          # sessions, API tokens, pending second steps: all at once
    auth.audit(u, "user_disabled", uid, cut)
    return {"ok": True, **cut}


@app.get("/api/admin/audit")
def admin_audit(u: dict = Depends(auth.require("org_admin"))):
    return auth.audit_log(auth.scope(u))


@app.get("/api/admin/agents")
def admin_agents(u: dict = Depends(auth.require("farm_admin"))):
    return auth.agents()


@app.post("/api/admin/agents", dependencies=[Depends(ratelimit.per_user("credential"))])
def admin_agent_create(body: dict, u: dict = Depends(auth.require("farm_admin"))):
    a, token = auth.create_agent(body.get("name") or "lab agent", (body.get("partner") or "").strip()[:80] or None)
    auth.audit(u, "agent_created", a["id"], {"name": a["name"]})
    return {**a, "token": token, "note": "shown once; store it on the lab PC"}


@app.post("/api/admin/agents/{aid}/disable")
def admin_agent_disable(aid: str, u: dict = Depends(auth.require("farm_admin"))):
    auth.disable_agent(aid)
    auth.audit(u, "agent_disabled", aid)
    return {"ok": True}


class RotateIn(BaseModel):
    overlap_hours: float | None = None        # how long the current token keeps working (default: the platform's)


@app.post("/api/admin/agents/{aid}/rotate", dependencies=[Depends(ratelimit.per_user("credential"))])
def admin_agent_rotate(aid: str, body: RotateIn | None = None, u: dict = Depends(auth.require("farm_admin"))):
    """A new token for a lab agent; the current one keeps working for the overlap so the lab PC can be switched."""
    try:
        r, token = auth.rotate_machine_token("agents", aid, body.overlap_hours if body else None)
    except LookupError:
        raise HTTPException(404, "unknown agent") from None
    except ValueError as e:
        _bad(e)
    auth.audit(u, "agent_token_rotated", aid, {"previous_token_until": r["previous_token_until"], "by": "admin"})
    return {**r, "token": token,
            "note": "shown once; put it in the agent's token file (or SAI_AGENT_TOKEN) before the old one stops working"}


class ResetPasswordIn(BaseModel):
    password: str


@app.post("/api/admin/users/{uid}/password")
def admin_user_password(uid: str, body: ResetPasswordIn, u: dict = Depends(auth.require("org_admin"))):
    """An admin sets a new password for a member (forgotten password, suspected compromise): every session, API token
    and pending second-step sign-in of that user ends at once."""
    if u.get("api_token"):
        raise HTTPException(403, "API tokens cannot manage credentials or security settings; sign in")
    t = auth.user(uid)
    if not t or not auth.can_see(u, t["org_id"]) or uid == u["id"]:
        raise HTTPException(404, "unknown user")
    try:
        auth.set_password(uid, body.password)
    except ValueError as e:
        _bad(e)
    cut = auth.cut_access(uid)
    auth.audit(u, "password_reset_by_admin", uid, cut)
    return {"ok": True, **cut}


@app.get("/api/admin/queue")
def admin_queue(u: dict = Depends(auth.require("platform_admin"))):
    from .. import retention
    return {**pipeline.queue_stats(), "retention": db.get_setting("retention_last"),
            "retention_days": retention.RETENTION_DAYS, "upload_ttl_days": retention.UPLOAD_TTL_DAYS}


@app.post("/api/admin/retention")
def admin_retention(u: dict = Depends(auth.require("platform_admin"))):
    from .. import retention
    r = retention.sweep()
    auth.audit(u, "retention_sweep", "", {"freed_bytes": r["freed_bytes"], "removed": r["removed"]})
    return r


@app.post("/api/admin/queue/pause")
def admin_queue_pause(body: dict, u: dict = Depends(auth.require("platform_admin"))):
    pipeline.pause_workers(bool(body.get("paused")))
    auth.audit(u, "queue_paused" if body.get("paused") else "queue_resumed")
    return pipeline.queue_stats()
