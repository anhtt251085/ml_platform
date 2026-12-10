# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform API: enterprise v2 - SAML 2.0 single sign-on, SCIM 2.0 provisioning, organisation IP allowlist.
See docs/ENTERPRISE.md."""

from __future__ import annotations

from fastapi import Depends, Form, Header, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, RedirectResponse
from pydantic import BaseModel

from .. import auth, config, ipallow, ratelimit, saml, scim, sso
from ..web import _bad, app
from .accounts import set_session_cookie
from .security import _SSO_LIMIT, _sso_call, _sso_fail, _target_org, org_admin_session


def base_url(request: Request) -> str:
    return config.PUBLIC_URL or str(request.base_url).rstrip("/")


# ---- SAML: organisation set-up ------------------------------------------------------------------------------------
@app.get("/api/org/saml")
def org_saml(request: Request, org_id: str | None = None, u: dict = Depends(org_admin_session)):
    oid = _target_org(u, org_id)
    return {"org_id": oid, "saml": saml.config(oid), "sp": saml.sp(oid, base_url(request)),
            "roles": list(sso.JIT_ROLES)}


@app.put("/api/org/saml")
def org_saml_set(body: dict, request: Request, org_id: str | None = None, u: dict = Depends(org_admin_session)):
    oid = _target_org(u, org_id)
    if body.get("metadata_url"):                       # an outbound fetch
        ratelimit.enforce("fetch", u["id"], "outbound requests")
    cfg = _sso_call(saml.set_config, oid, u["id"], body)
    auth.audit(u, "saml_configured", oid, {"idp_entity_id": cfg["idp_entity_id"], "idp_sso_url": cfg["idp_sso_url"],
                                           "certs": [c["sha256"] for c in cfg["certs"]], "domains": cfg["domains"],
                                           "default_role": cfg["default_role"], "enabled": cfg["enabled"],
                                           "from_metadata": bool(body.get("metadata_xml") or body.get("metadata_url"))})
    return {"org_id": oid, "saml": cfg, "sp": saml.sp(oid, base_url(request))}


# ---- SAML: the browser flow ---------------------------------------------------------------------------------------
def _org_or_404(org_id: str):
    if not auth.org(org_id):
        raise HTTPException(404, "unknown organisation")


@app.get("/api/auth/saml/{org_id}/metadata", dependencies=_SSO_LIMIT)
def saml_sp_metadata(org_id: str, request: Request):
    """The service-provider metadata to give the identity provider."""
    _org_or_404(org_id)
    return Response(saml.sp_metadata(org_id, base_url(request)), media_type="application/samlmetadata+xml",
                    headers={"Content-Disposition": f'inline; filename="sai-platform-{org_id}-sp.xml"'})


@app.get("/api/auth/saml/{org_id}/start", dependencies=_SSO_LIMIT)
def saml_start(org_id: str, request: Request, next: str = "/"):
    _org_or_404(org_id)
    url, relay = _sso_call(saml.start, org_id, base_url(request), next)
    r = RedirectResponse(url, status_code=302)
    # the IdP posts the response back cross-site: the browser binding cookie must be SameSite=None (hence Secure)
    r.set_cookie(saml.COOKIE, relay, httponly=True, samesite="none", secure=True, max_age=saml.REQUEST_S,
                 path="/api/auth/saml")
    return r


@app.post("/api/auth/saml/{org_id}/acs", dependencies=_SSO_LIMIT)
def saml_acs(org_id: str, request: Request, SAMLResponse: str = Form(""), RelayState: str = Form("")):  # noqa: N803
    try:
        token, u, nxt = saml.finish(org_id, SAMLResponse, RelayState, request.cookies.get(saml.COOKIE),
                                    base_url(request), ipallow.client_str(request))
    except sso.SSOError as e:
        auth.audit({"org_id": org_id if auth.org(org_id) else None}, "login_saml_failed", "",
                   {"reason": str(e)[:200], "ip": ipallow.client_str(request)})
        r = _sso_fail(str(e))
        r.delete_cookie(saml.COOKIE, path="/api/auth/saml", secure=True, samesite="none")
        return r
    # 303: the browser follows with a GET (never re-posts the assertion)
    r = RedirectResponse(nxt if nxt.startswith("/#") or nxt == "/" else "/", status_code=303)
    set_session_cookie(r, request, token)
    r.delete_cookie(saml.COOKIE, path="/api/auth/saml", secure=True, samesite="none")
    auth.audit(u, "login", u["id"], {"method": "saml"})
    return r


# ---- IP allowlist -------------------------------------------------------------------------------------------------
def _allowlist_view(oid: str, request: Request) -> dict:
    return {"org_id": oid, "entries": ipallow.get(oid), "your_ip": ipallow.client_str(request),
            "trusted_proxies": bool(config.TRUSTED_PROXIES.strip()), "bypass_on": config.IP_ALLOWLIST_BYPASS}


@app.get("/api/org/ip-allowlist")
def org_ip_allowlist(request: Request, org_id: str | None = None, u: dict = Depends(org_admin_session)):
    return _allowlist_view(_target_org(u, org_id), request)


class AllowlistIn(BaseModel):
    entries: list[str] | str = []
    confirm_lockout: bool = False


@app.put("/api/org/ip-allowlist")
def org_ip_allowlist_set(body: AllowlistIn, request: Request, org_id: str | None = None,
                         u: dict = Depends(org_admin_session)):
    oid = _target_org(u, org_id)
    before = ipallow.get(oid)
    ip = ipallow.client_ip(request)
    try:
        entries = ipallow.set_list(oid, u, body.entries, ip, body.confirm_lockout)
    except ipallow.LockoutError as e:
        raise HTTPException(409, str(e)) from None
    except ValueError as e:
        _bad(e)
    auth.audit(u, "ip_allowlist_changed", oid, {"before": before, "after": entries, "admin_ip": str(ip) if ip else None,
                                                "excludes_admin": bool(entries) and not ipallow.allows(entries, ip)})
    return _allowlist_view(oid, request)


# ---- SCIM: organisation set-up ------------------------------------------------------------------------------------
def _scim_view(oid: str, request: Request) -> dict:
    return {"org_id": oid, "base_url": base_url(request) + "/scim/v2", "tokens": scim.tokens(oid),
            **scim.settings(oid), "roles": list(auth.ROLES)}


@app.get("/api/org/scim")
def org_scim(request: Request, org_id: str | None = None, u: dict = Depends(org_admin_session)):
    return _scim_view(_target_org(u, org_id), request)


class ScimTokenIn(BaseModel):
    name: str = "SCIM"


def _new_scim_token(u: dict, oid: str, name: str, action: str, extra: dict | None = None) -> dict:
    ratelimit.enforce("credential", u["id"], "new credentials")
    try:
        t, tok = scim.create_token(oid, u["id"], name)
    except ValueError as e:
        _bad(e)
    auth.audit(u, action, t["id"], {"name": t["name"], "org": oid, **(extra or {})})
    return {**t, "token": tok, "note": "shown once; paste it into your identity provider's SCIM settings"}


@app.post("/api/org/scim/tokens")
def org_scim_token_create(body: ScimTokenIn, org_id: str | None = None, u: dict = Depends(org_admin_session)):
    return _new_scim_token(u, _target_org(u, org_id), body.name, "scim_token_created")


def _own_scim_token(u: dict, tid: str) -> dict:
    t = scim.token(tid)
    if not t or not auth.can_see(u, t["org_id"]):
        raise HTTPException(404, "unknown token")
    return t


@app.post("/api/org/scim/tokens/{tid}/revoke")
def org_scim_token_revoke(tid: str, u: dict = Depends(org_admin_session)):
    t = _own_scim_token(u, tid)
    scim.revoke_token(tid)
    auth.audit(u, "scim_token_revoked", tid, {"name": t["name"], "org": t["org_id"]})
    return scim.token(tid)


@app.post("/api/org/scim/tokens/{tid}/rotate")
def org_scim_token_rotate(tid: str, u: dict = Depends(org_admin_session)):
    """A new token with the same name; the old one stops working at once."""
    t = _own_scim_token(u, tid)
    if not t["active"]:
        raise HTTPException(409, "this token is revoked; create a new one")
    scim.revoke_token(tid)
    return _new_scim_token(u, t["org_id"], t["name"], "scim_token_rotated", {"replaces": tid})


class ScimMappingIn(BaseModel):
    mapping: dict | list = {}
    default_role: str | None = None


@app.put("/api/org/scim/mapping")
def org_scim_mapping(body: ScimMappingIn, request: Request, org_id: str | None = None,
                     u: dict = Depends(org_admin_session)):
    oid = _target_org(u, org_id)
    try:
        s = scim.set_settings(oid, u["id"], body.mapping, body.default_role)
    except ValueError as e:
        _bad(e)
    auth.audit(u, "scim_mapping_changed", oid, s)
    return _scim_view(oid, request)


# ---- SCIM 2.0 service ---------------------------------------------------------------------------------------------
SCIM_TYPE = "application/scim+json"


@app.exception_handler(scim.ScimError)
async def _scim_error(request, exc: scim.ScimError):
    return JSONResponse(exc.body(), status_code=exc.status, media_type=SCIM_TYPE,
                        headers={"Retry-After": str(exc.retry_after)} if getattr(exc, "retry_after", None) else None)


def _sj(body: dict, status: int = 200, location: str | None = None) -> JSONResponse:
    return JSONResponse(body, status_code=status, media_type=SCIM_TYPE,
                        headers={"Location": location} if location else None)


def scim_ctx(request: Request, authorization: str | None = Header(None)) -> dict:
    wait = ratelimit.hit("scim", ratelimit.client_key(request))     # before the token is looked at
    if wait is not None:
        e = scim.ScimError(429, f"too many requests; try again in {wait} s")
        e.retry_after = wait
        raise e
    return scim.authenticate(authorization, ipallow.client_str(request))


async def _body(request: Request) -> dict:
    try:
        b = await request.json()
    except ValueError:
        raise scim.ScimError(400, "the request body is not JSON", "invalidSyntax") from None
    if not isinstance(b, dict):
        raise scim.ScimError(400, "the request body must be a JSON object", "invalidSyntax")
    return b


def _no_members(excluded: str | None, attributes: str | None) -> bool:
    ex = {a.strip().lower() for a in (excluded or "").split(",")}
    at = {a.strip().lower() for a in (attributes or "").split(",") if a.strip()}
    return "members" in ex or (bool(at) and "members" not in at)


@app.get("/scim/v2/ServiceProviderConfig")
def scim_spc(request: Request, ctx: dict = Depends(scim_ctx)):
    return _sj(scim.service_provider_config(base_url(request)))


@app.get("/scim/v2/ResourceTypes")
def scim_resource_types(request: Request, ctx: dict = Depends(scim_ctx)):
    return _sj(scim.resource_types(base_url(request)))


@app.get("/scim/v2/Schemas")
def scim_schemas(ctx: dict = Depends(scim_ctx)):
    return _sj({"schemas": [scim.SCHEMA_LIST], "totalResults": 0, "startIndex": 1, "itemsPerPage": 0,
                "Resources": []})


@app.get("/scim/v2/Users")
def scim_users(request: Request, filter: str | None = None, startIndex: int | None = None,  # noqa: N803
               count: int | None = None, ctx: dict = Depends(scim_ctx)):
    return _sj(scim.list_users(ctx, base_url(request), filter, startIndex, count))


@app.post("/scim/v2/Users")
async def scim_user_create(request: Request, ctx: dict = Depends(scim_ctx)):
    r = await run_in_threadpool(scim.create_user, ctx, base_url(request), await _body(request))
    return _sj(r, 201, r["meta"]["location"])


@app.get("/scim/v2/Users/{uid}")
def scim_user_get(uid: str, request: Request, ctx: dict = Depends(scim_ctx)):
    return _sj(scim.get_user(ctx, base_url(request), uid))


@app.put("/scim/v2/Users/{uid}")
async def scim_user_put(uid: str, request: Request, ctx: dict = Depends(scim_ctx)):
    return _sj(await run_in_threadpool(scim.replace_user, ctx, base_url(request), uid, await _body(request)))


@app.patch("/scim/v2/Users/{uid}")
async def scim_user_patch(uid: str, request: Request, ctx: dict = Depends(scim_ctx)):
    return _sj(await run_in_threadpool(scim.patch_user, ctx, base_url(request), uid, await _body(request)))


@app.delete("/scim/v2/Users/{uid}", status_code=204)
def scim_user_delete(uid: str, ctx: dict = Depends(scim_ctx)):
    scim.delete_user(ctx, uid)
    return Response(status_code=204)


@app.get("/scim/v2/Groups")
def scim_groups(request: Request, filter: str | None = None, startIndex: int | None = None,  # noqa: N803
                count: int | None = None, excludedAttributes: str | None = None,  # noqa: N803
                attributes: str | None = None, ctx: dict = Depends(scim_ctx)):
    return _sj(scim.list_groups(ctx, base_url(request), filter, startIndex, count,
                                not _no_members(excludedAttributes, attributes)))


@app.post("/scim/v2/Groups")
async def scim_group_create(request: Request, ctx: dict = Depends(scim_ctx)):
    r = await run_in_threadpool(scim.create_group, ctx, base_url(request), await _body(request))
    return _sj(r, 201, r["meta"]["location"])


@app.get("/scim/v2/Groups/{gid}")
def scim_group_get(gid: str, request: Request, excludedAttributes: str | None = None,  # noqa: N803
                   attributes: str | None = None, ctx: dict = Depends(scim_ctx)):
    return _sj(scim.get_group(ctx, base_url(request), gid, not _no_members(excludedAttributes, attributes)))


@app.put("/scim/v2/Groups/{gid}")
async def scim_group_put(gid: str, request: Request, ctx: dict = Depends(scim_ctx)):
    return _sj(await run_in_threadpool(scim.replace_group, ctx, base_url(request), gid, await _body(request)))


@app.patch("/scim/v2/Groups/{gid}")
async def scim_group_patch(gid: str, request: Request, ctx: dict = Depends(scim_ctx)):
    return _sj(await run_in_threadpool(scim.patch_group, ctx, base_url(request), gid, await _body(request)))


@app.delete("/scim/v2/Groups/{gid}", status_code=204)
def scim_group_delete(gid: str, ctx: dict = Depends(scim_ctx)):
    scim.delete_group(ctx, gid)
    return Response(status_code=204)
