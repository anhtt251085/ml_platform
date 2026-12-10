# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform API: enterprise access — single sign-on, two-factor sign-in, personal API tokens, audit export.
SAML, SCIM and the IP allowlist: backend/api/enterprise.py. See docs/ENTERPRISE.md."""

from __future__ import annotations

import csv
import datetime as dt
import io
import json
from urllib.parse import quote

from fastapi import Depends, HTTPException, Request, Response
from fastapi.responses import RedirectResponse, StreamingResponse
from pydantic import BaseModel

from .. import apitokens, auth, config, db, ipallow, mfa, ratelimit, saml, scim, sso, ssodomains
from ..web import _bad, app
from .accounts import _secure, set_session_cookie


def _client(request: Request) -> str | None:
    return ipallow.client_str(request)          # trusted-proxy aware, like the IP allowlist and the rate limits


_MFA_LIMIT = [Depends(ratelimit.per_client("mfa", "sign-in attempts"))]
_SSO_LIMIT = [Depends(ratelimit.per_client("sso", "single sign-on requests"))]


def _mfa_call(fn, *a):
    try:
        return fn(*a)
    except mfa.MFAError as e:
        raise HTTPException(e.status, str(e)) from None


def _sso_call(fn, *a):
    try:
        return fn(*a)
    except sso.SSOError as e:
        raise HTTPException(e.status, str(e)) from None


def org_admin_session(u: dict = Depends(auth.session_only)) -> dict:
    if not auth.has(u, "org_admin"):
        raise HTTPException(403, f"your role ({u['role']}) cannot do this")
    return u


def _target_org(u: dict, org_id: str | None) -> str:
    """Organisation admins manage their own organisation; platform admins any (?org_id=)."""
    if org_id and org_id != u["org_id"]:
        if not auth.has(u, "platform_admin"):
            raise HTTPException(404, "unknown organisation")
        if not auth.org(org_id):
            raise HTTPException(404, "unknown organisation")
        return org_id
    return u["org_id"]


# ---- two-factor sign-in: the second step of a password sign-in ----------------------------------------------------
class MfaStepIn(BaseModel):
    mfa_token: str
    code: str = ""


@app.post("/api/auth/2fa", dependencies=_MFA_LIMIT)
def auth_2fa(body: MfaStepIn, response: Response, request: Request):
    try:
        token, u, method = mfa.complete_login(body.mfa_token, body.code)
    except mfa.MFAError as e:
        auth.audit(None, "login_2fa_failed", "", {"ip": _client(request)})
        raise HTTPException(e.status, str(e)) from None
    set_session_cookie(response, request, token)
    auth.audit(u, "login", u["id"], {"second_factor": method})
    left = mfa.status(u["id"])["recovery_codes_left"]
    return {"user": u, "token": token, "recovery_codes_left": left}


@app.post("/api/auth/2fa/enrol", dependencies=_MFA_LIMIT)
def auth_2fa_enrol(body: MfaStepIn):
    """The organisation requires 2FA and this member has none yet: the authenticator secret to scan."""
    return _mfa_call(mfa.enrol_from_challenge, body.mfa_token)


@app.post("/api/auth/2fa/enrol/confirm", dependencies=_MFA_LIMIT)
def auth_2fa_enrol_confirm(body: MfaStepIn, response: Response, request: Request):
    token, u, codes = _mfa_call(mfa.confirm_from_challenge, body.mfa_token, body.code)
    set_session_cookie(response, request, token)
    auth.audit(u, "mfa_enabled", u["id"], {"at_sign_in": True})
    auth.audit(u, "login", u["id"], {"second_factor": "totp"})
    return {"user": u, "token": token, "recovery_codes": codes}


# ---- two-factor sign-in: the user's own settings ------------------------------------------------------------------
class CodeIn(BaseModel):
    code: str


@app.post("/api/me/2fa/enrol")
def me_2fa_enrol(u: dict = Depends(auth.session_only)):
    return _mfa_call(mfa.begin_enrol, u["id"], u["email"])


@app.post("/api/me/2fa/confirm")
def me_2fa_confirm(body: CodeIn, u: dict = Depends(auth.session_only)):
    codes = _mfa_call(mfa.confirm_enrol, u["id"], body.code)
    ended = auth.end_other_sessions(u["id"], u["token"])     # sessions signed in without the second factor end
    auth.audit(u, "mfa_enabled", u["id"], {"other_sessions_ended": ended})
    return {"ok": True, "recovery_codes": codes}


@app.post("/api/me/2fa/recovery-codes")
def me_2fa_recovery(body: CodeIn, u: dict = Depends(auth.session_only)):
    codes = _mfa_call(mfa.regenerate_recovery, u["id"], body.code)
    auth.audit(u, "mfa_recovery_codes_regenerated", u["id"])
    return {"recovery_codes": codes}


@app.post("/api/me/2fa/disable")
def me_2fa_disable(body: CodeIn, u: dict = Depends(auth.session_only)):
    if auth.security(u["org_id"])["require_2fa"]:
        raise HTTPException(409, "your organisation requires two-factor sign-in")
    _mfa_call(mfa.verify, u["id"], body.code)
    mfa.disable(u["id"])
    auth.audit(u, "mfa_disabled", u["id"])
    return {"ok": True}


@app.get("/api/me/security")
def me_security(u: dict = Depends(auth.session_only)):
    pol = auth.security(u["org_id"])
    with db.conn() as c:
        pw = c.execute("SELECT pw_hash FROM users WHERE id=?", (u["id"],)).fetchone()[0]
    return {"mfa": mfa.status(u["id"]), "policy": pol, "has_password": pw != auth.NO_PASSWORD,
            "tokens": apitokens.list_for(u["id"]), "scopes": apitokens.SCOPES,
            "max_token_days": apitokens.MAX_DAYS}


# ---- personal API tokens ------------------------------------------------------------------------------------------
class TokenIn(BaseModel):
    name: str
    scopes: list[str]
    days: int | None = apitokens.DEFAULT_DAYS


@app.get("/api/me/tokens")
def me_tokens(u: dict = Depends(auth.session_only)):
    return apitokens.list_for(u["id"])


@app.post("/api/me/tokens")
def me_token_create(body: TokenIn, u: dict = Depends(auth.session_only)):
    ratelimit.enforce("credential", u["id"], "new credentials")
    try:
        t, token = apitokens.create(u, body.name, body.scopes, body.days)
    except ValueError as e:
        _bad(e)
    auth.audit(u, "api_token_created", t["id"], {"name": t["name"], "scopes": t["scopes"], "expires": t["expires"]})
    return {**t, "token": token, "note": "shown once; store it in your CI's secret store"}


@app.post("/api/me/tokens/{tid}/revoke")
def me_token_revoke(tid: str, u: dict = Depends(auth.session_only)):
    t = apitokens.get(tid)
    if not t or t["user_id"] != u["id"]:
        raise HTTPException(404, "unknown token")
    apitokens.revoke(tid)
    auth.audit(u, "api_token_revoked", tid, {"name": t["name"]})
    return apitokens.get(tid)


@app.get("/api/admin/tokens")
def admin_tokens(u: dict = Depends(org_admin_session)):
    return apitokens.list_org(auth.scope(u))


@app.post("/api/admin/tokens/{tid}/revoke")
def admin_token_revoke(tid: str, u: dict = Depends(org_admin_session)):
    t = apitokens.get(tid)
    if not t or not auth.can_see(u, t["org_id"]):
        raise HTTPException(404, "unknown token")
    apitokens.revoke(tid)
    auth.audit(u, "api_token_revoked", tid, {"name": t["name"], "owner": t["user_id"]})
    return apitokens.get(tid)


# ---- organisation security: policy and single sign-on -------------------------------------------------------------
def _redirect_uri(request: Request) -> str:
    base = config.PUBLIC_URL or str(request.base_url).rstrip("/")
    return base + "/api/auth/sso/callback"


@app.get("/api/org/security")
def org_security(request: Request, org_id: str | None = None, u: dict = Depends(org_admin_session)):
    oid = _target_org(u, org_id)
    base = config.PUBLIC_URL or str(request.base_url).rstrip("/")
    return {"org_id": oid, "policy": auth.security(oid), "sso": sso.config(oid), "redirect_uri": _redirect_uri(request),
            "roles": list(sso.JIT_ROLES), "saml": saml.config(oid), "saml_sp": saml.sp(oid, base),
            "ip_allowlist": ipallow.get(oid), "your_ip": ipallow.client_str(request),
            "ip_bypass_on": config.IP_ALLOWLIST_BYPASS, "scim": {"base_url": base + "/scim/v2",
                                                                  "tokens": scim.tokens(oid), **scim.settings(oid)},
            "all_roles": list(auth.ROLES), "domains": ssodomains.list_for(oid),
            "domain_policy": {"unverified_allowed": ssodomains.allow_unverified(), "record": ssodomains.RECORD,
                              "value_prefix": ssodomains.VALUE_PREFIX}}


class PolicyIn(BaseModel):
    require_2fa: bool | None = None
    sso_required: bool | None = None
    session_idle_minutes: int | None = None     # 0 clears the organisation's own idle timeout


@app.put("/api/org/security")
def org_security_set(body: PolicyIn, org_id: str | None = None, u: dict = Depends(org_admin_session)):
    oid = _target_org(u, org_id)
    try:
        pol = auth.set_policy(oid, u["id"], body.require_2fa, body.sso_required, body.session_idle_minutes)
    except ValueError as e:
        _bad(e)
    auth.audit(u, "security_policy_changed", oid, body.model_dump(exclude_none=True))
    return pol


# ---- single sign-on: proof of the email domains (DNS TXT, backend/ssodomains.py) ---------------------------------
class DomainIn(BaseModel):
    domain: str


def _dom_call(fn, *a):
    try:
        return fn(*a)
    except ssodomains.DomainError as e:
        raise HTTPException(e.status, str(e)) from None


@app.post("/api/org/sso/domains")
def org_sso_domain_claim(body: DomainIn, org_id: str | None = None, u: dict = Depends(org_admin_session)):
    """Start proving a domain (before or after configuring it): the TXT record to publish."""
    oid = _target_org(u, org_id)
    r = _dom_call(ssodomains.claim, oid, body.domain, u["id"])
    auth.audit(u, "sso_domain_claimed", oid, {"domain": r["domain"]})
    return r


@app.post("/api/org/sso/domains/verify")
def org_sso_domain_verify(body: DomainIn, org_id: str | None = None, u: dict = Depends(org_admin_session)):
    """Look the domain's TXT record up now; verified when it holds this organisation's token."""
    oid = _target_org(u, org_id)
    ratelimit.enforce("fetch", u["id"], "outbound requests")
    try:
        r = ssodomains.verify(oid, body.domain, u["id"])
    except ssodomains.DomainError as e:
        auth.audit(u, "sso_domain_verify_failed", oid, {"domain": body.domain[:253], "reason": str(e)[:200]})
        raise HTTPException(e.status, str(e)) from None
    auth.audit(u, "sso_domain_verified", oid, {"domain": r["domain"], "method": r["method"]})
    return r


class DomainMarkIn(BaseModel):
    org_id: str
    domain: str
    move: bool = False          # take the domain from the organisation that has it verified now
    note: str = ""              # how ownership was checked (kept in the audit log)


@app.post("/api/admin/sso-domains/verify")
def admin_sso_domain_mark(body: DomainMarkIn, u: dict = Depends(auth.session_only)):
    """Platform admins mark a domain verified for an organisation after checking ownership another way."""
    if not auth.has(u, "platform_admin"):
        raise HTTPException(403, f"your role ({u['role']}) cannot do this")
    if not auth.org(body.org_id):
        raise HTTPException(404, "unknown organisation")
    r = _dom_call(ssodomains.mark_verified, body.org_id, body.domain, u["id"], body.move)
    detail = {"domain": r["domain"], "method": "manual", "moved_from": r["moved_from"], "note": body.note[:300],
              "by_platform_admin": u["email"]}
    auth.audit({**u, "org_id": body.org_id}, "sso_domain_verified", body.org_id, detail)   # in the customer's log
    if r["moved_from"]:
        auth.audit({**u, "org_id": r["moved_from"]}, "sso_domain_moved", r["moved_from"],
                   {**detail, "to": body.org_id})
    return r


@app.put("/api/org/sso")
def org_sso_set(body: dict, org_id: str | None = None, u: dict = Depends(org_admin_session)):
    oid = _target_org(u, org_id)
    cfg = _sso_call(sso.set_config, oid, u["id"], body)
    auth.audit(u, "sso_configured", oid, {k: cfg[k] for k in ("issuer", "client_id", "domains", "default_role",
                                                                "enabled")} | {"secret_changed": bool(body.get("client_secret"))})
    return cfg


@app.post("/api/org/sso/test")
def org_sso_test(org_id: str | None = None, u: dict = Depends(org_admin_session)):
    ratelimit.enforce("fetch", u["id"], "outbound requests")
    return _sso_call(sso.test, _target_org(u, org_id))


# ---- single sign-on: the browser flow -----------------------------------------------------------------------------
@app.get("/api/auth/sso/discover", dependencies=_SSO_LIMIT)
def sso_discover(email: str = ""):
    hit = sso.for_email(email)
    if not hit:
        return {"sso": False}
    kind = hit.get("kind", "oidc")
    return {"sso": True, "org_name": hit["org_name"], "kind": kind,
            "start": f"/api/auth/{'saml' if kind == 'saml' else 'sso'}/{hit['org_id']}/start"}


@app.get("/api/auth/sso/{org_id}/start", dependencies=_SSO_LIMIT)
def sso_start(org_id: str, request: Request, next: str = "/"):
    url, state = _sso_call(sso.start, org_id, _redirect_uri(request), next)
    r = RedirectResponse(url, status_code=302)
    r.set_cookie("sai_sso_state", state, httponly=True, samesite="lax", secure=_secure(request),
                 max_age=sso.STATE_S, path="/api/auth/sso")
    return r


def _sso_fail(msg: str) -> RedirectResponse:
    r = RedirectResponse("/?sso_error=" + quote(msg[:300]) + "#/", status_code=302)
    r.delete_cookie("sai_sso_state", path="/api/auth/sso")
    return r


@app.get("/api/auth/sso/callback", dependencies=_SSO_LIMIT)
def sso_callback(request: Request, state: str = "", code: str = "", error: str = "", error_description: str = ""):
    if error:
        return _sso_fail(f"the identity provider refused the sign-in: {error_description or error}")
    try:
        token, u, nxt = sso.finish(state, code, _redirect_uri(request), request.cookies.get("sai_sso_state"),
                                   ipallow.client_str(request))
    except sso.SSOError as e:
        auth.audit(None, "login_sso_failed", "", {"reason": str(e)[:200]})
        return _sso_fail(str(e))
    r = RedirectResponse(nxt if nxt.startswith("/#") or nxt == "/" else "/", status_code=302)
    set_session_cookie(r, request, token)
    r.delete_cookie("sai_sso_state", path="/api/auth/sso")
    auth.audit(u, "login", u["id"], {"method": "sso"})
    return r


# ---- audit-log export ---------------------------------------------------------------------------------------------
def _when(v: str | None, end: bool) -> float | None:
    """A bound of the export range: epoch seconds, an ISO date (YYYY-MM-DD; `to` includes that whole day, UTC) or an
    ISO date-time (UTC unless an offset is given)."""
    if v is None or str(v).strip() == "":
        return None
    v = str(v).strip()
    try:
        return float(v)
    except ValueError:
        pass
    try:
        if len(v) == 10:
            d = dt.datetime.strptime(v, "%Y-%m-%d").replace(tzinfo=dt.timezone.utc)
            return (d + dt.timedelta(days=1) if end else d).timestamp()
        d = dt.datetime.fromisoformat(v.replace("Z", "+00:00"))
        return (d if d.tzinfo else d.replace(tzinfo=dt.timezone.utc)).timestamp()
    except ValueError:
        raise HTTPException(400, f"not a date: {v} (use YYYY-MM-DD, an ISO date-time or epoch seconds)") from None


COLUMNS = ("time", "ts", "org_id", "user_id", "email", "action", "target", "detail")


def _iso(ts: float) -> str:
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _cell(v) -> str:
    """CSV cell; a text starting like a spreadsheet formula is prefixed with ' (no formula injection)."""
    s = "" if v is None else str(v)
    return "'" + s if s[:1] in ("=", "+", "-", "@", "\t", "\r") else s


@app.get("/api/admin/audit/export")
def admin_audit_export(request: Request, format: str = "csv", org_id: str | None = None, start: str | None = None,
                       end: str | None = None, u: dict = Depends(auth.require("org_admin"))):
    """The audit log of an organisation for a date range, streamed as CSV or JSON Lines, oldest first.
    Organisation admins export their own organisation; platform admins any (?org_id=, or org_id=* for all).
    ?start= / ?end= (also ?from= / ?to=): YYYY-MM-DD (end inclusive), ISO date-time or epoch seconds."""
    q = request.query_params
    start = start if start is not None else q.get("from")
    end = end if end is not None else q.get("to")
    fmt = format.lower()
    ratelimit.enforce("export", u["id"], "exports")
    if fmt not in ("csv", "jsonl"):
        raise HTTPException(400, "format must be csv or jsonl")
    if org_id == "*":
        if not auth.has(u, "platform_admin"):
            raise HTTPException(404, "unknown organisation")
        oid = None
    else:
        oid = org_id or u["org_id"]
        if oid != u["org_id"] and not auth.has(u, "platform_admin"):
            raise HTTPException(404, "unknown organisation")
        if not auth.org(oid):
            raise HTTPException(404, "unknown organisation")
    since = _when(start, False) or 0.0
    until = _when(end, True) or (db.now() + 1)
    if until <= since:
        raise HTTPException(400, "the end of the range is before its start")
    auth.audit(u, "audit_exported", oid or "*", {"format": fmt, "from": since, "to": until,
                                                  "via_token": u.get("api_token")})
    rows = auth.audit_rows(oid, since, until)

    def gen_csv():
        buf = io.StringIO()
        w = csv.writer(buf)
        w.writerow(COLUMNS)
        for r in rows:
            w.writerow([_cell(x) for x in (_iso(r["ts"]), repr(r["ts"]), r["org_id"], r["user_id"], r["email"],
                                           r["action"], r["target"],
                                           json.dumps(r["detail"]) if r["detail"] is not None else "")])
            if buf.tell() > 64 * 1024:
                yield buf.getvalue()
                buf.seek(0)
                buf.truncate()
        yield buf.getvalue()

    def gen_jsonl():
        for r in rows:
            yield json.dumps({"time": _iso(r["ts"]), **r}, default=str) + "\n"

    day = lambda t: dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime("%Y%m%d")   # noqa: E731
    name = f"audit-{oid or 'all'}-{day(since)}-{day(until - 1)}.{fmt}"
    return StreamingResponse(gen_csv() if fmt == "csv" else gen_jsonl(),
                             media_type="text/csv; charset=utf-8" if fmt == "csv" else "application/x-ndjson",
                             headers={"Content-Disposition": f'attachment; filename="{name}"',
                                      "Cache-Control": "no-store"})
