# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SCIM 2.0 provisioning per organisation (RFC 7643 / 7644, the subset Okta and Microsoft Entra ID use).

  /scim/v2/Users    POST, GET (list; filter `userName eq "..."`, `externalId eq`, `id eq`), GET /{id}, PUT /{id},
                    PATCH /{id} (add / replace / remove: active, userName, name.*, displayName, externalId), DELETE
  /scim/v2/Groups   POST, GET (list; filter `displayName eq`, `externalId eq`, `id eq`), GET /{id}, PUT /{id},
                    PATCH /{id} (members add / remove / replace, displayName), DELETE
  /scim/v2/ServiceProviderConfig, /ResourceTypes, /Schemas   discovery

Authentication: `Authorization: Bearer sai_scim_...`, a per-organisation token that org admins create, rotate and
revoke (signed-in sessions only); only its SHA-256 is stored. A token reaches only its own organisation's users.

Users: a SCIM user is a platform user of the organisation; userName is the email address (the sign-in name). A new
user has no password (they sign in through the organisation's SSO); its role comes from the group mapping, else the
SCIM default role. Existing members (created by hand or SSO) are listed too, so the IdP can match and link them.
De-provisioning - `active: false` (PATCH / PUT) or DELETE - disables the user and at once deletes their sessions,
revokes their API tokens and drops pending second-step sign-ins. DELETE also hides the user from SCIM (404
afterwards) and removes their group memberships; the account row stays for the audit trail, and a later POST with
the same userName re-provisions (re-enables) it. `active: true` re-enables.
Groups -> roles: the organisation maps group display names to platform roles (engineer, researcher, manager,
admin). A user in mapped groups gets the most privileged mapped role, a user in none the default role; a change of
memberships, group names or the mapping re-applies it. The last enabled admin of an organisation is never demoted
by SCIM (the change is skipped and audited).
Every change is written to the audit log (`scim_*`, with the token id). Errors follow RFC 7644 section 3.12.
"""

from __future__ import annotations

import re
import secrets
import uuid

from . import auth, db

SCHEMA_USER = "urn:ietf:params:scim:schemas:core:2.0:User"
SCHEMA_GROUP = "urn:ietf:params:scim:schemas:core:2.0:Group"
SCHEMA_LIST = "urn:ietf:params:scim:api:messages:2.0:ListResponse"
SCHEMA_ERROR = "urn:ietf:params:scim:api:messages:2.0:Error"
SCHEMA_PATCH = "urn:ietf:params:scim:api:messages:2.0:PatchOp"
SCHEMA_SPC = "urn:ietf:params:scim:schemas:core:2.0:ServiceProviderConfig"
SCHEMA_RT = "urn:ietf:params:scim:schemas:core:2.0:ResourceType"
MAX_COUNT, DEFAULT_COUNT = 200, 100
MAX_TOKENS = 10
_EMAIL = re.compile(r"^[^@\s]{1,64}@[^@\s]{1,255}$")
_FILTER = re.compile(r'^\s*([A-Za-z][\w.:]*)\s+eq\s+"((?:[^"\\]|\\.)*)"\s*$', re.I)


class ScimError(Exception):
    def __init__(self, status: int, detail: str, scim_type: str | None = None):
        super().__init__(detail)
        self.status, self.detail, self.scim_type = status, detail, scim_type

    def body(self) -> dict:
        b = {"schemas": [SCHEMA_ERROR], "status": str(self.status), "detail": self.detail}
        if self.scim_type:
            b["scimType"] = self.scim_type
        return b


# ---- tokens -------------------------------------------------------------------------------------------------------
def _tok_pub(r) -> dict:
    r = db.row(r)
    r.pop("token_hash", None)
    r["active"] = not r["revoked"]
    return r


def tokens(org_id: str) -> list[dict]:
    with db.conn() as c:
        return [_tok_pub(r) for r in c.execute("SELECT * FROM scim_tokens WHERE org_id=? ORDER BY created DESC",
                                               (org_id,))]


def token(tid: str) -> dict | None:
    with db.conn() as c:
        r = c.execute("SELECT * FROM scim_tokens WHERE id=?", (tid,)).fetchone()
    return _tok_pub(r) if r else None


def create_token(org_id: str, by: str, name: str) -> tuple[dict, str]:
    name = (name or "").strip()[:80] or "SCIM"
    with db.conn() as c:
        n = c.execute("SELECT COUNT(*) FROM scim_tokens WHERE org_id=? AND revoked IS NULL", (org_id,)).fetchone()[0]
    if n >= MAX_TOKENS:
        raise ValueError(f"at most {MAX_TOKENS} active SCIM tokens per organisation; revoke unused ones")
    tid, tok = "scim_" + uuid.uuid4().hex[:10], "sai_scim_" + secrets.token_urlsafe(32)
    with db.conn() as c:
        c.execute("INSERT INTO scim_tokens (id, org_id, name, token_hash, prefix, created, created_by, last_used,"
                  " last_ip, revoked) VALUES (?,?,?,?,?,?,?,NULL,NULL,NULL)",
                  (tid, org_id, name, auth._th(tok), tok[:13], db.now(), by))
    return token(tid), tok


def revoke_token(tid: str):
    with db.conn() as c:
        c.execute("UPDATE scim_tokens SET revoked=? WHERE id=? AND revoked IS NULL", (db.now(), tid))


def authenticate(authorization: str | None, client: str | None) -> dict:
    """The organisation a SCIM bearer token belongs to: {"org_id", "token_id", "token_name"}."""
    tok = authorization[7:].strip() if authorization and authorization[:7].lower() == "bearer " else ""
    if not tok.startswith("sai_scim_"):
        raise ScimError(401, "a SCIM bearer token is required")
    with db.conn() as c:
        r = db.row(c.execute("SELECT * FROM scim_tokens WHERE token_hash=?", (auth._th(tok),)).fetchone())
        if r and not r["revoked"]:
            c.execute("UPDATE scim_tokens SET last_used=?, last_ip=? WHERE id=?", (db.now(), client, r["id"]))
    if not r or r["revoked"] or not auth.org(r["org_id"]):
        raise ScimError(401, "SCIM token unknown or revoked")
    return {"org_id": r["org_id"], "token_id": r["id"], "token_name": r["name"]}


# ---- settings: group -> role mapping ------------------------------------------------------------------------------
def settings(org_id: str) -> dict:
    with db.conn() as c:
        r = c.execute("SELECT scim_config FROM org_security WHERE org_id=?", (org_id,)).fetchone()
    cfg = (db.uj(r[0], {}) if r and r[0] else {}) or {}
    return {"mapping": cfg.get("mapping", {}), "default_role": cfg.get("default_role", "engineer")}


def set_settings(org_id: str, by: str, mapping, default_role: str | None = None) -> dict:
    if isinstance(mapping, list):          # [{"group": "...", "role": "..."}] from the UI
        mapping = {str(m.get("group", "")): m.get("role") for m in mapping if isinstance(m, dict)}
    if not isinstance(mapping, dict):
        raise ValueError("the mapping is {group display name: role}")
    clean = {}
    for g, role in mapping.items():
        g = str(g).strip()[:200]
        if not g:
            continue
        try:
            clean[g] = auth.norm_role(str(role))
        except ValueError:
            raise ValueError(f"group {g}: role must be one of {', '.join(auth.ROLES)}") from None
    if len(clean) > 100:
        raise ValueError("at most 100 mapped groups")
    dr = auth.norm_role(default_role or settings(org_id)["default_role"])
    if dr == "admin":
        raise ValueError("the default role cannot be admin (map an admin group instead)")
    with db.conn() as c:
        c.execute("INSERT INTO org_security (org_id, require_2fa, sso_required, scim_config, updated, updated_by)"
                  " VALUES (?,0,0,?,?,?) ON CONFLICT(org_id) DO UPDATE SET scim_config=excluded.scim_config,"
                  " updated=excluded.updated, updated_by=excluded.updated_by",
                  (org_id, db.j({"mapping": clean, "default_role": dr}), db.now(), by))
    apply_roles(org_id, None, {"org_id": org_id, "id": by}, "mapping changed")
    return settings(org_id)


def _role_for(org_id: str, uid: str, cfg: dict) -> str:
    m = {k.lower(): v for k, v in cfg["mapping"].items()}
    with db.conn() as c:
        names = [r[0] for r in c.execute("SELECT g.display_name FROM scim_members m JOIN scim_groups g ON"
                                         " g.id = m.group_id WHERE m.user_id=? AND g.org_id=?", (uid, org_id))]
    roles = [m[n.lower()] for n in names if n and n.lower() in m]
    return max(roles, key=auth.ROLES.index) if roles else cfg["default_role"]


def apply_roles(org_id: str, uids, actor: dict, why: str):
    """Re-apply the group mapping to `uids` (None: every SCIM-managed user and every group member). Without a
    mapping nothing changes (roles stay as set by hand)."""
    cfg = settings(org_id)
    if not cfg["mapping"]:
        return
    with db.conn() as c:
        if uids is None:
            uids = {r[0] for r in c.execute("SELECT user_id FROM scim_users WHERE org_id=? AND deleted=0", (org_id,))}
            uids |= {r[0] for r in c.execute("SELECT m.user_id FROM scim_members m JOIN scim_groups g ON"
                                             " g.id = m.group_id WHERE g.org_id=?", (org_id,))}
    for uid in sorted(set(uids)):
        u = auth.user(uid)
        if not u or u["org_id"] != org_id:
            continue
        new = _role_for(org_id, uid, cfg)
        if new == u["role"]:
            continue
        if u["role"] == "admin" and not u["disabled"]:
            with db.conn() as c:
                admins = c.execute("SELECT COUNT(*) FROM users WHERE org_id=? AND role='admin' AND disabled=0",
                                   (org_id,)).fetchone()[0]
            if admins <= 1:
                auth.audit(actor, "scim_role_kept_last_admin", uid, {"wanted": new, "why": why})
                continue
        with db.conn() as c:
            c.execute("UPDATE users SET role=? WHERE id=?", (new, uid))
        auth.audit(actor, "scim_role_changed", uid, {"from": u["role"], "to": new, "why": why})


# ---- helpers ------------------------------------------------------------------------------------------------------
def _iso(ts: float | None) -> str | None:
    import datetime as dt
    if ts is None:
        return None
    return dt.datetime.fromtimestamp(ts, dt.timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def parse_filter(f: str | None, allowed: dict[str, str]) -> tuple[str, str] | None:
    """`attr eq "value"` -> (column key, value); other filters are 400 invalidFilter."""
    if not f:
        return None
    m = _FILTER.match(f)
    if not m:
        raise ScimError(400, "only filters of the form attribute eq \"value\" are supported", "invalidFilter")
    attr = m.group(1).split(":")[-1].lower()
    if attr not in allowed:
        raise ScimError(400, f"filtering on {m.group(1)} is not supported", "invalidFilter")
    return allowed[attr], re.sub(r"\\(.)", r"\1", m.group(2))


def _page(items: list[dict], start: int | None, count: int | None) -> dict:
    try:
        s = max(1, int(start or 1))
        n = DEFAULT_COUNT if count is None else max(0, min(MAX_COUNT, int(count)))
    except (TypeError, ValueError):
        raise ScimError(400, "startIndex and count must be integers", "invalidValue") from None
    page = items[s - 1:s - 1 + n]
    return {"schemas": [SCHEMA_LIST], "totalResults": len(items), "startIndex": s, "itemsPerPage": len(page),
            "Resources": page}


def _actor(ctx: dict) -> dict:
    return {"org_id": ctx["org_id"], "id": None}


def _audit(ctx: dict, action: str, target: str, detail: dict | None = None):
    auth.audit(_actor(ctx), action, target, {**(detail or {}), "scim_token": ctx["token_id"]})


def _bool(v) -> bool:
    if isinstance(v, str):
        if v.strip().lower() in ("true", "1"):
            return True
        if v.strip().lower() in ("false", "0"):
            return False
        raise ScimError(400, f"not a boolean: {v[:20]}", "invalidValue")
    return bool(v)


# ---- users --------------------------------------------------------------------------------------------------------
def _user_rows(org_id: str) -> list[dict]:
    with db.conn() as c:
        return [db.row(r) for r in c.execute(
            "SELECT u.id, u.email, u.name, u.role, u.created, u.disabled, s.external_id, s.data, s.updated"
            " FROM users u LEFT JOIN scim_users s ON s.user_id = u.id"
            " WHERE u.org_id=? AND COALESCE(s.deleted, 0)=0 ORDER BY u.created", (org_id,))]


def _user_row(org_id: str, uid: str) -> dict:
    with db.conn() as c:
        r = db.row(c.execute(
            "SELECT u.id, u.email, u.name, u.role, u.created, u.disabled, s.external_id, s.data, s.updated"
            " FROM users u LEFT JOIN scim_users s ON s.user_id = u.id"
            " WHERE u.id=? AND u.org_id=? AND COALESCE(s.deleted, 0)=0", (uid, org_id)).fetchone())
    if not r:
        raise ScimError(404, f"User {uid} not found")
    return r


def _groups_of(uid: str) -> list[dict]:
    with db.conn() as c:
        return [{"value": r[0], "display": r[1]} for r in c.execute(
            "SELECT g.id, g.display_name FROM scim_members m JOIN scim_groups g ON g.id = m.group_id"
            " WHERE m.user_id=? ORDER BY g.display_name", (uid,))]


def user_resource(r: dict, base: str) -> dict:
    d = db.uj(r.get("data"), {}) or {}
    given, family = d.get("givenName"), d.get("familyName")
    name = {k: v for k, v in (("givenName", given), ("familyName", family),
                              ("formatted", d.get("formatted") or r["name"])) if v}
    out = {"schemas": [SCHEMA_USER], "id": r["id"], "userName": d.get("userName") or r["email"],
           "name": name, "displayName": d.get("displayName") or r["name"], "active": not r["disabled"],
           "emails": [{"value": r["email"], "type": "work", "primary": True}], "groups": _groups_of(r["id"]),
           "meta": {"resourceType": "User", "created": _iso(r["created"]),
                    "lastModified": _iso(r.get("updated") or r["created"]),
                    "location": f"{base}/scim/v2/Users/{r['id']}"}}
    if r.get("external_id"):
        out["externalId"] = r["external_id"]
    return out


def list_users(ctx: dict, base: str, flt: str | None, start=None, count=None) -> dict:
    f = parse_filter(flt, {"username": "userName", "externalid": "externalId", "id": "id", "emails.value": "email",
                           "emails": "email"})
    res = [user_resource(r, base) for r in _user_rows(ctx["org_id"])]
    if f:
        key, val = f
        if key in ("userName", "email"):
            res = [x for x in res if x["userName"].lower() == val.lower() or x["emails"][0]["value"] == val.lower()]
        else:
            res = [x for x in res if x.get(key) == val]
    return _page(res, start, count)


def get_user(ctx: dict, base: str, uid: str) -> dict:
    return user_resource(_user_row(ctx["org_id"], uid), base)


def _email_of(body: dict) -> str:
    un = str(body.get("userName") or "").strip().lower()
    if not un:
        raise ScimError(400, "userName is required", "invalidValue")
    if not _EMAIL.match(un):
        emails = [e for e in body.get("emails") or [] if isinstance(e, dict) and e.get("value")]
        prim = next((e for e in emails if e.get("primary")), emails[0] if emails else None)
        if prim and _EMAIL.match(str(prim["value"]).strip().lower()):
            return str(prim["value"]).strip().lower()
        raise ScimError(400, "userName must be the user's email address", "invalidValue")
    return un


def _display(body: dict, email: str) -> str:
    n = body.get("name") if isinstance(body.get("name"), dict) else {}
    return str(body.get("displayName") or n.get("formatted") or " ".join(x for x in (n.get("givenName"),
                                                                                     n.get("familyName")) if x)
               or email.split("@")[0])[:120]


def _data(body: dict, old: dict | None = None) -> dict:
    d = dict(old or {})
    n = body.get("name") if isinstance(body.get("name"), dict) else None
    if n is not None:
        for k in ("givenName", "familyName", "formatted"):
            if k in n:
                d[k] = str(n[k])[:120] if n[k] is not None else None
    if "displayName" in body:
        d["displayName"] = str(body["displayName"])[:120] if body["displayName"] is not None else None
    if body.get("userName"):
        d["userName"] = str(body["userName"]).strip()[:254]
    return {k: v for k, v in d.items() if v is not None}


def _save_scim(c, uid: str, org_id: str, external_id, data: dict, created: bool):
    now = db.now()
    if created:
        c.execute("DELETE FROM scim_users WHERE user_id=?", (uid,))
        c.execute("INSERT INTO scim_users (user_id, org_id, external_id, data, deleted, created, updated)"
                  " VALUES (?,?,?,?,0,?,?)", (uid, org_id, external_id, db.j(data), now, now))
    else:
        c.execute("UPDATE scim_users SET external_id=?, data=?, deleted=0, updated=? WHERE user_id=?",
                  (external_id, db.j(data), now, uid))


def _adopt(c, uid: str, org_id: str):
    """A member created by hand or SSO that the IdP now manages: give it its SCIM row."""
    if not c.execute("SELECT 1 FROM scim_users WHERE user_id=?", (uid,)).fetchone():
        now = db.now()
        c.execute("INSERT INTO scim_users (user_id, org_id, external_id, data, deleted, created, updated)"
                  " VALUES (?,?,NULL,?,0,?,?)", (uid, org_id, db.j({}), now, now))


def deprovision(uid: str):
    """Disable the user and cut every way in at once: sessions, API tokens, pending second-step sign-ins."""
    with db.conn() as c:
        c.execute("UPDATE users SET disabled=1 WHERE id=?", (uid,))
        c.execute("DELETE FROM sessions WHERE user_id=?", (uid,))
        c.execute("UPDATE api_tokens SET revoked=? WHERE user_id=? AND revoked IS NULL", (db.now(), uid))
        c.execute("DELETE FROM mfa_challenges WHERE user_id=?", (uid,))


def _set_active(ctx: dict, uid: str, active: bool, was_disabled: bool):
    if not active and not was_disabled:
        deprovision(uid)
        _audit(ctx, "scim_user_deprovisioned", uid)
    elif active and was_disabled:
        with db.conn() as c:
            c.execute("UPDATE users SET disabled=0 WHERE id=?", (uid,))
        _audit(ctx, "scim_user_reactivated", uid)


def create_user(ctx: dict, base: str, body: dict) -> dict:
    org_id = ctx["org_id"]
    email = _email_of(body)
    active = _bool(body.get("active", True))
    with db.conn() as c:
        ex = db.row(c.execute("SELECT u.id, u.org_id, u.disabled, s.deleted FROM users u LEFT JOIN scim_users s"
                              " ON s.user_id = u.id WHERE u.email=?", (email,)).fetchone())
    if ex and (ex["org_id"] != org_id or not ex["deleted"]):
        raise ScimError(409, "a user with this userName already exists", "uniqueness")
    data = _data(body)
    if ex:                                         # re-provisioning a SCIM-deleted user
        uid = ex["id"]
        with db.conn() as c:
            c.execute("UPDATE users SET name=? WHERE id=?", (_display(body, email), uid))
            _save_scim(c, uid, org_id, body.get("externalId"), data, True)
        _set_active(ctx, uid, active, bool(ex["disabled"]))
        _audit(ctx, "scim_user_reprovisioned", uid, {"email": email})
    else:
        try:
            u = auth.create_user(org_id, email, _display(body, email), settings(org_id)["default_role"], None)
        except ValueError:
            raise ScimError(409, "a user with this userName already exists", "uniqueness") from None
        uid = u["id"]
        with db.conn() as c:
            _save_scim(c, uid, org_id, body.get("externalId"), data, True)
        _audit(ctx, "scim_user_created", uid, {"email": email, "role": u["role"], "active": active})
        if not active:
            deprovision(uid)
    apply_roles(org_id, [uid], _actor(ctx), "provisioned")
    return get_user(ctx, base, uid)


def replace_user(ctx: dict, base: str, uid: str, body: dict) -> dict:
    org_id = ctx["org_id"]
    cur = _user_row(org_id, uid)
    email = _email_of(body)
    changes = {}
    if email != cur["email"]:
        with db.conn() as c:
            if c.execute("SELECT 1 FROM users WHERE email=? AND id<>?", (email, uid)).fetchone():
                raise ScimError(409, "a user with this userName already exists", "uniqueness")
        changes["email"] = [cur["email"], email]
    name = _display(body, email)
    with db.conn() as c:
        _adopt(c, uid, org_id)
        c.execute("UPDATE users SET email=?, name=? WHERE id=?", (email, name, uid))
        _save_scim(c, uid, org_id, body.get("externalId"), _data(body), False)
    _audit(ctx, "scim_user_updated", uid, {"op": "replace", **changes})
    if "active" in body:
        _set_active(ctx, uid, _bool(body["active"]), bool(cur["disabled"]))
    return get_user(ctx, base, uid)


def _ops(body: dict) -> list[dict]:
    ops = body.get("Operations") if isinstance(body, dict) else None
    if not isinstance(ops, list) or not ops:
        raise ScimError(400, "a PatchOp needs Operations", "invalidSyntax")
    for o in ops:
        if not isinstance(o, dict) or str(o.get("op", "")).lower() not in ("add", "replace", "remove"):
            raise ScimError(400, "each operation needs op add, replace or remove", "invalidSyntax")
    return ops


_NAME_PARTS = {"name.givenname": "givenName", "name.familyname": "familyName", "name.formatted": "formatted"}


def patch_user(ctx: dict, base: str, uid: str, body: dict) -> dict:
    org_id = ctx["org_id"]
    cur = _user_row(org_id, uid)
    data = db.uj(cur.get("data"), {}) or {}
    email, ext, active = cur["email"], cur.get("external_id"), not cur["disabled"]
    touched = []
    for o in _ops(body):
        op, path, val = str(o["op"]).lower(), str(o.get("path") or ""), o.get("value")
        items = val.items() if not path and isinstance(val, dict) else [(path, val)]
        for p, v in items:
            p = p.split(":")[-1] if p.lower().startswith("urn:ietf:params:scim:schemas:core:2.0:user:") else p
            key = p.lower()
            if op == "remove":
                v = None
            if key == "active":
                if v is None:
                    raise ScimError(400, "active cannot be removed", "mutability")
                active = _bool(v)
            elif key == "username":
                if not v:
                    raise ScimError(400, "userName cannot be removed", "mutability")
                email = _email_of({"userName": v})
                data["userName"] = str(v).strip()[:254]
            elif key == "externalid":
                ext = str(v) if v is not None else None
            elif key == "displayname":
                data["displayName"] = str(v)[:120] if v is not None else None
            elif key in _NAME_PARTS:
                data[_NAME_PARTS[key]] = str(v)[:120] if v is not None else None
            elif key == "name" and isinstance(v, dict):
                data = _data({"name": v}, data)
            else:
                continue                    # attributes the platform does not keep (title, manager, ...): ignored
            touched.append(key)
    data = {k: v for k, v in data.items() if v is not None}
    if email != cur["email"]:
        with db.conn() as c:
            if c.execute("SELECT 1 FROM users WHERE email=? AND id<>?", (email, uid)).fetchone():
                raise ScimError(409, "a user with this userName already exists", "uniqueness")
    name = data.get("displayName") or data.get("formatted") or " ".join(
        x for x in (data.get("givenName"), data.get("familyName")) if x) or cur["name"]
    with db.conn() as c:
        _adopt(c, uid, org_id)
        c.execute("UPDATE users SET email=?, name=? WHERE id=?", (email, name[:120], uid))
        _save_scim(c, uid, org_id, ext, data, False)
    if set(touched) - {"active"}:
        _audit(ctx, "scim_user_updated", uid, {"op": "patch", "attributes": sorted(set(touched) - {"active"})})
    _set_active(ctx, uid, active, bool(cur["disabled"]))
    return get_user(ctx, base, uid)


def delete_user(ctx: dict, uid: str):
    org_id = ctx["org_id"]
    _user_row(org_id, uid)
    deprovision(uid)
    with db.conn() as c:
        _adopt(c, uid, org_id)
        c.execute("UPDATE scim_users SET deleted=1, updated=? WHERE user_id=?", (db.now(), uid))
        c.execute("DELETE FROM scim_members WHERE user_id=?", (uid,))
    _audit(ctx, "scim_user_deleted", uid)


# ---- groups -------------------------------------------------------------------------------------------------------
def _group_row(org_id: str, gid: str) -> dict:
    with db.conn() as c:
        r = db.row(c.execute("SELECT * FROM scim_groups WHERE id=? AND org_id=?", (gid, org_id)).fetchone())
    if not r:
        raise ScimError(404, f"Group {gid} not found")
    return r


def _members(gid: str) -> list[str]:
    with db.conn() as c:
        return [r[0] for r in c.execute("SELECT user_id FROM scim_members WHERE group_id=? ORDER BY user_id", (gid,))]


def group_resource(r: dict, base: str, members: bool = True) -> dict:
    out = {"schemas": [SCHEMA_GROUP], "id": r["id"], "displayName": r["display_name"],
           "meta": {"resourceType": "Group", "created": _iso(r["created"]), "lastModified": _iso(r["updated"]),
                    "location": f"{base}/scim/v2/Groups/{r['id']}"}}
    if r.get("external_id"):
        out["externalId"] = r["external_id"]
    if members:
        with db.conn() as c:
            out["members"] = [{"value": m[0], "display": m[1], "$ref": f"{base}/scim/v2/Users/{m[0]}"}
                              for m in c.execute("SELECT u.id, u.email FROM scim_members m JOIN users u ON"
                                                 " u.id = m.user_id WHERE m.group_id=? ORDER BY u.email",
                                                 (r["id"],))]
    return out


def list_groups(ctx: dict, base: str, flt: str | None, start=None, count=None, members: bool = True) -> dict:
    f = parse_filter(flt, {"displayname": "display_name", "externalid": "external_id", "id": "id"})
    with db.conn() as c:
        rows = [db.row(r) for r in c.execute("SELECT * FROM scim_groups WHERE org_id=? ORDER BY created",
                                             (ctx["org_id"],))]
    if f:
        key, val = f
        rows = [r for r in rows if (str(r[key] or "").lower() == val.lower() if key == "display_name"
                                    else r[key] == val)]
    return _page([group_resource(r, base, members) for r in rows], start, count)


def get_group(ctx: dict, base: str, gid: str, members: bool = True) -> dict:
    return group_resource(_group_row(ctx["org_id"], gid), base, members)


def _member_ids(org_id: str, value) -> list[str]:
    vals = value if isinstance(value, list) else [value] if value is not None else []
    ids = []
    for m in vals:
        uid = str(m.get("value") if isinstance(m, dict) else m or "")
        if not uid:
            continue
        with db.conn() as c:
            ok = c.execute("SELECT 1 FROM users u LEFT JOIN scim_users s ON s.user_id = u.id WHERE u.id=? AND"
                           " u.org_id=? AND COALESCE(s.deleted, 0)=0", (uid, org_id)).fetchone()
        if not ok:
            raise ScimError(400, f"member {uid[:60]} is not a user of this organisation", "invalidValue")
        ids.append(uid)
    return ids


def _unique_name(org_id: str, name: str, gid: str | None = None):
    with db.conn() as c:
        rows = c.execute("SELECT id, display_name FROM scim_groups WHERE org_id=?", (org_id,)).fetchall()
    if any(r[1].lower() == name.lower() and r[0] != gid for r in rows):
        raise ScimError(409, "a group with this displayName already exists", "uniqueness")


def _set_members(gid: str, add=(), remove=(), replace: list[str] | None = None) -> set[str]:
    """Change memberships; returns the users whose membership changed."""
    before = set(_members(gid))
    after = set(replace) if replace is not None else (before | set(add)) - set(remove)
    with db.conn() as c:
        for uid in before - after:
            c.execute("DELETE FROM scim_members WHERE group_id=? AND user_id=?", (gid, uid))
        for uid in after - before:
            c.execute("INSERT INTO scim_members (group_id, user_id) VALUES (?,?)", (gid, uid))
        c.execute("UPDATE scim_groups SET updated=? WHERE id=?", (db.now(), gid))
    return before ^ after


def create_group(ctx: dict, base: str, body: dict) -> dict:
    org_id = ctx["org_id"]
    name = str(body.get("displayName") or "").strip()[:200]
    if not name:
        raise ScimError(400, "displayName is required", "invalidValue")
    _unique_name(org_id, name)
    members = _member_ids(org_id, body.get("members"))
    gid, now = "grp_" + uuid.uuid4().hex[:10], db.now()
    with db.conn() as c:
        c.execute("INSERT INTO scim_groups (id, org_id, display_name, external_id, created, updated) VALUES"
                  " (?,?,?,?,?,?)", (gid, org_id, name, body.get("externalId"), now, now))
    changed = _set_members(gid, add=members)
    _audit(ctx, "scim_group_created", gid, {"displayName": name, "members": len(members)})
    apply_roles(org_id, changed, _actor(ctx), f"group {name}")
    return get_group(ctx, base, gid)


def replace_group(ctx: dict, base: str, gid: str, body: dict) -> dict:
    org_id = ctx["org_id"]
    g = _group_row(org_id, gid)
    name = str(body.get("displayName") or g["display_name"]).strip()[:200]
    _unique_name(org_id, name, gid)
    with db.conn() as c:
        c.execute("UPDATE scim_groups SET display_name=?, external_id=?, updated=? WHERE id=?",
                  (name, body.get("externalId", g["external_id"]), db.now(), gid))
    changed = _set_members(gid, replace=_member_ids(org_id, body.get("members")))
    _audit(ctx, "scim_group_updated", gid, {"op": "replace", "displayName": name, "members_changed": len(changed)})
    apply_roles(org_id, changed | (set(_members(gid)) if name != g["display_name"] else set()), _actor(ctx),
                f"group {name}")
    return get_group(ctx, base, gid)


_MEMBER_PATH = re.compile(r'^members\[\s*value\s+eq\s+"([^"]+)"\s*\]$', re.I)


def patch_group(ctx: dict, base: str, gid: str, body: dict) -> dict:
    org_id = ctx["org_id"]
    g = _group_row(org_id, gid)
    name, ext = g["display_name"], g["external_id"]
    changed: set[str] = set()
    for o in _ops(body):
        op, path, val = str(o["op"]).lower(), str(o.get("path") or ""), o.get("value")
        m = _MEMBER_PATH.match(path)
        if m and op == "remove":
            changed |= _set_members(gid, remove=[m.group(1)])
        elif path.lower() == "members":
            if op == "add":
                changed |= _set_members(gid, add=_member_ids(org_id, val))
            elif op == "remove":
                ids = [str(x.get("value") if isinstance(x, dict) else x) for x in (val or [])] \
                    if isinstance(val, list) else None
                changed |= _set_members(gid, replace=[]) if ids is None else _set_members(gid, remove=ids)
            else:
                changed |= _set_members(gid, replace=_member_ids(org_id, val))
        elif path.lower() == "displayname" or (not path and isinstance(val, dict)):
            vals = val if isinstance(val, dict) else {"displayName": val}
            for k, v in vals.items():
                if k.lower() == "displayname":
                    if op == "remove" or not str(v or "").strip():
                        raise ScimError(400, "displayName cannot be removed", "mutability")
                    name = str(v).strip()[:200]
                    _unique_name(org_id, name, gid)
                elif k.lower() == "externalid":
                    ext = None if op == "remove" else str(v)
                elif k.lower() == "members":
                    changed |= _set_members(gid, replace=_member_ids(org_id, v)) if op == "replace" else \
                        _set_members(gid, add=_member_ids(org_id, v))
        elif path.lower() == "externalid":
            ext = None if op == "remove" else str(val)
        else:
            raise ScimError(400, f"unsupported path {path[:80]}", "invalidPath")
    with db.conn() as c:
        c.execute("UPDATE scim_groups SET display_name=?, external_id=?, updated=? WHERE id=?",
                  (name, ext, db.now(), gid))
    _audit(ctx, "scim_group_updated", gid, {"op": "patch", "displayName": name, "members_changed": len(changed)})
    apply_roles(org_id, changed | (set(_members(gid)) if name != g["display_name"] else set()), _actor(ctx),
                f"group {name}")
    return get_group(ctx, base, gid)


def delete_group(ctx: dict, gid: str):
    org_id = ctx["org_id"]
    g = _group_row(org_id, gid)
    former = _members(gid)
    with db.conn() as c:
        c.execute("DELETE FROM scim_members WHERE group_id=?", (gid,))
        c.execute("DELETE FROM scim_groups WHERE id=?", (gid,))
    _audit(ctx, "scim_group_deleted", gid, {"displayName": g["display_name"], "members": len(former)})
    apply_roles(org_id, former, _actor(ctx), f"group {g['display_name']} deleted")


# ---- discovery ----------------------------------------------------------------------------------------------------
def service_provider_config(base: str) -> dict:
    return {"schemas": [SCHEMA_SPC], "documentationUri": f"{base}/docs/ENTERPRISE.md",
            "patch": {"supported": True}, "bulk": {"supported": False, "maxOperations": 0, "maxPayloadSize": 0},
            "filter": {"supported": True, "maxResults": MAX_COUNT}, "changePassword": {"supported": False},
            "sort": {"supported": False}, "etag": {"supported": False},
            "authenticationSchemes": [{"type": "oauthbearertoken", "name": "OAuth Bearer Token", "primary": True,
                                       "description": "A per-organisation SCIM token (sai_scim_...)"}],
            "meta": {"resourceType": "ServiceProviderConfig", "location": f"{base}/scim/v2/ServiceProviderConfig"}}


def resource_types(base: str) -> dict:
    rts = [{"schemas": [SCHEMA_RT], "id": n, "name": n, "endpoint": ep, "schema": sch,
            "meta": {"resourceType": "ResourceType", "location": f"{base}/scim/v2/ResourceTypes/{n}"}}
           for n, ep, sch in (("User", "/Users", SCHEMA_USER), ("Group", "/Groups", SCHEMA_GROUP))]
    return {"schemas": [SCHEMA_LIST], "totalResults": 2, "startIndex": 1, "itemsPerPage": 2, "Resources": rts}
