# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Round 19 - security review (docs/THREAT_MODEL.md).

1. Route authorisation inventory: every route of the app is either on a reviewed allowlist (public sign-in steps and
   probes, or a machine credential: lab agent, VPC worker, SCIM, live capture, metrics) or needs a signed-in user;
   every route that names an object (path, query or body id) refuses a user of another organisation (403/404), and
   machine credentials of another organisation / agent are refused the same way. A route added later fails here until
   it is classified below.
2. Request rate limits (backend/ratelimit.py): per client address (trusted-proxy aware, IPv6 per /64) and per user,
   counted in the database, 429 + Retry-After.
3. HTTP hardening (backend/httpsec.py): security headers and CSP, the cross-site check for cookie requests, body
   limits; the API schema pages are off by default.
4. Single sign-on email domains are exclusive to one organisation.
"""

from __future__ import annotations

import os
import re
import tempfile
import uuid

os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))
os.environ.setdefault("SAI_PLATFORM_ADMIN_EMAIL", "admin@test.local")
os.environ.setdefault("SAI_PLATFORM_ADMIN_PASSWORD", "admin-pass-123")

import pytest  # noqa: E402
from fastapi.routing import APIRoute  # noqa: E402

from backend import (apitokens, auth, boards, config, connectors, db, multimodel, ratelimit, recordings,  # noqa: E402
                     sai_engine, scim, sso, store, vpc)

db.init()
TPL = "bearing-fault"


def _client(ip: str = "198.51.100.10", https: bool = False, raise_errors: bool = True):
    from fastapi.testclient import TestClient

    from backend.app import app
    return TestClient(app, client=(ip, 50000), base_url="https://testserver" if https else "http://testserver",
                      raise_server_exceptions=raise_errors)


def _app():
    from backend.app import app
    return app


def _login(c, email, pw):
    r = c.post("/api/auth/login", json={"email": email, "password": pw})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


def _admin(c):
    return _login(c, os.environ["SAI_PLATFORM_ADMIN_EMAIL"], os.environ["SAI_PLATFORM_ADMIN_PASSWORD"])


# ---- 1. the route inventory -------------------------------------------------------------------------------------
# Routes that do not take a signed-in user, each with the reason it was reviewed as such. (method, path) -> reason.
PUBLIC = {
    ("GET", "/api/health"): "liveness probe of older deployments: version, schema, mode; no tenant data",
    ("GET", "/healthz"): "liveness probe; no database access",
    ("GET", "/readyz"): "readiness probe; check names and states only",
    ("POST", "/api/auth/login"): "password sign-in (rate limited per client, throttled per account+client)",
    ("GET", "/api/signing/public-key"): "the package-signing PUBLIC key: public by design (package verification)",
    ("POST", "/api/auth/2fa"): "second sign-in step: authenticated by the 5-minute single-use mfa_token",
    ("POST", "/api/auth/2fa/enrol"): "enforced 2FA enrolment at sign-in: authenticated by the mfa_token",
    ("POST", "/api/auth/2fa/enrol/confirm"): "enforced 2FA enrolment at sign-in: authenticated by the mfa_token",
    ("GET", "/api/auth/sso/discover"): "which sign-in an email domain uses (sign-in page); rate limited",
    ("GET", "/api/auth/sso/{org_id}/start"): "OIDC sign-in start (redirect to the organisation's IdP)",
    ("GET", "/api/auth/sso/callback"): "OIDC callback: state + browser-binding cookie + PKCE + signed ID token",
    ("GET", "/api/auth/saml/{org_id}/metadata"): "SAML service-provider metadata for the IdP (public by design)",
    ("GET", "/api/auth/saml/{org_id}/start"): "SAML sign-in start (AuthnRequest redirect)",
    ("POST", "/api/auth/saml/{org_id}/acs"): "SAML ACS: signed assertion + RelayState cookie + single-use request ID",
    ("GET", "/docs/getting-started"): "the Getting started guide (docs/GETTING_STARTED.md, escaped HTML); no tenant data",
}
# Routes authenticated by a machine credential instead of a user: the credential's kind -> its routes
MACHINE = {
    "metrics": {("GET", "/metrics")},
    "capture": {("POST", "/api/capture/{rid}/push")},
    "agent": {("POST", "/api/agent/register"), ("POST", "/api/agent/poll"), ("POST", "/api/agent/runs/{rid}/result"),
              ("GET", "/api/agent/runs/{rid}/package"),
              ("POST", "/api/agent/token/rotate")},           # round 20: the agent's own token, current only
    "vpc": {("POST", "/api/vpc/claim"), ("POST", "/api/vpc/tasks/{tid}/complete"),
            ("POST", "/api/vpc/tasks/{tid}/file"), ("POST", "/api/vpc/tasks/{tid}/progress"),
            ("POST", "/api/vpc/profile"),
            ("POST", "/api/vpc/token/rotate")},               # round 20: the worker's own token, current only
    "scim": {(m, p) for p, ms in {"/scim/v2/ServiceProviderConfig": "G", "/scim/v2/ResourceTypes": "G",
                                   "/scim/v2/Schemas": "G", "/scim/v2/Users": "GP", "/scim/v2/Users/{uid}": "GUAD",
                                   "/scim/v2/Groups": "GP", "/scim/v2/Groups/{gid}": "GUAD"}.items()
             for m in ({"G": "GET", "P": "POST", "U": "PUT", "A": "PATCH", "D": "DELETE"}[x] for x in ms)},
}
MACHINE_ROUTES = {r: kind for kind, rs in MACHINE.items() for r in rs}
# path parameters that do not name an organisation's object (the route is reviewed for what it names instead)
SHARED_PARAM = {
    ("GET", "/api/catalog/{tid}"): "pool model types are shared by every organisation (drafts need the studio role)",
    ("GET", "/api/auth/sso/{org_id}/start"): "public sign-in entry point of an organisation",
    ("GET", "/api/auth/saml/{org_id}/metadata"): "public sign-in metadata of an organisation",
    ("GET", "/api/auth/saml/{org_id}/start"): "public sign-in entry point of an organisation",
    ("POST", "/api/auth/saml/{org_id}/acs"): "public sign-in endpoint (the assertion names the organisation's IdP)",
    ("POST", "/api/samples/{sid}"): "sample ids name the shared built-in demo catalog; the dataset is created in the caller's org",
}


def _routes():
    out = []
    for r in _app().routes:
        if isinstance(r, APIRoute):
            for m in sorted(r.methods - {"HEAD"}):
                out.append((m, r.path, r))
    return out


def _dep_calls(dependant, acc=None):
    acc = set() if acc is None else acc
    for d in dependant.dependencies:
        acc.add(d.call)
        _dep_calls(d, acc)
    return acc


def test_every_route_is_classified_and_user_routes_require_a_session():
    """Static: a route is public (reviewed), machine-authenticated (reviewed) or depends on auth.current."""
    unclassified = []
    for m, path, r in _routes():
        if (m, path) in PUBLIC or (m, path) in MACHINE_ROUTES:
            continue
        if auth.current not in _dep_calls(r.dependant):
            unclassified.append(f"{m} {path}")
    assert not unclassified, ("routes without auth.current and not on a reviewed allowlist (add authentication, or "
                              f"classify them in PUBLIC / MACHINE with the reason): {unclassified}")
    stale = [k for k in list(PUBLIC) + list(MACHINE_ROUTES) if k not in {(m, p) for m, p, _ in _routes()}]
    assert not stale, f"allowlisted routes that no longer exist: {stale}"
    # non-API routes: the static frontend only; the OpenAPI schema and docs pages are off by default
    others = [getattr(r, "path", "") for r in _app().routes if not isinstance(r, APIRoute)]
    assert others == [""] or others == ["/"], others


def _sample(schema: dict, comps: dict, depth: int = 0):
    """A minimal value that validates against an OpenAPI schema (required properties only)."""
    if "$ref" in schema:
        return _sample(comps[schema["$ref"].split("/")[-1]], comps, depth + 1)
    for k in ("anyOf", "oneOf", "allOf"):
        if k in schema:
            opts = [s for s in schema[k] if s.get("type") != "null"] or schema[k]
            return _sample(opts[0], comps, depth + 1)
    if "default" in schema:
        return schema["default"]
    if "enum" in schema:
        return schema["enum"][0]
    t = schema.get("type")
    if t == "object" or "properties" in schema:
        return {p: _sample(s, comps, depth + 1) for p, s in (schema.get("properties") or {}).items()
                if p in (schema.get("required") or [])}
    return {"array": [], "string": "x", "integer": 1, "number": 1.0, "boolean": False}.get(t, {})


def _spec():
    from fastapi.openapi.utils import get_openapi
    return get_openapi(title="t", version="1", routes=_app().routes)


def _request_kwargs(spec, m, path, body=None):
    """Body (and required query parameters) that pass validation, so a request reaches the route's own checks."""
    op = spec["paths"].get(path, {}).get(m.lower(), {})
    comps = spec.get("components", {}).get("schemas", {})
    q = {p["name"]: _sample(p.get("schema", {}), comps) for p in op.get("parameters", [])
         if p.get("in") == "query" and p.get("required")}
    kw: dict = {"params": q} if q else {}           # (params={} would drop a query string already in the URL)
    content = (op.get("requestBody") or {}).get("content") or {}
    if "application/json" in content:
        b = _sample(content["application/json"]["schema"], comps)
        kw["json"] = {**b, **body} if isinstance(b, dict) and body else (body if body is not None else b)
    elif "multipart/form-data" in content or "application/x-www-form-urlencoded" in content:
        sch = (content.get("multipart/form-data") or content["application/x-www-form-urlencoded"])["schema"]
        sch = comps[sch["$ref"].split("/")[-1]] if "$ref" in sch else sch
        files, form = {}, {}
        for p in sch.get("required") or []:
            s = sch["properties"][p]
            if s.get("format") == "binary" or s.get("contentMediaType"):
                files[p] = ("x.csv", b"a,b\n1,2\n", "text/csv")
            else:
                form[p] = str(_sample(s, comps))
        kw["files" if files else "data"] = files or form
        if files and form:
            kw["data"] = form
    elif body is not None:
        kw["json"] = body
    return kw


def test_user_routes_answer_401_without_credentials():
    spec = _spec()
    with _client("198.51.100.11") as c:
        bad = []
        for m, path, _ in _routes():
            if (m, path) in PUBLIC or (m, path) in MACHINE_ROUTES:
                continue
            url = re.sub(r"\{[^}]+\}", "x", path)
            r = c.request(m, url, **_request_kwargs(spec, m, path))
            if r.status_code != 401:
                bad.append(f"{m} {path} -> {r.status_code}")
        assert not bad, bad


def test_machine_routes_answer_401_without_their_credential(monkeypatch):
    monkeypatch.setattr(config, "METRICS_TOKEN", "metrics-secret-123")
    spec = _spec()
    with _client("198.51.100.12") as c:
        ah = _admin(c)                      # a user's session is not a machine credential either
        bad = []
        for (m, path), kind in sorted(MACHINE_ROUTES.items()):
            url = re.sub(r"\{[^}]+\}", "x", path)
            for headers in ({}, ah):
                r = c.request(m, url, headers=headers, **_request_kwargs(spec, m, path))
                if r.status_code != 401:
                    bad.append(f"{kind}: {m} {path} {'(session)' if headers else ''} -> {r.status_code}")
        assert not bad, bad


# ---- cross-organisation access ----------------------------------------------------------------------------------
def _job_row(org_id, kind="train", status="succeeded", params=None):
    jid = "job_" + uuid.uuid4().hex[:10]
    with db.conn() as c:
        c.execute("INSERT INTO jobs (id, kind, project_id, status, stage, progress, stages, result, error, params,"
                  " created, updated, org_id, user_id, priority, attempts, cancel_requested)"
                  " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0,0)",
                  (jid, kind, None, status, "done", 1.0, "[]", db.j({}), None, db.j(params or {"name": "p"}),
                   db.now(), db.now(), org_id, None, 0))
    d = config.DATA_DIR / "jobs" / jid
    d.mkdir(parents=True, exist_ok=True)
    for f in ("package.zip", "model.onnx", "report.json"):
        (d / f).write_bytes(b"x")
    return jid


class Tenant:
    """An organisation with an admin and one of each object a route can name."""

    def __init__(self, c, ah, tag):
        org = c.post("/api/admin/orgs", headers=ah, json={"name": f"Authz {tag}", "tier": "professional"}).json()
        self.org = org["id"]
        self.email = f"admin-{tag}@authz-{tag}.test"
        r = c.post("/api/admin/users", headers=ah, json={"email": self.email, "name": "Admin", "role": "admin",
                                                         "password": "password-123", "org_id": self.org})
        assert r.status_code == 200, r.text
        self.uid = r.json()["id"]
        self.h = _login(c, self.email, "password-123")
        self.user = auth.user(self.uid)
        self.job = _job_row(self.org)
        self.study = _job_row(self.org, "automl")
        self.ds = "ds_" + uuid.uuid4().hex[:10]
        store.add_dataset({"id": self.ds, "name": "d", "shape": [1, 1, 64], "labels": ["a", "b"],
                           "task": "classification", "template": TPL}, self.org)
        self.project = store.create_project("p", TPL, self.ds, {}, self.job, self.org)["id"]
        self.rec = recordings.create(self.org, self.uid, "rec", ["x"], 100.0)["id"]
        self.cap, self.cap_token = recordings.start_capture(self.org, self.uid, "live", ["x"], 100.0)
        self.con = connectors.create(self.org, self.uid, "influxdb", "c",
                                     {"url": "https://influx.example.com", "org": "acme", "bucket": "b"},
                                     {"token": "t-123"})["id"]
        self.worker, self.worker_token = vpc.create_worker(self.org, "w")
        self.task = vpc.submit(self.org, self.con, "test", {})["id"]
        claimed = vpc.claim(self.worker)
        assert claimed and claimed["id"] == self.task
        self.token = apitokens.create(self.user, "ci", ["read"], 30)[0]["id"]
        st, self.scim_token = scim.create_token(self.org, self.uid, "idp")
        self.scim_tid = st["id"]
        sh = {"Authorization": f"Bearer {self.scim_token}"}
        su = c.post("/scim/v2/Users", headers=sh, json={"schemas": ["urn:ietf:params:scim:schemas:core:2.0:User"],
                                                         "userName": f"scim-{tag}@authz-{tag}.test"})
        assert su.status_code == 201, su.text
        self.scim_user = su.json()["id"]
        sg = c.post("/scim/v2/Groups", headers=sh, json={"schemas": ["urn:ietf:params:scim:schemas:core:2.0:Group"],
                                                          "displayName": f"g-{tag}"})
        assert sg.status_code == 201, sg.text
        self.scim_group = sg.json()["id"]
        arch = c.post("/api/architectures", headers=self.h, json={
            "name": f"Arch {tag}", "family": "Custom", "inputs": ["timeseries"], "tasks": ["classification"],
            "layers": [{"op": "conv", "out": 6, "k": 5, "stride": 4}, {"op": "gap"}], "summary": "t"})
        assert arch.status_code == 200, arch.text
        self.arch = arch.json()["id"]
        a, self.agent_token = auth.create_agent(f"agent {tag}")
        self.agent = a["id"]
        self.board = f"brd-{tag}"
        boards.register(self.agent, [{"id": self.board, "target": sai_engine.MCU_TARGETS[0]}])
        self.run = "run_" + uuid.uuid4().hex[:10]
        with db.conn() as cc:
            cc.execute("INSERT INTO hil_runs (id, job_id, board_id, target, status, created, updated, request, result,"
                       " org_id) VALUES (?,?,?,?,?,?,?,?,?,?)",
                       (self.run, self.job, self.board, sai_engine.MCU_TARGETS[0], "running", db.now(), db.now(),
                        db.j({}), None, self.org))


@pytest.fixture(scope="module")
def tenants():
    with _client("198.51.100.13") as c:
        ah = _admin(c)
        a, b = Tenant(c, ah, "a" + uuid.uuid4().hex[:5]), Tenant(c, ah, "b" + uuid.uuid4().hex[:5])
    return a, b


def _param_value(path: str, name: str, a: Tenant) -> str:
    """The id of tenant A's object that `name` means on this path."""
    by_prefix = {
        "jid": a.study if path.startswith("/api/automl/studies/") else a.job,
        "did": a.ds, "pid": a.project, "cid": a.con, "wid": a.worker["id"], "gid": a.scim_group,
        "oid": a.org, "org_id": a.org, "name": "package.zip",
        "rid": a.run if path.startswith("/api/agent/") else a.rec,
        "aid": a.arch if path.startswith("/api/architectures") else a.agent,
        "uid": a.scim_user if path.startswith("/scim/") else a.uid,
        "bid": a.board if path.startswith("/api/boards/") else "pb_" + a.org,
        "tid": (a.task if path.startswith("/api/vpc/") else a.scim_tid if path.startswith("/api/org/scim/")
                else TPL if path.startswith("/api/catalog/") else a.token),
    }
    assert name in by_prefix, f"path parameter {{{name}}} of {path} is not classified in _param_value"
    return by_prefix[name]


def _caller(m: str, path: str, b: Tenant) -> tuple[str, dict]:
    """(credential kind, headers) of tenant B for this route."""
    kind = MACHINE_ROUTES.get((m, path), "user")
    if kind == "agent":
        return kind, {"Authorization": f"Bearer {b.agent_token}"}
    if kind == "vpc":
        return kind, {"Authorization": f"Bearer {b.worker_token}"}
    if kind == "scim":
        return kind, {"Authorization": f"Bearer {b.scim_token}"}
    if kind == "capture":
        return kind, {"X-Capture-Token": b.cap_token, "Content-Type": "application/json"}
    return kind, b.h


def test_object_routes_refuse_another_organisation(tenants, monkeypatch):
    """Every route with a path parameter, called by organisation B (an admin: every customer role permission) on
    organisation A's object, answers 403 or 404 - for users and for machine credentials alike."""
    a, b = tenants
    spec = _spec()
    leaks, checked = [], 0
    with _client("198.51.100.14", raise_errors=False) as c:
        for m, path, _ in _routes():
            names = re.findall(r"\{([^}]+)\}", path)
            if not names or (m, path) in SHARED_PARAM:
                continue
            url = path
            for n in names:
                url = url.replace("{" + n + "}", _param_value(path, n, a))
            kind, headers = _caller(m, path, b)
            kw = _request_kwargs(spec, m, path)
            if kind == "vpc" and path.endswith("/file"):
                kw = {"content": b"a,b\n1,2\n"}
            if kind == "capture":
                kw = {"content": b'{"samples": [[1.0]]}'}
            if kind == "scim" and m in ("PUT", "PATCH"):     # SCIM routes read their JSON body themselves
                kw = {"json": {"schemas": [], "userName": "x@t.test", "displayName": "x", "Operations": []}}
            r = c.request(m, url, headers=headers, **kw)
            checked += 1
            ok = {"user": (403, 404), "capture": (401,)}.get(kind, (404,))
            if r.status_code not in ok or (r.status_code == 404 and r.json().get("detail") == "Not Found"):
                leaks.append(f"{kind}: {m} {path} -> {r.status_code} {r.text[:120]}")
    assert checked > 80
    assert not leaks, leaks


def test_object_fixtures_are_reachable_by_their_owner(tenants):
    """The control: the objects exist and their own organisation reaches them (so the 404s above are refusals)."""
    a, _ = tenants
    with _client("198.51.100.15") as c:
        for url in (f"/api/jobs/{a.job}", f"/api/datasets/{a.ds}", f"/api/projects/{a.project}",
                    f"/api/recordings/{a.rec}", f"/api/vpc/tasks/{a.task}", f"/api/packages/{a.job}",
                    f"/api/automl/studies/{a.study}/packages"):
            r = c.get(url, headers=a.h)
            assert r.status_code == 200, (url, r.status_code, r.text[:200])
        assert c.get(f"/scim/v2/Users/{a.scim_user}",
                     headers={"Authorization": f"Bearer {a.scim_token}"}).status_code == 200
        assert any(x["id"] == a.arch for x in c.get("/api/architectures", headers=a.h).json()["architectures"])
        assert any(x["id"] == a.con for x in c.get("/api/connectors", headers=a.h).json()["connections"])
        assert any(x["id"] == a.token for x in c.get("/api/me/tokens", headers=a.h).json())
        r = c.post(f"/api/agent/runs/{a.run}/result", headers={"Authorization": f"Bearer {a.agent_token}"},
                   json={"ok": False, "error": "control"})
        assert r.status_code != 404, r.text


# ids carried in a query string or a body: (method, path) -> function(A, B) -> (url, request kwargs)
def BODY_REFS(a: Tenant, b: Tenant) -> dict:
    t = sai_engine.MCU_TARGETS[0]
    return {
        ("POST", "/api/recordings/{rid}/suggest"): (f"/api/recordings/{b.rec}/suggest", {"json": {"job_id": a.job}}),
        ("POST", "/api/recordings/dataset"): ("/api/recordings/dataset",
                                              {"json": {"recording_ids": [a.rec], "template_id": TPL}}),
        ("POST", "/api/automl/site-studies"): ("/api/automl/site-studies", {"json": {
            "connection_id": a.con, "task": "classification", "target": "y", "key": "k"}}),
        ("POST", "/api/datasets/physics"): ("/api/datasets/physics", {"json": {"mix_with_dataset_id": a.ds}}),
        ("POST", "/api/recommend"): ("/api/recommend", {"json": {"template_id": TPL, "dataset_id": a.ds}}),
        ("POST", "/api/projects"): ("/api/projects", {"json": {"template_id": TPL, "dataset_id": a.ds}}),
        ("POST", "/api/jobs/{jid}/drift"): (f"/api/jobs/{b.job}/drift", {"json": {"dataset_id": a.ds}}),
        ("POST", "/api/jobs/{jid}/drift#recording"): (f"/api/jobs/{b.job}/drift", {"json": {"recording_id": a.rec}}),
        ("POST", "/api/automl/preview"): ("/api/automl/preview", {"json": {"dataset_id": a.ds}}),
        ("POST", "/api/automl/studies"): ("/api/automl/studies", {"json": {"dataset_id": a.ds}}),
        ("POST", "/api/models/preview"): ("/api/models/preview", {"json": {"dataset_id": a.ds}}),
        ("POST", "/api/models/fitcheck"): ("/api/models/fitcheck", {"json": {"dataset_id": a.ds}}),
        ("POST", "/api/multimodel"): ("/api/multimodel", {"json": {"job_ids": [a.job, b.job], "target": t}}),
        ("GET", "/api/architectures"): (f"/api/architectures?dataset_id={a.ds}", {}),
        ("POST", "/api/architectures/verify"): ("/api/architectures/verify", {"json": {"ids": [a.arch]}}),
        ("POST", "/api/studio/basetrain"): ("/api/studio/basetrain", {"json": {"template_id": TPL, "dataset_id": a.ds}}),
        ("POST", "/api/boards/runs"): ("/api/boards/runs", {"json": {"job_id": a.job}}),
        ("GET", "/api/boards/runs"): (f"/api/boards/runs?job_id={a.job}", {}),
        ("PUT", "/api/onboarding"): ("/api/onboarding", {"json": {"dataset_id": a.ds}}),
        ("PUT", "/api/onboarding#job"): ("/api/onboarding", {"json": {"job_id": a.job}}),
        ("GET", "/api/onboarding/results"): (f"/api/onboarding/results?job_id={a.job}", {}),
        ("POST", "/api/jobs/{jid}/devboard"): (f"/api/jobs/{b.job}/devboard",
                                               {"json": {"target": t, "inputs": {"dataset_id": a.ds}}}),
        **{(m, p): (f"{p}?org_id={a.org}", {}) for m, p in (
            ("GET", "/api/org/security"), ("PUT", "/api/org/security"), ("PUT", "/api/org/sso"),
            ("POST", "/api/org/sso/test"), ("GET", "/api/admin/audit/export"), ("GET", "/api/org/saml"),
            ("PUT", "/api/org/saml"), ("GET", "/api/org/ip-allowlist"), ("PUT", "/api/org/ip-allowlist"),
            ("GET", "/api/org/scim"), ("POST", "/api/org/scim/tokens"), ("PUT", "/api/org/scim/mapping"),
            ("POST", "/api/org/sso/domains"), ("POST", "/api/org/sso/domains/verify"))},       # round 20
    }


# id-like fields that name shared things, not an organisation's object (reviewed)
SHARED_ID_FIELDS = {"template_id": "pool model types are shared by every organisation",
                    "board_id": "farm boards are shared (the plan limits which kinds a customer may use)"}
# (method, path) with an id field handled outside BODY_REFS, and why
ID_FIELD_REVIEWED = {
    ("POST", "/api/admin/users"): "org_id is honoured for platform admins only (test_admin_user_org_id_is_ignored...)",
    ("GET", "/api/org/usage"): "org_id is honoured for platform admins only (test_usage_org_id_is_ignored...)",
    ("GET", "/api/org/usage/statement"): "org_id is honoured for platform admins only (test_usage_org_id_is_ignored...)",
    ("GET", "/api/admin/onboarding"): "org_id is honoured for platform admins only "
                                      "(test_round20_onboarding: test_org_admin_sees_only_their_organisation)",
    ("GET", "/api/admin/onboarding/export"): "org_id is honoured for platform admins only "
                                             "(test_round20_onboarding: test_org_admin_sees_only_their_organisation)",
    ("GET", "/api/admin/users"): "org_id narrows the list for platform admins only; an org admin stays scoped to their "
                                 "own organisation (test_round22_paging: test_admin_users_are_paged)",
    ("GET", "/api/jobs"): "before_id is a paging cursor compared as a string inside the caller's organisation-scoped "
                          "query; it never reads the job it names (test_round22_paging)",
    ("POST", "/api/admin/sso-domains/verify"): "platform admins only: marks a domain verified for any organisation "
                                               "(round 20, test_round20_security.py checks the refusal)",
}


def test_every_id_field_in_a_query_or_body_is_classified(tenants):
    a, b = tenants
    spec, comps = _spec(), None
    comps = spec.get("components", {}).get("schemas", {})
    refs = BODY_REFS(a, b)

    def props(s):
        if "$ref" in s:
            return props(comps[s["$ref"].split("/")[-1]])
        return list((s.get("properties") or {})) + [p for x in s.get("anyOf", []) for p in props(x)]
    missing = []
    for m, path, r in _routes():
        op = spec["paths"].get(path, {}).get(m.lower(), {})
        fields = [p["name"] for p in op.get("parameters", []) if p.get("in") == "query"]
        for ct in ((op.get("requestBody") or {}).get("content") or {}).values():
            fields += props(ct["schema"])
        ids = {f for f in fields if re.search(r"(^|_)ids?$", f)} - set(SHARED_ID_FIELDS)
        if ids and (m, path) not in refs and (m, path) not in ID_FIELD_REVIEWED:
            missing.append(f"{m} {path} {sorted(ids)}")
    assert not missing, f"routes taking object ids in the query or body, not checked across organisations: {missing}"


def test_ids_in_query_or_body_refuse_another_organisation(tenants, monkeypatch):
    a, b = tenants
    monkeypatch.setattr(multimodel, "available", lambda: True)     # reach the ownership check without the plugin
    spec = _spec()
    leaks = []
    with _client("198.51.100.16", raise_errors=False) as c:
        for (m, path), (url, extra) in BODY_REFS(a, b).items():
            p = path.split("#")[0]
            kw = _request_kwargs(spec, m, p, extra.get("json"))
            r = c.request(m, url, headers=b.h, **kw)
            if r.status_code not in (403, 404):
                leaks.append(f"{m} {path} -> {r.status_code} {r.text[:160]}")
    assert not leaks, leaks


def test_admin_user_org_id_is_ignored_for_organisation_admins(tenants):
    a, b = tenants
    with _client("198.51.100.17") as c:
        r = c.post("/api/admin/users", headers=b.h, json={"email": f"x-{uuid.uuid4().hex[:6]}@t.test", "name": "X",
                                                          "role": "admin", "password": "password-123",
                                                          "org_id": a.org})
        assert r.status_code == 200 and r.json()["org_id"] == b.org


def test_usage_org_id_is_ignored_for_organisation_admins(tenants):
    a, b = tenants
    with _client("198.51.100.19") as c:
        r = c.get(f"/api/org/usage?org_id={a.org}", headers=b.h)
        assert r.status_code == 200 and r.json()["org"]["id"] == b.org, r.text[:300]
        r = c.get(f"/api/org/usage/statement?org_id={a.org}&format=json", headers=b.h)
        assert r.status_code == 200 and a.org not in r.text, r.text[:300]


def test_capture_token_of_another_recording_is_refused(tenants):
    a, b = tenants
    with _client("198.51.100.18") as c:
        r = c.post(f"/api/capture/{a.cap['id']}/push", headers={"X-Capture-Token": b.cap_token,
                                                                 "Content-Type": "application/json"},
                   content=b'{"samples": [[1.0]]}')
        assert r.status_code == 401
        r = c.post(f"/api/capture/{a.cap['id']}/push", headers={"X-Capture-Token": a.cap_token,
                                                                 "Content-Type": "application/json"},
                   content=b'{"samples": [[1.0]]}')
        assert r.status_code == 200, r.text


# ---- 2. rate limits ---------------------------------------------------------------------------------------------
@pytest.fixture
def limits(monkeypatch):
    def set_(spec: str = ""):
        monkeypatch.setenv("SAI_PLATFORM_RATE_LIMITS", spec or "on")
    set_()
    return set_


def _ip():
    return f"203.0.{uuid.uuid4().int % 250 + 1}.{uuid.uuid4().int % 250 + 1}"


def test_login_is_limited_per_client_with_retry_after(limits):
    limits("login=3/60")
    ip = _ip()
    with _client(ip) as c:
        for _ in range(3):
            assert c.post("/api/auth/login", json={"email": "no@t.test", "password": "x"}).status_code == 401
        r = c.post("/api/auth/login", json={"email": "no@t.test", "password": "x"})
        assert r.status_code == 429 and 1 <= int(r.headers["Retry-After"]) <= 60
        assert "too many" in r.json()["detail"]
    with _client(_ip()) as c:                                   # another client is not affected
        assert c.post("/api/auth/login", json={"email": "no@t.test", "password": "x"}).status_code == 401
    with db.conn() as cc:                                       # counted in the database: shared by every process
        assert cc.execute("SELECT COUNT(*) FROM rate_hits WHERE key=?", (f"login:{ip}",)).fetchone()[0] == 3


def test_rate_limits_follow_trusted_proxies_and_ignore_spoofed_forwarding(limits, monkeypatch):
    limits("login=2/60")
    proxy = "10.9.8.7"
    monkeypatch.setattr(config, "TRUSTED_PROXIES", proxy)
    with _client(proxy) as c:
        for _ in range(2):
            c.post("/api/auth/login", json={"email": "no@t.test", "password": "x"},
                   headers={"X-Forwarded-For": "192.0.2.10"})
        r = c.post("/api/auth/login", json={"email": "no@t.test", "password": "x"},
                   headers={"X-Forwarded-For": "192.0.2.10"})
        assert r.status_code == 429                          # the client behind the proxy is limited ...
        r = c.post("/api/auth/login", json={"email": "no@t.test", "password": "x"},
                   headers={"X-Forwarded-For": "192.0.2.11"})
        assert r.status_code == 401                          # ... not everyone behind the proxy
    ip = _ip()
    with _client(ip) as c:                                   # an untrusted peer cannot spoof its way to new buckets
        codes = [c.post("/api/auth/login", json={"email": "no@t.test", "password": "x"},
                        headers={"X-Forwarded-For": f"192.0.2.{20 + i}"}).status_code for i in range(3)]
        assert codes == [401, 401, 429]


def test_ipv6_clients_share_their_64(limits):
    limits("login=2/60")
    p = f"2001:db8:{uuid.uuid4().int % 9999:x}:1::"
    codes = []
    for host in ("a", "b", "c"):
        with _client(p + host) as c:
            codes.append(c.post("/api/auth/login", json={"email": "no@t.test", "password": "x"}).status_code)
    assert codes == [401, 401, 429]


def test_failed_passwords_are_limited_per_client_across_accounts(limits):
    limits("login_fail_ip=3/900")
    email = f"spray-{uuid.uuid4().hex[:6]}@t.test"
    auth.create_user(auth.PLATFORM_ORG, email, "S", "engineer", "right-password")
    with _client(_ip()) as c:
        for i in range(3):                                   # password spraying: one try per account
            assert c.post("/api/auth/login", json={"email": f"o{i}-{email}", "password": "x"}).status_code == 401
        r = c.post("/api/auth/login", json={"email": email, "password": "right-password"})
        assert r.status_code == 429 and "Retry-After" in r.headers
    with _client(_ip()) as c:                                # the account itself is not locked out
        assert c.post("/api/auth/login", json={"email": email, "password": "right-password"}).status_code == 200


def test_account_and_client_throttle_answers_429(limits):
    limits("login=1000/60")
    email = f"thr-{uuid.uuid4().hex[:6]}@t.test"
    auth.create_user(auth.PLATFORM_ORG, email, "T", "engineer", "right-password")
    with _client(_ip()) as c:
        for _ in range(auth.FAIL_MAX):
            c.post("/api/auth/login", json={"email": email, "password": "nope"})
        r = c.post("/api/auth/login", json={"email": email, "password": "right-password"})
        assert r.status_code == 429 and int(r.headers["Retry-After"]) == auth.FAIL_WINDOW_S
        assert "login_throttled" in [x["action"] for x in auth.audit_log(None, 50)]


def test_second_step_sso_and_agent_registration_are_limited(limits):
    limits("mfa=2/60,sso=2/60,agent_register=2/60")
    with _client(_ip()) as c:
        assert [c.post("/api/auth/2fa", json={"mfa_token": "x", "code": "1"}).status_code for _ in range(3)] == \
            [401, 401, 429]
        assert [c.get("/api/auth/sso/discover?email=a@b.test").status_code for _ in range(3)] == [200, 200, 429]
        assert [c.post("/api/agent/register", json={}).status_code for _ in range(3)] == [401, 401, 429]


def test_scim_is_limited_with_a_scim_error(limits, tenants):
    a, _ = tenants
    limits("scim=2/60")
    with _client(_ip()) as c:
        h = {"Authorization": f"Bearer {a.scim_token}"}
        assert [c.get("/scim/v2/Users", headers=h).status_code for _ in range(2)] == [200, 200]
        r = c.get("/scim/v2/Users", headers=h)
        assert r.status_code == 429 and r.headers["content-type"].startswith("application/scim+json")
        assert r.json()["status"] == "429" and int(r.headers["Retry-After"]) >= 1


def test_credential_creation_is_limited_per_user(limits, tenants):
    a, _ = tenants
    limits("credential=2/3600")
    with _client(_ip()) as c:
        codes = [c.post("/api/me/tokens", headers=a.h, json={"name": f"t{i}", "scopes": ["read"]}).status_code
                 for i in range(3)]
        assert codes == [200, 200, 429]
        assert c.post("/api/org/scim/tokens", headers=a.h, json={"name": "x"}).status_code == 429   # same budget


def test_limits_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("SAI_PLATFORM_RATE_LIMITS", "0")
    with _client(_ip()) as c:
        assert all(c.post("/api/auth/login", json={"email": f"no{i}@t.test", "password": "x"}).status_code == 401
                   for i in range(25))
    assert ratelimit.rule("login") == ratelimit.RULES["login"]


# ---- 3. HTTP hardening ------------------------------------------------------------------------------------------
def test_security_headers_and_csp():
    with _client() as c:
        for url in ("/", "/app.js", "/api/health", "/api/me"):
            r = c.get(url)
            h = r.headers
            csp = h["content-security-policy"]
            assert "script-src 'self'" in csp and "frame-ancestors 'none'" in csp and "object-src 'none'" in csp
            assert "'unsafe-inline'" not in csp.replace("style-src-attr 'unsafe-inline'", "")
            assert "'unsafe-eval'" not in csp
            assert h["x-frame-options"] == "DENY" and h["x-content-type-options"] == "nosniff"
            assert h["referrer-policy"] == "no-referrer" and "camera=()" in h["permissions-policy"]
            assert h["cross-origin-opener-policy"] == "same-origin"
            assert "strict-transport-security" not in h                    # plain HTTP: no HSTS
        assert c.get("/api/me").headers["cache-control"] == "no-store"
    with _client(https=True) as c:
        assert c.get("/").headers["strict-transport-security"].startswith("max-age=31536000")


def test_the_spa_has_nothing_inline_that_the_csp_would_block():
    front = config.ROOT / "frontend"
    html = (front / "index.html").read_text()
    js = (front / "app.js").read_text()
    assert not re.search(r"<script(?![^>]*\bsrc=)", html), "inline <script> in index.html"
    assert "<style" not in html + js, "<style> element (CSP style-src 'self')"
    assert not re.search(r"\son[a-z]+\s*=\s*[\"']", html + js), "inline event handler attribute"
    assert not re.search(r"javascript:", html + js) and "eval(" not in js and "new Function" not in js


def test_api_schema_pages_are_off_by_default():
    with _client() as c:
        for url in ("/openapi.json", "/docs", "/redoc"):
            assert c.get(url).status_code == 404


def test_cross_site_cookie_requests_are_refused():
    with _client(_ip()) as c:
        r = c.post("/api/auth/login", json={"email": os.environ["SAI_PLATFORM_ADMIN_EMAIL"],
                                            "password": os.environ["SAI_PLATFORM_ADMIN_PASSWORD"]})
        assert r.status_code == 200 and c.cookies.get("sai_session")
        evil = {"Origin": "https://evil.example"}
        r = c.post("/api/admin/queue/pause", json={"paused": False}, headers=evil)
        assert r.status_code == 403 and "cross-site" in r.json()["detail"]
        r = c.post("/api/admin/queue/pause", json={"paused": False}, headers={"Sec-Fetch-Site": "cross-site"})
        assert r.status_code == 403
        r = c.post("/api/admin/queue/pause", json={"paused": False}, headers={"Sec-Fetch-Site": "same-site"})
        assert r.status_code == 403                                  # a sibling subdomain is another origin
        r = c.post("/api/admin/queue/pause", json={"paused": False}, headers={"Origin": "null"})
        assert r.status_code == 403
        assert c.get("/api/me", headers=evil).status_code == 200      # reads are not state changes
        r = c.post("/api/admin/queue/pause", json={"paused": False},
                   headers={"Origin": "http://testserver", "Sec-Fetch-Site": "same-origin"})
        assert r.status_code == 200                                   # the SPA itself
        assert c.post("/api/admin/queue/pause", json={"paused": False}).status_code == 200    # non-browser client
        tok = c.post("/api/auth/login", json={"email": os.environ["SAI_PLATFORM_ADMIN_EMAIL"],
                                                  "password": os.environ["SAI_PLATFORM_ADMIN_PASSWORD"]}).json()["token"]
        r = c.post("/api/admin/queue/pause", json={"paused": False},
                   headers={**evil, "Authorization": f"Bearer {tok}"})
        assert r.status_code == 200                                   # a bearer token is never sent by a forger
        r = c.post("/api/auth/saml/org_nope/acs", data={"SAMLResponse": "x"}, headers=evil)
        assert r.status_code != 403                                   # the IdP posts the ACS cross-site
        r = c.post("/api/auth/login", json={"email": "x@t.test", "password": "x"}, headers=evil)
        assert r.status_code == 403                                   # no login CSRF either


def test_body_limits(monkeypatch):
    monkeypatch.setattr(config, "MAX_BODY_BYTES", 1000)
    with _client(_ip()) as c:
        ah = _admin(c)
        r = c.post("/api/admin/queue/pause", headers=ah, json={"paused": False, "pad": "x" * 2000})
        assert r.status_code == 413
        r = c.post("/api/admin/queue/pause", headers={**ah, "Content-Type": "application/json"},
                   content=(b for b in [b'{"paused": false, "pad": "', b"x" * 2000, b'"}']))   # chunked: counted
        assert r.status_code == 413
        assert c.post("/api/admin/queue/pause", headers=ah, json={"paused": False}).status_code == 200


def test_capture_push_stops_reading_at_16_mb(tenants):
    a, _ = tenants
    with _client(_ip()) as c:
        big = (b"x" * (1 << 20) for _ in range(17))
        r = c.post(f"/api/capture/{a.cap['id']}/push", headers={"X-Capture-Token": a.cap_token,
                                                                 "Content-Type": "application/json"}, content=big)
        assert r.status_code == 413


# ---- 4. single sign-on domains ----------------------------------------------------------------------------------
def test_sso_email_domain_is_exclusive_to_one_organisation(tenants, monkeypatch):
    """Round 19: the first organisation to enable a domain owned it (still the rule with
    SAI_PLATFORM_SSO_UNVERIFIED_DOMAINS=allow). Round 20 (the default): ownership is proven by DNS; claims grant
    nothing, and a verified domain is exclusive (tests/test_round20_security.py covers the DNS proof)."""
    from backend import ssodomains
    a, b = tenants
    monkeypatch.setattr(config, "SSO_UNVERIFIED_DOMAINS", "allow")
    dom = f"corp-{uuid.uuid4().hex[:6]}.test"
    body = {"issuer": "https://idp.example.com/realms/x", "client_id": "c", "client_secret": "s", "domains": [dom]}
    sso.set_config(a.org, a.uid, body)
    with pytest.raises(sso.SSOError) as e:
        sso.set_config(b.org, b.uid, body)
    assert e.value.status == 409 and dom in str(e.value)
    sso.set_config(b.org, b.uid, {**body, "enabled": False})           # a disabled configuration claims nothing
    assert sso.for_email(f"x@{dom}")["org_id"] == a.org
    sso.set_config(a.org, a.uid, {**body, "enabled": False})
    sso.set_config(b.org, b.uid, body)                                  # released: the other organisation may use it
    assert sso.for_email(f"x@{dom}")["org_id"] == b.org
    sso.set_config(b.org, b.uid, {**body, "enabled": False})
    # verified domains (the default policy)
    monkeypatch.setattr(config, "SSO_UNVERIFIED_DOMAINS", "deny")
    sso.set_config(a.org, a.uid, body)
    sso.set_config(b.org, b.uid, body)                                  # unproven claims do not exclude each other
    assert sso.for_email(f"x@{dom}") is None                            # ... and route nobody
    ssodomains.mark_verified(a.org, dom, "test")
    assert sso.for_email(f"x@{dom}")["org_id"] == a.org
    with pytest.raises(sso.SSOError) as e:
        sso.set_config(b.org, b.uid, body)                              # verified by A: B cannot enable it
    assert e.value.status == 409
    sso.set_config(a.org, a.uid, {**body, "enabled": False})
    sso.set_config(b.org, b.uid, {**body, "enabled": False})


# ---- 5. sessions --------------------------------------------------------------------------------------------------
def test_turning_on_2fa_ends_the_other_sessions_and_sign_in_mints_new_ids():
    from backend import mfa
    email = f"s2fa-{uuid.uuid4().hex[:6]}@t.test"
    auth.create_user(auth.PLATFORM_ORG, email, "S", "engineer", "password-123")
    with _client(_ip()) as c:
        r1 = c.post("/api/auth/login", json={"email": email, "password": "password-123"}).json()["token"]
        r2 = c.post("/api/auth/login", json={"email": email, "password": "password-123"}).json()["token"]
        assert r1 != r2                                   # every sign-in is a fresh session id
        h1, h2 = {"Authorization": f"Bearer {r1}"}, {"Authorization": f"Bearer {r2}"}
        c.cookies.clear()
        sec = c.post("/api/me/2fa/enrol", headers=h1).json()["secret"]
        assert c.post("/api/me/2fa/confirm", headers=h1, json={"code": mfa.totp(sec)}).status_code == 200
        assert c.get("/api/me", headers=h1).status_code == 200
        assert c.get("/api/me", headers=h2).status_code == 401
