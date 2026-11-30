# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform HTTP API and static frontend.

    uvicorn backend.app:app --port 8000

Every /api route except /api/health, /api/auth/login and the lab-agent routes needs a session (cookie or bearer).
Customer data (datasets, projects, jobs, board runs) is scoped to the caller's organisation.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import numpy as np
from xml.etree.ElementTree import ParseError as ET_ERRORS

from . import (approvals, archlib, archspec, auth, baselines, boards, commercial, config, connectors, data, db,
               devboard, features, insight, mlperf, opgaps, physics, pipeline, recordings, sai_engine, store, vpc)

app = FastAPI(title=config.BRAND_NAME, version=config.PLATFORM_VERSION)
FRONT = config.ROOT / "frontend"
_started = {"sim": None, "workers": []}
SINGLE_ORG = "org_customer"


@app.on_event("startup")
def _startup():
    db.init()
    auth.bootstrap()
    if config.MODE == "single" and auth.org(SINGLE_ORG) is None:
        auth.create_org(config.SINGLE_ORG_NAME, "professional", SINGLE_ORG)
    if config.SIM_BOARDS and _started["sim"] is None:
        # emulated QEMU boards when the toolchains + QEMU exist (real firmware), else the simulated stand-in
        _started["sim"] = boards.EmulatedAgent() if boards.EmulatedAgent.usable() else boards.SimulatedAgent()
        _started["sim"].start()
    if config.INPROC_WORKERS and not _started["workers"]:
        _started["workers"] = pipeline.start_inprocess_workers(config.INPROC_WORKERS)


def _bad(e: Exception, code: int = 400):
    raise HTTPException(code, str(e))


def _own(u: dict, org_id: str | None, what: str = "resource"):
    if not auth.can_see(u, org_id):
        raise HTTPException(404, f"unknown {what}")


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


@app.post("/api/auth/login")
def login(body: LoginIn, response: Response, request: Request):
    try:
        token, u = auth.login(body.email, body.password)
    except PermissionError as e:
        auth.audit(None, "login_failed", body.email.lower())
        raise HTTPException(401, str(e)) from None
    response.set_cookie("sai_session", token, httponly=True, samesite="lax", secure=_secure(request),
                        max_age=auth.SESSION_S)
    auth.audit(u, "login")
    return {"user": u, "token": token}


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
def change_password(body: PasswordIn, u: dict = Depends(auth.current)):
    try:
        auth.verify_password(u["email"], body.old)
        if len(body.new) < 8:
            raise ValueError("password must have at least 8 characters")
    except (PermissionError, ValueError) as e:
        _bad(e)
    with db.conn() as c:     # new password; every other session of this user is signed out
        c.execute("UPDATE users SET pw_hash=? WHERE id=?", (auth.hash_pw(body.new), u["id"]))
        c.execute("DELETE FROM sessions WHERE user_id=? AND token_hash<>?", (u["id"], auth._th(u["token"])))
    auth.audit(u, "password_changed")
    return {"ok": True}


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
    return {"plan": commercial.plan_of(u), "usage": commercial.counts(u["org_id"]), "plans": commercial.PLANS,
            "deployment": commercial.settings(u["org_id"])["deployment"], "metered": auth.usage(u["org_id"])}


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


@app.post("/api/admin/users")
def admin_user_create(body: UserIn, u: dict = Depends(auth.require("org_admin"))):
    org_id = body.org_id if auth.has(u, "platform_admin") and body.org_id else u["org_id"]
    if not auth.org(org_id):
        raise HTTPException(400, "unknown organisation")
    try:
        nu = auth.create_user(org_id, body.email, body.name, body.role, body.password)
    except ValueError as e:
        _bad(e)
    auth.audit(u, "user_created", nu["id"], {"email": nu["email"], "role": nu["role"], "org": org_id})
    return nu


@app.post("/api/admin/users/{uid}/disable")
def admin_user_disable(uid: str, u: dict = Depends(auth.require("org_admin"))):
    t = auth.user(uid)
    if not t or not auth.can_see(u, t["org_id"]) or uid == u["id"]:
        raise HTTPException(404, "unknown user")
    with db.conn() as c:
        c.execute("UPDATE users SET disabled=1 WHERE id=?", (uid,))
        c.execute("DELETE FROM sessions WHERE user_id=?", (uid,))
    auth.audit(u, "user_disabled", uid)
    return {"ok": True}


@app.get("/api/admin/audit")
def admin_audit(u: dict = Depends(auth.require("org_admin"))):
    return auth.audit_log(auth.scope(u))


@app.get("/api/admin/agents")
def admin_agents(u: dict = Depends(auth.require("farm_admin"))):
    return auth.agents()


@app.post("/api/admin/agents")
def admin_agent_create(body: dict, u: dict = Depends(auth.require("farm_admin"))):
    a, token = auth.create_agent(body.get("name") or "lab agent", (body.get("partner") or "").strip()[:80] or None)
    auth.audit(u, "agent_created", a["id"], {"name": a["name"]})
    return {**a, "token": token, "note": "shown once; store it on the lab PC"}


@app.post("/api/admin/agents/{aid}/disable")
def admin_agent_disable(aid: str, u: dict = Depends(auth.require("farm_admin"))):
    auth.disable_agent(aid)
    auth.audit(u, "agent_disabled", aid)
    return {"ok": True}


@app.get("/api/admin/queue")
def admin_queue(u: dict = Depends(auth.require("platform_admin"))):
    from . import retention
    return {**pipeline.queue_stats(), "retention": db.get_setting("retention_last"),
            "retention_days": retention.RETENTION_DAYS, "upload_ttl_days": retention.UPLOAD_TTL_DAYS}


@app.post("/api/admin/retention")
def admin_retention(u: dict = Depends(auth.require("platform_admin"))):
    from . import retention
    r = retention.sweep()
    auth.audit(u, "retention_sweep", "", {"freed_bytes": r["freed_bytes"], "removed": r["removed"]})
    return r


@app.post("/api/admin/queue/pause")
def admin_queue_pause(body: dict, u: dict = Depends(auth.require("platform_admin"))):
    pipeline.pause_workers(bool(body.get("paused")))
    auth.audit(u, "queue_paused" if body.get("paused") else "queue_resumed")
    return pipeline.queue_stats()


# ---- system ------------------------------------------------------------------------------------------------------
@app.get("/api/system")
def system(u: dict = Depends(auth.current)):
    return {"sai": sai_engine.version(), "targets": sai_engine.target_status(), "goals": pipeline.GOALS,
            "ops": {k: v["sai"] for k, v in archspec.OPS.items()}, "calibration": boards.calibration(),
            "sim_boards": config.SIM_BOARDS, "platform_version": config.PLATFORM_VERSION, "mode": config.MODE,
            "schema": db.version(), "licences": data.LICENCES, "pool_weights": pipeline.pool_weights_index(),
            "sai_compat": {"supported": {k: sorted(v) for k, v in sai_engine.SUPPORTED_SCHEMAS.items()},
                           "warnings": sorted(sai_engine.COMPAT_WARNINGS)},
            "measurements": len(boards.measurements())}


# ---- model pool --------------------------------------------------------------------------------------------------
@app.get("/api/catalog")
def catalog(drafts: bool = False, u: dict = Depends(auth.current)):
    out = []
    for t in store.templates(include_drafts=drafts and auth.has(u, "studio")):
        t = dict(t)
        t["sizes"] = {}
        for size, layers in t["variants"].items():
            try:
                n_out = len(t["labels"]) if t["task"] == "classification" else 1 if t["task"] == "regression" else \
                    t["input"]["channels"] * t["input"]["height"] * t["input"]["width"]
                spec = archspec.normalize({"input": t["input"], "layers": layers, "outputs": n_out})
                s = archspec.summary(spec)
                t["sizes"][size] = {"macs": s["macs"], "params": s["params"]}
            except archspec.SpecError as e:
                t["sizes"][size] = {"error": str(e)}
        out.append(t)
    return out


@app.get("/api/catalog/{tid}")
def catalog_item(tid: str, u: dict = Depends(auth.current)):
    t = store.template(tid)
    if not t or (t.get("status") == "draft" and not auth.has(u, "studio")):
        raise HTTPException(404, "unknown model type")
    return t


@app.post("/api/catalog")
def catalog_save(body: dict, u: dict = Depends(auth.require("studio"))):
    if body.get("status") == "published" and not auth.has(u, "publish"):
        raise HTTPException(403, "only researchers publish to the pool")
    body["author"] = body.get("author") or u["name"]
    try:
        t = store.save_template(body, u["org_id"])
    except (ValueError, archspec.SpecError) as e:
        _bad(e)
    auth.audit(u, f"template_{t['status']}", t["id"], {"version": t.get("version")})
    return t


@app.delete("/api/catalog/{tid}")
def catalog_delete(tid: str, u: dict = Depends(auth.require("studio"))):
    _busy(pipeline.active_jobs(("train", "basetrain", "recommend"), lambda p: p.get("template_id") == tid),
          "a project or job of this model type")
    try:
        store.delete_template(tid)
    except ValueError as e:
        _bad(e)
    auth.audit(u, "template_deleted", tid)
    return {"ok": True}


# ---- datasets ----------------------------------------------------------------------------------------------------
def _tpl(tid, u: dict | None = None):
    """A template the caller may use: customers get published (and deprecated, for old projects) ones only."""
    t = store.template(tid)
    if not t or (u is not None and t.get("status") == "draft" and not auth.has(u, "studio")):
        raise HTTPException(404, "unknown model type")
    return t


async def _stage_upload(file: UploadFile, limit: int) -> Path:
    """Stream an upload to uploads/ in 1 MB chunks (constant memory), stopping at the limit."""
    dst = config.DATA_DIR / "uploads" / f"ingest_{uuid.uuid4().hex}"
    total = 0
    try:
        with open(dst, "wb") as f:
            while True:
                chunk = await file.read(1 << 20)
                if not chunk:
                    break
                total += len(chunk)
                if total > limit:
                    raise HTTPException(413, f"file larger than {limit // (1 << 20)} MB")
                f.write(chunk)
    except BaseException:
        dst.unlink(missing_ok=True)
        raise
    return dst


MAX_MODEL_BYTES = 256 * 1024 * 1024        # an MCU model is far smaller; this bounds the explorer upload


def _busy(jobs: list[dict], what: str):
    """409 when a job that does the same thing is still queued or running (double clicks, second tabs)."""
    if jobs:
        j = jobs[0]
        raise HTTPException(409, f"{what} is already {j['status']} (job {j['id']}); wait for it or cancel it first")


def _ds(did: str, u: dict) -> dict:
    d = store.dataset(did)
    if not d:
        raise HTTPException(404, "unknown dataset")
    _own(u, d.get("org_id"), "dataset")
    return d


@app.post("/api/datasets/preview")
async def dataset_preview(file: UploadFile = File(...), u: dict = Depends(auth.current)):
    """CSV header, first rows and a guessed column mapping for the mapping step."""
    raw = await file.read(2_000_000)
    try:
        return data.csv_preview(raw)
    except data.DataError as e:
        _bad(e)


@app.post("/api/datasets/upload")
async def dataset_upload(template_id: str = Form(...), file: UploadFile = File(...), window: int | None = Form(None),
                         hop: int | None = Form(None), mapping: str | None = Form(None),
                         licence: str | None = Form(None), u: dict = Depends(auth.current)):
    tpl = _tpl(template_id, u)
    try:
        m = json.loads(mapping) if mapping else None
    except json.JSONDecodeError as e:
        _bad(e)
    staged = await _stage_upload(file, config.MAX_UPLOAD_BYTES)
    size = staged.stat().st_size
    if size > config.INLINE_INGEST_BYTES:
        # big file: a worker parses it; the client polls the job and gets the dataset from its result
        job = pipeline.create("ingest", {"path": str(staged), "filename": file.filename or "upload.csv",
                                         "template_id": template_id, "window": window, "hop": hop, "mapping": m,
                                         "licence": licence or "unknown"}, org_id=u["org_id"], user_id=u["id"], priority=1)
        auth.audit(u, "dataset_upload_queued", job["id"], {"name": file.filename, "bytes": size})
        auth.meter(u["org_id"], "upload_bytes", size, job["id"])
        return JSONResponse({"job": {"id": job["id"], "status": job["status"]}}, status_code=202)
    try:
        raw = staged.read_bytes()
        # parsing / feature extraction is CPU work: keep it off the event loop
        meta = await run_in_threadpool(data.ingest_bytes, raw, file.filename or "upload.csv", tpl, window=window,
                                       hop=hop, mapping=m, licence=licence or "unknown")
    except data.DataError as e:
        _bad(e)
    finally:
        staged.unlink(missing_ok=True)
    store.add_dataset(meta, u["org_id"])
    auth.audit(u, "dataset_uploaded", meta["id"], {"name": meta.get("name"), "n": meta.get("n")})
    auth.meter(u["org_id"], "upload_bytes", size, meta["id"])
    return meta


@app.post("/api/datasets/series")
async def dataset_series_upload(file: UploadFile = File(...), series_col: str | None = Form(None),
                                time_col: str | None = Form(None), value_col: str | None = Form(None),
                                licence: str | None = Form(None), u: dict = Depends(auth.current)):
    """Long-format time series (one row per series and time) for forecasting studies."""
    staged = await _stage_upload(file, config.MAX_UPLOAD_BYTES)
    try:
        raw = staged.read_bytes()
        meta = await run_in_threadpool(data.from_series_csv, raw, file.filename or "series.csv", licence or "unknown",
                                       series_col or None, time_col or None, value_col or None)
    except data.DataError as e:
        _bad(e)
    finally:
        staged.unlink(missing_ok=True)
    store.add_dataset(meta, u["org_id"])
    auth.audit(u, "dataset_uploaded", meta["id"], {"name": meta.get("name"), "n": meta.get("n"), "kind": "series"})
    return meta


@app.post("/api/datasets/series-demo")
def dataset_series_demo(body: dict | None = None, u: dict = Depends(auth.current)):
    b = body or {}
    try:
        meta = data.series_demo(int(b.get("series", 12)), int(b.get("length", 144)), int(b.get("season", 12)),
                                anomalies=bool(b.get("anomalies", True)))
    except (data.DataError, ValueError) as e:
        _bad(e)
    store.add_dataset(meta, u["org_id"])
    return meta


class UrlIn(BaseModel):
    template_id: str
    url: str
    window: int | None = None
    hop: int | None = None
    licence: str = "unknown"


@app.post("/api/datasets/url")
def dataset_url(body: UrlIn, u: dict = Depends(auth.current)):
    try:
        meta = data.ingest_url(body.url, _tpl(body.template_id, u), window=body.window, hop=body.hop,
                               licence=body.licence)
    except (data.DataError, OSError) as e:
        _bad(e)
    store.add_dataset(meta, u["org_id"])
    auth.audit(u, "dataset_fetched", meta["id"], {"url": body.url})
    return meta


class DemoIn(BaseModel):
    template_id: str
    per_class: int = 300


@app.post("/api/datasets/demo")
def dataset_demo(body: DemoIn, u: dict = Depends(auth.current)):
    t = _tpl(body.template_id, u)
    if not t.get("synth"):
        raise HTTPException(400, "this model type has no synthetic demo data; upload a dataset")
    meta = data.from_synthetic(t, max(30, min(body.per_class, 2000)))
    store.add_dataset(meta, u["org_id"])
    return meta


# ---- physics-based augmentation ----------------------------------------------------------------------------------
@app.get("/api/physics/models")
def physics_models(u: dict = Depends(auth.current)):
    return physics.MODELS


class PhysicsIn(BaseModel):
    template_id: str
    params: dict = {}
    per_class: int = 200
    mix_with_dataset_id: str | None = None
    augment: dict | None = None
    name: str | None = None
    preview: bool = False


@app.post("/api/datasets/physics")
def dataset_physics(body: PhysicsIn, u: dict = Depends(auth.current)):
    """Simulated windows from the machine's own parameters (preview: frequencies + one window per class)."""
    t = _tpl(body.template_id, u)
    if body.mix_with_dataset_id:
        _ds(body.mix_with_dataset_id, u)
    try:
        if body.preview:
            model = physics.model_for(t)
            X, y, labels = physics.simulate(t, body.params, 1)
            return {"model": model, "frequencies": physics.frequencies(model, body.params),
                    "sample_rate": t["input"].get("sample_rate_hz"),
                    "examples": [{"label": labels[int(k)], "series": X[i, :, 0, :].round(4).tolist()}
                                 for i, k in enumerate(y)]}
        meta = physics.build(t, body.params, body.per_class, body.mix_with_dataset_id, body.augment, body.name)
    except data.DataError as e:
        _bad(e)
    store.add_dataset(meta, u["org_id"])
    auth.audit(u, "dataset_physics", meta["id"], {"model": meta["physics"]["model"], "mixed": body.mix_with_dataset_id})
    return meta


# ---- recordings: labelling tool and live capture ------------------------------------------------------------------
def _rec(rid: str, u: dict) -> dict:
    r = recordings.get(rid)
    if not r:
        raise HTTPException(404, "unknown recording")
    _own(u, r.get("org_id"), "recording")
    return r


@app.get("/api/recordings")
def recording_list(u: dict = Depends(auth.current)):
    return recordings.list_(auth.scope(u))


@app.post("/api/recordings/upload")
async def recording_upload(file: UploadFile = File(...), name: str | None = Form(None),
                           sample_rate: float | None = Form(None), licence: str = Form("proprietary"),
                           template_id: str | None = Form(None), u: dict = Depends(auth.current)):
    raw = await file.read(recordings.MAX_VALUES * 4)
    try:
        r = await run_in_threadpool(recordings.from_csv, raw, u["org_id"], u["id"], name or file.filename or "recording",
                                    sample_rate, licence, template_id)
    except data.DataError as e:
        _bad(e)
    auth.audit(u, "recording_uploaded", r["id"], {"name": r["name"]})
    return r


@app.get("/api/recordings/{rid}")
def recording_get(rid: str, u: dict = Depends(auth.current)):
    r = _rec(rid, u)
    r["samples"] = recordings.samples(r)
    return r


@app.get("/api/recordings/{rid}/view")
def recording_view(rid: str, start: int = 0, end: int | None = None, points: int = 1000, tail: int | None = None,
                   u: dict = Depends(auth.current)):
    return recordings.view(_rec(rid, u), start, end, points, tail)


class SpansIn(BaseModel):
    spans: list[dict]
    replace: bool = False
    labels: list[str] | None = None


@app.put("/api/recordings/{rid}/spans")
def recording_spans(rid: str, body: SpansIn, u: dict = Depends(auth.current)):
    _rec(rid, u)
    try:
        r = recordings.set_spans(rid, body.spans, body.replace)
        if body.labels is not None:
            r = recordings.set_labels(rid, body.labels)
    except data.DataError as e:
        _bad(e)
    return r


class SuggestIn(BaseModel):
    job_id: str
    hop: int | None = None
    min_conf: float = 0.6
    start: int = 0
    end: int | None = None


@app.post("/api/recordings/{rid}/suggest")
def recording_suggest(rid: str, body: SuggestIn, u: dict = Depends(auth.current)):
    r = _rec(rid, u)
    j = _job(body.job_id, u)
    if j["kind"] != "train" or j["status"] != "succeeded":
        raise HTTPException(400, "suggestions come from a finished project")
    try:
        return recordings.suggest(r, body.job_id, body.hop, body.min_conf, body.start, body.end)
    except (data.DataError, ValueError) as e:
        _bad(e)


class RecDatasetIn(BaseModel):
    recording_ids: list[str]
    template_id: str
    name: str = "Labelled recordings"
    window: int | None = None
    hop: int | None = None
    min_cover: float = 0.5
    licence: str | None = None


@app.post("/api/recordings/dataset")
def recording_dataset(body: RecDatasetIn, u: dict = Depends(auth.current)):
    recs = [_rec(x, u) for x in body.recording_ids]
    if not recs:
        raise HTTPException(400, "pick at least one recording")
    if any(r["status"] == "capturing" for r in recs):
        raise HTTPException(409, "stop the capture first")
    t = _tpl(body.template_id, u)
    try:
        meta = recordings.to_dataset(recs, t, body.name[:120], body.window, body.hop,
                                     max(0.1, min(body.min_cover, 1.0)), body.licence)
    except data.DataError as e:
        _bad(e)
    store.add_dataset(meta, u["org_id"])
    auth.audit(u, "dataset_from_recordings", meta["id"], {"recordings": body.recording_ids})
    return meta


@app.delete("/api/recordings/{rid}")
def recording_delete(rid: str, u: dict = Depends(auth.current)):
    r = _rec(rid, u)
    if r["status"] == "capturing":
        raise HTTPException(409, "stop the capture first")
    recordings.delete(rid)
    auth.audit(u, "recording_deleted", rid, {})
    return {"ok": True}


class CaptureIn(BaseModel):
    name: str = "Live capture"
    channels: list[str]
    sample_rate: float
    template_id: str | None = None
    licence: str = "proprietary"


@app.post("/api/recordings/capture")
def capture_start(body: CaptureIn, u: dict = Depends(auth.current)):
    open_ = [r for r in recordings.list_(u["org_id"]) if r["status"] == "capturing" and r.get("created_by") == u["id"]]
    if len(open_) >= 3:
        raise HTTPException(409, f"you already have {len(open_)} captures running; stop one first")
    try:
        r, token = recordings.start_capture(u["org_id"], u["id"], body.name, body.channels, body.sample_rate,
                                            body.template_id, body.licence)
    except data.DataError as e:
        _bad(e)
    auth.audit(u, "capture_started", r["id"], {"channels": len(body.channels)})
    return {**r, "token": token, "push_url": f"/api/capture/{r['id']}/push"}


@app.post("/api/capture/{rid}/push")
async def capture_push(rid: str, request: Request, x_capture_token: str = Header("")):
    """Device side: samples for a running capture (token from starting it; no user login)."""
    try:
        r = recordings.check_token(rid, x_capture_token)
    except PermissionError:
        raise HTTPException(401, "bad capture token") from None
    except data.DataError as e:
        _bad(e, 409)
    body = await request.body()
    if len(body) > 16 * 1024 * 1024:
        raise HTTPException(413, "at most 16 MB per request")
    try:
        arr = recordings.parse_push(body, request.headers.get("content-type", ""), len(r["channels"]))
        n = recordings.push(r, arr)
    except data.DataError as e:
        _bad(e)
    return {"received": int(len(arr)), "samples": n}


class MarkIn(BaseModel):
    label: str | None = None


@app.post("/api/recordings/{rid}/mark")
def capture_mark(rid: str, body: MarkIn, u: dict = Depends(auth.current)):
    _rec(rid, u)
    try:
        return recordings.mark(rid, body.label)
    except data.DataError as e:
        _bad(e)


@app.post("/api/recordings/{rid}/stop")
def capture_stop(rid: str, u: dict = Depends(auth.current)):
    _rec(rid, u)
    r = recordings.stop_capture(rid)
    auth.audit(u, "capture_stopped", rid, {"samples": recordings.samples(r)})
    return {**r, "samples": recordings.samples(r)}


# ---- data connectors (cloud storage, databases) -------------------------------------------------------------------
def _con(cid: str, u: dict) -> dict:
    c = connectors.get(cid)
    if not c:
        raise HTTPException(404, "unknown connection")
    _own(u, c.get("org_id"), "connection")
    return c


@app.get("/api/connectors")
def connector_list(u: dict = Depends(auth.current)):
    return {"kinds": connectors.KINDS, "connections": connectors.list_(auth.scope(u)),
            "private_endpoints": connectors.private_allowed()}


class ConnIn(BaseModel):
    kind: str = ""
    name: str = ""
    config: dict = {}
    secrets: dict = {}


@app.post("/api/connectors")
def connector_create(body: ConnIn, u: dict = Depends(auth.current)):
    try:
        c = connectors.create(u["org_id"], u["id"], body.kind, body.name, body.config, body.secrets)
    except data.DataError as e:
        _bad(e)
    auth.audit(u, "connection_created", c["id"], {"kind": c["kind"], "name": c["name"]})
    return c


@app.put("/api/connectors/{cid}")
def connector_update(cid: str, body: ConnIn, u: dict = Depends(auth.current)):
    _con(cid, u)
    try:
        c = connectors.update(cid, body.name or None, body.config, body.secrets)
    except data.DataError as e:
        _bad(e)
    auth.audit(u, "connection_updated", cid, {})
    return c


@app.delete("/api/connectors/{cid}")
def connector_delete(cid: str, u: dict = Depends(auth.current)):
    _con(cid, u)
    connectors.delete(cid)
    auth.audit(u, "connection_deleted", cid, {})
    return {"ok": True}


@app.post("/api/connectors/{cid}/test")
def connector_test(cid: str, u: dict = Depends(auth.current)):
    c = _con(cid, u)
    if c["config"].get("via_worker"):
        r = vpc.submit(c["org_id"] or u["org_id"], cid, "test", {})
        r = vpc.wait(r["id"], vpc.WAIT_S)
        if r["status"] == "succeeded":
            return r["result"]
        return {"ok": False, "detail": r.get("error") or "no VPC worker answered within 20 s (is one running?)"}
    try:
        return connectors.test(cid)
    except data.DataError as e:
        return {"ok": False, "detail": str(e)}


@app.get("/api/connectors/{cid}/browse")
def connector_browse(cid: str, prefix: str = "", u: dict = Depends(auth.current)):
    c = _con(cid, u)
    if c["config"].get("via_worker"):
        return _via_worker(c, "browse", {"prefix": prefix}, u)
    try:
        return {"items": connectors.browse(cid, prefix)}
    except (data.DataError, ET_ERRORS) as e:
        _bad(e)


class ConnImportIn(BaseModel):
    key: str | None = None            # object stores
    query: str | None = None          # databases
    as_: str = "dataset"              # dataset | recording
    template_id: str | None = None
    name: str | None = None
    window: int | None = None
    hop: int | None = None
    licence: str = "unknown"
    sample_rate: float | None = None
    mapping: dict | None = None

    model_config = {"populate_by_name": True}


def _ingest_connector(c: dict, b: "ConnImportIn", raw: bytes, fname: str, u: dict) -> dict:
    """Turn fetched bytes into a recording or a dataset (direct imports and VPC-worker imports alike)."""
    cid = c["id"]
    try:
        if b.as_ == "recording":
            if not fname.lower().endswith((".csv", ".txt")) and not b.query:
                raise data.DataError("recordings import CSV objects")
            r = recordings.from_csv(raw, u["org_id"], u["id"], b.name or fname, b.sample_rate, b.licence,
                                    b.template_id, source=f"connector:{c['kind']}")
            auth.audit(u, "recording_imported", r["id"], {"connection": cid, "key": b.key})
            return {"recording": r}
        if not b.template_id:
            raise data.DataError("choose the model type")
        meta = data.ingest_bytes(raw, fname if not b.query else "query.csv", _tpl(b.template_id, u), window=b.window,
                                 hop=b.hop, mapping=b.mapping, licence=b.licence)
    except (data.DataError, ET_ERRORS) as e:
        _bad(e)
    return _store_connector_dataset(c, b, meta, u)


def _store_connector_dataset(c: dict, b: "ConnImportIn", meta: dict, u: dict) -> dict:
    cid = c["id"]
    meta["source"] = f"connector:{c['kind']}"
    if b.name:
        meta["name"] = b.name[:120]
    store.add_dataset(meta, u["org_id"])
    auth.audit(u, "dataset_imported", meta["id"], {"connection": cid, "key": b.key, "query": bool(b.query)})
    return {"dataset": meta}


def _via_worker(c: dict, kind: str, payload: dict, u: dict):
    """Run a connector operation on the organisation's VPC worker; answer when it is done within ~20 s, else
    return the pending task for the UI to poll."""
    t = vpc.submit(c["org_id"] or u["org_id"], c["id"], kind, payload)
    t = vpc.wait(t["id"], vpc.WAIT_S)
    if t["status"] == "failed":
        raise HTTPException(400, f"VPC worker: {t['error']}")
    if t["status"] != "succeeded":
        online = [w for w in vpc.workers(c["org_id"]) if w["online"]]
        return JSONResponse({"pending": True, "task": t["id"], "workers_online": len(online),
                             "detail": "waiting for your VPC worker" + ("" if online else " (none is online)")},
                            status_code=202)
    return t["result"]


@app.post("/api/connectors/{cid}/import")
def connector_import(cid: str, body: dict, u: dict = Depends(auth.current)):
    c = _con(cid, u)
    b = ConnImportIn(**{("as_" if k == "as" else k): v for k, v in body.items()})
    if c["config"].get("via_worker"):
        if not (b.key or b.query):
            _bad("give an object key or a query")
        return _via_worker(c, "import", {"options": b.model_dump(), "user": {"id": u["id"], "org_id": u["org_id"]}}, u)
    try:
        if b.key:
            raw, fname = connectors.fetch(cid, b.key)
        elif b.query:
            raw, fname = connectors.time_to_seconds(connectors.query(cid, b.query)), f"{c['name']}-query.csv"
        else:
            raise data.DataError("give an object key or a query")
    except (data.DataError, ET_ERRORS) as e:
        _bad(e)
    return _ingest_connector(c, b, raw, fname, u)


# ---- customer-VPC workers -----------------------------------------------------------------------------------------
@app.get("/api/admin/vpc-workers")
def vpc_workers(u: dict = Depends(auth.require("org_admin"))):
    return vpc.workers(auth.scope(u))


@app.post("/api/admin/vpc-workers")
def vpc_worker_create(body: dict, u: dict = Depends(auth.require("org_admin"))):
    w, token = vpc.create_worker(u["org_id"], str(body.get("name") or "VPC worker"))
    auth.audit(u, "vpc_worker_created", w["id"], {"name": w["name"]})
    return {**w, "token": token, "note": "shown once; put it in the worker's environment (SAI_VPC_TOKEN)"}


@app.post("/api/admin/vpc-workers/{wid}/disable")
def vpc_worker_disable(wid: str, u: dict = Depends(auth.require("org_admin"))):
    w = next((x for x in vpc.workers(auth.scope(u)) if x["id"] == wid), None)
    if not w:
        raise HTTPException(404, "unknown worker")
    vpc.disable_worker(wid)
    auth.audit(u, "vpc_worker_disabled", wid)
    return {"ok": True}


def _vpc_worker(authorization: str | None = Header(None)) -> dict:
    tok = authorization[7:] if authorization and authorization.startswith("Bearer ") else ""
    w = vpc.worker_from_token(tok)
    if not w:
        raise HTTPException(401, "bad VPC worker token")
    return w


@app.post("/api/vpc/claim")
def vpc_claim(body: dict | None = None, w: dict = Depends(_vpc_worker)):
    vpc.heartbeat(w["id"], (body or {}).get("info") or {})
    t = vpc.claim(w)
    if not t:
        return Response(status_code=204)
    c = connectors.get(t["connection_id"])
    if not c:
        vpc.finish(t["id"], False, error="the connection was deleted")
        return Response(status_code=204)
    p = dict(t["payload"])
    p.pop("user", None)
    return {"id": t["id"], "kind": t["kind"], "payload": p,
            "connection": {"id": c["id"], "name": c["name"], "kind": c["kind"], "config": c["config"]}}


def _worker_task(tid: str, w: dict) -> dict:
    t = vpc.get(tid)
    if not t or t["org_id"] != w["org_id"] or t["worker_id"] != w["id"] or t["status"] != "running":
        raise HTTPException(404, "no such running task for this worker")
    return t


@app.post("/api/vpc/tasks/{tid}/complete")
def vpc_complete(tid: str, body: dict, w: dict = Depends(_vpc_worker)):
    t = _worker_task(tid, w)
    if t["kind"] == "import" and body.get("ok"):
        raise HTTPException(400, "import results are uploaded as a file")
    res = body.get("result") if isinstance(body.get("result"), dict) else None
    if t["kind"] == "automl":                 # allow-listed site report; nothing else is stored
        from . import automl_bridge
        res = automl_bridge.site_report(res) if res else None
        vpc.finish(tid, bool(body.get("ok")) and res is not None, res, body.get("error") or
                   (None if res is not None else "the worker returned no usable report"))
        return {"ok": True}
    if res and "items" in res:
        res = {"items": [{"key": str(i.get("key"))[:500], "size": i.get("size"), "modified": i.get("modified")}
                         for i in res["items"][:connectors.MAX_LIST]]}
    elif res:
        res = {"ok": bool(res.get("ok")), "detail": str(res.get("detail", ""))[:300]}
    vpc.finish(tid, bool(body.get("ok")), res, body.get("error"))
    return {"ok": True}


@app.post("/api/vpc/tasks/{tid}/file")
async def vpc_file(tid: str, request: Request, x_filename: str = Header("import.csv"),
                   w: dict = Depends(_vpc_worker)):
    t = _worker_task(tid, w)
    if t["kind"] != "import":
        raise HTTPException(400, "only import tasks upload a file")
    raw = await request.body()
    if len(raw) > config.MAX_UPLOAD_BYTES:
        vpc.finish(tid, False, error="file too large")
        raise HTTPException(413, "file too large")
    c = connectors.get(t["connection_id"])
    user = t["payload"]["user"]
    with db.conn() as con:
        r = con.execute("SELECT * FROM users WHERE id=?", (user["id"],)).fetchone()
    u = {**(db.row(r) if r else {}), "id": user["id"], "org_id": user["org_id"], "role": (db.row(r) if r else {}).get("role", "engineer")}
    b = ConnImportIn(**t["payload"]["options"])
    try:
        out = await run_in_threadpool(_ingest_connector, c, b, raw, x_filename.rsplit("/", 1)[-1][:120], u)
    except HTTPException as e:
        vpc.finish(tid, False, error=str(e.detail))
        raise
    vpc.finish(tid, True, out)
    return {"ok": True}


@app.post("/api/vpc/tasks/{tid}/progress")
def vpc_progress(tid: str, body: dict, w: dict = Depends(_vpc_worker)):
    _worker_task(tid, w)
    keep = ("trials", "completed", "last_candidate", "last_status", "stage")
    vpc.progress(tid, {k: body.get(k) for k in keep if k in body})
    return {"ok": True}


@app.post("/api/vpc/profile")
def vpc_profile(body: dict, w: dict = Depends(_vpc_worker)):
    """SAI resource profile for an on-site AutoML search (L2): the worker sends an architecture description
    (candidate, configuration, input shape), never data; the SAI compiler stays on the platform."""
    from . import automl_bridge
    targets = [t for t in (body.get("targets") or []) if t in sai_engine.MCU_TARGETS][:4]
    spec = body.get("input_spec") or {}
    if not isinstance(spec, dict) or not isinstance(body.get("config"), dict) or not targets:
        raise HTTPException(400, "candidate, config, input_spec and SAI targets are required")
    prof = automl_bridge.SaiProfiler(automl_bridge.ROOT() / "_site_profile" / w["org_id"])
    return prof.evaluate(str(body.get("candidate"))[:40], body["config"], spec, targets)


class SiteStudyIn(BaseModel):
    connection_id: str
    key: str | None = None                    # object in the private store, or
    query: str | None = None                  # a query against the private database
    task: str
    target: str
    entity: str | None = None
    time: str | None = None
    features: list[str] | None = None
    window: int | None = None
    hop: int | None = None
    models: list[str] | str = "auto"
    preset: str = "smoke"
    max_trials: int | None = None
    targets: list[str] = []
    constraints: dict = {}
    run_test: bool = True
    ensemble: bool = False


@app.post("/api/automl/site-studies")
def site_study_start(body: SiteStudyIn, u: dict = Depends(auth.require("research"))):
    """An AutoML study run entirely by the customer's VPC worker (L2): data never reaches the platform; the worker
    returns an allow-listed report (metrics, configurations, resources, split hashes)."""
    from . import automl_bridge
    c = connectors.get(body.connection_id)
    if not c:
        raise HTTPException(404, "unknown connection")
    _own(u, c["org_id"], "connection")
    if not c["config"].get("via_worker"):
        raise HTTPException(400, "on-site studies need a connection marked 'through a VPC worker'")
    if not (body.key or body.query):
        raise HTTPException(400, "give the object key or the query to read on site")
    targets = [t for t in body.targets if t in sai_engine.MCU_TARGETS]
    data_cfg = {k: v for k, v in {"path": "on-site", "target": body.target, "entity": body.entity, "time": body.time,
                                  "features": body.features, "window": body.window, "hop": body.hop}.items()
                if v is not None}
    cfg = {"schema_version": 1, "study": "site_" + uuid.uuid4().hex[:10], "task": body.task, "data": data_cfg,
           "models": body.models, "search": {"preset": body.preset},
           "selection": {"ensemble": bool(body.ensemble) and body.task not in ("anomaly_detection", "forecasting")},
           "constraints": {k: v for k, v in body.constraints.items() if v},
           "deployment": {"profiler": "sai" if targets else None, "targets": targets,
                          "deployable_only": bool(targets)},
           "execution": {"backend": "local"}}
    if body.max_trials:
        cfg["search"]["max_trials"] = int(body.max_trials)
    try:
        cfg = automl_bridge.engine().validate(cfg)
    except Exception as e:                    # noqa: BLE001
        _bad(e)
    t = vpc.submit(c["org_id"] or u["org_id"], c["id"], "automl",
                   {"config": cfg, "key": body.key, "query": body.query, "run_test": body.run_test})
    auth.audit(u, "site_study_started", t["id"], {"connection": c["id"], "task": body.task})
    return {k: t[k] for k in ("id", "status", "created")}


@app.get("/api/automl/site-studies")
def site_studies(u: dict = Depends(auth.require("research"))):
    out = []
    for t in vpc.list_kind(auth.scope(u), "automl"):
        r = t["result"] or {}
        out.append({"id": t["id"], "status": t["status"], "created": t["created"], "updated": t["updated"],
                    "error": t.get("error"), "task": t["payload"]["config"]["task"],
                    "connection_id": t["connection_id"], "progress": r.get("progress"),
                    "report": r if "leaderboard" in r else None})
    return out


@app.get("/api/vpc/tasks/{tid}")
def vpc_task(tid: str, u: dict = Depends(auth.current)):
    t = vpc.get(tid)
    if not t:
        raise HTTPException(404, "unknown task")
    _own(u, t["org_id"], "task")
    t["payload"].pop("user", None)
    return t


@app.get("/api/datasets")
def dataset_list(template_id: str | None = None, u: dict = Depends(auth.current)):
    return store.datasets(template_id, auth.scope(u))


@app.get("/api/datasets/{did}")
def dataset_get(did: str, u: dict = Depends(auth.current)):
    d = _ds(did, u)
    d["used_by"] = store.dataset_usage(did)
    return d


@app.delete("/api/datasets/{did}")
def dataset_delete(did: str, u: dict = Depends(auth.current)):
    _ds(did, u)
    running = [x for x in store.dataset_usage(did) if x["status"] in ("queued", "running")]
    if running:
        raise HTTPException(409, f"dataset is used by {len(running)} running project(s); wait or cancel them first")
    _busy(pipeline.active_jobs(("recommend", "basetrain", "train"), lambda p: p.get("dataset_id") == did),
          "a job that reads this dataset")
    store.delete_dataset(did)
    auth.audit(u, "dataset_deleted", did)
    return {"ok": True}


@app.get("/api/datasets/{did}/stats")
def dataset_stats(did: str, u: dict = Depends(auth.current)):
    """Per-channel statistics overall and per class, recordings per class, for the data page."""
    if _ds(did, u).get("kind") == "series":
        cols, meta = data.load_series(did)
        ids, counts = np.unique(cols["series"].astype(str), return_counts=True)
        return {"task": "forecasting", "series": [{"id": str(s), "points": int(n)} for s, n in zip(ids[:200], counts[:200])],
                "value": {"mean": float(cols["y"].mean()), "std": float(cols["y"].std()), "min": float(cols["y"].min()),
                          "max": float(cols["y"].max())}, "channels": [], "per_class": []}
    X, y, labels, meta = data.load(did)
    C = X.shape[1]
    flat = np.moveaxis(X, 1, 0).reshape(C, -1)
    names = meta.get("channel_names") or [f"ch{c}" for c in range(C)]
    chans = [{"name": names[c] if c < len(names) else f"ch{c}", "mean": float(flat[c].mean()), "std": float(flat[c].std()),
              "min": float(flat[c].min()), "max": float(flat[c].max()),
              "p1": float(np.percentile(flat[c], 1)), "p99": float(np.percentile(flat[c], 99))} for c in range(C)]
    per_class = []
    groups = data.load_groups(did)
    if meta.get("task") != "regression":
        for k in sorted(set(int(v) for v in y)):
            m = y == k
            per_class.append({"label": labels[k] if k < len(labels) else str(k), "n": int(m.sum()),
                              "recordings": int(len(set(groups[m].tolist()))) if groups is not None else None,
                              "channel_mean": [float(v) for v in X[m].mean(axis=(0, 2, 3))],
                              "channel_std": [float(v) for v in X[m].std(axis=(0, 2, 3))]})
    else:
        hist, edges = np.histogram(y.astype(float), bins=20)
        per_class = [{"histogram": hist.tolist(), "edges": edges.round(4).tolist()}]
    return {"channels": chans, "per_class": per_class, "task": meta.get("task")}


@app.get("/api/datasets/{did}/samples")
def dataset_samples(did: str, label: int | None = None, offset: int = 0, n: int = 6, u: dict = Depends(auth.current)):
    """Windows for the sample browser (series decimated to <= 256 points per channel; images as-is)."""
    if _ds(did, u).get("kind") == "series":        # time series: whole series, one per item
        cols, _ = data.load_series(did)
        ids = list(dict.fromkeys(cols["series"].astype(str).tolist()))
        sel = ids[max(0, offset):max(0, offset) + max(1, min(int(n), 24))]
        out = []
        for s in sel:
            v = cols["y"][cols["series"].astype(str) == s]
            out.append({"index": ids.index(s), "group": s, "label": s, "series": [v[::max(1, len(v) // 256)].round(5).tolist()]})
        return {"total": len(ids), "offset": int(offset), "items": out}
    X, y, labels, meta = data.load(did)
    groups = data.load_groups(did)
    idx = np.arange(len(X)) if label is None or meta.get("task") == "regression" else np.where(y == label)[0]
    n = max(1, min(int(n), 24))
    sel = idx[max(0, offset):max(0, offset) + n]
    out = []
    for i in sel:
        ex = X[i]
        item = {"index": int(i), "group": str(groups[i]) if groups is not None else None,
                "label": (labels[int(y[i])] if meta.get("task") != "regression" and int(y[i]) < len(labels)
                          else f"{float(y[i]):.3f}")}
        if ex.shape[1] == 1:
            step = max(1, ex.shape[2] // 256)
            item["series"] = ex[:, 0, ::step].round(5).tolist()
        else:
            item["image"] = ex[0].round(4).tolist()
        out.append(item)
    return {"total": int(len(idx)), "offset": int(offset), "items": out}


class PrepPreviewIn(BaseModel):
    template_id: str | None = None
    preprocess: dict = {}


@app.post("/api/datasets/{did}/preprocess-preview")
def dataset_prep_preview(did: str, body: PrepPreviewIn, u: dict = Depends(auth.current)):
    from . import preprocess
    _ds(did, u)
    X, y, labels, meta = data.load(did)
    task = meta.get("task", "classification")
    try:
        cfg = preprocess.normalize_cfg(body.preprocess, meta, X.shape[1:], task)
        return {"config": cfg, **preprocess.preview(X, y, labels, meta, cfg, task)}
    except preprocess.PrepError as e:
        _bad(e)


# ---- projects ----------------------------------------------------------------------------------------------------
class ProjectIn(BaseModel):
    name: str
    template_id: str
    dataset_id: str
    targets: list[str] = ["md6605", "cortex-m7"]
    goal: str = "balanced"
    sizes: list[str] = ["tiny", "small", "base"]
    budgets: dict = {}
    metric_target: float | None = None
    epochs: int = 30
    init_from_pool: bool = False      # fine-tune from the pool's base weights when the shapes match
    pool_benchmark: bool = False      # SAI research only: publish the result on the pool leaderboard
    lr_search: bool = False           # try two learning rates per size, keep the better validation loss
    preprocess: dict = {}             # preprocessing stage settings (backend/preprocess.py)
    custom_variants: dict[str, list[dict]] = {}   # e.g. {"auto": layers} from the recommender, or edited baselines
    custom_labels: dict[str, str] = {}             # display name and origin of each custom variant
    architectures: list[str] = []     # architecture library ids to train next to the sizes
    training: dict = {}               # training settings (backend/trainer.py TRAIN_DEFAULTS); empty = automatic
    automl_calibration: dict = {}     # from a frozen AutoML selection: calibration.json shipped in the package
    distill: dict = {}                # from a distilled AutoML selection: teacher refitted on the train split


class RecommendIn(BaseModel):
    template_id: str
    dataset_id: str
    targets: list[str] = ["md6605", "cortex-m7"]
    goal: str = "balanced"
    budgets: dict = {}
    preprocess: dict = {}
    max_candidates: int = 8


@app.post("/api/recommend")
def recommend_start(body: RecommendIn, u: dict = Depends(auth.current)):
    """Architecture recommendation: a background job; its result lists the candidates and the recommended one."""
    _tpl(body.template_id, u)
    d = _ds(body.dataset_id, u)
    from . import preprocess
    try:
        preprocess.normalize_cfg(body.preprocess, d, d["shape"], d.get("task", "classification"))
    except preprocess.PrepError as e:
        _bad(e)
    if body.goal not in pipeline.GOALS:
        raise HTTPException(400, f"goal must be one of {pipeline.GOALS}")
    cfg = body.model_dump()
    cfg["max_candidates"] = max(2, min(cfg["max_candidates"], 16))
    _busy(pipeline.active_jobs("recommend", lambda p: (p.get("dataset_id"), p.get("template_id"), p.get("goal"),
                                                        sorted(p.get("targets") or []))
                               == (body.dataset_id, body.template_id, body.goal, sorted(body.targets)),
                               u["org_id"]), "a recommendation for this data, goal and boards")
    cfg["_org_id"] = u["org_id"]
    job = pipeline.create("recommend", cfg, org_id=u["org_id"], user_id=u["id"], priority=1)
    auth.audit(u, "recommend_started", job["id"], {"template": body.template_id, "dataset": body.dataset_id})
    return job


@app.post("/api/projects")
def project_create(body: ProjectIn, u: dict = Depends(auth.current)):
    _tpl(body.template_id, u)
    d = _ds(body.dataset_id, u)
    from . import preprocess
    try:
        pcfg = preprocess.normalize_cfg(body.preprocess, d, d["shape"], d.get("task", "classification"))
    except preprocess.PrepError as e:
        _bad(e)
    if body.goal not in pipeline.GOALS:
        raise HTTPException(400, f"goal must be one of {pipeline.GOALS}")
    cfg = body.model_dump()
    cfg["epochs"] = max(1, min(cfg["epochs"], 200))
    from . import trainer
    try:
        trainer.normalize_training(cfg["training"], cfg["epochs"])
    except trainer.TrainCfgError as e:
        _bad(e)
    (c_in, h_in, w_in), task, n_out = _model_io(d, pcfg)
    labels_in = cfg.pop("custom_labels") or {}
    for name, layers in (cfg.get("custom_variants") or {}).items():
        if not isinstance(name, str) or not name.isidentifier() or len(name) > 24 or len(layers) > 64:
            raise HTTPException(400, "custom_variants: names of letters, digits and _ (max 24) and at most 64 layers")
        try:
            archspec.normalize({"input": {"channels": c_in, "height": h_in, "width": w_in}, "layers": layers,
                                "outputs": n_out})
        except (archspec.SpecError, AttributeError, TypeError) as e:
            raise HTTPException(400, f"model {labels_in.get(name) or name}: {e}") from None
        if name not in cfg["sizes"]:
            cfg["sizes"].append(name)
        if labels_in.get(name):
            cfg.setdefault("architecture_names", {})[name] = str(labels_in[name])[:80]
    for aid in cfg.pop("architectures") or []:
        a = archlib.get(aid, u["org_id"], auth.has(u, "platform_admin"))
        if not a:
            raise HTTPException(400, f"unknown architecture {aid}")
        fit = archlib.compatible(a, (c_in, h_in, w_in), task, n_out)
        if not fit["ok"]:
            raise HTTPException(400, f"architecture {a['name']} does not suit this data: {fit['reason']}")
        cfg["custom_variants"][aid] = a["layers"]
        cfg.setdefault("architecture_names", {})[aid] = a["name"]
        if aid not in cfg["sizes"]:
            cfg["sizes"].append(aid)
    if cfg.get("pool_benchmark") and not auth.has(u, "publish"):
        raise HTTPException(403, "only SAI research publishes pool benchmarks")
    plan = commercial.check_project(u)
    job = pipeline.create("train", cfg, org_id=u["org_id"], user_id=u["id"], priority=plan["priority"])
    prj = store.create_project(body.name or "Untitled", body.template_id, body.dataset_id, cfg, job["id"], u["org_id"])
    with db.conn() as c:
        c.execute("UPDATE jobs SET project_id=? WHERE id=?", (prj["id"], job["id"]))
    auth.audit(u, "project_created", prj["id"], {"template": body.template_id, "job": job["id"]})
    return {"project": prj, "job": job}


@app.get("/api/projects")
def project_list(u: dict = Depends(auth.current)):
    return store.projects(auth.scope(u))


@app.get("/api/projects/{pid}")
def project_get(pid: str, u: dict = Depends(auth.current)):
    p = store.project(pid)
    if not p:
        raise HTTPException(404, "unknown project")
    _own(u, p.get("org_id"), "project")
    return p


# ---- jobs --------------------------------------------------------------------------------------------------------
def _job(jid: str, u: dict, log_after: int = 0, metrics_after: int | None = None) -> dict:
    j = pipeline.get(jid, log_after, metrics_after)
    if not j:
        raise HTTPException(404, "unknown job")
    _own(u, j.get("org_id"), "job")
    return j


@app.get("/api/jobs")
def job_list(kind: str | None = None, u: dict = Depends(auth.current)):
    return pipeline.list_jobs(kind, org_id=auth.scope(u))


def _done_project(jid: str, u: dict) -> dict:
    j = _job(jid, u)
    if j["kind"] != "train" or j["status"] != "succeeded":
        raise HTTPException(400, "this needs a finished project")
    return j


@app.get("/api/jobs/{jid}/whatif")
def job_whatif(jid: str, u: dict = Depends(auth.current)):
    """RAM / flash / latency of the selected model for other window lengths and channel counts (scaled)."""
    j = _done_project(jid, u)
    try:
        return insight.whatif_grid(j["result"], _tpl(j["params"]["template_id"]))
    except ValueError as e:
        _bad(e)


class WhatIfIn(BaseModel):
    window: int
    channels: int
    targets: list[str] = []


@app.post("/api/jobs/{jid}/whatif/check")
def job_whatif_check(jid: str, body: WhatIfIn, u: dict = Depends(auth.current)):
    """A real SAI fit check of the selected architecture with that input (background job)."""
    j = _done_project(jid, u)
    try:
        spec = insight.whatif_spec(j["result"], body.window, body.channels)
    except (ValueError, archspec.SpecError) as e:
        _bad(e)
    targets = [t for t in body.targets if t in sai_engine.MCU_TARGETS] or [j["result"]["selected"]["target"]]
    _busy(pipeline.active_jobs("fitcheck", lambda p: p.get("spec") == spec and p.get("targets") == targets, u["org_id"]),
          "an SAI check of this input")
    return pipeline.create("fitcheck", {"spec": spec, "targets": targets, "goal": j["params"].get("goal", "balanced")
                                        if j["params"].get("goal") != "accuracy" else "balanced",
                                        "whatif_of": jid}, org_id=u["org_id"], user_id=u["id"], priority=1)


@app.post("/api/jobs/{jid}/battery")
def job_battery(jid: str, body: dict, u: dict = Depends(auth.current)):
    j = _done_project(jid, u)
    try:
        return insight.battery(j["result"], jid, _tpl(j["params"]["template_id"]), body or {})
    except (ValueError, TypeError) as e:
        _bad(e)


class DriftIn(BaseModel):
    recording_id: str | None = None
    dataset_id: str | None = None


@app.get("/api/jobs/{jid}/drift")
def job_drift_history(jid: str, u: dict = Depends(auth.current)):
    _done_project(jid, u)
    return insight.history(jid)


@app.post("/api/jobs/{jid}/drift")
def job_drift(jid: str, body: DriftIn, u: dict = Depends(auth.current)):
    """Compare production data (a recording or a dataset) with the project's training data."""
    j = _done_project(jid, u)
    raw = (j["result"].get("preprocessing") or {}).get("raw_shape")
    try:
        if body.recording_id:
            r = _rec(body.recording_id, u)
            if r["status"] == "capturing":
                raise HTTPException(409, "stop the capture first")
            X, src = (insight.windows_from_recording(r, raw, (j["result"].get("preprocessing") or {}).get("frontend")),
                      f"recording {r['name']}")
        elif body.dataset_id:
            d = _ds(body.dataset_id, u)
            X = data.load(body.dataset_id)[0]
            src = f"dataset {d.get('name')}"
        else:
            raise HTTPException(400, "give a recording or a dataset of production data")
        names = (store.template(j["params"]["template_id"]) or {}).get("input", {}).get("channel_names")
        out = insight.check(j, X, src, names)
    except (ValueError, data.DataError) as e:
        _bad(e)
    out = insight.save(j, out)
    auth.audit(u, "drift_checked", jid, {"status": out["status"], "psi": out["psi"]})
    return out


@app.get("/api/jobs/{jid}/compare")
def job_compare(jid: str, u: dict = Depends(auth.current)):
    """The project's SAI numbers next to TFLM + CMSIS-NN (Arm) / TFLM reference kernels for the same graph."""
    j = _done_project(jid, u)
    try:
        return baselines.compare(j["result"], jid)
    except (ValueError, archspec.SpecError) as e:
        _bad(e)


@app.put("/api/jobs/{jid}/compare/measured")
def job_compare_measured(jid: str, body: dict, u: dict = Depends(auth.current)):
    """Store the customer's own TFLM build numbers (map file, board run) for a target; they replace the model."""
    _done_project(jid, u)
    t = body.get("target")
    if t not in sai_engine.MCU_TARGETS:
        raise HTTPException(400, f"target must be one of {sai_engine.MCU_TARGETS}")
    try:
        baselines.save_measured(jid, t, body)
    except (TypeError, ValueError) as e:
        _bad(e)
    auth.audit(u, "baseline_measured", jid, {"target": t})
    return baselines.compare(_job(jid, u)["result"], jid)


@app.get("/api/benchmarks")
def benchmarks(u: dict = Depends(auth.current)):
    """The corpus (MLPerf Tiny reference tasks + model types) and the latest benchmark runs."""
    runs = [j for j in pipeline.list_jobs("benchmark") if j["status"] in ("succeeded", "running", "queued")][:10]
    latest = next((j for j in runs if j["status"] == "succeeded"), None)
    return {"corpus": [{k: e[k] for k in ("id", "suite", "task", "reference", "deviation", "summary")}
                       for e in mlperf.corpus(store.templates())],
            "runs": [{k: j.get(k) for k in ("id", "status", "created", "progress")} for j in runs],
            "latest": pipeline.get(latest["id"]) ["result"] if latest else None,
            "can_run": auth.has(u, "publish") or auth.has(u, "farm_admin")}


@app.post("/api/benchmarks/run")
def benchmark_run(body: dict | None = None, u: dict = Depends(auth.current)):
    if not (auth.has(u, "publish") or auth.has(u, "farm_admin")):
        raise HTTPException(403, "benchmark runs are for SAI researchers and admins")
    _busy(pipeline.active_jobs("benchmark"), "a benchmark run")
    ids = [str(x) for x in (body or {}).get("ids") or []] or None
    return pipeline.create("benchmark", {"ids": ids, "explore_seconds": 5}, org_id=u["org_id"], user_id=u["id"])


@app.get("/api/devboard/available")
def devboard_available(u: dict = Depends(auth.current)):
    return {"targets": devboard.available()}


class DevboardIn(BaseModel):
    target: str
    inputs: dict = {}


@app.post("/api/jobs/{jid}/devboard")
def devboard_start(jid: str, body: DevboardIn, u: dict = Depends(auth.current)):
    """Run the project's firmware on a virtual (emulated) board with your own inputs (background job)."""
    j = _done_project(jid, u)
    if j["result"].get("backend") == "xmodels":
        raise HTTPException(400, "the virtual board runs SAI Core packages; sequence models were verified on QEMU "
                                 "by SAI's front end during the build")
    if body.target not in devboard.PORT:
        raise HTTPException(400, f"virtual boards: {', '.join(devboard.PORT)}")
    if body.inputs.get("recording_id"):
        _rec(body.inputs["recording_id"], u)
    if body.inputs.get("dataset_id"):
        _ds(body.inputs["dataset_id"], u)
    _busy(pipeline.active_jobs("devboard", lambda p: p.get("job_id") == jid, u["org_id"]),
          "a virtual board session of this project")
    return pipeline.create("devboard", {"job_id": jid, "target": body.target, "inputs": body.inputs},
                           org_id=u["org_id"], user_id=u["id"], priority=2)


@app.get("/api/partner-boards")
def partner_boards(u: dict = Depends(auth.current)):
    with db.conn() as c:
        rows = [db.row(r) for r in c.execute("SELECT * FROM partner_boards ORDER BY partner, board")]
        agents = {r[0]: r[1] for r in c.execute("SELECT id, partner FROM agents WHERE partner IS NOT NULL")}
    live = [b for b in boards.list_boards() if agents.get(b.get("agent_id"))]
    for r in rows:
        r["online_boards"] = [b["id"] for b in live if agents.get(b["agent_id"]) == r["partner"] and b["target"] == r["target"]
                              and b["online"]]
    return {"boards": rows, "targets": sai_engine.MCU_TARGETS}


class PartnerBoardIn(BaseModel):
    partner: str
    board: str
    vendor: str = ""
    mcu: str = ""
    core: str = ""
    target: str
    status: str = "planned"
    url: str = ""
    notes: str = ""


@app.post("/api/partner-boards")
def partner_board_add(body: PartnerBoardIn, u: dict = Depends(auth.require("farm_admin"))):
    if body.target not in sai_engine.MCU_TARGETS:
        raise HTTPException(400, f"SAI target must be one of {sai_engine.MCU_TARGETS} (the board's SAI build)")
    if body.status not in ("planned", "community", "certified"):
        raise HTTPException(400, "status: planned, community or certified")
    if body.url and not body.url.startswith("https://"):
        raise HTTPException(400, "url must be https://")
    bid = "pb_" + uuid.uuid4().hex[:8]
    with db.conn() as c:
        c.execute("INSERT INTO partner_boards VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                  (bid, body.partner[:80], body.board[:80], body.vendor[:80], body.mcu[:80], body.core[:80],
                   body.target, body.status, body.url[:300], body.notes[:500], db.now()))
    auth.audit(u, "partner_board_added", bid, {"partner": body.partner, "board": body.board})
    return {"id": bid}


@app.delete("/api/partner-boards/{bid}")
def partner_board_delete(bid: str, u: dict = Depends(auth.require("farm_admin"))):
    with db.conn() as c:
        c.execute("DELETE FROM partner_boards WHERE id=?", (bid,))
    auth.audit(u, "partner_board_removed", bid)
    return {"ok": True}


# ---- AutoML engine ------------------------------------------------------------------------------------------------
@app.get("/api/automl/capabilities")
def automl_capabilities(u: dict = Depends(auth.require("research"))):
    from . import automl_bridge
    eng = automl_bridge.engine()
    return {"engine": eng.__version__, **eng.capabilities(), "sai": sai_engine.available()}


class AutoMLIn(BaseModel):
    dataset_id: str
    preset: str = "smoke"
    models: list[str] | None = None
    deployable_only: bool = True
    targets: list[str] = []
    constraints: dict = {}
    max_trials: int | None = None
    max_minutes: float | None = None
    seeds: list[int] = [17]
    primary_metric: str | None = None
    sampler: str = "tpe"
    scheduler: str | None = None              # none | median | asha (N4)
    objectives: list[str] = []                # extra objectives: ram_bytes, flash_bytes, latency_ms (N2)
    pick: str = "primary"                     # primary | pareto_knee
    quantization: str = "ptq"                 # none | ptq | qat (N3)
    front_end: dict = {}                      # {"window": [...], "decimate": [...]} (N5)
    anomaly_far: float = 0.01                 # target false-alarm rate per window (N6 / N7)
    ensemble: bool = False                    # resource-aware post-hoc ensemble (X2)
    distill: bool = False                     # teacher -> deployable student distillation (X1)
    warm_start: int = 0                       # configurations from this organisation's past studies (X6)
    advisor: bool = False                     # rule-based advisor proposes search settings, recorded (L3)
    int4: bool = False                        # also report simulated INT4 weights (research only, L6)
    augment: bool = False                     # train on field-perturbed copies (noise, drift, speed, physics)
    robust_select: bool = False               # select on the mean of clean + field-perturbed validation scores
    horizon: int | None = None                # forecasting (time-series datasets): steps ahead
    season: int | None = None                 # forecasting: season length in steps (12 for monthly data)
    context: int | None = None                # forecasting: history the global models read
    pin: dict = {}                            # fixed values per candidate: {"minirocket": {"features": 840}}


@app.post("/api/automl/studies")
def automl_start(body: AutoMLIn, u: dict = Depends(auth.require("research"))):
    from . import automl_bridge
    d = _ds(body.dataset_id, u)
    try:
        h, task = automl_bridge.handle_for(body.dataset_id, d)
    except (ValueError, data.DataError) as e:
        _bad(e)
    if body.preset not in ("smoke", "standard", "thorough"):
        raise HTTPException(400, "preset: smoke, standard or thorough")
    targets = [t for t in body.targets if t in sai_engine.MCU_TARGETS]
    p = body.model_dump()
    p["targets"] = targets
    try:
        automl_bridge.engine().validate(automl_bridge.study_config("job_validation", {**p, "_org": u["org_id"], "_template": store.template(d.get("template") or "") or {}}, task))
    except Exception as e:                    # noqa: BLE001 - ConfigError lists every problem
        _bad(e)
    _busy(pipeline.active_jobs("automl", lambda q: q.get("dataset_id") == body.dataset_id, u["org_id"]),
          "an AutoML study on this dataset")
    j = pipeline.create("automl", {**p, "template_id": d.get("template")}, org_id=u["org_id"], user_id=u["id"])
    auth.audit(u, "automl_started", j["id"], {"dataset": body.dataset_id, "preset": body.preset})
    return j


def _automl_job(jid: str, u: dict) -> dict:
    j = _job(jid, u)
    if j["kind"] != "automl":
        raise HTTPException(404, "not an AutoML study")
    return j


@app.get("/api/automl/studies")
def automl_list(u: dict = Depends(auth.require("research"))):
    return [j for j in pipeline.list_jobs("automl", org_id=auth.scope(u))]


@app.get("/api/automl/studies/{jid}")
def automl_get(jid: str, u: dict = Depends(auth.require("research"))):
    from . import automl_bridge
    j = _automl_job(jid, u)
    out = {"job": {k: j.get(k) for k in ("id", "status", "stage", "progress", "error", "params", "created")}}
    try:
        st = automl_bridge.open_study(jid)
    except Exception:                         # noqa: BLE001 - not created yet (queued) or failed before the split
        return out
    import json as _json
    out.update(status=st.status(), leaderboard=st.leaderboard(), objectives=st.objectives,
               trials=[{k: t[k] for k in ("id", "stage", "candidate", "config", "status", "reason")}
                       | {"primary": (t["result"] or {}).get("primary"), "primary_std": (t["result"] or {}).get("primary_std"),
                          "cost": (t["result"] or {}).get("cost")} for t in st.store.trials()],
               splits=_json.loads((st.dir / "splits.json").read_text()),
               dataset=_json.loads((st.dir / "dataset_manifest.json").read_text()),
               environment=_json.loads((st.dir / "environment.json").read_text()))
    out["packages"] = automl_bridge.packages(jid)
    if (st.dir / "advisor.json").exists():
        a = _json.loads((st.dir / "advisor.json").read_text())
        out["advisor"] = {k: a.get(k) for k in ("advisor", "accepted", "rejected", "notes")}
    for f in ("selection_manifest.json", "final_test_metrics.json"):
        if (st.dir / f).exists():
            out[f.split(".")[0]] = _json.loads((st.dir / f).read_text())
    return out


@app.post("/api/automl/studies/{jid}/freeze")
def automl_freeze(jid: str, body: dict | None = None, u: dict = Depends(auth.require("research"))):
    from . import automl_bridge
    j = _automl_job(jid, u)
    if j["status"] != "succeeded":
        raise HTTPException(409, "the study is still running")
    st = automl_bridge.open_study(jid)
    try:
        man = st.freeze((body or {}).get("trial"))
    except Exception as e:                    # noqa: BLE001 - StudyError with the reason
        _bad(e)
    auth.audit(u, "automl_frozen", jid, {"trial": man["trial"], "candidate": man["candidate"]})
    return man


@app.post("/api/automl/studies/{jid}/evaluate")
def automl_evaluate(jid: str, u: dict = Depends(auth.require("research"))):
    """Open the sealed test set once, for the frozen selection."""
    from . import automl_bridge
    _automl_job(jid, u)
    st = automl_bridge.open_study(jid)
    try:
        res = st.evaluate_sealed()
    except Exception as e:                    # noqa: BLE001
        raise HTTPException(409, str(e)) from None
    auth.audit(u, "automl_test_opened", jid, {"primary": res.get("primary")})
    return res


@app.get("/api/automl/studies/{jid}/report")
def automl_report(jid: str, u: dict = Depends(auth.require("research"))):
    from . import automl_bridge
    _automl_job(jid, u)
    st = automl_bridge.open_study(jid)
    st.write_report()
    return FileResponse(st.dir / "report.html", media_type="text/html")


@app.post("/api/automl/studies/{jid}/ensemble-package")
def automl_ensemble_package(jid: str, body: dict | None = None, u: dict = Depends(auth.require("research"))):
    """The frozen ensemble on one board in one step: a project per member (the normal train / SAI pipeline), then
    the multi-model build (one shared workspace) starts by itself when they have all finished."""
    from . import automl_bridge, multimodel
    _automl_job(jid, u)
    st = automl_bridge.open_study(jid)
    if not (st.dir / "selection_manifest.json").exists():
        raise HTTPException(409, "freeze the selection first")
    import json as _json
    man = _json.loads((st.dir / "selection_manifest.json").read_text())
    mem = (man.get("ensemble") or {}).get("members") or []
    if len(mem) < 2:
        raise HTTPException(400, "the frozen selection is not an ensemble")
    if not multimodel.available():
        raise HTTPException(400, multimodel.why_unavailable())
    if any(st._deploy(m["candidate"]).get("sai") != "core" for m in mem):
        raise HTTPException(400, "the multi-model plugin takes SAI Core models only; this ensemble has a sequence "
                                 "(XModels) member: build its members as separate projects instead")
    target = (body or {}).get("target") or "md6605"
    if target not in sai_engine.MCU_TARGETS:
        raise HTTPException(400, f"target must be one of {sai_engine.MCU_TARGETS}")
    jobs = []
    for i in range(len(mem)):
        r = automl_project(jid, {"member": i, "targets": [target]}, u)
        jobs.append(r["job"]["id"])
    rec = automl_bridge.package_record(jid, jobs, target, f"AutoML ensemble ({jid})", u["org_id"], u["id"])
    auth.audit(u, "automl_ensemble_package", rec["id"], {"study": jid, "projects": jobs, "target": target})
    return rec


@app.post("/api/automl/studies/{jid}/c-package")
def automl_c_package(jid: str, u: dict = Depends(auth.require("research"))):
    """The frozen on-device forecaster as C (runtime, model header, example, test vectors), verified on the host."""
    import json as _json

    from . import automl_bridge
    j = _automl_job(jid, u)
    st = automl_bridge.open_study(jid)
    if not (st.dir / "selection_manifest.json").exists():
        raise HTTPException(409, "freeze the selection first")
    try:
        r = st.export("c")
    except Exception as e:                    # noqa: BLE001 - StudyError: not an on-device forecaster
        _bad(e)
    # the package of record: jobs/<id>/package.zip (approvals, downloads, board runs as for SAI packages)
    import io
    import zipfile
    jd = config.DATA_DIR / "jobs" / jid
    jd.mkdir(parents=True, exist_ok=True)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(Path(r["path"]).iterdir()):
            z.write(f, Path("sai_forecaster") / f.name)
    (jd / "package.zip").write_bytes(buf.getvalue())
    ds = _ds(j["params"]["dataset_id"], u) if (j.get("params") or {}).get("dataset_id") else {}
    (jd / "forecaster.json").write_text(_json.dumps({
        "family": r.get("family"), "ram_bytes_per_series": r.get("ram_bytes_per_series"),
        "host_check": r.get("host_check"), "c_dir": r["path"], "deployable": bool(ds.get("commercial_use")),
        "licence": ds.get("licence")}, default=str))
    auth.audit(u, "automl_c_package", jid, {"family": r.get("family")})
    return {k: r[k] for k in ("family", "ram_bytes_per_series", "host_check")} | {
        "files": sorted(p.name for p in Path(r["path"]).iterdir()),
        "download": f"/api/automl/studies/{jid}/c-package.zip", "approval": approvals.get(jid)}


@app.post("/api/automl/studies/{jid}/c-package/board-run")
def automl_c_package_board_run(jid: str, body: dict | None = None, u: dict = Depends(auth.require("research"))):
    """The exported forecaster on a farm board: the development series sample by sample, the forecast checked
    bit-exactly against the same C on the host, cycles per sample and stack measured."""
    import json as _json

    from . import hil
    j = _automl_job(jid, u)
    jd = config.DATA_DIR / "jobs" / jid
    if not (jd / "forecaster.json").exists():
        raise HTTPException(409, "build the C forecaster package first")
    info = _json.loads((jd / "forecaster.json").read_text())
    target = (body or {}).get("target") or "md6605"
    if target not in sai_engine.MCU_TARGETS:
        raise HTTPException(400, f"target must be one of {sai_engine.MCU_TARGETS}")
    if boards.open_runs(job_id=jid):
        raise HTTPException(409, "a board run of this study is already queued or running")
    plan = commercial.check_board_run(u, "emulated")
    allowed = None if plan["farm"] == "all" else ["emulated", "simulated"]
    try:
        exp = hil.forecaster_expected(Path(info["c_dir"]), jd / "fc_host")
    except hil.HilError as e:
        raise HTTPException(400, str(e)) from None
    r = boards.request_run(jid, target, None, {"forecaster": True, "forecaster_dir": info["c_dir"],
                                               "expected_outputs": exp, "allowed_kinds": allowed,
                                               "family": info.get("family")}, j.get("org_id"))
    auth.audit(u, "board_run_requested", r["id"], {"job": jid, "target": target, "forecaster": True})
    return r


@app.get("/api/automl/studies/{jid}/forecasts")
def automl_forecasts(jid: str, series: str | None = None, u: dict = Depends(auth.require("research"))):
    """Forecast view of a frozen forecasting study: history, forecast + interval, bank member, test after opening."""
    from . import automl_bridge
    j = _automl_job(jid, u)
    st = automl_bridge.open_study(jid)
    if st.cfg["task"] != "forecasting":
        raise HTTPException(400, "not a forecasting study")
    if not (st.dir / "selection_manifest.json").exists():
        raise HTTPException(409, "freeze the selection first")
    return automl_bridge.forecast_view(st, (j["params"] or {}).get("dataset_id"), series)


@app.get("/api/automl/studies/{jid}/c-package.zip")
def automl_c_package_zip(jid: str, u: dict = Depends(auth.require("research"))):
    """The forecaster package: like every compiled package, its download needs a manager's approval."""
    _automl_job(jid, u)
    pz = config.DATA_DIR / "jobs" / jid / "package.zip"
    if not pz.exists():
        raise HTTPException(404, "build the C package first (POST .../c-package)")
    _approval_call(approvals.check_download, jid)
    approvals.count_download(jid)
    auth.audit(u, "download", jid, {"file": "forecaster package"})
    return FileResponse(pz, media_type="application/zip", filename=f"{jid}_forecaster.zip")


@app.get("/api/automl/studies/{jid}/packages")
def automl_packages(jid: str, u: dict = Depends(auth.require("research"))):
    from . import automl_bridge
    _automl_job(jid, u)
    return automl_bridge.packages(jid)


@app.get("/api/automl/studies/{jid}/explain")
def automl_explain(jid: str, u: dict = Depends(auth.require("research"))):
    from . import automl_bridge
    _automl_job(jid, u)
    return {"text": automl_bridge.open_study(jid).explain()}


@app.get("/api/automl/studies/{jid}/label-issues")
def automl_label_issues(jid: str, u: dict = Depends(auth.require("research"))):
    """Suspicious labels (L4) from the out-of-fold predictions of the frozen selection (or the best trial);
    `row` is the window index in the study's dataset."""
    from . import automl_bridge
    j = _automl_job(jid, u)
    st = automl_bridge.open_study(jid)
    try:
        automl_bridge.engine()
        from sai_automl import datacentric
        out = datacentric.label_issues(st, limit=200)
    except ValueError as e:
        raise HTTPException(409, str(e)) from None
    out["dataset_id"] = j["params"]["dataset_id"]
    return out


class RelabelIn(BaseModel):
    changes: list[dict]                       # [{"row": int, "label": str}]
    reason: str = "label review"


@app.post("/api/datasets/{did}/relabeled-copy")
def dataset_relabeled_copy(did: str, body: RelabelIn, u: dict = Depends(auth.current)):
    """A new dataset with some labels corrected. Datasets are immutable (studies and projects hash them), so a
    review creates a copy that records its parent and every change."""
    d = _ds(did, u)
    X, y, labels, meta = data.load(did)
    if meta.get("task") not in ("classification", "anomaly"):
        raise HTTPException(400, "label review applies to classification / anomaly datasets")
    y = np.array(y, copy=True)
    done = []
    for ch in body.changes[:5000]:
        r, lab = ch.get("row"), ch.get("label")
        if not isinstance(r, int) or not 0 <= r < len(y) or lab not in labels:
            raise HTTPException(400, f"bad change {ch}: row 0..{len(y) - 1}, label one of {labels}")
        done.append({"row": r, "from": labels[int(y[r])], "to": lab})
        y[r] = labels.index(lab)
    if not done:
        raise HTTPException(400, "no change")
    keep = {k: meta[k] for k in ("task", "template", "licence", "source", "frontend", "synthetic") if k in meta}
    new = data.save(X, y, labels, {**keep, "name": f"{d.get('name', did)} (labels reviewed)", "parent": did,
                                   "relabeled": done, "relabel_reason": body.reason[:200]},
                    groups=data.load_groups(did))
    store.add_dataset(new, d.get("org_id") or u["org_id"])
    auth.audit(u, "dataset_relabeled_copy", new["id"], {"parent": did, "changes": len(done)})
    return {"id": new["id"], "name": new["name"], "changes": len(done)}


@app.post("/api/automl/studies/{jid}/project")
def automl_project(jid: str, body: dict | None = None, u: dict = Depends(auth.require("research"))):
    """A platform project from the frozen selection: the winning architecture trains, compiles with SAI and is
    packaged by the normal pipeline (SAI-deployable families only)."""
    from . import automl_bridge
    j = _automl_job(jid, u)
    st = automl_bridge.open_study(jid)
    if not (st.dir / "selection_manifest.json").exists():
        raise HTTPException(409, "freeze the selection first")
    import json as _json
    man = _json.loads((st.dir / "selection_manifest.json").read_text())
    if man.get("ensemble"):                    # one member becomes a project; the platform's multi-model flow
        mem = man["ensemble"]["members"]       # packages several projects on one board
        i = (body or {}).get("member")
        if not isinstance(i, int) or not 0 <= i < len(mem):
            raise HTTPException(400, f"the selection is an ensemble of {len(mem)} models: choose one with "
                                     "{\"member\": index} (build one project per member, then a multi-model package)")
        man = {**man, "candidate": mem[i]["candidate"], "config": mem[i]["config"], "calibration": None}
    if st.cfg["task"] == "forecasting":
        raise HTTPException(400, "forecasters are not SAI networks: download the C forecaster package instead "
                                 "(POST /api/automl/studies/{id}/c-package)")
    ispec = st.input_spec(man["config"])
    params = j["params"]
    dataset_id = params["dataset_id"]
    if man["config"].get("stft_nfft") or man["candidate"] in ("rocket", "minirocket"):
        # a C feature front end computes the model's input on the MCU: spectrogram, ROCKET or MiniRocket kernels
        X, y, labels, meta = data.load(dataset_id)
        if X.shape[2] != 1:
            raise HTTPException(400, "C feature front ends read 1-D windows")
        fdir = st.dir / "final"
        if man["candidate"] in ("rocket", "minirocket"):
            fe = {"type": man["candidate"], "raw_length": int(X.shape[3]), "channels": int(X.shape[1])}
            fj = fdir / "model" / "frontend.json"     # tables, pruning and the head's per-feature scaler
            if not fj.exists():
                raise HTTPException(409, f"the frozen {man['candidate']} model has no front-end tables: freeze it again")
            frozen = _json.loads(fj.read_text())
            if man["candidate"] == "rocket":
                fe.update(kernels=int(man["config"].get("kernels", 500)),
                          seed=int((man.get("refit") or {}).get("seed", 0)), standardize=frozen["standardize"])
                if frozen.get("keep") is not None:
                    fe["keep"] = [int(i) for i in frozen["keep"]]
            else:
                fe["params"] = frozen
            pj = fdir / "pipeline.json"             # the per-channel normalisation the kernels were trained on
            ps = (_json.loads(pj.read_text()).get("state") or {}) if pj.exists() else {}
            if ps.get("mean") and len(ps["mean"]) == fe["channels"]:
                fe["norm"] = {"mean": ps["mean"], "std": ps["std"]}
        else:
            fe_cfg = automl_bridge.engine().preprocess.front_end(st.cfg, man["config"])["stft"]
            fe = {"type": "logband_stft", "raw_length": int(X.shape[3]), "n_fft": fe_cfg["n_fft"],
                  "bands": fe_cfg["bands"], "channels": int(X.shape[1])}
        inp = (body or {}).get("input") or "int16"     # MCUs read int16 samples: half the input RAM, no float features
        if (fe.get("params") or {}).get("arith") == "int":
            inp = "int16"                              # integer MiniRocket starts from int16 counts
        if inp not in ("int16", "float32"):
            raise HTTPException(400, "input: int16 or float32")
        if inp == "int16":
            rfe = (man.get("refit") or {}).get("front_end") or {}
            sc = (body or {}).get("input_scale") or rfe.get("input_scale")
            if sc is not None and not (isinstance(sc, (int, float)) and sc > 0):
                raise HTTPException(400, "input_scale: sensor units per int16 count (a positive number)")
            fe.update(input="int16", input_scale=float(sc or features.choose_input_scale(X)))
        try:
            d2 = data.save(X, y, labels, {**{k: meta[k] for k in ("task", "template", "licence", "source", "synthetic")
                                             if k in meta},
                                          "name": f"{meta.get('name', dataset_id)} ({fe['type']} front end)",
                                          "parent": dataset_id},
                           groups=data.load_groups(dataset_id), template={"frontend": fe})
        except data.DataError as e:
            raise HTTPException(400, f"{fe['type']} front end: {e}") from None
        store.add_dataset(d2, _ds(dataset_id, u).get("org_id") or u["org_id"])
        dataset_id = d2["id"]
        C_, H_, W_ = (int(v) for v in d2["shape"])
        ispec = {**ispec, "kind": "image", "channels": C_, "height": H_, "width": W_, "raw_window": None,
                 "decimate": 1}
    try:
        spec = automl_bridge.to_spec(man["candidate"], man["config"], ispec)
    except (ValueError, archspec.SpecError) as e:
        if dataset_id != params["dataset_id"]:      # do not leave the derived front-end dataset behind
            store.delete_dataset(dataset_id)
        raise HTTPException(400, f"{man['candidate']} cannot become a SAI project: {e}") from None
    stored_w = _ds(params["dataset_id"], u)["shape"][-1]
    if ispec.get("raw_window") and ispec["raw_window"] != stored_w:
        raise HTTPException(400, f"the selection reads windows of {ispec['raw_window']} samples; the dataset stores "
                                 f"{stored_w}: re-window the dataset to {ispec['raw_window']} (window cropping in the "
                                 "package is ongoing)")
    pre = {"decimate": ispec["decimate"]} if ispec.get("decimate", 1) > 1 else {}
    targets = (body or {}).get("targets") or params.get("targets") or ["md6605"]
    pin = ProjectIn(name=f"AutoML {man['candidate']} ({jid})", template_id=params["template_id"],
                    dataset_id=dataset_id, targets=targets, sizes=["small"], goal="balanced",
                    custom_variants={"small": spec["layers"]}, preprocess=pre,
                    training={"lr": man["config"].get("lr", 1e-3), "batch_size": man["config"].get("batch", 64),
                              "weight_decay": man["config"].get("weight_decay", 1e-4)})
    pin.automl_calibration = man.get("calibration") or {}      # N7 constants ship in the package
    te = man.get("distilled_from")
    if te:                                     # the project keeps the distillation (teacher on its train split)
        tt = next((t for t in st.store.trials() if t["id"] == te.get("trial")), None)
        pin.distill = {"candidate": te["candidate"], "config": te["config"], "alpha": te.get("alpha", 0.5),
                       "temperature": te.get("temperature", 2.0),
                       "epochs": ((tt or {}).get("result") or {}).get("best_epoch") or 30}
    return project_create(pin, u)


@app.get("/api/admin/operator-gaps")
def operator_gaps(days: int = 365, u: dict = Depends(auth.current)):
    """Operators SAI refused: all organisations for SAI researchers / platform admins, own organisation for an
    organisation admin."""
    if auth.has(u, "studio") or auth.has(u, "platform_admin"):
        org = None
    elif auth.has(u, "org_admin") or auth.has(u, "research"):
        org = u["org_id"]
    else:
        raise HTTPException(403, "for researchers and admins")
    return opgaps.summary(db.now() - max(1, days) * 86400, org)


@app.get("/api/jobs/{jid}")
def job_get(jid: str, log_after: int = 0, metrics_after: int | None = None, u: dict = Depends(auth.current)):
    j = _job(jid, u, log_after, metrics_after)
    # server-side paths are not the customer's business
    (j.get("params") or {}).pop("model_path", None)
    if isinstance(j.get("result"), dict):
        j["result"].pop("selected_model_path", None)
    return j


@app.get("/api/jobs/{jid}/log.txt")
def job_log_download(jid: str, u: dict = Depends(auth.current)):
    _job(jid, u)
    return Response(pipeline.log_text(jid), media_type="text/plain; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{jid}.log"'})


@app.get("/api/training/defaults")
def training_defaults(u: dict = Depends(auth.current)):
    from . import trainer
    return {"defaults": trainer.TRAIN_DEFAULTS, "optimizers": trainer.OPTIMIZERS, "schedules": trainer.SCHEDULES,
            "qat": trainer.QAT_MODES}


@app.post("/api/jobs/{jid}/cancel")
def job_cancel(jid: str, u: dict = Depends(auth.current)):
    _job(jid, u)
    pipeline.cancel(jid)
    auth.audit(u, "job_cancelled", jid)
    return {"ok": True}


@app.post("/api/jobs/{jid}/rebuild")
def job_rebuild(jid: str, u: dict = Depends(auth.current)):
    src = _job(jid, u)
    if src["kind"] != "train" or src["status"] != "succeeded":
        raise HTTPException(400, "only a finished project can be rebuilt")
    _busy(pipeline.active_jobs("rebuild", lambda p: p.get("job_id") == jid), "a rebuild of this project")
    j = pipeline.create("rebuild", {"job_id": jid}, org_id=u["org_id"], user_id=u["id"], priority=1)
    auth.audit(u, "rebuild_requested", jid, {"rebuild_job": j["id"]})
    return j


DOWNLOADS = {"package.zip": "application/zip", "model.onnx": "application/octet-stream",
             "report.json": "application/json", "MODEL_CARD.md": "text/markdown"}


def _file(jid: str, name: str) -> Path:
    if name not in DOWNLOADS or not jid.startswith("job_") or "/" in jid or ".." in jid:
        raise HTTPException(404, "not found")
    p = config.DATA_DIR / "jobs" / jid / name
    if not p.exists():
        raise HTTPException(404, "not built yet")
    return p


# ---- model editor: preview and SAI fit check of an edited baseline, for every user --------------------------------
def _model_io(d: dict, pcfg: dict):
    """(input shape the model sees after the preprocessing window steps, task, number of outputs) of a dataset."""
    c, h, w = (int(v) for v in d["shape"])
    if pcfg["window_ops"]:
        c, w = len(pcfg["channels"] or range(c)), w // pcfg["decimate"]
    task = d.get("task", "classification")
    labels = d.get("labels") or []
    n_out = len(labels) if task == "classification" else 1 if task == "regression" else c * h * w
    return (c, h, w), task, n_out


class ModelIn(BaseModel):
    dataset_id: str
    layers: list[dict]
    preprocess: dict = {}
    targets: list[str] = []
    goal: str = "balanced"


def _model_spec(body: ModelIn, u: dict) -> tuple[dict, str]:
    d = _ds(body.dataset_id, u)
    from . import preprocess
    try:
        pcfg = preprocess.normalize_cfg(body.preprocess, d, d["shape"], d.get("task", "classification"))
    except preprocess.PrepError as e:
        _bad(e)
    (c, h, w), task, n_out = _model_io(d, pcfg)
    if len(body.layers) > 64:
        _bad("at most 64 layers")
    return archspec.normalize({"input": {"channels": c, "height": h, "width": w}, "layers": body.layers,
                               "outputs": n_out}), task


@app.post("/api/models/preview")
def model_preview(body: ModelIn, u: dict = Depends(auth.current)):
    """Live check of an edited model on the user's data: per-layer output shapes, MACs, parameters, receptive
    field, peak activation; or the reason it cannot be built."""
    try:
        spec, task = _model_spec(body, u)
    except archspec.SpecError as e:
        return {"ok": False, "error": str(e)}
    from .recommend import receptive_field
    s = archspec.summary(spec)
    conv = any(layer["op"] in ("conv", "dwconv", "pwconv", "residual") for layer in spec["layers"])
    seq = spec.get("layout") == "sequence"
    return {"ok": True, "spec": spec, "summary": s, "task": task, "backend": "xmodels" if seq else "core",
            "receptive_field": receptive_field(spec["layers"]) if conv and not seq else None}


@app.post("/api/models/fitcheck")
def model_fitcheck(body: ModelIn, u: dict = Depends(auth.current)):
    """SAI fit check of an edited model on the user's data (random weights; RAM, flash and plan do not depend on
    them). A background job; the result has the plans per board."""
    try:
        spec, _ = _model_spec(body, u)
    except archspec.SpecError as e:
        _bad(e)
    if body.goal not in pipeline.GOALS:
        raise HTTPException(400, f"goal must be one of {pipeline.GOALS}")
    targets = [t for t in body.targets if t in sai_engine.MCU_TARGETS] or list(sai_engine.MCU_TARGETS)
    return pipeline.create("fitcheck", {"spec": spec, "targets": targets,
                                        "goal": body.goal if body.goal != "accuracy" else "balanced"},
                           org_id=u["org_id"], user_id=u["id"], priority=2)


# ---- several models on one board (SAI multi-model plugin) ----------------------------------------------------------
class MultiIn(BaseModel):
    name: str = "Multi-model"
    job_ids: list[str]
    target: str = "cortex-m7"
    budgets: dict = {}


@app.post("/api/multimodel")
def multimodel_start(body: MultiIn, u: dict = Depends(auth.current)):
    from . import multimodel
    if not multimodel.available():
        raise HTTPException(400, multimodel.why_unavailable())
    ids = list(dict.fromkeys(body.job_ids))
    if not 2 <= len(ids) <= 8:
        raise HTTPException(400, "choose 2 to 8 finished projects")
    if body.target not in sai_engine.MCU_TARGETS:
        raise HTTPException(400, f"target must be one of {sai_engine.MCU_TARGETS}")
    for jid in ids:
        j = _job(jid, u)
        res = j.get("result") or {}
        if j["kind"] != "train" or j["status"] != "succeeded":
            raise HTTPException(400, f"{jid} is not a finished project")
        if res.get("backend") == "xmodels":
            raise HTTPException(400, f"{(j['params'] or {}).get('name') or jid}: sequence models (XModels) are not "
                                     "supported by the multi-model plugin yet; choose SAI Core projects")
        if not (config.DATA_DIR / "jobs" / jid / "model.onnx").exists():
            raise HTTPException(400, f"{jid} has no model file")
    _busy(pipeline.active_jobs("multimodel", lambda p: sorted(p.get("job_ids") or []) == sorted(ids)
                               and p.get("target") == body.target, u["org_id"]), "a build of these projects together")
    job = pipeline.create("multimodel", {"name": body.name[:80], "job_ids": ids, "target": body.target,
                                         "budgets": body.budgets}, org_id=u["org_id"], user_id=u["id"], priority=1)
    auth.audit(u, "multimodel_started", job["id"], {"projects": ids, "target": body.target})
    return job


@app.get("/api/multimodel/available")
def multimodel_available(u: dict = Depends(auth.current)):
    from . import multimodel, seqfront
    return {"multimodel": multimodel.available(), "sequence_models": seqfront.available(),
            "reason": None if multimodel.available() else multimodel.why_unavailable()}


# ---- architecture library -----------------------------------------------------------------------------------------
@app.get("/api/architectures")
def arch_list(dataset_id: str | None = None, template_id: str | None = None, u: dict = Depends(auth.current)):
    """The library; with a dataset, each entry says whether it suits that data (shape after preprocessing defaults)
    with its parameters, MACs and receptive field. Latest SAI check per board is attached."""
    plat = auth.has(u, "platform_admin")
    archs = archlib.all_visible(u["org_id"], plat)
    chk = archlib.checks()
    ctx = None
    if dataset_id:
        d = _ds(dataset_id, u)
        task = d.get("task", "classification")
        labels = d.get("labels") or []
        shape = d["shape"]
        n_out = len(labels) if task == "classification" else 1 if task == "regression" else int(np.prod(shape))
        ctx = (shape, task, n_out)
    out = []
    for a in archs:
        row = {**a, "checks": chk.get(a["id"], {}),
               "editable": a["source"] == "custom" and (plat or (a["org_id"] == u["org_id"] and auth.has(u, "research"))
                                                        or (a["org_id"] is None and auth.has(u, "studio")))}
        if ctx:
            row["fit"] = archlib.compatible(a, *ctx)
        out.append(row)
    return {"architectures": out, "input_kinds": archlib.INPUT_KINDS, "tasks": archlib.TASKS,
            "reference": archlib.REFERENCE, "can_add": auth.has(u, "research"), "can_publish": auth.has(u, "studio")}


class ArchIn(BaseModel):
    name: str
    family: str = "Custom"
    size: str = ""
    inputs: list[str]
    tasks: list[str]
    layers: list[dict]
    summary: str = ""
    notes: str = ""
    scope: str = "org"                # org (private to the organisation) | global (SAI researchers and admins)


@app.post("/api/architectures")
def arch_create(body: ArchIn, u: dict = Depends(auth.require("research"))):
    if body.scope == "global" and not auth.has(u, "studio"):
        raise HTTPException(403, "only SAI researchers and admins add global architectures")
    try:
        a = archlib.save(body.model_dump(), u, global_=body.scope == "global")
    except archlib.LibError as e:
        _bad(e)
    auth.audit(u, "architecture_created", a["id"], {"name": a["name"], "global": a["org_id"] is None})
    return a


def _own_arch(aid: str, u: dict) -> dict:
    a = archlib.get(aid, u["org_id"], auth.has(u, "platform_admin"))
    if not a:
        raise HTTPException(404, "unknown architecture")
    if a["source"] == "builtin":
        raise HTTPException(403, "built-in architectures cannot be changed")
    if not (auth.has(u, "platform_admin") or (a["org_id"] == u["org_id"] and auth.has(u, "research"))
            or (a["org_id"] is None and auth.has(u, "studio"))):
        raise HTTPException(403, "you cannot change this architecture")
    return a


@app.put("/api/architectures/{aid}")
def arch_update(aid: str, body: ArchIn, u: dict = Depends(auth.require("research"))):
    _own_arch(aid, u)
    try:
        a = archlib.save(body.model_dump(), u, aid=aid)
    except archlib.LibError as e:
        _bad(e)
    auth.audit(u, "architecture_updated", aid)
    return a


@app.delete("/api/architectures/{aid}")
def arch_delete(aid: str, u: dict = Depends(auth.require("research"))):
    _own_arch(aid, u)
    _busy(pipeline.active_jobs("archverify", lambda p: not p.get("ids") or aid in p["ids"]),
          "an SAI check of this architecture")
    archlib.delete(aid)
    auth.audit(u, "architecture_deleted", aid)
    return {"ok": True}


@app.post("/api/architectures/verify")
def arch_verify(body: dict, u: dict = Depends(auth.require("research"))):
    """SAI check of library architectures (all, or `ids`) on every board: a background job."""
    ids = body.get("ids") or []
    if ids:
        for aid in ids:
            if not archlib.get(aid, u["org_id"], auth.has(u, "platform_admin")):
                raise HTTPException(404, f"unknown architecture {aid}")
    elif not auth.has(u, "studio"):
        raise HTTPException(403, "verifying the whole library is for SAI researchers and admins")
    _busy(pipeline.active_jobs("archverify", lambda p: not ids or not p.get("ids") or set(ids) & set(p["ids"])),
          "an SAI check of " + ("these architectures" if ids else "the library"))
    return pipeline.create("archverify", {"ids": ids, "targets": body.get("targets")}, org_id=u["org_id"],
                           user_id=u["id"], priority=1)


# ---- compiled packages & approvals ---------------------------------------------------------------------------------
class NoteIn(BaseModel):
    note: str = ""


def _approval_call(fn, *a):
    try:
        return fn(*a)
    except approvals.ApprovalError as e:
        raise HTTPException(e.status, str(e)) from None


@app.get("/api/packages")
def packages_list(status: str | None = None, u: dict = Depends(auth.current)):
    if status and status not in approvals.STATUSES:
        raise HTTPException(400, f"status must be one of {approvals.STATUSES}")
    return {"packages": approvals.packages(auth.scope(u), status), "can_approve": auth.has(u, "approve")}


@app.get("/api/packages/{jid}")
def package_get(jid: str, u: dict = Depends(auth.current)):
    j = _job(jid, u)
    hist = [a for a in auth.audit_log(None if auth.has(u, "platform_admin") else u["org_id"], limit=1000)
            if a["target"] == jid and (a["action"].startswith("package_") or a["action"] == "download")]
    return {**approvals.get(jid), "available": j["kind"] in ("train", "multimodel") and j["status"] == "succeeded"
            and (config.DATA_DIR / "jobs" / jid / "package.zip").exists(), "history": hist,
            "can_approve": auth.has(u, "approve")}


@app.post("/api/packages/{jid}/request")
def package_request(jid: str, body: NoteIn, u: dict = Depends(auth.current)):
    return _approval_call(approvals.request, u, _job(jid, u), body.note)


@app.post("/api/packages/{jid}/approve")
def package_approve(jid: str, body: NoteIn, u: dict = Depends(auth.require("approve"))):
    return _approval_call(approvals.decide, u, _job(jid, u), True, body.note)


@app.post("/api/packages/{jid}/reject")
def package_reject(jid: str, body: NoteIn, u: dict = Depends(auth.require("approve"))):
    return _approval_call(approvals.decide, u, _job(jid, u), False, body.note)


@app.post("/api/packages/{jid}/revoke")
def package_revoke(jid: str, body: NoteIn, u: dict = Depends(auth.require("approve"))):
    return _approval_call(approvals.revoke, u, _job(jid, u), body.note)


@app.get("/api/jobs/{jid}/download/{name}")
def job_download(jid: str, name: str, u: dict = Depends(auth.current)):
    _job(jid, u)
    p = _file(jid, name)
    if name in ("package.zip", "model.onnx"):
        commercial.check_package_download(u)
    if name in approvals.GATED:                     # package, model and report leave only with a manager's approval
        try:
            approvals.check_download(jid)
        except approvals.ApprovalError as e:
            raise HTTPException(e.status, str(e)) from None
        approvals.count_download(jid)
    auth.audit(u, "download", jid, {"file": name})
    auth.meter(u["org_id"], "download", 1, f"{jid}/{name}")
    return FileResponse(p, media_type=DOWNLOADS[name], filename=f"{jid}_{name}")


# ---- researcher studio & explorer ---------------------------------------------------------------------------------
@app.post("/api/studio/validate")
def studio_validate(body: dict, u: dict = Depends(auth.require("research"))):
    try:
        spec = archspec.normalize(body)
        return {"ok": True, "spec": spec, "summary": archspec.summary(spec)}
    except archspec.SpecError as e:
        return {"ok": False, "error": str(e)}


@app.post("/api/studio/fitcheck")
def studio_fitcheck(body: dict, u: dict = Depends(auth.require("research"))):
    try:
        archspec.normalize(body.get("spec") or {})
    except archspec.SpecError as e:
        _bad(e)
    return pipeline.create("fitcheck", body, org_id=u["org_id"], user_id=u["id"], priority=2)


class BaseTrainIn(BaseModel):
    template_id: str
    sizes: list[str] | None = None
    dataset_id: str | None = None
    per_class: int = 300
    epochs: int = 30


@app.post("/api/studio/basetrain")
def studio_basetrain(body: BaseTrainIn, u: dict = Depends(auth.require("publish"))):
    _tpl(body.template_id)
    if body.dataset_id:
        _ds(body.dataset_id, u)
    _busy(pipeline.active_jobs("basetrain", lambda p: p.get("template_id") == body.template_id),
          "base-weight training for this model type")
    j = pipeline.create("basetrain", body.model_dump(), org_id=u["org_id"], user_id=u["id"])
    auth.audit(u, "basetrain_requested", body.template_id, {"job": j["id"]})
    return j


@app.get("/api/pool/leaderboard")
def pool_leaderboard(u: dict = Depends(auth.current)):
    return pipeline.leaderboard()


@app.get("/api/pool/weights")
def pool_weights(u: dict = Depends(auth.current)):
    return pipeline.pool_weights_index()


@app.post("/api/explorer/analyze")
async def explorer_analyze(file: UploadFile = File(...), targets: str = Form("md6605,cortex-m7"),
                           goal: str = Form("balanced"), max_ram: int | None = Form(None),
                           u: dict = Depends(auth.require("research"))):
    name = (file.filename or "model.onnx").lower()
    if not name.endswith((".onnx", ".tflite")):
        raise HTTPException(400, "upload an INT8 .onnx or .tflite model")
    staged = await _stage_upload(file, MAX_MODEL_BYTES)            # streamed to disk, constant memory
    path = staged.with_name(f"{uuid.uuid4().hex}{Path(name).suffix}")
    staged.replace(path)
    auth.audit(u, "model_uploaded", path.name, {"filename": file.filename})
    return pipeline.create("analyze", {"model_path": str(path), "filename": file.filename,
                                       "targets": [t for t in targets.split(",") if t], "goal": goal,
                                       "budgets": {"max_ram": max_ram} if max_ram else {}},
                           org_id=u["org_id"], user_id=u["id"], priority=1)


# ---- board farm --------------------------------------------------------------------------------------------------
@app.get("/api/boards")
def board_list(u: dict = Depends(auth.current)):
    return {"boards": boards.list_boards(), "runs": boards.list_runs(limit=30, org_id=auth.scope(u)),
            "calibration": boards.calibration()}


class RunIn(BaseModel):
    job_id: str
    target: str | None = None
    board_id: str | None = None
    frontend: bool = True          # projects with a C feature front end: run raw windows through front end + model


@app.post("/api/boards/runs")
def board_run(body: RunIn, u: dict = Depends(auth.current)):
    _job(body.job_id, u)
    bd = {b["id"]: b for b in boards.list_boards()}
    if body.board_id and body.board_id not in bd:
        raise HTTPException(404, "unknown board")
    open_ = boards.open_runs(job_id=body.job_id)
    if open_:
        raise HTTPException(409, f"a board run of this project is already {open_[0]['status']} ({open_[0]['id']}); "
                                 "wait for it to finish")
    plan = commercial.check_board_run(u, bd[body.board_id]["kind"] if body.board_id else "emulated")
    allowed = None if plan["farm"] == "all" else ["emulated", "simulated"]      # enforced again when a board claims it
    try:
        r = pipeline.start_board_run(body.job_id, body.target, body.board_id, u["org_id"], allowed, body.frontend)
    except (ValueError, KeyError) as e:
        _bad(e)
    auth.audit(u, "board_run_requested", r["id"], {"job": body.job_id, "target": r["target"]})
    return r


@app.get("/api/boards/runs")
def board_runs(job_id: str | None = None, u: dict = Depends(auth.current)):
    if job_id:
        _job(job_id, u)
    return boards.list_runs(job_id, org_id=auth.scope(u))


@app.post("/api/agent/register")
def agent_register(body: dict, authorization: str | None = Header(None)):
    aid = auth.agent_from_token(authorization)
    return {"agent_id": aid, "boards": boards.register(aid, body.get("boards", []))}


@app.post("/api/agent/poll")
def agent_poll(body: dict, authorization: str | None = Header(None)):
    aid = auth.agent_from_token(authorization)
    boards.heartbeat(aid, body.get("health"))
    if body.get("heartbeat_only"):          # the agent is busy with a run: keep its boards online, hand out nothing
        return {"run": None}
    run = boards.claim(aid)
    if run:
        run["request"].pop("model_path", None)
    return {"run": run}


@app.post("/api/agent/runs/{rid}/result")
def agent_result(rid: str, body: dict, authorization: str | None = Header(None)):
    aid = auth.agent_from_token(authorization)
    run = boards.get_run(rid)
    if not run or boards.board_agent(run["board_id"]) != aid:
        raise HTTPException(404, "unknown run")
    try:
        r = boards.complete(rid, body, agent_id=aid)
    except PermissionError as e:
        raise HTTPException(409, str(e)) from None
    auth.meter(run.get("org_id"), "farm_runs", 1, rid)
    return {"id": r["id"], "status": r["status"], "outputs_match": (r["result"] or {}).get("outputs_match")}


@app.get("/api/agent/runs/{rid}/package")
def agent_package(rid: str, authorization: str | None = Header(None)):
    aid = auth.agent_from_token(authorization)
    run = boards.get_run(rid)
    if not run or boards.board_agent(run["board_id"]) != aid:
        raise HTTPException(404, "unknown run")
    bdir = Path(run["request"].get("build_dir") or "")
    if bdir.is_dir() and config.DATA_DIR in bdir.resolve().parents:
        import io
        import zipfile
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for f in sorted(bdir.rglob("*")):
                if f.is_file():
                    z.write(f, Path("sai_package") / f.relative_to(bdir))
            jd = config.DATA_DIR / "jobs" / run["job_id"]
            z.writestr("sai_package/hil_vectors.json", json.dumps(np.load(jd / "hil_vectors.npz")["x"].tolist()))
            if run["request"].get("frontend"):     # front end + model: the example firmware and raw windows
                for name in ("main_example.c", "sai_app.h"):
                    z.write(jd / name, f"sai_package/app/{name}")
                z.write(jd / "sai_frontend_config.h", "sai_package/app/frontend/sai_frontend_config.h")
                for name in ("sai_features.c", "sai_features.h"):
                    z.write(features.SRC / name, f"sai_package/app/frontend/{name}")
                fv = np.load(jd / "hil_fe_vectors.npz")
                z.writestr("sai_package/hil_fe_vectors.json", json.dumps(
                    {"raw": fv["raw"].tolist(), "int16": bool(fv["int16"]), "stream": bool(fv["stream"])}))
        return Response(buf.getvalue(), media_type="application/zip")
    return FileResponse(_file(run["job_id"], "package.zip"), media_type="application/zip")


@app.post("/api/boards/{bid}/reset")
def board_reset(bid: str, body: dict | None = None, u: dict = Depends(auth.require("farm_admin"))):
    try:
        boards.reset_board(bid, force=bool((body or {}).get("force")))
    except ValueError as e:
        raise HTTPException(409, str(e)) from None
    auth.audit(u, "board_reset", bid)
    return {"ok": True}


@app.post("/api/admin/regression")
def regression_start(body: dict, u: dict = Depends(auth.require("farm_admin"))):
    _busy(pipeline.active_jobs("regression"), "a regression run")
    j = pipeline.create("regression", {"templates": body.get("templates"), "hil": body.get("hil", True)},
                        org_id=u["org_id"], user_id=u["id"], priority=-1)
    auth.audit(u, "regression_requested", j["id"])
    return j


@app.get("/api/regressions")
def regressions(u: dict = Depends(auth.current)):
    from . import regression
    return regression.summary()


# ---- frontend ----------------------------------------------------------------------------------------------------
@app.exception_handler(Exception)
async def _unhandled(request, exc):
    """Log the details server-side; the client gets an id to quote, not a stack trace or file paths."""
    import logging
    eid = uuid.uuid4().hex[:8]
    logging.getLogger("sai-platform").exception("unhandled error %s on %s %s", eid, request.method, request.url.path)
    return JSONResponse({"detail": f"internal error (reference {eid})"}, status_code=500)


@app.middleware("http")
async def _security_headers(request, call_next):
    resp = await call_next(request)
    resp.headers.setdefault("Content-Security-Policy", "default-src 'self'; script-src 'self'; style-src 'self' "
                            "'unsafe-inline'; img-src 'self' data:; object-src 'none'; frame-ancestors 'none'; "
                            "base-uri 'none'")
    resp.headers.setdefault("X-Content-Type-Options", "nosniff")
    resp.headers.setdefault("Referrer-Policy", "no-referrer")
    if request.url.scheme == "https":
        resp.headers.setdefault("Strict-Transport-Security", "max-age=31536000; includeSubDomains")
    return resp


app.mount("/", StaticFiles(directory=FRONT, html=True), name="frontend")
