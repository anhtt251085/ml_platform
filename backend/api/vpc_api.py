# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform API: customer-VPC workers."""

from __future__ import annotations

import json
import uuid
from fastapi import Depends, Header, HTTPException, Request, Response
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
import numpy as np
from .. import auth, config, connectors, data, db, features, pipeline, ratelimit, recordings, sai_engine, store, vpc
from ..web import _bad, _busy, _own, app
from .connectors_api import ConnImportIn, _ingest_connector, ingest_job
from .datasets import _ds

# ---- customer-VPC workers -----------------------------------------------------------------------------------------
@app.get("/api/admin/vpc-workers")
def vpc_workers(u: dict = Depends(auth.require("org_admin"))):
    return vpc.workers(auth.scope(u))


@app.post("/api/admin/vpc-workers", dependencies=[Depends(ratelimit.per_user("credential"))])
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


class RotateIn(BaseModel):
    overlap_hours: float | None = None        # how long the current token keeps working (default: the platform's)


@app.post("/api/admin/vpc-workers/{wid}/rotate", dependencies=[Depends(ratelimit.per_user("credential"))])
def vpc_worker_rotate(wid: str, body: RotateIn | None = None, u: dict = Depends(auth.require("org_admin"))):
    """A new token for the worker; the current one keeps working for the overlap so the worker can be switched."""
    w = next((x for x in vpc.workers(auth.scope(u)) if x["id"] == wid), None)
    if not w or w["disabled"]:
        raise HTTPException(404, "unknown worker")
    try:
        r, token = auth.rotate_machine_token("vpc_workers", wid, (body.overlap_hours if body else None))
    except ValueError as e:
        _bad(e)
    auth.audit(u, "vpc_worker_token_rotated", wid, {"name": w["name"], "previous_token_until": r["previous_token_until"],
                                                     "by": "admin"})
    return {**r, "name": w["name"], "token": token,
            "note": "shown once; put it in the worker's token file or SAI_VPC_TOKEN before the old one stops working"}


def _vpc_worker(authorization: str | None = Header(None)) -> dict:
    tok = authorization[7:] if authorization and authorization.startswith("Bearer ") else ""
    w = vpc.worker_from_token(tok)
    if not w:
        raise HTTPException(401, "bad VPC worker token")
    return w


@app.post("/api/vpc/token/rotate")
def vpc_token_rotate(w: dict = Depends(_vpc_worker)):
    """The worker replaces its own token before it expires (tools/vpc_worker.py with --token-file). Only the current
    token may do this; the old one keeps working for the overlap."""
    if w["which"] != "current":
        raise HTTPException(409, "this token was already replaced; use the new one (ask an admin to rotate again)")
    ratelimit.enforce("credential", w["id"], "token rotations")
    r, token = auth.rotate_machine_token("vpc_workers", w["id"])
    auth.audit({"org_id": w["org_id"]}, "vpc_worker_token_rotated", w["id"],
               {"previous_token_until": r["previous_token_until"], "by": "worker"})
    return {**r, "token": token}


def _scalar(v, n: int = 200):
    """A value a worker reports, as something small that always serialises: numbers and booleans as they are,
    anything else as text of at most n characters (vpc.py stores a JSON prefix: it must never be cut mid-text)."""
    import math
    if v is None or isinstance(v, bool):
        return v
    if isinstance(v, int):
        return v if abs(v) < 1 << 53 else None
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    return str(v)[:n]


def _worker_info(info) -> dict:
    """The worker's self-description (host, versions, connection names): at most 20 keys of small values."""
    if not isinstance(info, dict):
        return {}
    out = {}
    for k, v in list(info.items())[:20]:
        out[str(k)[:40]] = [_scalar(x, 60) for x in v[:20]] if isinstance(v, list) else _scalar(v, 120)
    return out


@app.post("/api/vpc/claim")
def vpc_claim(body: dict | None = None, w: dict = Depends(_vpc_worker)):
    vpc.heartbeat(w["id"], _worker_info((body or {}).get("info")))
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
        from .. import automl_bridge
        res = automl_bridge.site_report(res) if res else None
        vpc.finish(tid, bool(body.get("ok")) and res is not None, res, body.get("error") or
                   (None if res is not None else "the worker returned no usable report"))
        return {"ok": True}
    if res and "items" in res:
        items = res["items"] if isinstance(res["items"], list) else []
        res = {"items": [{"key": str(i.get("key"))[:500], "size": _scalar(i.get("size")),
                          "modified": _scalar(i.get("modified"), 40)}
                         for i in items[:connectors.MAX_LIST] if isinstance(i, dict)]}
    elif res:
        res = {"ok": bool(res.get("ok")), "detail": str(res.get("detail", ""))[:300]}
    err = body.get("error")
    vpc.finish(tid, bool(body.get("ok")), res, None if err is None else str(err)[:1000])
    return {"ok": True}


@app.post("/api/vpc/tasks/{tid}/file")
async def vpc_file(tid: str, request: Request, x_filename: str = Header("import.csv"),
                   w: dict = Depends(_vpc_worker)):
    t = _worker_task(tid, w)
    if t["kind"] != "import":
        raise HTTPException(400, "only import tasks upload a file")
    try:                                      # refuse before reading anything when the size is declared
        declared = int(request.headers.get("content-length") or 0)
    except ValueError:
        declared = 0
    if declared > config.MAX_UPLOAD_BYTES:
        vpc.finish(tid, False, error="file too large")
        raise HTTPException(413, "file too large")
    staged = config.DATA_DIR / "uploads" / f"ingest_{uuid.uuid4().hex}"
    total, queued = 0, False
    try:
        with open(staged, "wb") as f:         # streamed to disk in chunks, never held whole in memory
            async for chunk in request.stream():
                total += len(chunk)
                if total > config.MAX_UPLOAD_BYTES:
                    vpc.finish(tid, False, error="file too large")
                    raise HTTPException(413, "file too large")
                f.write(chunk)
        c = connectors.get(t["connection_id"])
        user = t["payload"]["user"]
        with db.conn() as con:
            r = con.execute("SELECT * FROM users WHERE id=?", (user["id"],)).fetchone()
        u = {**(db.row(r) if r else {}), "id": user["id"], "org_id": user["org_id"], "role": (db.row(r) if r else {}).get("role", "engineer")}
        b = ConnImportIn(**t["payload"]["options"])
        fname = x_filename.rsplit("/", 1)[-1][:120]
        try:
            if b.as_ != "recording" and total > config.INLINE_INGEST_BYTES:     # a worker parses big files
                resp = await run_in_threadpool(ingest_job, c, b, staged, fname, total, u)
                queued = True
                out = json.loads(resp.body)
            else:
                if b.as_ == "recording" and total > recordings.MAX_VALUES * 4:
                    raise HTTPException(400, "object too large for a recording; import it as a dataset")
                out = await run_in_threadpool(_ingest_connector, c, b, staged.read_bytes(), fname, u)
        except (data.DataError, HTTPException) as e:
            msg = str(e.detail) if isinstance(e, HTTPException) else str(e)
            vpc.finish(tid, False, error=msg)
            if isinstance(e, HTTPException):
                raise
            raise HTTPException(400, msg) from None
    except HTTPException:
        raise
    except Exception as e:                    # noqa: BLE001 - the task ends failed, never stays 'running'
        import logging
        from ..jobqueue import _scrub
        logging.getLogger("sai.vpc").exception("vpc import %s failed", tid)
        msg = _scrub(f"import failed: {type(e).__name__}: {e}")[:500]
        vpc.finish(tid, False, error=msg)
        raise HTTPException(400, msg) from None
    finally:
        if not queued:
            staged.unlink(missing_ok=True)
    vpc.finish(tid, True, out)
    return {"ok": True}


@app.post("/api/vpc/tasks/{tid}/progress")
def vpc_progress(tid: str, body: dict, w: dict = Depends(_vpc_worker)):
    _worker_task(tid, w)
    keep = ("trials", "completed", "last_candidate", "last_status", "stage")
    vpc.progress(tid, {k: _scalar(body.get(k), 120) for k in keep if k in body})
    return {"ok": True}


@app.post("/api/vpc/profile")
def vpc_profile(body: dict, w: dict = Depends(_vpc_worker)):
    """SAI resource profile for an on-site AutoML search (L2): the worker sends an architecture description
    (candidate, configuration, input shape), never data; the SAI compiler stays on the platform."""
    from .. import automl_bridge
    ratelimit.enforce("vpc_profile", w["id"], "profile requests")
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
    from .. import automl_bridge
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
def dataset_list(template_id: str | None = None, limit: int = store.DATASETS_MAX, offset: int = 0,
                 u: dict = Depends(auth.current)):
    """Newest first, `limit` (at most 200) from `offset`."""
    return store.datasets(template_id, auth.scope(u), max(1, min(limit, store.DATASETS_MAX)), max(0, offset))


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
    from .. import preprocess
    _ds(did, u)
    X, y, labels, meta = data.load(did)
    task = meta.get("task", "classification")
    try:
        cfg = preprocess.normalize_cfg(body.preprocess, meta, X.shape[1:], task)
        return {"config": cfg, **preprocess.preview(X, y, labels, meta, cfg, task)}
    except preprocess.PrepError as e:
        _bad(e)
