# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform API: jobs."""

from __future__ import annotations

import uuid
from fastapi import Depends, HTTPException, Query
from pydantic import BaseModel
from .. import archspec, auth, baselines, boards, data, db, devboard, insight, mlperf, pipeline, sai_engine, store
from ..web import _bad, _busy, _one_start, _job, _strip_paths, app
from .datasets import _ds, _tpl
from .recordings_api import _rec

# ---- jobs --------------------------------------------------------------------------------------------------------


@app.get("/api/jobs")
def job_list(kind: str | None = None, limit: int = Query(50, ge=1), before: float | None = None,
             before_id: str | None = None, status: str | None = None, u: dict = Depends(auth.current)):
    """Newest first: `limit` rows (default 50, at most 200). Next page: `before`/`before_id` = the last row's
    `created`/`id`."""
    return [_strip_paths(j) for j in pipeline.list_jobs(kind, limit=limit, org_id=auth.scope(u), before=before,
                                                        status=status, before_id=before_id)]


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
    with _one_start():
        _busy(pipeline.active_jobs("fitcheck", lambda p: p.get("spec") == spec and p.get("targets") == targets,
                                   u["org_id"]), "an SAI check of this input")
        return pipeline.create("fitcheck", {"spec": spec, "targets": targets,
                                            "goal": j["params"].get("goal", "balanced")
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
    ids = [str(x) for x in (body or {}).get("ids") or []] or None
    with _one_start():
        _busy(pipeline.active_jobs("benchmark"), "a benchmark run")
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
    with _one_start():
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
