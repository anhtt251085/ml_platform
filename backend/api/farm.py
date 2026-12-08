# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform API: board farm."""

from __future__ import annotations

import json
from pathlib import Path
from fastapi import Depends, Header, HTTPException, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel
import numpy as np
from .. import auth, boards, commercial, config, features, pipeline
from ..web import _bad, _busy, _job, app
from .automl import _file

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
    boards.reap_runs()                      # a run stuck 'preparing' or 'running' does not block the project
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
    # server-only fields (expected outputs, server paths) never leave the server
    return {"run": boards.agent_view(boards.claim(aid))}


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
    if run["status"] == "preparing":        # its build for the board's target does not exist yet
        raise HTTPException(409, f"run {rid} is still preparing")
    from .. import blobstore
    blobstore.ensure_job(run["job_id"], finished=True)     # a build compiled by a worker on another machine
    bdir = Path(run["request"].get("build_dir") or "")
    if run["request"].get("build_dir") and bdir.is_dir() and config.DATA_DIR in bdir.resolve().parents:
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
    from .. import regression
    return regression.summary()
