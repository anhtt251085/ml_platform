# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform API: board farm."""

from __future__ import annotations

import json
from pathlib import Path
from fastapi import Depends, Header, HTTPException, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel
import numpy as np
from .. import auth, boards, commercial, config, features, pipeline, ratelimit, sai_engine
from ..web import _bad, _busy, _one_start, _job, _own, app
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
    with _one_start():                      # the check and the new run as one step (two requests at once)
        open_ = boards.open_runs(job_id=body.job_id)
        if open_:
            raise HTTPException(409, f"a board run of this project is already {open_[0]['status']} "
                                     f"({open_[0]['id']}); wait for it to finish")
        plan = commercial.check_board_run(u, bd[body.board_id]["kind"] if body.board_id else "emulated")
        allowed = None if plan["farm"] == "all" else ["emulated", "simulated"]  # enforced again when a board claims it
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


@app.post("/api/boards/runs/{rid}/cancel")
def board_run_cancel(rid: str, u: dict = Depends(auth.current)):
    """Cancel a board run of one's organisation while it prepares, waits or runs (see boards.cancel_run)."""
    run = boards.get_run(rid)
    if not run:
        raise HTTPException(404, "unknown board run")
    _own(u, run.get("org_id"), "board run")
    r = boards.cancel_run(rid)
    auth.audit(u, "board_run_cancelled", rid, {"was": run["status"], "now": r["status"]})
    return {"id": r["id"], "status": r["status"]}


@app.post("/api/agent/register", dependencies=[Depends(ratelimit.per_client("agent_register"))])
def agent_register(body: dict, authorization: str | None = Header(None)):
    aid = auth.agent_from_token(authorization)
    try:
        return {"agent_id": aid, "boards": boards.register(aid, body.get("boards", []))}
    except boards.AgentInputError as e:
        _bad(e)


@app.post("/api/agent/poll")
def agent_poll(body: dict, authorization: str | None = Header(None)):
    aid = auth.agent_from_token(authorization)
    try:
        boards.heartbeat(aid, body.get("health"))
    except boards.AgentInputError as e:
        _bad(e)
    if body.get("heartbeat_only"):          # the agent is busy with a run: keep its boards online, hand out nothing
        rid = body.get("run_id")            # and tell it when that run is no longer its (cancelled, reaped, reset)
        return {"run": None, **({"cancelled": not boards.still_held(rid, aid)} if isinstance(rid, str) else {})}
    # an idle agent holds no run: one still running on a board it reports was lost (agent restarted): re-lease it
    boards.release_orphans(aid, list((body.get("health") or {}).keys()))
    # server-only fields (expected outputs, server paths) never leave the server
    return {"run": boards.agent_view(boards.claim(aid))}


@app.post("/api/agent/token/rotate")
def agent_token_rotate(authorization: str | None = Header(None)):
    """The agent replaces its own token before it expires (agent/board_agent.py with a token file). Only the current
    token may do this; the old one keeps working for the overlap (SAI_PLATFORM_MACHINE_TOKEN_OVERLAP_HOURS)."""
    a = auth.agent_from_token(authorization, full=True)
    if a["which"] == "dev":
        raise HTTPException(400, "the shared development token does not rotate")
    if a["which"] != "current":
        raise HTTPException(409, "this token was already replaced; use the new one (ask an admin to rotate again)")
    ratelimit.enforce("credential", a["id"], "token rotations")
    r, token = auth.rotate_machine_token("agents", a["id"])
    auth.audit(None, "agent_token_rotated", a["id"], {"previous_token_until": r["previous_token_until"], "by": "agent"})
    return {**r, "token": token}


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
    if run["status"] != "running":          # only the run the agent holds now (not old, queued or other runs)
        raise HTTPException(409, f"run {rid} is {run['status']}, not running on your board")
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
            jd = boards.run_files_dir(run)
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
        return _package_response(buf.getvalue())
    import hashlib
    f = _file(run["job_id"], "package.zip")
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return FileResponse(f, media_type="application/zip", headers={"X-SAI-Package-SHA256": h.hexdigest()})


def _package_response(body: bytes) -> Response:
    """The package with its SHA-256 (X-SAI-Package-SHA256): the agent checks it before it builds or flashes
    anything, so a truncated or altered download never reaches a board."""
    import hashlib
    return Response(body, media_type="application/zip",
                    headers={"X-SAI-Package-SHA256": hashlib.sha256(body).hexdigest()})


@app.post("/api/boards/{bid}/reset")
def board_reset(bid: str, body: dict | None = None, u: dict = Depends(auth.require("farm_admin"))):
    try:
        boards.reset_board(bid, force=bool((body or {}).get("force")))
    except ValueError as e:
        raise HTTPException(409, str(e)) from None
    auth.audit(u, "board_reset", bid)
    return {"ok": True}


class CalibrateIn(BaseModel):
    models: list[str] | None = None        # a subset of the reference set (default: all for the board's target)
    objectives: list[str] | None = None    # plan objectives (default: fast, min-ram, min-code)
    timeout_s: int | None = None


@app.post("/api/boards/{bid}/calibrate")
def board_calibrate(bid: str, body: CalibrateIn | None = None, u: dict = Depends(auth.require("farm_admin"))):
    """Calibration run: the reference programs on this board, fits per target (backend/calibrate.py)."""
    from .. import calibrate
    body = body or CalibrateIn()
    try:
        b = calibrate.check_board(bid)
        if body.models:
            calibrate.reference_set(b["target"], body.models)
    except KeyError:
        raise HTTPException(404, "unknown board") from None
    except ValueError as e:
        _bad(e)
    bad = [o for o in body.objectives or [] if o not in sai_engine.OBJECTIVES]
    if bad:
        _bad(ValueError(f"unknown objective(s) {bad}; use {list(sai_engine.OBJECTIVES)}"))
    with _one_start():
        _busy(pipeline.active_jobs("calibration", lambda p: p.get("board_id") == bid), f"a calibration of {bid}")
        j = pipeline.create("calibration", {"board_id": bid, "target": b["target"], "models": body.models,
                                            "objectives": body.objectives, "timeout_s": body.timeout_s},
                            org_id=u["org_id"], user_id=u["id"])
    auth.audit(u, "calibration_requested", j["id"], {"board": bid, "kind": b["kind"]})
    return j


@app.get("/api/calibration/report")
def calibration_report(target: str | None = None, u: dict = Depends(auth.current)):
    """Emulated count vs fitted estimate vs physical measurement, per target and reference program."""
    from .. import calibrate
    if target and target not in sai_engine.MCU_TARGETS:
        raise HTTPException(404, "unknown target")
    return calibrate.report(target)


@app.get("/api/calibration/references")
def calibration_references(u: dict = Depends(auth.current)):
    from .. import calibrate
    return calibrate.references()


@app.post("/api/admin/regression")
def regression_start(body: dict, u: dict = Depends(auth.require("farm_admin"))):
    with _one_start():
        _busy(pipeline.active_jobs("regression"), "a regression run")
        j = pipeline.create("regression", {"templates": body.get("templates"), "hil": body.get("hil", True)},
                            org_id=u["org_id"], user_id=u["id"], priority=-1)
    auth.audit(u, "regression_requested", j["id"])
    return j


@app.get("/api/regressions")
def regressions(u: dict = Depends(auth.current)):
    from .. import regression
    return regression.summary()
