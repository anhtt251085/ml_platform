# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform API: several models on one board (SAI multi-model plugin)."""

from __future__ import annotations

from fastapi import Depends, HTTPException
from pydantic import BaseModel
from .. import auth, commercial, config, pipeline, sai_engine
from ..web import _busy, _one_start, _job, app

# ---- several models on one board (SAI multi-model plugin) ----------------------------------------------------------
class MultiIn(BaseModel):
    name: str = "Multi-model"
    job_ids: list[str]
    target: str = "cortex-m7"
    budgets: dict = {}


@app.post("/api/multimodel")
def multimodel_start(body: MultiIn, u: dict = Depends(auth.current)):
    from .. import multimodel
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
    commercial.check_compute(u)                   # metered monthly allowances (compute, SAI compiles)
    with _one_start():
        _busy(pipeline.active_jobs("multimodel", lambda p: sorted(p.get("job_ids") or []) == sorted(ids)
                                   and p.get("target") == body.target, u["org_id"]),
              "a build of these projects together")
        job = pipeline.create("multimodel", {"name": body.name[:80], "job_ids": ids, "target": body.target,
                                             "budgets": body.budgets}, org_id=u["org_id"], user_id=u["id"],
                              priority=1)
    auth.audit(u, "multimodel_started", job["id"], {"projects": ids, "target": body.target})
    return job


@app.get("/api/multimodel/available")
def multimodel_available(u: dict = Depends(auth.current)):
    from .. import multimodel, seqfront
    return {"multimodel": multimodel.available(), "sequence_models": seqfront.available(),
            "reason": None if multimodel.available() else multimodel.why_unavailable()}
