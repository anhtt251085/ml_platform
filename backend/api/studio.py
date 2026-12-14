# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform API: researcher studio & explorer."""

from __future__ import annotations

import uuid
from pathlib import Path
from fastapi import Depends, File, Form, HTTPException, UploadFile
from pydantic import BaseModel
from .. import archspec, auth, pipeline, ratelimit, sai_engine
from ..web import _bad, _busy, _one_start, app
from .datasets import MAX_MODEL_BYTES, _ds, _stage_upload, _tpl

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
    with _one_start():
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


@app.post("/api/explorer/analyze", dependencies=[Depends(ratelimit.per_user("upload"))])
async def explorer_analyze(file: UploadFile = File(...), targets: str = Form("md6605,cortex-m7"),
                           goal: str = Form("balanced"), max_ram: int | None = Form(None),
                           u: dict = Depends(auth.require("research"))):
    name = (file.filename or "model.onnx").lower()
    if not name.endswith((".onnx", ".tflite")):
        raise HTTPException(400, "upload an INT8 .onnx or .tflite model")
    staged = await _stage_upload(file, MAX_MODEL_BYTES)            # streamed to disk, constant memory
    path = staged.with_name(f"{uuid.uuid4().hex}{Path(name).suffix}")
    staged.replace(path)
    try:                                     # refuse a bad file now (clear 400), not when the job runs
        sai_engine.check_model_file(path)
    except sai_engine.ModelRejected as e:
        path.unlink(missing_ok=True)
        raise HTTPException(400, str(e).replace(f"model {path.name}", "the uploaded model")) from None
    auth.audit(u, "model_uploaded", path.name, {"filename": file.filename})
    return pipeline.create("analyze", {"model_path": str(path), "filename": file.filename,
                                       "targets": [t for t in targets.split(",") if t], "goal": goal,
                                       "budgets": {"max_ram": max_ram} if max_ram else {}},
                           org_id=u["org_id"], user_id=u["id"], priority=1)
