# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform API: model editor: preview and SAI fit check of an edited baseline, for every user."""

from __future__ import annotations

from fastapi import Depends, HTTPException
from pydantic import BaseModel
from .. import archspec, auth, pipeline, sai_engine
from ..web import _bad, _model_io, app
from .datasets import _ds

# ---- model editor: preview and SAI fit check of an edited baseline, for every user --------------------------------


class ModelIn(BaseModel):
    dataset_id: str
    layers: list[dict]
    preprocess: dict = {}
    targets: list[str] = []
    goal: str = "balanced"


def _model_spec(body: ModelIn, u: dict) -> tuple[dict, str]:
    d = _ds(body.dataset_id, u)
    from .. import preprocess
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
    from ..recommend import receptive_field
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
