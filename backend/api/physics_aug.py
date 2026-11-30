# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform API: physics-based augmentation."""

from __future__ import annotations

from fastapi import Depends
from pydantic import BaseModel
from .. import auth, data, physics, store
from ..web import _bad, app
from .datasets import _ds, _tpl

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
