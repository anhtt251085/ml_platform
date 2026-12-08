# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform API: projects."""

from __future__ import annotations

from fastapi import Depends, HTTPException
from pydantic import BaseModel
from .. import archlib, archspec, auth, commercial, db, pipeline, store
from ..web import _bad, _busy, _one_start, _model_io, _own, app
from .datasets import _ds, _tpl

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
    from .. import preprocess
    try:
        preprocess.normalize_cfg(body.preprocess, d, d["shape"], d.get("task", "classification"))
    except preprocess.PrepError as e:
        _bad(e)
    if body.goal not in pipeline.GOALS:
        raise HTTPException(400, f"goal must be one of {pipeline.GOALS}")
    cfg = body.model_dump()
    cfg["max_candidates"] = max(2, min(cfg["max_candidates"], 16))
    cfg["_org_id"] = u["org_id"]
    with _one_start():
        _busy(pipeline.active_jobs("recommend", lambda p: (p.get("dataset_id"), p.get("template_id"), p.get("goal"),
                                                            sorted(p.get("targets") or []))
                                   == (body.dataset_id, body.template_id, body.goal, sorted(body.targets)),
                                   u["org_id"]), "a recommendation for this data, goal and boards")
        job = pipeline.create("recommend", cfg, org_id=u["org_id"], user_id=u["id"], priority=1)
    auth.audit(u, "recommend_started", job["id"], {"template": body.template_id, "dataset": body.dataset_id})
    return job


@app.post("/api/projects")
def project_create(body: ProjectIn, u: dict = Depends(auth.current)):
    _tpl(body.template_id, u)
    d = _ds(body.dataset_id, u)
    from .. import preprocess
    try:
        pcfg = preprocess.normalize_cfg(body.preprocess, d, d["shape"], d.get("task", "classification"))
    except preprocess.PrepError as e:
        _bad(e)
    if body.goal not in pipeline.GOALS:
        raise HTTPException(400, f"goal must be one of {pipeline.GOALS}")
    cfg = body.model_dump()
    cfg["epochs"] = max(1, min(cfg["epochs"], 200))
    from .. import trainer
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
