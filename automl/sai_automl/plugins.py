# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Plugins: how anyone extends the engine without changing its core (spec sections 1 and 3).

Three ways to add a model family, a deployment profiler or anything registered:

1. Python:     from sai_automl import plugins; plugins.register_candidate(...); plugins.register_profiler(...)
2. Packages:   an installed package declares an entry point in the group `sai_automl.plugins`; its target is a
               callable taking this module (the plugin API) and registering what it provides. Loaded once per
               process (coordinator and every trial worker).
3. Study file: `models: [{id: my_net, adapter: "my_pkg.models:MyAdapter", tasks: [...], input_kind: ...,
               space: [{name: width, kind: int, low: 8, high: 64}, ...], options: {...}}]` - the adapter class
               implements the ModelAdapter protocol (fit / predict / save / load) and is constructed with keyword
               arguments task, n_classes, classification, causal (and options=..., when given). `"auto"` in the
               list stands for the default candidates, so custom models can be searched next to them.
               deploy: {"int8_twin": true} asks for the simulated INT8 evaluation (the adapter exposes a torch
               `net`, as DeepAdapter does).

A plugin cannot weaken the engine's guarantees: its candidates go through the same split plan, fold-local
pipeline, sealed test, contract checks and reporting as the built-in ones."""

from __future__ import annotations

import importlib

from . import profiler as _profiler
from . import registry as _registry
from .space import Param, Space

_LOADED: dict = {}
_DONE = False


def register_candidate(c, replace: bool = False):
    return _registry.register(c, replace)


def register_profiler(name: str, prof):
    _profiler.register(name, prof)


def loaded() -> list:
    return [{"name": k, **v} for k, v in _LOADED.items()]


def load():
    """Load entry-point plugins once (group `sai_automl.plugins`). A failing plugin is reported, not fatal."""
    global _DONE
    if _DONE:
        return
    _DONE = True
    try:
        from importlib.metadata import entry_points
        eps = entry_points(group="sai_automl.plugins")
    except Exception:                       # noqa: BLE001
        eps = []
    import sys
    api = sys.modules[__name__]
    for ep in eps:
        try:
            ep.load()(api)
            _LOADED[ep.name] = {"status": "loaded", "value": ep.value}
        except Exception as e:              # noqa: BLE001
            _LOADED[ep.name] = {"status": "failed", "error": f"{type(e).__name__}: {e}"[:300]}


def _param(d: dict) -> Param:
    kind = d.get("kind", "float")
    if kind not in ("categorical", "ordinal", "int", "float"):
        raise ValueError(f"space parameter {d.get('name')}: kind must be categorical, ordinal, int or float")
    return Param(str(d["name"]), kind, d.get("choices"), d.get("low"), d.get("high"), bool(d.get("log", False)),
                 d.get("when") or {}, d.get("default"))


def candidate_from_config(d: dict):
    """A custom candidate declared in a study config (validated; the adapter class is imported lazily)."""
    for k in ("id", "adapter", "tasks"):
        if not d.get(k):
            raise ValueError(f"custom model needs '{k}'")
    if ":" not in d["adapter"]:
        raise ValueError("adapter must be 'package.module:Class'")
    return _registry.Candidate(
        id=str(d["id"]), family=str(d.get("family", d["id"])), tasks=tuple(d["tasks"]),
        input_kind=d.get("input_kind", "tabular"), adapter="custom",
        space=Space([_param(x) for x in d.get("space") or []]), requires=tuple(d.get("requires") or ()),
        fit_mode=d.get("fit_mode", "one_shot"), license_status=d.get("license", "declared by the study"),
        deploy={"onnx": bool(d.get("onnx", False)), **(d.get("deploy") or {})}, adapter_path=d["adapter"],
        notes=d.get("notes", "custom model from the study config"), origin="config",
        options=dict(d.get("options") or {}))


def register_config_models(cfg: dict):
    """Register the custom models of a study config (idempotent; used by the coordinator and each worker)."""
    load()
    models = cfg.get("models")
    if not isinstance(models, list):
        return
    for m in models:
        if isinstance(m, dict):
            register_candidate(candidate_from_config(m), replace=True)


def make_custom(cand, **kw):
    mod, cls = cand.adapter_path.split(":", 1)
    klass = getattr(importlib.import_module(mod), cls)
    for need in ("fit", "predict", "save", "load"):
        if not callable(getattr(klass, need, None)):
            raise TypeError(f"{cand.adapter_path} does not implement {need}() (ModelAdapter protocol)")
    return klass(**kw, **({"options": cand.options} if cand.options else {}))
