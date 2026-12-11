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
_PYTHON: dict = {}               # candidates registered from Python in this process (not entry points): id -> Candidate
_IN_ENTRY_POINT = False


def register_candidate(c, replace: bool = False):
    out = _registry.register(c, replace)
    if not _IN_ENTRY_POINT and c.origin in ("builtin", "python"):
        # registered by the caller's own Python code: a trial subprocess does not run that code, so the candidate
        # travels in the trial spec (candidate_spec / register_spec_candidates)
        if c.origin == "builtin":
            c.origin = "python"
        _PYTHON[c.id] = c
    return out


def python_candidate(cid: str):
    """The Python-registered candidate with this id (None for built-in, entry-point and config candidates)."""
    c = _PYTHON.get(cid)
    return c if c is not None and any(x is c for x in _registry.CANDIDATES) else None


def candidate_spec(c) -> dict:
    """A JSON-able definition of a Python-registered candidate, so a worker process can register it again.
    Raises ValueError when it cannot travel: a `check` callable, or an adapter class a subprocess cannot import."""
    from dataclasses import asdict, fields
    if callable(c.check):
        raise ValueError(f"candidate {c.id} has a check() callable, which cannot be passed to a trial subprocess")
    path = c.adapter_path
    if c.adapter == "custom":
        if not path or ":" not in path:
            raise ValueError(f"candidate {c.id}: a custom adapter needs adapter_path 'package.module:Class'")
        mod = path.split(":", 1)[0]
        if mod == "__main__":
            raise ValueError(f"candidate {c.id}: its adapter class lives in __main__, which a trial subprocess cannot "
                             "import; move it into an importable module (or use execution.backend: inline)")
    d = {f.name: getattr(c, f.name) for f in fields(c) if f.name not in ("space", "check")}
    d["tasks"], d["requires"], d["resources"] = list(c.tasks), list(c.requires), list(c.resources)
    d["space"] = {"params": [asdict(p) for p in c.space.params], "forbidden": list(c.space.forbidden),
                  "version": c.space.version}
    return d


def module_root(c) -> str | None:
    """The sys.path entry a subprocess needs to import the candidate's adapter module (None: nothing to add)."""
    import sys
    from pathlib import Path
    if not c.adapter_path or ":" not in c.adapter_path:
        return None
    mod = c.adapter_path.split(":", 1)[0]
    m = sys.modules.get(mod) or importlib.import_module(mod)
    f = getattr(m, "__file__", None)
    if not f:
        return None
    p = Path(f).resolve()
    up = mod.count(".") + (1 if p.name == "__init__.py" else 0)
    return str(p.parents[up])


def register_spec_candidates(specs: list | None):
    """Register the Python-API candidates a trial spec carries (in a worker process; idempotent)."""
    for d in specs or []:
        d = dict(d)
        sp = d.pop("space")
        space = Space([Param(**p) for p in sp["params"]], list(sp.get("forbidden") or []), str(sp.get("version", "1")))
        for k in ("tasks", "requires", "resources"):
            d[k] = tuple(d.get(k) or ())
        _registry.register(_registry.Candidate(space=space, **d), replace=True)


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
    global _IN_ENTRY_POINT
    for ep in eps:
        _IN_ENTRY_POINT = True              # entry points load again in every worker: nothing to pass along
        try:
            ep.load()(api)
            _LOADED[ep.name] = {"status": "loaded", "value": ep.value}
        except Exception as e:              # noqa: BLE001
            _LOADED[ep.name] = {"status": "failed", "error": f"{type(e).__name__}: {e}"[:300]}
        finally:
            _IN_ENTRY_POINT = False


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
    if not isinstance(d["adapter"], str) or ":" not in d["adapter"]:
        raise ValueError("adapter must be 'package.module:Class'")
    _check_adapter_path(d["adapter"])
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


def _check_adapter_path(path: str):
    """A config-declared adapter is imported in the coordinator and every trial worker: refuse modules no study may
    import (os, subprocess, ...) and, with $SAI_AUTOML_ALLOWED_IMPORTS set, anything outside those modules."""
    from .robustness import import_problem
    why = import_problem(path)
    if why:
        raise ValueError(f"adapter {path!r}: {why}")


def make_custom(cand, **kw):
    if getattr(cand, "origin", None) == "config":
        _check_adapter_path(cand.adapter_path)
    mod, cls = cand.adapter_path.split(":", 1)
    klass = getattr(importlib.import_module(mod), cls)
    if not isinstance(klass, type):
        raise TypeError(f"{cand.adapter_path} is not a class")
    for need in ("fit", "predict", "save", "load"):
        if not callable(getattr(klass, need, None)):
            raise TypeError(f"{cand.adapter_path} does not implement {need}() (ModelAdapter protocol)")
    return klass(**kw, **({"options": cand.options} if cand.options else {}))
