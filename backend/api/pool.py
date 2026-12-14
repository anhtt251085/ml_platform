# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform API: model pool."""

from __future__ import annotations

import copy
import hashlib
import json
import threading
from collections import OrderedDict

from fastapi import Depends, HTTPException
from .. import archspec, auth, pipeline, store
from ..web import _bad, _busy, app

# ---- model pool --------------------------------------------------------------------------------------------------
# MACs / parameters per variant, cached by a hash of what they are computed from (input, labels, task, variants):
# an edited template hashes differently, so a change is never served stale and no invalidation is needed (round 22:
# /api/catalog normalised every variant of every template per request). Bounded, least recently used out first.
_SIZES: OrderedDict[str, dict] = OrderedDict()
_SIZES_MAX = 2048
_SIZES_LOCK = threading.Lock()


def _sizes_key(t: dict) -> str:
    body = json.dumps([t.get("input"), t.get("labels"), t.get("task"), t.get("variants")], sort_keys=True,
                      default=str)
    return hashlib.sha256(body.encode()).hexdigest()


def _sizes(t: dict) -> dict:
    key = _sizes_key(t)
    with _SIZES_LOCK:
        hit = _SIZES.get(key)
        if hit is not None:
            _SIZES.move_to_end(key)
            return copy.deepcopy(hit)
    sizes = {}
    for size, layers in t["variants"].items():
        try:
            n_out = len(t["labels"]) if t["task"] == "classification" else 1 if t["task"] == "regression" else \
                t["input"]["channels"] * t["input"]["height"] * t["input"]["width"]
            spec = archspec.normalize({"input": t["input"], "layers": layers, "outputs": n_out})
            s = archspec.summary(spec)
            sizes[size] = {"macs": s["macs"], "params": s["params"]}
        except archspec.SpecError as e:
            sizes[size] = {"error": str(e)}
    with _SIZES_LOCK:
        _SIZES[key] = sizes
        while len(_SIZES) > _SIZES_MAX:
            _SIZES.popitem(last=False)
    return copy.deepcopy(sizes)


@app.get("/api/catalog")
def catalog(drafts: bool = False, u: dict = Depends(auth.current)):
    out = []
    for t in store.templates(include_drafts=drafts and auth.has(u, "studio")):
        t = dict(t)
        t["sizes"] = _sizes(t)
        out.append(t)
    return out


@app.get("/api/catalog/{tid}")
def catalog_item(tid: str, u: dict = Depends(auth.current)):
    t = store.template(tid)
    if not t or (t.get("status") == "draft" and not auth.has(u, "studio")):
        raise HTTPException(404, "unknown model type")
    return t


@app.post("/api/catalog")
def catalog_save(body: dict, u: dict = Depends(auth.require("studio"))):
    if body.get("status") == "published" and not auth.has(u, "publish"):
        raise HTTPException(403, "only researchers publish to the pool")
    body["author"] = body.get("author") or u["name"]
    try:
        t = store.save_template(body, u["org_id"])
    except (ValueError, archspec.SpecError) as e:
        _bad(e)
    auth.audit(u, f"template_{t['status']}", t["id"], {"version": t.get("version")})
    return t


@app.delete("/api/catalog/{tid}")
def catalog_delete(tid: str, u: dict = Depends(auth.require("studio"))):
    _busy(pipeline.active_jobs(("train", "basetrain", "recommend"), lambda p: p.get("template_id") == tid),
          "a project or job of this model type")
    try:
        store.delete_template(tid)
    except ValueError as e:
        _bad(e)
    auth.audit(u, "template_deleted", tid)
    return {"ok": True}
