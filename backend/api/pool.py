# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform API: model pool."""

from __future__ import annotations

from fastapi import Depends, HTTPException
from .. import archspec, auth, pipeline, store
from ..web import _bad, _busy, app

# ---- model pool --------------------------------------------------------------------------------------------------
@app.get("/api/catalog")
def catalog(drafts: bool = False, u: dict = Depends(auth.current)):
    out = []
    for t in store.templates(include_drafts=drafts and auth.has(u, "studio")):
        t = dict(t)
        t["sizes"] = {}
        for size, layers in t["variants"].items():
            try:
                n_out = len(t["labels"]) if t["task"] == "classification" else 1 if t["task"] == "regression" else \
                    t["input"]["channels"] * t["input"]["height"] * t["input"]["width"]
                spec = archspec.normalize({"input": t["input"], "layers": layers, "outputs": n_out})
                s = archspec.summary(spec)
                t["sizes"][size] = {"macs": s["macs"], "params": s["params"]}
            except archspec.SpecError as e:
                t["sizes"][size] = {"error": str(e)}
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
