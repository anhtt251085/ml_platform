# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform API: datasets."""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from fastapi import Depends, File, Form, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from .. import auth, config, data, pipeline, ratelimit, store
from ..web import _bad, _own, app

# ---- datasets ----------------------------------------------------------------------------------------------------
def _tpl(tid, u: dict | None = None):
    """A template the caller may use: customers get published (and deprecated, for old projects) ones only."""
    t = store.template(tid)
    if not t or (u is not None and t.get("status") == "draft" and not auth.has(u, "studio")):
        raise HTTPException(404, "unknown model type")
    return t


async def _stage_upload(file: UploadFile, limit: int) -> Path:
    """Stream an upload to uploads/ in 1 MB chunks (constant memory), stopping at the limit."""
    dst = config.DATA_DIR / "uploads" / f"ingest_{uuid.uuid4().hex}"
    total = 0
    try:
        with open(dst, "wb") as f:
            while True:
                chunk = await file.read(1 << 20)
                if not chunk:
                    break
                total += len(chunk)
                if total > limit:
                    raise HTTPException(413, f"file larger than {limit // (1 << 20)} MB")
                f.write(chunk)
    except OSError:                         # disk full / quota: a clear answer, nothing half-written kept
        dst.unlink(missing_ok=True)
        raise HTTPException(507, "the server could not store the upload right now; try again later") from None
    except BaseException:                   # over the limit, client gone, cancelled: nothing half-written kept
        dst.unlink(missing_ok=True)
        raise
    return dst


MAX_MODEL_BYTES = 256 * 1024 * 1024        # an MCU model is far smaller; this bounds the explorer upload
# a long-format series file of data.MAX_SERIES_POINTS rows is far smaller; it is parsed inline, so bound it here
MAX_SERIES_BYTES = min(config.MAX_UPLOAD_BYTES, 256 * 1024 * 1024)




def _ds(did: str, u: dict) -> dict:
    d = store.dataset(did)
    if not d:
        raise HTTPException(404, "unknown dataset")
    _own(u, d.get("org_id"), "dataset")
    return d


@app.post("/api/datasets/preview", dependencies=[Depends(ratelimit.per_user("upload"))])
async def dataset_preview(file: UploadFile = File(...), u: dict = Depends(auth.current)):
    """CSV header, first rows and a guessed column mapping for the mapping step."""
    raw = await file.read(2_000_000)
    try:
        return data.csv_preview(raw)
    except data.DataError as e:
        _bad(e)


@app.post("/api/datasets/upload", dependencies=[Depends(ratelimit.per_user("upload"))])
async def dataset_upload(template_id: str = Form(...), file: UploadFile = File(...), window: int | None = Form(None),
                         hop: int | None = Form(None), mapping: str | None = Form(None),
                         licence: str | None = Form(None), u: dict = Depends(auth.current)):
    tpl = _tpl(template_id, u)
    try:
        m = json.loads(mapping) if mapping else None
    except json.JSONDecodeError as e:
        _bad(e)
    staged = await _stage_upload(file, config.MAX_UPLOAD_BYTES)
    size = staged.stat().st_size
    if size > config.INLINE_INGEST_BYTES:
        # big file: a worker parses it; the client polls the job and gets the dataset from its result
        job = pipeline.create("ingest", {"path": str(staged), "filename": file.filename or "upload.csv",
                                         "template_id": template_id, "window": window, "hop": hop, "mapping": m,
                                         "licence": licence or "unknown"}, org_id=u["org_id"], user_id=u["id"], priority=1)
        auth.audit(u, "dataset_upload_queued", job["id"], {"name": file.filename, "bytes": size})
        auth.meter(u["org_id"], "upload_bytes", size, job["id"])
        return JSONResponse({"job": {"id": job["id"], "status": job["status"]}}, status_code=202)
    try:
        # parsing / feature extraction is CPU work: keep it off the event loop (the staged file is read there)
        meta = await run_in_threadpool(data.ingest_bytes, staged, file.filename or "upload.csv", tpl, window=window,
                                       hop=hop, mapping=m, licence=licence or "unknown")
    except data.DataError as e:
        _bad(e)
    finally:
        staged.unlink(missing_ok=True)
    store.add_dataset(meta, u["org_id"])
    auth.audit(u, "dataset_uploaded", meta["id"], {"name": meta.get("name"), "n": meta.get("n")})
    auth.meter(u["org_id"], "upload_bytes", size, meta["id"])
    return meta


@app.post("/api/datasets/series", dependencies=[Depends(ratelimit.per_user("upload"))])
async def dataset_series_upload(file: UploadFile = File(...), series_col: str | None = Form(None),
                                time_col: str | None = Form(None), value_col: str | None = Form(None),
                                licence: str | None = Form(None), u: dict = Depends(auth.current)):
    """Long-format time series (one row per series and time) for forecasting studies."""
    staged = await _stage_upload(file, MAX_SERIES_BYTES)
    try:
        meta = await run_in_threadpool(data.from_series_csv, staged, file.filename or "series.csv", licence or "unknown",
                                       series_col or None, time_col or None, value_col or None)
    except data.DataError as e:
        _bad(e)
    finally:
        staged.unlink(missing_ok=True)
    store.add_dataset(meta, u["org_id"])
    auth.audit(u, "dataset_uploaded", meta["id"], {"name": meta.get("name"), "n": meta.get("n"), "kind": "series"})
    return meta


@app.post("/api/datasets/series-demo")
def dataset_series_demo(body: dict | None = None, u: dict = Depends(auth.current)):
    b = body or {}
    try:
        meta = data.series_demo(int(b.get("series", 12)), int(b.get("length", 144)), int(b.get("season", 12)),
                                anomalies=bool(b.get("anomalies", True)))       # sizes clamped there
    except (data.DataError, ValueError, TypeError, OverflowError) as e:
        _bad(e)
    store.add_dataset(meta, u["org_id"])
    return meta


class UrlIn(BaseModel):
    template_id: str
    url: str
    window: int | None = None
    hop: int | None = None
    licence: str = "unknown"


@app.post("/api/datasets/url", dependencies=[Depends(ratelimit.per_user("fetch"))])
def dataset_url(body: UrlIn, u: dict = Depends(auth.current)):
    tpl = _tpl(body.template_id, u)
    staged = None
    try:
        staged = data.stage_url(body.url)             # streamed to uploads/, never held whole in memory
        size = staged.stat().st_size
        if size > config.INLINE_INGEST_BYTES:         # big file: a worker parses it, like a large upload
            job = pipeline.create("ingest", {"path": str(staged), "filename": data.url_name(body.url),
                                             "template_id": body.template_id, "window": body.window, "hop": body.hop,
                                             "mapping": None, "licence": body.licence or "unknown"},
                                  org_id=u["org_id"], user_id=u["id"], priority=1)
            staged = None                             # the job owns (and removes) the file now
            auth.audit(u, "dataset_fetch_queued", job["id"], {"url": body.url, "bytes": size})
            return JSONResponse({"job": {"id": job["id"], "status": job["status"]}}, status_code=202)
        meta = data.ingest_bytes(staged, data.url_name(body.url), tpl, window=body.window, hop=body.hop,
                                 licence=body.licence)
    except (data.DataError, OSError) as e:
        _bad(e)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
    store.add_dataset(meta, u["org_id"])
    auth.audit(u, "dataset_fetched", meta["id"], {"url": body.url})
    return meta


class DemoIn(BaseModel):
    template_id: str
    per_class: int = 300


@app.post("/api/datasets/demo")
def dataset_demo(body: DemoIn, u: dict = Depends(auth.current)):
    t = _tpl(body.template_id, u)
    if not t.get("synth"):
        raise HTTPException(400, "this model type has no synthetic demo data; upload a dataset")
    meta = data.from_synthetic(t, max(30, min(body.per_class, 2000)))
    store.add_dataset(meta, u["org_id"])
    return meta
