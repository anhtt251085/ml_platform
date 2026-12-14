# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform API: recordings: labelling tool and live capture."""

from __future__ import annotations

from fastapi import Depends, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel
from .. import auth, data, ratelimit, recordings, store
from ..web import _bad, _job, _own, app
from .datasets import _tpl

# ---- recordings: labelling tool and live capture ------------------------------------------------------------------
MAX_RECORDING_CSV = recordings.MAX_VALUES * 4     # what was read before (then silently cut); now a clear 413
def _rec(rid: str, u: dict) -> dict:
    r = recordings.get(rid)
    if not r:
        raise HTTPException(404, "unknown recording")
    _own(u, r.get("org_id"), "recording")
    return r


@app.get("/api/recordings")
def recording_list(u: dict = Depends(auth.current)):
    return recordings.list_(auth.scope(u))


@app.post("/api/recordings/upload", dependencies=[Depends(ratelimit.per_user("upload"))])
async def recording_upload(file: UploadFile = File(...), name: str | None = Form(None),
                           sample_rate: float | None = Form(None), licence: str = Form("unknown"),
                           template_id: str | None = Form(None), u: dict = Depends(auth.current)):
    raw = await file.read(MAX_RECORDING_CSV + 1)
    if len(raw) > MAX_RECORDING_CSV:          # refused, never silently cut (a cut file imports a partial signal)
        raise HTTPException(413, f"a recording CSV is at most {MAX_RECORDING_CSV // (1 << 20)} MB; import larger "
                                 "signals through a connector or split the file")
    try:
        r = await run_in_threadpool(recordings.from_csv, raw, u["org_id"], u["id"], name or file.filename or "recording",
                                    sample_rate, licence, template_id)
    except data.DataError as e:
        _bad(e)
    auth.audit(u, "recording_uploaded", r["id"], {"name": r["name"]})
    return r


@app.get("/api/recordings/{rid}")
def recording_get(rid: str, u: dict = Depends(auth.current)):
    r = _rec(rid, u)
    r["samples"] = recordings.samples(r)
    return r


@app.get("/api/recordings/{rid}/view")
def recording_view(rid: str, start: int = 0, end: int | None = None, points: int = 1000, tail: int | None = None,
                   u: dict = Depends(auth.current)):
    return recordings.view(_rec(rid, u), start, end, points, tail)


class SpansIn(BaseModel):
    spans: list[dict]
    replace: bool = False
    labels: list[str] | None = None


@app.put("/api/recordings/{rid}/spans")
def recording_spans(rid: str, body: SpansIn, u: dict = Depends(auth.current)):
    _rec(rid, u)
    try:
        r = recordings.set_spans(rid, body.spans, body.replace)
        if body.labels is not None:
            r = recordings.set_labels(rid, body.labels)
    except data.DataError as e:
        _bad(e)
    return r


class SuggestIn(BaseModel):
    job_id: str
    hop: int | None = None
    min_conf: float = 0.6
    start: int = 0
    end: int | None = None


@app.post("/api/recordings/{rid}/suggest")
def recording_suggest(rid: str, body: SuggestIn, u: dict = Depends(auth.current)):
    r = _rec(rid, u)
    j = _job(body.job_id, u)
    if j["kind"] != "train" or j["status"] != "succeeded":
        raise HTTPException(400, "suggestions come from a finished project")
    try:
        return recordings.suggest(r, body.job_id, body.hop, body.min_conf, body.start, body.end)
    except (data.DataError, ValueError) as e:
        _bad(e)


class RecDatasetIn(BaseModel):
    recording_ids: list[str]
    template_id: str
    name: str = "Labelled recordings"
    window: int | None = None
    hop: int | None = None
    min_cover: float = 0.5
    licence: str | None = None


@app.post("/api/recordings/dataset")
def recording_dataset(body: RecDatasetIn, u: dict = Depends(auth.current)):
    recs = [_rec(x, u) for x in body.recording_ids]
    if not recs:
        raise HTTPException(400, "pick at least one recording")
    if any(r["status"] == "capturing" for r in recs):
        raise HTTPException(409, "stop the capture first")
    t = _tpl(body.template_id, u)
    try:
        meta = recordings.to_dataset(recs, t, body.name[:120], body.window, body.hop,
                                     max(0.1, min(body.min_cover, 1.0)), body.licence)
    except data.DataError as e:
        _bad(e)
    store.add_dataset(meta, u["org_id"])
    auth.audit(u, "dataset_from_recordings", meta["id"], {"recordings": body.recording_ids})
    return meta


@app.delete("/api/recordings/{rid}")
def recording_delete(rid: str, u: dict = Depends(auth.current)):
    r = _rec(rid, u)
    if r["status"] == "capturing":
        raise HTTPException(409, "stop the capture first")
    recordings.delete(rid)
    auth.audit(u, "recording_deleted", rid, {})
    return {"ok": True}


class CaptureIn(BaseModel):
    name: str = "Live capture"
    channels: list[str]
    sample_rate: float
    template_id: str | None = None
    licence: str = "proprietary"


@app.post("/api/recordings/capture")
def capture_start(body: CaptureIn, u: dict = Depends(auth.current)):
    open_ = [r for r in recordings.list_(u["org_id"]) if r["status"] == "capturing" and r.get("created_by") == u["id"]]
    if len(open_) >= 3:
        raise HTTPException(409, f"you already have {len(open_)} captures running; stop one first")
    try:
        r, token = recordings.start_capture(u["org_id"], u["id"], body.name, body.channels, body.sample_rate,
                                            body.template_id, body.licence)
    except data.DataError as e:
        _bad(e)
    auth.audit(u, "capture_started", r["id"], {"channels": len(body.channels)})
    return {**r, "token": token, "push_url": f"/api/capture/{r['id']}/push"}


@app.post("/api/capture/{rid}/push")
async def capture_push(rid: str, request: Request, x_capture_token: str = Header("")):
    """Device side: samples for a running capture (token from starting it; no user login)."""
    try:
        r = recordings.check_token(rid, x_capture_token)
    except PermissionError:
        raise HTTPException(401, "bad capture token") from None
    except data.DataError as e:
        _bad(e, 409)
    chunks, total = [], 0
    async for chunk in request.stream():       # read up to the limit, never the whole of an oversized body
        total += len(chunk)
        if total > 16 * 1024 * 1024:
            raise HTTPException(413, "at most 16 MB per request")
        chunks.append(chunk)
    body = b"".join(chunks)
    try:
        arr = recordings.parse_push(body, request.headers.get("content-type", ""), len(r["channels"]))
        seq = request.headers.get("x-capture-seq")
        if seq is None:
            n, dup = recordings.push(r, arr), False
        else:                                # retried batch (same session + seq): dropped, not appended twice
            try:
                seq = int(seq)
            except ValueError:
                raise data.DataError("X-Capture-Seq must be an integer") from None
            n, added = recordings.push_seq(r, arr, request.headers.get("x-capture-session", ""), seq)
            dup = not added
    except data.DataError as e:
        _bad(e)
    return {"received": 0 if dup else int(len(arr)), "samples": n, **({"duplicate": True} if dup else {})}


class MarkIn(BaseModel):
    label: str | None = None


@app.post("/api/recordings/{rid}/mark")
def capture_mark(rid: str, body: MarkIn, u: dict = Depends(auth.current)):
    _rec(rid, u)
    try:
        return recordings.mark(rid, body.label)
    except data.DataError as e:
        _bad(e)


@app.post("/api/recordings/{rid}/stop")
def capture_stop(rid: str, u: dict = Depends(auth.current)):
    _rec(rid, u)
    r = recordings.stop_capture(rid)
    auth.audit(u, "capture_stopped", rid, {"samples": recordings.samples(r)})
    return {**r, "samples": recordings.samples(r)}
