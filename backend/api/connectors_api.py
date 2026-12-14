# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform API: data connectors (cloud storage, databases)."""

from __future__ import annotations

import asyncio
import uuid

from fastapi import Depends, HTTPException
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ValidationError
from xml.etree.ElementTree import ParseError as ET_ERRORS
from .. import auth, config, connectors, data, pipeline, ratelimit, recordings, store, vpc
from ..web import _bad, _own, app
from .datasets import _tpl

# ---- data connectors (cloud storage, databases) -------------------------------------------------------------------
def _con(cid: str, u: dict) -> dict:
    c = connectors.get(cid)
    if not c:
        raise HTTPException(404, "unknown connection")
    _own(u, c.get("org_id"), "connection")
    return c


def _can_edit(c: dict, u: dict):
    """Changing or deleting a connection (where its secrets are sent) is for an organisation admin or its creator."""
    if not (auth.has(u, "org_admin") or c.get("created_by") == u["id"]):
        raise HTTPException(403, "only an organisation admin or the person who created this connection can change it")


@app.get("/api/connectors")
def connector_list(u: dict = Depends(auth.current)):
    return {"kinds": connectors.KINDS, "connections": connectors.list_(auth.scope(u)),
            "private_endpoints": connectors.private_allowed()}


class ConnIn(BaseModel):
    kind: str = ""
    name: str = ""
    config: dict = {}
    secrets: dict = {}


@app.post("/api/connectors")
def connector_create(body: ConnIn, u: dict = Depends(auth.current)):
    try:
        c = connectors.create(u["org_id"], u["id"], body.kind, body.name, body.config, body.secrets)
    except data.DataError as e:
        _bad(e)
    auth.audit(u, "connection_created", c["id"], {"kind": c["kind"], "name": c["name"]})
    return c


@app.put("/api/connectors/{cid}")
def connector_update(cid: str, body: ConnIn, u: dict = Depends(auth.current)):
    _can_edit(_con(cid, u), u)
    try:
        c = connectors.update(cid, body.name or None, body.config, body.secrets)
    except data.DataError as e:
        _bad(e)
    auth.audit(u, "connection_updated", cid, {"secrets_set": c["secrets_set"]})
    return c


@app.delete("/api/connectors/{cid}")
def connector_delete(cid: str, u: dict = Depends(auth.current)):
    _can_edit(_con(cid, u), u)
    connectors.delete(cid)
    auth.audit(u, "connection_deleted", cid, {})
    return {"ok": True}


@app.post("/api/connectors/{cid}/test", dependencies=[Depends(ratelimit.per_user("fetch"))])
async def connector_test(cid: str, u: dict = Depends(auth.current)):
    c = await run_in_threadpool(_con, cid, u)
    if c["config"].get("via_worker"):
        return await _via_worker(c, "test", {}, u)
    try:
        return await run_in_threadpool(connectors.test, cid)
    except data.DataError as e:
        return {"ok": False, "detail": str(e)}


@app.get("/api/connectors/{cid}/browse", dependencies=[Depends(ratelimit.per_user("fetch"))])
async def connector_browse(cid: str, prefix: str = "", u: dict = Depends(auth.current)):
    c = await run_in_threadpool(_con, cid, u)
    if c["config"].get("via_worker"):
        return await _via_worker(c, "browse", {"prefix": prefix}, u)
    try:
        return {"items": await run_in_threadpool(connectors.browse, cid, prefix)}
    except (data.DataError, ET_ERRORS) as e:
        _bad(e)


class ConnImportIn(BaseModel):
    key: str | None = None            # object stores
    query: str | None = None          # databases
    as_: str = "dataset"              # dataset | recording
    template_id: str | None = None
    name: str | None = None
    window: int | None = None
    hop: int | None = None
    licence: str = "unknown"
    sample_rate: float | None = None
    mapping: dict | None = None

    model_config = {"populate_by_name": True}


def _ingest_connector(c: dict, b: "ConnImportIn", raw: bytes, fname: str, u: dict) -> dict:
    """Turn fetched bytes into a recording or a dataset (direct imports and VPC-worker imports alike)."""
    cid = c["id"]
    try:
        if b.as_ == "recording":
            if not fname.lower().endswith((".csv", ".txt")) and not b.query:
                raise data.DataError("recordings import CSV objects")
            r = recordings.from_csv(raw, u["org_id"], u["id"], b.name or fname, b.sample_rate, b.licence,
                                    b.template_id, source=f"connector:{c['kind']}")
            auth.audit(u, "recording_imported", r["id"], {"connection": cid, "key": b.key})
            return {"recording": r}
        if not b.template_id:
            raise data.DataError("choose the model type")
        meta = data.ingest_bytes(raw, fname if not b.query else "query.csv", _tpl(b.template_id, u), window=b.window,
                                 hop=b.hop, mapping=b.mapping, licence=b.licence)
    except (data.DataError, ET_ERRORS) as e:
        _bad(e)
    return _store_connector_dataset(c, b, meta, u)


def _store_connector_dataset(c: dict, b: "ConnImportIn", meta: dict, u: dict) -> dict:
    cid = c["id"]
    meta["source"] = f"connector:{c['kind']}"
    if b.name:
        meta["name"] = b.name[:120]
    store.add_dataset(meta, u["org_id"])
    auth.audit(u, "dataset_imported", meta["id"], {"connection": cid, "key": b.key, "query": bool(b.query)})
    return {"dataset": meta}


MAX_WAITS_PER_USER = 3                     # concurrent waits for a VPC worker per user (more answer 202 at once)
_WAITS: dict[str, int] = {}


async def _via_worker(c: dict, kind: str, payload: dict, u: dict):
    """Run a connector operation on the organisation's VPC worker; answer when it is done within vpc.WAIT_S, else
    return the pending task (202) for the UI to poll at GET /api/vpc/tasks/{id}. The wait is asynchronous (it
    holds no request thread) and each user has at most MAX_WAITS_PER_USER of them at once."""
    t = await run_in_threadpool(vpc.submit, c["org_id"] or u["org_id"], c["id"], kind, payload)
    if _WAITS.get(u["id"], 0) < MAX_WAITS_PER_USER:
        _WAITS[u["id"]] = _WAITS.get(u["id"], 0) + 1
        try:
            loop = asyncio.get_running_loop()
            end = loop.time() + vpc.WAIT_S
            while True:
                t = await run_in_threadpool(vpc.get, t["id"])
                if t["status"] in ("succeeded", "failed") or loop.time() >= end:
                    break
                await asyncio.sleep(0.25)
        finally:
            _WAITS[u["id"]] -= 1
            if _WAITS[u["id"]] <= 0:
                _WAITS.pop(u["id"], None)
    if t["status"] == "failed":
        if kind == "test":
            return {"ok": False, "detail": f"VPC worker: {t['error']}"}
        raise HTTPException(400, f"VPC worker: {t['error']}")
    if t["status"] != "succeeded":
        online = [w for w in await run_in_threadpool(vpc.workers, c["org_id"]) if w["online"]]
        return JSONResponse({"pending": True, "task": t["id"], "workers_online": len(online),
                             "detail": "waiting for your VPC worker" + ("" if online else " (none is online)")},
                            status_code=202)
    return t["result"]


def ingest_job(c: dict, b: "ConnImportIn", staged, fname: str, size: int, u: dict) -> JSONResponse:
    """A large imported object: a worker parses it (like a large upload); the staged file is the job's input and
    the job removes it. The client polls the job and gets the dataset from its result."""
    if not b.template_id:
        raise data.DataError("choose the model type")
    _tpl(b.template_id, u)
    job = pipeline.create("ingest", {"path": str(staged), "filename": fname, "template_id": b.template_id,
                                     "window": b.window, "hop": b.hop, "mapping": b.mapping,
                                     "licence": b.licence or "unknown", "name": (b.name or "")[:120] or None,
                                     "source": f"connector:{c['kind']}"},
                          org_id=u["org_id"], user_id=u["id"], priority=1)
    auth.audit(u, "dataset_import_queued", job["id"], {"connection": c["id"], "key": b.key, "bytes": size})
    return JSONResponse({"job": {"id": job["id"], "status": job["status"]}}, status_code=202)


def _import_direct(c: dict, b: "ConnImportIn", u: dict):
    """Fetch from the connection and ingest. Objects are streamed to uploads/ (never held whole in memory) and parsed
    inline up to config.INLINE_INGEST_BYTES, else by an `ingest` job."""
    cid = c["id"]
    staged, queued = None, False
    try:
        if b.key:
            staged = config.DATA_DIR / "uploads" / f"ingest_{uuid.uuid4().hex}"
            _, fname = connectors.fetch(cid, b.key, dest=staged)
            size = staged.stat().st_size
            if b.as_ == "recording" and size > recordings.MAX_VALUES * 4:
                raise data.DataError("object too large for a recording; import it as a dataset")
            if b.as_ != "recording" and size > config.INLINE_INGEST_BYTES:
                out = ingest_job(c, b, staged, fname, size, u)
                queued = True
                return out
            raw = staged.read_bytes()
        elif b.query:
            raw, fname = connectors.time_to_seconds(connectors.query(cid, b.query)), f"{c['name']}-query.csv"
            if b.as_ != "recording" and len(raw) > config.INLINE_INGEST_BYTES:
                # a large result is parsed by a worker, like a large object (never inline in the API process)
                staged = config.DATA_DIR / "uploads" / f"ingest_{uuid.uuid4().hex}"
                staged.write_bytes(raw)
                out = ingest_job(c, b, staged, "query.csv", len(raw), u)
                queued = True
                return out
        else:
            raise data.DataError("give an object key or a query")
    except (data.DataError, ET_ERRORS) as e:
        _bad(e)
    finally:
        if staged is not None and not queued:
            staged.unlink(missing_ok=True)
    return _ingest_connector(c, b, raw, fname, u)


@app.post("/api/connectors/{cid}/import", dependencies=[Depends(ratelimit.per_user("fetch"))])
async def connector_import(cid: str, body: dict, u: dict = Depends(auth.current)):
    c = await run_in_threadpool(_con, cid, u)
    try:
        b = ConnImportIn(**{("as_" if k == "as" else k): v for k, v in body.items()})
    except ValidationError as e:
        bad = ", ".join(".".join(str(x) for x in err.get("loc", ())) for err in e.errors()[:5])
        raise HTTPException(422, f"invalid import options: {bad}") from None
    if b.as_ not in ("dataset", "recording"):
        _bad("as must be 'dataset' or 'recording'")
    if c["config"].get("via_worker"):
        if not (b.key or b.query):
            _bad("give an object key or a query")
        return await _via_worker(c, "import", {"options": b.model_dump(), "user": {"id": u["id"], "org_id": u["org_id"]}}, u)
    return await run_in_threadpool(_import_direct, c, b, u)
