# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform API: data connectors (cloud storage, databases)."""

from __future__ import annotations

from fastapi import Depends, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from xml.etree.ElementTree import ParseError as ET_ERRORS
from .. import auth, config, connectors, data, recordings, store, vpc
from ..web import _bad, _own, app
from .datasets import _tpl

# ---- data connectors (cloud storage, databases) -------------------------------------------------------------------
def _con(cid: str, u: dict) -> dict:
    c = connectors.get(cid)
    if not c:
        raise HTTPException(404, "unknown connection")
    _own(u, c.get("org_id"), "connection")
    return c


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
    _con(cid, u)
    try:
        c = connectors.update(cid, body.name or None, body.config, body.secrets)
    except data.DataError as e:
        _bad(e)
    auth.audit(u, "connection_updated", cid, {})
    return c


@app.delete("/api/connectors/{cid}")
def connector_delete(cid: str, u: dict = Depends(auth.current)):
    _con(cid, u)
    connectors.delete(cid)
    auth.audit(u, "connection_deleted", cid, {})
    return {"ok": True}


@app.post("/api/connectors/{cid}/test")
def connector_test(cid: str, u: dict = Depends(auth.current)):
    c = _con(cid, u)
    if c["config"].get("via_worker"):
        r = vpc.submit(c["org_id"] or u["org_id"], cid, "test", {})
        r = vpc.wait(r["id"], vpc.WAIT_S)
        if r["status"] == "succeeded":
            return r["result"]
        return {"ok": False, "detail": r.get("error") or "no VPC worker answered within 20 s (is one running?)"}
    try:
        return connectors.test(cid)
    except data.DataError as e:
        return {"ok": False, "detail": str(e)}


@app.get("/api/connectors/{cid}/browse")
def connector_browse(cid: str, prefix: str = "", u: dict = Depends(auth.current)):
    c = _con(cid, u)
    if c["config"].get("via_worker"):
        return _via_worker(c, "browse", {"prefix": prefix}, u)
    try:
        return {"items": connectors.browse(cid, prefix)}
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


def _via_worker(c: dict, kind: str, payload: dict, u: dict):
    """Run a connector operation on the organisation's VPC worker; answer when it is done within ~20 s, else
    return the pending task for the UI to poll."""
    t = vpc.submit(c["org_id"] or u["org_id"], c["id"], kind, payload)
    t = vpc.wait(t["id"], vpc.WAIT_S)
    if t["status"] == "failed":
        raise HTTPException(400, f"VPC worker: {t['error']}")
    if t["status"] != "succeeded":
        online = [w for w in vpc.workers(c["org_id"]) if w["online"]]
        return JSONResponse({"pending": True, "task": t["id"], "workers_online": len(online),
                             "detail": "waiting for your VPC worker" + ("" if online else " (none is online)")},
                            status_code=202)
    return t["result"]


@app.post("/api/connectors/{cid}/import")
def connector_import(cid: str, body: dict, u: dict = Depends(auth.current)):
    c = _con(cid, u)
    b = ConnImportIn(**{("as_" if k == "as" else k): v for k, v in body.items()})
    if c["config"].get("via_worker"):
        if not (b.key or b.query):
            _bad("give an object key or a query")
        return _via_worker(c, "import", {"options": b.model_dump(), "user": {"id": u["id"], "org_id": u["org_id"]}}, u)
    try:
        if b.key:
            raw, fname = connectors.fetch(cid, b.key)
        elif b.query:
            raw, fname = connectors.time_to_seconds(connectors.query(cid, b.query)), f"{c['name']}-query.csv"
        else:
            raise data.DataError("give an object key or a query")
    except (data.DataError, ET_ERRORS) as e:
        _bad(e)
    return _ingest_connector(c, b, raw, fname, u)
