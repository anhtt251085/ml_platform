# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform HTTP API and static frontend.

    uvicorn backend.app:app --port 8000

Every /api route except /api/health, /api/auth/login and the lab-agent routes needs a session (cookie or bearer).
Customer data (datasets, projects, jobs, board runs) is scoped to the caller's organisation.
"""

from __future__ import annotations

import json
import threading
import uuid
from contextlib import contextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, Response, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import numpy as np
from xml.etree.ElementTree import ParseError as ET_ERRORS

from . import (approvals, archlib, archspec, auth, baselines, boards, commercial, config, connectors, data, db,
               devboard, features, insight, mlperf, opgaps, physics, pipeline, recordings, sai_engine, store, vpc)

app = FastAPI(title=config.BRAND_NAME, version=config.PLATFORM_VERSION,       # schema and docs pages: opt-in
              **({} if config.API_DOCS else {"openapi_url": None, "docs_url": None, "redoc_url": None}))
FRONT = config.ROOT / "frontend"
_started = {"sim": None, "workers": []}
SINGLE_ORG = "org_customer"


@app.on_event("startup")
def _startup():
    from . import observability
    observability.configure_logging()
    observability.start_background()
    db.init()
    with db.exclusive("bootstrap"):          # several API processes / machines start at once: one creates the defaults
        auth.bootstrap()
        auth.backfill_machine_expiry()       # round 20: agent / VPC-worker tokens from before expiry get one from now
        from . import ssodomains
        ssodomains.backfill_legacy()         # round 20: SSO domains configured before DNS proof: a grace period
    if config.MODE == "single" and auth.org(SINGLE_ORG) is None:
        auth.create_org(config.SINGLE_ORG_NAME, "professional", SINGLE_ORG)
    if config.SIM_BOARDS and _started["sim"] is None:
        # emulated QEMU boards when the toolchains + QEMU exist (real firmware), else the simulated stand-in
        _started["sim"] = boards.EmulatedAgent() if boards.EmulatedAgent.usable() else boards.SimulatedAgent()
        _started["sim"].start()
    if config.INPROC_WORKERS and not _started["workers"]:
        _started["workers"] = pipeline.start_inprocess_workers(config.INPROC_WORKERS)


def _bad(e: Exception, code: int = 400):
    raise HTTPException(code, str(e))


def _own(u: dict, org_id: str | None, what: str = "resource"):
    if not auth.can_see(u, org_id):
        raise HTTPException(404, f"unknown {what}")


# ---- shared by several API domains --------------------------------------------------------------------------
def _busy(jobs: list[dict], what: str):
    """409 when a job that does the same thing is still queued or running (double clicks, second tabs)."""
    if jobs:
        j = jobs[0]
        raise HTTPException(409, f"{what} is already {j['status']} (job {j['id']}); wait for it or cancel it first")

_start_lock = threading.RLock()
_start_depth = threading.local()


@contextmanager
def _one_start():
    """Check-then-create of the one-at-a-time guards (`_busy`, one open board run per project) as one step. Two
    requests at once (a double click, two tabs, two API replicas) both passed the check before either had written
    its job or run, so both were created (found by tests/test_concurrency_stress.py). The check and the write run
    under a process lock (waiters hold no database connection) and db.exclusive (a file lock next to the SQLite
    database, a PostgreSQL advisory lock across machines; one extra connection per process at a time). Re-entrant
    within a thread. Keep slow work (compiles, uploads) outside the block."""
    depth = getattr(_start_depth, "n", 0)
    if depth:
        _start_depth.n = depth + 1
        try:
            yield
        finally:
            _start_depth.n = depth
        return
    with _start_lock, db.exclusive("job-start"):
        _start_depth.n = 1
        try:
            yield
        finally:
            _start_depth.n = 0


def _job(jid: str, u: dict, log_after: int = 0, metrics_after: int | None = None) -> dict:
    j = pipeline.get(jid, log_after, metrics_after)
    if not j:
        raise HTTPException(404, "unknown job")
    _own(u, j.get("org_id"), "job")
    if j.get("status") in ("succeeded", "failed", "cancelled"):   # files written by a worker on another machine
        from . import blobstore
        blobstore.ensure_job(jid, finished=True)
    return j

def _model_io(d: dict, pcfg: dict):
    """(input shape the model sees after the preprocessing window steps, task, number of outputs) of a dataset."""
    c, h, w = (int(v) for v in d["shape"])
    if pcfg["window_ops"]:
        c, w = len(pcfg["channels"] or range(c)), w // pcfg["decimate"]
    task = d.get("task", "classification")
    labels = d.get("labels") or []
    n_out = len(labels) if task == "classification" else 1 if task == "regression" else c * h * w
    return (c, h, w), task, n_out

SERVER_PATHS = ("model_path", "path")       # job params that hold server file paths (studio upload, staged ingest)


def _strip_paths(j: dict) -> dict:
    """A job as the API shows it: server-side paths are not the customer's business."""
    if isinstance(j.get("params"), dict):
        for k in SERVER_PATHS:
            j["params"].pop(k, None)
    return j


def _approval_call(fn, *a):
    try:
        return fn(*a)
    except approvals.ApprovalError as e:
        raise HTTPException(e.status, str(e)) from None
