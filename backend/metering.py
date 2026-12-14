# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Usage meter per organisation (docs/BILLING.md): an append-only table of usage events for what costs money,
recorded by the code that knows the truth, at most once per source event.

    meter                dim                       measured by / recorded at
    job_cpu_seconds      job kind (train, automl)  wall time of the run x SAI_PLATFORM_METER_JOB_THREADS, when the
                                                   attempt that writes the job's final status ends (jobqueue._run)
    sai_compiles         -                         SAI compile / front-end compile / multi-model bundle invocations
    sai_compile_seconds  -                         of that job (counted in sai_engine, seqfront, multimodel)
    board_minutes        physical | emulated       claim -> result of a board run (boards.complete)
    storage_gb_days      datasets | jobs | packages one daily snapshot of the organisation's bytes (storage_snapshot)

Idempotency: every event carries a source id and (meter, source_id) is unique, so a retried write, a second worker
or a second machine recording the same thing inserts nothing (INSERT ... ON CONFLICT DO NOTHING, SQLite and
PostgreSQL). Each event belongs to a billing period (calendar month, UTC); an event whose period an operator already
closed is booked into the next open period (detail.late) so a closed statement never changes.
"""

from __future__ import annotations

import calendar
import datetime as dt
import logging
import math
import os
import threading
import time

from . import config, db

log = logging.getLogger(__name__)

METERS = {
    "job_cpu_seconds": {"label": "Job CPU time", "unit": "CPU-seconds"},
    "sai_compiles": {"label": "SAI compiles", "unit": "compiles"},
    "sai_compile_seconds": {"label": "SAI compile time", "unit": "seconds"},
    "board_minutes": {"label": "Board-farm time", "unit": "minutes"},
    "storage_gb_days": {"label": "Storage", "unit": "GB-days"},
}
# CPU threads one job is billed for (the worker's torch / compile threads): CPU-seconds = wall seconds x this
JOB_THREADS = max(0.01, float(os.environ.get("SAI_PLATFORM_METER_JOB_THREADS", "1") or 1))
GB = 1e9


# ---- periods (UTC) -------------------------------------------------------------------------------------------------
def period_of(ts: float) -> str:
    return time.strftime("%Y-%m", time.gmtime(ts))


def day_of(ts: float) -> str:
    return time.strftime("%Y-%m-%d", time.gmtime(ts))


def check_period(period: str) -> str:
    try:
        d = dt.datetime.strptime(str(period), "%Y-%m")
    except ValueError:
        raise ValueError("period must be YYYY-MM") from None
    return d.strftime("%Y-%m")


def bounds(period: str) -> tuple[float, float]:
    """[start, end) of a billing period as UTC epoch seconds."""
    y, m = (int(x) for x in check_period(period).split("-"))
    start = calendar.timegm((y, m, 1, 0, 0, 0, 0, 0, 0))
    y2, m2 = (y + 1, 1) if m == 12 else (y, m + 1)
    return float(start), float(calendar.timegm((y2, m2, 1, 0, 0, 0, 0, 0, 0)))


def next_period(period: str) -> str:
    return period_of(bounds(period)[1])


def current_period(now: float | None = None) -> str:
    return period_of(time.time() if now is None else now)


def days(period: str) -> list[str]:
    start, end = bounds(period)
    return [day_of(t) for t in range(int(start), int(end), 86400)]


# ---- recording -----------------------------------------------------------------------------------------------------
def _open_period(c, org_id: str, period: str) -> str:
    for _ in range(24):                     # closed periods are booked forward, never rewritten
        if not c.execute("SELECT 1 FROM billing_periods WHERE org_id=? AND period=?", (org_id, period)).fetchone():
            return period
        period = next_period(period)
    return period


def record(org_id: str | None, meter: str, value: float, source_id: str, *, ts: float | None = None,
           dim: str | None = None, project_id: str | None = None, job_id: str | None = None,
           detail: dict | None = None) -> bool:
    """One usage event; False when this (meter, source_id) was recorded before (or nothing to record)."""
    if meter not in METERS:
        raise ValueError(f"unknown meter {meter}")
    try:
        value = float(value)
    except (TypeError, ValueError):
        return False
    if not org_id or not source_id or not math.isfinite(value) or value < 0:
        return False
    ts = time.time() if ts is None else float(ts)
    real = period_of(ts)
    with db.conn() as c:
        period = _open_period(c, org_id, real)
        if period != real:
            detail = {**(detail or {}), "late": True, "event_period": real}
        cur = c.execute("INSERT INTO usage_events (org_id, meter, dim, value, ts, day, period, source_id, project_id,"
                        " job_id, detail, created) VALUES (?,?,?,?,?,?,?,?,?,?,?,?)"
                        " ON CONFLICT (meter, source_id) DO NOTHING",
                        (org_id, meter, dim, value, ts, day_of(ts), period, str(source_id)[:200], project_id, job_id,
                         db.j(detail), db.now()))
        return cur.rowcount == 1


# ---- SAI compiles inside a job: counted per job, written once when the job ends ---------------------------------------
_COMPILES: dict = {}
_COMPILES_LOCK = threading.Lock()


def note_compile(seconds: float):
    """Called after every SAI compile-like invocation. Inside a job (opgaps.JOB set by the runner) it adds to that
    job's tally; compiles outside a job (API previews) are not metered."""
    from . import opgaps
    ctx = opgaps.JOB.get()
    if not ctx or not ctx[0]:
        return
    with _COMPILES_LOCK:
        n, s = _COMPILES.get(ctx[0], (0, 0.0))
        _COMPILES[ctx[0]] = (n + 1, s + max(0.0, float(seconds)))


def _job_project(c, project_id, params) -> str | None:
    if project_id:
        return project_id
    ref = (params or {}).get("job_id") if isinstance(params, dict) else None
    if ref:
        r = c.execute("SELECT project_id FROM jobs WHERE id=?", (ref,)).fetchone()
        return r[0] if r else None
    return None


def job_ended(jid: str, kind: str, wall_s: float, final: bool, ts: float | None = None):
    """The job runner's attempt ended. `final`: this attempt wrote the job's final status (succeeded, failed or
    cancelled). Only that attempt is billed: an attempt taken over by another worker, or lost with its worker, is
    not (the platform's fault, never the customer's). Never raises."""
    with _COMPILES_LOCK:
        comp = _COMPILES.pop(jid, None)
    if not final:
        return
    try:
        with db.conn() as c:
            r = db.row(c.execute("SELECT org_id, project_id, params, status, attempts FROM jobs WHERE id=?",
                                 (jid,)).fetchone())
            if not r or not r["org_id"]:
                return
            project = _job_project(c, r["project_id"], db.uj(r["params"], {}))
        detail = {"wall_s": round(wall_s, 3), "threads": JOB_THREADS, "status": r["status"], "attempt": r["attempts"]}
        record(r["org_id"], "job_cpu_seconds", wall_s * JOB_THREADS, f"job:{jid}", ts=ts, dim=kind,
               project_id=project, job_id=jid, detail=detail)
        if comp and comp[0]:
            record(r["org_id"], "sai_compiles", comp[0], f"job:{jid}", ts=ts, dim=kind, project_id=project, job_id=jid)
            record(r["org_id"], "sai_compile_seconds", comp[1], f"job:{jid}", ts=ts, dim=kind, project_id=project,
                   job_id=jid)
    except Exception:                       # noqa: BLE001 - metering never fails a job
        log.exception("metering: job %s not recorded", jid)


def board_kind_class(kind: str | None) -> str:
    """Billing class of a board: physical, or emulated (QEMU and simulated boards)."""
    return "physical" if kind == "physical" else "emulated"


def board_run_ended(run: dict, kind: str | None, ended: float | None = None):
    """A board run got its result: board time from the claim (hil_runs.started) to the result. Never raises."""
    try:
        if not run or not run.get("org_id"):
            return
        ended = time.time() if ended is None else ended
        start = run.get("started") or run.get("updated") or ended
        minutes = max(0.0, ended - float(start)) / 60.0
        with db.conn() as c:
            r = c.execute("SELECT project_id, params FROM jobs WHERE id=?", (run.get("job_id"),)).fetchone()
            project = _job_project(c, r[0], db.uj(r[1], {})) if r else None
        record(run["org_id"], "board_minutes", minutes, f"run:{run['id']}", ts=ended, dim=board_kind_class(kind),
               project_id=project, job_id=run.get("job_id"),
               detail={"board": run.get("board_id"), "board_kind": kind, "target": run.get("target")})
    except Exception:                       # noqa: BLE001
        log.exception("metering: board run %s not recorded", (run or {}).get("id"))


# ---- storage: one snapshot per organisation and UTC day -------------------------------------------------------------
def _local_sizes(tops) -> dict:
    """(top, folder) -> [bytes, zip bytes] from the local data directory."""
    from . import blobstore
    out = {}
    for top in tops:
        root = config.DATA_DIR / top
        if not root.is_dir():
            continue
        for d in root.iterdir():
            if not d.is_dir():
                continue
            tot = z = 0
            for f in d.rglob("*"):
                try:
                    if f.is_file() and f.name != blobstore.SYNCED:
                        n = f.stat().st_size
                        tot += n
                        z += n if f.suffix == ".zip" else 0
                except OSError:
                    continue
            out[(top, d.name)] = [tot, z]
    return out


def folder_sizes() -> dict:
    """Sizes of every dataset, job and AutoML folder: from object storage when it is configured (the authoritative
    copy; a machine's data directory is only a cache), else from the local data directory."""
    from . import blobstore
    tops = ("datasets", "jobs", "automl")
    return blobstore.folder_sizes(tops) if blobstore.enabled() else _local_sizes(tops)


def org_storage() -> dict:
    """org_id -> {datasets, jobs, packages} bytes now."""
    sizes = folder_sizes()
    with db.conn() as c:
        ds = {r[0]: r[1] for r in c.execute("SELECT id, org_id FROM datasets WHERE org_id IS NOT NULL")}
        jobs = {r[0]: r[1] for r in c.execute("SELECT id, org_id FROM jobs WHERE org_id IS NOT NULL")}
    out: dict = {}
    for (top, name), (tot, z) in sizes.items():
        org = ds.get(name) if top == "datasets" else jobs.get(name)
        if not org:
            continue
        o = out.setdefault(org, {"datasets": 0, "jobs": 0, "packages": 0})
        if top == "datasets":
            o["datasets"] += tot
        else:
            o["packages"] += z
            o["jobs"] += tot - z
    return out


def storage_snapshot(now: float | None = None) -> dict:
    """Record today's (UTC) storage of every organisation: value = GB held, i.e. GB-days for one day. The first
    snapshot of a day wins (source id storage:<org>:<day>:<category>); later ones that day insert nothing."""
    now = time.time() if now is None else now
    day = day_of(now)
    n = 0
    for org, cats in org_storage().items():
        for cat, b in cats.items():
            if b > 0 and record(org, "storage_gb_days", b / GB, f"storage:{org}:{day}:{cat}", ts=now, dim=cat,
                                detail={"bytes": b, "day": day}):
                n += 1
    db.set_setting("metering_storage_last", {"day": day, "at": now, "events": n})
    return {"day": day, "events": n}


def daily(now: float | None = None):
    """From the worker loop: the storage snapshot once per UTC day (one process at a time; the unique source ids keep
    it correct even when two machines both run it)."""
    now = time.time() if now is None else now
    if (db.get_setting("metering_storage_last") or {}).get("day") == day_of(now):
        return None
    with db.exclusive("metering-daily"):
        if (db.get_setting("metering_storage_last") or {}).get("day") == day_of(now):
            return None
        return storage_snapshot(now)


# ---- reading -------------------------------------------------------------------------------------------------------
def totals(org_id: str, period: str) -> dict:
    """meter -> {value, events, by_dim}."""
    out = {m: {"value": 0.0, "events": 0, "by_dim": {}} for m in METERS}
    with db.conn() as c:
        for r in c.execute("SELECT meter, dim, SUM(value), COUNT(*) FROM usage_events WHERE org_id=? AND period=?"
                           " GROUP BY meter, dim", (org_id, period)):
            m = out.setdefault(r[0], {"value": 0.0, "events": 0, "by_dim": {}})
            m["value"] += r[2] or 0.0
            m["events"] += r[3]
            m["by_dim"][r[1] or ""] = m["by_dim"].get(r[1] or "", 0.0) + (r[2] or 0.0)
    return out


def totals_many(org_ids, period: str) -> dict:
    """org_id -> totals(org_id, period) for many organisations in one query (round 22: the platform-admin usage page
    asked once per organisation, twice with the quota state)."""
    ids = list(dict.fromkeys(org_ids))
    out = {o: {m: {"value": 0.0, "events": 0, "by_dim": {}} for m in METERS} for o in ids}
    with db.conn() as c:
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            for r in c.execute("SELECT org_id, meter, dim, SUM(value), COUNT(*) FROM usage_events WHERE period=? AND"
                               f" org_id IN ({','.join('?' * len(chunk))}) GROUP BY org_id, meter, dim",
                               (period, *chunk)):
                m = out[r[0]].setdefault(r[1], {"value": 0.0, "events": 0, "by_dim": {}})
                m["value"] += r[3] or 0.0
                m["events"] += r[4]
                m["by_dim"][r[2] or ""] = m["by_dim"].get(r[2] or "", 0.0) + (r[3] or 0.0)
    return out


def used(org_id: str, period: str, meter: str, dim: str | None = None) -> float:
    q, args = "SELECT COALESCE(SUM(value), 0) FROM usage_events WHERE org_id=? AND period=? AND meter=?", \
        [org_id, period, meter]
    if dim:
        q += " AND dim=?"
        args.append(dim)
    with db.conn() as c:
        return float(c.execute(q, args).fetchone()[0] or 0.0)


def daily_series(org_id: str, period: str) -> list[dict]:
    """One row per day of the period: {day, meter: value}. Late events (booked from a closed period) count on the
    period's first day."""
    ds = days(period)
    rows = {d: {"day": d, **{m: 0.0 for m in METERS}} for d in ds}
    with db.conn() as c:
        for r in c.execute("SELECT day, meter, SUM(value) FROM usage_events WHERE org_id=? AND period=?"
                           " GROUP BY day, meter", (org_id, period)):
            d = r[0] if r[0] in rows else ds[0]
            rows[d][r[1]] = rows[d].get(r[1], 0.0) + (r[2] or 0.0)
    return [rows[d] for d in ds]


def by_project(org_id: str, period: str) -> list[dict]:
    out: dict = {}
    with db.conn() as c:
        for r in c.execute("SELECT project_id, meter, SUM(value) FROM usage_events WHERE org_id=? AND period=?"
                           " GROUP BY project_id, meter", (org_id, period)):
            p = out.setdefault(r[0], {"project_id": r[0], "name": None, "meters": {}})
            p["meters"][r[1]] = r[2] or 0.0
        ids = [pid for pid in out if pid]
        names: dict = {}
        for i in range(0, len(ids), 500):      # one query per 500 projects, not one per project (round 22)
            chunk = ids[i:i + 500]
            names.update((r[0], r[1]) for r in c.execute(
                f"SELECT id, name FROM projects WHERE id IN ({','.join('?' * len(chunk))})", chunk))
        for p in out.values():
            p["name"] = names.get(p["project_id"]) if p["project_id"] else \
                "Not tied to a project (storage, studies, checks)"
    return sorted(out.values(), key=lambda p: -p["meters"].get("job_cpu_seconds", 0.0))


def events(org_id: str, period: str, limit: int = 10000) -> list[dict]:
    with db.conn() as c:
        rows = [db.row(r) for r in c.execute("SELECT * FROM usage_events WHERE org_id=? AND period=? ORDER BY ts, id"
                                             " LIMIT ?", (org_id, period, limit))]
    for r in rows:
        r["detail"] = db.uj(r["detail"])
    return rows
