# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""The job queue: jobs, stages and logs in the database, claimed by workers (in-process threads or
backend/worker.py), with heartbeats, cancellation, pausing for maintenance and after-job hooks. Split out of
pipeline.py (no behaviour change); the job runners stay there and pipeline re-exports these names."""

from __future__ import annotations

import json
import logging
import math
import uuid
import os
import socket
import threading
import time

import numpy as np

from . import config, db, observability

log = logging.getLogger(__name__)


STAGES = {
    "train": [("data", "Validate data"), ("preprocess", "Preprocess & normalize"), ("train", "Train model sizes"), ("quantize", "INT8 quantization"),
              ("plan", "SAI plan search"), ("select", "Select model + plan"), ("compile", "Compile + verify"),
              ("exact", "Bit-exact accuracy"), ("package", "Package"),
              ("device", "Firmware on the emulated MCU (test split)")],
    "fitcheck": [("build", "Build graph"), ("quantize", "INT8 export"), ("plan", "SAI plan search")],
    "analyze": [("inspect", "Inspect model"), ("plan", "SAI plan search")],
    "rebuild": [("compile", "Recompile"), ("compare", "Compare with the original build")],
    "basetrain": [("data", "Prepare data"), ("train", "Train base weights"), ("save", "Store in the pool")],
    "ingest": [("ingest", "Parse and validate"), ("store", "Store dataset")],
    "archverify": [("verify", "SAI check per architecture and board")],
    "multimodel": [("collect", "Collect models"), ("compile", "SAI multi-model build"), ("package", "Package")],
    "recommend": [("profile", "Profile the data"), ("generate", "Generate candidates"), ("cost", "SAI cost per board"),
                  ("pick", "Recommend")],
    "regression": [("plans", "Pool x boards plan check"), ("hil", "Emulated HIL smoke"), ("compare", "Compare with last run")],
    "benchmark": [("build", "Build corpus graphs"), ("plan", "SAI on every board"), ("compare", "Compare with last run")],
    "devboard": [("prepare", "Prepare inputs"), ("run", "Run on the virtual board")],
    "boardprep": [("compile", "Build the package for the board's target")],
    "automl": [("data", "Data checks and split plan"), ("search", "Search + shortlist (AutoML engine)"),
               ("profile", "SAI deployment profile")],
    "calibration": [("prepare", "Build the reference programs"), ("run", "Run them on the board"),
                    ("fit", "Fit cycles per MAC / per front-end op")],
}
KINDS = tuple(STAGES)
STALE_RUNNING_S = 30 * 60          # no heartbeat for this long = the worker is gone
HEARTBEAT_S = 60                   # a running job's worker refreshes jobs.updated this often (see _Heartbeat)
MAX_ATTEMPTS = 2                   # a job whose worker died this many times fails ("worker lost twice"): no crash loop


def _env_num(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, "") or default)
    except ValueError:
        return float(default)


# Round 22 bounds (environment, read when used so an operator or a test can change them):
#   SAI_PLATFORM_JOB_MAX_S          wall-clock limit of one job attempt (default 12 h); past it the job fails with
#                                   a clear reason at its next cancellation check, and the heartbeat ends it for good
#                                   JOB_GRACE_S later even if the runner never checks again
#   SAI_PLATFORM_ORG_MAX_RUNNING    running jobs per organisation (default 4; 0 = no cap); the queue also hands a
#                                   free worker to the organisation with the fewest running jobs first
#   SAI_PLATFORM_ORG_MAX_QUEUED     queued jobs per organisation (default 500; 0 = no cap): create() refuses more (429)
JOB_GRACE_S = 300


def job_max_s() -> float:
    return _env_num("SAI_PLATFORM_JOB_MAX_S", 12 * 3600)


def org_max_running() -> int:
    return int(_env_num("SAI_PLATFORM_ORG_MAX_RUNNING", 4))


def org_max_queued() -> int:
    return int(_env_num("SAI_PLATFORM_ORG_MAX_QUEUED", 500))


try:                                        # an API route that enqueues answers 429 without its own handler
    from fastapi import HTTPException as _HTTPError
except Exception:                           # noqa: BLE001 - worker-only installs
    class _HTTPError(Exception):            # type: ignore[no-redef]
        def __init__(self, status_code: int, detail: str):
            super().__init__(detail)
            self.status_code, self.detail = status_code, detail


class QueueFull(_HTTPError):
    """Too many queued jobs for one organisation."""

    def __init__(self, detail: str):
        super().__init__(429, detail)

    def __str__(self):
        return str(self.detail)


class JobTimeout(Exception):
    pass


_JOB_ID = __import__("re").compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


def _finite(o):
    """NaN/inf -> None, recursively, so results are valid JSON (the API refuses NaN)."""
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _finite(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_finite(v) for v in o]
    if isinstance(o, np.generic):
        return _finite(o.item())
    return o
GOALS = ("balanced", "fastest", "min-ram", "min-flash", "accuracy")


# ------------------------------------------------------------------------------------------------------------------
class Ctx:
    def __init__(self, job_id: str, kind: str, worker: str | None = None):
        if not isinstance(job_id, str) or not _JOB_ID.fullmatch(job_id):
            raise ValueError("bad job id")         # the id names the job's directory: no traversal through it
        self.id, self.kind, self.worker = job_id, kind, worker
        self.dir = config.DATA_DIR / "jobs" / job_id
        self.started = time.time()
        self.max_s = job_max_s()
        self.timed_out = False
        self.dir.mkdir(parents=True, exist_ok=True)
        self.stages = [{"key": k, "title": t, "status": "pending"} for k, t in STAGES[kind]]
        with db.conn() as c:            # a requeued job continues its log numbering
            self.seq = c.execute("SELECT COALESCE(MAX(seq), 0) FROM job_logs WHERE job_id=?", (job_id,)).fetchone()[0]
            self.mseq = c.execute("SELECT COALESCE(MAX(seq), 0) FROM job_metrics WHERE job_id=?", (job_id,)).fetchone()[0]
        self._beat = 0.0

    def metric(self, series: str, data: dict):
        """One point of a live training curve (series e.g. "train:tiny", "qat:tiny")."""
        self.mseq += 1
        with db.conn() as c:
            c.execute("INSERT INTO job_metrics VALUES (?,?,?,?,?)", (self.id, self.mseq, db.now(), series, db.j(data)))

    def log(self, line: str):
        self.seq += 1
        now = db.now()
        line = _scrub(line, limit=20000)            # customers read the log: no server paths in it
        for attempt in range(2):
            try:
                with db.conn() as c:
                    c.execute("INSERT INTO job_logs VALUES (?,?,?,?)", (self.id, self.seq, now, str(line)))
                    if now - self._beat > 30:       # heartbeat: a job that logs is alive (see requeue_stale)
                        c.execute("UPDATE jobs SET updated=? WHERE id=?", (now, self.id))
                        self._beat = now
                return
            except db.IntegrityError:               # (job_id, seq) is unique (migration 13), SQLite or PostgreSQL
                if attempt:
                    raise
                with db.conn() as c:                # another writer took this seq: continue after its lines
                    self.seq = c.execute("SELECT COALESCE(MAX(seq), 0) FROM job_logs WHERE job_id=?",
                                         (self.id,)).fetchone()[0] + 1

    def _owned(self) -> tuple[str, tuple]:
        """WHERE clause of the final status writes: only while this worker still owns the running job (a job
        requeued and taken over by another worker is never overwritten by the first one)."""
        if self.worker:
            return " AND status='running' AND worker=?", (self.worker,)
        return " AND status='running'", ()

    def finish(self, **fields) -> bool:
        """Final status write, conditional on ownership; False when the job was taken over elsewhere."""
        cond, args = self._owned()
        sets = ", ".join(f"{k}=?" for k in fields) + ", updated=?"
        with db.conn() as c:
            cur = c.execute(f"UPDATE jobs SET {sets} WHERE id=?{cond}", (*fields.values(), db.now(), self.id, *args))
            return cur.rowcount == 1

    def _save(self, **fields):
        sets = ", ".join(f"{k}=?" for k in fields) + ", updated=?"
        with db.conn() as c:
            c.execute(f"UPDATE jobs SET {sets} WHERE id=?", (*fields.values(), db.now(), self.id))

    def stage(self, key: str, status: str = "running", note: str | None = None):
        if status == "running" and self.cancelled():
            raise InterruptedError("cancelled")
        for i, s in enumerate(self.stages):
            if s["key"] == key:
                s["status"] = status
                s["started" if status == "running" else "finished"] = db.now()
                if note:
                    s["note"] = note
                done = sum(1 for x in self.stages if x["status"] in ("done", "skipped"))
                self._save(stage=key, stages=db.j(self.stages), progress=done / len(self.stages))
                if status == "running":
                    self.log(f"== {s['title']}")
                    rid, self.request_id = getattr(self, "request_id", None), None
                    if rid:                 # once, under the first stage heading: the request that created the job
                        self.log(f"request id {rid}")
                return

    def progress_within(self, key: str, frac: float):
        idx = [s["key"] for s in self.stages].index(key)
        self._save(progress=(idx + max(0.0, min(frac, 1.0))) / len(self.stages))

    def over_time(self) -> bool:
        return self.max_s > 0 and time.time() - self.started > self.max_s

    def cancelled(self) -> bool:
        """True when the user cancelled the job, or when the attempt ran past its wall-clock limit (timed_out is
        then set and the job ends as failed, not as cancelled)."""
        if self.over_time():
            self.timed_out = True
            return True
        with db.conn() as c:
            r = c.execute("SELECT cancel_requested FROM jobs WHERE id=?", (self.id,)).fetchone()
        return bool(r and r[0])

    def result(self, res: dict):
        self._save(result=json.dumps(_finite(res), default=str, allow_nan=False))


def create(kind: str, params: dict, project_id: str | None = None, org_id: str | None = None,
           user_id: str | None = None, priority: int = 0, jid: str | None = None) -> dict:
    """Enqueue a job. A worker (in-process thread or `python -m backend.worker`) claims and runs it. `jid`: an id
    chosen by the caller (a record that names its job is written first)."""
    if kind not in KINDS:
        raise ValueError(f"unknown job kind {kind}")
    jid = jid or "job_" + uuid.uuid4().hex[:10]
    if not isinstance(jid, str) or not _JOB_ID.fullmatch(jid):
        raise ValueError("job id: letters, digits, _ and -, at most 64 characters")
    cap = org_max_queued()
    if org_id and cap > 0:
        with db.conn() as c:
            n = c.execute("SELECT COUNT(*) FROM jobs WHERE org_id=? AND status='queued'", (org_id,)).fetchone()[0]
        if n >= cap:
            raise QueueFull(f"your organisation already has {n} jobs waiting in the queue (limit {cap}); wait for "
                            "some to finish or cancel them")
    stages = [{"key": k, "title": t, "status": "pending"} for k, t in STAGES[kind]]
    with db.conn() as c:
        c.execute("INSERT INTO jobs (id, kind, project_id, status, stage, progress, stages, result, error, params,"
                  " created, updated, org_id, user_id, priority, attempts, cancel_requested, request_id)"
                  " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0,0,?)",
                  (jid, kind, project_id, "queued", None, 0.0, db.j(stages), None, None, db.j(params), db.now(),
                   db.now(), org_id, user_id, priority, observability.REQUEST_ID.get()))
    log.info("job queued kind=%s", kind, extra={"job_id": jid, "kind": kind})
    _WAKE.set()
    return get(jid)


ACTIVE = ("queued", "running")


def active_jobs(kinds, match=lambda params: True, org_id: str | None = None) -> list[dict]:
    """Queued or running jobs of these kinds whose params satisfy `match` (oldest first)."""
    kinds = [kinds] if isinstance(kinds, str) else list(kinds)
    q = ("SELECT id, kind, status, params, org_id FROM jobs WHERE status IN ('queued', 'running') AND kind IN ("
         + ",".join("?" * len(kinds)) + ")" + (" AND org_id=?" if org_id else "") + " ORDER BY created")
    with db.conn() as c:
        rows = [db.row(r) for r in c.execute(q, (*kinds, *([org_id] if org_id else [])))]
    out = []
    for r in rows:
        r["params"] = db.uj(r["params"], {})
        if match(r["params"]):
            out.append(r)
    return out


def get(jid: str, log_after: int = 0, metrics_after: int | None = None) -> dict | None:
    with db.conn() as c:
        r = db.row(c.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone())
        if not r:
            return None
        logs = [dict(x) for x in c.execute("SELECT seq, ts, line FROM job_logs WHERE job_id=? AND seq>? ORDER BY seq",
                                           (jid, log_after))]
        if metrics_after is not None:
            r["metrics"] = [{"seq": m["seq"], "ts": m["ts"], "series": m["series"], **db.uj(m["data"], {})}
                            for m in c.execute("SELECT seq, ts, series, data FROM job_metrics WHERE job_id=? AND seq>?"
                                               " ORDER BY seq", (jid, metrics_after))]
    for k in ("stages", "result", "params"):
        r[k] = db.uj(r[k])
    r["logs"] = logs
    return r


def log_text(jid: str) -> str:
    with db.conn() as c:
        rows = c.execute("SELECT ts, line FROM job_logs WHERE job_id=? ORDER BY seq", (jid,)).fetchall()
    import datetime as _dt
    return "".join(f"{_dt.datetime.fromtimestamp(t, _dt.timezone.utc).strftime('%Y-%m-%d %H:%M:%S')}Z  {line}\n"
                   for t, line in rows)


LIST_MAX = 200          # rows per /api/jobs page


def list_jobs(kind: str | None = None, limit: int = 50, org_id: str | None = None, before: float | None = None,
              status: str | None = None, before_id: str | None = None) -> list[dict]:
    """Newest first, at most LIST_MAX rows. Paging: `before` = the previous page's last `created` (plus its `id` as
    `before_id`, so rows sharing that timestamp are neither skipped nor repeated)."""
    limit = max(1, min(int(limit), LIST_MAX))
    where, args = [], []
    if kind:
        where.append("kind=?"); args.append(kind)
    if org_id:
        where.append("org_id=?"); args.append(org_id)
    if status:
        where.append("status=?"); args.append(status)
    if before is not None and before_id:
        where.append("(created<? OR (created=? AND id<?))"); args += [float(before), float(before), before_id]
    elif before is not None:
        where.append("created<?"); args.append(float(before))
    q = ("SELECT id, kind, project_id, status, stage, progress, error, created, updated, params, org_id, worker,"
         " (SELECT line FROM job_logs l WHERE l.job_id=jobs.id ORDER BY seq DESC LIMIT 1) AS last_log,"
         " (SELECT COUNT(*) FROM job_logs l WHERE l.job_id=jobs.id AND (line LIKE '%warning%' OR line LIKE '%error%'))"
         " AS warnings FROM jobs" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY created DESC, id DESC"
         " LIMIT ?")
    with db.conn() as c:
        rows = [db.row(r) for r in c.execute(q, (*args, limit))]
    for r in rows:
        r["params"] = db.uj(r["params"], {})
    return rows


def cancel(jid: str):
    with db.conn() as c:
        c.execute("UPDATE jobs SET cancel_requested=1 WHERE id=?", (jid,))
        c.execute("UPDATE jobs SET status='cancelled', error='cancelled before start' WHERE id=? AND status='queued'",
                  (jid,))


def queue_stats() -> dict:
    with db.conn() as c:
        rows = c.execute("SELECT status, COUNT(*) FROM jobs GROUP BY status").fetchall()
        workers = [r[0] for r in c.execute("SELECT DISTINCT worker FROM jobs WHERE status='running'")]
    return {"by_status": {r[0]: r[1] for r in rows}, "busy_workers": workers, "paused": paused()}


# ---- workers -----------------------------------------------------------------------------------------------------
_WAKE = threading.Event()
_PAUSED = threading.Event()        # drain for maintenance: running jobs finish, nothing new starts in this process


def pause_workers(paused: bool):
    """Shared by every worker process (stored in the database)."""
    db.set_setting("queue_paused", bool(paused))
    (_PAUSED.set if paused else _PAUSED.clear)()


def paused() -> bool:
    return bool(db.get_setting("queue_paused", False)) or _PAUSED.is_set()


def claim(worker: str, kinds: list[str] | None = None) -> dict | None:
    """Atomically take the next queued job. Safe across processes: the UPDATE only succeeds for the worker that
    still sees the row queued.

    Order: priority, then the organisation with the fewest running jobs (one tenant's hundred queued jobs never
    starve another tenant: each free worker goes to the least-served organisation first), then age. An
    organisation at its running cap (org_max_running) waits; jobs without an organisation (platform jobs) are not
    capped. A job whose cancel was requested while it waited is cancelled here, never started."""
    kinds = kinds or list(KINDS)
    marks = ",".join("?" * len(kinds))
    cap = org_max_running()
    won = _claim_pg(worker, kinds, cap) if db.postgres() else _claim_sqlite(worker, kinds, marks, cap)
    if not won:
        return None
    job = get(won)                            # read after the commit
    if job:
        observability.job_claimed(job["kind"], (job.get("updated") or 0) - (job.get("created") or 0))
    return job


# PostgreSQL (round 22 load test: 32 workers lost 3,145 races with the select-then-update claim of the SQLite path):
# ONE statement. `cand` orders the queue as on SQLite (priority, the organisation with the fewest running jobs, age;
# over the 500 oldest queued jobs of organisations below their running cap) as a plain read, run once; the update
# then takes the first candidate nobody else holds (FOR UPDATE SKIP LOCKED: concurrent workers skip each other's
# rows instead of waiting on or losing to them). The locking scan itself is a primary-key lookup on purpose: a row
# another worker just claimed is re-checked by PostgreSQL (EvalPlanQual) with the locking query's plan, which made a
# sort / join inside it ~50x slower under contention. A queued job whose cancel was requested is taken first and
# ends cancelled in the same statement (never started). $CAP: the cap, or NULL for none.
_PG_CLAIM = """
WITH run AS (SELECT org_id, COUNT(*) AS n FROM jobs WHERE status='running' AND org_id IS NOT NULL GROUP BY org_id),
win AS (SELECT id, org_id, priority, created, cancel_requested FROM jobs WHERE status='queued' AND kind IN ($KINDS)
        AND (cancel_requested=1 OR org_id IS NULL OR $CAP IS NULL
             OR org_id NOT IN (SELECT org_id FROM run WHERE n >= $CAP))
        ORDER BY priority DESC, created LIMIT 500),
cand AS MATERIALIZED (
  SELECT ARRAY(SELECT win.id FROM win LEFT JOIN run ON run.org_id = win.org_id
               ORDER BY win.cancel_requested DESC, win.priority DESC,
                        CASE WHEN win.org_id IS NULL THEN 0 ELSE COALESCE(run.n, 0) END, win.created
               LIMIT 32) AS ids)
UPDATE jobs SET
  status = CASE WHEN cancel_requested=1 THEN 'cancelled' ELSE 'running' END,
  error = CASE WHEN cancel_requested=1 THEN 'cancelled before start' ELSE error END,
  worker = CASE WHEN cancel_requested=1 THEN worker ELSE ? END,
  attempts = CASE WHEN cancel_requested=1 THEN attempts ELSE attempts + 1 END,
  updated = ?
WHERE status='queued' AND id = (
  SELECT id FROM jobs WHERE id = ANY(CAST((SELECT ids FROM cand) AS text[])) AND status='queued'
  ORDER BY array_position((SELECT ids FROM cand), id) LIMIT 1 FOR UPDATE SKIP LOCKED)
RETURNING id, org_id, status"""


def _claim_pg(worker: str, kinds: list[str], cap: int) -> str | None:
    sql = _PG_CLAIM.replace("$KINDS", ",".join("?" * len(kinds))).replace("$CAP", "CAST(? AS BIGINT)")
    capv = cap if cap > 0 else None
    misses = 0
    with db.conn() as c:
        for _ in range(20):
            r = c.execute(sql, (*kinds, capv, capv, worker, db.now())).fetchone()
            if not r:
                # nothing claimable, or each of the first candidates was taken by other workers meanwhile: look once
                # more (bounded: queued jobs of organisations at their cap must not keep an idle worker spinning)
                misses += 1
                if misses > 1 or not c.execute("SELECT 1 FROM jobs WHERE status='queued' AND kind IN ("
                                                + ",".join("?" * len(kinds)) + ") LIMIT 1", kinds).fetchone():
                    return None
                c.commit()
                continue
            jid, org, status = r[0], r[1], r[2]
            if status == "cancelled":
                c.commit()
                continue
            if org is None or capv is None:
                return jid
            # The cap is exact across workers: claims of one organisation serialise on an advisory lock held until
            # commit, and the count (a new statement: it sees every claim committed before the lock was granted)
            # includes this one. Over the cap (a concurrent claim took the last slot): undo and look again.
            c.execute("SELECT pg_advisory_xact_lock(?, hashtext(?))", (461782, org))
            n = c.execute("SELECT COUNT(*) FROM jobs WHERE org_id=? AND status='running'", (org,)).fetchone()[0]
            if n <= capv:
                return jid
            c.rollback()
    return None


def _claim_sqlite(worker: str, kinds: list[str], marks: str, cap: int) -> str | None:
    won = None
    with db.conn() as c:
        running = {r[0]: r[1] for r in c.execute("SELECT org_id, COUNT(*) FROM jobs WHERE status='running'"
                                                 " GROUP BY org_id").fetchall()}
        rows = c.execute(f"SELECT id, org_id, priority, created, cancel_requested FROM jobs WHERE status='queued'"
                         f" AND kind IN ({marks}) ORDER BY priority DESC, created LIMIT 500", kinds).fetchall()
        cands = []
        for jid, org, prio, created, cancel_req in rows:
            if cancel_req:
                c.execute("UPDATE jobs SET status='cancelled', error='cancelled before start', updated=? WHERE id=?"
                          " AND status='queued'", (db.now(), jid))
                continue
            n = running.get(org, 0) if org else 0
            if org and cap > 0 and n >= cap:
                continue
            cands.append((-(prio or 0), n, created or 0, jid, org))
        cands.sort()
        for _, _, _, jid, org in cands[:5]:
            if org and cap > 0:             # the cap again inside the UPDATE: another worker may have claimed since
                cur = c.execute("UPDATE jobs SET status='running', worker=?, attempts=attempts+1, updated=?"
                                " WHERE id=? AND status='queued' AND (SELECT COUNT(*) FROM jobs r WHERE"
                                " r.org_id=? AND r.status='running') < ?", (worker, db.now(), jid, org, cap))
            else:
                cur = c.execute("UPDATE jobs SET status='running', worker=?, attempts=attempts+1, updated=?"
                                " WHERE id=? AND status='queued'", (worker, db.now(), jid))
            if cur.rowcount == 1:
                won = jid
                break
    return won


class _Heartbeat(threading.Thread):
    """Refreshes jobs.updated every HEARTBEAT_S while the job runs (a long compile or device run logs nothing for
    a long time; without this, requeue_stale would hand a live job to a second worker)."""

    def __init__(self, ctx: Ctx):
        super().__init__(daemon=True, name=f"heartbeat-{ctx.id}")
        self.ctx, self.stop = ctx, threading.Event()

    def beat(self) -> bool:
        cond, args = self.ctx._owned()
        with db.conn() as c:
            return c.execute(f"UPDATE jobs SET updated=? WHERE id=?{cond}", (db.now(), self.ctx.id, *args)).rowcount == 1

    def run(self):
        while not self.stop.wait(HEARTBEAT_S):
            try:
                ctx = self.ctx
                if ctx.max_s > 0 and time.time() - ctx.started > ctx.max_s + JOB_GRACE_S:
                    # the runner never reached a cancellation check after its time ran out (a stuck step): end the
                    # job here so it has a terminal state and stop keeping it alive
                    if ctx.finish(status="failed", error=_timeout_reason(ctx.max_s)):
                        ctx.log("ERROR " + _timeout_reason(ctx.max_s))
                        log.warning("job %s ended by its heartbeat: time limit", ctx.id)
                    return
                if not self.beat():             # finished, cancelled or taken over: nothing left to keep alive
                    return
            except Exception:                   # noqa: BLE001 - a locked database: try again next beat
                log.exception("job heartbeat failed")


def _timeout_reason(max_s: float) -> str:
    return f"JobTimeout: the job ran longer than its time limit ({int(max_s)} s) and was stopped"


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except (PermissionError, OSError):
        return True
    return True


def requeue_own_host(host: str | None = None) -> list[str]:
    """At worker start: jobs left 'running' by a previous worker process on this host (it crashed or was
    restarted) go back to the queue now instead of after STALE_RUNNING_S. A worker of this process has not claimed
    anything yet, so jobs carrying this pid are from an earlier process (containers reuse pids); other pids count
    only when that process is gone. Jobs already lost twice fail."""
    host = host or socket.gethostname()
    me = os.getpid()
    out = []
    with db.conn() as c:
        rows = c.execute("SELECT id, worker, attempts FROM jobs WHERE status='running' AND worker LIKE ?",
                         (host + ":%",)).fetchall()
        for jid, worker, attempts in rows:
            parts = str(worker).split(":")
            try:
                pid = int(parts[1])
            except (IndexError, ValueError):
                continue
            if pid != me and _pid_alive(pid):
                continue
            if _lost_cancelled(c, jid, worker):
                out.append(jid)
                continue
            if (attempts or 0) < MAX_ATTEMPTS:
                cur = c.execute("UPDATE jobs SET status='queued', worker=NULL WHERE id=? AND status='running'"
                                " AND worker=?", (jid, worker))
            else:
                cur = c.execute("UPDATE jobs SET status='failed', error='worker lost twice', updated=? WHERE id=?"
                                " AND status='running' AND worker=?", (db.now(), jid, worker))
            if cur.rowcount == 1:
                out.append(jid)
    if out:
        _WAKE.set()
    return out


def _lost_cancelled(c, jid: str, worker) -> bool:
    """A lost job whose cancel was requested ends cancelled (it is never handed to another worker)."""
    return c.execute("UPDATE jobs SET status='cancelled', error='cancelled by user', updated=? WHERE id=? AND"
                     " status='running' AND worker=? AND cancel_requested=1", (db.now(), jid, worker)).rowcount == 1


def requeue_stale():
    """Jobs left 'running' by a dead worker (no update for STALE_RUNNING_S) go back to the queue once; a job lost
    MAX_ATTEMPTS times fails (a job that kills its worker every time does not loop forever); a lost job whose
    cancel was requested ends cancelled."""
    cut = db.now() - STALE_RUNNING_S
    with db.conn() as c:
        c.execute("UPDATE jobs SET status='cancelled', error='cancelled by user', updated=? WHERE status='running'"
                  " AND updated<? AND cancel_requested=1", (db.now(), cut))
        c.execute("UPDATE jobs SET status='queued', worker=NULL WHERE status='running' AND updated<? AND attempts<?",
                  (cut, MAX_ATTEMPTS))
        c.execute("UPDATE jobs SET status='failed', error='worker lost twice', updated=? WHERE status='running'"
                  " AND updated<?", (db.now(), cut))


# ---- worker heartbeats: one `workers` row per worker thread, refreshed by its process every WORKER_BEAT_S ----------
WORKER_BEAT_S = 30
_WORKERS: dict = {}                # name -> {"kinds", "thread", "job", "loop", "started"}
_WORKERS_LOCK = threading.Lock()
_BEATER: dict = {"thread": None, "pid": None}


def _register_worker(name: str, kinds: list[str] | None):
    with _WORKERS_LOCK:
        _WORKERS[name] = {"kinds": kinds, "thread": threading.current_thread(), "job": None, "loop": time.time(),
                          "started": time.time()}
        if _BEATER["thread"] is None or _BEATER["pid"] != os.getpid() or not _BEATER["thread"].is_alive():
            t = threading.Thread(target=_beat_forever, daemon=True, name="worker-heartbeat")
            _BEATER.update(thread=t, pid=os.getpid())
            t.start()
    beat_workers()


def workers_alive() -> bool:
    """Every registered worker thread of this process is alive and its loop ran recently (or it is in a job)."""
    with _WORKERS_LOCK:
        ws = list(_WORKERS.values())
    now = time.time()
    return bool(ws) and all(w["thread"].is_alive() and (w["job"] or now - w["loop"] < 300) for w in ws)


def beat_workers():
    """Upsert this process's live worker threads (and drop the rows of threads that ended)."""
    now = db.now()
    with _WORKERS_LOCK:
        items = list(_WORKERS.items())
        gone = [n for n, w in items if not w["thread"].is_alive()]
        for n in gone:
            _WORKERS.pop(n, None)
    host, pid = socket.gethostname(), os.getpid()
    with db.conn() as c:
        for n, w in items:
            if n in gone:
                c.execute("DELETE FROM workers WHERE id=?", (n,))
                continue
            c.execute("INSERT INTO workers (id, host, pid, kinds, started, last_seen, job_id, loop_ts)"
                      " VALUES (?,?,?,?,?,?,?,?) ON CONFLICT (id) DO UPDATE SET last_seen=excluded.last_seen,"
                      " job_id=excluded.job_id, loop_ts=excluded.loop_ts",
                      (n, host, pid, db.j(w["kinds"]), w["started"], now, w["job"], w["loop"]))
        c.execute("DELETE FROM workers WHERE last_seen<?", (now - 7 * 86400,))
    observability.worker_loop(len(items) - len(gone))


def _beat_forever():
    while True:
        time.sleep(WORKER_BEAT_S)
        try:
            beat_workers()
        except Exception as e:                  # noqa: BLE001 - a locked or unreachable database: next beat
            log.warning("worker heartbeat failed: %s", e)


def worker_rows(max_age: float = 86400) -> list[dict]:
    with db.conn() as c:
        rows = [db.row(r) for r in c.execute("SELECT id, host, kinds, started, last_seen, job_id FROM workers"
                                             " WHERE last_seen>? ORDER BY id", (db.now() - max_age,))]
    for r in rows:
        r["kinds"] = db.uj(r["kinds"])
        r["alive"] = db.now() - (r["last_seen"] or 0) < observability.WORKER_STALE_S
    return rows


def work_forever(name: str, kinds: list[str] | None = None, stop: threading.Event | None = None):
    """Never dies: an error in the loop itself (e.g. a locked database) is logged and retried after a pause."""
    stop = stop or threading.Event()
    last_reap = 0.0
    try:
        _register_worker(name, kinds)
    except Exception as e:                                  # noqa: BLE001 - the heartbeat thread retries
        log.warning("worker heartbeat failed: %s", e)
    me = _WORKERS.get(name) or {}
    while not stop.is_set():
        me["loop"] = time.time()
        try:
            if time.time() - last_reap > 60:
                requeue_stale()
                from . import boards                        # board runs stuck 'preparing' or 'running'
                boards.reap_runs()
                last_reap = time.time()
                if time.time() - float((db.get_setting("retention_last") or {}).get("at", 0)) > 3600:
                    from . import retention
                    retention.sweep()
                try:                                        # usage meter: the storage snapshot once per UTC day
                    from . import metering
                    metering.daily()
                except Exception:                           # noqa: BLE001 - retried at the next reap
                    log.exception("metering: daily storage snapshot failed")
                try:                                        # the mail outbox (welcome emails): due sends and retries
                    from . import mail
                    mail.flush()
                except Exception:                           # noqa: BLE001 - retried at the next reap
                    log.exception("mail: outbox flush failed")
            if paused():
                stop.wait(1.0)
                continue
            job = claim(name, kinds)
            if job:
                me["job"] = job["id"]
                try:
                    _run(job["id"], job["kind"], job["params"] or {}, worker=name)
                finally:
                    me["job"] = None
                continue
            _WAKE.wait(1.0)
            _WAKE.clear()
        except Exception:                                   # noqa: BLE001
            log.exception("job worker loop error")
            stop.wait(5.0)
    with _WORKERS_LOCK:
        _WORKERS.pop(name, None)
    try:
        with db.conn() as c:
            c.execute("DELETE FROM workers WHERE id=?", (name,))
    except Exception:                                       # noqa: BLE001
        pass


def start_inprocess_workers(n: int) -> list[threading.Thread]:
    requeue_stale()
    host = socket.gethostname()
    requeue_own_host(host)
    threads = []
    for i in range(n):
        t = threading.Thread(target=work_forever, args=(f"{host}:{os.getpid()}:t{i}", config.WORKER_KINDS or None),
                             daemon=True, name=f"job-worker-{i}")
        t.start()
        threads.append(t)
    return threads


AFTER_JOB: list = []        # callables(job_id, kind, status) run when a job ends (never fail the job)


def _after(jid: str, kind: str):
    import logging
    from .automl_bridge import package_hook                    # AutoML ensembles -> multi-model package
    from .onboarding_events import job_ended                   # onboarding funnel: the first model finished / failed
    st = (get(jid) or {}).get("status")
    from . import blobstore
    blobstore.sync_job(jid)                                    # object storage: the job's files for other machines
    for fn in [package_hook, job_ended] + AFTER_JOB:
        try:
            fn(jid, kind, st)
        except Exception as e:                                 # noqa: BLE001
            logging.getLogger(__name__).warning("after-job hook %s failed for %s: %s",
                                                getattr(fn, "__name__", fn), jid, e)


def _scrub(msg: str, limit: int = 2000) -> str:
    """A failure reason as a customer may see it: the data directory, the code directory and other absolute paths
    are reduced to file names (the full traceback is in the server log)."""
    import re
    from pathlib import Path
    out = str(msg)
    code = str(Path(__file__).resolve().parent.parent)
    for root in sorted({str(config.DATA_DIR), str(Path(config.DATA_DIR).resolve()), code}, key=len, reverse=True):
        out = out.replace(root + "/", "").replace(root, "")
    out = re.sub(r"(?<![\w:/])/(?!api/)(?:[\w.@+-]+/)+[\w.@+-]*", lambda m: Path(m.group(0)).name or "<path>", out)
    return out[:limit]


def _run(jid: str, kind: str, params: dict, worker: str | None = None):
    t0 = time.time()
    try:
        ctx = Ctx(jid, kind, worker)
    except Exception as e:                                  # noqa: BLE001 - never leave the job "running"
        with db.conn() as c:
            c.execute("UPDATE jobs SET status='failed', error=?, updated=? WHERE id=? AND status='running'"
                      + (" AND worker=?" if worker else ""),
                      (_scrub(f"{type(e).__name__}: {e}"), db.now(), jid, *([worker] if worker else [])))
        observability.job_finished(kind, "failed", time.time() - t0)
        return
    beat = _Heartbeat(ctx)
    beat.start()
    from . import opgaps
    with db.conn() as c:
        org, rid, attempt = c.execute("SELECT org_id, request_id, attempts FROM jobs WHERE id=?",
                                      (jid,)).fetchone() or (None, None, None)
    job_token = opgaps.JOB.set((jid, kind, org))
    bound = observability.bind_job(jid, rid)               # worker log lines carry the job and its request id
    log.info("job started kind=%s attempt=%s", kind, attempt, extra={"kind": kind, "attempt": attempt})
    ctx.request_id = rid                                   # written under the first stage heading (Ctx.stage)
    final = False                                          # this attempt wrote the final status (it is billed)
    try:
        from . import pipeline                                  # the job runners (pipeline imports this module)
        RUNNERS = {"train": "run_train", "fitcheck": "run_fitcheck", "analyze": "run_analyze", "rebuild": "run_rebuild",
                   "basetrain": "run_basetrain", "regression": "_regression", "ingest": "run_ingest",
                   "recommend": "run_recommend", "archverify": "run_archverify", "multimodel": "run_multimodel",
                   "benchmark": "run_benchmark", "devboard": "run_devboard", "automl": "run_automl",
                   "calibration": "run_calibration", "boardprep": "run_boardprep"}
        getattr(pipeline, RUNNERS[kind])(ctx, params)
        if ctx.finish(status="succeeded", progress=1.0):
            final = True
            ctx.log("job finished")
        else:
            ctx.log("job finished here, but it was taken over by another worker: status not overwritten")
    except (InterruptedError, JobTimeout) as e:
        timed_out = isinstance(e, JobTimeout) or ctx.timed_out
        for s in ctx.stages:
            if s["status"] == "running":
                s["status"] = "failed" if timed_out else "cancelled"
                s["finished"] = db.now()
        if timed_out:
            if ctx.finish(status="failed", error=_timeout_reason(ctx.max_s), stages=db.j(ctx.stages)):
                final = True
                ctx.log("ERROR " + _timeout_reason(ctx.max_s))
        elif ctx.finish(status="cancelled", error="cancelled by user", stages=db.j(ctx.stages)):
            final = True
            ctx.log("job cancelled")
    except Exception as e:                                     # noqa: BLE001 - every failure is reported to the UI
        for s in ctx.stages:
            if s["status"] == "running":
                s["status"] = "failed"
        # the customer sees the job error and log.txt: the reason without server paths; the traceback stays in the
        # server log
        log.warning("job %s (%s) failed", jid, kind, exc_info=True)
        reason = _scrub(f"{type(e).__name__}: {e}")
        if ctx.finish(status="failed", error=reason, stages=db.j(ctx.stages)):
            final = True
            ctx.log("ERROR " + reason)
        else:
            ctx.log("job failed here after it was taken over by another worker: status not overwritten")
    finally:
        beat.stop.set()
        from . import auth
        dt = time.time() - t0
        with db.conn() as c:
            r = c.execute("SELECT org_id, status FROM jobs WHERE id=?", (jid,)).fetchone()
        outcome = r[1] if r and r[1] in ("succeeded", "failed", "cancelled") else "taken_over"
        observability.job_finished(kind, outcome, dt)
        log.info("job ended kind=%s outcome=%s duration_s=%.1f", kind, outcome, dt,
                 extra={"kind": kind, "outcome": outcome, "duration_s": round(dt, 3)})
        try:
            auth.meter(r[0] if r else None, f"job_seconds:{kind}", dt, jid)
            from . import metering                             # usage meter: once per job, by the attempt that ended it
            metering.job_ended(jid, kind, dt, final)
            _after(jid, kind)
        finally:
            observability.unbind_job(bound)
            opgaps.JOB.reset(job_token)                    # compiles after this are no longer this job's
