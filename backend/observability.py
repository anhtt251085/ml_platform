# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Observability: Prometheus metrics, request IDs, structured (JSON) logs with secret redaction, readiness checks.

Metrics (docs/OBSERVABILITY.md has the full reference):
  * per process  - HTTP requests / latency by method, route *template* and status class; job outcomes, durations
    and queue waits by kind (where the job ran); database errors and this process's PostgreSQL pool.
  * cluster wide - derived from the database when /metrics is scraped (cached METRICS_CACHE_S): queue depth and
    oldest queued job by kind, worker heartbeats, board farm (boards, runs, preparing age, agents), AutoML studies.
    Every API process reports the same values: aggregate them with max(), never sum().
Labels never carry organisation, user, job or dataset ids (cardinality and privacy); lab agent ids only with
SAI_PLATFORM_METRICS_PER_AGENT=1. Nothing here names compiler internals.

Several API processes in one container (uvicorn --workers N): set PROMETHEUS_MULTIPROC_DIR to an empty directory
and the scrape aggregates every process. Separate worker processes serve their own /metrics on
SAI_PLATFORM_METRICS_PORT (serve_worker_metrics)."""

from __future__ import annotations

import contextvars
import hmac
import json
import logging
import os
import re
import shutil
import sys
import threading
import time
import uuid

from . import config, db

REQUEST_ID: contextvars.ContextVar = contextvars.ContextVar("sai_request_id", default=None)
JOB_ID: contextvars.ContextVar = contextvars.ContextVar("sai_job_id", default=None)
_RID_OK = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
log = logging.getLogger("sai-platform")

try:                                              # optional: without it /metrics answers 503, everything else works
    import prometheus_client as _prom
    from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram
    from prometheus_client.core import GaugeMetricFamily
except ImportError:                               # pragma: no cover
    _prom = None

MULTIPROC = bool(os.environ.get("PROMETHEUS_MULTIPROC_DIR") or os.environ.get("prometheus_multiproc_dir"))
JOB_BUCKETS = (1, 5, 15, 30, 60, 120, 300, 600, 1200, 1800, 3600, 7200, 14400, 43200)
HTTP_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30)
METHODS = frozenset(("GET", "POST", "PUT", "PATCH", "DELETE", "HEAD", "OPTIONS"))
WORKER_STALE_S = 120               # a worker row not refreshed for this long is stale (its process refreshes every 30 s)

if _prom is not None:
    _prom.disable_created_metrics()               # no *_created series: half the exposition, nothing alerts on them
    REGISTRY = CollectorRegistry(auto_describe=True)
    if not MULTIPROC:
        _prom.ProcessCollector(registry=REGISTRY)
    HTTP_REQUESTS = Counter("sai_platform_http_requests_total", "HTTP requests by method, route template and status "
                            "class", ["method", "route", "status_class"], registry=REGISTRY)
    HTTP_LATENCY = Histogram("sai_platform_http_request_duration_seconds", "HTTP request latency by route template",
                             ["method", "route"], buckets=HTTP_BUCKETS, registry=REGISTRY)
    HTTP_INFLIGHT = Gauge("sai_platform_http_requests_in_progress", "HTTP requests being served",
                          registry=REGISTRY, multiprocess_mode="livesum")
    JOBS_FINISHED = Counter("sai_platform_jobs_finished_total", "Jobs finished in this process by kind and outcome",
                            ["kind", "outcome"], registry=REGISTRY)
    JOB_DURATION = Histogram("sai_platform_job_duration_seconds", "Job run time (claim to end) by kind", ["kind"],
                             buckets=JOB_BUCKETS, registry=REGISTRY)
    JOB_WAIT = Histogram("sai_platform_job_queue_wait_seconds", "Time from enqueue to claim by kind", ["kind"],
                         buckets=JOB_BUCKETS, registry=REGISTRY)
    DB_ERRORS = Counter("sai_platform_db_errors_total", "Database errors that ended a transaction, by class",
                        ["backend", "error"], registry=REGISTRY)
    POOL = {k: Gauge(f"sai_platform_db_pool_{k}", f"PostgreSQL connection pool: {h} (this process)",
                     registry=REGISTRY, multiprocess_mode="livesum")
            for k, h in (("size", "open connections"), ("in_use", "connections checked out"),
                         ("waiting", "requests waiting for a connection"), ("max", "configured maximum"))}
    WORKER_LOOP = Gauge("sai_platform_worker_loop_timestamp_seconds", "Last job-worker loop iteration in this "
                        "process (unix time)", registry=REGISTRY, multiprocess_mode="max")
    WORKER_THREADS = Gauge("sai_platform_worker_threads", "Job-worker threads alive in this process",
                           registry=REGISTRY, multiprocess_mode="livesum")
    DATA_FREE = Gauge("sai_platform_data_dir_free_bytes", "Free bytes on the data directory's filesystem",
                      registry=REGISTRY, multiprocess_mode="min")
    DATA_TOTAL = Gauge("sai_platform_data_dir_size_bytes", "Size of the data directory's filesystem",
                       registry=REGISTRY, multiprocess_mode="max")
    BUILD = Gauge("sai_platform_build_info", "Platform version", ["version"], registry=REGISTRY,
                  multiprocess_mode="max")
    BUILD.labels(config.PLATFORM_VERSION).set(1)
    _http_children: dict = {}


def _db_error(e: BaseException):
    if _prom is None:
        return
    name = type(e).__name__
    kind = ("pool_timeout" if name == "PoolTimeout" else "integrity" if isinstance(e, db.IntegrityError)
            else "operational" if isinstance(e, db.OperationalError) else "other")
    DB_ERRORS.labels("postgresql" if db.postgres() else "sqlite", kind).inc()


db.ERROR_HOOK = _db_error


# ---- HTTP: request ids, metrics, access log -----------------------------------------------------------------------
def new_request_id() -> str:
    return uuid.uuid4().hex


def route_label(scope) -> str:
    """The route *template* (/api/jobs/{jid}), never the raw path: bounded label values, no ids."""
    r = scope.get("route")
    path = getattr(r, "path", None)
    if r is None or not path or type(r).__name__ == "Mount":
        # the static front end is mounted at /: anything outside the API is a static file (or its 404)
        return "unmatched" if str(scope.get("path", "")).startswith("/api/") else "static"
    return path


def _record_http(method: str, route: str, status: int, dt: float):
    key = (method, route, status // 100)
    ch = _http_children.get(key)
    if ch is None:
        ch = _http_children[key] = (HTTP_REQUESTS.labels(method, route, f"{status // 100}xx"),
                                    HTTP_LATENCY.labels(method, route))
    ch[0].inc()
    ch[1].observe(dt)


_access = logging.getLogger("sai-platform.access")
_QUIET = frozenset(("/healthz", "/readyz", "/metrics", "/api/health"))


DB_BUSY = "the service is busy (database temporarily unavailable); try again in a few seconds"


async def _db_unavailable(send, rid: str):
    """503 + Retry-After for a request a database outage or an exhausted pool stopped (backend/db.transient)."""
    body = json.dumps({"detail": DB_BUSY, "retry_after": config.DB_RETRY_AFTER_S}).encode()
    await send({"type": "http.response.start", "status": 503,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
                            (b"retry-after", str(config.DB_RETRY_AFTER_S).encode()), (b"cache-control", b"no-store"),
                            (b"x-content-type-options", b"nosniff")]})
    await send({"type": "http.response.body", "body": body})


class Middleware:
    """Pure ASGI (cheap): X-Request-ID in and out, request metrics, one access-log line per request (JSON logs).
    A transient database error (pool exhausted after SAI_PLATFORM_DB_POOL_TIMEOUT, SQLite locked, statement timeout,
    connection lost) that reaches it before the response started becomes 503 with Retry-After, not a 500."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        rid = None
        for k, v in scope.get("headers") or ():
            if k == b"x-request-id":
                v = v.decode("latin-1").strip()
                rid = v if _RID_OK.match(v) else None
                break
        rid = rid or new_request_id()
        scope["sai.request_id"] = rid
        token = REQUEST_ID.set(rid)
        status = [500]
        started = [False]
        hdr = (b"x-request-id", rid.encode())

        async def _send(msg):
            if msg["type"] == "http.response.start":
                started[0] = True
                status[0] = msg["status"]
                msg["headers"] = [*(msg.get("headers") or ()), hdr]
            await send(msg)

        t0 = time.perf_counter()
        if _prom is not None:
            HTTP_INFLIGHT.inc()
        try:
            await self.app(scope, receive, _send)
        except Exception as e:
            if started[0] or not db.transient(e):
                raise
            log.warning("database unavailable: %s %s answered 503 (%s)", scope.get("method"), route_label(scope),
                        type(e).__name__)
            await _db_unavailable(_send, rid)
        finally:
            dt = time.perf_counter() - t0
            method = scope.get("method", "GET")
            method = method if method in METHODS else "other"
            route = route_label(scope)
            if _prom is not None:
                HTTP_INFLIGHT.dec()
                _record_http(method, route, status[0], dt)
            if _ACCESS_LOG[0] and (status[0] >= 400 or scope.get("path") not in _QUIET):
                # the path without its query string (tokens, SSO codes); never headers or bodies
                _access.info("%s %s %s", method, scope.get("path"), status[0],
                             extra={"method": method, "route": route, "path": scope.get("path"),
                                    "status": status[0], "duration_ms": round(dt * 1000, 2)})
            REQUEST_ID.reset(token)


def install(app):
    """Add the middleware (outermost of the app's own middleware, so timing includes them)."""
    app.add_middleware(Middleware)


# ---- logging ------------------------------------------------------------------------------------------------------
REDACTED = "[REDACTED]"
_SECRET_KEY = r"[\w-]*(?:password|passwd|secret|token|api[_-]?key|access[_-]?key|authorization|cookie|session|credential" \
              r"|private[_-]?key)[\w-]*"
_PATTERNS = [
    # credentials in a URL / connection string: scheme://user:password@host
    (re.compile(r"(\b[a-zA-Z][a-zA-Z0-9+.-]*://[^/\s:@'\"]+:)([^/\s@'\"]+)(@)"), r"\1" + REDACTED + r"\3"),
    # Authorization header values
    (re.compile(r"(?i)\b(bearer|basic)(\s+)[A-Za-z0-9._~+/=-]{6,}"), r"\1\2" + REDACTED),
    # platform tokens wherever they appear
    (re.compile(r"\b(sai_(?:pat|agent)_)[A-Za-z0-9_-]+"), r"\1" + REDACTED),
    # PEM private keys
    (re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
     "-----BEGIN PRIVATE KEY-----" + REDACTED + "-----END PRIVATE KEY-----"),
    # key=value, key: value, "key": "value" for secret-looking keys (password=, client_secret:, "token": ...)
    (re.compile(r"(?i)([\"']?\b" + _SECRET_KEY + r"\b[\"']?\s*[:=]\s*)([\"']?)([^\"'\s,;&})\]]+)"),
     r"\1\2" + REDACTED),
    # query parameters that carry one-time codes or signatures
    (re.compile(r"(?i)([?&](?:code|state|sig|signature|key|x-amz-signature|x-amz-credential)=)[^&\s\"']+"),
     r"\1" + REDACTED),
]
_known: list[str] = []


def _known_secrets() -> list[str]:
    """Secret values configured through the environment, redacted verbatim wherever they appear."""
    out = []
    for k, v in os.environ.items():
        if v and len(v) >= 8 and re.search(r"PASSWORD|SECRET|TOKEN|_KEY$|ACCESS_KEY", k, re.I) \
                and not os.path.exists(v):                        # key *paths* are not secrets
            out.append(v)
    if config.DB_URL:
        m = re.match(r"^[^:]+://[^:/@]+:([^@]+)@", config.DB_URL)
        if m:
            out.append(m.group(1))
    return sorted(set(out), key=len, reverse=True)


def redact(text) -> str:
    s = str(text)
    for v in _known:
        if v in s:
            s = s.replace(v, REDACTED)
    for rx, rep in _PATTERNS:
        s = rx.sub(rep, s)
    return s


_STD = frozenset(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {"message", "asctime", "request_id",
                                                                           "job_id", "taskName"}


class _Context(logging.Filter):
    def filter(self, record):
        if not hasattr(record, "request_id"):
            record.request_id = REQUEST_ID.get()
        if not hasattr(record, "job_id"):
            record.job_id = JOB_ID.get()
        return True


class TextFormatter(logging.Formatter):
    def __init__(self):
        super().__init__("%(asctime)s %(levelname)s %(name)s%(ctx)s: %(message)s")

    def format(self, record):
        ids = [f"req={record.request_id}" if getattr(record, "request_id", None) else "",
               f"job={record.job_id}" if getattr(record, "job_id", None) else ""]
        record.ctx = (" [" + " ".join(x for x in ids if x) + "]") if any(ids) else ""
        return redact(super().format(record))


class JsonFormatter(logging.Formatter):
    """One JSON object per line: ts, level, logger, msg, request_id, job_id, the record's `extra` fields, exc."""

    def format(self, record):
        out = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(record.created)) + f".{int(record.msecs):03d}Z",
               "level": record.levelname, "logger": record.name, "msg": redact(record.getMessage())}
        for k in ("request_id", "job_id"):
            if getattr(record, k, None):
                out[k] = getattr(record, k)
        for k, v in record.__dict__.items():
            if k not in _STD and not k.startswith("_") and k != "ctx":
                out[k] = redact(v) if isinstance(v, str) else v if isinstance(v, (int, float, bool, type(None))) \
                    else redact(json.dumps(v, default=str))
        if record.exc_info:
            out["exc"] = redact(self.formatException(record.exc_info))
        return json.dumps(out, default=str)


class _StderrHandler(logging.StreamHandler):
    """Writes to the current sys.stderr (test runners and servers swap it)."""

    def __init__(self):
        super().__init__()

    @property
    def stream(self):
        return sys.stderr

    @stream.setter
    def stream(self, _):
        pass


class _QueryRedact(logging.Filter):
    """uvicorn's own access log (text format): query strings can carry SSO codes or tokens."""

    def filter(self, record):
        if isinstance(record.args, tuple) and len(record.args) >= 3:
            a = list(record.args)
            a[2] = redact(a[2])
            record.args = tuple(a)
        return True


_ACCESS_LOG = [False]
_configured: dict = {}


def configure_logging(fmt: str | None = None, stream=None) -> logging.Handler:
    """Idempotent. text (default): human-readable lines; json: one JSON object per line with request and job ids.
    Both redact secrets. Returns the platform's handler."""
    fmt = (fmt or config.LOG_FORMAT or "text").lower()
    _known[:] = _known_secrets()
    root = logging.getLogger()
    h = _configured.get("handler")
    if h is None:
        h = _StderrHandler() if stream is None else logging.StreamHandler(stream)
        h.addFilter(_Context())
        h._sai = True
        _configured["handler"] = h
    elif stream is not None:
        h.setStream(stream) if not isinstance(h, _StderrHandler) else None
    h.setFormatter(JsonFormatter() if fmt == "json" else TextFormatter())
    level = getattr(logging, config.LOG_LEVEL, logging.INFO)
    for name in ("backend", "sai-platform"):
        logging.getLogger(name).setLevel(level)
    if fmt == "json" or not [x for x in root.handlers if not getattr(x, "_sai", False)]:
        if h not in root.handlers:
            root.addHandler(h)
    _ACCESS_LOG[0] = fmt == "json"
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        lg = logging.getLogger(name)
        if fmt == "json":                      # one format on stdout/stderr; the access log is ours (request ids)
            lg.handlers = [] if name != "uvicorn" else [h]
            lg.propagate = name != "uvicorn"
            if name == "uvicorn.access":
                lg.setLevel(logging.WARNING)
        elif name == "uvicorn.access" and not any(isinstance(f, _QueryRedact) for f in lg.filters):
            lg.addFilter(_QueryRedact())
    _configured["fmt"] = fmt
    return h


# ---- job context (worker side) ------------------------------------------------------------------------------------
def bind_job(job_id: str | None, request_id: str | None):
    """Worker: logs of this thread carry the job id and the id of the request that created the job."""
    return JOB_ID.set(job_id), REQUEST_ID.set(request_id)


def unbind_job(tokens):
    JOB_ID.reset(tokens[0])
    REQUEST_ID.reset(tokens[1])


def job_finished(kind: str, outcome: str, seconds: float):
    if _prom is not None:
        JOBS_FINISHED.labels(kind, outcome).inc()
        JOB_DURATION.labels(kind).observe(max(0.0, seconds))


def job_claimed(kind: str, waited: float):
    if _prom is not None and waited is not None:
        JOB_WAIT.labels(kind).observe(max(0.0, waited))


def worker_loop(n_threads: int | None = None):
    if _prom is not None:
        WORKER_LOOP.set(time.time())
        if n_threads is not None:
            WORKER_THREADS.set(n_threads)


# ---- cluster state from the database ------------------------------------------------------------------------------
_cache: dict = {"at": 0.0, "state": None}
_cache_lock = threading.Lock()


def cluster_state(max_age: float | None = None) -> dict:
    """Queue, workers, board farm and AutoML as of now (cached max_age seconds; one scrape costs a few queries)."""
    max_age = config.METRICS_CACHE_S if max_age is None else max_age
    with _cache_lock:
        if _cache["state"] is not None and time.time() - _cache["at"] < max_age:
            return _cache["state"]
        st = _collect_cluster()
        _cache.update(at=time.time(), state=st)
        return st


def _collect_cluster() -> dict:
    from . import boards, jobqueue
    now = db.now()
    st: dict = {"ok": True}
    try:
        with db.conn() as c:
            jobs = {k: {"queued": 0, "running": 0} for k in jobqueue.KINDS}
            oldest = {k: 0.0 for k in jobqueue.KINDS}
            beat_age = {k: 0.0 for k in jobqueue.KINDS}
            for kind, status, n, first, upd in c.execute(
                    "SELECT kind, status, COUNT(*), MIN(created), MIN(updated) FROM jobs"
                    " WHERE status IN ('queued', 'running') GROUP BY kind, status"):
                if kind not in jobs:
                    continue
                jobs[kind][status] = n
                if status == "queued" and first:
                    oldest[kind] = max(0.0, now - first)
                if status == "running" and upd:
                    beat_age[kind] = max(0.0, now - upd)
            st["jobs"], st["oldest_queued_s"], st["running_heartbeat_age_s"] = jobs, oldest, beat_age
            ws = [db.row(r) for r in c.execute("SELECT id, kinds, last_seen, job_id FROM workers WHERE last_seen>?",
                                               (now - 86400,))]
            alive = [w for w in ws if now - (w["last_seen"] or 0) < WORKER_STALE_S]
            st["workers"] = {"alive": len(alive), "stale": len(ws) - len(alive),
                             "busy": sum(1 for w in alive if w["job_id"])}
            st["worker_last_heartbeat"] = max((w["last_seen"] or 0 for w in ws), default=0.0)
            cap = {k: 0 for k in jobqueue.KINDS}
            for w in alive:
                for k in (db.uj(w["kinds"]) or list(jobqueue.KINDS)):
                    if k in cap:
                        cap[k] += 1
            st["worker_capacity"] = cap
            st["paused"] = bool(db.uj((c.execute("SELECT value FROM settings WHERE key='queue_paused'").fetchone()
                                       or [None])[0], False))
            bstat: dict = {}
            seen_by_agent: dict = {}
            for status, last_seen, simulated, info, agent_id in c.execute(
                    "SELECT status, last_seen, simulated, info, agent_id FROM boards"):
                kind = boards.board_kind({"info": info, "simulated": simulated}) or "physical"
                online = now - (last_seen or 0) < boards.STALE_S
                s = status if online else "offline"
                bstat[(s, kind)] = bstat.get((s, kind), 0) + 1
                seen_by_agent[agent_id] = max(seen_by_agent.get(agent_id, 0.0), last_seen or 0.0)
            st["boards"] = [{"status": s, "kind": k, "n": n} for (s, k), n in sorted(bstat.items())]
            runs = {s: 0 for s in ("preparing", "queued", "running", "succeeded", "failed")}
            for status, n in c.execute("SELECT status, COUNT(*) FROM hil_runs GROUP BY status"):
                runs[status] = n
            st["runs"] = runs
            first = c.execute("SELECT MIN(created) FROM hil_runs WHERE status='preparing'").fetchone()[0]
            st["preparing_oldest_s"] = max(0.0, now - first) if first else 0.0
            agents = {r[0]: (r[1] or 0.0, bool(r[2])) for r in c.execute("SELECT id, last_seen, disabled FROM agents")}
        # an agent counts while it serves boards and is not disabled; its newest board heartbeat or API call is its
        # last sign of life (the in-process simulated agent has no agents row)
        served = {a: max(t, agents.get(a, (0.0, False))[0]) for a, t in seen_by_agent.items()
                  if a and not agents.get(a, (0.0, False))[1]}
        on = {a: now - t < boards.STALE_S for a, t in served.items()}
        st["agents"] = {"online": sum(on.values()), "offline": len(on) - sum(on.values())}
        st["agent_oldest_seen_s"] = max((now - t for t in served.values()), default=0.0)
        st["agent_last_seen"] = served if config.METRICS_PER_AGENT else {}
        st["schema"], st["schema_head"] = db.version(), len(db.MIGRATIONS)
    except Exception as e:                       # noqa: BLE001 - a scrape reports the failure, never raises
        log.warning("metrics: database-derived state unavailable: %s", e)
        st = {"ok": False}
    return st


if _prom is not None:
    class _ClusterCollector:
        def collect(self):
            st = cluster_state()
            ok = GaugeMetricFamily("sai_platform_cluster_state_ok", "1 when the database-derived gauges below are "
                                   "current, 0 when the database could not be read")
            ok.add_metric([], 1 if st.get("ok") else 0)
            yield ok
            if not st.get("ok"):
                return

            def fam(name, doc, labels, rows):
                g = GaugeMetricFamily(name, doc, labels=labels)
                for lv, v in rows:
                    g.add_metric(lv, v)
                return g
            yield fam("sai_platform_jobs", "Jobs queued or running by kind and status", ["kind", "status"],
                      [([k, s], n) for k, d in st["jobs"].items() for s, n in d.items()])
            yield fam("sai_platform_jobs_oldest_queued_age_seconds", "Age of the oldest queued job by kind (0: none)",
                      ["kind"], [([k], v) for k, v in st["oldest_queued_s"].items()])
            yield fam("sai_platform_jobs_running_heartbeat_age_seconds", "Longest time since a running job's last "
                      "heartbeat by kind (0: none running)", ["kind"],
                      [([k], v) for k, v in st["running_heartbeat_age_s"].items()])
            yield fam("sai_platform_automl_studies", "AutoML studies queued or running", ["status"],
                      [([s], n) for s, n in st["jobs"].get("automl", {}).items()])
            yield fam("sai_platform_job_queue_paused", "1 while the queue is paused for maintenance", [],
                      [([], 1 if st["paused"] else 0)])
            yield fam("sai_platform_workers", "Job-worker threads by heartbeat state (seen in the last 24 h)",
                      ["state"], [([s], st["workers"][s]) for s in ("alive", "stale", "busy")])
            yield fam("sai_platform_worker_last_heartbeat_timestamp_seconds", "Newest job-worker heartbeat "
                      "(unix time; 0: none in 24 h)", [], [([], st["worker_last_heartbeat"])])
            yield fam("sai_platform_worker_capacity", "Live worker threads that take each job kind", ["kind"],
                      [([k], n) for k, n in st["worker_capacity"].items()])
            yield fam("sai_platform_farm_boards", "Boards by status and kind", ["status", "kind"],
                      [([b["status"], b["kind"]], b["n"]) for b in st["boards"]])
            yield fam("sai_platform_farm_runs", "Board runs by status", ["status"],
                      [([s], n) for s, n in st["runs"].items()])
            yield fam("sai_platform_farm_preparing_oldest_age_seconds", "Age of the oldest board run still "
                      "preparing (0: none)", [], [([], st["preparing_oldest_s"])])
            yield fam("sai_platform_farm_agents", "Lab agents serving boards, online or offline", ["state"],
                      [([s], n) for s, n in st["agents"].items()])
            yield fam("sai_platform_farm_agent_oldest_seen_age_seconds", "Longest time since a board-serving lab "
                      "agent was last seen", [], [([], st["agent_oldest_seen_s"])])
            if st["agent_last_seen"]:
                yield fam("sai_platform_farm_agent_last_seen_timestamp_seconds", "Last sign of life per lab agent",
                          ["agent"], [([a], t) for a, t in sorted(st["agent_last_seen"].items())])
            yield fam("sai_platform_schema_version", "Applied database migrations", [], [([], st["schema"])])
            yield fam("sai_platform_schema_head", "Migrations this build knows", [], [([], st["schema_head"])])


def _refresh_process_gauges():
    if _prom is None:
        return
    ps = db.pool_stats()
    if ps:
        for k in POOL:
            POOL[k].set(ps[k])
    try:
        du = shutil.disk_usage(config.DATA_DIR)
        DATA_FREE.set(du.free)
        DATA_TOTAL.set(du.total)
    except OSError:
        pass


def render(cluster: bool = True) -> tuple[bytes, str]:
    """The Prometheus exposition of this process (or, with PROMETHEUS_MULTIPROC_DIR, of every process sharing it)."""
    _refresh_process_gauges()
    if MULTIPROC:
        from prometheus_client import multiprocess
        reg = CollectorRegistry()
        multiprocess.MultiProcessCollector(reg)
    else:
        reg = REGISTRY
    out = _prom.generate_latest(reg)
    if cluster:
        cr = CollectorRegistry()
        cr.register(_ClusterCollector())
        out += _prom.generate_latest(cr)
    return out, _prom.CONTENT_TYPE_LATEST


def authorized(authorization: str | None) -> bool | None:
    """None: metrics are off (no token configured); else whether the bearer token matches."""
    tok = config.METRICS_TOKEN
    if not tok:
        return None
    got = authorization[7:].strip() if authorization and authorization[:7].lower() == "bearer " else ""
    return bool(got) and hmac.compare_digest(got.encode(), tok.encode())


_bg = {"started": False}


def start_background():
    """Multi-process mode: keep this process's pool and disk gauges fresh for whichever process answers a scrape.
    Removes this process's live gauges at exit."""
    if _prom is None or not MULTIPROC or _bg["started"]:
        return
    _bg["started"] = True
    import atexit

    def loop():
        while True:
            try:
                _refresh_process_gauges()
            except Exception:                    # noqa: BLE001
                pass
            time.sleep(5)
    threading.Thread(target=loop, daemon=True, name="metrics-gauges").start()

    def _dead():
        try:
            from prometheus_client import multiprocess
            multiprocess.mark_process_dead(os.getpid())
        except Exception:                        # noqa: BLE001
            pass
    atexit.register(_dead)


# ---- worker processes: their own /metrics and /healthz -------------------------------------------------------------
def serve_worker_metrics(port: int, addr: str | None = None, alive=lambda: True):
    """A small HTTP server in a worker process (no FastAPI there): GET /metrics (same bearer token as the API; this
    process's job metrics, no cluster gauges) and GET /healthz (200 while `alive()`). Refuses to start without a
    token: metrics are never served unauthenticated."""
    if not config.METRICS_TOKEN:
        raise RuntimeError("SAI_PLATFORM_METRICS_PORT needs SAI_PLATFORM_METRICS_TOKEN (metrics are never public)")
    if _prom is None:
        raise RuntimeError("SAI_PLATFORM_METRICS_PORT needs prometheus_client (pip install prometheus_client)")
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    class H(BaseHTTPRequestHandler):
        def _reply(self, code, body: bytes, ctype="text/plain; charset=utf-8", extra=()):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in extra:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/healthz":
                ok = bool(alive())
                return self._reply(200 if ok else 503, json.dumps({"ok": ok}).encode(), "application/json")
            if path == "/metrics":
                if not authorized(self.headers.get("Authorization")):
                    return self._reply(401, b"unauthorized\n", extra=(("WWW-Authenticate", "Bearer"),))
                body, ctype = render(cluster=False)
                return self._reply(200, body, ctype)
            return self._reply(404, b"not found\n")

        def log_message(self, *a):            # scrapes are not worth a log line each
            pass

    srv = ThreadingHTTPServer((addr or config.METRICS_ADDR, port), H)
    threading.Thread(target=srv.serve_forever, daemon=True, name="worker-metrics").start()
    return srv


# ---- readiness ----------------------------------------------------------------------------------------------------
def _timed(fn, timeout: float):
    box: dict = {}

    def run():
        t0 = time.perf_counter()
        try:
            box["r"] = fn()
        except Exception as e:                   # noqa: BLE001
            box["e"] = e
        box["ms"] = round((time.perf_counter() - t0) * 1000, 1)
    t = threading.Thread(target=run, daemon=True, name="readyz-check")
    t.start()
    t.join(timeout)
    if t.is_alive():
        return {"ok": False, "error": f"timed out after {timeout:g} s"}
    if "e" in box:
        log.warning("readiness check failed: %s", box["e"])
        return {"ok": False, "error": type(box["e"]).__name__, "ms": box["ms"]}
    r = box.get("r") or {}
    return {"ok": True, **r, "ms": box["ms"]} if "ok" not in r else {**r, "ms": box["ms"]}


def _check_db():
    with db.conn() as c:
        c.execute("SELECT 1").fetchone()
    return {}


def _check_migrations():
    v, head = db.version(), len(db.MIGRATIONS)
    return {"ok": v == head, "schema": v, "head": head, **({} if v == head else {"error": "migrations pending"})}


def _check_data_dir():
    p = config.DATA_DIR / f".readyz-{os.getpid()}-{threading.get_ident()}"
    p.write_bytes(b"ok")
    p.unlink()
    free = shutil.disk_usage(config.DATA_DIR).free
    out = {"free_mb": free // (1024 * 1024)}
    if config.READY_MIN_FREE_MB and free < config.READY_MIN_FREE_MB * 1024 * 1024:
        return {"ok": False, "error": f"less than {config.READY_MIN_FREE_MB} MB free", **out}
    return out


def _check_object_store():
    from . import blobstore
    blobstore.ping()
    return {}


def readiness() -> dict:
    """/readyz: database reachable, migrations at head, data directory writable (and free space above
    SAI_PLATFORM_READY_MIN_FREE_MB), object store reachable when configured. Errors are class names only; the
    details go to the server log (redacted)."""
    from . import blobstore
    to = config.READY_TIMEOUT_S
    checks = {"database": _timed(_check_db, to)}
    checks["migrations"] = _timed(_check_migrations, to) if checks["database"]["ok"] else \
        {"ok": False, "error": "database unreachable"}
    checks["data_dir"] = _timed(_check_data_dir, to)
    checks["object_store"] = _timed(_check_object_store, to) if blobstore.enabled() else {"ok": True,
                                                                                          "skipped": True}
    return {"ready": all(c["ok"] for c in checks.values()), "checks": checks}


# ---- admin summary ------------------------------------------------------------------------------------------------
def http_summary() -> dict:
    """This process's request counts by status class and an approximate p95 (histogram buckets), for the admin page."""
    if _prom is None or MULTIPROC:
        return {}
    by_class: dict = {}
    buckets: dict = {}
    total = 0.0
    for m in REGISTRY.collect():
        if m.name == "sai_platform_http_requests":
            for s in m.samples:
                if s.name.endswith("_total"):
                    by_class[s.labels["status_class"]] = by_class.get(s.labels["status_class"], 0) + s.value
        elif m.name == "sai_platform_http_request_duration_seconds":
            for s in m.samples:
                if s.name.endswith("_bucket"):
                    le = float(s.labels["le"])
                    buckets[le] = buckets.get(le, 0) + s.value
                    if le == float("inf"):
                        total += s.value
    p95 = None
    if total:
        for le in sorted(buckets):
            if buckets[le] >= 0.95 * total:
                p95 = le
                break
    return {"requests": {k: int(v) for k, v in sorted(by_class.items())}, "p95_le_s": p95}
