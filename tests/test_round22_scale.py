"""Round 22: load and scale - the indexes of the per-organisation list pages and the job claim (and that the planner
uses them), a database outage or an exhausted connection pool answered 503 + Retry-After instead of a 500 or a hang,
the fast path for plain JSON route results, TCP_NODELAY under `uvicorn --workers`, the rate limiter's per-key
queueing outside the database pool, batched metering reads, the pool knobs, and list caps.

The PostgreSQL pool test runs only with SAI_TEST_PG_URL=postgresql://... (an empty scratch database): it exhausts a
one-connection pool for real. docs/OPERATIONS.md "Scale and load testing" has the full load test."""

from __future__ import annotations

import json
import os
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))
os.environ.setdefault("SAI_PLATFORM_ADMIN_EMAIL", "admin@test.local")
os.environ.setdefault("SAI_PLATFORM_ADMIN_PASSWORD", "admin-pass-123")

import pytest  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from fastapi.encoders import jsonable_encoder  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from backend import auth, config, db, metering, observability, ratelimit  # noqa: E402
from backend import app as app_module  # noqa: E402
from backend.app import app  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
db.init()
with db.exclusive("bootstrap"):
    auth.bootstrap()

INDEXES = ("jobs_org_created_i", "jobs_org_kind_created_i", "jobs_org_status_updated_i", "jobs_status_updated_i",
           "jobs_created_i",
           "jobs_kind_created_i", "jobs_claim_i", "jobs_project_i", "datasets_org_created_i", "projects_dataset_i",
           "projects_org_created_i", "hil_runs_org_created_i", "hil_runs_job_i", "hil_runs_queue_i",
           "sessions_expires_i", "users_org_i", "architectures_org_i")


def _plan(sql: str, args=()) -> str:
    with db.conn() as c:
        return " | ".join(str(r[-1]) for r in c.execute("EXPLAIN QUERY PLAN " + sql, args))


# ---- indexes ---------------------------------------------------------------------------------------------------
def test_scale_indexes_exist_and_migration_is_appended():
    with db.conn() as c:
        q = ("SELECT indexname FROM pg_indexes WHERE schemaname=current_schema()" if db.postgres()
             else "SELECT name FROM sqlite_master WHERE type='index'")
        have = {r[0] for r in c.execute(q)}
    assert set(INDEXES) <= have, set(INDEXES) - have
    assert db.version() == len(db.MIGRATIONS)
    assert "jobs_org_created_i" in db.MIGRATIONS[-1]          # a new migration, the old ones untouched
    assert all("jobs_org_created_i" not in m for m in db.MIGRATIONS[:-1])
    for stmt in db._statements(db.MIGRATIONS[-1]):            # PostgreSQL spelling of the same statements
        assert db.ddl(stmt).startswith("CREATE INDEX IF NOT EXISTS")


@pytest.mark.skipif(db.postgres(), reason="SQLite query plans; PostgreSQL plans depend on table statistics")
def test_list_queries_use_the_indexes():
    """The per-organisation list pages were full table scans plus a sort (EXPLAIN ANALYZE with 200,000 jobs: 39 ms for
    50 jobs of one organisation, 42 ms for its packages; 0.6 and 1.7 ms with these indexes)."""
    assert "jobs_org_created_i" in _plan("SELECT id FROM jobs WHERE org_id=? ORDER BY created DESC LIMIT 50", ("o",))
    assert "jobs_org_kind_created_i" in _plan(
        "SELECT id FROM jobs WHERE kind=? AND org_id=? ORDER BY created DESC LIMIT 50", ("automl", "o"))
    assert "datasets_org_created_i" in _plan("SELECT body FROM datasets WHERE org_id=? ORDER BY created DESC", ("o",))
    assert "hil_runs_org_created_i" in _plan(
        "SELECT id FROM hil_runs WHERE org_id=? ORDER BY created DESC LIMIT 30", ("o",))
    assert "sessions_expires_i" in _plan("DELETE FROM sessions WHERE expires<?", (0,))
    assert "jobs_status_updated_i" in _plan(                     # the stale-running-job reaper of every worker
        "UPDATE jobs SET status='queued' WHERE status='running' AND updated<? AND attempts<?", (0, 3))
    # the claim's partial index (status='queued', in claim order) is chosen by PostgreSQL's planner on a deep queue
    # (measured: 5.4 ms sort of 5,000 queued rows -> index scan); SQLite's planner without statistics may prefer
    # jobs_queue_i, so only its definition is checked here
    with db.conn() as c:
        sql = c.execute("SELECT sql FROM sqlite_master WHERE name='jobs_claim_i'").fetchone()[0]
    assert "WHERE status='queued'" in sql and "priority DESC, created" in sql


# ---- 503 + Retry-After instead of 500 / a hang --------------------------------------------------------------------
def _app_raising(exc_factory):
    # the HTTP metrics are process-wide: the mini app uses paths that are real route templates of the app, so the
    # exposition never carries a route label the app does not have (test_round18_observability checks that)
    mini = FastAPI()

    @mini.get("/api/me")
    def x():
        raise exc_factory()

    @mini.get("/api/health")
    def ok():
        return {"ok": True}
    mini.add_middleware(observability.Middleware)
    return TestClient(mini, raise_server_exceptions=False)


def _pool_timeout():
    psycopg_pool = pytest.importorskip("psycopg_pool")
    return psycopg_pool.PoolTimeout("couldn't get a connection after 10.00 sec")


@pytest.mark.parametrize("make", [_pool_timeout, lambda: sqlite3.OperationalError("database is locked"),
                                  lambda: db.Unavailable("x")])
def test_transient_database_errors_answer_503_with_retry_after(make):
    make()                                                    # skips without psycopg_pool
    c = _app_raising(make)
    r = c.get("/api/me", headers={"X-Request-ID": "req-22"})
    assert r.status_code == 503
    assert r.headers["retry-after"] == str(config.DB_RETRY_AFTER_S)
    assert r.headers["x-request-id"] == "req-22"
    body = r.json()
    assert "try again" in body["detail"] and body["retry_after"] == config.DB_RETRY_AFTER_S
    assert "Traceback" not in r.text and "sqlite" not in r.text.lower()   # no internals
    assert c.get("/api/health").status_code == 200


def test_other_errors_stay_500():
    for make in (lambda: sqlite3.OperationalError("no such table: nope"), lambda: ValueError("boom"),
                 lambda: sqlite3.IntegrityError("UNIQUE constraint failed")):
        r = _app_raising(make).get("/api/me")
        assert r.status_code == 500 and "retry-after" not in r.headers


def test_transient_classification():
    assert db.transient(sqlite3.OperationalError("database is locked"))
    assert db.transient(sqlite3.OperationalError("database table is locked: jobs"))
    assert not db.transient(sqlite3.OperationalError("no such column: x"))
    assert not db.transient(ValueError("x"))
    psycopg = pytest.importorskip("psycopg")
    assert db.transient(psycopg.OperationalError("connection failed: server closed the connection"))
    assert db.transient(psycopg.errors.QueryCanceled("canceling statement due to statement timeout"))
    assert not db.transient(psycopg.errors.UniqueViolation("dup"))
    assert not db.transient(psycopg.errors.UndefinedTable("no table"))


PG_SCRIPT = r"""
import json, os, sys, threading, time
sys.path.insert(0, os.environ["ROOT"])
from fastapi.testclient import TestClient
from backend import auth, db
from backend.app import app
db.init()
with db.exclusive("bootstrap"):
    auth.bootstrap()
o = auth.create_org("Pool " + os.urandom(3).hex(), "standard")
nu = auth.create_user(o["id"], os.urandom(4).hex() + "@pool.test", "P", "engineer", "pool-pass-123")
tok = auth.new_session(nu["id"])
c = TestClient(app, raise_server_exceptions=False)
c.headers["Authorization"] = "Bearer " + tok
assert c.get("/api/me").status_code == 200
held, release = threading.Event(), threading.Event()
def hold():
    with db.conn():
        held.set(); release.wait(30)
t = threading.Thread(target=hold); t.start(); held.wait(10)
t0 = time.monotonic(); r = c.get("/api/me"); dt = time.monotonic() - t0
release.set(); t.join()
after = c.get("/api/me").status_code
print(json.dumps({"status": r.status_code, "retry_after": r.headers.get("retry-after"), "seconds": dt,
                  "after": after, "stats": db.pool_stats()}))
"""


@pytest.mark.skipif(not os.environ.get("SAI_TEST_PG_URL"), reason="needs SAI_TEST_PG_URL (a scratch PostgreSQL db)")
def test_postgres_pool_exhaustion_gives_503_fast_not_a_hang():
    env = {**os.environ, "SAI_PLATFORM_DB_URL": os.environ["SAI_TEST_PG_URL"], "SAI_PLATFORM_DB_POOL": "1",
           "SAI_PLATFORM_DB_POOL_TIMEOUT": "0.5", "SAI_PLATFORM_DATA": tempfile.mkdtemp(prefix="saipool-"),
           "SAI_PLATFORM_RATE_LIMITS": "0", "ROOT": str(ROOT)}
    env.setdefault("SAI_PLATFORM_SECRET_KEY", "x8MqGx1Yq8h0n2l3oQf9n0Yb3lH1sQ0h8l2Vb0dQe1Q=")
    p = subprocess.run([sys.executable, "-c", PG_SCRIPT], env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-2000:]
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out["status"] == 503 and out["retry_after"] == str(config.DB_RETRY_AFTER_S), out
    assert out["seconds"] < 5, out                            # the pool timeout, not 30 s
    assert out["after"] == 200 and out["stats"]["timeouts"] >= 1, out


# ---- plain JSON results skip jsonable_encoder -----------------------------------------------------------------
def test_fast_json_path_matches_jsonable_encoder():
    from fastapi import routing
    assert getattr(routing.serialize_response, "_sai", False)
    samples = [{"a": [1, 2.5, None, True, "x", {"b": ()}], "c": {"d": [{"e": "f"}]}}, [], "s", 3, None,
               [{"id": "job_1", "params": {"name": "p", "targets": ["rv32"]}, "progress": 0.5}]]
    for s in samples:
        assert app_module._native(s)
        assert json.dumps(s) == json.dumps(jsonable_encoder(s))
    import datetime
    import enum

    class E(str, enum.Enum):
        A = "a"
    for s in ({"t": datetime.datetime(2026, 1, 1)}, {1: "int key"}, [E.A], {"p": Path("/x")}, {"s": {1, 2}}):
        assert not app_module._native(s)                      # these still go through the encoder
    deep: list = []
    cur = deep
    for _ in range(100):
        cur.append([])
        cur = cur[0]
    assert not app_module._native(deep)


def test_api_results_unchanged_through_the_fast_path():
    o = auth.create_org("Fast " + uuid.uuid4().hex[:6], "standard")
    nu = auth.create_user(o["id"], uuid.uuid4().hex[:8] + "@fast.test", "F", "researcher", "fast-pass-123")
    c = TestClient(app, raise_server_exceptions=False)
    c.headers["Authorization"] = "Bearer " + auth.new_session(nu["id"])
    me = c.get("/api/me")
    assert me.status_code == 200 and me.json()["email"].endswith("@fast.test") and me.json()["perms"]["research"]
    assert c.get("/api/jobs").json() == [] and c.get("/api/datasets").json() == []


# ---- TCP_NODELAY ----------------------------------------------------------------------------------------------
def test_nodelay_set_on_sockets_created_without_protocol():
    """`uvicorn --workers N` binds with protocol 0: asyncio skipped TCP_NODELAY and kept-alive requests waited ~40 ms
    for the client's delayed ACK."""
    import asyncio.base_events as be
    assert getattr(be._set_nodelay, "_sai", False)
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)      # proto 0, like uvicorn's own bind
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    cli = socket.create_connection(srv.getsockname())
    acc, _ = srv.accept()
    try:
        assert acc.proto == 0
        assert not acc.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY)
        be._set_nodelay(acc)
        assert acc.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY)
        u = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        be._set_nodelay(u)                                    # not TCP: left alone, no error
        u.close()
    finally:
        for s in (acc, cli, srv):
            s.close()


def test_nodelay_keeps_keepalive_requests_fast():
    """End to end: a real uvicorn with --workers 2 serving this app's /api/health; the 2nd..5th requests on one
    kept-alive connection must not take the ~40 ms delayed-ACK stall."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = {**os.environ, "SAI_PLATFORM_INPROC_WORKERS": "0", "SAI_PLATFORM_SIM_BOARDS": "0",
           "SAI_PLATFORM_DATA": tempfile.mkdtemp(prefix="sainodelay-"), "NO_PROXY": "*", "no_proxy": "*"}
    env.pop("SAI_PLATFORM_DB_URL", None)
    p = subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.app:app", "--port", str(port), "--workers", "2",
                          "--log-level", "warning"], cwd=ROOT, env=env, stdout=subprocess.DEVNULL,
                         stderr=subprocess.PIPE)
    try:
        import httpx
        with httpx.Client(base_url=f"http://127.0.0.1:{port}", timeout=10, trust_env=False) as c:
            for _ in range(120):
                try:
                    if c.get("/api/health").status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.5)
            else:
                pytest.fail("uvicorn did not start: " + p.stderr.read1(4000).decode(errors="replace"))
            times = []
            for _ in range(6):
                t = time.perf_counter()
                assert c.get("/api/health").status_code == 200
                times.append(time.perf_counter() - t)
        assert sorted(times)[len(times) // 2] < 0.030, times
    finally:
        p.terminate()
        try:
            p.wait(15)
        except subprocess.TimeoutExpired:
            p.kill()


# ---- rate limiter -----------------------------------------------------------------------------------------------
def test_rate_limit_stays_exact_under_parallel_requests(monkeypatch):
    monkeypatch.setenv("SAI_PLATFORM_RATE_LIMITS", "login=7/60")
    subject = "10.22.0." + str(uuid.uuid4().int % 250)
    results, lock = [], threading.Lock()

    def go():
        w = ratelimit.hit("login", subject)
        with lock:
            results.append(w)
    ths = [threading.Thread(target=go) for _ in range(20)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    assert results.count(None) == 7
    assert all(isinstance(w, int) and 1 <= w <= 60 for w in results if w is not None)
    assert ratelimit.count(f"login:{subject}", 60)[0] == 7


def test_rate_limit_waiters_of_one_key_hold_no_db_connection(monkeypatch):
    """Requests of one key queue on a process lock first; only the one at the head holds a database connection."""
    monkeypatch.setenv("SAI_PLATFORM_RATE_LIMITS", "login=1000/60")
    key_subject = "10.22.1.1"
    kl = ratelimit._local(f"login:{key_subject}")
    assert ratelimit._local(f"login:{key_subject}") is kl
    opened, real_conn = [], db.conn

    ths = [threading.Thread(target=ratelimit.hit, args=("login", key_subject)) for _ in range(5)]

    def counting_conn():
        if threading.current_thread() in ths:                 # only these waiters (other tests' background threads
            opened.append(1)                                  # may use the database meanwhile)
        return real_conn()
    monkeypatch.setattr(db, "conn", counting_conn)
    kl.lock.acquire()                                         # the head of the queue is "busy"
    try:
        for t in ths:
            t.start()
        time.sleep(0.3)
        assert opened == []                                   # nobody waits inside a connection
    finally:
        kl.lock.release()
    for t in ths:
        t.join()
    assert len(opened) >= 5
    del kl
    import gc
    gc.collect()
    assert f"login:{key_subject}" not in ratelimit._key_locks     # no unbounded growth per key


def test_rate_limit_retry_after_when_over(monkeypatch):
    monkeypatch.setenv("SAI_PLATFORM_RATE_LIMITS", "export=2/30")
    who = uuid.uuid4().hex
    assert ratelimit.hit("export", who) is None and ratelimit.hit("export", who) is None
    w = ratelimit.hit("export", who)
    assert 1 <= w <= 30
    assert ratelimit.count(f"export:{who}", 30)[0] == 2               # the refused request is not counted


# ---- metering reads ---------------------------------------------------------------------------------------------
def test_by_project_and_totals_many_batch_correctly():
    o1, o2 = (auth.create_org("Batch " + uuid.uuid4().hex[:6], "standard")["id"] for _ in range(2))
    period = metering.current_period()
    pids = []
    with db.conn() as c:
        for k in range(3):
            pid = "prj_" + uuid.uuid4().hex[:8]
            pids.append(pid)
            c.execute("INSERT INTO projects (id, name, created, org_id) VALUES (?,?,?,?)", (pid, f"P{k}", time.time(), o1))
    for k, pid in enumerate(pids):
        metering.record(o1, "job_cpu_seconds", 10.0 * (k + 1), f"t22:{pid}", project_id=pid)
    metering.record(o1, "job_cpu_seconds", 1.0, "t22:none:" + o1)
    metering.record(o2, "board_minutes", 2.5, "t22:b:" + o2, dim="physical")
    rows = metering.by_project(o1, period)
    names = {r["project_id"]: r["name"] for r in rows}
    assert [names[p] for p in pids] == ["P0", "P1", "P2"] and names[None].startswith("Not tied")
    assert rows[0]["project_id"] == pids[2]                   # most CPU first
    many = metering.totals_many([o1, o2, o1], period)
    assert set(many) == {o1, o2}
    for o in (o1, o2):
        assert many[o] == metering.totals(o, period)


# ---- knobs and caps ---------------------------------------------------------------------------------------------
def test_pool_and_thread_knobs_parse():
    code = ("from backend import config as c; print(c.DB_POOL, c.DB_POOL_MIN, c.DB_POOL_TIMEOUT_S, c.DB_POOL_MAX_IDLE_S,"
            " c.DB_POOL_MAX_LIFETIME_S, c.DB_STATEMENT_TIMEOUT_MS, c.DB_RETRY_AFTER_S, c.API_THREADS)")
    env = {**os.environ, "SAI_PLATFORM_DB_POOL": "6", "SAI_PLATFORM_DB_POOL_MIN": "9",
           "SAI_PLATFORM_DB_POOL_TIMEOUT": "2.5", "SAI_PLATFORM_DB_POOL_MAX_IDLE": "bad",
           "SAI_PLATFORM_DB_POOL_MAX_LIFETIME": "5", "SAI_PLATFORM_DB_STATEMENT_TIMEOUT_MS": "15000",
           "SAI_PLATFORM_DB_RETRY_AFTER": "4", "SAI_PLATFORM_API_THREADS": "24"}
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True,
                         timeout=60).stdout.split()
    # min capped at the pool size, a bad value keeps the default, lifetime has a floor of 60 s
    assert out == ["6", "6", "2.5", "600.0", "60.0", "15000", "4", "24"], out


def test_job_list_is_capped_whatever_the_client_asks():
    o = auth.create_org("Cap " + uuid.uuid4().hex[:6], "standard")
    nu = auth.create_user(o["id"], uuid.uuid4().hex[:8] + "@cap.test", "C", "engineer", "cap-pass-1234")
    now = time.time()
    with db.conn() as c:
        for k in range(60):
            c.execute("INSERT INTO jobs (id, kind, status, created, updated, org_id, params) VALUES (?,?,?,?,?,?,?)",
                      (f"job_cap_{uuid.uuid4().hex[:10]}", "ingest", "succeeded", now - k, now - k, o["id"], "{}"))
    c = TestClient(app, raise_server_exceptions=False)
    c.headers["Authorization"] = "Bearer " + auth.new_session(nu["id"])
    r = c.get("/api/jobs?limit=100000")          # honoured up to jobqueue.LIST_MAX (200): all 60 here
    assert r.status_code == 200 and len(r.json()) == 60
    assert len(c.get("/api/jobs").json()) == 50   # the default page
    created = [j["created"] for j in r.json()]
    assert created == sorted(created, reverse=True)


def test_seed_and_load_tools_have_their_options():
    for tool, needles in (("tools/seed_scale.py", ("seed", "claim-bench", "--skip-locked", "--accounts")),
                          ("tools/load_test.py", ("--accounts", "codes", "Retry-After"))):
        h = subprocess.run([sys.executable, tool, "--help"], cwd=ROOT, capture_output=True, text=True, timeout=60)
        assert h.returncode == 0, h.stderr
        src = (ROOT / tool).read_text()
        for n in needles:
            assert n in src, (tool, n)


def test_seed_tool_on_sqlite_small(tmp_path):
    """The seeding tool works on SQLite too (small volume) and leaves only finished jobs: no worker picks anything."""
    env = {**os.environ, "SAI_PLATFORM_DATA": str(tmp_path), "SAI_PLATFORM_RATE_LIMITS": "0"}
    env.pop("SAI_PLATFORM_DB_URL", None)
    acc = tmp_path / "acc.csv"
    p = subprocess.run([sys.executable, "tools/seed_scale.py", "seed", "--orgs", "3", "--users-per-org", "2",
                        "--datasets", "10", "--jobs", "60", "--hil-runs", "5", "--usage-events", "20", "--audit", "5",
                        "--accounts", str(acc)], cwd=ROOT, env=env, capture_output=True, text=True, timeout=120)
    assert p.returncode == 0, p.stderr[-2000:]
    assert len(acc.read_text().splitlines()) == 6
    c = sqlite3.connect(tmp_path / "platform.sqlite3")
    try:
        assert c.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 60
        assert c.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running')").fetchone()[0] == 0
        assert c.execute("SELECT COUNT(*) FROM job_logs").fetchone()[0] == 300
    finally:
        c.close()
