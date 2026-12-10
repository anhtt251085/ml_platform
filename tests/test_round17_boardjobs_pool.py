"""Round 17: board runs as jobs (a 'preparing' run whose compile runs on the job queue, not in the API request) and
database connection reuse (SQLite per-thread connections, a bounded PostgreSQL pool, one-query auth)."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
import uuid
from pathlib import Path

os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))
os.environ.setdefault("SAI_PLATFORM_ADMIN_EMAIL", "admin@test.local")
os.environ.setdefault("SAI_PLATFORM_ADMIN_PASSWORD", "admin-pass-123")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from fastapi import HTTPException  # noqa: E402

from backend import auth, boards, config, db, jobqueue, pipeline, sai_engine  # noqa: E402

db.init()
with db.exclusive("bootstrap"):
    auth.bootstrap()


def _uid(prefix: str) -> str:
    return f"{prefix}{uuid.uuid4().hex[:8]}"


def _admin_token() -> tuple[dict, str]:
    with db.conn() as c:
        uid = c.execute("SELECT id FROM users WHERE email=?",
                        (os.environ["SAI_PLATFORM_ADMIN_EMAIL"].lower(),)).fetchone()[0]
    return auth.user(uid), auth.new_session(uid)


def _train_job(org_id: str) -> str:
    """A finished training job selected for cortex-m7 with a plan for md6605 (a board run there needs a compile)."""
    jid = _uid("job_r17")
    jd = config.DATA_DIR / "jobs" / jid
    jd.mkdir(parents=True)
    (jd / "model.onnx").write_bytes(b"onnx")
    np.savez(jd / "hil_vectors.npz", x=np.zeros((2, 4), np.int8), expected=np.zeros((2, 3), np.int8))
    cand = {"id": "c2", "target": "md6605", "objective": "min-ram", "plan_name": "p1", "candidate_id": "k1",
            "plan_digest": "GUESS", "latency": {"cycles": 10, "ms": 0.1, "evidence": "heuristic"}, "stack": 64}
    own = {**cand, "id": "c1", "target": "cortex-m7", "objective": "fast", "plan_digest": "OWN"}
    res = {"selected": {"target": "cortex-m7", "size": "tiny", "id": "c1", "objective": "fast"},
           "variants": [{"size": "tiny", "summary": {"macs": 100}, "plans": {"candidates": [own, cand]}}],
           "selected_model_path": str(jd / "model.onnx")}
    with db.conn() as c:
        c.execute("INSERT INTO jobs (id, kind, status, stages, params, result, created, updated, attempts,"
                  " cancel_requested, priority, progress, org_id) VALUES (?,?,?,?,?,?,?,?,0,0,0,1,?)",
                  (jid, "train", "succeeded", "[]", "{}", json.dumps(res), db.now(), db.now(), org_id))
    return jid


def _board(target: str = "md6605") -> tuple[dict, str, str]:
    agent, token = auth.create_agent(_uid("lab-r17-"))
    bid = _uid("R17-")
    boards.register(agent["id"], [{"id": bid, "target": target}])
    return agent, token, bid


def _prepared(rid: str, timeout: float = 60) -> dict:
    """Wait until a 'preparing' run leaves that state, running build jobs here when no worker has taken them."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        run = boards.get_run(rid)
        if run["status"] != "preparing":
            return run
        job = jobqueue.claim("test-r17", ["boardprep"])
        if job:
            jobqueue._run(job["id"], job["kind"], job["params"] or {}, worker="test-r17")
        else:
            time.sleep(0.05)
    raise AssertionError(f"run {rid} still preparing after {timeout} s")

def _job_ended(jid: str, timeout: float = 30.0) -> dict:
    """The build job marks the run first and records its own end right after: on a loaded machine a test can look
    in between, so wait until the job itself has ended."""
    deadline = time.time() + timeout
    job = pipeline.get(jid)
    while job["status"] not in ("succeeded", "failed", "cancelled") and time.time() < deadline:
        time.sleep(0.05)
        job = pipeline.get(jid)
    return job



def _insert_job(status: str, error: str | None = None) -> str:
    """A boardprep job no worker will take (written directly in its final or running state)."""
    jid = _uid("job_r17j")
    with db.conn() as c:
        c.execute("INSERT INTO jobs (id, kind, status, stages, params, error, created, updated, worker, attempts,"
                  " cancel_requested, priority, progress) VALUES (?,?,?,?,?,?,?,?,?,1,0,0,0)",
                  (jid, "boardprep", status, "[]", "{}", error, db.now(), db.now(), "w-r17-held"))
    return jid


def _fake_compile(calls: list, delay: float = 0.0, fail: str | None = None):
    def compile_build(model, target, objective, out, plan=None, candidate=None):
        calls.append((target, objective, plan, candidate))
        time.sleep(delay)
        if fail:
            raise sai_engine.SaiFailure(fail) if hasattr(sai_engine, "SaiFailure") else RuntimeError(fail)
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "manifest.json").write_text(json.dumps({"plan_digest": f"pd-{target}-{objective}-{plan}"}))
        return {}
    return compile_build


@pytest.fixture()
def api():
    from fastapi.testclient import TestClient
    from backend.app import app
    u, token = _admin_token()
    c = TestClient(app)                      # no lifespan: this test drives the build job itself (or a worker does)
    c.headers["Authorization"] = f"Bearer {token}"
    return c, u


# ---- board runs as jobs -------------------------------------------------------------------------------------------
def test_board_run_request_returns_at_once_and_the_run_becomes_queued(api, monkeypatch):
    c, u = api
    calls: list = []
    monkeypatch.setattr(sai_engine, "compile_build", _fake_compile(calls, delay=3.0))
    jid = _train_job(u["org_id"])
    agent, token, bid = _board()
    t0 = time.perf_counter()
    r = c.post("/api/boards/runs", json={"job_id": jid, "target": "md6605", "board_id": bid})
    took = time.perf_counter() - t0
    assert r.status_code == 200, r.text
    run = r.json()
    assert took < 1.5 and run["status"] == "preparing"          # the 2 s compile is not in the request
    assert run["request"]["build_dir"] is None and run["request"]["prep_job"]
    # a preparing run is open: no second run of the project, and agents get nothing yet
    again = c.post("/api/boards/runs", json={"job_id": jid, "target": "md6605", "board_id": bid})
    assert again.status_code == 409 and run["id"] in again.text
    assert any(x["id"] == run["id"] for x in boards.open_runs(job_id=jid))
    if boards.get_run(run["id"])["status"] == "preparing":
        assert boards.claim(agent["id"]) is None
        pk = c.get(f"/api/agent/runs/{run['id']}/package", headers={"Authorization": f"Bearer {token}"})
        assert pk.status_code == 409
    done = _prepared(run["id"])
    assert done["status"] == "queued"
    assert done["request"]["plan_digest"] == "pd-md6605-min-ram-p1"          # the digest of what was built
    assert Path(done["request"]["build_dir"]).name.startswith("hil_build_md6605_")
    assert calls == [("md6605", "min-ram", "p1", "k1")]
    # the job queues the run and then finishes: wait for it to end (a loaded machine can be between the two)
    prep = _job_ended(run["request"]["prep_job"])
    assert prep["kind"] == "boardprep" and prep["status"] == "succeeded" and prep["result"]["queued"] is True
    got = boards.claim(agent["id"])
    assert got["id"] == run["id"] and got["status"] == "running"
    seen = boards.agent_view(got)["request"]
    assert "prep_job" not in seen and "build_dir" not in seen and "expected_outputs" not in seen
    # the build is cached: the next run of that target is queued at once, without a job
    boards.complete(run["id"], {"ok": True, "outputs": [[0, 0, 0], [0, 0, 0]]})
    nxt = c.post("/api/boards/runs", json={"job_id": jid, "target": "md6605", "board_id": bid}).json()
    assert nxt["status"] == "queued" and len(calls) == 1
    with db.conn() as con:
        con.execute("UPDATE hil_runs SET status='failed' WHERE id=?", (nxt["id"],))


def test_own_target_runs_are_queued_without_a_build_job(api, monkeypatch):
    c, u = api
    calls: list = []
    monkeypatch.setattr(sai_engine, "compile_build", _fake_compile(calls))
    jid = _train_job(u["org_id"])
    (config.DATA_DIR / "jobs" / jid / "build").mkdir()
    _, _, bid = _board("cortex-m7")
    run = pipeline.start_board_run(jid, None, bid, u["org_id"])
    try:
        assert run["status"] == "queued" and run["target"] == "cortex-m7" and calls == []
        assert "prep_job" not in run["request"] and run["request"]["build_dir"].endswith("/build")
    finally:
        with db.conn() as con:
            con.execute("UPDATE hil_runs SET status='failed' WHERE id=?", (run["id"],))


def test_claim_never_hands_out_a_preparing_run():
    agent, _, bid = _board()
    run = boards.request_run("job_r17p", "md6605", bid, {"prep_job": "job_none"}, status="preparing")
    assert run["status"] == "preparing"
    assert boards.claim(agent["id"]) is None
    assert boards.mark_queued(run["id"], {**run["request"], "build_dir": "/x"})
    assert not boards.mark_queued(run["id"], run["request"])          # only from 'preparing'
    got = boards.claim(agent["id"])
    assert got["id"] == run["id"] and got["request"]["build_dir"] == "/x"
    with pytest.raises(ValueError):
        boards.request_run("job_r17p", "md6605", bid, {}, status="running")


def test_a_failing_compile_fails_the_run_with_the_error(api, monkeypatch):
    c, u = api
    calls: list = []
    monkeypatch.setattr(sai_engine, "compile_build", _fake_compile(calls, fail="operator Foo not supported"))
    jid = _train_job(u["org_id"])
    _, _, bid = _board()
    run = c.post("/api/boards/runs", json={"job_id": jid, "target": "md6605", "board_id": bid}).json()
    assert run["status"] == "preparing"
    done = _prepared(run["id"])
    assert done["status"] == "failed" and "operator Foo not supported" in done["result"]["error"]
    assert done["result"]["ok"] is False
    assert _job_ended(run["request"]["prep_job"])["status"] == "failed"     # the job fails the run, then ends
    assert not boards.open_runs(job_id=jid)                           # the project can request a new run
    monkeypatch.setattr(sai_engine, "compile_build", _fake_compile(calls))
    again = c.post("/api/boards/runs", json={"job_id": jid, "target": "md6605", "board_id": bid})
    assert again.status_code == 200 and again.json()["status"] == "preparing"
    assert _prepared(again.json()["id"])["status"] == "queued"
    with db.conn() as con:
        con.execute("UPDATE hil_runs SET status='failed' WHERE id=?", (again.json()["id"],))


def test_a_cancelled_build_job_fails_the_run():
    _, _, bid = _board()
    prep = _insert_job("cancelled", "cancelled before start")
    run = boards.request_run("job_r17c", "md6605", bid, {"prep_job": prep}, status="preparing")
    boards.reap_runs()
    run = boards.get_run(run["id"])
    assert run["status"] == "failed" and "cancelled" in run["result"]["error"]


def test_stale_preparing_runs_are_reaped():
    now = db.now()
    agent, _, bid = _board()

    def prep(job: str) -> dict:
        return boards.request_run("job_r17s", "md6605", bid, {"prep_job": job}, status="preparing")
    orphan, young_orphan = prep(_uid("job_missing")), prep(_uid("job_missing"))
    lost = prep(_insert_job("failed", "worker lost twice"))
    waiting = _insert_job("running")
    timed_out = prep(waiting)
    alive = prep(_insert_job("running"))
    with db.conn() as c:
        c.execute("UPDATE hil_runs SET created=? WHERE id=?", (now - boards.PREP_ORPHAN_S - 5, orphan["id"]))
        c.execute("UPDATE hil_runs SET created=? WHERE id=?", (now - boards.PREP_TIMEOUT_S - 5, timed_out["id"]))
    try:
        boards.reap_runs()
        st = {k: boards.get_run(r["id"]) for k, r in
              {"orphan": orphan, "young": young_orphan, "lost": lost, "timed_out": timed_out, "alive": alive}.items()}
        assert st["orphan"]["status"] == "failed" and "never queued" in st["orphan"]["result"]["error"]
        assert st["young"]["status"] == "preparing"                   # within the grace period
        assert st["lost"]["status"] == "failed" and "worker lost twice" in st["lost"]["result"]["error"]
        assert st["timed_out"]["status"] == "failed" and "not built within" in st["timed_out"]["result"]["error"]
        with db.conn() as c:                                          # its build is no longer wanted
            assert c.execute("SELECT cancel_requested FROM jobs WHERE id=?", (waiting,)).fetchone()[0] == 1
        assert st["alive"]["status"] == "preparing"
        assert boards.claim(agent["id"]) is None
    finally:
        with db.conn() as c:
            c.execute("UPDATE hil_runs SET status='failed' WHERE id IN (?,?)", (young_orphan["id"], alive["id"]))
            c.execute("UPDATE jobs SET status='cancelled' WHERE worker='w-r17-held' AND status='running'")


def test_run_boardprep_leaves_a_run_that_is_no_longer_preparing(monkeypatch):
    calls: list = []
    monkeypatch.setattr(sai_engine, "compile_build", _fake_compile(calls))
    run = boards.request_run("job_r17n", "md6605", None, {}, status="preparing")
    boards.fail_preparing(run["id"], "reset")
    ctx = jobqueue.Ctx(_uid("job_ctx"), "boardprep")
    out = {}
    ctx.result = out.update
    pipeline.run_boardprep(ctx, {"run_id": run["id"], "job_id": "job_r17n", "target": "md6605", "objective": "fast"})
    assert out == {"run_id": run["id"], "queued": False} and calls == []
    assert boards.get_run(run["id"])["status"] == "failed"


# ---- connection reuse ---------------------------------------------------------------------------------------------
def _conn_id(c) -> object:
    if db.postgres():
        return c.execute("SELECT pg_backend_pid()").fetchone()[0]
    return id(c)


def test_connections_are_reused_and_bounded():
    seen = set()
    for _ in range(30):
        with db.conn() as c:
            seen.add(_conn_id(c))
    if db.postgres():
        assert 1 <= len(seen) <= config.DB_POOL
        stats = db._pool().get_stats()
        assert stats["pool_max"] == config.DB_POOL
    else:
        assert len(seen) == 1                                          # one connection per thread


def test_commit_on_success_rollback_on_error_and_nested_blocks():
    k1, k2, k3 = _uid("r17-ok-"), _uid("r17-err-"), _uid("r17-nested-")
    with db.conn() as c:
        c.execute("INSERT INTO settings (key, value) VALUES (?,?)", (k1, "1"))
    with pytest.raises(RuntimeError):
        with db.conn() as c:
            c.execute("INSERT INTO settings (key, value) VALUES (?,?)", (k2, "1"))
            raise RuntimeError("boom")
    with pytest.raises(RuntimeError):
        with db.conn() as outer:
            with db.conn() as inner:                                   # its own connection and transaction
                assert _conn_id(inner) != _conn_id(outer)
                inner.execute("INSERT INTO settings (key, value) VALUES (?,?)", (k3, "1"))
            raise RuntimeError("outer fails")
    with db.conn() as c:
        keys = {r[0] for r in c.execute("SELECT key FROM settings WHERE key IN (?,?,?)", (k1, k2, k3))}
        assert keys == {k1, k3}
        c.execute("DELETE FROM settings WHERE key IN (?,?)", (k1, k3))
    with db.conn() as c:                                               # the connection is usable after an error
        assert c.execute("SELECT 1").fetchone()[0] == 1


def test_an_unfinished_cursor_does_not_pin_an_old_snapshot():
    keys = [_uid("r17-snap-") for _ in range(3)]
    with db.conn() as c:
        for k in keys:
            c.execute("INSERT INTO settings (key, value) VALUES (?,?)", (k, "0"))
    with db.conn() as c:
        cur = c.execute("SELECT key FROM settings WHERE key IN (?,?,?)", keys)
        cur.fetchone()                                                 # two rows left unread
    if not db.postgres():
        with pytest.raises(Exception):                                 # closed when the block ended
            cur.fetchone()
    other = _uid("r17-snap-")

    def write():
        with db.conn() as c2:
            c2.execute("INSERT INTO settings (key, value) VALUES (?,?)", (other, "1"))
    t = threading.Thread(target=write)
    t.start()
    t.join()
    with db.conn() as c:                                               # this thread sees the other thread's commit
        assert c.execute("SELECT value FROM settings WHERE key=?", (other,)).fetchone()[0] == "1"
        c.execute("DELETE FROM settings WHERE key IN (?,?,?,?)", (*keys, other))


def test_concurrent_writers_and_readers():
    key = _uid("r17-n-")
    with db.conn() as c:
        c.execute("CREATE TABLE IF NOT EXISTS r17_counter (k TEXT PRIMARY KEY, n INTEGER)")
    with db.conn() as c:
        c.execute("INSERT INTO r17_counter (k, n) VALUES (?, 0)", (key,))
    errors: list = []
    threads_n, per = 2 * config.DB_POOL + 4, 25          # more threads than pool slots: they wait, none fails

    def work(i):
        try:
            for n in range(per):
                with db.conn() as c:
                    c.execute("UPDATE r17_counter SET n = n + 1 WHERE k=?", (key,))
                    if n % 5 == 0:
                        c.execute("SELECT COUNT(*) FROM settings").fetchone()
                with db.conn() as c:
                    assert c.execute("SELECT n FROM r17_counter WHERE k=?", (key,)).fetchone()[0] >= 1
        except Exception as e:                           # noqa: BLE001
            errors.append(repr(e))
    ts = [threading.Thread(target=work, args=(i,)) for i in range(threads_n)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(120)
    assert not errors, errors[:3]
    with db.conn() as c:
        assert c.execute("SELECT n FROM r17_counter WHERE k=?", (key,)).fetchone()[0] == threads_n * per
        c.execute("DELETE FROM r17_counter WHERE k=?", (key,))
    if db.postgres():
        assert db._pool().get_stats()["pool_size"] <= config.DB_POOL


class _Req:
    cookies: dict = {}


def test_auth_current_is_one_query(monkeypatch):
    u, token = _admin_token()
    real, n = db.conn, {"c": 0}

    me_thread = threading.get_ident()

    def counting():                        # this thread only (workers / labs of other tests may run meanwhile)
        if threading.get_ident() == me_thread:
            n["c"] += 1
        return real()
    monkeypatch.setattr(db, "conn", counting)
    me = auth.current(_Req(), f"Bearer {token}")
    assert n["c"] == 1
    assert me["id"] == u["id"] and me["org"]["id"] == u["org_id"] and me["org"]["tier"] and me["token"] == token
    assert set(me) >= {"id", "org_id", "email", "name", "role", "created", "disabled", "org", "staff"}
    monkeypatch.setattr(db, "conn", real)
    with pytest.raises(HTTPException) as e:
        auth.current(_Req(), "Bearer not-a-session")
    assert e.value.status_code == 401 and "expired" in e.value.detail
    other = auth.create_user(u["org_id"], f"{_uid('r17')}@test.local", "R17", "engineer", "pass-word-17")
    tok = auth.new_session(other["id"])
    with db.conn() as c:
        c.execute("UPDATE users SET disabled=1 WHERE id=?", (other["id"],))
    with pytest.raises(HTTPException) as e:
        auth.current(_Req(), f"Bearer {tok}")
    assert e.value.status_code == 401 and "disabled" in e.value.detail
    with db.conn() as c:
        c.execute("DELETE FROM users WHERE id=?", (other["id"],))
    with pytest.raises(HTTPException) as e:                           # a session whose user is gone
        auth.current(_Req(), f"Bearer {tok}")
    assert e.value.status_code == 401
