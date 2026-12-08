"""Regression tests for the December 2026 review fixes: jobs, pipeline, board farm and firmware
(H1, H2, H3, M7, M9, M10, M11, M12, M13, the lows of that area, job_logs uniqueness)."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import sqlite3
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))
os.environ.setdefault("SAI_PLATFORM_ADMIN_EMAIL", "admin@test.local")
os.environ.setdefault("SAI_PLATFORM_ADMIN_PASSWORD", "admin-pass-123")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from backend import auth, boards, config, db, jobqueue, pipeline, sai_engine  # noqa: E402

db.init()

ROOT = Path(__file__).resolve().parents[1]


def _uid(prefix: str) -> str:
    return f"{prefix}{uuid.uuid4().hex[:8]}"


def _clear_queued_runs():
    """Runs left queued by other tests must not be claimed by this file's agents."""
    with db.conn() as c:
        c.execute("UPDATE hil_runs SET status='failed' WHERE status='queued'")


@pytest.fixture
def quiet_labs():
    """The in-process simulated / emulated labs (started by other tests' app startup) keep polling: take their
    boards out of service while a test hands out "any board" runs."""
    agents = (boards.SimulatedAgent.AGENT, boards.EmulatedAgent.AGENT)
    with db.conn() as c:
        before = [(r[0], r[1]) for r in c.execute("SELECT id, status FROM boards WHERE agent_id IN (?,?)", agents)]
        c.execute("UPDATE boards SET status='maintenance' WHERE agent_id IN (?,?)", agents)
    yield
    with db.conn() as c:
        for bid, st in before:
            c.execute("UPDATE boards SET status=? WHERE id=?", (st if st != "busy" else "idle", bid))


# ---- H1: agents never see the expected outputs; the board row decides physical / emulated / simulated ------------
def test_agent_poll_strips_server_only_fields():
    from fastapi.testclient import TestClient
    from backend.app import app
    _clear_queued_runs()
    agent, token = auth.create_agent(_uid("lab-h1-"))
    bid = _uid("H1-")
    boards.register(agent["id"], [{"id": bid, "target": "md6605"}])
    run = boards.request_run("job_h1", "md6605", bid, {"expected_outputs": [[1, 2]], "build_dir": "/srv/x",
                                                       "model_path": "/srv/m.onnx", "forecaster_dir": "/srv/f",
                                                       "objective": "fast", "macs": 10})
    c = TestClient(app)                     # no lifespan: no in-process workers or simulated labs
    got = c.post("/api/agent/poll", json={}, headers={"Authorization": f"Bearer {token}"}).json()["run"]
    assert got["id"] == run["id"]
    for k in ("expected_outputs", "build_dir", "model_path", "forecaster_dir"):
        assert k not in got["request"]
    assert got["request"]["objective"] == "fast" and got["request"]["macs"] == 10
    # the server still has them for the check
    assert boards.get_run(run["id"])["request"]["expected_outputs"] == [[1, 2]]


def _calibration_rows(rid: str) -> int:
    with db.conn() as c:
        return c.execute("SELECT COUNT(*) FROM calibration WHERE run_id=?", (rid,)).fetchone()[0] + \
            c.execute("SELECT COUNT(*) FROM measurements WHERE run_id=?", (rid,)).fetchone()[0]


def test_complete_takes_the_board_kind_from_the_registration_not_the_result():
    _clear_queued_runs()
    req = {"expected_outputs": [[1, 2]], "macs": 1000, "objective": "fast", "plan_digest": "pd_h1"}
    # a simulated board whose agent claims a real run: never calibration evidence
    sim_agent, sim_bid = _uid("lab-sim-"), _uid("SIMB-")
    boards.register(sim_agent, [{"id": sim_bid, "target": "md6605"}], simulated=True)
    run = boards.request_run("job_h1b", "md6605", sim_bid, req)
    assert boards.claim(sim_agent)["id"] == run["id"]
    r = boards.complete(run["id"], {"ok": True, "simulated": False, "emulated": False, "outputs": [[1, 2]],
                                    "cycles": 5000}, agent_id=sim_agent)
    assert r["status"] == "succeeded" and r["result"]["simulated"] is True and r["result"]["board_kind"] == "simulated"
    assert _calibration_rows(run["id"]) == 0
    # an emulated board (info.emulated) likewise
    emu_agent, emu_bid = _uid("lab-emu-"), _uid("EMUB-")
    boards.register(emu_agent, [{"id": emu_bid, "target": "md6605", "emulated": True}])
    run = boards.request_run("job_h1c", "md6605", emu_bid, req)
    assert boards.claim(emu_agent)["id"] == run["id"]
    r = boards.complete(run["id"], {"ok": True, "outputs": [[1, 2]], "cycles": 5000}, agent_id=emu_agent)
    assert r["result"]["emulated"] is True and _calibration_rows(run["id"]) == 0
    # a physical board is evidence even if its agent says "simulated"
    phy_agent, phy_bid = _uid("lab-phy-"), _uid("PHYB-")
    boards.register(phy_agent, [{"id": phy_bid, "target": "md6605"}])
    run = boards.request_run("job_h1d", "md6605", phy_bid, req)
    assert boards.claim(phy_agent)["id"] == run["id"]
    r = boards.complete(run["id"], {"ok": True, "simulated": True, "outputs": [[1, 2]], "cycles": 5000},
                        agent_id=phy_agent)
    assert r["result"]["simulated"] is False and r["result"]["board_kind"] == "physical"
    assert _calibration_rows(run["id"]) == 2                # calibration + measurements
    with db.conn() as c:                                   # keep the global calibration clean for later tests
        c.execute("DELETE FROM calibration WHERE run_id=?", (run["id"],))
        c.execute("DELETE FROM measurements WHERE run_id=?", (run["id"],))


# ---- M7: partner-hosted agents only get runs that target their boards ---------------------------------------------
def test_partner_agent_only_gets_runs_for_its_own_boards(quiet_labs):
    _clear_queued_runs()
    partner, _ = auth.create_agent(_uid("partner-lab-"), partner="acme")
    pbid = _uid("PB-")
    boards.register(partner["id"], [{"id": pbid, "target": "md6605"}])
    any_board = boards.request_run("job_m7", "md6605", None, {"expected_outputs": [[0]]}, org_id="org_customer")
    assert boards.claim(partner["id"]) is None              # a customer's "any board" run never goes to a partner
    targeted = boards.request_run("job_m7b", "md6605", pbid, {}, org_id="org_customer")
    assert boards.claim(partner["id"])["id"] == targeted["id"]
    own, own_bid = _uid("lab-own-"), _uid("OWN-")
    boards.register(own, [{"id": own_bid, "target": "md6605"}])
    assert boards.claim(own)["id"] == any_board["id"]       # the platform's own lab takes it


# ---- H3: claim is conditional on the run still being queued --------------------------------------------------------
def test_claim_skips_a_run_taken_by_another_agent_meanwhile(monkeypatch, quiet_labs):
    _clear_queued_runs()
    agent, bid = _uid("lab-h3-"), _uid("H3-")
    boards.register(agent, [{"id": bid, "target": "md6605"}])
    first = boards.request_run("job_h3a", "md6605", None, {})
    time.sleep(0.01)
    second = boards.request_run("job_h3b", "md6605", None, {})
    real_conn = db.conn
    state = {"raced": False}

    class _Proxy:
        def __init__(self, c):
            self._c = c

        def execute(self, sql, *args):
            cur = self._c.execute(sql, *args)
            if not state["raced"] and sql.startswith("SELECT * FROM hil_runs WHERE status='queued'"):
                rows = cur.fetchall()
                state["raced"] = True               # another agent's claim of the oldest run lands right now
                if db.postgres():                   # another connection: a separate PostgreSQL session
                    import psycopg
                    with psycopg.connect(config.DB_URL, autocommit=True) as other:
                        other.execute("UPDATE hil_runs SET status='running', board_id='OTHER-BOARD' WHERE id=%s",
                                      (first["id"],))
                else:
                    other = sqlite3.connect(config.DB_PATH, timeout=30)
                    other.execute("UPDATE hil_runs SET status='running', board_id='OTHER-BOARD' WHERE id=?",
                                  (first["id"],))
                    other.commit()
                    other.close()

                class _Rows:
                    def fetchall(self_inner):
                        return rows
                return _Rows()
            return cur

        def __getattr__(self, k):
            return getattr(self._c, k)

    @contextlib.contextmanager
    def conn():
        with real_conn() as c:
            yield _Proxy(c)

    monkeypatch.setattr(boards.db, "conn", conn)
    got = boards.claim(agent)
    monkeypatch.setattr(boards.db, "conn", real_conn)
    assert state["raced"] and got["id"] == second["id"]
    assert boards.get_run(first["id"])["board_id"] == "OTHER-BOARD"     # not overwritten
    assert boards.get_run(second["id"])["board_id"] == bid
    b = next(x for x in boards.list_boards() if x["id"] == bid)
    assert b["status"] == "busy"


# ---- H2 / M13: heartbeat, ownership-conditional final writes, cancelled stages, requeue at start ---------------------
def _insert_job(kind="devboard", status="running", worker="w-test", updated=None, attempts=1) -> str:
    jid = _uid("job_t")
    stages = [{"key": k, "title": t, "status": "pending"} for k, t in jobqueue.STAGES[kind]]
    with db.conn() as c:
        c.execute("INSERT INTO jobs (id, kind, status, stages, params, created, updated, worker, attempts,"
                  " cancel_requested, priority, progress) VALUES (?,?,?,?,?,?,?,?,?,0,0,0)",
                  (jid, kind, status, json.dumps(stages), "{}", db.now(), updated if updated is not None else db.now(),
                   worker, attempts))
    return jid


def _job_row(jid):
    with db.conn() as c:
        return db.row(c.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone())


def test_heartbeat_keeps_a_long_silent_job_alive(monkeypatch):
    monkeypatch.setattr(jobqueue, "HEARTBEAT_S", 0.05)
    old = db.now() - 10_000
    jid = _insert_job(updated=old)
    seen = {}

    def silent_runner(ctx, p):          # a long compile: no log line, no stage change
        time.sleep(0.4)
        seen["updated"] = _job_row(ctx.id)["updated"]
        jobqueue.requeue_stale()        # another worker's reaper runs meanwhile
        seen["status"] = _job_row(ctx.id)["status"]

    monkeypatch.setattr(pipeline, "run_devboard", silent_runner)
    jobqueue._run(jid, "devboard", {}, worker="w-test")
    assert seen["updated"] > old + 9_000 and seen["status"] == "running"
    assert _job_row(jid)["status"] == "succeeded"


def test_final_status_is_not_written_over_a_job_taken_over_elsewhere(monkeypatch):
    jid = _insert_job()

    def taken_over(ctx, p):
        with db.conn() as c:            # requeued and claimed by another worker while this one still ran
            c.execute("UPDATE jobs SET worker='w-other' WHERE id=?", (ctx.id,))

    monkeypatch.setattr(pipeline, "run_devboard", taken_over)
    jobqueue._run(jid, "devboard", {}, worker="w-test")
    r = _job_row(jid)
    assert r["status"] == "running" and r["worker"] == "w-other"

    jid = _insert_job()

    def taken_then_fail(ctx, p):
        with db.conn() as c:
            c.execute("UPDATE jobs SET worker='w-other' WHERE id=?", (ctx.id,))
        raise RuntimeError("boom")

    monkeypatch.setattr(pipeline, "run_devboard", taken_then_fail)
    jobqueue._run(jid, "devboard", {}, worker="w-test")
    assert _job_row(jid)["status"] == "running"


def test_cancelled_job_marks_its_running_stage_cancelled(monkeypatch):
    jid = _insert_job()

    def cancelled(ctx, p):
        ctx.stage("prepare")
        raise InterruptedError("cancelled")

    monkeypatch.setattr(pipeline, "run_devboard", cancelled)
    jobqueue._run(jid, "devboard", {}, worker="w-test")
    j = jobqueue.get(jid)
    assert j["status"] == "cancelled"
    st = {s["key"]: s["status"] for s in j["stages"]}
    assert st["prepare"] == "cancelled" and "running" not in st.values()


def test_sequence_jobs_mark_the_device_stage_skipped():
    import inspect
    src = inspect.getsource(pipeline._finish_sequence)
    assert 'ctx.stage("device", "skipped"' in src


def test_requeue_own_host_at_worker_start():
    host = _uid("testhost-")            # not this machine's name: in-process workers of other tests are untouched
    was_paused = bool(db.get_setting("queue_paused", False))
    jobqueue.pause_workers(True)        # nothing claims the requeued jobs while the test looks at them
    try:
        mine = _insert_job(worker=f"{host}:{os.getpid()}:t0")               # this pid has claimed nothing yet
        dead = _insert_job(worker=f"{host}:999999999:t0")                    # that process is gone
        alive = _insert_job(worker=f"{host}:{os.getppid()}:t0")              # a live process on this host
        lost_twice = _insert_job(worker=f"{host}:999999998:t0", attempts=2)
        elsewhere = _insert_job(worker="other-host:1:t0")
        out = jobqueue.requeue_own_host(host)
        assert set(out) == {mine, dead, lost_twice}
        assert _job_row(mine)["status"] == "queued" and _job_row(mine)["worker"] is None
        assert _job_row(dead)["status"] == "queued"
        assert _job_row(lost_twice)["status"] == "failed"
        assert _job_row(alive)["status"] == "running" and _job_row(elsewhere)["status"] == "running"
        with db.conn() as c:            # leave nothing queued for the in-process workers of other tests
            c.execute("UPDATE jobs SET status='cancelled' WHERE id IN (?,?,?,?)", (mine, dead, alive, elsewhere))
    finally:
        jobqueue.pause_workers(was_paused)


# ---- job_logs (job_id, seq) uniqueness ------------------------------------------------------------------------------
def test_job_logs_are_unique_per_seq_and_log_recovers():
    jid = _insert_job()
    with db.conn() as c:
        c.execute("INSERT INTO job_logs VALUES (?,?,?,?)", (jid, 1, db.now(), "a"))
    with pytest.raises(db.IntegrityError):
        with db.conn() as c:
            c.execute("INSERT INTO job_logs VALUES (?,?,?,?)", (jid, 1, db.now(), "b"))
    ctx = jobqueue.Ctx(jid, "devboard", "w-test")
    ctx.seq = 0                         # a second writer whose numbering lags behind
    ctx.log("from the second writer")
    lines = [x["line"] for x in jobqueue.get(jid)["logs"]]
    assert lines == ["a", "from the second writer"]


def test_job_logs_migration_dedupes_existing_rows(tmp_path):
    con = sqlite3.connect(tmp_path / "m.db")
    for sql in db.MIGRATIONS[:12]:
        for stmt in db._statements(sql):
            con.execute(stmt)
    con.executemany("INSERT INTO job_logs VALUES (?,?,?,?)",
                    [("j1", 1, 1.0, "x"), ("j1", 1, 2.0, "y"), ("j1", 2, 3.0, "z"), ("j2", 1, 1.0, "w")])
    for stmt in db._statements(db.MIGRATIONS[12]):
        con.execute(stmt)
    rows = sorted(con.execute("SELECT job_id, seq FROM job_logs").fetchall())
    assert rows == [("j1", 1), ("j1", 2), ("j2", 1)]
    with pytest.raises(db.IntegrityError):
        con.execute("INSERT INTO job_logs VALUES ('j1', 2, 0, 'dup')")
    assert not con.execute("SELECT name FROM sqlite_master WHERE name='job_logs_dedup'").fetchall()


# ---- M9: INT32 bias clip -------------------------------------------------------------------------------------------
def test_saturated_bias_does_not_wrap_to_int32_min():
    from backend import qexport
    b = qexport._Builder()
    b.q["x"] = (1e-3, 0)
    w = np.full((2, 4), 0.01, np.float32)
    b.weight_bias("y", "x", w, np.array([1e6, -1e6], np.float32))
    from onnx import numpy_helper
    bias = next(numpy_helper.to_array(t) for t in b.inits if t.name.startswith("b_"))
    assert bias.dtype == np.int32 and bias.tolist() == [2**31 - 1, -2**31]


# ---- M10: recommend cancel ------------------------------------------------------------------------------------------
def test_recommend_cancel_raises_interrupted(tmp_path):
    from backend import recommend
    with pytest.raises(InterruptedError):
        recommend.cost([{"layers": []}], {"channels": 1, "height": 1, "width": 8}, 2, ["md6605"], "balanced", None,
                       tmp_path, cancelled=lambda: True)


# ---- M11: board-run builds keyed by plan; plan digest from the build's manifest --------------------------------------
def test_board_run_builds_are_keyed_by_plan_and_use_the_manifest_digest(monkeypatch, quiet_labs):
    from backend import devboard
    calls = []

    def fake_compile(model, target, objective, out, plan=None, candidate=None):
        calls.append((target, objective, plan, candidate))
        Path(out).mkdir(parents=True, exist_ok=True)
        (Path(out) / "manifest.json").write_text(json.dumps({"plan_digest": f"pd-{objective}-{plan}"}))
        return {}

    monkeypatch.setattr(sai_engine, "compile_build", fake_compile)
    jid = _uid("job_m11")
    jd = config.DATA_DIR / "jobs" / jid
    jd.mkdir(parents=True)
    (jd / "model.onnx").write_bytes(b"onnx")
    np.savez(jd / "hil_vectors.npz", x=np.zeros((2, 4), np.int8), expected=np.zeros((2, 3), np.int8))
    cand = {"id": "c2", "target": "md6605", "objective": "min-ram", "plan_name": "p1", "candidate_id": "k1",
            "plan_digest": "STALE", "latency": {"cycles": 10, "ms": 0.1, "evidence": "heuristic"}, "stack": 64}
    res = {"selected": {"target": "cortex-m7", "size": "tiny", "id": "c1", "objective": "fast"},
           "variants": [{"size": "tiny", "summary": {"macs": 100}, "plans": {"candidates": [cand]}}],
           "selected_model_path": str(jd / "model.onnx")}
    with db.conn() as c:
        c.execute("INSERT INTO jobs (id, kind, status, stages, params, result, created, updated, attempts,"
                  " cancel_requested, priority, progress) VALUES (?,?,?,?,?,?,?,?,0,0,0,1)",
                  (jid, "train", "succeeded", "[]", "{}", json.dumps(res), db.now(), db.now()))
    fast = devboard.build_dir_for({"id": jid, "result": res}, "md6605")       # the devboard "fast" build first
    run = pipeline.start_board_run(jid, "md6605", None)
    try:
        assert run["status"] == "preparing"            # the compile runs on the job queue, not in the request
        run = _prepared(run["id"])
        assert run["status"] == "queued"
        req = run["request"]
        assert Path(req["build_dir"]) != Path(fast) and Path(req["build_dir"]).name.startswith("hil_build_md6605_")
        assert req["plan_digest"] == "pd-min-ram-p1"                        # what was built, not the cached guess
        assert calls == [("md6605", "fast", None, None), ("md6605", "min-ram", "p1", "k1")]
        assert devboard.build_dir_for({"id": jid, "result": res}, "md6605") == fast and len(calls) == 2  # cached
    finally:
        with db.conn() as c:
            c.execute("UPDATE hil_runs SET status='failed' WHERE id=?", (run["id"],))
            c.execute("UPDATE jobs SET status='failed' WHERE id=?", (jid,))


def _prepared(rid: str, timeout: float = 60) -> dict:
    """Wait until a 'preparing' board run leaves that state, running its build job here when no worker has."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        run = boards.get_run(rid)
        if run["status"] != "preparing":
            return run
        job = jobqueue.claim("test-inline", ["boardprep"])
        if job:
            jobqueue._run(job["id"], job["kind"], job["params"] or {}, worker="test-inline")
        else:
            time.sleep(0.1)
    raise AssertionError(f"run {rid} still preparing after {timeout} s")


# ---- M12: regression rows/alerts for missing plans, per-port HIL errors, work dir cleanup --------------------------
def _reg_template():
    from backend import store
    t = next((t for t in store.templates() if t.get("variants", {}).get("tiny") and t["input"]["height"] == 1), None)
    if t is None:
        pytest.skip("no pool template with a tiny variant")
    return {**t, "targets": ["cortex-m7", "md6605"]}


def test_regression_alerts_for_missing_plans_and_survives_hil_errors(monkeypatch):
    from backend import exact_eval, hil, regression, store
    t = _reg_template()
    monkeypatch.setattr(store, "templates", lambda: [t])
    monkeypatch.setattr(sai_engine, "version", lambda: {"sai": "test"})

    def plans(path, macs, axes, targets, goal, *a, **k):     # md6605 produced no plan at all this time
        return {"candidates": [{"target": "cortex-m7", "fits": True, "ram": 100, "flash": 1000,
                                "latency": {"cycles": 5}}]}

    monkeypatch.setattr(sai_engine, "plan_search", plans)
    monkeypatch.setattr(hil, "available", lambda port: True)
    monkeypatch.setattr(exact_eval, "run_exact", lambda path, work, xq: np.zeros((len(xq), 2), np.int8))

    def broken_compile(*a, **k):
        raise sai_engine.SaiFailure("toolchain exploded")

    monkeypatch.setattr(sai_engine, "compile_build", broken_compile)
    prev_rid = _uid("reg_prev")
    with db.conn() as c:                                     # the previous run had md6605 and another target
        for target in ("cortex-m7", "md6605", "retired-board"):
            c.execute("INSERT INTO regressions VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                      (prev_rid, t["id"], "tiny", target, 100, 1000, 5, 1, None, "test", db.now()))
    ctx = regression._Cli()
    regression.run(ctx, {"templates": [t["id"]], "hil": True})
    r = ctx.result_
    rows = {x["target"]: x for x in r["rows"]}
    assert rows["md6605"]["feasible"] == 0 and rows["md6605"]["ram"] is None
    assert rows["cortex-m7"]["hil_match"] == 0 and rows["md6605"]["hil_match"] == 0      # HIL error recorded
    alerts = " | ".join(r["alerts"])
    assert "md6605: no plan fits any more" in alerts and "retired-board: no result any more" in alerts
    with db.conn() as c:
        assert c.execute("SELECT COUNT(*) FROM regressions WHERE run_id=?", (r["run_id"],)).fetchone()[0] == 2
    assert not (config.DATA_DIR / "regression" / r["run_id"]).exists()


def test_regression_work_dir_is_removed_when_the_run_fails(monkeypatch):
    from backend import regression, store
    t = _reg_template()
    monkeypatch.setattr(store, "templates", lambda: [t])

    def broken_version():
        raise RuntimeError("database gone")

    monkeypatch.setattr(sai_engine, "version", broken_version)
    before = set((config.DATA_DIR / "regression").glob("reg_*")) if (config.DATA_DIR / "regression").exists() else set()
    with pytest.raises(RuntimeError):
        regression.run(regression._Cli(), {"templates": [t["id"]], "hil": False})
    assert set((config.DATA_DIR / "regression").glob("reg_*")) <= before


# ---- lows: firmware ---------------------------------------------------------------------------------------------------
def _pre(std):
    return {"mean": [0.0], "std": [std], "input": {"scale": 0.001, "zero_point": 0}, "labels": ["a", "b"],
            "output": {"scale": 0.1, "zero_point": 0}, "task": "classification"}


@pytest.mark.skipif(shutil.which("gcc") is None, reason="no host gcc")
def test_q16_quantizer_clamps_in_64_bits(tmp_path):
    from backend import firmware
    (tmp_path / "sai_app.h").write_text(firmware._app_header(_pre(1.0), {"name": "t"}))
    (tmp_path / "t.c").write_text(
        '#include <stdio.h>\n#include "sai_app.h"\n'
        'int main(void){ printf("%d %d %d\\n", sai_app_quantize(2147483647, 0), sai_app_quantize(-2147483647 - 1, 0),'
        ' sai_app_quantize(0, 0)); return 0; }\n')
    subprocess.run(["gcc", "-Wall", "-Werror", "-I", str(tmp_path), str(tmp_path / "t.c"), "-o", str(tmp_path / "t")],
                   check=True)
    out = subprocess.run([str(tmp_path / "t")], capture_output=True, text=True, check=True).stdout.split()
    assert out == ["127", "-128", "0"]


_STUB = """#include <stddef.h>
#include <stdint.h>
#define SAI_MODEL_WORKSPACE_BYTES 64
#define SAI_MODEL_WORKSPACE_ALIGNMENT 8
#define SAI_MODEL_INPUT0_BYTES 8
#define SAI_MODEL_OUTPUT0_BYTES 2
#define SAI_MODEL_INPUT0_DTYPE 0
#define SAI_MODEL_OUTPUT0_DTYPE 0
#define SAI_OK 0
typedef struct { int x; } sai_model_t;
typedef struct { void *buf; size_t size; int flags; } sai_run_context_t;
typedef struct { const void *d; size_t n; const int64_t *s; size_t r; int t; } sai_tensor_view_t;
typedef struct { void *d; size_t n; const int64_t *s; size_t r; int t; } sai_tensor_buffer_t;
int sai_model_init(sai_model_t *m, sai_run_context_t *c);
const int64_t *sai_model_input_shape(int i, size_t *n);
const int64_t *sai_model_output_shape(int i, size_t *n);
int sai_model_invoke(sai_model_t *m, const sai_tensor_view_t *i, int ni, sai_tensor_buffer_t *o, int no);
"""


@pytest.mark.skipif(shutil.which("gcc") is None, reason="no host gcc")
@pytest.mark.parametrize("std", [1.0, 1e-9])          # with and without the Q16.16 integer path
def test_example_main_compiles_with_and_without_the_q16_path(tmp_path, std):
    from backend import firmware
    pre = _pre(std)
    hdr = firmware._app_header(pre, {"name": "t"})
    assert ("SAI_APP_HAS_Q16" in hdr) == (std == 1.0)
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "sai_model.h").write_text(_STUB)
    (tmp_path / "sai_app.h").write_text(hdr)
    main = firmware._example_main(pre, {"name": "t"})
    assert "T <= 0" in main
    (tmp_path / "main.c").write_text(main)
    subprocess.run(["gcc", "-Wall", "-Werror", "-c", "-I", str(tmp_path), str(tmp_path / "main.c"), "-o",
                    str(tmp_path / "main.o")], check=True)


# ---- lows: exact_eval host build keyed by the model ------------------------------------------------------------------
def test_exact_eval_wipes_a_host_build_of_another_model(tmp_path, monkeypatch):
    from backend import exact_eval
    model = tmp_path / "m.onnx"
    model.write_bytes(b"model-v2")
    work = tmp_path / "exact"
    (work / "host_build").mkdir(parents=True)
    (work / "host_build" / "manifest.json").write_text("{}")     # left by model v1 (no stamp / other stamp)
    (work / "batch_runner").write_text("old")
    (work / "model.sha256").write_text("0" * 64)

    class Rebuilt(Exception):
        pass

    def fake_compile(*a, **k):
        raise Rebuilt

    monkeypatch.setattr(sai_engine, "compile_build", fake_compile)
    with pytest.raises(Rebuilt):
        exact_eval.build_runner(model, work)
    assert not (work / "batch_runner").exists() and not (work / "host_build").exists()
    assert (work / "model.sha256").read_text() == exact_eval._sha256(model)
    # same model, complete build: reused without compiling
    (work / "host_build").mkdir()
    (work / "host_build" / "manifest.json").write_text("{}")
    (work / "batch_runner").write_text("exe")
    assert exact_eval.build_runner(model, work) == work / "batch_runner"


# ---- lows: sai_engine timeouts -----------------------------------------------------------------------------------------
def test_sai_timeouts_become_sai_failures(monkeypatch):
    seen = {}

    def slow(cmd, **k):
        seen.setdefault("timeouts", []).append(k.get("timeout"))
        raise subprocess.TimeoutExpired(cmd, k.get("timeout") or 0)

    monkeypatch.setattr(sai_engine.subprocess, "run", slow)
    with pytest.raises(sai_engine.SaiFailure, match="timed out"):
        sai_engine.run(["compile", "x"], timeout=5)
    assert sai_engine.version() == {"sai": "unknown"}
    assert seen["timeouts"] == [5, 30]


# ---- lows: forecaster harness, board agent ------------------------------------------------------------------------------
def test_forecaster_harness_sums_cycles_in_64_bits():
    src = (ROOT / "harness" / "sai_fc_hil.c").read_text()
    assert "uint64_t total = 0;" in src and "putu((uint32_t)(total / SAI_TV_N))" in src


def test_board_agent_objcopy_path_and_timeouts(monkeypatch):
    from agent import board_agent
    assert board_agent.objcopy_for("/opt/gcc-arm/bin/arm-none-eabi-gcc") == "/opt/gcc-arm/bin/arm-none-eabi-objcopy"
    assert board_agent.objcopy_for("riscv64-unknown-elf-gcc") == "riscv64-unknown-elf-objcopy"

    def hung(cmd, **k):
        assert k.get("timeout")
        raise subprocess.TimeoutExpired(cmd, k["timeout"])

    monkeypatch.setattr(board_agent.subprocess, "run", hung)
    d = board_agent.BoardDriver({"power": {"uhubctl": ["-l", "1-1", "-p", "2"]}})
    assert d.power_cycle() is False
