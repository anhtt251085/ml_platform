# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Concurrency stress of the API on the configured database (round 17's reused connections: one SQLite connection
per thread, a bounded PostgreSQL pool): many clients at once against a real HTTP server (uvicorn, its thread pool),
mixing sign-ins, reads, writes, job creation and cancellation, and board-run requests.

Asserted: no 5xx and no "database is locked" anywhere (responses and server log), every just-committed row is seen by
the very next request (served by whichever server thread: a reused connection must not read an old snapshot), the
one-at-a-time guards hold under truly concurrent duplicates (never two open board runs of one project, never two
active jobs for one recommendation question), and the PostgreSQL pool never grows past SAI_PLATFORM_DB_POOL.

With SAI_TEST_PG_URL set on a SQLite run, the same stress also runs in a subprocess on a fresh PostgreSQL database
with a small pool (4), so both databases are covered by one suite run."""

from __future__ import annotations

import json
import logging
import os
import socket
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

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from backend import auth, boards, config, db, pipeline  # noqa: E402
from tests import lab_helper  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CLIENTS = int(os.environ.get("SAI_TEST_STRESS_CLIENTS", "16"))
SECONDS = float(os.environ.get("SAI_TEST_STRESS_SECONDS", "8"))
PASSWORD = "stress-pass-1234"
SHARED_KEY = {"goal": "balanced", "targets": ["md6605", "cortex-m7"]}       # every client asks this one at times


def _finished_train_job(org_id: str) -> str:
    """A finished training job whose own-target build exists: a board run of it is queued at once (no build job)."""
    jid = "job_st" + uuid.uuid4().hex[:8]
    jd = config.DATA_DIR / "jobs" / jid
    (jd / "build").mkdir(parents=True)
    (jd / "model.onnx").write_bytes(b"onnx")
    np.savez(jd / "hil_vectors.npz", x=np.zeros((2, 4), np.int8), expected=np.zeros((2, 3), np.int8))
    cand = {"id": "c1", "target": "cortex-m7", "objective": "fast", "plan_name": "p1", "candidate_id": "k1",
            "plan_digest": "OWN", "latency": {"cycles": 10, "ms": 0.1, "evidence": "heuristic"}, "stack": 64}
    res = {"selected": {"target": "cortex-m7", "size": "tiny", "id": "c1", "objective": "fast"},
           "variants": [{"size": "tiny", "summary": {"macs": 100}, "plans": {"candidates": [cand]}}],
           "selected_model_path": str(jd / "model.onnx")}
    with db.conn() as c:
        c.execute("INSERT INTO jobs (id, kind, status, stages, params, result, created, updated, attempts,"
                  " cancel_requested, priority, progress, org_id) VALUES (?,?,?,?,?,?,?,?,0,0,0,1,?)",
                  (jid, "train", "succeeded", "[]", "{}", json.dumps(res), db.now(), db.now(), org_id))
    return jid


def _goal_keys() -> list[dict]:
    """One recommendation question per client that no other client asks (its job must always be creatable)."""
    from backend.jobqueue import GOALS
    tsets = [["md6605"], ["cortex-m7"], ["cortex-m7", "md6605"]]
    keys = [{"goal": g, "targets": t} for t in tsets for g in GOALS]
    keys.remove({"goal": SHARED_KEY["goal"], "targets": sorted(SHARED_KEY["targets"])})
    return keys


class _ErrorLog(logging.Handler):
    def __init__(self):
        super().__init__(logging.ERROR)
        self.records: list[str] = []

    def emit(self, record):
        self.records.append(self.format(record))


@pytest.fixture()
def server():
    """The app on a real HTTP server (uvicorn: requests run on its thread pool, each thread with its own reused
    database connection), the job queue paused (jobs stay queued) and the in-process labs off their boards."""
    import uvicorn

    from backend.app import app
    db.init()
    with db.exclusive("bootstrap"):
        auth.bootstrap()
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    errors = _ErrorLog()
    loggers = [logging.getLogger(n) for n in ("uvicorn.error", "uvicorn.access", "fastapi", "backend")]
    for lg in loggers:
        lg.addHandler(errors)
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=srv.run, daemon=True)
    th.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.1)
    assert srv.started, "uvicorn did not start"
    was_paused = pipeline.paused()
    pipeline.pause_workers(True)
    try:
        with lab_helper.quiet_labs():
            yield f"http://127.0.0.1:{port}", errors
    finally:
        pipeline.pause_workers(was_paused)
        srv.should_exit = True
        th.join(10)
        for lg in loggers:
            lg.removeHandler(errors)


def test_api_under_concurrent_load(server):
    import httpx
    url, server_errors = server
    org = auth.create_org("stress-" + uuid.uuid4().hex[:6], "professional")
    users = [auth.create_user(org["id"], f"stress-{i}-{uuid.uuid4().hex[:6]}@stress.test", f"S{i}", "engineer",
                              PASSWORD) for i in range(CLIENTS)]
    farm_job = _finished_train_job(org["id"])
    keys = _goal_keys()
    with httpx.Client(base_url=url, timeout=60) as c:
        tok = c.post("/api/auth/login", json={"email": users[0]["email"], "password": PASSWORD}).json()["token"]
        ds = c.post("/api/datasets/demo", json={"template_id": "gas-sense", "per_class": 10},
                    headers={"Authorization": f"Bearer {tok}"})
        assert ds.status_code == 200, ds.text
        ds_id = ds.json()["id"]

    problems: list[str] = []
    counts: dict[str, int] = {}
    lock = threading.Lock()
    stop = threading.Event()
    pool_max = {"size": 0}

    def problem(msg: str):
        with lock:
            if len(problems) < 50:
                problems.append(msg)

    def count(name: str):
        with lock:
            counts[name] = counts.get(name, 0) + 1

    def check(r, ok: tuple, what: str) -> bool:
        count(f"{what} {r.status_code}")
        if r.status_code not in ok or "locked" in r.text.lower():
            problem(f"{what}: {r.status_code} {r.text[:300]}")
            return False
        return True

    def shared_active() -> list[str]:
        return [j["id"] for j in pipeline.active_jobs(
            "recommend", lambda p: p.get("dataset_id") == ds_id and p.get("goal") == SHARED_KEY["goal"]
            and sorted(p.get("targets") or []) == sorted(SHARED_KEY["targets"]), org["id"])]

    def monitor():
        """Watches the invariants from outside the request path, all the time."""
        while not stop.is_set():
            try:
                runs = boards.open_runs(job_id=farm_job)
                if len(runs) > 1:
                    problem(f"two open board runs of one project at once: {[r['id'] for r in runs]}")
                act = shared_active()
                if len(act) > 1:
                    problem(f"two active jobs for one recommendation question: {act}")
                if db.postgres() and db._pool() is not None:
                    st = db._pool().get_stats()
                    pool_max["size"] = max(pool_max["size"], st.get("pool_size", 0))
                    if st.get("pool_size", 0) > config.DB_POOL or st.get("pool_max") != config.DB_POOL:
                        problem(f"pool over its bound {config.DB_POOL}: {st}")
            except Exception as e:                          # noqa: BLE001
                problem(f"monitor: {e!r}")
            time.sleep(0.005)

    def client(i: int):
        own = keys[i % len(keys)]
        body = {"template_id": "gas-sense", "dataset_id": ds_id}
        try:
            with httpx.Client(base_url=url, timeout=60) as c:
                n = 0
                while not stop.is_set():
                    if n % 15 == 0:                         # sign in again now and then (a new session row each time)
                        r = c.post("/api/auth/login", json={"email": users[i]["email"], "password": PASSWORD})
                        if not check(r, (200,), "login"):
                            return
                        c.headers["Authorization"] = f"Bearer {r.json()['token']}"
                    n += 1
                    r = c.get("/api/me")
                    if check(r, (200,), "me") and r.json()["id"] != users[i]["id"]:
                        problem(f"/api/me of client {i} answered for {r.json()['id']}")
                    check(c.get("/api/jobs?limit=20"), (200,), "jobs")
                    check(c.get("/api/boards"), (200,), "boards")
                    # this client's own question: never asked by anyone else, so always creatable; each step must
                    # see the previous one's commit (another server thread, another reused connection)
                    if n % 2 == 0 and i < len(keys):
                        r = c.post("/api/recommend", json={**body, **own})
                        if check(r, (200,), "recommend (own)"):
                            jid = r.json()["id"]
                            g = c.get(f"/api/jobs/{jid}")
                            if check(g, (200,), "job just created") and g.json()["status"] != "queued":
                                problem(f"job {jid} just created reads {g.json()['status']}")
                            if jid not in [j["id"] for j in c.get("/api/jobs?limit=50").json()]:
                                problem(f"job {jid} just created is missing from the job list")
                            check(c.post(f"/api/jobs/{jid}/cancel"), (200,), "cancel")
                            g = c.get(f"/api/jobs/{jid}")
                            if check(g, (200,), "job just cancelled") and g.json()["status"] != "cancelled":
                                problem(f"job {jid} just cancelled reads {g.json()['status']} (stale read)")
                    # the shared question: everyone at once, one job at a time
                    r = c.post("/api/recommend", json={**body, **SHARED_KEY})
                    if check(r, (200, 409), "recommend (shared)") and r.status_code == 200:
                        time.sleep(0.02)                    # hold it a moment: a racing duplicate would show now
                        act = shared_active()
                        if len(act) > 1:
                            problem(f"two active jobs for one recommendation question: {act}")
                        check(c.post(f"/api/jobs/{r.json()['id']}/cancel"), (200,), "cancel (shared)")
                    # board runs of one project: everyone at once, one open run at a time
                    r = c.post("/api/boards/runs", json={"job_id": farm_job})
                    if check(r, (200, 409), "board run") and r.status_code == 200:
                        rid = r.json()["id"]
                        time.sleep(0.02)
                        runs = boards.open_runs(job_id=farm_job)
                        if len(runs) > 1:
                            problem(f"two open board runs of one project: {[x['id'] for x in runs]}")
                        with db.conn() as con:              # the lab finishes it
                            con.execute("UPDATE hil_runs SET status='failed', updated=? WHERE id=?", (db.now(), rid))
                        g = c.get(f"/api/boards/runs?job_id={farm_job}")
                        if check(g, (200,), "runs") and next((x["status"] for x in g.json() if x["id"] == rid),
                                                             None) != "failed":
                            problem(f"run {rid} just finished does not read failed (stale read)")
        except Exception as e:                              # noqa: BLE001
            problem(f"client {i}: {e!r}")

    mon = threading.Thread(target=monitor, daemon=True)
    ths = [threading.Thread(target=client, args=(i,), daemon=True) for i in range(CLIENTS)]
    mon.start()
    for t in ths:
        t.start()
    time.sleep(SECONDS)
    stop.set()
    for t in ths:
        t.join(90)
    mon.join(10)
    try:
        assert not [t for t in ths if t.is_alive()], "clients still running"
        locked = [x for x in server_errors.records if "locked" in x.lower()]
        assert not problems, sorted(set(problems))[:10]
        assert not locked and not [x for x in server_errors.records if "Traceback" in x or "Exception" in x], \
            server_errors.records[:5]
        total = sum(counts.values())
        assert counts.get("recommend (shared) 200", 0) >= 2 and counts.get("board run 200", 0) >= 2, counts
        assert total >= 20 * CLIENTS, counts                # the clients really ran concurrently for a while
        if db.postgres():
            assert 0 < pool_max["size"] <= config.DB_POOL
        print(f"\nstress ({'postgresql' if db.postgres() else 'sqlite'}, {CLIENTS} clients, {SECONDS:g} s): "
              f"{total} requests; pool max {pool_max['size']}/{config.DB_POOL}; {json.dumps(counts, sort_keys=True)}")
    finally:
        with db.conn() as con:
            con.execute("UPDATE jobs SET status='cancelled' WHERE org_id=? AND status IN ('queued', 'running')",
                        (org["id"],))
            con.execute("UPDATE hil_runs SET status='cancelled' WHERE job_id=? AND status IN"
                        " ('preparing', 'queued', 'running')", (farm_job,))


@pytest.mark.skipif(not os.environ.get("SAI_TEST_PG_URL") or bool(os.environ.get("SAI_PLATFORM_DB_URL")),
                    reason="set SAI_TEST_PG_URL on a SQLite run (on a PostgreSQL run the test above covers it)")
def test_api_under_concurrent_load_on_postgresql():
    """The same stress on a fresh PostgreSQL database, in a subprocess with a pool of 4 (fewer slots than clients)."""
    import shutil
    from urllib.parse import urlsplit, urlunsplit
    admin = os.environ["SAI_TEST_PG_URL"]
    name = f"sai_stress_{uuid.uuid4().hex[:8]}"
    psql = shutil.which("psql") or "/usr/lib/postgresql/16/bin/psql"
    subprocess.run([psql, admin, "-qc", f"CREATE DATABASE {name} ENCODING 'UTF8' TEMPLATE template0"], check=True)
    try:
        from cryptography.fernet import Fernet
        env = {**os.environ, "SAI_PLATFORM_DB_URL": urlunsplit(urlsplit(admin)._replace(path=f"/{name}")),
               "SAI_PLATFORM_DB_POOL": "4", "SAI_PLATFORM_DATA": tempfile.mkdtemp(prefix="saistress-"),
               "SAI_PLATFORM_SECRET_KEY": os.environ.get("SAI_PLATFORM_SECRET_KEY") or Fernet.generate_key().decode()}
        r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-s", "-p", "no:cacheprovider", "-p", "no:warnings",
                            f"{Path(__file__)}::test_api_under_concurrent_load"], cwd=ROOT, env=env,
                           capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-2000:]
        assert "stress (postgresql" in r.stdout and "1 passed" in r.stdout, r.stdout[-2000:]
    finally:
        subprocess.run([psql, admin, "-qc", f"DROP DATABASE IF EXISTS {name} WITH (FORCE)"], check=False)
