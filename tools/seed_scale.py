# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Seed a platform database with SaaS-scale volume for load tests (docs/OPERATIONS.md "Scale and load testing"), and
measure the job-queue claim under many concurrent workers.

    # a fresh, empty database (PostgreSQL recommended: SAI_PLATFORM_DB_URL=postgresql://...)
    python tools/seed_scale.py seed --orgs 200 --users-per-org 10 --datasets 20000 --jobs 200000 \\
        --accounts accounts.csv
    python tools/load_test.py --url http://localhost:8000 --accounts accounts.csv --users 100 --seconds 60

    python tools/seed_scale.py claim-bench --workers 32 --jobs 2000    # job-queue claim contention

`seed` writes rows directly (COPY on PostgreSQL), in finished states only (succeeded / failed / cancelled), so no job
worker picks anything up; every user's password is --password (one scrypt hash shared by all). A few package.zip
files per organisation make /api/packages realistic. `--accounts` gets one `email,password` line per seeded user
(the load test signs in as all of them: many organisations, not one). Never run it against a production database."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
import threading
import time
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend import auth, config, db  # noqa: E402

KINDS = [("train", 50), ("recommend", 10), ("basetrain", 5), ("automl", 10), ("ingest", 15), ("multimodel", 2),
         ("hil", 8)]
STATUSES = [("succeeded", 80), ("failed", 15), ("cancelled", 5)]
TEMPLATES = ["bearing-fault", "kws-mini", "har-6axis", "gesture-imu", "anomaly-vib"]
LINES = ["loading dataset", "training epoch 3/20 loss 0.412", "warning: class imbalance 1:9",
         "compiling with SAI", "plan selected: rv32-dsp", "error: board run timed out, retrying", "done"]


def _pick(rng, pairs):
    return rng.choices([p for p, _ in pairs], [w for _, w in pairs])[0]


def bulk(table: str, cols: list[str], rows):
    """Insert many rows fast: COPY on PostgreSQL, executemany on SQLite. Returns the number written."""
    rows = list(rows)
    if not rows:
        return 0
    if db.postgres():
        import psycopg
        with psycopg.connect(config.DB_URL) as raw:
            with raw.cursor().copy(f"COPY {table} ({', '.join(cols)}) FROM STDIN") as cp:
                for r in rows:
                    cp.write_row(r)
    else:
        with db.conn() as c:
            c.executemany(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({','.join('?' * len(cols))})", rows)
    return len(rows)


def seed(a):
    rng = random.Random(a.seed)
    db.init()
    with db.conn() as c:
        if c.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] > 1000 and not a.force:
            sys.exit("the database already has jobs: seed an empty one (or pass --force)")
    auth.bootstrap()
    t0, now = time.time(), time.time()
    pw_hash = auth.hash_pw(a.password)
    orgs = [f"org_s{i:05d}" for i in range(a.orgs)]
    n = bulk("orgs", ["id", "name", "tier", "created", "branding"],
             ((o, f"Scale org {i}", rng.choice(auth.TIERS), now - 400 * 86400, None) for i, o in enumerate(orgs)))
    print(f"orgs {n}", flush=True)
    users, accounts = [], []
    roles = ["researcher"] * 5 + ["engineer"] * 3 + ["manager", "admin"]
    for oi, o in enumerate(orgs):
        for k in range(a.users_per_org):
            uid, email = f"usr_s{oi:05d}_{k:03d}", f"u{k}@org{oi}.scale.test"
            users.append((uid, o, email, f"User {k} of {oi}", roles[k % len(roles)], pw_hash, now - 300 * 86400, 0))
            accounts.append((email, a.password))
    print(f"users {bulk('users', ['id', 'org_id', 'email', 'name', 'role', 'pw_hash', 'created', 'disabled'], users)}",
          flush=True)
    if a.accounts:
        with open(a.accounts, "w", newline="") as f:
            csv.writer(f).writerows(accounts)

    def datasets():
        for i in range(a.datasets):
            o = orgs[i % len(orgs)]
            did = f"ds_s{i:07d}"
            body = {"id": did, "name": f"dataset {i}", "template": rng.choice(TEMPLATES), "shape": [3, 1, 128],
                    "labels": ["ok", "inner", "outer", "ball"], "task": "classification", "n": rng.randint(200, 90000),
                    "source": "upload", "org_id": o}
            yield did, json.dumps(body), now - rng.uniform(0, 365 * 86400), o
    print(f"datasets {bulk('datasets', ['id', 'body', 'created', 'org_id'], datasets())}", flush=True)

    jobs, logs, packages = [], [], []
    per_org_pk: dict[str, int] = {}
    for i in range(a.jobs):
        o = orgs[i % len(orgs)]
        oi = i % len(orgs)
        kind, status = _pick(rng, KINDS), _pick(rng, STATUSES)
        jid = f"job_s{i:08d}"
        created = now - rng.uniform(0, 365 * 86400)
        params = {"name": f"project {i}", "template_id": rng.choice(TEMPLATES), "dataset_id": f"ds_s{rng.randrange(a.datasets or 1):07d}"}
        result = {"selected": {"target": "rv32", "schedule": "dsp", "size": "s", "ram": 12000, "flash": 64000,
                               "latency": {"ms": 3.2}}, "exact": {"value": 0.93, "headline": "accuracy"}} \
            if status == "succeeded" else {}
        jobs.append((jid, kind, f"prj_s{i:08d}", status, "done" if status == "succeeded" else "train",
                     1.0 if status == "succeeded" else 0.4, "[]", json.dumps(result),
                     "boom" if status == "failed" else None, json.dumps(params), created, created + rng.uniform(5, 7200),
                     o, f"usr_s{oi:05d}_{rng.randrange(a.users_per_org):03d}", 0, "seed", 1, 0))
        for s in range(a.logs_per_job):
            logs.append((jid, s, created + s, rng.choice(LINES)))
        if status == "succeeded" and kind in ("train", "multimodel") and per_org_pk.get(o, 0) < a.packages_per_org:
            per_org_pk[o] = per_org_pk.get(o, 0) + 1
            packages.append((jid, o))
        if len(jobs) >= 20000:
            _flush_jobs(jobs, logs)
    _flush_jobs(jobs, logs)
    print(f"jobs {a.jobs} (logs {a.jobs * a.logs_per_job})", flush=True)

    for jid, o in packages:                       # a real file: /api/packages lists only built packages
        d = config.DATA_DIR / "jobs" / jid
        d.mkdir(parents=True, exist_ok=True)
        (d / "package.zip").write_bytes(b"PK\x05\x06" + b"\0" * 18)
    st = ["pending", "approved", "rejected"]
    bulk("package_approvals", ["job_id", "org_id", "status", "requested_by", "requested_at", "downloads"],
         ((jid, o, st[k % 3], f"usr_s{int(o[5:]):05d}_000", now - 86400, 0) for k, (jid, o) in enumerate(packages)
          if k % 2 == 0))
    print(f"packages {len(packages)}", flush=True)

    boards = [(f"brd_s{k:04d}", f"board {k}", rng.choice(["rv32", "cortex-m4", "cortex-m7"]), None, "idle", now, 1,
               "{}") for k in range(a.boards)]
    bulk("boards", ["id", "name", "target", "agent_id", "status", "last_seen", "simulated", "info"], boards)
    bulk("hil_runs", ["id", "job_id", "board_id", "target", "status", "created", "updated", "request", "result",
                      "org_id"],
         ((f"run_s{k:07d}", f"job_s{rng.randrange(a.jobs or 1):08d}", rng.choice(boards)[0] if boards else None, "rv32",
           "done", now - rng.uniform(0, 365 * 86400), now, "{}", '{"cycles": 12345}', orgs[k % len(orgs)])
          for k in range(a.hil_runs)))
    print(f"boards {len(boards)}, board runs {a.hil_runs}", flush=True)

    from backend import metering
    meters = ["train_minutes", "compile_seconds", "board_minutes", "storage_gb_days", "automl_trials"]

    def events():
        for k in range(a.usage_events):
            ts = now - rng.uniform(0, 365 * 86400)
            o = orgs[k % len(orgs)]
            yield (o, rng.choice(meters), None, round(rng.uniform(0.1, 30), 3), ts, metering.day_of(ts),
                   metering.period_of(ts), f"seed:{k}", f"prj_s{rng.randrange(a.jobs or 1):08d}", None, None, ts)
    print("usage events", bulk("usage_events", ["org_id", "meter", "dim", "value", "ts", "day", "period", "source_id",
                                                "project_id", "job_id", "detail", "created"], events()), flush=True)
    bulk("audit", ["ts", "org_id", "user_id", "action", "target", "detail"],
         ((now - rng.uniform(0, 90 * 86400), orgs[k % len(orgs)], None, "dataset_created", f"ds_s{k:07d}", "{}")
          for k in range(a.audit)))
    if db.postgres():
        import psycopg
        with psycopg.connect(config.DB_URL, autocommit=True) as raw:
            raw.execute("VACUUM ANALYZE")
    print(f"seeded in {time.time() - t0:.0f} s", flush=True)


def _flush_jobs(jobs, logs):
    bulk("jobs", ["id", "kind", "project_id", "status", "stage", "progress", "stages", "result", "error", "params",
                  "created", "updated", "org_id", "user_id", "priority", "worker", "attempts", "cancel_requested"], jobs)
    bulk("job_logs", ["job_id", "seq", "ts", "line"], logs)
    jobs.clear()
    logs.clear()


def claim_bench(a):
    """Many workers claiming from one queue at once: claims per second, empty claims while jobs were queued (lost
    races), and the slowest claim. Uses its own job kind's rows and deletes them afterwards."""
    from backend import jobqueue
    db.init()
    tag = "bench_" + uuid.uuid4().hex[:6]
    now = time.time()
    kind = a.kind
    bulk("jobs", ["id", "kind", "project_id", "status", "stage", "progress", "stages", "result", "error", "params",
                  "created", "updated", "org_id", "user_id", "priority", "worker", "attempts", "cancel_requested"],
         ((f"{tag}_{k:06d}", kind, None, "queued", "queued", 0.0, "[]", None, None, "{}", now + k * 1e-3, now,
           None, None, 0, None, 0, 0) for k in range(a.jobs)))
    claim = jobqueue.claim
    if a.skip_locked:
        claim = claim_skip_locked
    stats = {"claimed": 0, "empty": 0, "lat": []}
    lock = threading.Lock()
    stop = threading.Event()

    def worker(w):
        while not stop.is_set():
            t = time.perf_counter()
            try:
                j = claim(f"{tag}-w{w}", [kind])
            except Exception as e:              # noqa: BLE001 - counted, the benchmark goes on
                with lock:
                    stats.setdefault("errors", []).append(type(e).__name__)
                continue
            dt = time.perf_counter() - t
            with lock:
                stats["lat"].append(dt)
                if j:
                    stats["claimed"] += 1
                else:
                    stats["empty"] += 1
            if not j:
                with db.conn() as c:
                    left = c.execute("SELECT COUNT(*) FROM jobs WHERE kind=? AND status='queued' AND id LIKE ?",
                                     (kind, tag + "%")).fetchone()[0]
                if not left:
                    return
    t0 = time.perf_counter()
    ths = [threading.Thread(target=worker, args=(w,)) for w in range(a.workers)]
    for t in ths:
        t.start()
    for t in ths:
        t.join(timeout=a.timeout)
    stop.set()
    dur = time.perf_counter() - t0
    with db.conn() as c:
        c.execute("DELETE FROM jobs WHERE id LIKE ?", (tag + "%",))
    lat = sorted(stats["lat"])
    rep = {"claim": "skip_locked" if a.skip_locked else "jobqueue.claim", "workers": a.workers, "jobs": a.jobs, "claimed": stats["claimed"], "empty_claims": stats["empty"],
           "errors": len(stats.get("errors", [])), "seconds": round(dur, 2),
           "claims_per_s": round(stats["claimed"] / dur, 1),
           "p50_ms": round(lat[len(lat) // 2] * 1000, 1) if lat else None,
           "p99_ms": round(lat[int(len(lat) * 0.99)] * 1000, 1) if lat else None,
           "max_ms": round(lat[-1] * 1000, 1) if lat else None}
    print(json.dumps(rep, indent=1))


def claim_skip_locked(worker: str, kinds: list[str]) -> dict | None:
    """The claim proposed for backend/jobqueue.py on PostgreSQL (docs/OPERATIONS.md): one statement, the next queued
    row nobody else is claiming (FOR UPDATE SKIP LOCKED), so concurrent workers never wait on or lose to each
    other. Measured here against the current claim with --skip-locked."""
    if not db.postgres():
        from backend import jobqueue
        return jobqueue.claim(worker, kinds)
    marks = ",".join("?" * len(kinds))
    with db.conn() as c:
        r = c.execute("UPDATE jobs SET status='running', worker=?, attempts=attempts+1, updated=? WHERE id = ("
                      f"SELECT id FROM jobs WHERE status='queued' AND kind IN ({marks})"
                      " ORDER BY priority DESC, created LIMIT 1 FOR UPDATE SKIP LOCKED) RETURNING id",
                      (worker, time.time(), *kinds)).fetchone()
    return {"id": r[0]} if r else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seed")
    s.add_argument("--orgs", type=int, default=200)
    s.add_argument("--users-per-org", type=int, default=10)
    s.add_argument("--datasets", type=int, default=20000)
    s.add_argument("--jobs", type=int, default=200000)
    s.add_argument("--logs-per-job", type=int, default=5)
    s.add_argument("--packages-per-org", type=int, default=5)
    s.add_argument("--boards", type=int, default=40)
    s.add_argument("--hil-runs", type=int, default=20000)
    s.add_argument("--usage-events", type=int, default=200000)
    s.add_argument("--audit", type=int, default=100000)
    s.add_argument("--password", default="scale-test-password")
    s.add_argument("--accounts", help="write email,password per seeded user here (for tools/load_test.py)")
    s.add_argument("--seed", type=int, default=22)
    s.add_argument("--force", action="store_true")
    b = sub.add_parser("claim-bench")
    b.add_argument("--workers", type=int, default=32)
    b.add_argument("--jobs", type=int, default=2000)
    b.add_argument("--kind", default="ingest", help="a job kind (only rows this run inserts are claimed)")
    b.add_argument("--timeout", type=float, default=300)
    b.add_argument("--skip-locked", action="store_true", help="measure the proposed FOR UPDATE SKIP LOCKED claim")
    a = ap.parse_args()
    if a.cmd == "seed":
        seed(a)
    else:
        claim_bench(a)


if __name__ == "__main__":
    os.environ.setdefault("SAI_PLATFORM_RATE_LIMITS", "0")
    main()
