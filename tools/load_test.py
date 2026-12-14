# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Load test of a running platform API: concurrent virtual users, each logging in and then cycling through the
pages a team keeps open (datasets, jobs, packages, AutoML studies, architecture library, model pool, board farm) with
occasional writes (a demo dataset). Reports requests per second and p50 / p95 / p99 latency and errors per
endpoint, and exits non-zero when the error rate or p95 exceeds the given limits.

    python tools/load_test.py --url http://localhost:8000 --users 20 --seconds 60 \\
        --email admin@... --password ... [--write-every 50] [--max-p95-ms 500] [--max-error-rate 0.01]
    python tools/load_test.py --accounts accounts.csv --users 100 ...     # many accounts / organisations

`--accounts` (a CSV of email,password lines, e.g. from tools/seed_scale.py) signs the virtual users in as different
accounts, round robin, so the load spreads over many organisations as in production. The report counts responses per
status code per endpoint (429 rate limited, 503 database pool exhausted) next to the latencies.

Run it against a staging install with the production database (PostgreSQL) and worker layout; reads dominate a
SaaS like this one, the long work runs on the job workers and is measured by their queue, not here."""

from __future__ import annotations

import argparse
import csv
import json
import random
import statistics
import sys
import threading
import time

import httpx

READS = [("datasets", "GET", "/api/datasets", 4), ("jobs", "GET", "/api/jobs?limit=50", 4),
         ("packages", "GET", "/api/packages", 2), ("automl", "GET", "/api/automl/studies", 2),
         ("architectures", "GET", "/api/architectures", 1), ("catalog", "GET", "/api/catalog", 1),
         ("boards", "GET", "/api/boards", 1), ("me", "GET", "/api/me", 2)]
NEEDS = {"automl": "research"}                # endpoint -> the permission it needs (from /api/me perms)


def user(url, email, password, stop, out, lock, write_every, seed):
    rng = random.Random(seed)
    reads = READS
    with httpx.Client(base_url=url, timeout=30) as c:
        for _ in range(5):                    # a rate-limited sign-in (429) waits its Retry-After, a few times
            t0 = time.perf_counter()
            try:
                r = c.post("/api/auth/login", json={"email": email, "password": password})
                code = r.status_code
            except httpx.HTTPError:
                r, code = None, 0
            with lock:
                out.setdefault("login", []).append((time.perf_counter() - t0, code))
            if code not in (429, 503) or stop.is_set():
                break
            stop.wait(min(30.0, float(r.headers.get("retry-after") or 1)))
        if r is None or r.status_code != 200:
            return
        c.headers["Authorization"] = "Bearer " + r.json()["token"]
        try:                                  # pages the account's role cannot open are not part of its mix
            perms = c.get("/api/me").json().get("perms") or {}
        except (httpx.HTTPError, ValueError):
            perms = {}
        reads = [x for x in READS if x[0] not in NEEDS or perms.get(NEEDS[x[0]])]
        weights = [w for *_, w in reads]
        n = 0
        while not stop.is_set():
            n += 1
            if write_every and n % write_every == 0:
                name, method, path, body = "dataset_demo", "POST", "/api/datasets/demo", \
                    {"template_id": "bearing-fault", "per_class": 10}
            else:
                name, method, path, _ = rng.choices(reads, weights)[0]
                body = None
            t = time.perf_counter()
            try:
                r = c.request(method, path, json=body)
                code = r.status_code
            except httpx.HTTPError:
                code = 0
            with lock:
                out.setdefault(name, []).append((time.perf_counter() - t, code))


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))] if xs else float("nan")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--users", type=int, default=20)
    ap.add_argument("--seconds", type=float, default=60)
    ap.add_argument("--email")
    ap.add_argument("--password")
    ap.add_argument("--accounts", help="CSV of email,password lines: virtual users sign in as these, round robin")
    ap.add_argument("--write-every", type=int, default=50, help="one demo-dataset write per N requests (0: none)")
    ap.add_argument("--max-p95-ms", type=float, default=500)
    ap.add_argument("--max-error-rate", type=float, default=0.01)
    ap.add_argument("--json", help="write the report here")
    a = ap.parse_args()
    if a.accounts:
        with open(a.accounts, newline="") as f:
            accounts = [(r[0], r[1]) for r in csv.reader(f) if len(r) >= 2]
    elif a.email and a.password:
        accounts = [(a.email, a.password)]
    else:
        ap.error("give --email and --password, or --accounts")
    out, lock, stop = {}, threading.Lock(), threading.Event()
    ths = [threading.Thread(target=user, args=(a.url, *accounts[i % len(accounts)], stop, out, lock, a.write_every,
                                               i), daemon=True) for i in range(a.users)]
    t0 = time.time()
    for t in ths:
        t.start()
    time.sleep(a.seconds)
    stop.set()
    for t in ths:
        t.join(timeout=60)
    dur = time.time() - t0
    rep = {"users": a.users, "seconds": round(dur, 1), "endpoints": {}}
    total = errors = 0
    for name, xs in sorted(out.items()):
        lat = [x[0] * 1000 for x in xs]
        err = sum(1 for x in xs if not 200 <= x[1] < 300)
        total += len(xs)
        errors += err
        codes: dict = {}
        for x in xs:
            codes[str(x[1])] = codes.get(str(x[1]), 0) + 1
        rep["endpoints"][name] = {"requests": len(xs), "errors": err, "codes": codes, "p50_ms": round(pct(lat, 50), 1),
                                  "p95_ms": round(pct(lat, 95), 1), "p99_ms": round(pct(lat, 99), 1),
                                  "mean_ms": round(statistics.fmean(lat), 1) if lat else None}
    allat = [x[0] * 1000 for n, xs in out.items() if n != "login" for x in xs]
    rep.update(requests=total, rps=round(total / dur, 1), error_rate=round(errors / max(1, total), 4),
               p50_ms=round(pct(allat, 50), 1), p95_ms=round(pct(allat, 95), 1), p99_ms=round(pct(allat, 99), 1))
    rep["ok"] = rep["error_rate"] <= a.max_error_rate and rep["p95_ms"] <= a.max_p95_ms
    print(json.dumps(rep, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rep, f, indent=1)
    sys.exit(0 if rep["ok"] else 1)


if __name__ == "__main__":
    main()
