# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Load test of a running platform API: concurrent virtual users, each logging in and then cycling through the
pages a team keeps open (datasets, jobs, packages, AutoML studies, architecture library, model pool, board farm) with
occasional writes (a demo dataset). Reports requests per second and p50 / p95 / p99 latency and errors per
endpoint, and exits non-zero when the error rate or p95 exceeds the given limits.

    python tools/load_test.py --url http://localhost:8000 --users 20 --seconds 60 \\
        --email admin@... --password ... [--write-every 50] [--max-p95-ms 500] [--max-error-rate 0.01]

Run it against a staging install with the production database (PostgreSQL) and worker layout; reads dominate a
SaaS like this one, the long work runs on the job workers and is measured by their queue, not here."""

from __future__ import annotations

import argparse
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


def user(url, email, password, stop, out, lock, write_every, seed):
    rng = random.Random(seed)
    weights = [w for *_, w in READS]
    with httpx.Client(base_url=url, timeout=30) as c:
        t0 = time.perf_counter()
        r = c.post("/api/auth/login", json={"email": email, "password": password})
        with lock:
            out.setdefault("login", []).append((time.perf_counter() - t0, r.status_code))
        if r.status_code != 200:
            return
        c.headers["Authorization"] = "Bearer " + r.json()["token"]
        n = 0
        while not stop.is_set():
            n += 1
            if write_every and n % write_every == 0:
                name, method, path, body = "dataset_demo", "POST", "/api/datasets/demo", \
                    {"template_id": "bearing-fault", "per_class": 10}
            else:
                name, method, path, _ = rng.choices(READS, weights)[0]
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
    ap.add_argument("--email", required=True)
    ap.add_argument("--password", required=True)
    ap.add_argument("--write-every", type=int, default=50, help="one demo-dataset write per N requests (0: none)")
    ap.add_argument("--max-p95-ms", type=float, default=500)
    ap.add_argument("--max-error-rate", type=float, default=0.01)
    ap.add_argument("--json", help="write the report here")
    a = ap.parse_args()
    out, lock, stop = {}, threading.Lock(), threading.Event()
    ths = [threading.Thread(target=user, args=(a.url, a.email, a.password, stop, out, lock, a.write_every, i),
                            daemon=True) for i in range(a.users)]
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
        rep["endpoints"][name] = {"requests": len(xs), "errors": err, "p50_ms": round(pct(lat, 50), 1),
                                  "p95_ms": round(pct(lat, 95), 1), "p99_ms": round(pct(lat, 99), 1),
                                  "mean_ms": round(statistics.fmean(lat), 1) if lat else None}
    allat = [x[0] * 1000 for n, xs in out.items() if n != "login" for x in xs]
    rep.update(requests=total, rps=round(total / dur, 1), error_rate=round(errors / max(1, total), 4),
               p95_ms=round(pct(allat, 95), 1), p99_ms=round(pct(allat, 99), 1))
    rep["ok"] = rep["error_rate"] <= a.max_error_rate and rep["p95_ms"] <= a.max_p95_ms
    print(json.dumps(rep, indent=1))
    if a.json:
        with open(a.json, "w") as f:
            json.dump(rep, f, indent=1)
    sys.exit(0 if rep["ok"] else 1)


if __name__ == "__main__":
    main()
