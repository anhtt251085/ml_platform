# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Round 22 follow-ups of the load test: query and paging.

The job claim on PostgreSQL (one FOR UPDATE SKIP LOCKED statement; fairness and the per-organisation running cap
kept and exact under concurrency), job / dataset / package / user lists paged with capped limits, no N+1 queries
behind /api/packages, /api/boards/runs, /api/admin/orgs and /api/admin/usage, bounded calibration and
architecture-check reads, and the /api/catalog size cache. Runs on SQLite and, with SAI_PLATFORM_DB_URL set, on
PostgreSQL (the claim tests then exercise the SKIP LOCKED path)."""

from __future__ import annotations

import json
import os
import tempfile
import threading
import uuid

os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))
os.environ.setdefault("SAI_PLATFORM_ADMIN_EMAIL", "admin@test.local")
os.environ.setdefault("SAI_PLATFORM_ADMIN_PASSWORD", "admin-pass-123")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from backend import (approvals, archlib, archspec, auth, billing, boards, commercial, config, db, jobqueue,  # noqa: E402
                     metering, store)
from backend.app import app  # noqa: E402
from backend.api import pool as pool_api  # noqa: E402

db.init()
with db.exclusive("bootstrap"):
    auth.bootstrap()


def _uid(p: str) -> str:
    return f"{p}{uuid.uuid4().hex[:10]}"


def _org_user(role: str = "admin"):
    o = auth.create_org(_uid("Paging "), "standard")
    u = auth.create_user(o["id"], _uid("u") + "@paging.test", "P", role, "paging-pass-1234")
    c = TestClient(app, raise_server_exceptions=False)
    c.headers["Authorization"] = "Bearer " + auth.new_session(u["id"])
    return o, u, c


def _platform_client():
    c = TestClient(app, raise_server_exceptions=False)
    r = c.post("/api/auth/login", json={"email": os.environ["SAI_PLATFORM_ADMIN_EMAIL"],
                                        "password": os.environ["SAI_PLATFORM_ADMIN_PASSWORD"]})
    assert r.status_code == 200, r.text
    c.headers["Authorization"] = "Bearer " + r.json()["token"]
    return c


def _job(org=None, kind="calibration", status="queued", created=None, priority=0, cancel=0, params=None,
         result=None, updated=None) -> str:
    jid = _uid("job_pg")
    now = db.now()
    with db.conn() as c:
        c.execute("INSERT INTO jobs (id, kind, status, stage, stages, params, result, created, updated, attempts,"
                  " cancel_requested, priority, progress, org_id) VALUES (?,?,?,?,?,?,?,?,?,0,?,?,0,?)",
                  (jid, kind, status, "queued", "[]", json.dumps(params or {}), json.dumps(result or {}),
                   created if created is not None else now, updated if updated is not None else now, cancel,
                   priority, org))
    return jid


def _close(*jids):
    with db.conn() as c:
        for j in jids:
            c.execute("UPDATE jobs SET status='cancelled' WHERE id=? AND status IN ('queued', 'running')", (j,))


@pytest.fixture
def paused():
    """In-process workers claim nothing while a test drives claim() itself; other files' queued leftovers of the
    test kind are closed first."""
    was = bool(db.get_setting("queue_paused", False))
    jobqueue.pause_workers(True)
    with db.conn() as c:
        c.execute("UPDATE jobs SET status='cancelled' WHERE status='queued' AND kind='calibration'")
    try:
        yield
    finally:
        jobqueue.pause_workers(was)


# ---- job claim -----------------------------------------------------------------------------------------------------
def test_claim_path_matches_the_database():
    """PostgreSQL claims through the one-statement SKIP LOCKED path, SQLite through its select-then-update."""
    sql = jobqueue._PG_CLAIM
    assert "FOR UPDATE SKIP LOCKED" in sql and sql.count("UPDATE jobs") == 1
    assert "array_position" in sql                      # the locking scan is a key lookup (see _PG_CLAIM's comment)


def test_concurrent_claims_take_each_job_once_and_respect_the_cap_exactly(paused, monkeypatch):
    monkeypatch.setenv("SAI_PLATFORM_ORG_MAX_RUNNING", "3")
    a, b = _uid("org_ca"), _uid("org_cb")
    t0 = db.now() - 1000
    ja = [_job(org=a, created=t0 + i) for i in range(12)]
    jb = [_job(org=b, created=t0 + 100 + i) for i in range(12)]
    plat = [_job(created=t0 + 200 + i) for i in range(4)]          # platform jobs: never capped
    won, errors, barrier = [], [], threading.Barrier(16)

    def worker(i):
        barrier.wait()
        for _ in range(4):
            try:
                j = jobqueue.claim(f"pgw{i}", ["calibration"])
            except Exception as e:      # noqa: BLE001 - reported below
                errors.append(repr(e))
                return
            if j:
                won.append(j["id"])

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(16)]
    [t.start() for t in ts]
    [t.join(60) for t in ts]
    assert not errors, errors[:3]
    assert len(won) == len(set(won)), "a job was claimed twice"
    with db.conn() as c:
        n = {o: c.execute("SELECT COUNT(*) FROM jobs WHERE org_id=? AND status='running'", (o,)).fetchone()[0]
             for o in (a, b)}
        att = {r[0] for r in c.execute("SELECT attempts FROM jobs WHERE id IN (" + ",".join("?" * len(won)) + ")",
                                       won)}
    assert n == {a: 3, b: 3}, n                         # exactly the cap, under 16 concurrent workers
    assert set(plat) <= set(won)
    assert att == {1}
    _close(*ja, *jb, *plat)


def test_claim_order_priority_then_least_served_org_then_age(paused, monkeypatch):
    monkeypatch.setenv("SAI_PLATFORM_ORG_MAX_RUNNING", "0")
    a, b = _uid("org_oa"), _uid("org_ob")
    t0 = db.now() - 1000
    flood = [_job(org=a, created=t0 + i) for i in range(5)]
    busy = _job(org=a, status="running")
    late_b = _job(org=b, created=t0 + 50)
    urgent = _job(org=a, created=t0 + 60, priority=5)
    cancelled = _job(org=b, created=t0 - 10, cancel=1)            # never started, whatever its place
    order = [jobqueue.claim("ord", ["calibration"])["id"] for _ in range(3)]
    assert order == [urgent, late_b, flood[0]]
    assert jobqueue.get(cancelled)["status"] == "cancelled"
    _close(*flood, busy, late_b, urgent)


# ---- /api/jobs ---------------------------------------------------------------------------------------------------
def test_job_list_honours_limit_up_to_200_and_pages_with_before():
    o, _, c = _org_user()
    t0 = db.now() - 5000
    ids = [_job(org=o["id"], kind="ingest", status="succeeded", created=t0 + (k // 3)) for k in range(230)]  # ties
    assert len(c.get("/api/jobs").json()) == 50                     # default unchanged
    assert len(c.get("/api/jobs?limit=7").json()) == 7
    assert len(c.get("/api/jobs?limit=100000").json()) == 200       # capped
    assert c.get("/api/jobs?limit=0").status_code == 422
    seen, before = [], None
    while True:
        q = "/api/jobs?limit=40" + (f"&before={before[0]!r}&before_id={before[1]}" if before else "")
        page = c.get(q).json()
        if not page:
            break
        seen += [j["id"] for j in page]
        before = (page[-1]["created"], page[-1]["id"])
    assert len(seen) == len(set(seen)) == 230 and set(seen) == set(ids)   # no row skipped or repeated on ties
    assert c.get("/api/jobs?status=queued").json() == []
    assert len(c.get("/api/jobs?status=succeeded&kind=ingest&limit=200").json()) == 200


# ---- /api/packages -----------------------------------------------------------------------------------------------
def _package_jobs(org_id: str, n: int, with_file) -> list[str]:
    t0 = db.now() - 10000
    out = []
    for k in range(n):
        jid = _job(org=org_id, kind="train", status="succeeded", created=t0 + k, updated=t0 + k,
                   params={"name": f"p{k}", "template_id": "kws-mini"},
                   result={"selected": {"target": "md6605", "schedule": "dsp", "size": "s", "ram": 1, "flash": 2,
                                        "latency": {"ms": 1.0}}, "exact": {"value": 0.9, "headline": "accuracy"}})
        if with_file(k):
            d = config.DATA_DIR / "jobs" / jid
            d.mkdir(parents=True, exist_ok=True)
            (d / "package.zip").write_bytes(b"PK\x05\x06" + b"\0" * 18)
        out.append(jid)
    return out


def test_packages_are_paged_without_a_query_per_row(monkeypatch):
    o, u, c = _org_user("manager")
    jids = _package_jobs(o["id"], 150, lambda k: k % 3 != 0)      # 100 built packages among 150 projects
    built = [j for k, j in enumerate(jids) if k % 3 != 0][::-1]  # newest first
    with db.conn() as cc:
        for k, j in enumerate(built[:9]):
            cc.execute("INSERT INTO package_approvals (job_id, org_id, status, requested_by, requested_at,"
                       " downloads) VALUES (?,?,?,?,?,?)", (j, o["id"], ("pending", "approved", "rejected")[k % 3],
                                                           u["id"], db.now(), k))
    calls = []
    monkeypatch.setattr(approvals, "get", lambda *a: calls.append(a) or {})   # the old N+1 path
    first = c.get("/api/packages?limit=40").json()
    assert not calls
    assert [p["job_id"] for p in first["packages"]] == built[:40]
    assert first["next_offset"] == 40 and first["next_cursor"] and not first["partial"]
    a0 = first["packages"][0]["approval"]
    assert a0["status"] == "pending" and a0["requested_by_name"] == "P" and a0["requested_by"] == u["id"]
    assert first["packages"][9]["approval"] == {"job_id": built[9], "status": "not_requested", "downloads": 0}
    assert first["counts"]["approved"] == {"packages": 3, "downloads": 1 + 4 + 7}
    by_offset = first["packages"] + c.get("/api/packages?limit=40&offset=40").json()["packages"]
    by_cursor, cur = list(first["packages"]), first["next_cursor"]
    while cur:
        page = c.get(f"/api/packages?limit=40&cursor={cur}").json()
        by_cursor += page["packages"]
        cur = page["next_cursor"]
    assert [p["job_id"] for p in by_cursor] == built
    assert [p["job_id"] for p in by_offset] == built[:80]
    assert len(c.get("/api/packages?limit=1000").json()["packages"]) == approvals.PACKAGES_MAX     # capped
    pend = c.get("/api/packages?status=pending").json()["packages"]
    assert [p["job_id"] for p in pend] == built[0:9:3]
    assert c.get("/api/packages?cursor=nonsense").status_code == 400
    assert c.get("/api/packages?status=bogus").status_code == 400


def test_package_scan_is_bounded_and_resumes(monkeypatch):
    o, _, c = _org_user()
    jids = _package_jobs(o["id"], 60, lambda k: k < 5)             # the 5 oldest have packages
    monkeypatch.setattr(approvals, "SCAN_MAX", 20)
    r = c.get("/api/packages").json()
    assert r["packages"] == [] and r["partial"] and r["next_offset"] is None and r["next_cursor"]
    got, cur = [], r["next_cursor"]
    for _ in range(10):
        r = c.get(f"/api/packages?cursor={cur}").json()
        got += [p["job_id"] for p in r["packages"]]
        cur = r["next_cursor"]
        if not cur:
            break
    assert got == jids[:5][::-1]


def test_platform_admin_sees_every_organisations_packages():
    """The old list read the 500 newest succeeded projects platform-wide and dropped those without a package: a
    platform admin saw only the packages among them (6 of 1,000 in the load test)."""
    o, _, _ = _org_user()
    old = _package_jobs(o["id"], 3, lambda k: True)
    _job(org=o["id"], kind="train", status="succeeded")             # newer projects without a package
    with db.conn() as cc:
        cc.execute("UPDATE jobs SET updated=updated-1000000 WHERE id IN (?,?,?)", tuple(old))
    for _ in range(3):
        _package_jobs(o["id"], 0, lambda k: False)
    newer = [_job(org=o["id"], kind="train", status="succeeded") for _ in range(30)]   # no package files
    pc = _platform_client()
    seen, cur = set(), None
    for _ in range(200):
        r = pc.get("/api/packages" + (f"?cursor={cur}" if cur else "")).json()
        seen |= {p["job_id"] for p in r["packages"]}
        cur = r["next_cursor"]
        if not cur:
            break
    assert set(old) <= seen
    assert not seen & set(newer)


# ---- /api/datasets -----------------------------------------------------------------------------------------------
def test_dataset_list_pages_and_filters_in_the_database():
    o, _, c = _org_user()
    now = db.now()
    with db.conn() as cc:
        for k in range(230):
            did = _uid("ds_pg")
            cc.execute("INSERT INTO datasets (id, body, created, org_id) VALUES (?,?,?,?)",
                       (did, json.dumps({"id": did, "name": f"d{k}", "template": "kws-mini" if k % 2 else "har",
                                         "preview": [1, 2, 3]}), now - k, o["id"]))
    full = c.get("/api/datasets").json()
    assert len(full) == store.DATASETS_MAX and "preview" not in full[0]
    assert [d["name"] for d in full[:3]] == ["d0", "d1", "d2"]
    assert len(c.get("/api/datasets?limit=5000").json()) == 200
    nxt = c.get("/api/datasets?limit=200&offset=200").json()
    assert [d["name"] for d in nxt] == [f"d{k}" for k in range(200, 230)]
    kws = c.get("/api/datasets?template_id=kws-mini&limit=50&offset=10").json()
    assert len(kws) == 50 and all(d["template"] == "kws-mini" for d in kws) and kws[0]["name"] == "d21"
    assert len(store.datasets(org_id=o["id"])) == 230                # internal callers: everything


# ---- board runs, calibration, architecture checks -----------------------------------------------------------------
def test_list_runs_is_one_query(monkeypatch):
    org = _uid("org_runs")
    now = db.now()
    with db.conn() as cc:
        for k in range(12):
            cc.execute("INSERT INTO hil_runs (id, job_id, board_id, target, status, created, updated, request, result,"
                       " org_id) VALUES (?,?,?,?,?,?,?,?,?,?)", (f"run_pg{k:02d}_{org}", "job_x", None, "md6605",
                                                                  "done", now - k, now, '{"a": 1}', '{"cycles": 5}',
                                                                  org))
    monkeypatch.setattr(boards, "get_run", lambda rid: pytest.fail("one query per run"))
    runs = boards.list_runs(org_id=org, limit=5)
    assert [r["id"] for r in runs] == [f"run_pg{k:02d}_{org}" for k in range(5)]
    assert runs[0]["request"] == {"a": 1} and runs[0]["result"] == {"cycles": 5}
    assert len(boards.list_runs(org_id=org, limit=10 ** 6)) == 12


def test_calibration_fit_is_aggregated_and_matches_polyfit():
    tgt = _uid("tgt")
    rng = np.random.default_rng(3)
    pts = {"fast": [(int(m), int(m * 2.1 + 5000 + rng.normal(0, 50))) for m in rng.integers(10 ** 4, 3 * 10 ** 9, 40)],
           "small": [(1000, 9000)], "flat": [(500, 4000), (500, 6000)]}
    with db.conn() as cc:
        for obj, rows in pts.items():
            for m, cy in rows:
                cc.execute("INSERT INTO calibration VALUES (?,?,?,?,?,?)", (tgt, obj, m, cy, "run_pg", db.now()))
        cc.execute("INSERT INTO calibration VALUES (?,?,?,?,?,?)", (tgt, "fast", None, 7, "run_pg", db.now()))
    try:
        cal = boards.calibration()
        m = np.array(pts["fast"], float)
        a, b = np.polyfit(m[:, 0], m[:, 1], 1)
        f = cal[f"{tgt}:fast"]
        assert f["samples"] == 40 and abs(f["cycles_per_mac"] - a) < 1e-9 * a and abs(f["overhead"] - b) < 1e-3 * b
        assert cal[f"{tgt}:small"] == {"cycles_per_mac": 9.0, "overhead": 0.0, "samples": 1}
        assert cal[f"{tgt}:flat"] == {"cycles_per_mac": 10.0, "overhead": 0.0, "samples": 2}     # no MAC spread
    finally:
        with db.conn() as cc:
            cc.execute("DELETE FROM calibration WHERE target=?", (tgt,))


def test_architecture_checks_read_only_the_latest_rows():
    aid = _uid("arch_pg")
    with db.conn() as cc:
        for k in range(30):
            cc.execute("INSERT INTO architecture_checks VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                       (aid, ("md6605", "cortex-m7")[k % 2], "1", 1, 1, k, k, 1.0, "p", json.dumps({"k": k}),
                        1000.0 + k))
    try:
        got = archlib.checks(aid)[aid]
        assert got["md6605"]["ram"] == 28 and got["cortex-m7"]["ram"] == 29 and got["cortex-m7"]["detail"] == {"k": 29}
        assert archlib.checks()[aid] == got
    finally:
        with db.conn() as cc:
            cc.execute("DELETE FROM architecture_checks WHERE arch_id=?", (aid,))


# ---- /api/catalog --------------------------------------------------------------------------------------------------
def test_catalog_sizes_are_cached_per_template_body(monkeypatch):
    _, _, c = _org_user()
    first = c.get("/api/catalog").json()
    calls = []
    real = archspec.normalize
    monkeypatch.setattr(archspec, "normalize", lambda *a, **k: calls.append(1) or real(*a, **k))
    again = c.get("/api/catalog").json()
    assert not calls and again == first
    t = dict(first[0])
    t["variants"] = {**t["variants"]}
    t["labels"] = list(t["labels"]) + ["extra"] if t["task"] == "classification" else t["labels"]
    t["variants"]["tiny"] = t["variants"].get("tiny") or next(iter(t["variants"].values()))
    pool_api._sizes(t)
    assert calls                                          # a changed body is computed afresh
    s = pool_api._sizes(t)
    s["tiny"]["macs"] = -1                                # callers get copies
    assert pool_api._sizes(t)["tiny"]["macs"] != -1


# ---- admin pages -------------------------------------------------------------------------------------------------
def test_admin_orgs_and_usage_match_the_per_org_computation():
    pc = _platform_client()
    o, _, oc = _org_user()
    commercial.set_deployment(o["id"], "royalty", 100, "c-1")
    metering.record(o["id"], "job_cpu_seconds", 7.5, _uid("src"))
    orgs = pc.get("/api/admin/orgs").json()
    by = {r["id"]: r for r in orgs}
    for oid in list(by)[:30] + [o["id"]]:
        r = by[oid]
        assert r["users"] == len(auth.users(oid))
        assert r["usage"] == auth.usage(oid)
        assert r["deployment"] == commercial.settings(oid)["deployment"]
        assert "branding" not in r
    assert by[o["id"]]["deployment"]["model"] == "royalty"
    mine = oc.get("/api/admin/orgs").json()
    assert [r["id"] for r in mine] == [o["id"]] and mine[0]["users"] == 1
    p = metering.current_period()
    rows = {r["id"]: r for r in pc.get("/api/admin/usage").json()["orgs"]}
    for oid in list(rows)[:30] + [o["id"]]:
        r = rows[oid]
        tier = "professional" if oid == auth.PLATFORM_ORG else (auth.org(oid) or {}).get("tier") or "free"
        t = metering.totals(oid, p)
        assert r["totals"] == {m: round(v["value"], 4) for m, v in t.items()}
        assert r["quotas"] == commercial.quota_status(oid, tier, p)
        assert r["closed"] == bool(billing.closed(oid, p))
        assert r["stripe_customer_id"] == billing.customer_id(oid)
    assert rows[o["id"]]["totals"]["job_cpu_seconds"] == 7.5


def test_admin_users_are_paged():
    pc = _platform_client()
    o, u, oc = _org_user()
    for k in range(6):
        auth.create_user(o["id"], _uid(f"m{k}") + "@paging.test", f"M{k}", "engineer", "paging-pass-1234")
    r = oc.get("/api/admin/users?limit=3")
    assert r.status_code == 200 and len(r.json()) == 3 and r.headers["X-Total-Count"] == "7"
    page2 = oc.get("/api/admin/users?limit=3&offset=3").json()
    assert not {x["id"] for x in r.json()} & {x["id"] for x in page2}
    assert {x["org_id"] for x in oc.get("/api/admin/users?org_id=" + auth.PLATFORM_ORG).json()} == {o["id"]}
    allp = pc.get("/api/admin/users?org_id=" + o["id"]).json()
    assert len(allp) == 7
    assert len(pc.get("/api/admin/users?limit=100000").json()) <= 1000
