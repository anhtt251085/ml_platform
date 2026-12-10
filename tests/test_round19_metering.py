"""Round 19: usage metering and billing - append-only usage events (one per meter and source event), job CPU time
billed once per job across retries / take-overs (failed and cancelled jobs too), SAI compiles per job, board minutes
by board kind, daily storage snapshots (local and object storage), metered monthly allowances (warning at 80 %, 402
at 100 %, staff exempt), UTC billing periods with idempotent close, Stripe-shaped exports and the usage API."""

from __future__ import annotations

import calendar
import csv
import io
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

import pytest  # noqa: E402
from fastapi import HTTPException  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from backend import auth, billing, blobstore, boards, commercial, config, db, jobqueue, metering, pipeline  # noqa: E402
from backend.app import app  # noqa: E402

db.init()
with db.exclusive("bootstrap"):
    auth.bootstrap()


def _uid(p: str) -> str:
    return p + uuid.uuid4().hex[:8]


def _ts(y, m, d, hh=12, mm=0, ss=0) -> float:
    return float(calendar.timegm((y, m, d, hh, mm, ss, 0, 0, 0)))


def _org(tier: str = "standard") -> tuple[dict, dict, str]:
    """A fresh customer organisation with an admin: (org, user context, session token)."""
    o = auth.create_org(_uid("Meter "), tier)
    nu = auth.create_user(o["id"], _uid("adm") + "@meter.test", "Admin", "admin", "meter-pass-123")
    return o, auth.context(auth.user(nu["id"]), "t"), auth.new_session(nu["id"])


def _client(token: str) -> TestClient:
    c = TestClient(app, raise_server_exceptions=False)       # no startup: no in-process workers or lab agents
    c.headers["Authorization"] = "Bearer " + token
    return c


def _admin() -> tuple[dict, str]:
    with db.conn() as c:
        uid = c.execute("SELECT id FROM users WHERE email=?",
                        (os.environ["SAI_PLATFORM_ADMIN_EMAIL"].lower(),)).fetchone()[0]
    return auth.context(auth.user(uid), "t"), auth.new_session(uid)


def _events(org_id: str, meter: str | None = None) -> list[dict]:
    with db.conn() as c:
        q = "SELECT * FROM usage_events WHERE org_id=?" + (" AND meter=?" if meter else "") + " ORDER BY id"
        return [db.row(r) for r in c.execute(q, (org_id, meter) if meter else (org_id,))]


def _running_job(org_id: str, kind: str = "analyze", worker: str = "w-r19-a", project_id: str | None = None) -> str:
    """A job written directly in the 'running' state of one worker (no other worker can claim it)."""
    jid = _uid("job_r19")
    with db.conn() as c:
        c.execute("INSERT INTO jobs (id, kind, project_id, status, stages, params, created, updated, worker, attempts,"
                  " cancel_requested, priority, progress, org_id) VALUES (?,?,?,?,?,?,?,?,?,1,0,0,0,?)",
                  (jid, kind, project_id, "running", "[]", "{}", db.now(), db.now(), worker, org_id))
    return jid


# ---- events ---------------------------------------------------------------------------------------------------------
def test_an_event_is_recorded_once_per_meter_and_source():
    o, _, _ = _org()
    assert metering.record(o["id"], "sai_compiles", 3, "src-1", ts=_ts(2025, 3, 5))
    assert not metering.record(o["id"], "sai_compiles", 3, "src-1", ts=_ts(2025, 3, 6))     # a retried write
    assert metering.record(o["id"], "sai_compile_seconds", 9, "src-1", ts=_ts(2025, 3, 5))  # other meter, same source
    assert not metering.record(o["id"], "sai_compiles", -1, "src-2")                        # nothing negative
    assert not metering.record(None, "sai_compiles", 1, "src-3")                            # no organisation
    with pytest.raises(ValueError):
        metering.record(o["id"], "nope", 1, "x")
    t = metering.totals(o["id"], "2025-03")
    assert t["sai_compiles"]["value"] == 3 and t["sai_compiles"]["events"] == 1

    # many threads (or machines) recording the same source event at once: one row
    won = []
    def rec():
        won.append(metering.record(o["id"], "job_cpu_seconds", 5, "job:race", ts=_ts(2025, 3, 7), dim="train"))
    ts = [threading.Thread(target=rec) for _ in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert won.count(True) == 1
    assert metering.used(o["id"], "2025-03", "job_cpu_seconds") == 5


# ---- jobs -------------------------------------------------------------------------------------------------------------
def test_a_job_is_billed_once_by_the_attempt_that_ended_it(monkeypatch):
    o, _, _ = _org()
    jid = _running_job(o["id"])
    calls = []

    def runner(ctx, params):
        calls.append(ctx.worker)
        metering.note_compile(1.5)                      # a SAI compile inside the job
        metering.note_compile(0.5)
        if ctx.worker == "w-r19-a":                     # meanwhile the job was requeued and taken by another worker
            with db.conn() as c:
                c.execute("UPDATE jobs SET worker='w-r19-b', attempts=2 WHERE id=?", (jid,))
        time.sleep(0.05)

    monkeypatch.setattr(pipeline, "run_analyze", runner)
    jobqueue._run(jid, "analyze", {}, worker="w-r19-a")            # its final write is refused: not billed
    assert _events(o["id"]) == []
    jobqueue._run(jid, "analyze", {}, worker="w-r19-b")            # the attempt that finished the job
    assert jobqueue.get(jid)["status"] == "succeeded"
    ev = {e["meter"]: e for e in _events(o["id"])}
    assert set(ev) == {"job_cpu_seconds", "sai_compiles", "sai_compile_seconds"}
    assert ev["job_cpu_seconds"]["dim"] == "analyze" and ev["job_cpu_seconds"]["source_id"] == f"job:{jid}"
    assert 0.04 < ev["job_cpu_seconds"]["value"] < 30
    assert json.loads(ev["job_cpu_seconds"]["detail"])["status"] == "succeeded"
    assert ev["sai_compiles"]["value"] == 2 and ev["sai_compile_seconds"]["value"] == pytest.approx(2.0)
    # the end hook running again (a retried after-job step, another machine) adds nothing
    metering.job_ended(jid, "analyze", 999.0, True)
    assert len(_events(o["id"], "job_cpu_seconds")) == 1
    assert metering.used(o["id"], metering.current_period(), "job_cpu_seconds") < 30


def test_failed_and_cancelled_jobs_bill_their_partial_usage_lost_ones_do_not(monkeypatch):
    o, _, _ = _org()
    failed, cancelled, lost = _running_job(o["id"]), _running_job(o["id"]), _running_job(o["id"])

    def runner(ctx, params):
        time.sleep(0.03)
        if ctx.id == failed:
            raise RuntimeError("boom")
        raise InterruptedError("cancelled")

    monkeypatch.setattr(pipeline, "run_analyze", runner)
    jobqueue._run(failed, "analyze", {}, worker="w-r19-a")
    jobqueue._run(cancelled, "analyze", {}, worker="w-r19-a")
    st = {json.loads(e["detail"])["status"]: e for e in _events(o["id"], "job_cpu_seconds")}
    assert set(st) == {"failed", "cancelled"} and all(e["value"] >= 0.03 for e in st.values())
    # a job whose worker was lost twice fails without any attempt ending it: the platform's fault, not billed
    with db.conn() as c:
        c.execute("UPDATE jobs SET updated=?, attempts=2 WHERE id=?", (db.now() - jobqueue.STALE_RUNNING_S - 5, lost))
    jobqueue.requeue_stale()
    assert jobqueue.get(lost)["status"] == "failed"
    assert not [e for e in _events(o["id"]) if e["job_id"] == lost]


def test_compiles_outside_a_job_are_not_metered():
    before = dict(metering._COMPILES)
    metering.note_compile(3.0)
    assert metering._COMPILES == before


# ---- board farm -----------------------------------------------------------------------------------------------------
def test_board_minutes_by_board_kind_from_claim_to_result():
    o, _, _ = _org("professional")
    agent, _ = auth.create_agent(_uid("lab-r19-"))
    phys, emu = _uid("R19P-"), _uid("R19E-")
    boards.register(agent["id"], [{"id": phys, "target": "md6605"}, {"id": emu, "target": "md6605", "emulated": True}])
    jid = _running_job(o["id"], kind="train", project_id=_uid("prj_r19"))
    rp = boards.request_run(jid, "md6605", phys, {}, org_id=o["id"])
    re_ = boards.request_run(jid, "md6605", emu, {}, org_id=o["id"])
    claimed = [boards.claim(agent["id"]), boards.claim(agent["id"])]
    assert {r["id"] for r in claimed} == {rp["id"], re_["id"]}
    with db.conn() as c:                                  # the boards worked for 10 and 4 minutes
        c.execute("UPDATE hil_runs SET started=? WHERE id=?", (db.now() - 600, rp["id"]))
        c.execute("UPDATE hil_runs SET started=? WHERE id=?", (db.now() - 240, re_["id"]))
    boards.complete(rp["id"], {"ok": True, "outputs": []}, agent_id=agent["id"])
    boards.complete(re_["id"], {"ok": False, "error": "flash failed"}, agent_id=agent["id"])   # failed: still billed
    boards.complete(re_["id"], {"ok": True})              # a repeated result (no agent check): nothing more
    t = metering.totals(o["id"], metering.current_period())["board_minutes"]
    assert t["by_dim"]["physical"] == pytest.approx(10, abs=0.2)
    assert t["by_dim"]["emulated"] == pytest.approx(4, abs=0.2)
    assert t["events"] == 2
    ev = _events(o["id"], "board_minutes")
    assert {e["project_id"] for e in ev} == {jobqueue.get(jid)["project_id"]}
    assert metering.board_kind_class("simulated") == "emulated"


# ---- storage ------------------------------------------------------------------------------------------------------
def test_daily_storage_snapshot_per_org_and_category():
    o, _, _ = _org()
    did, jid = _uid("ds_r19"), _running_job(o["id"])
    (config.DATA_DIR / "datasets" / did).mkdir(parents=True)
    (config.DATA_DIR / "datasets" / did / "x.npy").write_bytes(b"\0" * 3000)
    jd = config.DATA_DIR / "jobs" / jid
    jd.mkdir(parents=True, exist_ok=True)
    (jd / "report.json").write_bytes(b"{}" * 500)
    (jd / "package.zip").write_bytes(b"\0" * 2000)
    with db.conn() as c:
        c.execute("INSERT INTO datasets (id, body, created, org_id) VALUES (?,?,?,?)", (did, "{}", db.now(), o["id"]))
    now = _ts(2025, 4, 10, 3)
    metering.storage_snapshot(now)
    metering.storage_snapshot(now + 3600)                  # later the same UTC day: nothing new
    ev = {e["dim"]: e for e in _events(o["id"], "storage_gb_days")}
    assert set(ev) == {"datasets", "jobs", "packages"}
    assert ev["datasets"]["value"] == pytest.approx(3000 / 1e9)
    assert ev["packages"]["value"] == pytest.approx(2000 / 1e9)
    assert ev["jobs"]["value"] == pytest.approx(1000 / 1e9)
    assert {e["day"] for e in ev.values()} == {"2025-04-10"} and {e["period"] for e in ev.values()} == {"2025-04"}
    metering.storage_snapshot(_ts(2025, 4, 11, 1))         # the next day: a second GB-day
    assert metering.used(o["id"], "2025-04", "storage_gb_days", "datasets") == pytest.approx(6000 / 1e9)
    # the daily runner: once per day, whichever worker gets there first
    db.set_setting("metering_storage_last", {"day": metering.day_of(time.time())})
    assert metering.daily() is None


def test_storage_from_object_storage_when_configured(monkeypatch):
    """With S3 the bucket is the authoritative copy: sizes come from its listing, not the machine's cache."""
    class Pages:
        def paginate(self, Bucket, Prefix):
            top = Prefix.rstrip("/").rsplit("/", 1)[-1]
            data = {"jobs": [("J1/report.json", 100), ("J1/package.zip", 400), ("J1/.synced", 5)],
                    "datasets": [("D1/x.npy", 700)], "automl": [("J1/study.json", 50)]}[top]
            return [{"Contents": [{"Key": Prefix + k, "Size": n} for k, n in data]}]

    class S3:
        def get_paginator(self, name):
            return Pages()

    monkeypatch.setattr(blobstore, "enabled", lambda: True)
    monkeypatch.setattr(blobstore, "_client", lambda: S3())
    monkeypatch.setenv("SAI_PLATFORM_S3_BUCKET", "b")
    sizes = metering.folder_sizes()
    assert sizes[("jobs", "J1")] == [500, 400] and sizes[("datasets", "D1")] == [700, 0]
    assert sizes[("automl", "J1")] == [50, 0]


# ---- quotas -------------------------------------------------------------------------------------------------------
def test_quota_warns_at_80_percent_and_stops_at_100(monkeypatch):
    o, u, tok = _org("standard")                          # 200 CPU-hours a month
    period = metering.current_period()
    allow = commercial.PLANS["standard"]["allowances"]["cpu_hours"]
    metering.record(o["id"], "job_cpu_seconds", allow * 3600 * 0.85, _uid("q-"), dim="train")
    q = {x["key"]: x for x in commercial.quota_status(o["id"], "standard", period)}
    assert q["cpu_hours"]["state"] == "warn" and q["cpu_hours"]["pct"] == pytest.approx(0.85)
    assert q["sai_compiles"]["state"] == "ok"
    assert commercial.check_quota(u, "compute") and commercial.check_quota(u, "board:emulated") == []

    # through the API: the job starts, with the warning in X-SAI-Quota-Warning
    src = _running_job(o["id"], kind="train")
    with db.conn() as c:
        c.execute("UPDATE jobs SET status='succeeded' WHERE id=?", (src,))
    c = _client(tok)
    r = c.post(f"/api/jobs/{src}/rebuild")
    assert r.status_code == 200, r.text
    assert "Compute: 85% of the monthly allowance" in r.headers.get("X-SAI-Quota-Warning", "")
    jobqueue.cancel(r.json()["id"])
    assert "X-SAI-Quota-Warning" not in c.get("/api/plan").headers

    metering.record(o["id"], "job_cpu_seconds", allow * 3600 * 0.2, _uid("q-"), dim="automl")   # 105 %
    r = c.post(f"/api/jobs/{src}/rebuild")
    assert r.status_code == 402
    assert "monthly allowance reached" in r.json()["detail"] and "200 CPU-hours" in r.json()["detail"]
    with pytest.raises(HTTPException) as e:
        commercial.check_project(u)
    assert e.value.status_code == 402
    with pytest.raises(HTTPException):
        commercial.check_automl(u)
    plan = c.get("/api/plan").json()
    assert {x["key"]: x["state"] for x in plan["quotas"]}["cpu_hours"] == "over"
    # platform staff are exempt, as before
    admin, _ = _admin()
    assert commercial.check_quota(admin, "compute") == []


def test_board_quota_per_kind():
    o, u, _ = _org("professional")                        # 3000 physical minutes, emulated unlimited
    metering.record(o["id"], "board_minutes", 3000, _uid("b-"), dim="physical")
    with pytest.raises(HTTPException) as e:
        commercial.check_board_run(u, "physical")
    assert e.value.status_code == 402 and "physical board time" in e.value.detail
    assert commercial.check_board_run(u, "emulated")["tier"] == "professional"
    assert commercial.check_board_run(u, "simulated")["tier"] == "professional"
    # storage over its allowance only warns (no gate)
    metering.record(o["id"], "storage_gb_days", 20000, _uid("s-"), dim="datasets")
    q = {x["key"]: x for x in commercial.quota_status(o["id"], "professional")}
    assert q["storage_gb_days"]["state"] == "over" and q["storage_gb_days"]["gate"] is None
    assert commercial.check_compute(u)["tier"] == "professional"


# ---- periods ------------------------------------------------------------------------------------------------------
def test_periods_are_utc_calendar_months():
    assert metering.period_of(_ts(2026, 11, 30, 23, 59, 59)) == "2026-11"
    assert metering.period_of(_ts(2026, 12, 1, 0, 0, 0)) == "2026-12"
    assert metering.bounds("2026-12") == (_ts(2026, 12, 1, 0), _ts(2027, 1, 1, 0))
    assert metering.next_period("2026-12") == "2027-01"
    assert len(metering.days("2024-02")) == 29 and metering.days("2026-11")[-1] == "2026-11-30"
    with pytest.raises(ValueError):
        metering.check_period("2026-13")
    o, _, _ = _org()
    metering.record(o["id"], "sai_compiles", 1, _uid("p-"), ts=_ts(2025, 5, 31, 23, 59, 59))
    metering.record(o["id"], "sai_compiles", 2, _uid("p-"), ts=_ts(2025, 6, 1, 0, 0, 0))
    assert metering.used(o["id"], "2025-05", "sai_compiles") == 1
    assert metering.used(o["id"], "2025-06", "sai_compiles") == 2
    d = metering.daily_series(o["id"], "2025-05")
    assert len(d) == 31 and d[-1]["day"] == "2025-05-31" and d[-1]["sai_compiles"] == 1


def test_close_is_idempotent_and_late_usage_goes_to_the_next_period():
    o, _, _ = _org("standard")
    metering.record(o["id"], "job_cpu_seconds", 7200, _uid("c-"), ts=_ts(2025, 7, 3), dim="train")
    with pytest.raises(billing.PeriodOpen):               # not over yet (period end + grace)
        billing.close_period("2025-07", now=_ts(2025, 7, 31, 23), org_ids=[o["id"]])
    first = billing.close_period("2025-07", now=_ts(2025, 8, 2), by="test", org_ids=[o["id"]])[0]
    assert first["closed"] and first["period"] == "2025-07"
    cpu = {ln["item"]: ln for ln in first["lines"]}["cpu_hours"]
    assert cpu["quantity"] == pytest.approx(2.0) and cpu["included"] == 200 and cpu["overage"] == 0
    # usage for July recorded after the close: booked into August, the July statement does not change
    assert metering.record(o["id"], "job_cpu_seconds", 3600, _uid("c-"), ts=_ts(2025, 7, 31, 23), dim="train")
    late = [e for e in _events(o["id"], "job_cpu_seconds") if e["period"] == "2025-08"]
    assert len(late) == 1 and json.loads(late[0]["detail"])["late"] is True
    again = billing.close_period("2025-07", now=_ts(2025, 9, 1), by="other", org_ids=[o["id"]])[0]
    assert again == first
    assert billing.get_statement(o["id"], "2025-07") == first
    assert billing.statement(o["id"], "2025-08")["info"]["late_events"] == 1


# ---- export -------------------------------------------------------------------------------------------------------
def test_stripe_meter_events_and_statement_export(tmp_path):
    o, _, _ = _org("free")
    o2, _, _ = _org("free")
    for day, secs in ((2, 1000.4), (2, 0.4), (3, 1000.4), (5, 0.6)):
        metering.record(o["id"], "job_cpu_seconds", secs, _uid("e-"), ts=_ts(2025, 9, day), dim="train")
    metering.record(o["id"], "board_minutes", 12.6, _uid("e-"), ts=_ts(2025, 9, 4), dim="emulated")
    metering.record(o["id"], "storage_gb_days", 0.0123, _uid("e-"), ts=_ts(2025, 9, 4), dim="datasets")
    metering.record(o["id"], "sai_compiles", 60, _uid("e-"), ts=_ts(2025, 9, 4))
    metering.record(o2["id"], "sai_compiles", 1, _uid("e-"), ts=_ts(2025, 9, 4))
    commercial.save_settings(o["id"], {**commercial.settings(o["id"]), "billing": {"stripe_customer_id": "cus_TEST1"}})
    ex = billing.meter_events("2025-09", org_ids=[o["id"], o2["id"]])
    assert ex["unmapped_orgs"] == [o2["id"]] and ex["customer_key"] == "stripe_customer_id"
    assert all(set(e) == {"event_name", "timestamp", "identifier", "payload"} for e in ex["events"])
    assert all(e["payload"]["stripe_customer_id"] == "cus_TEST1" and e["payload"]["value"].isdigit()
               for e in ex["events"])
    cpu = [e for e in ex["events"] if e["event_name"] == "sai_cpu_seconds"]
    # cumulative rounding: per-day whole numbers that add up to the rounded monthly total (2001.8 -> 2002)
    assert [int(e["payload"]["value"]) for e in cpu] == [1001, 1000, 1]
    assert sum(int(e["payload"]["value"]) for e in cpu) == 2002
    assert all(_ts(2025, 9, 1, 0) <= e["timestamp"] < _ts(2025, 10, 1, 0) for e in ex["events"])
    assert cpu[0]["timestamp"] == _ts(2025, 9, 2, 23, 59, 59)
    names = {e["event_name"]: e["payload"]["value"] for e in ex["events"]}
    assert names["sai_board_minutes_emulated"] == "13" and names["sai_storage_mb_days"] == "12"
    assert names["sai_compiles"] == "60" and "sai_board_minutes_physical" not in names
    # identifiers are deterministic (a re-export is deduplicated by Stripe) and unique
    again = billing.meter_events("2025-09", org_ids=[o["id"]])
    assert [e["identifier"] for e in again["events"]] == [e["identifier"] for e in ex["events"]]
    assert len({e["identifier"] for e in ex["events"]}) == len(ex["events"])
    assert not ex["closed"]
    with_ids = billing.meter_events("2025-09", org_ids=[o2["id"]], unmapped="org_id")
    assert with_ids["events"][0]["payload"]["stripe_customer_id"] == o2["id"]
    rows = list(csv.reader(io.StringIO(billing.meter_events_csv(ex))))
    assert rows[0] == ["identifier", "timestamp", "event_name", "stripe_customer_id", "value"]
    assert len(rows) == len(ex["events"]) + 1

    # the statement: free plan 50 compiles included -> 10 over
    st = billing.statement(o["id"], "2025-09", prices={"currency": "EUR", "sai_compiles": 0.5})
    comp = {ln["item"]: ln for ln in st["lines"]}["sai_compiles"]
    assert (comp["quantity"], comp["included"], comp["overage"], comp["amount"]) == (60, 50, 10, 5.0)
    assert st["total_amount"] == 5.0 and st["currency"] == "EUR"

    # the export tool: closes the period (idempotent), writes the four files
    import importlib.util
    spec = importlib.util.spec_from_file_location("billing_export", config.ROOT / "tools" / "billing_export.py")
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)
    cmap = tmp_path / "map.json"
    cmap.write_text(json.dumps({o2["id"]: "cus_TWO"}))
    args = ["--period", "2025-09", "--out", str(tmp_path / "out"), "--org", o["id"], "--org", o2["id"],
            "--customer-map", str(cmap)]
    assert tool.main(args) == 2                              # not closed: refuses without --close / --allow-open
    assert tool.main(args + ["--close"]) == 0
    assert tool.main(args + ["--close"]) == 0                # closing twice is fine
    out = tmp_path / "out"
    ev = json.loads((out / "stripe_meter_events_2025-09.json").read_text())
    assert ev["closed"] and not ev["unmapped_orgs"]
    assert {e["payload"]["stripe_customer_id"] for e in ev["events"]} == {"cus_TEST1", "cus_TWO"}
    sts = json.loads((out / "statements_2025-09.json").read_text())["statements"]
    assert {s["org_id"] for s in sts} == {o["id"], o2["id"]} and all(s["closed"] for s in sts)
    rows = list(csv.DictReader(io.StringIO((out / "statements_2025-09.csv").read_text())))
    assert {r["item"] for r in rows} == set(commercial.ALLOWANCES) and len(rows) == 2 * len(commercial.ALLOWANCES)


# ---- API and scoping ------------------------------------------------------------------------------------------------
def test_usage_api_is_scoped_to_the_organisation():
    a, _, ta = _org("standard")
    b, _, tb = _org("standard")
    prj = _uid("prj_r19")
    with db.conn() as c:
        c.execute("INSERT INTO projects (id, name, created, org_id) VALUES (?,?,?,?)", (prj, "Bearing", db.now(), a["id"]))
    metering.record(a["id"], "job_cpu_seconds", 3600, _uid("a-"), ts=_ts(2025, 10, 2), dim="train", project_id=prj)
    metering.record(a["id"], "board_minutes", 5, _uid("a-"), ts=_ts(2025, 10, 3), dim="physical", project_id=prj)
    metering.record(b["id"], "job_cpu_seconds", 99, _uid("b-"), ts=_ts(2025, 10, 2), dim="train")
    ca = _client(ta)
    r = ca.get("/api/org/usage?period=2025-10")
    assert r.status_code == 200, r.text
    d = r.json()
    assert d["org"]["id"] == a["id"] and d["totals"]["job_cpu_seconds"]["value"] == 3600
    assert d["totals"]["board_minutes"]["by_dim"] == {"physical": 5}
    assert len(d["daily"]) == 31 and d["daily"][1]["job_cpu_seconds"] == 3600
    assert d["projects"][0]["project_id"] == prj and d["projects"][0]["name"] == "Bearing"
    assert {q["key"] for q in d["quotas"]} == set(commercial.ALLOWANCES)
    # another organisation's id is ignored for an org admin (their own usage comes back)
    assert ca.get(f"/api/org/usage?period=2025-10&org_id={b['id']}").json()["org"]["id"] == a["id"]
    assert ca.get("/api/org/usage?period=2025-1x").status_code == 400
    st = ca.get("/api/org/usage/statement?period=2025-10&format=csv")
    assert st.status_code == 200 and st.text.startswith("org_id,") and b["id"] not in st.text
    assert ca.get("/api/admin/usage").status_code == 403
    assert ca.post("/api/admin/billing/close", json={"period": "2025-10"}).status_code == 403
    assert ca.get("/api/admin/billing/export?period=2025-10").status_code == 403
    # an engineer of the organisation does not see billing
    eng = auth.create_user(a["id"], _uid("eng") + "@meter.test", "Eng", "engineer", "meter-pass-123")
    assert _client(auth.new_session(eng["id"])).get("/api/org/usage").status_code == 403

    # platform admins: any organisation, the cross-organisation view, close and export
    _, tok = _admin()
    cp = _client(tok)
    assert cp.get(f"/api/org/usage?period=2025-10&org_id={b['id']}").json()["totals"]["job_cpu_seconds"]["value"] == 99
    rows = {o["id"]: o for o in cp.get("/api/admin/usage?period=2025-10").json()["orgs"]}
    assert rows[a["id"]]["totals"]["job_cpu_seconds"] == 3600 and rows[b["id"]]["totals"]["job_cpu_seconds"] == 99
    assert rows[auth.PLATFORM_ORG]["internal"] is True
    assert cp.post(f"/api/admin/orgs/{a['id']}/billing", json={"stripe_customer_id": "cus_A"}).json() == \
        {"stripe_customer_id": "cus_A"}
    assert cp.post(f"/api/admin/orgs/{a['id']}/billing", json={"stripe_customer_id": "bad id!"}).status_code == 400
    ex = cp.get("/api/admin/billing/export?period=2025-10").json()
    assert {e["payload"]["stripe_customer_id"] for e in ex["events"]} >= {"cus_A"} and b["id"] in ex["unmapped_orgs"]
    assert cp.get("/api/admin/billing/export?period=2025-10&format=csv").text.startswith("identifier,timestamp")
    cur = metering.current_period()
    assert cp.post("/api/admin/billing/close", json={"period": cur}).status_code == 409    # still running
    assert cp.post("/api/admin/metering/storage-snapshot").status_code == 200


def test_migration_and_upsert_free_sql():
    """The events table exists with its unique key on both databases; the insert needs no db.UPSERT_KEYS entry."""
    with db.conn() as c:
        c.execute("SELECT id, org_id, meter, dim, value, ts, day, period, source_id, project_id, job_id, detail,"
                  " created FROM usage_events LIMIT 1").fetchall()
        c.execute("SELECT org_id, period, closed, closed_by, statement FROM billing_periods LIMIT 1").fetchall()
        c.execute("SELECT started FROM hil_runs LIMIT 1").fetchall()
    assert "usage_events" not in db.UPSERT_KEYS
    assert Path(config.ROOT / "docs" / "BILLING.md").exists()
