# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Round 20 - onboarding analytics, in-app tours and the welcome email.

Funnel events derived from the API's own actions (and the one browser-reported step, validated and rate limited),
the admin funnel (conversion, drop-off, median time to a first model, by board and data, date range, CSV, scoping),
retention; per-user tour state; the mail outbox (off by default, queued never sent in a request, retries, opt-out,
dedupe, no secrets) with a stub transport and a fake local SMTP server. No SAI and no real network."""

from __future__ import annotations

import os
import re
import socketserver
import tempfile
import threading
import time
import uuid
from email import message_from_bytes
from email import policy as email_policy
from pathlib import Path

os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))
os.environ.setdefault("SAI_PLATFORM_ADMIN_EMAIL", "admin@test.local")
os.environ.setdefault("SAI_PLATFORM_ADMIN_PASSWORD", "admin-pass-123")

import pytest  # noqa: E402

from backend import auth, config, db, mail, pipeline, retention, sso, store  # noqa: E402
from backend import onboarding_events as obe  # noqa: E402

db.init()
auth.bootstrap()

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _paused_queue():
    was = pipeline.paused()
    pipeline.pause_workers(True)
    yield
    pipeline.pause_workers(was)


@pytest.fixture(autouse=True)
def _no_smtp(monkeypatch):
    """Email is off unless a test turns it on; nothing ever reaches a real network."""
    for k in list(os.environ):
        if k.startswith("SAI_PLATFORM_SMTP_"):
            monkeypatch.delenv(k)
    monkeypatch.setattr(mail, "TRANSPORT", _refuse)


def _refuse(msg, s):
    raise AssertionError("no transport configured for this test")


def _client():
    from fastapi.testclient import TestClient

    from backend.app import app
    return TestClient(app)


def _login(c, email, pw="password-123"):
    r = c.post("/api/auth/login", json={"email": email, "password": pw})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


def _admin(c):
    return _login(c, os.environ["SAI_PLATFORM_ADMIN_EMAIL"], os.environ["SAI_PLATFORM_ADMIN_PASSWORD"])


def _org(c, roles=("engineer",)):
    ah = _admin(c)
    tag = uuid.uuid4().hex[:6]
    org = c.post("/api/admin/orgs", headers=ah, json={"name": f"R20 {tag}", "tier": "professional"}).json()
    hs, ids = [], []
    for i, role in enumerate(roles):
        email = f"{role}{i}-{tag}@r20-{tag}.test"
        r = c.post("/api/admin/users", headers=ah, json={"email": email, "name": f"{role} {i}", "role": role,
                                                         "password": "password-123", "org_id": org["id"]})
        assert r.status_code == 200, r.text
        ids.append(r.json()["id"])
        hs.append(_login(c, email))
    return org, hs, ids


def _events(uid):
    return obe.events_of(uid)


def _finish(jid, status, train_done=True):
    stages = [{"key": "train", "status": "done" if train_done else "failed"},
              {"key": "plan", "status": "failed" if status == "failed" and train_done else "pending"}]
    with db.conn() as c:
        c.execute("UPDATE jobs SET status=?, stages=?, error=? WHERE id=?",
                  (status, db.j(stages), None if status == "succeeded" else "x", jid))


def _guide_to_training(c, h, board="md6605", sid="gas-sensing"):
    assert c.get("/api/onboarding", headers=h).json()["show"] is True
    c.put("/api/onboarding", headers=h, json={})
    c.put("/api/onboarding", headers=h, json={"board": board, "step": "data"})
    d = c.post(f"/api/samples/{sid}", headers=h, json={"train": False}).json()["dataset"]
    assert c.put("/api/onboarding", headers=h, json={"dataset_id": d["id"], "step": "train"}).status_code == 200
    r = c.post("/api/onboarding/train", headers=h, json={})
    assert r.status_code == 200, r.text
    return d, r.json()["job"]["id"]


# ---- schema ----------------------------------------------------------------------------------------------------------
def test_migration_adds_the_round20_tables():
    assert db.version() == len(db.MIGRATIONS)
    with db.conn() as c:
        c.execute("SELECT user_id, org_id, event, detail, ref, ts FROM onboarding_events LIMIT 1").fetchall()
        c.execute("SELECT user_id, tour, status, updated FROM ui_tours LIMIT 1").fetchall()
        c.execute("SELECT id, dedupe, user_id, org_id, kind, subject, body_text, body_html, status, attempts,"
                  " next_try, last_error, created, sent FROM mail_outbox LIMIT 1").fetchall()
        c.execute("SELECT user_id, mail_opt_out, updated FROM user_prefs LIMIT 1").fetchall()
    assert "INSERT OR REPLACE" not in db.MIGRATIONS[-1]


# ---- funnel events derived from the API's actions ----------------------------------------------------------------------
def test_the_guide_records_each_step_once_from_what_the_api_sees():
    c = _client()
    org, (h,), (uid,) = _org(c)
    d, jid = _guide_to_training(c, h)
    ev = _events(uid)
    assert set(ev) == {"shown", "started", "board", "data", "train_started"}
    assert ev["board"]["detail"] == {"board": "md6605"}
    assert ev["data"]["detail"] == {"kind": "sample", "template": "gas-sense", "sample_id": "gas-sensing"}
    assert ev["train_started"]["ref"] == jid and ev["train_started"]["detail"]["board"] == "md6605"
    first = ev["board"]["ts"]
    c.put("/api/onboarding", headers=h, json={"board": "cortex-m7"})        # a second choice: the first is kept
    assert _events(uid)["board"] == {"ts": first, "detail": {"board": "md6605"}, "ref": None}
    with db.conn() as cc:
        n = cc.execute("SELECT COUNT(*) FROM onboarding_events WHERE user_id=?", (uid,)).fetchone()[0]
    assert n == 5
    # the training ends: the after-job hook (jobqueue._after) records it
    _finish(jid, "succeeded")
    pipeline._after(jid, "train")
    ev = _events(uid)
    assert ev["train_finished"]["ref"] == jid and ev["train_finished"]["detail"]["compiled"] is True
    assert "train_failed" not in ev
    c.put("/api/onboarding", headers=h, json={"completed": True})
    assert "finished" in _events(uid) and "dismissed" not in _events(uid)
    assert org["id"] == _events_org(uid)


def _events_org(uid):
    with db.conn() as c:
        return c.execute("SELECT DISTINCT org_id FROM onboarding_events WHERE user_id=?", (uid,)).fetchone()[0]


def test_a_model_trained_without_the_compiler_counts_as_trained_a_job_failing_earlier_does_not():
    c = _client()
    _, (h1,), (u1,) = _org(c)
    _, (h2,), (u2,) = _org(c)                                     # another org: the first one has a project now
    _, j1 = _guide_to_training(c, h1)
    _finish(j1, "failed", train_done=True)                       # stopped at planning: no SAI on this server
    c.get("/api/onboarding/results", headers=h1)                  # seen when its results are read, too
    ev = _events(u1)
    assert ev["train_finished"]["detail"] == {"status": "failed", "compiled": False} and "train_failed" not in ev
    _, j2 = _guide_to_training(c, h2, sid="vibration-bearing")
    _finish(j2, "failed", train_done=False)
    obe.job_ended(j2, "train", "failed")
    ev = _events(u2)
    assert ev["train_failed"]["ref"] == j2 and "train_finished" not in ev
    assert obe.job_ended("job_nope", "train", "failed") is None and obe.job_ended(j2, "automl", "failed") is None


def test_dismissing_is_recorded_with_the_step():
    c = _client()
    _, (h,), (uid,) = _org(c)
    c.put("/api/onboarding", headers=h, json={"board": "md6605", "step": "data"})
    c.put("/api/onboarding", headers=h, json={"dismissed": True})
    ev = _events(uid)
    assert ev["dismissed"]["detail"] == {"step": "data"} and {"shown", "started", "board"} <= set(ev)


def test_data_kind_from_the_dataset():
    started = 1000.0
    assert obe.data_kind({"sample_id": "x", "created": 1.0}, started) == "sample"
    assert obe.data_kind({"source": "csv", "created": 2000.0}, started) == "csv"
    assert obe.data_kind({"source": "wav-zip", "created": 2000.0}, started) == "csv"
    assert obe.data_kind({"source": "recordings", "created": 2000.0}, started) == "recording"
    assert obe.data_kind({"source": "csv", "created": 10.0}, started) == "existing"     # before the guide started
    assert obe.data_kind({"source": "synthetic", "created": 2000.0}, started) == "existing"


def test_an_existing_dataset_is_recorded_as_existing():
    c = _client()
    org, (h,), (uid,) = _org(c)
    did = "ds_" + uuid.uuid4().hex[:10]
    store.add_dataset({"id": did, "name": "old", "shape": [1, 1, 64], "labels": ["a", "b"], "source": "csv",
                       "task": "classification", "template": "gas-sense"}, org["id"])
    time.sleep(0.01)
    c.put("/api/onboarding", headers=h, json={"board": "md6605"})
    assert c.put("/api/onboarding", headers=h, json={"dataset_id": did}).status_code == 200
    assert _events(uid)["data"]["detail"]["kind"] == "existing"


def test_concurrent_records_insert_one_row():
    uid = "usr_" + uuid.uuid4().hex[:10]
    out = []
    ts = [threading.Thread(target=lambda: out.append(obe.record(uid, "org_x", "board", {"board": "md6605"})))
          for _ in range(6)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    obe.forget_cache()
    assert sum(out) == 1 and obe.record(uid, "org_x", "board") is False
    with pytest.raises(ValueError):
        obe.record(uid, "org_x", "made_up")


# ---- the one browser-reported step ---------------------------------------------------------------------------------------
def test_results_viewed_is_validated_and_recorded_once():
    c = _client()
    _, (h,), (uid,) = _org(c)
    assert c.post("/api/onboarding/events", headers=h, json={"event": "results_viewed"}).status_code == 409
    _, jid = _guide_to_training(c, h)
    assert c.post("/api/onboarding/events", headers=h, json={"event": "results_viewed"}).status_code == 409
    for bad in ("finished", "board", "<script>"):
        assert c.post("/api/onboarding/events", headers=h, json={"event": bad}).status_code == 400
    _finish(jid, "succeeded")
    r = c.post("/api/onboarding/events", headers=h, json={"event": "results_viewed"})
    assert r.status_code == 200 and r.json()["recorded"] is True
    assert c.post("/api/onboarding/events", headers=h, json={"event": "results_viewed"}).json()["recorded"] is False
    ev = _events(uid)
    assert ev["results_viewed"]["ref"] == jid and "train_finished" in ev
    assert "finished" not in ev                                   # the browser cannot report the other steps


def test_browser_events_and_tour_saves_are_rate_limited(monkeypatch):
    c = _client()
    _, (h,), _ = _org(c)
    monkeypatch.setenv("SAI_PLATFORM_RATE_LIMITS", "client_event=3/60")
    codes = [c.put("/api/tours", headers=h, json={"tour": "automl", "status": "seen"}).status_code
             for _ in range(4)]
    assert codes == [200, 200, 200, 429]
    r = c.post("/api/onboarding/events", headers=h, json={"event": "results_viewed"})
    assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1


# ---- the admin view ---------------------------------------------------------------------------------------------------
def _seed(org_id, users):
    """users: [(uid, start_ts, {event: offset_seconds}, board, data_detail)]"""
    for uid, start, evs, board, data in users:
        uid = f"{org_id}-{uid}"
        for e, off in evs.items():
            detail = {"board": board} if e == "board" else data if e == "data" else {}
            obe.record(uid, org_id, e, detail, ts=start + off)
    obe.forget_cache()


def test_funnel_conversion_drop_off_median_and_breakdowns():
    org = "org_" + uuid.uuid4().hex[:8]
    t0 = time.time() - 5 * 86400
    sample = {"kind": "sample", "sample_id": "gas-sensing"}
    full = {"shown": 0, "started": 10, "board": 20, "data": 30, "train_started": 40, "train_finished": 160,
            "results_viewed": 170, "finished": 180}
    _seed(org, [
        ("u1", t0, full, "md6605", sample),
        ("u2", t0, {**full, "train_finished": 400}, "cortex-m7", {"kind": "csv"}),
        ("u3", t0, {k: v for k, v in full.items() if k in ("shown", "started", "board", "data", "train_started")}
         | {"train_failed": 90}, "md6605", sample),
        ("u4", t0, {"shown": 0, "started": 5, "dismissed": 8}, None, None),
        ("u5", t0, {"shown": 0}, None, None),
        ("u6", t0 - 60 * 86400, full, "md6605", sample),                 # outside the date range below
    ])
    f = obe.funnel(org, t0 - 86400, t0 + 86400)
    s = {x["event"]: x for x in f["steps"]}
    assert f["users"] == 5 and s["shown"]["users"] == 5 and s["started"]["users"] == 4
    assert s["board"]["users"] == 3 and s["board"]["drop_off"] == 1 and s["board"]["step_conversion"] == 0.75
    assert s["train_finished"]["users"] == 2 and s["train_finished"]["conversion"] == 0.4
    assert s["finished"]["users"] == 2 and s["shown"]["step_conversion"] is None
    assert f["failed"] == 1 and f["dismissed"] == 1
    assert f["median_minutes_to_model"] == round((160 + 400) / 2 / 60, 1)
    bb = {r["key"]: r for r in f["by_board"]}
    assert bb["md6605"]["users"] == 2 and bb["md6605"]["trained"] == 1 and bb["md6605"]["failed"] == 1
    assert bb["cortex-m7"]["median_minutes_to_model"] == round(400 / 60, 1)
    bd = {r["key"]: r for r in f["by_data"]}
    assert bd["sample: gas-sensing"]["users"] == 2 and bd["csv"]["trained"] == 1
    assert f["data_kinds"] == {"sample": 2, "csv": 1, "recording": 0, "existing": 0}
    assert obe.funnel(org)["users"] == 6                                  # no range: everyone
    csv_text = obe.csv_export(f)
    assert "funnel,train_finished,2,0.4" in csv_text and "board,md6605,2" in csv_text
    assert "u1" not in csv_text                                           # aggregates only


def test_org_admin_sees_only_their_organisation():
    c = _client()
    org_a, (ha, ea), (ua, _) = _org(c, ("admin", "engineer"))
    org_b, (hb,), (ub,) = _org(c, ("admin",))
    c.get("/api/onboarding", headers=ea)
    c.put("/api/onboarding", headers=ea, json={"board": "md6605"})
    c.get("/api/onboarding", headers=hb)
    for url in (f"/api/admin/onboarding?org_id={org_a['id']}", "/api/admin/onboarding?org_id=*",
                "/api/admin/onboarding"):
        r = c.get(url, headers=hb).json()
        ids = {p["id"] for p in r["users_progress"]}
        assert ids == {ub} and r["users"] == 1 and r["org_id"] == org_b["id"], url
    r = c.get("/api/admin/onboarding", headers=ha).json()
    prog = {p["email"]: p for p in r["users_progress"]}
    eng = next(p for p in prog.values() if p["role"] == "engineer")
    assert eng["furthest"] == "board" and eng["board"] == "md6605" and len(prog) == 2
    assert set(eng) >= {"name", "email", "role", "steps", "last"} and "host" not in r["mail"]
    csv_b = c.get(f"/api/admin/onboarding/export?org_id={org_a['id']}", headers=hb)
    assert csv_b.status_code == 200 and csv_b.headers["content-type"].startswith("text/csv")
    assert "funnel,board,0" in csv_b.text                                 # B's own org: nobody chose a board
    assert c.get("/api/admin/onboarding", headers=ea).status_code == 403  # engineers: no admin view
    assert c.get("/api/admin/onboarding?from=2026-13-01", headers=ha).status_code == 400


def test_platform_admin_sees_every_organisation_or_one():
    c = _client()
    org_a, (ea,), (ua,) = _org(c)
    c.get("/api/onboarding", headers=ea)
    ah = _admin(c)
    one = c.get(f"/api/admin/onboarding?org_id={org_a['id']}", headers=ah).json()
    assert one["users"] == 1 and [p["id"] for p in one["users_progress"]] == [ua]
    every = c.get("/api/admin/onboarding?org_id=*", headers=ah).json()
    assert every["users"] >= 1 and every["users_progress"] is None and "host" in every["mail"]
    assert c.get("/api/admin/onboarding?org_id=org_nope", headers=ah).status_code == 404
    today = time.strftime("%Y-%m-%d", time.gmtime())
    r = c.get(f"/api/admin/onboarding?org_id={org_a['id']}&from={today}&to={today}", headers=ah).json()
    assert r["users"] == 1
    r = c.get(f"/api/admin/onboarding?org_id={org_a['id']}&from=2020-01-01&to=2020-01-31", headers=ah).json()
    assert r["users"] == 0


def test_retention_sweep_deletes_old_events(monkeypatch):
    org = "org_" + uuid.uuid4().hex[:8]
    _seed(org, [("old", time.time() - 30 * 86400, {"shown": 0}, None, None),
                ("new", time.time() - 5 * 86400, {"shown": 0}, None, None)])
    monkeypatch.setenv("SAI_PLATFORM_ONBOARDING_EVENTS_DAYS", "10")
    assert obe.retention_days() == 10
    rep = retention.sweep()
    assert rep["removed"].get("onboarding_events", 0) >= 1
    assert obe.funnel(org)["users"] == 1
    monkeypatch.setenv("SAI_PLATFORM_ONBOARDING_EVENTS_DAYS", "bad")
    assert obe.retention_days() == 400


# ---- tours ------------------------------------------------------------------------------------------------------------
def test_tour_state_is_per_user_and_can_be_replayed():
    c = _client()
    org, (h1, h2), (u1, _) = _org(c, ("researcher", "engineer"))
    t = c.get("/api/tours", headers=h1).json()["tours"]
    assert set(t) == {"automl", "boards", "studio"} and all(x["status"] == "new" for x in t.values())
    for st in ("seen", "completed"):
        r = c.put("/api/tours", headers=h1, json={"tour": "automl", "status": st})
        assert r.status_code == 200 and r.json()["tours"]["automl"]["status"] == st
    c.put("/api/tours", headers=h1, json={"tour": "boards", "status": "dismissed"})
    assert c.get("/api/tours", headers=h2).json()["tours"]["automl"]["status"] == "new"
    assert obe.tour_stats(org["id"])["automl"]["completed"] == 1
    assert obe.tour_stats(org["id"])["boards"]["dismissed"] == 1
    r = c.put("/api/tours", headers=h1, json={"tour": "automl", "status": "new"})        # Replay tour
    assert r.json()["tours"]["automl"]["status"] == "new"
    assert c.put("/api/tours", headers=h1, json={"tour": "nope", "status": "seen"}).status_code == 400
    assert c.put("/api/tours", headers=h1, json={"tour": "studio", "status": "hacked"}).status_code == 400


def test_the_tours_point_at_elements_the_app_renders():
    js = (ROOT / "frontend" / "app.js").read_text()
    block = js[js.index("const TOURS = {"):js.index("let TOUR_STATE")]
    sels = re.findall(r'sel: "#([a-z0-9-]+)"', block)
    assert len(sels) >= 12
    for s in sels:
        assert f'id="{s}"' in js, s
    for tour in ("automl", "boards", "studio"):
        assert f'autoTour("{tour}")' in js and re.search(rf'helpLink\("[a-z-]+", "{tour}"\)', js)
    assert 'e.key === "Escape"' in js and "ArrowRight" in js and "ArrowLeft" in js
    css = (ROOT / "frontend" / "style.css").read_text()
    assert re.search(r"\.tour-ring \{[^}]*pointer-events: none", css)       # the highlight never blocks the page


# ---- email: off by default, queued, sent by the maintenance loop -------------------------------------------------------
def _smtp_on(monkeypatch, **extra):
    monkeypatch.setenv("SAI_PLATFORM_SMTP_HOST", "smtp.invalid")
    monkeypatch.setenv("SAI_PLATFORM_SMTP_FROM", "SAI Platform <noreply@sai.test>")
    for k, v in extra.items():
        monkeypatch.setenv(f"SAI_PLATFORM_SMTP_{k.upper()}", str(v))


def _outbox(uid):
    with db.conn() as c:
        return [db.row(r) for r in c.execute("SELECT * FROM mail_outbox WHERE user_id=?", (uid,))]


def test_email_is_off_by_default():
    assert not mail.enabled()
    c = _client()
    _, _, (uid,) = _org(c)
    assert _outbox(uid) == [] and mail.flush() == {"sent": 0, "retry": 0, "failed": 0, "skipped": 0}


def test_welcome_email_is_queued_by_the_request_and_sent_by_the_loop(monkeypatch):
    _smtp_on(monkeypatch, password="smtp-secret-pw")
    sent = []
    monkeypatch.setattr(mail, "TRANSPORT", lambda msg, s: sent.append(msg))
    c = _client()
    org, _, (uid,) = _org(c)
    rows = _outbox(uid)
    assert len(rows) == 1 and rows[0]["status"] == "queued" and rows[0]["kind"] == "welcome" and sent == []
    assert mail.welcome(auth.user(uid), "admin") is None                      # once per user
    rep = mail.flush()
    assert rep["sent"] >= 1
    msg = next(m for m in sent if m["To"] == auth.user(uid)["email"])
    assert msg["Subject"] == f"Welcome to {config.BRAND_NAME}" and msg["From"] == "SAI Platform <noreply@sai.test>"
    parts = {p.get_content_type(): p.get_content() for p in msg.walk() if not p.is_multipart()}
    assert set(parts) == {"text/plain", "text/html"}
    for body in parts.values():
        assert org["name"] in body and "Getting started" in body
        assert "password-123" not in body and "smtp-secret-pw" not in body and "token" not in body.lower()
    assert _outbox(uid)[0]["status"] == "sent" and _outbox(uid)[0]["sent"]
    assert mail.flush()["sent"] == 0                                         # nothing twice


def test_welcome_html_escapes_names_and_links_only_the_platform(monkeypatch):
    monkeypatch.setattr(config, "PUBLIC_URL", "https://sai.example.com")
    subj, text, body = mail.welcome_content({"name": "<b>Eve</b>"}, "Org & <i>Co</i>", "admin")
    assert "<b>Eve</b>" not in body and "&lt;b&gt;Eve&lt;/b&gt;" in body and "Org &amp; &lt;i&gt;Co" in body
    assert "https://sai.example.com/#/start" in text and 'href="https://sai.example.com/#/start"' in body
    assert set(re.findall(r'href="([^"]+)"', body)) <= {f"https://sai.example.com{p}" for p in
                                                         ("/", "/#/start", "/#/projects", "/docs/getting-started")}
    monkeypatch.setattr(config, "PUBLIC_URL", "")
    _, text, body = mail.welcome_content({"name": "Eve"}, "Org", "sso")
    assert "http" not in text and "href" not in body and "single sign-on" in text


def test_failed_sends_retry_with_backoff_then_give_up(monkeypatch):
    _smtp_on(monkeypatch)
    calls = []

    def flaky(msg, s):
        calls.append(msg["To"])
        raise OSError("connection refused")
    monkeypatch.setattr(mail, "TRANSPORT", flaky)
    c = _client()
    _, _, (uid,) = _org(c)
    mid = _outbox(uid)[0]["id"]
    now = time.time()
    with db.conn() as cc:                                   # only this test's mail is due
        cc.execute("UPDATE mail_outbox SET next_try=? WHERE status IN ('queued','sending') AND id<>?", (now + 1e6, mid))
    rep = mail.flush(now)
    row = _outbox(uid)[0]
    assert rep["retry"] == 1 and row["status"] == "queued" and row["attempts"] == 1
    assert row["next_try"] == pytest.approx(now + mail.BACKOFF[0]) and "connection refused" in row["last_error"]
    assert mail.flush(now + 10)["retry"] == 0                                # not due yet
    for i in range(2, mail.MAX_ATTEMPTS + 1):
        now = _outbox(uid)[0]["next_try"]
        mail.flush(now)
    row = _outbox(uid)[0]
    assert row["status"] == "failed" and row["attempts"] == mail.MAX_ATTEMPTS and len(calls) == mail.MAX_ATTEMPTS


def test_password_never_lands_in_the_outbox_error(monkeypatch):
    _smtp_on(monkeypatch, password="hunter2-smtp")
    monkeypatch.setattr(mail, "TRANSPORT", lambda m, s: (_ for _ in ()).throw(OSError("auth failed for hunter2-smtp")))
    c = _client()
    _, _, (uid,) = _org(c)
    mid = _outbox(uid)[0]["id"]
    with db.conn() as cc:
        cc.execute("UPDATE mail_outbox SET next_try=? WHERE status IN ('queued','sending') AND id<>?",
                   (time.time() + 1e6, mid))
    mail.flush()
    assert "hunter2" not in _outbox(uid)[0]["last_error"] and "***" in _outbox(uid)[0]["last_error"]


def test_opt_out_and_disabled_users_are_skipped(monkeypatch):
    _smtp_on(monkeypatch)
    sent = []
    monkeypatch.setattr(mail, "TRANSPORT", lambda msg, s: sent.append(msg["To"]))
    c = _client()
    _, (h1, h2), (u1, u2) = _org(c, ("engineer", "engineer"))
    r = c.put("/api/me/notifications", headers=h1, json={"mail_opt_out": True})
    assert r.status_code == 200 and c.get("/api/me/notifications", headers=h1).json()["mail_opt_out"] is True
    with db.conn() as cc:
        cc.execute("UPDATE users SET disabled=1 WHERE id=?", (u2,))
    mail.flush()
    assert _outbox(u1)[0]["status"] == "skipped" and _outbox(u2)[0]["status"] == "skipped"
    assert auth.user(u1)["email"] not in sent
    assert mail.enqueue(auth.user(u1), "other", "s", "t", None, f"other:{u1}") is None     # opted out: not queued
    c.put("/api/me/notifications", headers=h1, json={"mail_opt_out": False})
    assert not mail.opted_out(u1)


def test_outbox_purge_keeps_recent_and_unsent(monkeypatch):
    _smtp_on(monkeypatch)
    monkeypatch.setattr(mail, "TRANSPORT", lambda m, s: None)
    c = _client()
    _, _, (uid,) = _org(c)
    mail.flush()
    with db.conn() as cc:
        cc.execute("UPDATE mail_outbox SET created=? WHERE user_id=?", (time.time() - 40 * 86400, uid))
    assert mail.purge() >= 1 and _outbox(uid) == []


def test_sso_users_are_welcomed_at_their_first_sign_in(monkeypatch):
    _smtp_on(monkeypatch)
    c = _client()
    org, _, _ = _org(c)
    dom = f"sso-{uuid.uuid4().hex[:6]}.test"
    cfg = {"domains": [dom], "default_role": "engineer"}
    from backend import ssodomains            # new accounts at sign-in need a verified domain (round 20 security)
    ssodomains.mark_verified(org["id"], dom, "test")
    u = sso.provision(org["id"], cfg, "https://idp.test", {"sub": "s1", "email": f"jit@{dom}", "name": "Jit"})
    assert [r["kind"] for r in _outbox(u["id"])] == ["welcome"] and "first signed in" in _outbox(u["id"])[0]["body_text"]
    sso.provision(org["id"], cfg, "https://idp.test", {"sub": "s1", "email": f"jit@{dom}"})
    assert len(_outbox(u["id"])) == 1
    # a SCIM-provisioned user: nothing at provisioning, the welcome at the first single sign-on
    s = auth.create_user(org["id"], f"scim@{dom}", "Scim", "engineer", None)
    with db.conn() as cc:
        cc.execute("INSERT INTO scim_users (user_id, org_id, external_id, data, deleted, created, updated)"
                   " VALUES (?,?,?,?,0,?,?)", (s["id"], org["id"], "x", "{}", db.now(), db.now()))
    assert _outbox(s["id"]) == []
    sso.provision(org["id"], cfg, "https://idp.test", {"sub": "s2", "email": f"scim@{dom}"})
    rows = _outbox(s["id"])
    assert len(rows) == 1 and "identity provider" in rows[0]["body_text"]
    # an existing password user linking SSO later gets no welcome
    p = auth.create_user(org["id"], f"pw@{dom}", "Pw", "engineer", "password-123")
    sso.provision(org["id"], cfg, "https://idp.test", {"sub": "s3", "email": f"pw@{dom}"})
    assert _outbox(p["id"]) == []


def test_the_maintenance_loop_flushes_the_outbox():
    src = (ROOT / "backend" / "jobqueue.py").read_text()
    loop = src[src.index("def work_forever"):src.index("def start_inprocess_workers")]
    assert "mail.flush()" in loop and "job_ended" in src
    ret = (ROOT / "backend" / "retention.py").read_text()
    assert "onboarding_events.purge(now)" in ret and "mail.purge(now)" in ret


# ---- a fake SMTP server on localhost: the real smtplib path ---------------------------------------------------------------
class _SMTPHandler(socketserver.StreamRequestHandler):
    def handle(self):
        srv = self.server
        w = self.wfile.write
        w(b"220 fake.test ESMTP\r\n")
        while True:
            line = self.rfile.readline()
            if not line:
                return
            cmd = line.decode("ascii", "replace").strip()
            up = cmd.upper()
            if up.startswith("EHLO"):
                w(b"250-fake.test\r\n250 8BITMIME\r\n")
            elif up.startswith("HELO"):
                w(b"250 fake.test\r\n")
            elif up.startswith("MAIL FROM"):
                srv.env = {"from": cmd[10:], "rcpt": []}
                w(b"250 OK\r\n")
            elif up.startswith("RCPT TO"):
                srv.env["rcpt"].append(cmd[8:])
                w(b"250 OK\r\n")
            elif up == "DATA":
                w(b"354 go ahead\r\n")
                buf = []
                while True:
                    ln = self.rfile.readline()
                    if ln in (b".\r\n", b".\n", b""):
                        break
                    buf.append(ln[1:] if ln.startswith(b"..") else ln)
                srv.received.append((srv.env, b"".join(buf)))
                w(b"250 queued\r\n")
            elif up == "QUIT":
                w(b"221 bye\r\n")
                return
            else:
                w(b"250 OK\r\n")


@pytest.fixture
def fake_smtp():
    srv = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _SMTPHandler)
    srv.daemon_threads = True
    srv.received = []
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield srv
    srv.shutdown()
    srv.server_close()


def test_welcome_email_through_a_local_smtp_server(monkeypatch, fake_smtp):
    monkeypatch.setattr(mail, "TRANSPORT", None)                     # the real smtplib transport
    monkeypatch.setenv("SAI_PLATFORM_SMTP_HOST", "127.0.0.1")
    monkeypatch.setenv("SAI_PLATFORM_SMTP_PORT", str(fake_smtp.server_address[1]))
    monkeypatch.setenv("SAI_PLATFORM_SMTP_SECURITY", "none")
    monkeypatch.setenv("SAI_PLATFORM_SMTP_FROM", "noreply@sai.test")
    monkeypatch.setenv("SAI_PLATFORM_SMTP_TIMEOUT", "5")
    c = _client()
    _, _, (uid,) = _org(c)
    mid = _outbox(uid)[0]["id"]
    with db.conn() as cc:                                            # earlier tests' leftovers stay out of it
        cc.execute("UPDATE mail_outbox SET next_try=? WHERE status IN ('queued','sending') AND id<>?",
                   (time.time() + 1e6, mid))
    assert mail.flush()["sent"] == 1
    email = auth.user(uid)["email"]
    env, raw = fake_smtp.received[-1]
    assert email in env["rcpt"][0] and "noreply@sai.test" in env["from"]
    msg = message_from_bytes(raw, policy=email_policy.default)
    assert msg["To"] == email and msg["Auto-Submitted"] == "auto-generated"
    assert msg.get_body(("plain",)).get_content().startswith("Hello ")
    assert "<ol>" in msg.get_body(("html",)).get_content()
