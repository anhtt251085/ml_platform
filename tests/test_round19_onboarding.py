# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Round 19 - customer onboarding: the per-user first-run state (API + migration), the board catalog in plain
language, one-click sample projects (org scoping, double-click safety), the first-model endpoint and its results
(accuracy, RAM / flash / latency against the board's budget; estimates without the compiler), and the served
getting-started guide. No SAI needed: the job queue is paused, results are written by hand."""

from __future__ import annotations

import os
import tempfile
import threading
import uuid

os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))
os.environ.setdefault("SAI_PLATFORM_ADMIN_EMAIL", "admin@test.local")
os.environ.setdefault("SAI_PLATFORM_ADMIN_PASSWORD", "admin-pass-123")

import pytest  # noqa: E402

from backend import auth, db, onboarding, pipeline, sai_engine, store  # noqa: E402

db.init()
auth.bootstrap()


@pytest.fixture(autouse=True)
def _paused_queue():
    """Jobs these tests create stay queued: an active first model is what the reuse guard looks at."""
    was = pipeline.paused()
    pipeline.pause_workers(True)
    yield
    pipeline.pause_workers(was)


def _client():
    from fastapi.testclient import TestClient

    from backend.app import app
    return TestClient(app)


def _h(c, email, pw):
    r = c.post("/api/auth/login", json={"email": email, "password": pw})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


def _admin(c):
    return _h(c, os.environ["SAI_PLATFORM_ADMIN_EMAIL"], os.environ["SAI_PLATFORM_ADMIN_PASSWORD"])


def _org(c, roles=("engineer",)):
    ah = _admin(c)
    tag = uuid.uuid4().hex[:6]
    org = c.post("/api/admin/orgs", headers=ah, json={"name": f"Onb {tag}", "tier": "professional"}).json()
    out = []
    for i, role in enumerate(roles):
        email = f"{role}{i}-{tag}@onb-{tag}.test"
        r = c.post("/api/admin/users", headers=ah, json={"email": email, "name": role, "role": role,
                                                         "password": "password-123", "org_id": org["id"]})
        assert r.status_code == 200, r.text
        out.append(_h(c, email, "password-123"))
    return org, out


# ---- state ---------------------------------------------------------------------------------------------------------
def test_migration_adds_the_onboarding_table():
    assert db.version() == len(db.MIGRATIONS)
    with db.conn() as c:
        c.execute("SELECT user_id, org_id, state, created, updated FROM onboarding LIMIT 1").fetchall()


def test_new_user_sees_the_guide_until_dismissed_and_state_is_per_user():
    c = _client()
    _, (h1, h2) = _org(c, ("engineer", "manager"))
    r = c.get("/api/onboarding", headers=h1).json()
    assert r["show"] is True and r["started"] is False and r["steps"] == ["board", "data", "train", "results"]
    assert r["state"]["step"] == "board" and r["first_model"]["sizes"] == ["tiny"]
    r = c.put("/api/onboarding", headers=h1, json={"board": "md6605", "step": "data"})
    assert r.status_code == 200 and r.json()["started"] and r.json()["state"]["board"] == "md6605"
    assert c.get("/api/onboarding", headers=h2).json()["state"]["board"] is None       # one row per user
    r = c.put("/api/onboarding", headers=h1, json={"dismissed": True}).json()
    assert r["show"] is False and r["state"]["board"] == "md6605"                      # the rest is kept
    r = c.post("/api/onboarding/reset", headers=h1).json()
    assert r["show"] is True and r["state"]["board"] is None and r["state"]["step"] == "board"
    r = c.put("/api/onboarding", headers=h1, json={"completed": True}).json()
    assert r["show"] is False
    assert c.get("/api/onboarding", headers=h2).json()["show"] is True


def test_put_validates_every_reference():
    c = _client()
    _, (h,) = _org(c)
    assert c.put("/api/onboarding", headers=h, json={"board": "esp32-s3"}).status_code == 400     # roadmap board
    assert c.put("/api/onboarding", headers=h, json={"board": "nope"}).status_code == 400
    assert c.put("/api/onboarding", headers=h, json={"step": "deploy"}).status_code == 400
    assert c.put("/api/onboarding", headers=h, json={"template_id": "no-such"}).status_code == 404
    assert c.put("/api/onboarding", headers=h, json={"dataset_id": "ds_0000000000"}).status_code == 404
    assert c.put("/api/onboarding", headers=h, json={"job_id": "job_0000000000"}).status_code == 404
    with pytest.raises(onboarding.OnboardingError):
        onboarding.save_state("usr_x", None, {"secret": 1})


def test_existing_org_with_projects_is_not_taken_over():
    c = _client()
    org, (h,) = _org(c)
    store.create_project("old", "gas-sense", "ds_x", {}, "job_x", org["id"])
    r = c.get("/api/onboarding", headers=h).json()
    assert r["show"] is False and r["started"] is False                      # offered from the menu, not pushed
    assert c.put("/api/onboarding", headers=h, json={}).json()["show"] is True  # opening it starts it


def test_board_catalog_in_plain_language():
    c = _client()
    _, (h,) = _org(c)
    bs = {b["id"]: b for b in c.get("/api/onboarding", headers=h).json()["boards"]}
    md = bs["md6605"]
    assert md["selectable"] and md["ram_kb"] == 8 and md["flash_kb"] == 128 and md["clock_mhz"] == 66.7
    t = sai_engine.TARGETS["md6605"]["budget"]
    assert md["budget"] == {"ram": t["workspace"] + t["stack"], "flash": t["flash"]} and md["model_ram_kb"] == 6
    assert "8 KB RAM" in md["summary"] and "66.7 MHz" in md["summary"] and md["good_for"]
    assert bs["cortex-m7"]["ram_kb"] == 512 and bs["cortex-m7"]["clock_mhz"] == 480
    assert all(not b["selectable"] for k, b in bs.items() if k not in sai_engine.MCU_TARGETS)


# ---- samples ---------------------------------------------------------------------------------------------------------
def test_samples_cover_the_use_cases_and_are_labelled_synthetic():
    c = _client()
    _, (h,) = _org(c)
    ss = {s["id"]: s for s in c.get("/api/samples", headers=h).json()}
    for sid, tid in (("vibration-bearing", "bearing-fault"), ("keyword-spotting", "kws"), ("gas-sensing", "gas-sense")):
        assert ss[sid]["template_id"] == tid
    assert len(ss) == len(onboarding.SAMPLES) >= 10
    assert all(s["synthetic"] and "synthetic" in s["note"].lower() for s in ss.values())
    assert c.post("/api/samples/no-such", headers=h, json={}).status_code == 404
    assert c.post("/api/samples/gas-sensing", headers=h, json={"board": "x"}).status_code == 400


def test_sample_dataset_is_made_once_per_org_and_scoped():
    c = _client()
    _, (h1,) = _org(c)
    _, (h2,) = _org(c)
    r = c.post("/api/samples/gas-sensing", headers=h1, json={"train": False})
    assert r.status_code == 200, r.text
    d = r.json()["dataset"]
    assert r.json()["reused_dataset"] is False and r.json()["job"] is None
    assert d["synthetic"] and d["licence"] == "synthetic" and d["sample_id"] == "gas-sensing"
    assert "synthetic" in d["name"].lower() and d["template"] == "gas-sense"
    r2 = c.post("/api/samples/gas-sensing", headers=h1, json={"train": False}).json()
    assert r2["reused_dataset"] is True and r2["dataset"]["id"] == d["id"]
    o2 = c.post("/api/samples/gas-sensing", headers=h2, json={"train": False}).json()     # another org: its own
    assert o2["reused_dataset"] is False and o2["dataset"]["id"] != d["id"]
    assert c.put("/api/onboarding", headers=h2, json={"dataset_id": d["id"]}).status_code == 404
    assert d["id"] not in [x["id"] for x in c.get("/api/datasets", headers=h2).json()]


def test_concurrent_sample_clicks_make_one_dataset_and_one_job():
    c = _client()
    org, (h,) = _org(c)
    c.put("/api/onboarding", headers=h, json={"board": "md6605"})
    out, errs = [], []

    def click():
        try:
            r = _client().post("/api/samples/vibration-bearing", headers=h, json={"train": True})
            out.append(r)
        except Exception as e:  # noqa: BLE001
            errs.append(e)
    ts = [threading.Thread(target=click) for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert not errs and all(r.status_code == 200 for r in out), [r.text for r in out]
    body = [r.json() for r in out]
    assert len({b["dataset"]["id"] for b in body}) == 1
    assert len({b["job"]["id"] for b in body}) == 1
    assert sum(not b["reused_job"] for b in body) == 1
    assert len([d for d in store.datasets(org_id=org["id"]) if d.get("sample_id") == "vibration-bearing"]) == 1
    jobs = pipeline.active_jobs("train", org_id=org["id"])
    assert len(jobs) == 1
    p = jobs[0]["params"]
    assert p["sizes"] == ["tiny"] and p["epochs"] == 12 and p["training"]["extend_small_data"] is False
    assert p["targets"][0] == "md6605" and set(p["targets"]) <= set(sai_engine.MCU_TARGETS)
    prj = body[0]["project"]
    assert prj["name"].startswith("Sample: ") and "synthetic" in prj["name"]


# ---- first model -----------------------------------------------------------------------------------------------------
def _ready(c, h, board="cortex-m7", sid="gas-sensing"):
    c.put("/api/onboarding", headers=h, json={"board": board})
    d = c.post(f"/api/samples/{sid}", headers=h, json={"train": False}).json()["dataset"]
    assert c.put("/api/onboarding", headers=h, json={"dataset_id": d["id"], "step": "train"}).status_code == 200
    return d


def test_first_model_needs_board_and_data_and_is_idempotent():
    c = _client()
    org, (h,) = _org(c)
    assert c.post("/api/onboarding/train", headers=h, json={}).status_code == 400
    c.put("/api/onboarding", headers=h, json={"board": "md6605"})
    assert c.post("/api/onboarding/train", headers=h, json={}).status_code == 400
    d = _ready(c, h, "md6605")
    st = c.get("/api/onboarding", headers=h).json()["state"]
    assert st["template_id"] == "gas-sense" and st["sample_id"] == "gas-sensing"
    r = c.post("/api/onboarding/train", headers=h, json={})
    assert r.status_code == 200, r.text
    j = r.json()
    assert j["reused_job"] is False and j["project"]["dataset_id"] == d["id"]
    again = c.post("/api/onboarding/train", headers=h, json={}).json()                # double click
    assert again["reused_job"] is True and again["job"]["id"] == j["job"]["id"]
    st = c.get("/api/onboarding", headers=h).json()["state"]
    assert st["job_id"] == j["job"]["id"] and st["project_id"] == j["project"]["id"]
    assert len(pipeline.active_jobs("train", org_id=org["id"])) == 1


def test_concurrent_first_model_requests_start_one_job():
    c = _client()
    org, (h,) = _org(c)
    _ready(c, h, "md6605")
    res = []
    ts = [threading.Thread(target=lambda: res.append(_client().post("/api/onboarding/train", headers=h, json={})))
          for _ in range(4)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert all(r.status_code == 200 for r in res)
    assert len({r.json()["job"]["id"] for r in res}) == 1
    assert len(pipeline.active_jobs("train", org_id=org["id"])) == 1


def _finish(jid, status, result=None, metrics=()):
    with db.conn() as c:
        c.execute("UPDATE jobs SET status=?, result=?, error=? WHERE id=?",
                  (status, db.j(result), None if status == "succeeded" else "planning failed", jid))
        for i, m in enumerate(metrics, start=1):
            c.execute("INSERT INTO job_metrics VALUES (?,?,?,?,?)", (jid, i, db.now(), "train:tiny", db.j(m)))


def _cand(target, ram, flash, ms, fits=True):
    return {"target": target, "ram": ram, "flash": flash, "fits": fits, "workspace_evidence": "static_exact",
            "flash_evidence": "linked_exact", "latency": {"ms": ms, "evidence": "sai_cost_model"},
            "violations": [] if fits else ["RAM over budget"]}


def test_results_against_the_chosen_board_budget():
    c = _client()
    _, (h,) = _org(c)
    _ready(c, h, "md6605")
    jid = c.post("/api/onboarding/train", headers=h, json={}).json()["job"]["id"]
    pending = c.get("/api/onboarding/results", headers=h).json()
    assert pending["status"] == "queued" and pending["resources"] is None and pending["accuracy"] is None
    sel = {**_cand("cortex-m7", 2000, 9000, 0.2), "size": "tiny"}
    result = {"selected": sel, "exact": {"headline": "accuracy", "value": 0.95},
              "variants": [{"size": "tiny", "float": {"value": 0.96}, "int8": {"value": 0.95},
                            "plans": {"candidates": [sel, _cand("md6605", 9000, 5000, 3.0, fits=False),
                                                     _cand("md6605", 3072, 6000, 2.0)]}}],
              "downloads": ["report.json", "package.zip"]}
    _finish(jid, "succeeded", result)
    r = c.get("/api/onboarding/results", headers=h).json()
    assert r["board"] == "md6605" and r["compiler"] == "used" and r["synthetic"] is True
    assert r["accuracy"]["value"] == 0.95 and r["accuracy"]["float"] == 0.96
    res = r["resources"]
    assert res["ram"] == 3072 and res["estimated"] is False and res["selected_here"] is False   # fitting plan first
    assert res["ram_vs_budget"] == {"value": 3072, "budget": 6144, "fraction": 0.5, "fits": True}
    assert res["flash_vs_budget"]["budget"] == 65536 and res["fits"] is True
    assert r["realtime_ms"] == 8000.0 and res["latency_vs_realtime"]["fits"] is True       # hop 8 at 1 Hz
    r7 = c.get("/api/onboarding/results?board=cortex-m7", headers=h).json()
    assert r7["resources"]["selected_here"] is True and r7["resources"]["ram"] == 2000
    assert c.get("/api/onboarding/results?board=esp32-s3", headers=h).status_code == 400


def test_results_without_the_compiler_are_marked_estimates():
    c = _client()
    _, (h,) = _org(c)
    _ready(c, h, "md6605")
    jid = c.post("/api/onboarding/train", headers=h, json={}).json()["job"]["id"]
    _finish(jid, "failed", None, [{"epoch": 1, "val_loss": 0.9, "val_acc": 0.6},
                                  {"epoch": 2, "val_loss": 0.4, "val_acc": 0.9},
                                  {"epoch": 3, "val_loss": 0.5, "val_acc": 0.85}])
    r = c.get(f"/api/onboarding/results?job_id={jid}", headers=h).json()
    assert r["status"] == "failed" and r["compiler"] in ("unavailable", "failed")
    assert r["accuracy"]["value"] == 0.9 and "validation" in r["accuracy"]["basis"]       # best validation epoch
    res = r["resources"]
    assert res["estimated"] is True and res["evidence"]["ram"] == "estimate"
    assert res["ram"] > 0 and res["flash"] == res["params"] and res["latency_ms"] > 0
    assert res["ram_vs_budget"]["budget"] == 6144


def test_results_are_org_scoped():
    c = _client()
    _, (h1,) = _org(c)
    _, (h2,) = _org(c)
    _ready(c, h1)
    jid = c.post("/api/onboarding/train", headers=h1, json={}).json()["job"]["id"]
    assert c.get(f"/api/onboarding/results?job_id={jid}", headers=h2).status_code == 404
    assert c.put("/api/onboarding", headers=h2, json={"job_id": jid}).status_code == 404
    assert c.get("/api/onboarding/results", headers=h2).status_code == 404               # no first model yet


# ---- the guide -------------------------------------------------------------------------------------------------------
def test_guide_is_served_with_the_sections_the_app_links_to():
    import re
    from pathlib import Path
    c = _client()
    r = c.get("/docs/getting-started")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    ids = set(re.findall(r'id="([a-z0-9-]+)"', r.text))
    app_js = (Path(__file__).resolve().parents[1] / "frontend" / "app.js").read_text()
    linked = set(re.findall(r'(?:docLink|helpLink)\("([a-z0-9-]+)"', app_js)) | set(re.findall(r'doc: "([a-z0-9-]+)"', app_js))
    assert linked and linked <= ids, linked - ids


def test_guide_rendering_escapes_markup_and_drops_unsafe_links(tmp_path):
    md = tmp_path / "g.md"
    md.write_text("# Title <b>\n\nText <script>alert(1)</script> [bad](javascript:alert(1)) [ok](/#/data) "
                  "[ext](https://example.com) `code`\n\n- item **bold**\n- two\n\n```\n<raw>\n```\n")
    h = onboarding.guide_html(md)
    assert "<script>" not in h and "&lt;script&gt;" in h and "javascript:" not in h
    assert '<a href="/#/data">ok</a>' in h and '<a href="https://example.com">ext</a>' in h
    assert '<h1 id="title-b">' in h and "<li>item <b>bold</b></li>" in h and "&lt;raw&gt;" in h
