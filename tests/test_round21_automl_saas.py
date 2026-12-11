# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Round 21: the AutoML study lifecycle as the SaaS platform sees it (submit, queue, run, cancel, fail, restart),
tenant isolation, server-side bounds of a study request, user-facing errors and the bench / public helpers."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))
os.environ.setdefault("SAI_PLATFORM_ADMIN_EMAIL", "admin@test.local")
os.environ.setdefault("SAI_PLATFORM_ADMIN_PASSWORD", "admin-pass-123")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from backend import automl_bridge, config  # noqa: E402

pytest.importorskip("sklearn")


# ---- helpers -----------------------------------------------------------------------------------------------------
def _h(c, email, pw):
    r = c.post("/api/auth/login", json={"email": email, "password": pw})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


@pytest.fixture(scope="module")
def client():
    from fastapi.testclient import TestClient

    from backend.app import app
    with TestClient(app, raise_server_exceptions=False) as c:
        c.admin = _h(c, os.environ["SAI_PLATFORM_ADMIN_EMAIL"], os.environ["SAI_PLATFORM_ADMIN_PASSWORD"])
        yield c


def _tenant(c, tier="professional"):
    """A customer organisation with one researcher: its auth headers."""
    name = f"R21{uuid.uuid4().hex[:6]}"
    org = c.post("/api/admin/orgs", headers=c.admin, json={"name": name, "tier": tier}).json()
    email = f"res-{uuid.uuid4().hex[:6]}@{name.lower()}.test"
    r = c.post("/api/admin/users", headers=c.admin, json={"email": email, "name": "Res", "role": "researcher",
                                                          "password": "password-123", "org_id": org["id"]})
    assert r.status_code == 200, r.text
    return _h(c, email, "password-123")


def _dataset(c, h, per_class=20):
    r = c.post("/api/datasets/demo", headers=h, json={"template_id": "gas-sense", "per_class": per_class})
    assert r.status_code == 200, r.text
    return r.json()["id"]


def _pause(c, on: bool):
    c.post("/api/admin/queue/pause", headers=c.admin, json={"paused": on})


def _wait(c, h, jid, timeout=300):
    end = time.time() + timeout
    while time.time() < end:
        j = c.get(f"/api/jobs/{jid}", headers=h).json()
        if j["status"] in ("succeeded", "failed", "cancelled"):
            return j
        time.sleep(0.5)
    raise AssertionError(f"job {jid} did not end")


def _cancel_all(c, h):
    for j in c.get("/api/automl/studies", headers=h).json():
        if j["status"] in ("queued", "running"):
            c.post(f"/api/jobs/{j['id']}/cancel", headers=h)


# ---- queued / failed studies: a clear 409, never a 500 -------------------------------------------------------------
def test_study_endpoints_on_a_queued_study_answer_409(client):
    h = _tenant(client)
    ds = _dataset(client, h)
    _pause(client, True)
    try:
        j = client.post("/api/automl/studies", headers=h, json={"dataset_id": ds}).json()
        for ep in ("evaluate", "ensemble-package", "c-package", "project"):
            r = client.post(f"/api/automl/studies/{j['id']}/{ep}", headers=h, json={})
            assert r.status_code == 409, (ep, r.status_code, r.text)
        for ep in ("report", "explain", "label-issues", "forecasts", "pareto"):
            r = client.get(f"/api/automl/studies/{j['id']}/{ep}", headers=h)
            assert r.status_code == 409 and "no results yet" in r.text, (ep, r.status_code, r.text)
        assert client.post(f"/api/automl/studies/{j['id']}/freeze", headers=h, json={}).status_code == 409
    finally:
        _cancel_all(client, h)
        _pause(client, False)


# ---- bounds of a study request, enforced by the server for every plan ----------------------------------------------
def test_study_request_bounds_hold_for_unlimited_plans(client):
    h = _tenant(client, "professional")                 # no plan bounds: only the server's own
    ds = _dataset(client, h)
    _pause(client, True)
    try:
        def start(**kw):
            return client.post("/api/automl/studies", headers=h, json={"dataset_id": ds, **kw})
        cases = [({"seeds": list(range(1000))}, "seeds: at most"),
                 ({"seeds": [1, 1]}, "each seed once"),
                 ({"max_trials": 10 ** 9}, "max_trials: 1 to"),
                 ({"max_minutes": 10 ** 9}, "max_minutes"),
                 ({"models": [f"m{i}" for i in range(100)]}, "models: at most"),
                 ({"custom_specs": [{"name": "deep", "layers": [{"op": "fc", "out": 8}] * 500}]}, "at most 64 layers"),
                 ({"horizon": 10 ** 9}, "horizon: 1 to"),
                 ({"anomaly_far": 5}, "anomaly_far"),
                 ({"pin": {"cnn1d": {"width": 10 ** 9}}}, "pin.cnn1d.width"),
                 ({"pin": {"cnn1d": {"no_such": 1}}}, "not a parameter of cnn1d"),
                 ({"pin": {"os:system": {"x": 1}}}, "unknown candidate"),
                 ({"constraints": {"max_ram_bytes": -1}}, "constraints.max_ram_bytes")]
        for body, why in cases:
            r = start(**body)
            assert r.status_code == 400 and why in r.text, (body, r.status_code, r.text[:300])
        r = client.post("/api/automl/studies", headers={**h, "content-type": "application/json"},
                        content=f'{{"dataset_id": "{ds}", "max_minutes": NaN}}')
        assert r.status_code in (400, 422) and "max_minutes" in r.text, r.text
        # a pin inside the candidate's space is still accepted (an unknown candidate id is not code: never imported)
        ok = start(pin={"minirocket": {"features": 840}}, models=["minirocket", "minirocket"])
        assert ok.status_code == 200, ok.text
        assert ok.json()["params"]["models"] == ["minirocket"]           # each candidate once
    finally:
        _cancel_all(client, h)
        _pause(client, False)


def test_concurrent_studies_per_organisation_are_capped(client, monkeypatch):
    monkeypatch.setenv("SAI_AUTOML_MAX_ACTIVE_PER_ORG", "2")
    a, b = _tenant(client), _tenant(client)
    _pause(client, True)
    try:
        dss = [_dataset(client, a) for _ in range(3)]
        codes = [client.post("/api/automl/studies", headers=a, json={"dataset_id": d}).status_code for d in dss]
        assert codes == [200, 200, 429]
        r = client.post("/api/automl/studies", headers=a, json={"dataset_id": dss[2]})
        assert "at most 2 at once" in r.text
        # another tenant is not affected by the first one's studies
        assert client.post("/api/automl/studies", headers=b, json={"dataset_id": _dataset(client, b)}).status_code == 200
        _cancel_all(client, a)                          # a cancelled study frees its slot
        assert client.post("/api/automl/studies", headers=a, json={"dataset_id": dss[2]}).status_code == 200
    finally:
        _cancel_all(client, a)
        _cancel_all(client, b)
        _pause(client, False)


# ---- cancel while a trial runs: the trial is killed, the study ends CANCELLED within seconds -----------------------
@pytest.fixture()
def sleeper():
    from sai_automl import plugins, registry
    from sai_automl.space import Space
    automl_bridge.engine()
    sys.path.insert(0, str(Path(__file__).parent))
    c = registry.Candidate(id="r21_sleeper", family="r21_sleeper", tasks=("sequence_classification",),
                           input_kind="sequence", adapter="custom", space=Space([]),
                           adapter_path="automl_r21_sleeper:Sleeper", license_status="test")
    plugins.register_candidate(c, replace=True)
    yield c.id
    registry.CANDIDATES[:] = [x for x in registry.CANDIDATES if x.id != "r21_sleeper"]
    plugins._PYTHON.pop("r21_sleeper", None)


def test_cancel_kills_the_running_trial(client, sleeper):
    h = _tenant(client)
    ds = _dataset(client, h)
    j = client.post("/api/automl/studies", headers=h, json={"dataset_id": ds, "models": [sleeper],
                                                            "deployable_only": False, "max_trials": 2})
    assert j.status_code == 200, j.text
    jid = j.json()["id"]
    sdir = automl_bridge.ROOT() / jid
    end = time.time() + 180
    while time.time() < end and not automl_bridge.trial_processes(sdir):
        time.sleep(0.5)
    pids = automl_bridge.trial_processes(sdir)
    assert pids, "the sleeping trial never started"
    t0 = time.time()
    client.post(f"/api/jobs/{jid}/cancel", headers=h)
    done = _wait(client, h, jid, timeout=60)
    assert done["status"] == "cancelled" and time.time() - t0 < 30       # not after the trial's 30-minute timeout
    assert not automl_bridge.trial_processes(sdir)
    assert not any(automl_bridge._alive(p) for p in pids)
    d = client.get(f"/api/automl/studies/{jid}", headers=h).json()
    assert d["status"]["state"] == "CANCELLED" and "cancelled" in d["ended_reason"]
    assert any(t["status"] == "CANCELLED" for t in d["trials"])


# ---- a worker restart: orphaned trial processes of the study are reaped before it resumes ---------------------------
def test_resumed_study_reaps_orphaned_trials_and_leaks_no_paths(client):
    h = _tenant(client)
    ds = _dataset(client, h)
    _pause(client, True)
    orphan = None
    try:
        jid = client.post("/api/automl/studies", headers=h, json={
            "dataset_id": ds, "models": ["dummy", "linear"], "deployable_only": False, "max_trials": 2}).json()["id"]
        spec = automl_bridge.ROOT() / jid / "trials" / "1" / "spec.json"
        # what a SIGKILLed coordinator leaves behind: its trial worker, in its own session, still running
        orphan = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)", "-m", "sai_automl.worker",
                                   str(spec)], start_new_session=True)
        time.sleep(0.3)
        assert orphan.pid in automl_bridge.trial_processes(automl_bridge.ROOT() / jid)
    finally:
        _pause(client, False)
    done = _wait(client, h, jid)
    assert done["status"] == "succeeded", done.get("error")
    assert orphan.wait(timeout=10) is not None                 # killed, not left to compete with the resumed trial
    assert "left by the previous worker" in client.get(f"/api/jobs/{jid}/log.txt", headers=h).text
    data_dir = str(config.DATA_DIR)
    for url in (f"/api/jobs/{jid}", f"/api/automl/studies/{jid}"):
        assert data_dir not in client.get(url, headers=h).text, url
    assert "study_dir" not in (done.get("result") or {})


def test_failed_study_has_a_reason_without_server_paths(client, monkeypatch):
    from sai_automl.study import Study, StudyError

    def boom(self, *a, **k):
        raise StudyError(f"trial store at {self.dir}/study.sqlite is corrupt")
    monkeypatch.setattr(Study, "run", boom)
    h = _tenant(client)
    jid = client.post("/api/automl/studies", headers=h, json={"dataset_id": _dataset(client, h)}).json()["id"]
    done = _wait(client, h, jid)
    assert done["status"] == "failed" and "corrupt" in done["error"]
    assert str(config.DATA_DIR) not in done["error"] and "/automl/" not in done["error"]
    d = client.get(f"/api/automl/studies/{jid}", headers=h).json()
    assert d["status"]["state"] == "FAILED" and "corrupt" in d["ended_reason"]


def test_scrub_removes_paths_keeps_the_reason():
    msg = f"no study at {config.DATA_DIR}/automl/job_1 (see /usr/lib/python3/site.py line 3)"
    out = automl_bridge.scrub(msg)
    assert "no study at automl/job_1" in out and "/usr/lib" not in out and "site.py" in out
    assert automl_bridge.scrub("see https://www.openml.org/api/v1/json") == "see https://www.openml.org/api/v1/json"


# ---- tenants: custom architectures never share an engine candidate id ----------------------------------------------
def test_custom_architectures_of_two_tenants_get_distinct_ids():
    from backend import automl_spec as A
    ispec = {"kind": "sequence", "channels": 3, "window": 64}
    a = [{"op": "conv", "out": 8, "k": 3, "relu": True}, {"op": "gap"}]
    b = [{"op": "conv", "out": 16, "k": 5, "relu": True}, {"op": "gap"}]
    src = lambda layers: A.sources({"custom_specs": [{"name": "custom 1", "layers": layers}]}, None)  # noqa: E731
    ma, _ = A.models_for(src(a), "sequence_classification", ispec, 4)
    mb, _ = A.models_for(src(b), "sequence_classification", ispec, 4)
    ma2, _ = A.models_for(src(a), "sequence_classification", ispec, 4)
    assert ma[0]["id"] != mb[0]["id"]                       # the per-process registry cannot mix them up
    assert ma[0]["id"] == ma2[0]["id"] and A.is_spec(ma[0]["id"])     # deterministic (validation, then the job)
    automl_bridge.engine()
    from sai_automl import plugins
    plugins.register_config_models({"models": ma + mb})
    sa = A.to_spec(ma[0]["id"], {}, {**ispec, "n_out": 4})
    assert sa["layers"][0]["out"] == 8


def test_draft_templates_are_for_model_studio_only(monkeypatch):
    from backend import automl_spec as A
    from backend import store
    monkeypatch.setattr(store, "template", lambda tid: {"id": tid, "status": "draft", "name": "D",
                                                         "variants": {"small": [{"op": "gap"}]}})
    with pytest.raises(ValueError, match="not found"):
        A.sources({"templates": [{"template": "d", "size": "small"}]}, "org")
    assert A.sources({"templates": [{"template": "d", "size": "small"}], "_drafts": True}, "org")


# ---- preview: bounded on any dataset size ---------------------------------------------------------------------------
def test_preview_reads_no_samples_and_bounds_its_work(client, monkeypatch):
    h = _tenant(client)
    ds = _dataset(client, h)
    from backend import data

    def no_samples(*a, **k):
        raise AssertionError("the preview must not load the samples")
    monkeypatch.setattr(data, "load", no_samples)
    r = client.post("/api/automl/preview", headers=h, json={"dataset_id": ds, "models": ["cnn1d"] * 30,
                                                            "targets": ["md6605"] * 30})
    assert r.status_code == 200, r.text
    assert [f["candidate"] for f in r.json()["families"]] == ["cnn1d"] and r.json()["targets"] == ["md6605"]
    assert r.json()["dataset"]["n"] > 0 and r.json()["dataset"]["classes"] >= 2
    r = client.post("/api/automl/preview", headers=h, json={"dataset_id": ds, "models": [f"m{i}" for i in range(500)]})
    assert r.status_code == 400 and "models: at most" in r.text
    assert not any((config.DATA_DIR / "automl_preview").rglob("pv_*"))       # per-request directories removed


def test_light_handle_matches_the_real_one(client):
    h = _tenant(client)
    ds = _dataset(client, h)
    meta = automl_bridge.data.load_meta(ds)
    full, task = automl_bridge.handle_for(ds, meta)
    light, task2 = automl_bridge.light_handle(ds, meta)
    assert task == task2 and light["X"].shape == full["X"].shape
    assert list(light["classes"]) == list(full["classes"])
    assert light["X"].nbytes == full["X"].nbytes and light["X"].base is not None    # a view, no allocation


def test_profiler_uses_a_private_directory_per_call(tmp_path, monkeypatch):
    from backend import sai_engine
    seen = []

    def fake_plan(path, *a, **k):
        assert Path(path).exists()
        seen.append(Path(path).parent)
        return {"candidates": [{"target": "md6605", "ram": 100, "flash": 200, "fits": True}]}
    monkeypatch.setattr(sai_engine, "available", lambda: True)
    monkeypatch.setattr(sai_engine, "plan_search", fake_plan)
    prof = automl_bridge.SaiProfiler(tmp_path)
    seq = {"kind": "sequence_windows", "channels": 2, "window": 32, "n_out": 3}
    for _ in range(2):
        r = prof.evaluate("cnn1d", {"width": 8, "layers": 1, "kernel": 3}, seq, ["md6605"])
        assert r["md6605"]["ram_bytes"] == 100
    assert len(set(seen)) == 2 and not any(p.exists() for p in seen)


# ---- trial process helpers -----------------------------------------------------------------------------------------
def test_kill_trials_only_touches_this_study(tmp_path):
    mine, other = tmp_path / "job_a", tmp_path / "job_b"
    ps = [subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)", "-m", "sai_automl.worker",
                            str(d / "trials" / "3" / "spec.json")], start_new_session=True) for d in (mine, other)]
    try:
        time.sleep(0.3)
        assert automl_bridge.kill_trials(mine, grace=2) == [ps[0].pid]
        assert ps[0].wait(timeout=5) is not None and ps[1].poll() is None
    finally:
        for p in ps:
            p.kill()
            p.wait()


def test_cancellable_executor_reports_cancelled():
    import threading
    stop = threading.Event()

    class Inner:
        name = "local"

        def run(self, spec):
            stop.set()                                     # the user cancels while it runs
            return {"status": "FAILED", "reason": "worker exited -15 without a result"}
    ex = automl_bridge.CancellableExecutor(Inner(), stop)
    assert ex.run({})["status"] == "CANCELLED"
    assert ex.run({})["reason"].startswith("cancelled by the user before")


# ---- bench / public helpers write only inside their directories ----------------------------------------------------
def test_bench_manifest_names_cannot_escape_the_output_dir(tmp_path, monkeypatch):
    automl_bridge.engine()
    from sai_automl import bench, public
    X = np.zeros((4, 1, 8), np.float32)
    monkeypatch.setattr(public, "ucr", lambda name: {"handle": {"X": X, "y": np.zeros(4)}, "manifest": {"0": "dev"},
                                                     "task": "sequence_classification", "source": {}})
    out = tmp_path / "out"
    r = bench.resolve({"name": "../../../escaped", "ucr": "GunPoint"}, 0, out)
    man = Path(r["protocol"]["split_manifest"])
    assert man.resolve().is_relative_to(out.resolve()) and not (tmp_path.parent / "escaped.csv").exists()


def test_public_fetch_only_downloads_http(monkeypatch, tmp_path):
    automl_bridge.engine()
    from sai_automl import public
    monkeypatch.setenv("SAI_AUTOML_CACHE", str(tmp_path))
    for url in ("file:///etc/passwd", "ftp://example.com/x", "/etc/passwd", "https:///nohost"):
        with pytest.raises(ValueError, match="http"):
            public.fetch(url)
