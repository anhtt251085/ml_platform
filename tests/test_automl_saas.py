# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""The SaaS side of the AutoML engine: the `automl` job on a platform dataset, the API (permissions, freeze, sealed
test once, project hand-off), ongoing tasks rejected, and (with SAI) the SAI deployment profiler."""

from __future__ import annotations

import os
import tempfile
import time
import uuid

os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))
os.environ.setdefault("SAI_PLATFORM_ADMIN_EMAIL", "admin@test.local")
os.environ.setdefault("SAI_PLATFORM_ADMIN_PASSWORD", "admin-pass-123")

import pytest  # noqa: E402

from backend import automl_bridge, sai_engine  # noqa: E402

pytest.importorskip("sklearn")


@pytest.fixture()
def client():
    from fastapi.testclient import TestClient

    from backend.app import app
    with TestClient(app) as c:
        r = c.post("/api/auth/login", json={"email": os.environ["SAI_PLATFORM_ADMIN_EMAIL"],
                                            "password": os.environ["SAI_PLATFORM_ADMIN_PASSWORD"]})
        c.headers["Authorization"] = f"Bearer {r.json()['token']}"
        yield c


def _wait(c, jid, timeout=600):
    for _ in range(timeout):
        j = c.get(f"/api/jobs/{jid}").json()
        if j["status"] in ("succeeded", "failed", "cancelled"):
            return j
        time.sleep(1)
    raise AssertionError("timeout")


def test_automl_study_through_the_platform(client):
    cap = client.get("/api/automl/capabilities").json()
    assert cap["engine"] and any(c["id"] == "cnn1d" for c in cap["candidates"]) and cap["ongoing"]
    ds = client.post("/api/datasets/demo", json={"template_id": "gas-sense", "per_class": 40}).json()
    j = client.post("/api/automl/studies", json={"dataset_id": ds["id"], "preset": "smoke", "max_trials": 3,
                                                 "models": ["dummy", "linear"], "deployable_only": False}).json()
    assert j["kind"] == "automl"
    dup = client.post("/api/automl/studies", json={"dataset_id": ds["id"], "preset": "smoke"})
    assert dup.status_code == 409
    done = _wait(client, j["id"])
    assert done["status"] == "succeeded", done.get("error")
    d = client.get(f"/api/automl/studies/{j['id']}").json()
    assert d["splits"]["unit"] == "groups" and d["leaderboard"] and d["status"]["state"] == "COMPLETED"
    assert {t["stage"] for t in d["trials"]} >= {"defaults", "shortlist"}
    man = client.post(f"/api/automl/studies/{j['id']}/freeze", json={}).json()
    assert man["candidate"] in ("dummy", "linear")
    r = client.post(f"/api/automl/studies/{j['id']}/evaluate").json()
    assert r["n"] > 0 and r["primary"] is not None
    assert client.post(f"/api/automl/studies/{j['id']}/evaluate").status_code == 409        # sealed test: once
    # window-feature models have no MCU feature extractor yet: no SAI project from them
    p = client.post(f"/api/automl/studies/{j['id']}/project", json={})
    assert p.status_code == 400 and ("ongoing" in p.text or "cannot become" in p.text)
    assert client.get(f"/api/automl/studies/{j['id']}/report").status_code == 200
    # L5: the platform's physics model is one of the robustness perturbations of the sealed test
    assert "physics_field_variation" in r["robustness"]["perturbed"]
    # L3 / L4: explanation and label review on the development predictions; a corrected copy of the dataset
    assert "Best on development data" in client.get(f"/api/automl/studies/{j['id']}/explain").json()["text"]
    li = client.get(f"/api/automl/studies/{j['id']}/label-issues").json()
    assert li["dataset_id"] == ds["id"] and "method" in li
    meta = client.get(f"/api/datasets/{ds['id']}").json()
    lab = meta["labels"]
    cp = client.post(f"/api/datasets/{ds['id']}/relabeled-copy", json={"changes": [{"row": 0, "label": lab[-1]}]}).json()
    new = client.get(f"/api/datasets/{cp['id']}").json()
    assert new["parent"] == ds["id"] and new["relabeled"][0]["to"] == lab[-1] and new["n"] == meta["n"]
    assert client.post(f"/api/datasets/{ds['id']}/relabeled-copy", json={"changes": [{"row": 10 ** 6, "label": lab[0]}]}).status_code == 400


def test_ongoing_tasks_and_permissions(client):
    an = client.post("/api/datasets/demo", json={"template_id": "vibration-anomaly", "per_class": 30})
    assert an.status_code == 200, an.text          # anomaly detection is supported since the "Now" roadmap (N6)
    if True:
        client.post("/api/admin/queue/pause", json={"paused": True})
        try:
            r = client.post("/api/automl/studies", json={"dataset_id": an.json()["id"], "anomaly_far": 0.02,
                                                         "scheduler": "asha", "quantization": "qat"})
            assert r.status_code == 200, r.text
            from backend import pipeline
            pipeline.cancel(r.json()["id"])
        finally:
            client.post("/api/admin/queue/pause", json={"paused": False})
        bad = client.post("/api/automl/studies", json={"dataset_id": an.json()["id"], "objectives": ["ram_bytes"]})
        assert bad.status_code == 200 or "profiler" in bad.text
    bad = client.post("/api/automl/studies", json={"dataset_id": client.post(
        "/api/datasets/demo", json={"template_id": "gas-sense", "per_class": 30}).json()["id"], "preset": "huge"})
    assert bad.status_code == 400
    email = f"eng{uuid.uuid4().hex[:6]}@test.local"
    client.post("/api/admin/users", json={"email": email, "name": "Eng", "password": "engineer-pass-1", "role": "engineer"})
    from fastapi.testclient import TestClient

    from backend.app import app
    with TestClient(app) as e:
        e.headers["Authorization"] = "Bearer " + e.post("/api/auth/login", json={"email": email, "password": "engineer-pass-1"}).json()["token"]
        assert e.get("/api/automl/studies").status_code == 403


def test_candidate_to_sai_spec_mapping():
    seq = {"kind": "sequence_windows", "channels": 3, "window": 64, "n_out": 4}
    s = automl_bridge.to_spec("cnn1d", {"width": 16, "layers": 2, "kernel": 5}, seq)
    assert [x["op"] for x in s["layers"]] == ["conv", "maxpool", "conv", "gap"]
    assert automl_bridge.to_spec("lstm", {"width": 16, "layers": 2}, seq)["layout"] == "sequence"
    for cid in ("random_forest", "linear"):
        with pytest.raises(ValueError, match="unsupported"):
            automl_bridge.to_spec(cid, {}, seq)
    ae = automl_bridge.to_spec("reconstruction_ae", {"width": 8, "layers": 2, "bottleneck": 4, "kernel": 3},
                               {"kind": "sequence_windows", "channels": 3, "window": 32, "n_out": 96, "autoencoder": True})
    assert [x["op"] for x in ae["layers"]] == ["conv", "conv", "fc"] and ae["outputs"] == 96
    tab = {"kind": "tabular", "features": ["a", "b", "c"], "n_out": 2}
    assert automl_bridge.to_spec("mlp", {"width": 8, "layers": 2}, tab)["layers"][0]["op"] == "fc"


@pytest.mark.skipif(not sai_engine.available(), reason="no SAI compiler (set SAI_REPO)")
def test_sai_profiler_reports_compiled_resources(client, tmp_path):
    prof = automl_bridge.SaiProfiler(tmp_path)
    seq = {"kind": "sequence_windows", "channels": 3, "window": 64, "n_out": 4}
    rep = prof.evaluate("cnn1d", {"width": 16, "layers": 2, "kernel": 5}, seq, ["md6605"])
    r = rep["md6605"]
    assert r["ram_bytes"] > 0 and r["evidence"]["ram_bytes"] in ("static_exact", "compiled_artifact")
    # flash is linked with the target toolchain; without it SAI says "unavailable" and the number stays unknown
    assert (r["flash_bytes"] or 0) > 0 or r["evidence"]["flash_bytes"] == "unavailable"
    un = prof.evaluate("random_forest", {}, seq, ["md6605"])
    assert un["md6605"]["status"] == "unsupported"


def test_next_options_reach_the_engine_and_portfolios_stay_per_organisation(client):
    eng = automl_bridge.engine()
    p = {"dataset_id": "x", "ensemble": True, "distill": True, "warm_start": 3, "scheduler": "freeze_thaw",
         "_org": "org_a"}
    cfg = eng.validate(automl_bridge.study_config("job_x", p, "sequence_classification"))
    assert cfg["selection"]["ensemble"] and cfg["selection"]["distill"] and cfg["search"]["warm_start"] == 3
    assert cfg["search"]["scheduler"] == "freeze_thaw" and cfg["search"]["portfolio"].endswith("org_a.json")
    other = automl_bridge.study_config("job_y", {**p, "_org": "org_b"}, "sequence_classification")
    assert other["search"]["portfolio"] != cfg["search"]["portfolio"]
    an = eng.validate(automl_bridge.study_config("job_z", p, "anomaly_detection"))     # not offered there
    assert not an["selection"]["ensemble"] and not an["selection"]["distill"]


def test_sai_combine_bounds_the_shared_workspace_from_above():
    a = {"ram_bytes": 3000, "flash_bytes": 9000, "latency_ms": 2.0, "params": 100, "fits_board": True}
    b = {"ram_bytes": 5000, "flash_bytes": 4000, "latency_ms": 1.0, "params": 50, "fits_board": True}
    c = automl_bridge.SaiProfiler(tempfile.mkdtemp()).combine([a, b])
    assert c["ram_bytes"] == 8000 and c["ram_bytes_lower_bound"] == 5000          # hard limits use the upper bound
    assert c["flash_bytes"] == 13000 and c["latency_ms"] == 3.0 and c["params"] == 150
    assert "upper bound" in c["evidence"]["ram_bytes"]
    assert automl_bridge.SaiProfiler(tempfile.mkdtemp()).combine([a, {**b, "ram_bytes": None}])["ram_bytes"] is None


def test_later_options_reach_the_engine():
    eng = automl_bridge.engine()
    cfg = eng.validate(automl_bridge.study_config("job_l", {"dataset_id": "x", "advisor": True, "int4": True,
                                                            "sampler": "evolution", "models": ["nas1d"]},
                                                  "sequence_classification"))
    assert cfg["search"]["advisor"] == "heuristic" and cfg["quantization"]["research_bits"] == [4]
    assert cfg["search"]["sampler"] == "evolution" and cfg["models"] == ["nas1d"]
