# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Deployable ROCKET (C front end + dense head), front-end RAM / flash / time in the SAI profile and board fit,
better local forecasting (Theta, Comb, AutoETS on the whole history; silent fallbacks reported) and trials bounded
by the whole-study budget."""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "automl"))
os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))
os.environ.setdefault("SAI_PLATFORM_ADMIN_EMAIL", "admin@test.local")
os.environ.setdefault("SAI_PLATFORM_ADMIN_PASSWORD", "admin-pass-123")

from sai_automl import AutoML, bench  # noqa: E402

pytest.importorskip("sklearn")
pytest.importorskip("torch")


# ---- deployable ROCKET -------------------------------------------------------------------------------------------
def test_c_rocket_front_end_matches_the_engine():
    from backend import features
    from sai_automl.adapters.rocket import _features, _kernels
    X = np.random.default_rng(0).normal(size=(5, 3, 128)).astype(np.float32)
    fe = {"type": "rocket", "raw_length": 128, "channels": 3, "kernels": 60, "seed": 3}
    C = features.apply(fe, X)
    assert C.shape == (5, *features.output_shape(fe, 3)) == (5, 1, 1, 120)
    assert float(np.abs(C[:, 0, 0] - _features(X, _kernels(60, 3, 128, 3))).max()) < 1e-4
    h = features.config_header(fe)
    assert "sai_frontend_kernels[]" in h and "SAI_FRONTEND_KERNELS 60" in h and "SAI_FRONTEND_WORK_FLOATS 128" in h


def test_rocket_maps_to_a_dense_head_whatever_the_input_kind():
    from backend import automl_bridge
    for kind in ("sequence_windows", "image"):
        spec = automl_bridge.to_spec("rocket", {"kernels": 50}, {"kind": kind, "n_out": 4})
        assert spec["input"] == {"channels": 1, "height": 1, "width": 100} and spec["layers"] == []


def test_rocket_selection_becomes_a_project_with_the_c_front_end():
    from fastapi.testclient import TestClient

    from backend.app import app
    with TestClient(app) as c:
        r = c.post("/api/auth/login", json={"email": os.environ["SAI_PLATFORM_ADMIN_EMAIL"],
                                            "password": os.environ["SAI_PLATFORM_ADMIN_PASSWORD"]})
        c.headers["Authorization"] = f"Bearer {r.json()['token']}"
        ds = c.post("/api/datasets/demo", json={"template_id": "bearing-fault", "per_class": 30}).json()
        j = c.post("/api/automl/studies", json={"dataset_id": ds["id"], "preset": "smoke", "max_trials": 1,
                                                "models": ["rocket"], "quantization": "none",
                                                "deployable_only": False}).json()
        for _ in range(600):
            st = c.get(f"/api/jobs/{j['id']}").json()
            if st["status"] in ("succeeded", "failed"):
                break
            time.sleep(1)
        assert st["status"] == "succeeded", st.get("error")
        man = c.post(f"/api/automl/studies/{j['id']}/freeze", json={}).json()
        assert man["candidate"] == "rocket"
        pr = c.post(f"/api/automl/studies/{j['id']}/project", json={"targets": ["cortex-m7"]})
        assert pr.status_code == 200, pr.text
        d2 = c.get(f"/api/datasets/{pr.json()['job']['params']['dataset_id']}").json()
        k = man["config"]["kernels"]
        assert d2["frontend"]["type"] == "rocket" and d2["frontend"]["seed"] == man["refit"]["seed"]
        assert d2["shape"] == [1, 1, 2 * k] and d2["parent"] == ds["id"]


# ---- front-end resources -----------------------------------------------------------------------------------------
def test_front_end_resources_and_board_fit():
    from backend import automl_bridge, features
    stft = {"type": "logband_stft", "raw_length": 256, "n_fft": 32, "bands": 8, "channels": 3}
    r = features.resources(stft, 3)
    assert r["work_bytes"] == 4 * 64                                    # 2 x n_fft floats, not the MFCC buffer
    assert r["raw_bytes"] == 3 * 256 * 4 and r["feature_bytes"] == 4 * 3 * 8 * 15
    rep = automl_bridge.add_frontend({"ram_bytes": 1684, "latency_ms": 1.0, "fits_board": True}, stft, "md6605")
    assert rep["fits_board"] is False and "application RAM" in rep["frontend"]["violations"][0]
    assert rep["ram_total_bytes"] == 1684 + r["ram_bytes"] and rep["latency_ms"] > 1.0
    rep7 = automl_bridge.add_frontend({"ram_bytes": 1684, "latency_ms": 1.0, "fits_board": True}, stft, "cortex-m7")
    assert rep7["fits_board"] is True and not rep7["frontend"]["violations"]
    assert "#define SAI_FRONTEND_WORK_FLOATS 64" in features.config_header(stft)


# ---- forecasting -------------------------------------------------------------------------------------------------
def _seasonal(n_series=4, n=120, seed=0):
    rng = np.random.default_rng(seed)
    cols = {"s": [], "t": [], "y": []}
    for k in range(n_series):
        for t in range(n):
            cols["s"].append(f"s{k}"); cols["t"].append(t)
            cols["y"].append(50 + k + 0.2 * t + 8 * np.sin(2 * np.pi * t / 12) + rng.normal(0, .5))
    return cols


def test_m4_benchmark_methods_use_the_whole_history(tmp_path):
    pytest.importorskip("statsmodels")
    aml = AutoML("forecasting", study="fc", root=str(tmp_path), models=["seasonal_naive", "theta", "comb", "auto_ets"],
                 forecast={"horizon": 12, "season": 12, "context": 24},
                 search={"max_trials": 4, "sampler": "defaults"}, execution={"backend": "inline"},
                 quantization={"mode": "none"})
    aml.fit(data=_seasonal(), target="y", entity="s", time="t")
    res = {t["candidate"]: t["result"] for t in aml.study.store.trials() if t["stage"] == "defaults"}
    assert all(r["primary"] is not None for r in res.values())
    assert not any(r.get("local_fallbacks") for r in res.values())        # no silent naive fallback
    assert min(res["auto_ets"]["primary"], res["comb"]["primary"]) < res["seasonal_naive"]["primary"]


def test_a_local_model_that_always_falls_back_fails_loudly(tmp_path, monkeypatch):
    pytest.importorskip("statsmodels")
    import statsmodels.tsa.forecasting.theta as th

    def broken(*a, **k):
        raise RuntimeError("broken")
    monkeypatch.setattr(th, "ThetaModel", broken)
    aml = AutoML("forecasting", study="fb", root=str(tmp_path), models=["theta", "seasonal_naive"],
                 forecast={"horizon": 12, "season": 12, "context": 24},
                 search={"max_trials": 2, "sampler": "defaults"}, execution={"backend": "inline"},
                 quantization={"mode": "none"})
    aml.fit(data=_seasonal(2), target="y", entity="s", time="t")
    t = next(t for t in aml.study.store.trials() if t["candidate"] == "theta")
    assert t["status"] == "FAILED" and "fell back to naive" in t["reason"]


# ---- trials bounded by the study budget --------------------------------------------------------------------------
def test_local_trials_are_terminated_at_the_study_budget(tmp_path):
    h = bench.synthetic("sequence_classification", 0, 300)
    aml = AutoML("sequence_classification", study="dl", root=str(tmp_path), models=["gru"],
                 search={"max_trials": 3, "sampler": "random", "startup_random_trials": 3, "total_seconds": 1},
                 execution={"backend": "local"}, quantization={"mode": "none"}, protocol={"seeds": [1]})
    t0 = time.time()
    aml.fit(h["X"], h["y"], classes=h["classes"], groups=h["groups"])
    tr = aml.study.store.trials()
    assert time.time() - t0 < 60
    # a budget shorter than any fit: the first search trial still runs to the end, later ones are terminated
    assert tr[0]["stage"] == "defaults" and tr[0]["status"] == "COMPLETED"
    killed = [t for t in tr if t["status"] == "FAILED" and "study budget" in (t["reason"] or "")]
    assert killed and all(t["stage"] in ("random", "tpe", "defaults") for t in killed)
    assert any(t["stage"] == "shortlist" and t["status"] == "COMPLETED" for t in tr)   # the best is re-evaluated
    assert aml.leaderboard()
