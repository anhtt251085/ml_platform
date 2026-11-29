# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""The C log-band STFT front end (bit-matched with the engine, shipped in packages), pretrained-feature image
anomaly baselines, ROCKET, external sequence / forecasting baselines and the whole-study time budget."""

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

from sai_automl import AutoML, bench, preprocess  # noqa: E402

pytest.importorskip("sklearn")
pytest.importorskip("torch")


# ---- C STFT front end ---------------------------------------------------------------------------------------------
@pytest.mark.parametrize("nfft,bands", [(8, 4), (16, 4), (32, 8), (64, 16)])
def test_c_front_end_matches_the_engine_spectrogram(nfft, bands):
    from backend import features
    X = np.random.default_rng(nfft).normal(size=(4, 3, 128)).astype(np.float32)
    fe = {"type": "logband_stft", "raw_length": 128, "n_fft": nfft, "bands": bands}
    C = features.apply(fe, X)
    P = preprocess.spectrogram(X, nfft, bands)
    assert C.shape == P.shape == (4, *features.output_shape(fe, 3))
    assert float(np.abs(C - P).max()) < 1e-4
    assert features.band_edges(nfft // 2 + 1, bands) == preprocess.band_edges(nfft // 2 + 1, bands).tolist()
    h = features.config_header({**fe, "channels": 3})
    assert "sai_frontend_edges[] = {" in h and "#define SAI_FRONTEND_FRAMES" in h


def test_stft_sizes_must_suit_the_radix2_fft():
    from sai_automl import config as C
    with pytest.raises(C.ConfigError, match="powers of two"):
        C.validate({"schema_version": 1, "study": "x", "task": "sequence_classification", "data": {"handle": True},
                    "search": {"front_end": {"stft_nfft": [24]}}})


def test_spectrogram_selection_becomes_a_project_with_the_c_front_end():
    from fastapi.testclient import TestClient

    from backend import pipeline
    from backend.app import app
    with TestClient(app) as c:
        r = c.post("/api/auth/login", json={"email": os.environ["SAI_PLATFORM_ADMIN_EMAIL"],
                                            "password": os.environ["SAI_PLATFORM_ADMIN_PASSWORD"]})
        c.headers["Authorization"] = f"Bearer {r.json()['token']}"
        ds = c.post("/api/datasets/demo", json={"template_id": "bearing-fault", "per_class": 30}).json()
        j = c.post("/api/automl/studies", json={"dataset_id": ds["id"], "preset": "smoke", "max_trials": 1,
                                                "models": ["cnn2d"], "quantization": "none", "deployable_only": False,
                                                "front_end": {"stft_nfft": [32], "stft_bands": [8]}}).json()
        for _ in range(600):
            st = c.get(f"/api/jobs/{j['id']}").json()
            if st["status"] in ("succeeded", "failed"):
                break
            time.sleep(1)
        assert st["status"] == "succeeded", st.get("error")
        assert c.post(f"/api/automl/studies/{j['id']}/freeze", json={}).status_code == 200
        pr = c.post(f"/api/automl/studies/{j['id']}/project", json={"targets": ["md6605"]})
        assert pr.status_code == 200, pr.text
        job = pr.json()["job"]
        pipeline.cancel(job["id"]) if hasattr(pipeline, "cancel") else None
        d2 = c.get(f"/api/datasets/{job['params']['dataset_id']}").json()
        assert d2["parent"] == ds["id"] and d2["frontend"]["type"] == "logband_stft"
        assert d2["frontend"]["n_fft"] == 32 and d2["shape"][1] == 8                  # [C, bands, frames]


# ---- pretrained image anomaly --------------------------------------------------------------------------------------
def test_pretrained_feature_anomaly_baselines(tmp_path, monkeypatch):
    from sai_automl import registry
    from sai_automl.adapters import pretrained_anomaly as PA
    monkeypatch.setenv("SAI_AUTOML_CACHE", str(Path.home() / ".cache" / "sai_automl"))
    try:
        PA.weights_path()
    except Exception as e:                       # noqa: BLE001 - offline CI
        pytest.skip(f"ResNet-18 weights not reachable: {e}")
    assert registry.get("patchcore").foundation and not registry.deployable(registry.get("patchcore"), "image")
    rng = np.random.default_rng(0)
    X = rng.normal(0, .3, (80, 1, 12, 16)).astype(np.float32)
    y = np.zeros(80, int)
    y[::8] = 1
    X[y == 1, 0, 4:7, 5:8] += 2.0
    for fam in ("patchcore", "padim"):
        ad = PA.PretrainedAnomaly(fam)
        ad.fit((X[y == 0][:50], None), None, {}, {"seed": 0})
        s = ad.predict(X)
        assert s[y == 1].mean() > s[y == 0].mean()
        ad.save(tmp_path / fam)
        ad2 = PA.PretrainedAnomaly(fam)
        ad2.load(tmp_path / fam)
        assert np.allclose(ad2.predict(X[:5]), s[:5], rtol=1e-4)


# ---- ROCKET and external baselines ----------------------------------------------------------------------------------
def test_rocket_learns_small_time_series_sets(tmp_path):
    h = bench.synthetic("sequence_classification", 0, 200)
    aml = AutoML("sequence_classification", study="rk", root=str(tmp_path), models=["rocket"],
                 search={"max_trials": 1, "sampler": "defaults"}, execution={"backend": "inline"},
                 quantization={"mode": "none"}, selection={"shortlist": 1})
    aml.fit(h["X"], h["y"], classes=h["classes"], groups=h["groups"])
    aml.freeze()
    assert aml.evaluate()["primary"] > 0.8 and aml.export("native")["format"] == "native"


def test_external_sequence_and_forecast_baselines(tmp_path):
    pytest.importorskip("aeon")
    pytest.importorskip("statsforecast")
    rng = np.random.default_rng(0)
    cols = {"s": [], "t": [], "y": []}
    for k in range(3):
        for t in range(120):
            cols["s"].append(f"s{k}"); cols["t"].append(t)
            cols["y"].append(10 + k + 3 * np.sin(2 * np.pi * t / 12) + rng.normal(0, .2))
    from sai_automl import config as C
    from sai_automl.study import Study
    cfg = C.validate({"schema_version": 1, "study": "fc", "task": "forecasting",
                      "data": {"handle": True, "target": "y", "entity": "s", "time": "t"},
                      "forecast": {"horizon": 6, "season": 12, "context": 24}})
    st = Study.create(cfg, tmp_path, handle={"columns": {k: np.array(v, dtype=object if k == "s" else float)
                                                          for k, v in cols.items()}})
    out = bench._external("statsforecast", st, 10, 0)
    assert np.isfinite(out["primary"]) and out["n_test"] == 3
    h = bench.synthetic("sequence_classification", 0, 120)
    st2 = Study.create(C.validate({"schema_version": 1, "study": "sq", "task": "sequence_classification",
                                   "data": {"handle": True}}), tmp_path, handle=h)
    out2 = bench._external("aeon_rocket", st2, 10, 0)
    assert 0 <= out2["primary"] <= 1


# ---- whole-study budget ------------------------------------------------------------------------------------------------
def test_shortlist_adapts_to_the_whole_study_budget(tmp_path):
    h = bench.synthetic("sequence_classification", 0, 200)
    aml = AutoML("sequence_classification", study="bud", root=str(tmp_path), models=["cnn1d"],
                 search={"max_trials": 3, "sampler": "random", "startup_random_trials": 3, "total_seconds": 600},
                 execution={"backend": "inline"}, quantization={"mode": "none"})
    aml.fit(h["X"], h["y"], classes=h["classes"], groups=h["groups"])
    st = aml.study
    trials = [t for t in st.store.trials() if t["stage"] in ("defaults", "random")]
    trials.sort(key=st._fit_cost, reverse=True)            # the costliest configuration ranks first
    c = st._fit_cost(trials[0])
    # 8c left: one trial with 1 seed needs 3 folds x 1.2c + a 3c reserve = 6.6c; with 3 seeds 13.8c
    st.store.set("started", time.time() - 600 + 8 * c)
    keep, seeds = st._fit_budget(trials, [1, 2, 3])
    assert len(seeds) == 1 and keep[0] is trials[0]                 # fewer seeds, the best is never skipped
    assert any(n.startswith("budget") for n in st.status()["notes"])
    st.store.set("started", time.time())                                           # plenty of time
    keep2, seeds2 = st._fit_budget(trials, [1, 2, 3])
    assert len(seeds2) == 3 and len(keep2) == len(trials)
