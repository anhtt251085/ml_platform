# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Benchmark suites for every task (C-MAPSS RUL with the official last-cycle score, NAB anomaly, M4 forecasting),
image anomaly detection (2-D autoencoder, patch Gaussian), image regression and the spectrogram front end."""

from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "automl"))
os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))

from sai_automl import AutoML, bench, preprocess, public, registry  # noqa: E402

pytest.importorskip("sklearn")
pytest.importorskip("torch")


def _defects(n=320, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, .3, (n, 1, 12, 16)).astype(np.float32) + np.linspace(0, 1, 16)[None, None, None, :]
    y = np.zeros(n, int)
    y[::8] = 1
    for i in np.flatnonzero(y):
        cy, cx = rng.integers(2, 10), rng.integers(2, 14)
        X[i, 0, cy - 1:cy + 1, cx - 1:cx + 1] += 1.5
    return X, y


# ---- image anomaly ------------------------------------------------------------------------------------------------
def test_image_anomaly_with_a_2d_autoencoder_and_patch_gaussian(tmp_path):
    X, y = _defects()
    an = AutoML("anomaly_detection", study="ia", root=str(tmp_path), models=["patch_gaussian", "reconstruction_ae"],
                search={"max_trials": 2, "sampler": "random", "startup_random_trials": 2},
                execution={"backend": "inline"}, quantization={"mode": "ptq"})
    an.fit(X, y, classes=["normal", "anomaly"], groups=np.arange(len(y)) % 32)
    done = {t["candidate"] for t in an.study.store.trials() if t["status"] == "COMPLETED"}
    assert done == {"patch_gaussian", "reconstruction_ae"}
    ae = next(r for r in an.leaderboard() if r["candidate"] == "reconstruction_ae")
    assert ae["metric_basis"].startswith("int8")
    man = an.freeze(ae["trial"])
    assert man["calibration"]["method"] == "conformal_quantile"
    assert an.evaluate()["primary"] is not None and an.export("onnx")["verified"]
    assert registry.deployable(registry.get("reconstruction_ae"), "image")
    assert not registry.deployable(registry.get("patch_gaussian"), "image")


def test_2d_autoencoder_maps_to_sai_core():
    from backend import archspec, automl_bridge
    spec = automl_bridge.to_spec("reconstruction_ae", {"width": 8, "layers": 2, "kernel": 3, "bottleneck": 6},
                                 {"kind": "image", "channels": 1, "height": 12, "width": 16, "n_out": 192})
    assert [l["op"] for l in spec["layers"]] == ["conv", "conv", "fc"] and spec["outputs"] == 192
    assert all(l.get("stride") == 2 for l in spec["layers"][:2]) and archspec.summary(spec)["params"] > 0


# ---- image regression and the spectrogram front end ---------------------------------------------------------------
def test_image_regression(tmp_path):
    rng = np.random.default_rng(0)
    X = rng.normal(0, .2, (240, 1, 10, 10)).astype(np.float32)
    yv = rng.uniform(0, 1, 240)
    X[:, 0, 3:7, 3:7] += (2 * yv)[:, None, None]
    aml = AutoML("image_regression", study="ir", root=str(tmp_path), models=["cnn2d"],
                 search={"max_trials": 2, "sampler": "random", "startup_random_trials": 2},
                 execution={"backend": "inline"}, quantization={"mode": "none"})
    aml.fit(X, yv, groups=np.arange(240) % 24)
    aml.freeze()
    assert aml.evaluate()["primary"] < 0.3                                     # RMSE on a 0..1 target
    assert len(aml.predict(X[:5])["value"]) == 5


def test_spectrogram_shape_and_bands():
    t = np.arange(128)
    X = np.stack([np.sin(2 * np.pi * 0.1 * t), np.sin(2 * np.pi * 0.4 * t)])[None]      # [1, 2, 128]
    S = preprocess.spectrogram(X, 32, 8)
    assert S.shape[:3] == (1, 2, 8) and S.shape[3] == 1 + (128 - 32) // 16
    assert np.argmax(S[0, 0].mean(1)) < np.argmax(S[0, 1].mean(1))          # higher tone -> higher band
    for nb in (3, 9, 17, 33, 129):
        for b in (2, 4, 8, 16, 64):
            e = preprocess.band_edges(nb, b)
            assert len(e) == min(b, nb) + 1 and e[0] == 0 and e[-1] == nb and (np.diff(e) >= 1).all()
    with pytest.raises(ValueError, match="shorter"):
        preprocess.spectrogram(X[:, :, :16], 32, 8)


def test_spectrogram_front_end_lets_2d_models_compete_on_signals(tmp_path):
    h = bench.synthetic("sequence_classification", 0, 400)
    aml = AutoML("sequence_classification", study="sp", root=str(tmp_path), models=["cnn1d", "cnn2d"],
                 search={"max_trials": 4, "sampler": "random", "startup_random_trials": 4,
                         "front_end": {"stft_nfft": [8, 16], "stft_bands": [4, 8]}},
                 deployment={"profiler": "host"}, execution={"backend": "inline"}, quantization={"mode": "none"})
    aml.fit(h["X"], h["y"], classes=h["classes"], groups=h["groups"])
    tr = [t for t in aml.study.store.trials() if t["status"] == "COMPLETED"]
    assert {t["candidate"] for t in tr} == {"cnn1d", "cnn2d"}
    assert all(("stft_nfft" in t["config"]) == (t["candidate"] == "cnn2d") for t in tr)
    c2 = next(r for r in aml.leaderboard() if r["candidate"] == "cnn2d")
    assert c2["resources"]["host"]["params"] > 0
    aml.freeze(c2["trial"])
    p = json.loads((aml.study.dir / "final" / "pipeline.json").read_text())
    assert p["view"] == "image" and p["state"]["stft"]["n_fft"] in (8, 16)
    assert aml.evaluate()["primary"] > 0.5 and len(aml.predict(h["X"][:3])["label"]) == 3


# ---- benchmark suites ---------------------------------------------------------------------------------------------
def test_official_cmapss_score_uses_each_engines_last_cycle(tmp_path):
    (tmp_path / "predictions_test.json").write_text(json.dumps(
        {"id": ["te1||10", "te1||20", "te2||5"], "y": [30, 20, 50], "pred": [0, 25, 40]}))
    out = bench.last_cycle_rul(type("S", (), {"dir": tmp_path})())
    assert out["engines"] == 2 and abs(out["last_cycle_rmse"] - np.sqrt((25 + 100) / 2)) < 1e-9
    assert abs(out["phm08_score"] - ((np.exp(5 / 10) - 1) + (np.exp(10 / 13) - 1))) < 1e-9
    for s in ("rul-lite", "anomaly-lite", "forecast-lite"):
        assert bench.load_suite(s)["datasets"]


def test_public_rul_and_anomaly_loaders(tmp_path, monkeypatch):
    monkeypatch.setenv("SAI_AUTOML_CACHE", str(tmp_path / "cache"))
    try:
        c = public.cmapss("FD001")
        a = public.nab(["realKnownCause/machine_temperature_system_failure.csv"])
    except Exception as e:                          # noqa: BLE001 - offline CI
        pytest.skip(f"public archives not reachable: {e}")
    m = c["manifest"]
    assert sum(v == "dev" for v in m.values()) == 100 and sum(v == "test" for v in m.values()) == 100
    assert c["columns"]["rul"].max() == public.RUL_CAP and len(c["data"]["features"]) == 24
    st = a["columns"]["state"]
    assert set(st) == {"normal", "anomaly"} and 0 < (st == "anomaly").mean() < 0.3
