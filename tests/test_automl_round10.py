# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Pruned kernel front ends, front end + model measured on (emulated) boards, table-driven spectrogram, the online
forecaster bank, and forecasting studies in the platform."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "automl"))
sys.path.insert(0, str(ROOT / "tests"))
os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))
os.environ.setdefault("SAI_PLATFORM_ADMIN_EMAIL", "admin@test.local")
os.environ.setdefault("SAI_PLATFORM_ADMIN_PASSWORD", "admin-pass-123")


pytest.importorskip("sklearn")


def _signal(n=40, C=3, T=128, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.normal(0, 1, (n, C, T)) + (y[:, None, None] * 2 - 1) * np.sin(np.arange(T) / (3 + 2 * y[:, None, None]))
    return X.astype(np.float32), y


# ---- pruned kernel front ends ----------------------------------------------------------------------------------
def test_pruned_minirocket_tables_match_the_engine_and_the_head():
    from backend import features
    from sai_automl.adapters.rocket import RocketAdapter, minirocket_transform, n_features
    X, y = _signal()
    ad = RocketAdapter(True, 2, "minirocket")
    ad.fit((X, y), None, {"features": 840, "keep": 0.1}, {"seed": 1})
    mr = ad.state["minirocket"]
    assert mr["n_features"] == n_features("minirocket", {"features": 840, "keep": 0.1}) == 84
    assert mr["pruned_from"] == 840 and len(ad.state["scaler"].mean_) == 84
    sc = ad.state["scaler"]
    fe = {"type": "minirocket", "raw_length": 128, "channels": 3,
          "params": {**mr, "standardize": {"mean": sc.mean_.tolist(), "scale": sc.scale_.tolist()}}}
    c = features.apply(fe, X)[:, 0, 0]
    a, b = features.feature_affine(fe)
    assert np.array_equal(c, minirocket_transform(X, mr) * a + b)       # C = engine, pruned tables
    full = features.resources({**fe, "params": {**fe["params"], "n_features": 840}, "keep_fraction": 1.0}, 3)
    assert features.resources(fe, 3)["table_bytes"] < 0.2 * features.resources(
        {"type": "minirocket", "raw_length": 128, "channels": 3, "n_features": 840}, 3)["table_bytes"]
    assert full is not None


def test_pruned_rocket_keeps_the_heads_kernels_and_its_scaler(tmp_path):
    import json

    from backend import automl_bridge, features
    from sai_automl.adapters.rocket import RocketAdapter, _features, _kernels
    X, y = _signal()
    ad = RocketAdapter(True, 2, "rocket")
    ad.fit((X, y), None, {"kernels": 100, "keep": 0.25}, {"seed": 3})
    ad.save(tmp_path / "m")
    fj = json.loads((tmp_path / "m" / "frontend.json").read_text())
    assert len(fj["keep"]) == 25 and fj["n_features"] == 50 and len(fj["standardize"]["mean"]) == 50
    fe = {"type": "rocket", "raw_length": 128, "channels": 3, "kernels": 100, "seed": 3, "keep": fj["keep"],
          "standardize": fj["standardize"]}
    ks = _kernels(100, 3, 128, 3)
    ref = _features(X, [ks[i] for i in fj["keep"]])
    a, b = features.feature_affine(fe)
    assert np.abs(features.apply(fe, X)[:, 0, 0] - (ref * a + b)).max() < 1e-3
    spec = automl_bridge.to_spec("rocket", {"kernels": 100, "keep": 0.25}, {"kind": "sequence_windows", "n_out": 2})
    assert spec["input"]["width"] == 50
    assert "sai_frontend_feat_a[]" in features.config_header(fe)


def test_search_estimates_shrink_with_pruning():
    from sai_automl import frontend
    base = {"type": "minirocket", "raw_length": 256, "channels": 3, "n_features": 6720, "input": "int16"}
    full, pruned = frontend.cost(base), frontend.cost({**base, "keep_fraction": 0.05})
    assert pruned["input_bytes"] == 336 and pruned["flash_bytes"] < full["flash_bytes"] / 10
    r = frontend.cost({"type": "rocket", "raw_length": 256, "channels": 3, "kernels": 1000, "keep_fraction": 0.1})
    assert r["input_bytes"] == 200


# ---- table-driven spectrogram -------------------------------------------------------------------------------------
def test_spectrogram_front_end_needs_no_trigonometry_and_matches_the_engine():
    from backend import features
    from sai_automl.preprocess import spectrogram
    X, _ = _signal(6, 2, 256)
    fe = {"type": "logband_stft", "raw_length": 256, "n_fft": 32, "bands": 8, "channels": 2}
    c = features.apply(fe, X)
    e = spectrogram(X, 32, 8)
    assert c.shape == e.shape and np.abs(c - e).max() < 1e-4             # tables + own log vs float64 numpy
    i16 = {**fe, "input": "int16", "input_scale": features.choose_input_scale(X)}
    assert np.array_equal(features.stream_logband(i16, X), features.apply(i16, X))
    h = features.config_header(fe)
    assert "sai_frontend_fft" in h and "sai_frontend_window[]" in h
    src = (features.SRC / "sai_features.c").read_text()
    body = src[src.index("static float band_value"):src.index("int sai_logband_frames")]
    assert "logf(" not in body.replace("sai_logf(", "")                  # no libm log on the spectrogram path


# ---- front end + model on emulated boards ---------------------------------------------------------------------------
def _qemu_ready():
    from backend import hil, sai_engine
    return sai_engine.available() and hil.available("qemu-mps2-an500") and hil.available("qemu-virt-rv32")


@pytest.mark.parametrize("port", ["qemu-mps2-an500", "qemu-virt-rv32"])
def test_front_end_and_model_run_bit_exact_on_the_emulated_isa(tmp_path, port):
    if not _qemu_ready():
        pytest.skip("sai, MCU toolchains or QEMU missing")
    from backend import archspec, boards, exact_eval, features, hil, pipeline, qexport, sai_engine
    X, _ = _signal(16, 2, 256)
    fe = {"type": "logband_stft", "raw_length": 256, "n_fft": 32, "bands": 8, "channels": 2, "input": "int16",
          "input_scale": features.choose_input_scale(X)}
    F = features.apply(fe, X)                                            # [N, 2, 8, 15]
    mean, std = F.mean((0, 2, 3)), F.std((0, 2, 3)) + 1e-6
    Fn = (F - mean[None, :, None, None]) / std[None, :, None, None]
    spec = archspec.normalize({"input": {"channels": 2, "height": 8, "width": 15},
                               "layers": [{"op": "conv", "out": 8, "k": 3}, {"op": "gap"}], "outputs": 3})
    net = archspec.SpecNet(spec).eval()
    net.fold_bn()
    q = qexport.export_qdq(net, Fn.astype(np.float32), tmp_path / "model.onnx")
    pre = {"mean": mean.tolist(), "std": std.tolist(), "input": q["input"], "output": q["output"], "labels": ["a", "b", "c"],
           "task": "classification", "frontend": fe}
    jd = tmp_path / "job"
    jd.mkdir()
    (jd / "main_example.c").write_text(pipeline._example_main(pre, {"name": "t", "labels": ["a", "b", "c"]}))
    (jd / "sai_app.h").write_text(pipeline._app_header(pre, {"name": "t", "labels": ["a", "b", "c"]}))
    (jd / "sai_frontend_config.h").write_text(features.config_header(fe))
    a, b = pipeline._app_qab(pre)
    qq = np.clip(F[:4] * a[None, :, None, None] + b[None, :, None, None], -128, 127)
    xq = np.where(qq >= 0, np.trunc(qq + np.float32(.5)), np.trunc(qq - np.float32(.5))).astype(np.int8)
    expected = exact_eval.run_exact(tmp_path / "model.onnx", tmp_path / "exact", xq)
    target = hil.PORTS[port]["target"]
    sai_engine.compile_build(tmp_path / "model.onnx", target, "fast", tmp_path / "build")
    app = boards.frontend_app_dir(jd, tmp_path / "app")
    fw = hil.build_frontend(tmp_path / "build", app, port, features.quantize_input(fe, X[:4]), True, True,
                            tmp_path / "fw")
    res = hil.run_emulated(fw["elf"], port, timeout=300)
    assert np.array_equal(np.array(res["outputs"]), expected.astype(int))    # raw int16 samples -> same answers
    assert res["frontend_cycles"] > 0 and res["cycles"] > 0
    assert boards._fe_ratio(res, 2.0)["frontend_latency_ms_estimate"] == pytest.approx(
        2.0 * res["frontend_cycles"] / res["cycles"], rel=1e-3)


# ---- forecaster bank --------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("combine", ["select", "weighted"])
def test_forecaster_bank_c_matches_the_engine(tmp_path, combine):
    if not shutil.which("cc"):
        pytest.skip("no host C compiler")
    from sai_automl import cexport, online
    rng = np.random.default_rng(0)
    series = [50 + 0.3 * np.arange(120) + 6 * np.sin(np.arange(120) * 2 * np.pi / 12) + rng.normal(0, 1, 120)
              for _ in range(5)]
    model = online.fit_bank(series, 12, 0.9, combine, max_iter=40)
    y = series[0].astype(np.float32).astype(np.float64)
    F, ch = online.run_bank([y], model, 12)
    d = tmp_path / "c"
    d.mkdir()
    for f in ("sai_forecast.h", "sai_forecast.c"):
        shutil.copy(cexport.RUNTIME / f, d / f)
    (d / "sai_forecast_model.h").write_text(cexport.model_header(model, 12, None, "ets_bank"))
    (d / "test_main.c").write_text(cexport.TEST_BANK)
    (d / "test_vectors.h").write_text(cexport._vectors(y, F[0], 1e-3 * float(np.mean(np.abs(y))), int(ch[0])))
    r = cexport.verify(d)
    assert r["verified"], r
    assert online.bank_state_bytes(model) == sum(72 + 4 * p["season"] + 8 for p in model["bank"])


def test_bank_selects_per_series():
    from sai_automl import online
    t = np.arange(150)
    seasonal = 100 + 20 * np.sin(2 * np.pi * t / 12)
    trending = 100 + 0.8 * t
    model = online.fit_bank([seasonal, trending], 12, 0.9, "select", max_iter=30)
    _, chosen = online.run_bank([seasonal, trending], model, 12)
    picked = [model["bank"][i] for i in chosen]
    assert picked[0]["season"] == 12                          # the seasonal series picks a seasonal member
    assert picked[1]["trend"] != "none" or picked[1]["kind"] == "theta"


# ---- forecasting in the platform -------------------------------------------------------------------------------------
def test_series_csv_upload_guesses_columns_and_parses_dates():
    from backend import data
    rows = ["sensor,timestamp,reading"] + [f"m{k},2026-01-{d + 1:02d}T00:00:00,{k * 10 + d}" for k in range(2)
                                            for d in range(20)]
    meta = data.from_series_csv("\n".join(rows).encode(), "plant.csv", "proprietary")
    assert meta["kind"] == "series" and meta["n_series"] == 2 and meta["median_step"] == 86400.0
    assert {k: meta["columns"][k] for k in ("series", "time", "value")} == {
        "series": "sensor", "time": "timestamp", "value": "reading"}
    assert meta["columns"]["anomaly"] is None and meta["anomaly_labels"] is None      # no label column here
    cols, _ = data.load_series(meta["id"])
    assert len(cols["y"]) == 40
    with pytest.raises(data.DataError, match="repeated time"):
        data.from_series_csv(("t,value\n" + "\n".join(["1,2"] * 10)).encode(), "dup.csv")


def test_forecasting_study_in_the_platform_exports_the_c_forecaster():
    from fastapi.testclient import TestClient

    from backend.app import app
    with TestClient(app) as c:
        r = c.post("/api/auth/login", json={"email": os.environ["SAI_PLATFORM_ADMIN_EMAIL"],
                                            "password": os.environ["SAI_PLATFORM_ADMIN_PASSWORD"]})
        c.headers["Authorization"] = f"Bearer {r.json()['token']}"
        ds = c.post("/api/datasets/series-demo", json={"series": 8, "length": 96}).json()
        assert c.get(f"/api/datasets/{ds['id']}/samples").json()["total"] == 8
        j = c.post("/api/automl/studies", json={"dataset_id": ds["id"], "preset": "smoke", "max_trials": 3,
                                                "horizon": 12, "season": 12, "models": ["seasonal_naive", "ets_online"]})
        assert j.status_code == 200, j.text
        for _ in range(600):
            st = c.get(f"/api/jobs/{j.json()['id']}").json()
            if st["status"] in ("succeeded", "failed"):
                break
            time.sleep(1)
        assert st["status"] == "succeeded", st.get("error")
        jid = j.json()["id"]
        man = c.post(f"/api/automl/studies/{jid}/freeze", json={}).json()
        assert man["candidate"] == "ets_online" and man["deploy"]["c"] == "sai_forecast"
        assert c.post(f"/api/automl/studies/{jid}/project", json={}).status_code == 400
        pk = c.post(f"/api/automl/studies/{jid}/c-package").json()
        assert "sai_forecast_model.h" in pk["files"] and pk["ram_bytes_per_series"] == 120
        if shutil.which("cc"):
            assert pk["host_check"]["verified"], pk
        z = c.get(pk["download"])                 # round 13: like every compiled package, approval first
        assert z.status_code == 403 and "approval" in z.json()["detail"]
