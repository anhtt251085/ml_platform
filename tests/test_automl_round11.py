# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Integer MiniRocket (and unit-level pruning), front-end time calibrated from board runs, anomaly alarms from the
forecaster bank's one-step error, and the forecast view of a frozen forecasting study."""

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
os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))
os.environ.setdefault("SAI_PLATFORM_ADMIN_EMAIL", "admin@test.local")
os.environ.setdefault("SAI_PLATFORM_ADMIN_PASSWORD", "admin-pass-123")

pytest.importorskip("sklearn")


def _signal(n=40, C=3, T=128, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    X = rng.normal(0, 1, (n, C, T)) + (y[:, None, None] * 2 - 1) * np.sin(np.arange(T) / (3 + 2 * y[:, None, None]))
    return X.astype(np.float32), y


# ---- integer MiniRocket -------------------------------------------------------------------------------------------
def test_integer_minirocket_c_is_exact_against_an_integer_reference():
    from backend import features
    from sai_automl.adapters.rocket import _conv9, minirocket_fit
    X, _ = _signal(6, 3, 200)
    mu, sd = X.mean((0, 2)), X.std((0, 2))
    p = minirocket_fit((X - mu[None, :, None]) / sd[None, :, None], 420, 2, "int")
    assert p["arith"] == "int" and all(isinstance(b, int) for u in p["units"] for b in u["biases"])
    fe = {"type": "minirocket", "raw_length": 200, "channels": 3, "params": p, "input": "int16",
          "input_scale": features.choose_input_scale(X), "norm": {"mean": mu.tolist(), "std": sd.tolist()}}
    c = features.apply(fe, X)[:, 0, 0]
    xi = features.quantize_input(fe, X).astype(np.int64)
    qa, qb = features.q15_affine(fe, 3)
    nrm = np.clip((xi * qa[None, :, None].astype(np.int64) + qb[None, :, None]) >> 15, -32768, 32767)
    ref = [(_conv9(nrm[:, u["channels"]].sum(1), u["dilation"], u["pad"], u["taps"]) > int(b)).mean(1)
           for u in p["units"] for b in u["biases"]]
    assert np.array_equal(c, np.stack(ref, 1).astype(np.float32))
    assert features.frontend_kind(fe) == "minirocket_stream"        # on int16 input the MCU streams it (round 13)
    h = features.config_header(fe)
    assert "sai_frontend_thresholds[]" in h and "sai_frontend_biases[]" not in h
    with pytest.raises(ValueError, match="int16"):
        features.apply({**fe, "input": None}, X)


def test_integer_minirocket_matches_float_accuracy_and_unit_pruning_drops_units():
    from sai_automl.adapters.rocket import RocketAdapter
    X, y = _signal(80, 2, 128, seed=3)
    Xn = (X - X.mean((0, 2), keepdims=True)) / X.std((0, 2), keepdims=True)
    tr, te = slice(0, 60), slice(60, 80)
    acc, units = {}, {}
    for cfg in ({"arith": "float", "keep": 0.1, "prune": "feature"}, {"arith": "int", "keep": 0.1, "prune": "feature"},
                {"arith": "int", "keep": 0.1, "prune": "unit"}):
        ad = RocketAdapter(True, 2, "minirocket")
        ad.fit((Xn[tr], y[tr]), None, {"features": 6720, **cfg}, {"seed": 0})      # ~10 features per unit
        k = (cfg["arith"], cfg["prune"])
        acc[k] = float((ad.predict(Xn[te]).argmax(1) == y[te]).mean())
        units[k] = len(ad.state["minirocket"]["units"])
        assert ad.state["minirocket"]["n_features"] == 672
    assert acc[("int", "feature")] >= acc[("float", "feature")] - 0.1
    assert units[("int", "unit")] < units[("int", "feature")] / 2


def _qemu_ready():
    from backend import hil, sai_engine
    return sai_engine.available() and hil.available("qemu-virt-rv32") and hil.available("qemu-virt-rv32-nofpu")


def test_integer_minirocket_is_bit_exact_and_much_cheaper_without_an_fpu(tmp_path):
    if not _qemu_ready():
        pytest.skip("sai, RISC-V toolchain or QEMU missing")
    from backend import archspec, boards, exact_eval, features, hil, pipeline, qexport, sai_engine
    from sai_automl.adapters.rocket import RocketAdapter
    X, y = _signal(30, 2, 128)
    Xn = (X - X.mean((0, 2), keepdims=True)) / X.std((0, 2), keepdims=True)
    mu, sd = X.mean((0, 2)), X.std((0, 2))
    counts = {}
    for arith in ("float", "int"):
        ad = RocketAdapter(True, 2, "minirocket")
        ad.fit((Xn, y), None, {"features": 420, "keep": 0.25, "arith": arith}, {"seed": 0})
        sc = ad.state["scaler"]
        fe = {"type": "minirocket", "raw_length": 128, "channels": 2, "input": "int16",
              "input_scale": features.choose_input_scale(X), "norm": {"mean": mu.tolist(), "std": sd.tolist()},
              "params": {**ad.state["minirocket"], "standardize": {"mean": sc.mean_.tolist(), "scale": sc.scale_.tolist()}}}
        F = features.apply(fe, X)
        d = tmp_path / arith
        d.mkdir()
        spec = archspec.normalize({"input": {"channels": 1, "height": 1, "width": F.shape[-1]}, "layers": [],
                                   "outputs": 2})
        net = archspec.SpecNet(spec).eval()
        net.fold_bn()
        m_, s_ = float(F.mean()), float(F.std())
        q = qexport.export_qdq(net, ((F - m_) / s_).astype(np.float32), d / "model.onnx")
        pre = {"mean": [m_], "std": [s_], "input": q["input"], "output": q["output"], "labels": ["a", "b"],
               "task": "classification", "frontend": fe}
        jd = d / "job"
        jd.mkdir()
        (jd / "main_example.c").write_text(pipeline._example_main(pre, {"name": "t", "labels": ["a", "b"]}))
        (jd / "sai_app.h").write_text(pipeline._app_header(pre, {"name": "t", "labels": ["a", "b"]}))
        (jd / "sai_frontend_config.h").write_text(features.config_header(fe))
        a, b = pipeline._app_qab(pre)
        qq = np.clip(F[:3] * a[0] + b[0], -128, 127)
        xq = np.where(qq >= 0, np.trunc(qq + np.float32(.5)), np.trunc(qq - np.float32(.5))).astype(np.int8)
        expected = exact_eval.run_exact(d / "model.onnx", d / "exact", xq)
        sai_engine.compile_build(d / "model.onnx", "md6605", "fast", d / "build")
        app = boards.frontend_app_dir(jd, d / "app")
        fw = hil.build_frontend(d / "build", app, "qemu-virt-rv32-nofpu", features.quantize_input(fe, X[:3]), True,
                                features.is_stream_minirocket(fe), d / "fw")   # integer: streams (round 13)
        r = hil.run_emulated(fw["elf"], "qemu-virt-rv32-nofpu", timeout=600)
        assert np.array_equal(np.array(r["outputs"]), expected.astype(int))
        counts[arith] = r["frontend_cycles"]
    assert counts["int"] * 4 < counts["float"]            # soft-float vs integer kernels on a core without FPU


# ---- calibrated front-end time ------------------------------------------------------------------------------------
def test_board_runs_calibrate_the_front_end_time_estimate():
    from backend import automl_bridge, boards, db
    db.init()
    fe = {"type": "logband_stft", "raw_length": 256, "n_fft": 32, "bands": 8, "channels": 3, "input": "int16",
          "input_scale": 0.01}
    before = automl_bridge.add_frontend({"ram_bytes": 1000, "latency_ms": 1.0}, fe, "md6605")["frontend"]
    assert "heuristic" in before["evidence"]["latency_ms"]
    # the board's kind (emulated) comes from its registration, not from the result's flags
    boards.register("lab-cal", [{"id": "EMU-CAL-01", "target": "md6605", "emulated": True}])
    run = boards.request_run("job_cal", "md6605", "EMU-CAL-01", {"frontend": True, "frontend_estimate": {
        "kind": "logband_stft_stream", "ops": before["ops"]}})
    boards.complete(run["id"], {"ok": True, "emulated": True, "outputs": [], "frontend_cycles": 30 * before["ops"],
                                "cycles": 1000, "config": {"counts": "instructions"}})
    cal = boards.frontend_calibration()["md6605:logband_stft_stream"]
    assert cal["cycles_per_op"] == pytest.approx(30.0) and cal["evidence"] == "emulated_instructions"
    after = automl_bridge.add_frontend({"ram_bytes": 1000, "latency_ms": 1.0}, fe, "md6605")["frontend"]
    assert "calibrated" in after["evidence"]["latency_ms"] and after["cycles_per_op"] == pytest.approx(30.0)
    assert after["latency_ms"] == pytest.approx(before["ops"] * 30.0 / 66_666_666 * 1000, rel=1e-6)


# ---- anomaly alarms from forecasts -------------------------------------------------------------------------------
def _spiky(n_series=6, n=150):
    rng = np.random.default_rng(3)
    cols = {"s": [], "t": [], "y": []}
    for k in range(n_series):
        y = 100 + k * 5 + 0.3 * np.arange(n) + 10 * np.sin(2 * np.pi * np.arange(n) / 12) + rng.normal(0, 1, n)
        y[n - 6] += 15                                       # one spike inside the sealed test horizon
        cols["s"] += [f"s{k}"] * n
        cols["t"] += list(range(n))
        cols["y"] += y.tolist()
    return cols


def test_bank_alarms_catch_spikes_at_the_calibrated_false_alarm_rate(tmp_path):
    pytest.importorskip("scipy")
    from sai_automl import AutoML
    aml = AutoML("forecasting", study="an", root=str(tmp_path), models=["ets_bank"],
                 forecast={"horizon": 12, "season": 12, "context": 24}, search={"max_trials": 1, "sampler": "defaults"},
                 execution={"backend": "inline"}, quantization={"mode": "none"}, calibration={"anomaly_far": 0.01})
    aml.fit(data=_spiky(), target="y", entity="s", time="t")
    man = aml.study.freeze()
    assert man["anomaly"]["threshold"] > 1 and man["anomaly"]["far"] == 0.01
    ev = aml.study.evaluate_sealed()["anomaly"]
    flagged = ev["alarm_index_by_series"]
    assert all(6 in flagged[s] for s in flagged)             # every spike (test index 6) raises an alarm
    assert ev["alarms"] - len(flagged) <= 2                  # and almost nothing else
    if shutil.which("cc"):
        r = aml.study.export("c")
        assert r["host_check"]["verified"], r["host_check"]  # includes the C anomaly score
        assert "SAI_FORECAST_ALARM_THRESHOLD" in (Path(r["path"]) / "sai_forecast_model.h").read_text()


# ---- forecast view ----------------------------------------------------------------------------------------------------
def test_forecast_view_keeps_the_test_sealed_until_it_is_opened():
    from fastapi.testclient import TestClient

    from backend.app import app
    with TestClient(app) as c:
        r = c.post("/api/auth/login", json={"email": os.environ["SAI_PLATFORM_ADMIN_EMAIL"],
                                            "password": os.environ["SAI_PLATFORM_ADMIN_PASSWORD"]})
        c.headers["Authorization"] = f"Bearer {r.json()['token']}"
        ds = c.post("/api/datasets/series-demo", json={"series": 6, "length": 120}).json()
        assert ds["anomaly_labels"] == 3
        j = c.post("/api/automl/studies", json={"dataset_id": ds["id"], "preset": "smoke", "max_trials": 2,
                                                "horizon": 12, "season": 12, "models": ["ets_bank", "seasonal_naive"]})
        jid = j.json()["id"]
        for _ in range(600):
            st = c.get(f"/api/jobs/{jid}").json()
            if st["status"] in ("succeeded", "failed"):
                break
            time.sleep(1)
        assert st["status"] == "succeeded", st.get("error")
        assert c.get(f"/api/automl/studies/{jid}/forecasts").status_code == 409        # freeze first
        man = c.post(f"/api/automl/studies/{jid}/freeze", json={}).json()
        v = c.get(f"/api/automl/studies/{jid}/forecasts?series=s02").json()
        assert v["selected"] == "s02" and len(v["forecast"]["y"]) == 12 and v["test"] is None
        if man["candidate"] == "ets_bank":
            assert v["member"]
        c.post(f"/api/automl/studies/{jid}/evaluate", json={})
        v = c.get(f"/api/automl/studies/{jid}/forecasts?series=s02").json()
        assert len(v["test"]["y"]) == 12 and len(v["test"]["mae_by_horizon"]) == 12
        if man["candidate"] == "ets_bank":
            a = v["test"]["anomaly"]
            assert a["labelled"] and a["recall"] is not None
