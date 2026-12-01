# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Streaming integer MiniRocket (fits the MD6605), CUSUM change detection on the forecaster bank, and exported
forecasters on (emulated) boards behind the package approval."""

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

pytest.importorskip("sklearn")


# ---- streaming integer MiniRocket ------------------------------------------------------------------------------------
@pytest.mark.parametrize("C,T,md", [(1, 256, 0), (3, 256, 8), (2, 100, 4)])
def test_streaming_minirocket_equals_the_batch_front_end(C, T, md):
    from backend import features
    from sai_automl.adapters.rocket import minirocket_fit, prune_minirocket
    rng = np.random.default_rng(C)
    X = (rng.normal(0, 1, (3, C, T)) + np.sin(np.arange(T) / 5)).astype(np.float32)
    mu, sd = X.mean((0, 2)), X.std((0, 2))
    p = minirocket_fit((X - mu[None, :, None]) / sd[None, :, None], 1680, 1, "int", "unit", md)
    p = prune_minirocket(p, np.sort(rng.choice(p["n_features"], 168, replace=False)))
    fe = {"type": "minirocket", "raw_length": T, "channels": C, "params": p, "input": "int16",
          "input_scale": features.choose_input_scale(X), "norm": {"mean": mu.tolist(), "std": sd.tolist()}}
    assert np.array_equal(features.stream_minirocket(fe, X), features.apply(fe, X))
    if md:
        assert features.ring_len(fe) <= 8 * md + 1
    r = features.resources(fe, C)
    assert r["kind"] == "minirocket_stream" and r["streaming"]
    assert r["raw_bytes"] == 2 * C * features.ring_len(fe) and r["work_bytes"] == 2 * 168 + features.MR_STREAM_STATE_BYTES


def test_streaming_minirocket_sorted_thresholds_and_the_unsorted_fallback_are_exact():
    """The engine sorts integer thresholds within a unit (the C counts a kernel output with one binary search); a
    model frozen before that (unsorted) takes the per-feature path. Both equal the batch front end."""
    from backend import features
    from sai_automl.adapters.rocket import minirocket_fit
    rng = np.random.default_rng(7)
    X = (rng.normal(0, 1, (3, 2, 160)) + np.cos(np.arange(160) / 4)).astype(np.float32)
    p = minirocket_fit(X, 840, 3, "int", "unit", 8)
    assert all(u["biases"] == sorted(u["biases"]) for u in p["units"])
    fe = {"type": "minirocket", "raw_length": 160, "channels": 2, "params": p, "input": "int16",
          "input_scale": features.choose_input_scale(X), "norm": {"mean": [0, 0], "std": [1, 1]}}
    assert np.array_equal(features.stream_minirocket(fe, X), features.apply(fe, X))
    shuffled = {**p, "units": [{**u, "biases": list(rng.permutation(u["biases"]).tolist())} for u in p["units"]]}
    fe2 = {**fe, "params": shuffled}
    assert np.array_equal(features.stream_minirocket(fe2, X), features.apply(fe2, X))
    tied = {**p, "units": [{**u, "biases": sorted([u["biases"][0]] * 2 + u["biases"][2:])} for u in p["units"]]}
    fe3 = {**fe, "params": tied}                                         # equal thresholds share their count
    assert np.array_equal(features.stream_minirocket(fe3, X), features.apply(fe3, X))


def test_streaming_minirocket_fits_the_md6605_before_training():
    from backend import automl_bridge
    fe = {"type": "minirocket", "raw_length": 256, "channels": 3, "n_features": 6720, "arith": "int",
          "max_dilation": 8, "keep_fraction": 0.05, "seed": 17, "input": "int16"}
    rep = automl_bridge.add_frontend({"ram_bytes": 100, "flash_bytes": 3000, "latency_ms": 1.0, "fits_board": True},
                                     fe, "md6605")
    assert rep["fits_board"] and rep["frontend"]["ram_bytes"] < 2048 and rep["frontend"]["input_bytes"] == 336
    float_fe = {**fe, "arith": "float"}
    assert not automl_bridge.add_frontend({"ram_bytes": 100, "flash_bytes": 3000, "latency_ms": 1.0,
                                           "fits_board": True}, float_fe, "md6605")["fits_board"]
    from sai_automl import frontend
    assert frontend.cost(fe)["ram_bytes"] < 2048                   # the engine's own estimate agrees


def test_generated_firmware_for_streaming_minirocket_compiles(tmp_path):
    import shutil
    import subprocess
    if not shutil.which("cc"):
        pytest.skip("no host C compiler")
    from backend import features, pipeline
    from sai_automl.adapters.rocket import minirocket_fit
    sys.path.insert(0, str(ROOT / "tests"))
    from test_automl_round9 import _stub_headers
    X = np.random.default_rng(0).normal(size=(4, 2, 128)).astype(np.float32)
    p = minirocket_fit(X, 168, 1, "int", "unit", 4)
    p["standardize"] = {"mean": [0.5] * 168, "scale": [0.1] * 168}
    fe = {"type": "minirocket", "raw_length": 128, "channels": 2, "params": p, "input": "int16", "input_scale": 0.001,
          "norm": {"mean": [0, 0], "std": [1, 2]}}
    pre = {"mean": [0.0], "std": [1.0], "input": {"scale": 0.1, "zero_point": 0},
           "output": {"scale": 0.1, "zero_point": 0}, "labels": ["a", "b"], "task": "classification", "frontend": fe}
    _stub_headers(tmp_path, 168, 1)
    (tmp_path / "sai_app.h").write_text(pipeline._app_header(pre, {"name": "t", "labels": ["a", "b"]}))
    (tmp_path / "frontend").mkdir()
    (tmp_path / "frontend" / "sai_frontend_config.h").write_text(features.config_header(fe))
    for f in ("sai_features.h", "sai_features.c"):
        shutil.copy(features.SRC / f, tmp_path / "frontend" / f)
    src = pipeline._example_main(pre, {"name": "t", "labels": ["a", "b"]})
    assert "sai_minirocket_stream_push" in src and "sai_push" in src
    (tmp_path / "main.c").write_text(src)
    r = subprocess.run(["cc", "-std=c11", "-Wall", "-Werror", "-Wno-unused-function", "-I", str(tmp_path), "-I",
                        str(tmp_path / "frontend"), "-c", str(tmp_path / "main.c"), "-o", str(tmp_path / "m.o")],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


# ---- change detection ----------------------------------------------------------------------------------------------
def _shifted(n_series=10, n=160, H=12, kind="level"):
    rng = np.random.default_rng(5)
    cols, truth = {"s": [], "t": [], "y": []}, {}
    for k in range(n_series):
        y = 100 + k * 5 + 0.3 * np.arange(n) + 10 * np.sin(2 * np.pi * np.arange(n) / 12) + rng.normal(0, 1, n)
        if k % 2 == 0:
            t0 = n - H + 3
            y[t0:] += 6 if kind == "level" else 1.2 * np.arange(1, n - t0 + 1)
            truth[f"s{k}"] = 3
        cols["s"] += [f"s{k}"] * n
        cols["t"] += list(range(n))
        cols["y"] += y.tolist()
    return cols, truth


@pytest.mark.parametrize("kind", ["level", "drift"])
def test_cusum_catches_level_shifts_and_drifts_with_few_false_alarms(tmp_path, kind):
    pytest.importorskip("scipy")
    from sai_automl import AutoML
    cols, truth = _shifted(kind=kind)
    aml = AutoML("forecasting", study="cu", root=str(tmp_path), models=["ets_bank"],
                 forecast={"horizon": 12, "season": 12, "context": 24}, search={"max_trials": 1, "sampler": "defaults"},
                 execution={"backend": "inline"}, quantization={"mode": "none"},
                 calibration={"anomaly_far": 0.01, "change_per_1000": 1.0})
    aml.fit(data=cols, target="y", entity="s", time="t")
    man = aml.study.freeze()
    cu = man["anomaly"]["cusum"]
    assert cu["h"] is not None and cu["dev_rate_per_1000"] <= 1.0
    ev = aml.study.evaluate_sealed()["anomaly"]
    ch = ev["change_index_by_series"]
    caught = [s for s, t0 in truth.items() if any(i >= t0 for i in ch.get(s, []))]
    assert len(caught) >= 4                                            # of 5 changed series
    assert sum(len(v) for s, v in ch.items() if s not in truth) <= 1   # unchanged series
    import shutil
    if shutil.which("cc"):
        r = aml.study.export("c")
        assert r["host_check"]["verified"], r["host_check"]              # C CUSUM gives the engine's alarm count
        assert "SAI_FORECAST_CUSUM_H" in (Path(r["path"]) / "sai_forecast_model.h").read_text()


def test_cusum_restarts_after_an_alarm():
    from sai_automl import online
    r = np.r_[np.zeros(20), np.full(20, 3.0)]
    a = online.cusum(r, 1.0, 5.0)
    assert a and a[0] == 22 and all(b - a_ >= 3 for a_, b in zip(a, a[1:]))


# ---- forecasters on boards, behind the approval -----------------------------------------------------------------------------
def test_forecaster_package_is_approval_gated_and_runs_bit_exact_on_emulated_boards():
    from backend import hil
    from fastapi.testclient import TestClient

    from backend.app import app
    with TestClient(app) as c:
        r = c.post("/api/auth/login", json={"email": os.environ["SAI_PLATFORM_ADMIN_EMAIL"],
                                            "password": os.environ["SAI_PLATFORM_ADMIN_PASSWORD"]})
        c.headers["Authorization"] = f"Bearer {r.json()['token']}"
        ds = c.post("/api/datasets/series-demo", json={"series": 6, "length": 120}).json()
        j = c.post("/api/automl/studies", json={"dataset_id": ds["id"], "preset": "smoke", "max_trials": 1,
                                                "horizon": 12, "season": 12, "models": ["ets_online"]}).json()
        for _ in range(600):
            st = c.get(f"/api/jobs/{j['id']}").json()
            if st["status"] in ("succeeded", "failed"):
                break
            time.sleep(1)
        assert st["status"] == "succeeded", st.get("error")
        jid = j["id"]
        c.post(f"/api/automl/studies/{jid}/freeze", json={})
        pk = c.post(f"/api/automl/studies/{jid}/c-package").json()
        assert pk["approval"]["status"] == "not_requested"
        assert c.get(pk["download"]).status_code == 403                  # like every compiled package
        assert c.post(f"/api/packages/{jid}/request", json={"note": "t"}).status_code == 200
        listed = [p for p in c.get("/api/packages").json()["packages"] if p["job_id"] == jid]
        assert listed and listed[0]["kind"] == "forecaster" and listed[0]["approval"]["status"] == "pending"
        if not (hil.available("qemu-virt-rv32") and Path(os.environ.get("SAI_MD6605_GCC", "/nonexistent")).exists()):
            return
        br = c.post(f"/api/automl/studies/{jid}/c-package/board-run", json={"target": "md6605"})
        assert br.status_code == 200, br.text
        for _ in range(300):
            rr = next(x for x in c.get(f"/api/boards/runs?job_id={jid}").json() if x["id"] == br.json()["id"])
            if rr["status"] in ("succeeded", "failed"):
                break
            time.sleep(1)
        res = rr["result"]
        assert rr["status"] == "succeeded" and res["outputs_match"], res
        assert res["cycles"] > 0 and res["stack_painted"] > 0
