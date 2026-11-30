# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Shared-sum MiniRocket, the firmware checked over the whole test split on the emulated MCU, pinned search
configurations, and the forecaster bank's alpha variants / multiplicative members."""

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


def _signal(n=8, C=3, T=160, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.normal(0, 1, (n, C, T)) + np.sin(np.arange(T) / 4)).astype(np.float32)


# ---- shared-sum MiniRocket -------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mix", ["unit", "dilation"])
@pytest.mark.parametrize("arith", ["float", "int"])
def test_shared_sum_minirocket_is_still_bit_exact(mix, arith):
    from backend import features
    from sai_automl.adapters.rocket import _conv9, minirocket_fit, minirocket_transform
    X = _signal()
    mu, sd = X.mean((0, 2)), X.std((0, 2))
    Xn = ((X - mu[None, :, None]) / sd[None, :, None]).astype(np.float32)
    p = minirocket_fit(Xn, 840, 1, arith, mix)
    fe = {"type": "minirocket", "raw_length": 160, "channels": 3, "params": p,
          "norm": {"mean": mu.tolist(), "std": sd.tolist()}}
    if mix == "dilation":                                   # all kernels of a dilation read the same channels
        by_d = {}
        for u in p["units"]:
            by_d.setdefault(u["dilation"], set()).add(tuple(u["channels"]))
        assert all(len(v) == 1 for v in by_d.values())
    if arith == "float":
        a, b = features.input_affine(fe, 3)
        assert np.array_equal(features.apply(fe, X)[:, 0, 0],
                              minirocket_transform(X * a[None, :, None] + b[None, :, None], p))
    else:
        fe.update(input="int16", input_scale=features.choose_input_scale(X))
        xi = features.quantize_input(fe, X).astype(np.int64)
        qa, qb = features.q15_affine(fe, 3)
        nrm = np.clip((xi * qa[None, :, None].astype(np.int64) + qb[None, :, None]) >> 15, -32768, 32767)
        ref = [(_conv9(nrm[:, u["channels"]].sum(1), u["dilation"], u["pad"], u["taps"]) > int(bb)).mean(1)
               for u in p["units"] for bb in u["biases"]]
        assert np.array_equal(features.apply(fe, X)[:, 0, 0], np.stack(ref, 1).astype(np.float32))


def test_minirocket_work_memory_is_three_windows():
    from backend import features
    from sai_automl import frontend
    from sai_automl.adapters.rocket import minirocket_fit
    p = minirocket_fit(_signal(), 168, 0)
    fe = {"type": "minirocket", "raw_length": 160, "channels": 3, "params": p}
    assert features.resources(fe, 3)["work_bytes"] == 4 * 3 * 160
    assert frontend.cost(fe)["work_bytes"] == 4 * 3 * 160
    pi = minirocket_fit(_signal(), 168, 0, "int")
    assert features.work_floats({**fe, "params": pi}) * 4 >= 12 * 160 + 2 * 3 * 160


# ---- pinned search configurations ---------------------------------------------------------------------------------------
def test_search_pin_fixes_a_candidates_configuration(tmp_path):
    from sai_automl import AutoML, bench
    h = bench.synthetic("sequence_classification", 0, 120)
    aml = AutoML("sequence_classification", study="pin", root=str(tmp_path), models=["minirocket"],
                 search={"max_trials": 2, "sampler": "random", "startup_random_trials": 2,
                         "pin": {"minirocket": {"features": 168, "keep": 0.5, "arith": "int"}}},
                 execution={"backend": "inline"}, quantization={"mode": "none"}, protocol={"seeds": [1]})
    aml.fit(h["X"], h["y"], classes=h["classes"], groups=h["groups"])
    cfgs = [t["config"] for t in aml.study.store.trials() if t["candidate"] == "minirocket"]
    assert cfgs and all(c["features"] == 168 and c["keep"] == 0.5 and c["arith"] == "int" for c in cfgs)


# ---- forecaster bank -----------------------------------------------------------------------------------------------------
def test_bank_variants_and_multiplicative_members_run_in_c(tmp_path):
    if not shutil.which("cc"):
        pytest.skip("no host C compiler")
    from sai_automl import cexport, online
    rng = np.random.default_rng(1)
    t = np.arange(120)
    series = [(100 + 0.5 * t) * (1 + 0.2 * np.sin(2 * np.pi * t / 12)) + rng.normal(0, 1, 120) for _ in range(4)]
    model = online.fit_bank(series, 12, 0.9, "select", max_iter=30, variants=True, mul=True)
    kinds = [(p["kind"], p["trend"], p["season"], p.get("mul")) for p in model["bank"]]
    assert ("ets", "damped", 12, True) in kinds and len(model["bank"]) % 3 == 0
    y = series[0].astype(np.float32).astype(np.float64)
    F, ch = online.run_bank([y], model, 12)
    d = tmp_path / "c"
    d.mkdir()
    for f in ("sai_forecast.h", "sai_forecast.c"):
        shutil.copy(cexport.RUNTIME / f, d / f)
    (d / "sai_forecast_model.h").write_text(cexport.model_header(model, 12, None, "ets_bank"))
    (d / "test_main.c").write_text(cexport.TEST_BANK)
    s = online.bank_anomaly_scores([y], model)[0]
    (d / "test_vectors.h").write_text(cexport._vectors(y, F[0], 1e-3 * float(np.mean(np.abs(y))), int(ch[0]),
                                                       float(s[-1])))
    r = cexport.verify(d)
    assert r["verified"], r


def test_bank_without_mul_has_no_multiplicative_members():
    from sai_automl import online
    t = np.arange(80)
    model = online.fit_bank([50 + np.sin(t)], 12, 0.9, "select", max_iter=5)
    assert not any(p.get("mul") for p in model["bank"])


# ---- firmware over the whole test split ------------------------------------------------------------------------------------
def test_project_firmware_is_checked_on_the_emulated_mcu_over_the_test_split():
    from backend import hil, sai_engine
    if not (sai_engine.available() and hil.available("qemu-virt-rv32")):
        pytest.skip("sai, RISC-V toolchain or QEMU missing")
    from fastapi.testclient import TestClient

    from backend.app import app
    with TestClient(app) as c:
        r = c.post("/api/auth/login", json={"email": os.environ["SAI_PLATFORM_ADMIN_EMAIL"],
                                            "password": os.environ["SAI_PLATFORM_ADMIN_PASSWORD"]})
        c.headers["Authorization"] = f"Bearer {r.json()['token']}"
        ds = c.post("/api/datasets/demo", json={"template_id": "bearing-fault", "per_class": 25}).json()
        pr = c.post("/api/projects", json={"name": "device check", "template_id": "bearing-fault",
                                           "dataset_id": ds["id"], "targets": ["md6605"], "sizes": ["tiny"]})
        assert pr.status_code == 200, pr.text
        jid = pr.json()["job"]["id"]
        for _ in range(1800):
            st = c.get(f"/api/jobs/{jid}").json()
            if st["status"] in ("succeeded", "failed"):
                break
            time.sleep(1)
        assert st["status"] == "succeeded", st.get("error")
        dv = st["result"]["device"]
        assert dv["status"] == "ok" and dv["n"] == dv["of_test"] and dv["agreement"] == 1.0, dv
        assert dv["metric"]["value"] == st["result"]["exact"]["value"]       # same outputs -> same metric
