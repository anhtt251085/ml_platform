# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Round 14 (optimisation): strided MiniRocket, cost-aware unit pruning, the streaming front end's cost model fitted
to instruction counts, and the flash of the front-end code a firmware actually links."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "automl"))
os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))
os.environ.setdefault("SAI_PLATFORM_ADMIN_EMAIL", "admin@test.local")
os.environ.setdefault("SAI_PLATFORM_ADMIN_PASSWORD", "admin-pass-123")

pytest.importorskip("sklearn")


# ---- position stride -------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("stride,C,T", [(2, 3, 256), (4, 2, 130), (2, 1, 61)])
def test_strided_minirocket_engine_batch_and_stream_agree(stride, C, T):
    """Round 14: every stride-th kernel position. The engine's transform (what the head is trained on), the batch C
    front end and the streaming one give the same features exactly."""
    from backend import features
    from sai_automl.adapters.rocket import minirocket_fit, prune_minirocket
    rng = np.random.default_rng(stride * 10 + C)
    X = (rng.normal(0, 1, (3, C, T)) + np.sin(np.arange(T) / 6)).astype(np.float32)
    p = minirocket_fit(X, 840, 2, "int", "unit", 8, stride)
    assert p["stride"] == stride
    p = prune_minirocket(p, np.sort(rng.choice(p["n_features"], 120, replace=False)))
    fe = {"type": "minirocket", "raw_length": T, "channels": C, "params": p, "input": "int16",
          "input_scale": features.choose_input_scale(X), "norm": {"mean": [0.0] * C, "std": [1.0] * C}}
    batch = features.apply(fe, X)
    assert np.array_equal(features.stream_minirocket(fe, X), batch)
    from sai_automl.adapters.rocket import _conv9                     # the engine's integer reference, strided
    xi = features.quantize_input(fe, X).astype(np.int64)
    qa, qb = features.q15_affine(fe, C)
    nrm = np.clip((xi * qa[None, :, None].astype(np.int64) + qb[None, :, None]) >> 15, -32768, 32767)
    ref = [(_conv9(nrm[:, u["channels"]].sum(1), u["dilation"], u["pad"], u["taps"])[:, ::stride] > int(b_)).mean(1)
           for u in p["units"] for b_ in u["biases"]]
    assert np.array_equal(batch[:, 0, 0], np.stack(ref, 1).astype(np.float32))
    assert "#define SAI_FRONTEND_STRIDE " + str(stride) in features.config_header(fe)


def test_stride_is_integer_only_and_cost_follows_it():
    from sai_automl.adapters.rocket import Unsupported, minirocket_fit, stream_cost
    X = np.random.default_rng(0).normal(size=(2, 2, 200))
    with pytest.raises(Unsupported):
        minirocket_fit(X, 168, 0, "float", "unit", 8, 2)
    p1 = minirocket_fit(X, 840, 0, "int", "unit", 8, 1)
    p2 = minirocket_fit(X, 840, 0, "int", "unit", 8, 2)
    c1, c2 = stream_cost(p1, 200, 2), stream_cost(p2, 200, 2)
    assert 0.4 < c2 / c1 < 0.65                                         # kernel work roughly halves


# ---- cost-aware pruning --------------------------------------------------------------------------------------------
def _classes(n=60, C=3, T=160, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    t = np.arange(T)
    X = rng.normal(0, 0.6, (n, C, T))
    for i in range(n):
        X[i, 0] += np.sin(2 * np.pi * t / (8 + 6 * y[i]))
        X[i, 1] += (y[i] == 2) * np.sign(np.sin(2 * np.pi * t / 40))
    return X.astype(np.float64), y


def test_cost_aware_pruning_keeps_the_features_for_much_less_device_work():
    from sai_automl.adapters.rocket import RocketAdapter, stream_cost
    X, y = _classes()
    Xte, yte = _classes(seed=1)
    res = {}
    for prune in ("unit", "cost"):
        ad = RocketAdapter(True, 3, "minirocket")
        ad.fit((X, y), None, {"features": 3360, "keep": 0.05, "arith": "int", "max_dilation": 8, "prune": prune},
               {"seed": 3})
        p = ad.state["minirocket"]
        pr = ad.predict(Xte)
        acc = float(((np.argmax(pr, 1) if np.ndim(pr) == 2 else pr) == yte).mean())
        res[prune] = (p["n_features"], stream_cost(p, 160, 3), acc)
    assert res["unit"][0] == res["cost"][0] == 168                      # same number of features
    assert res["cost"][1] < 0.6 * res["unit"][1]                         # far fewer instructions on the MCU
    assert res["cost"][2] >= res["unit"][2] - 0.1


def test_search_space_offers_stride_with_integer_kernels_and_cost_pruning():
    from sai_automl import registry
    sp = next(c for c in registry.CANDIDATES if c.id == "minirocket").space
    ps = {p.name: p for p in sp.params}
    assert ps["stride"].choices == [1, 2] and ps["stride"].when == {"arith": ["int"]}
    assert "cost" in ps["prune"].choices


# ---- the cost model and the flash a firmware links ------------------------------------------------------------------
def test_stream_cost_replays_the_c_loop():
    from sai_automl.adapters.rocket import stream_evaluations
    p = {"units": [{"dilation": 2, "pad": 0, "taps": [0, 1, 2], "channels": [0], "biases": [1, 2]},
                   {"dilation": 2, "pad": 8, "taps": [0, 1, 3], "channels": [0], "biases": [5]},
                   {"dilation": 1, "pad": 0, "taps": [0, 1, 4], "channels": [0, 1], "biases": [0]}],
         "n_features": 4}
    ev = stream_evaluations(p, 40)
    # group (2, [0]): unpadded outputs at last taps 16..39, padded at 8..47 (the last 8 at the window end)
    assert ev["groups"] == [(40, 1), (32, 2)] and ev["units"] == [(24, 2, True), (40, 1, True), (32, 1, True)]
    ev2 = stream_evaluations({**p, "stride": 2}, 40)
    assert ev2["units"] == [(12, 2, True), (20, 1, True), (16, 1, True)] and ev2["groups"][0][0] == 20


def test_flash_estimate_counts_the_linked_code_of_the_chosen_front_end():
    from backend import config, features
    if not config.SAI_MD6605_GCC or not Path(config.SAI_MD6605_GCC).exists():
        pytest.skip("no MCU compiler configured")
    whole, _ = features.code_bytes()
    stream, how = features.code_bytes(features.KIND_FUNCTIONS["minirocket_stream"])
    assert stream and whole and stream < whole / 2 and "gc-sections" in how
    from sai_automl.adapters.rocket import minirocket_fit
    X = np.random.default_rng(0).normal(size=(2, 3, 128)).astype(np.float32)
    fe = {"type": "minirocket", "raw_length": 128, "channels": 3, "params": minirocket_fit(X, 168, 0, "int", "unit", 4),
          "input": "int16", "input_scale": 0.001, "norm": {"mean": [0] * 3, "std": [1] * 3}}
    r = features.resources(fe, 3)
    assert r["code_bytes"] == stream and r["flash_bytes"] == r["table_bytes"] + stream
