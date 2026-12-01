# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Round 16: structure search over your architectures (depth, kernel sizes, dilation next to width), the INT8 twin
for recurrent / attention specs, library autoencoders as anomaly candidates."""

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

pytest.importorskip("torch")
pytest.importorskip("sklearn")

CNN = [{"op": "conv", "out": 16, "k": 5}, {"op": "maxpool", "k": 2}, {"op": "conv", "out": 24, "k": 3},
       {"op": "maxpool", "k": 2}, {"op": "conv", "out": 32, "k": 3}, {"op": "gap"}, {"op": "fc", "out": 16}]


# ---- structure search ------------------------------------------------------------------------------------------------
def test_restructure_depth_kernel_dilation():
    from backend import automl_spec as A
    ops = lambda ls: [x["op"] for x in ls]           # noqa: E731
    half = A.restructure(CNN, depth=0.5)
    assert ops(half) == ["conv", "maxpool", "conv", "gap", "fc"]      # 2 of 3 feature layers, then the tail
    deeper = A.restructure(CNN, depth=1.5)
    assert ops(deeper).count("conv") == 5 and deeper[5]["out"] == 32 and deeper[5].get("stride", 1) == 1
    k = A.restructure(CNN, kernel=2, dilation=2)
    assert [x["k"] for x in k if x["op"] == "conv"] == [7, 5, 5] and all(x["dilation"] == 2 for x in k
                                                                          if x["op"] == "conv")
    rnn = [{"op": "lstm", "units": 16, "sequences": True}, {"op": "lstm", "units": 16, "sequences": False}]
    assert A.restructure(rnn, depth=0.5) == [{"op": "lstm", "units": 16, "sequences": False}]
    r2 = A.restructure(rnn, depth=1.5)
    assert len(r2) == 3 and [x["sequences"] for x in r2] == [True, True, False]
    assert A.restructure(CNN) == CNN


def test_every_library_variant_builds_with_sai_operators():
    from backend import archlib
    from backend import automl_spec as A
    n = 0
    for a in archlib.BUILTIN:
        if "anomaly" in a["tasks"]:
            continue
        ispec = ({"kind": "image", "channels": 1, "height": 49, "width": 10} if "timeseries" not in a["inputs"]
                 else {"kind": "sequence", "channels": 3, "window": 256})
        for d in A.DEPTHS:
            for k in A.KERNEL_DELTAS:
                for dl in A.DILATIONS:
                    A.spec_for(a["layers"], ispec, 4, 1.0, {"depth": d, "kernel": k, "dilation": dl})
                    n += 1
    assert n > 500


def test_structure_parameters_are_searched_unless_turned_off():
    from backend import automl_spec as A
    src = [{"name": "cnn", "layers": CNN, "source": "custom", "key": "c"}]
    ispec = {"kind": "sequence", "channels": 3, "window": 128}
    m, _ = A.models_for(src, "sequence_classification", ispec, 4)
    names = {p["name"] for p in m[0]["space"]}
    assert {"width", "depth", "kernel", "dilation"} <= names
    m2, _ = A.models_for(src, "sequence_classification", ispec, 4, structure=False)
    assert not {"depth", "kernel", "dilation"} & {p["name"] for p in m2[0]["space"]}
    rnn = [{"name": "rnn", "layers": [{"op": "gru", "units": 16}], "source": "custom", "key": "r"}]
    m3, _ = A.models_for(rnn, "sequence_classification", ispec, 4)
    assert {p["name"] for p in m3[0]["space"]} >= {"depth"} and "kernel" not in {p["name"] for p in m3[0]["space"]}


def test_evolution_explores_structures_of_a_custom_architecture(tmp_path):
    from backend import automl_spec as A
    from sai_automl import AutoML
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 90)
    X = rng.normal(0, 0.4, (90, 2, 64)).astype(np.float32)
    X[:, 0] += np.sin(2 * np.pi * np.arange(64)[None] / (6 + 5 * y[:, None]))
    models, _ = A.models_for([{"name": "cnn", "layers": CNN, "source": "custom", "key": "evo"}],
                             "sequence_classification", {"kind": "sequence", "channels": 2, "window": 64}, 3)
    aml = AutoML("sequence_classification", study="evo", root=str(tmp_path), models=models,
                 search={"max_trials": 8, "sampler": "evolution"}, execution={"backend": "inline"},
                 quantization={"mode": "none"}, protocol={"split": "stratified_kfold", "inner_folds": 2})
    aml.fit(X=X, y=y)
    trials = [t for t in aml.study.store.trials() if t["status"] == "COMPLETED" and A.is_spec(t["candidate"])]
    structures = {(t["config"].get("depth"), t["config"].get("kernel"), t["config"].get("dilation"),
                   t["config"].get("width")) for t in trials}
    assert len(structures) >= 3                                        # different variants were trained
