# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Distillation carried into platform projects (teacher refitted on the project's training split only), public
benchmark datasets with official splits (UCR / UEA .ts, OpenML ARFF), and 2-D inputs (frames / spectrograms) in
AutoML."""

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

from sai_automl import AutoML, public  # noqa: E402

pytest.importorskip("sklearn")
torch = pytest.importorskip("torch")


# ---- distillation into projects ----------------------------------------------------------------------------------
def test_platform_trainer_learns_from_teacher_soft_labels():
    from backend import trainer
    rng = np.random.default_rng(0)
    N = 240
    X = rng.normal(size=(N, 1, 1, 32)).astype(np.float32)
    X[:, 0, 0, :] += np.where(rng.random(N) > 0.5, 1.0, -1.0)[:, None]
    y = (X[:, 0, 0, :].mean(1) > 0).astype(np.int64)                  # learnable by conv + global pooling
    idx = {"train": np.arange(0, 160), "val": np.arange(160, 200), "test": np.arange(200, 240)}
    spec = trainer.build_spec([{"op": "conv", "out": 8, "k": 3, "relu": True}, {"op": "gap"}], X, "classification", 2)
    flipped = np.eye(2)[1 - y]                         # a teacher that says the opposite of every label
    net, _ = trainer.train(spec, X, y, idx, "classification", epochs=15, cfg={"extend_small_data": False, "seed": 0},
                           kd={"soft": flipped, "alpha": 1.0, "T": 1.0})
    with torch.no_grad():
        agree_teacher = float((net(torch.from_numpy(X[idx["train"]])).argmax(1).numpy() == 1 - y[idx["train"]]).mean())
    assert agree_teacher > 0.8                         # alpha 1: the student follows the teacher, not the labels
    net2, _ = trainer.train(spec, X, y, idx, "classification", epochs=15, cfg={"extend_small_data": False, "seed": 0})
    with torch.no_grad():
        agree_labels = float((net2(torch.from_numpy(X[idx["train"]])).argmax(1).numpy() == y[idx["train"]]).mean())
    assert agree_labels > 0.8


def test_teacher_is_fitted_on_the_training_split_only(monkeypatch):
    from backend import automl_bridge
    from sai_automl.adapters.classical import ClassicalAdapter
    seen = {}
    orig = ClassicalAdapter.fit

    def spy(self, train, valid, config, budget, callbacks=None):
        seen["n"] = len(train[0])
        return orig(self, train, valid, config, budget, callbacks)
    monkeypatch.setattr(ClassicalAdapter, "fit", spy)
    rng = np.random.default_rng(1)
    X = rng.normal(size=(90, 2, 1, 32)).astype(np.float32)
    y = np.arange(90) % 3
    kd = automl_bridge.fit_teacher({"candidate": "random_forest", "config": {"n_estimators": 20, "window": 32},
                                    "alpha": 0.4, "temperature": 3.0}, X, y, np.arange(50), ["a", "b", "c"],
                                   "classification")
    assert seen["n"] == 50 and kd["soft"].shape == (90, 3) and np.allclose(kd["soft"].sum(1), 1)
    assert kd["alpha"] == 0.4 and kd["T"] == 3.0
    kr = automl_bridge.fit_teacher({"candidate": "ridge" if False else "linear", "config": {}}, X, rng.normal(size=90),
                                   np.arange(50), [], "regression")
    assert kr["target"].shape == (90,)


# ---- public benchmark datasets -------------------------------------------------------------------------------------
TS = """# comment
@problemName Toy
@univariate false
@equalLength true
@classLabel true a b
@data
1,2,3:4,5,6:a
7,8,9:1,1,1:b
"""

ARFF = """% comment
@RELATION toy
@ATTRIBUTE 'age' NUMERIC
@ATTRIBUTE colour {red,'dark blue'}
@ATTRIBUTE class {good,bad}
@DATA
31,red,good
?,'dark blue',bad
"""


def test_ts_and_arff_parsers():
    X, labels = public.parse_ts(TS)
    assert X.shape == (2, 2, 3) and labels == ["a", "b"] and X[0, 1, 2] == 6
    with pytest.raises(ValueError, match="unequal"):
        public.parse_ts("@equalLength false\n@data\n1:a\n")
    attrs, cols = public.parse_arff(ARFF)
    assert [a for a, _ in attrs] == ["age", "colour", "class"] and np.isnan(cols["age"][1])
    assert cols["colour"] == ["red", "dark blue"] and cols["class"] == ["good", "bad"]


def test_official_ucr_split_becomes_the_sealed_test(tmp_path, monkeypatch):
    monkeypatch.setenv("SAI_AUTOML_CACHE", str(tmp_path / "cache"))
    try:
        p = public.ucr("GunPoint")
    except Exception as e:                          # noqa: BLE001 - offline CI
        pytest.skip(f"UCR archive not reachable: {e}")
    assert p["handle"]["X"].shape == (200, 1, 150) and p["source"]["split"] == "official TRAIN 50 / TEST 150"
    from sai_automl import bench
    suite = {"name": "t", "budget_seconds": 6, "repeats": [0], "preset": "smoke", "systems": ["sai_automl"],
             "datasets": [{"name": "GunPoint", "ucr": "GunPoint", "models": ["cnn1d"], "max_trials": 1}]}
    res = bench.run(suite, tmp_path / "b")
    row = res["rows"][0]
    assert row["status"] == "ok" and row["n_test"] == 150 and row["source"]["sha256"]
    sp = json.loads((tmp_path / "b" / "studies" / "GunPoint_r0" / "splits.json").read_text())
    assert sp["test_scheme"] == "manifest" and sp["n_test"] == 150


def test_unavailable_public_dataset_is_reported_not_fatal(tmp_path):
    from sai_automl import bench
    suite = {"name": "t", "budget_seconds": 5, "repeats": [0], "preset": "smoke", "systems": ["sai_automl"],
             "datasets": [{"name": "nope", "ucr": "No/Such"}]}
    res = bench.run(suite, tmp_path / "b")
    assert res["rows"][0]["status"].startswith("dataset unavailable")
    assert bench.load_suite("ucr-lite")["datasets"][0]["ucr"] == "GunPoint"


# ---- 2-D inputs ----------------------------------------------------------------------------------------------------
def _frames(n=240, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, .3, (n, 1, 12, 16)).astype(np.float32)
    y = rng.integers(0, 3, n)
    for i in range(n):
        cx, cy = [3, 8, 13][y[i]], rng.integers(3, 9)
        X[i, 0, cy - 2:cy + 2, cx - 2:cx + 2] += 2.0
    return X, y


def test_image_classification_with_a_2d_cnn(tmp_path):
    X, y = _frames()
    aml = AutoML("image_classification", study="img", root=str(tmp_path), models=["cnn2d", "linear"],
                 search={"max_trials": 3, "sampler": "random", "startup_random_trials": 3},
                 deployment={"profiler": "host"}, execution={"backend": "inline"})
    aml.fit(X, y, classes=["l", "c", "r"], groups=np.arange(len(y)) % 24)
    st = aml.study
    assert st.input_spec()["height"] == 12 and st.input_spec()["width"] == 16
    cnn = [t for t in st.store.trials() if t["candidate"] == "cnn2d" and t["status"] == "COMPLETED"]
    # > 0.75 (was 0.8): early stopping now on an inner split, not on the scored fold (M14)
    assert cnn and cnn[0]["result"]["metric_basis"].startswith("int8") and cnn[0]["result"]["primary"] > 0.75
    rows = [r for r in st.leaderboard() if r["candidate"] == "cnn2d"]
    assert rows and rows[0]["resources"]["host"]["params"] > 0           # profiled at the shortlist
    aml.freeze(rows[0]["trial"])
    assert aml.evaluate()["primary"] > 0.8
    assert aml.export("onnx")["verified"]
    assert aml.predict(X[:4])["label"] == [["l", "c", "r"][v] for v in y[:4]]


def test_frames_route_to_compatible_candidates_only():
    from sai_automl import registry
    assert registry.compatible(registry.get("cnn1d"), "image_classification", "image") is not None
    assert registry.compatible(registry.get("cnn2d"), "sequence_classification", "sequence_windows") is not None
    assert registry.compatible(registry.get("reconstruction_ae"), "anomaly_detection", "image") is None   # 2-D AE
    assert registry.compatible(registry.get("cnn2d"), "image_classification", "image") is None
    assert registry.deployable(registry.get("cnn2d"), "image") and not registry.deployable(registry.get("cnn1d"), "image")


def test_cnn2d_maps_to_sai_core_2d_operators():
    from backend import archspec, automl_bridge
    spec = automl_bridge.to_spec("cnn2d", {"width": 16, "layers": 3, "kernel": 3},
                                 {"kind": "image", "channels": 1, "height": 24, "width": 32, "n_out": 3})
    assert spec["input"] == {"channels": 1, "height": 24, "width": 32}
    assert [l["op"] for l in spec["layers"]] == ["conv", "maxpool", "conv", "maxpool", "conv", "gap"]
    assert archspec.summary(spec)["spatial_axes"] == 2
    with pytest.raises(ValueError, match="unsupported"):
        automl_bridge.to_spec("random_forest", {}, {"kind": "image", "channels": 1, "height": 8, "width": 8})


def test_a_plan_that_does_not_fit_the_board_is_infeasible(tmp_path):
    from sai_automl import profiler

    class BoardProfiler:
        name = "board"

        def evaluate(self, cid, cfg, spec, targets):
            fits = int(cfg.get("width", 16)) <= 16
            return {t: {"ram_bytes": 1000, "flash_bytes": 2000, "fits_board": fits} for t in targets}
    profiler.register("board", BoardProfiler())
    X, y = _frames(160)
    aml = AutoML("image_classification", study="fit", root=str(tmp_path), models=["cnn2d"],
                 search={"max_trials": 5, "sampler": "random", "startup_random_trials": 5},
                 deployment={"profiler": "board", "targets": ["b"]}, quantization={"mode": "none"},
                 execution={"backend": "inline"})
    aml.fit(X, y, classes=["l", "c", "r"], groups=np.arange(len(y)) % 20)
    tr = aml.study.store.trials()
    skipped = [t for t in tr if t["status"] == "SKIPPED" and "does not fit the board" in (t["reason"] or "")]
    trained = [t for t in tr if t["status"] == "COMPLETED"]
    assert skipped and all(int(t["config"]["width"]) > 16 for t in skipped)          # never trained
    assert trained and all(int(t["config"]["width"]) <= 16 for t in trained)
    assert all(r["feasible"] for r in aml.leaderboard())
