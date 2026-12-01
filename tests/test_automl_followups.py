# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Follow-ups after the research roadmap: training with field variation and a declared robust selection basis,
focusing the search on the best families after the defaults, and an AutoML ensemble built as one multi-model
package (an after-job hook; nothing waits on a worker)."""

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

from sai_automl import AutoML, bench, robustness  # noqa: E402

pytest.importorskip("sklearn")
pytest.importorskip("torch")


def flip_sign(X, rng):                 # a perturbation importable by trial workers ("module:function")
    return -X


def test_augment_adds_perturbed_copies_with_repeated_labels():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20, 2, 32))
    Xa, idx = robustness.augment(X, ["noise_snr20", "gain_drift", "dead_channel", "speed_5pct"], rng, copies=2)
    assert Xa.shape == (40, 2, 32) and len(idx) == 40 and set(idx) == set(range(20))
    assert not np.allclose(Xa[:20], X[idx[:20]])
    T = rng.normal(size=(30, 4))
    Ta, _ = robustness.augment(T, ["dead_channel"], rng)                     # tabular: a feature goes missing
    assert np.isnan(Ta).any(axis=1).all()


def test_robustness_extra_resolves_import_paths():
    cfg = {"robustness": {"extra": {"flip_sign": "tests.test_automl_followups:flip_sign", "nope": "no.such:thing"}}}
    bad = robustness.resolve(cfg)
    assert "flip_sign" in robustness.registered() and len(bad) == 1 and bad[0].startswith("nope")
    assert "flip_sign" in robustness.names_for(cfg)


def test_training_with_field_variation_and_robust_selection(tmp_path):
    h = bench.synthetic("sequence_classification", 0, 400)
    aml = AutoML("sequence_classification", study="rob", root=str(tmp_path), models=["cnn1d"],
                 search={"max_trials": 2, "sampler": "random", "startup_random_trials": 2},
                 augment={"enabled": True, "copies": 1},
                 robustness={"select_on": "mean_perturbed", "extra": {"flip_sign": "tests.test_automl_followups:flip_sign"}},
                 execution={"backend": "inline"}, quantization={"mode": "none"}, selection={"shortlist": 1})
    aml.fit(h["X"], h["y"], classes=h["classes"], groups=h["groups"])
    tr = [t for t in aml.study.store.trials() if t["status"] == "COMPLETED"]
    assert tr and all(t["result"]["augmented"] for t in tr)
    assert all(t["result"]["metric_basis"].startswith("robust") and t["result"]["primary_robust"] is not None for t in tr)
    m = [json.loads(line) for line in (aml.study.dir / "trials" / str(tr[0]["id"]) / "metrics.jsonl").read_text().splitlines()]
    folds = json.loads((aml.study.dir / "data" / "folds.json").read_text())
    # training part (minus its inner early-stopping split, M14) doubled, validation not
    assert m[0]["n_train"] == 2 * (len(folds[0][0]) - m[0]["n_early_stop"]) and m[0]["n_early_stop"] > 0
    lb = aml.leaderboard()
    assert lb[0]["metric_basis"].startswith("robust") and lb[0]["augmented"]
    man = aml.freeze()
    assert man["refit"]["fit_on"] == "all development rows"
    res = aml.evaluate()
    assert "flip_sign" in res["robustness"]["perturbed"]


def test_search_focuses_on_the_best_families(tmp_path):
    X, y = np.random.default_rng(1).normal(size=(240, 5)), None
    y = (X[:, 0] + X[:, 1] ** 2 > 1).astype(int)
    aml = AutoML("tabular_classification", study="foc", root=str(tmp_path),
                 models=["dummy", "linear", "elastic_net", "random_forest", "extra_trees", "mlp"],
                 search={"max_trials": 14, "sampler": "random", "startup_random_trials": 14, "focus": 2},
                 execution={"backend": "inline"}, quantization={"mode": "none"})
    aml.fit(X, y, groups=np.arange(240) % 24)
    foc = aml.study.store.get("focus")
    assert len(foc) == 2 and "dummy" not in foc
    d = {t["candidate"]: t["result"]["primary"] for t in aml.study.store.trials() if t["stage"] == "defaults"}
    assert sorted(d[c] for c in foc) == sorted(d[c] for c in d if c != "dummy")[-2:]       # the two best defaults
    assert {t["candidate"] for t in aml.study.store.trials() if t["stage"] == "random"} <= set(foc)
    assert any("search focused on" in n for n in aml.study.status()["notes"])


def test_boosting_spaces_reach_the_libraries():
    pytest.importorskip("lightgbm")
    from sai_automl.adapters.classical import ClassicalAdapter
    X, y = np.random.default_rng(0).normal(size=(80, 4)), np.arange(80) % 2
    ad = ClassicalAdapter("lightgbm", True, 2)
    ad.fit((X, y), None, {"n_estimators": 20, "min_child_samples": 5, "subsample": 0.7, "colsample_bytree": 0.6,
                          "reg_lambda": 1.0}, {}, None)
    p = ad.model.get_params()
    assert p["min_child_samples"] == 5 and p["subsample"] == 0.7 and p["subsample_freq"] == 1


def test_ensemble_package_hook_starts_the_multimodel_build_when_members_finish(monkeypatch):
    from backend import automl_bridge, pipeline
    status = {"job_a": "running", "job_b": "running"}
    created = []
    monkeypatch.setattr(pipeline, "get", lambda j: {"status": status[j]} if j in status else None)
    monkeypatch.setattr(pipeline, "create", lambda kind, params, **kw: created.append((kind, params)) or {"id": "job_mm"})
    rec = automl_bridge.package_record("job_study", ["job_a", "job_b"], "md6605", "pkg", "org", "user")
    status["job_a"] = "succeeded"
    automl_bridge.package_hook("job_a", "train", "succeeded")
    assert not created and automl_bridge.packages("job_study")[-1]["status"] == "waiting"
    automl_bridge.package_hook("job_x", "train", "succeeded")                 # not a member: ignored
    status["job_b"] = "succeeded"
    automl_bridge.package_hook("job_b", "train", "succeeded")
    assert created == [("multimodel", {"name": "pkg", "job_ids": ["job_a", "job_b"], "target": "md6605", "budgets": {}})]
    got = next(p for p in automl_bridge.packages("job_study") if p["id"] == rec["id"])
    assert got["status"] == "building" and got["multimodel_job"] == "job_mm"
    rec2 = automl_bridge.package_record("job_study2", ["job_c", "job_d"], "md6605", "pkg2", "org", "user")
    status.update(job_c="failed", job_d="succeeded")
    automl_bridge.package_hook("job_c", "train", "failed")
    got2 = next(p for p in automl_bridge.packages("job_study2") if p["id"] == rec2["id"])
    assert got2["status"] == "failed" and "job_c=failed" in got2["error"] and len(created) == 1
