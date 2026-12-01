# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""AutoML roadmap "Next" (docs/AUTOML_RESEARCH.md) and the universal engine: the estimator API on plain arrays,
custom models from a study config, the host profiler, forecasting, foundation-model gating, X1 distillation,
X2 resource-aware ensembles, X3 freeze-thaw, X6 warm start and X7 benchmark suites. No SAI compiler needed."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "automl"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from sai_automl import AutoML, bench, ensemble, freeze_thaw, portfolio, registry  # noqa: E402
from sai_automl.study import InlineExecutor, Study, open_study  # noqa: E402

pytest.importorskip("sklearn")
pytest.importorskip("torch")
from test_automl_now import _rul_csv, _seq_cfg  # noqa: E402


def _tab(n=240, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int) + (X[:, 2] > 1).astype(int)
    return X, y


# ---- universal API ---------------------------------------------------------------------------------------------------
def test_estimator_api_on_arrays_with_custom_model_and_predict(tmp_path):
    X, y = _tab()
    aml = AutoML("tabular_classification", study="api1", root=str(tmp_path),
                 models=["linear", {"id": "nearest_mean", "adapter": "automl_plugin_example:NearestMean",
                                    "tasks": ["tabular_classification"],
                                    "space": [{"name": "scale", "kind": "float", "low": 0.1, "high": 3.0, "default": 1.0}]}],
                 search={"max_trials": 4, "sampler": "random", "startup_random_trials": 4},
                 execution={"backend": "inline"}, quantization={"mode": "none"})
    aml.fit(X, y, classes=["a", "b", "c"], groups=np.arange(len(y)) % 20)
    lb = aml.leaderboard()
    assert {r["candidate"] for r in lb} >= {"nearest_mean"}
    assert any(t["candidate"] == "nearest_mean" and t["status"] == "COMPLETED" for t in aml.study.store.trials())
    aml.freeze()
    test = aml.evaluate()
    assert 0 <= test["primary"] <= 1
    out = aml.predict(X[:5], proba=True)
    assert len(out["label"]) == 5 and set(out["label"]) <= {"a", "b", "c"} and np.allclose(np.sum(out["proba"], 1), 1)


def test_custom_model_must_implement_the_adapter_protocol():
    from sai_automl import plugins
    c = plugins.candidate_from_config({"id": "bad", "adapter": "json:JSONDecoder", "tasks": ["tabular_regression"]})
    with pytest.raises(TypeError, match="ModelAdapter"):
        plugins.make_custom(c, task="tabular_regression", n_classes=0, classification=False, causal=True)
    with pytest.raises(ValueError, match="package.module:Class"):
        plugins.candidate_from_config({"id": "x", "adapter": "nocolon", "tasks": ["tabular_regression"]})


def test_host_profiler_measures_deep_models_and_reports_unsupported_otherwise():
    from sai_automl import profiler
    h = profiler.get("host")
    r = h.evaluate("cnn1d", {"width": 8, "layers": 1}, {"channels": 2, "window": 16, "n_out": 3}, ["host"])["host"]
    assert r["params"] > 0 and r["latency_ms"] > 0 and r["evidence"]["latency_ms"] == "host_measurement"
    assert h.evaluate("linear", {}, {}, ["host"])["host"]["status"] == "unsupported"
    assert h.combine([r, r])["params"] == 2 * r["params"]


def test_foundation_models_are_gated_not_silently_used():
    tab = registry.get("tabpfn")
    assert tab.foundation and "tabpfn" not in [c.id for c in registry.CANDIDATES if not c.foundation and c.id == "tabpfn"]
    import os
    if not os.environ.get("TABPFN_TOKEN"):
        assert tab.available() and ("licence" in tab.available() or "install" in tab.available())


# ---- forecasting (X5) ------------------------------------------------------------------------------------------------
def test_forecasting_backtest_sealed_test_and_predict(tmp_path):
    pytest.importorskip("statsmodels")
    rng = np.random.default_rng(0)
    cols = {"store": [], "t": [], "sales": []}
    for s in range(4):
        for t in range(160):
            cols["store"].append(f"s{s}"); cols["t"].append(t)
            cols["sales"].append(10 + s + 3 * np.sin(2 * np.pi * t / 12) + rng.normal(0, .3))
    aml = AutoML("forecasting", study="fc1", root=str(tmp_path), models=["naive", "seasonal_naive", "linear_direct"],
                 forecast={"horizon": 6, "context": 24, "season": 12},
                 search={"max_trials": 4, "sampler": "random", "startup_random_trials": 4},
                 execution={"backend": "inline"}, quantization={"mode": "none"})
    aml.fit(data=cols, target="sales", entity="store", time="t")
    best = {t["candidate"]: t["result"]["primary"] for t in aml.study.store.trials()
            if t["stage"] == "defaults" and t["status"] == "COMPLETED"}
    assert best["seasonal_naive"] < best["naive"]            # MASE: the season is real
    aml.freeze()
    t = aml.evaluate()
    assert t["primary"] is not None and t["metrics"]["coverage"] is not None
    p = aml.predict(data=cols)
    assert len(p["series"]) == 4 and len(p["point"][0]) == 6


# ---- X3 freeze-thaw, X1 distillation, X2 ensembles ---------------------------------------------------------------
def test_freeze_thaw_extrapolation_and_promotion():
    fast = [1.0, 0.6, 0.45, 0.4]
    slow = [1.0, 0.9, 0.85, 0.82]
    assert freeze_thaw.extrapolate(fast, 30) < freeze_thaw.extrapolate(slow, 30)
    assert freeze_thaw.promote([(1, slow), (2, fast), (3, slow)], set(), 3, 30) == [2]
    assert freeze_thaw.promote([(1, slow)], set(), 3, 30, force_min=1) == [1]
    assert freeze_thaw.promote([(1, slow), (2, fast)], {2}, 2, 30) == []


def test_caruana_respects_combined_resource_constraints():
    y = np.array([0.0, 1, 2, 3])
    preds = {"a": y + 1, "b": y - 1, "c": y + 0.9}
    rmse = lambda p: float(np.sqrt(np.mean((p - y) ** 2)))           # noqa: E731
    lower = lambda a, b: a < b                                      # noqa: E731
    out = ensemble.caruana(preds, y, rmse, lower, 10, 3)
    assert out["primary"] < 0.2 and set(out["weights"]) >= {"a", "b"} or set(out["weights"]) >= {"b", "c"}
    only_one = ensemble.caruana(preds, y, rmse, lower, 10, 3, feasible=lambda ms: len(ms) == 1)
    assert len(only_one["weights"]) == 1
    rep = {"t": {"ram_bytes": 10, "flash_bytes": 5, "latency_ms": 1.0, "params": 3}}
    assert ensemble.combine([rep, rep])["t"]["ram_bytes"] == 20
    assert ensemble.combine([rep, {"t": {"ram_bytes": None}}])["t"]["ram_bytes"] is None


def test_freeze_thaw_distillation_and_ensemble_end_to_end(tmp_path):
    p = _rul_csv(tmp_path / "rul.csv")
    cfg = _seq_cfg(p, "nx", models=["cnn1d", "gru", "linear"],
                   search={"max_trials": 8, "startup_random_trials": 8, "scheduler": "freeze_thaw",
                           "freeze_thaw": {"probe_epochs": 3, "eta": 2}},
                   selection={"shortlist": 3, "ensemble": True, "distill": True})
    st = Study.create(cfg, tmp_path)
    st.run(InlineExecutor())
    tr = st.store.trials()
    probes = [t for t in tr if (t["result"] or {}).get("probe")]
    thaws = [t for t in tr if t["stage"] == "thaw"]
    assert probes and all(t["fidelity"] < 1 and t["result"]["folds"] == 1 for t in probes)
    assert thaws and all(t["status"] == "COMPLETED" and t["result"]["folds"] == 3 for t in thaws)
    # a thaw resumes its probe: the first fold's curve continues the probe's curve
    src = st.store.get("thaw_src")
    probe = next(t for t in tr if t["id"] == src[str(thaws[0]["id"])])
    assert thaws[0]["result"]["curve"][:len(probe["result"]["curve"])] == probe["result"]["curve"]
    # probes never reach the shortlist
    assert not any(t["stage"] == "shortlist" and t["config"] == probe["config"] and t["candidate"] == probe["candidate"]
                   and probe["id"] not in src.values() for t in tr)
    lb = st.leaderboard()
    dist = [r for r in lb if r["stage"] == "distill"]
    assert dist and all(r["teacher"]["trial"] != r["trial"] for r in dist)
    ens = [r for r in lb if r["candidate"] == "ensemble"]
    if not ens:                                    # greedy selection may keep one model; then it says so
        assert any("ensemble" in n for n in st.status()["notes"])
        return
    best_single = min(r["primary"] for r in lb if r["candidate"] != "ensemble")
    # the in-sample greedy score beats the best member by construction; the leaderboard value is cross-fitted (M15)
    ens_res = next(t for t in st.store.trials() if t["stage"] == "ensemble")["result"]
    assert ens_res["primary_in_sample"] <= best_single + 1e-9 and len(ens[0]["members"]) >= 2
    assert ens_res["metric_basis"].startswith("cross-fitted") and np.isfinite(ens[0]["primary"])
    # the greedy start (one model) is scored exactly like that model's leaderboard row (mean over seed x fold)
    h0 = next(t for t in st.store.trials() if t["stage"] == "ensemble")["result"]["history"][0]
    assert abs(h0["primary"] - next(r["primary"] for r in lb if r["trial"] == h0["add"])) < 1e-6
    man = st.freeze(ens[0]["trial"])
    assert man["ensemble"]["members"] and man["calibration"]["method"] == "split_conformal"
    res = st.evaluate_sealed()
    assert res["candidate"] == "ensemble" and np.isfinite(res["primary"])
    assert st.export("native")["format"] == "native"
    with pytest.raises(Exception, match="natively"):
        st.export("onnx")


def test_distilled_student_is_refit_with_its_teacher(tmp_path):
    X, y = _tab(300, 1)
    aml = AutoML("tabular_regression", study="kd", root=str(tmp_path), models=["linear", "random_forest"],
                 search={"max_trials": 3, "sampler": "random", "startup_random_trials": 3},
                 selection={"shortlist": 2, "distill": {"alpha": 0.5, "students": "all"}},
                 execution={"backend": "inline"}, quantization={"mode": "none"})
    aml.fit(X, X[:, 0] ** 2 + y)
    rows = [r for r in aml.leaderboard() if r["stage"] == "distill"]
    assert rows
    man = aml.freeze(rows[0]["trial"])
    assert man["distilled_from"]["trial"] != man["trial"]
    assert man["refit"]["distillation"]["alpha"] == 0.5
    assert np.isfinite(aml.evaluate()["primary"])


def test_ensemble_and_distill_rejected_for_unsupported_tasks():
    from sai_automl import config as C
    with pytest.raises(C.ConfigError, match="ensemble"):
        C.validate({"schema_version": 1, "study": "x", "task": "anomaly_detection",
                    "data": {"handle": True}, "selection": {"ensemble": True}})
    with pytest.raises(C.ConfigError, match="freeze_thaw"):
        C.validate({"schema_version": 1, "study": "x", "task": "tabular_regression", "data": {"handle": True},
                    "search": {"scheduler": "freeze_thaw", "freeze_thaw": {"probe_epochs": 1}}})


# ---- X6 warm start ---------------------------------------------------------------------------------------------------
def test_warm_start_tries_past_winners_first_and_stores_no_data(tmp_path):
    p = _rul_csv(tmp_path / "rul.csv")
    a = Study.create(_seq_cfg(p, "ws_a", models=["cnn1d", "linear"],
                              search={"max_trials": 4, "startup_random_trials": 4}), tmp_path)
    a.run(InlineExecutor())
    pf = json.loads((tmp_path / "portfolio.json").read_text())
    assert pf[0]["study"] == "ws_a" and pf[0]["meta"]["task"] == "sequence_regression"
    text = (tmp_path / "portfolio.json").read_text()
    assert "s1" not in text and "rul" not in text and "engine" not in text      # no column names, no data
    b = Study.create(_seq_cfg(p, "ws_b", models=["cnn1d", "linear"],
                              search={"max_trials": 4, "startup_random_trials": 4, "warm_start": 2}), tmp_path)
    b.run(InlineExecutor())
    ws = [t for t in b.store.trials() if t["stage"] == "warmstart"]
    best_a = {(c["candidate"], json.dumps(c["config"], sort_keys=True)) for c in pf[0]["configs"]}
    assert ws and all((t["candidate"], json.dumps(t["config"], sort_keys=True)) in best_a or t["candidate"] == "cnn1d"
                      for t in ws)
    keys = [(t["candidate"], json.dumps(t["config"], sort_keys=True)) for t in b.store.trials()
            if t["stage"] in ("defaults", "warmstart", "random")]
    assert len(keys) == len(set(keys))                     # a past winner equal to a default is not re-run
    assert portfolio.suggest(tmp_path / "portfolio.json", {**pf[0]["meta"], "task": "tabular_regression"}, 3) == []


def test_random_search_never_repeats_a_configuration(tmp_path):
    p = _rul_csv(tmp_path / "rul.csv")
    st = Study.create(_seq_cfg(p, "dup", models=["linear"], search={"max_trials": 6, "startup_random_trials": 6}),
                      tmp_path)
    st.run(InlineExecutor())
    keys = [(t["candidate"], json.dumps(t["config"], sort_keys=True)) for t in st.store.trials()
            if t["stage"] in ("defaults", "random")]
    assert len(keys) == len(set(keys))


# ---- X7 benchmark suites ---------------------------------------------------------------------------------------------
def test_benchmark_suite_reports_every_system_on_the_same_split(tmp_path):
    suite = {"name": "t", "budget_seconds": 8, "repeats": [0], "preset": "smoke",
             "systems": ["sai_automl", "autogluon"],
             "datasets": [{"name": "reg", "builtin": "tabular_regression", "models": ["linear"], "max_trials": 2}]}
    res = bench.run(suite, tmp_path / "b")
    rows = {r["system"]: r for r in res["rows"]}
    assert rows["sai_automl"]["status"] == "ok" and np.isfinite(rows["sai_automl"]["primary"])
    ag = rows["autogluon"]["status"]
    assert ag == "ok" or ag.startswith("blocked")
    assert (tmp_path / "b" / "results.md").read_text().startswith("# Benchmark")
    st = open_study(tmp_path / "b" / "studies", "reg_r0")
    assert st.status()["test_opened"]
    with pytest.raises(ValueError, match="unknown systems"):
        y = tmp_path / "s.yaml"
        y.write_text("systems: [sklearn_magic]\ndatasets: []\n")
        bench.load_suite(str(y))
