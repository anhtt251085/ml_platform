# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Regression tests for the AutoML findings of the 2026-12-01 review (H8-H10, M14-M20, lows, improvements)."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "automl"))
sys.path.insert(0, str(ROOT / "tests"))
os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))

from sai_automl import AutoML, bench, cexport, online, preprocess  # noqa: E402
from sai_automl import config as C  # noqa: E402
from sai_automl.study import Study, StudyError  # noqa: E402

pytest.importorskip("sklearn")
CC = shutil.which("cc") or shutil.which("gcc") or shutil.which("clang")


def _tab(n=240, seed=0):
    rng = np.random.default_rng(seed)
    a, b, c = rng.normal(size=(3, n))
    y = np.where(a + 0.5 * b > 0, "hi", "lo")
    return {"a": a, "b": b, "c": c, "g": np.array([f"g{i % 24}" for i in range(n)], dtype=object), "y": y}


def _tab_study(tmp_path, name="tab", **kw):
    cfg = {"schema_version": 1, "study": name, "task": "tabular_classification",
           "data": {"handle": True, "target": "y", "entity": "g", "features": ["a", "b", "c"]},
           "protocol": {"inner_folds": 3, "seeds": [3]}, "models": ["linear", "dummy"],
           "search": {"preset": "smoke", "max_trials": 3, "sampler": "defaults"},
           "execution": {"backend": "inline"}, "quantization": {"mode": "none"}, "selection": {"shortlist": 1}}
    for k, v in kw.items():
        cfg[k] = {**cfg[k], **v} if isinstance(v, dict) and isinstance(cfg.get(k), dict) else v
    return Study.create(C.validate(cfg), tmp_path, handle={"columns": _tab(), "name": "cols"})


# ---- H8: the int16 scale is fitted, frozen and reused --------------------------------------------------------------
def test_int16_scale_is_fold_fitted_and_frozen_for_test_and_predict(tmp_path, monkeypatch):
    from sai_automl import study_release
    seen = []
    orig = preprocess.input_scale

    def spy(cfg, ds, rows=None):
        seen.append(None if rows is None else len(rows))
        return orig(cfg, ds, rows)
    monkeypatch.setattr(preprocess, "input_scale", spy)
    h = bench.synthetic("sequence_classification", 0, 120)
    h["X"][:, 0, :] *= np.linspace(0.2, 3.0, len(h["X"]))[:, None]           # very different peaks per window
    aml = AutoML("sequence_classification", study="i16", root=str(tmp_path), models=["minirocket"],
                 search={"max_trials": 1, "sampler": "defaults", "front_end": {"input_format": ["int16"]}},
                 execution={"backend": "inline"}, quantization={"mode": "none"}, protocol={"seeds": [1]})
    aml.fit(h["X"], h["y"], classes=h["classes"], groups=h["groups"])
    st = aml.study
    from sai_automl.trial import load_subset
    n_dev = load_subset(st.dir / "data" / "dev.npz").n
    assert seen and all(r is not None and r < n_dev for r in seen)       # trials: the fold's training rows only
    man = st.freeze()
    dev_scale = orig(st.cfg, load_subset(st.dir / "data" / "dev.npz"))
    assert man["input_scale"] == pytest.approx(dev_scale) == man["refit"]["front_end"]["input_scale"]
    used = []
    real_build = study_release.preprocess.build

    def build_spy(ds, rows, cfg, trial_cfg=None, scale=None):
        used.append(scale)
        return real_build(ds, rows, cfg, trial_cfg, scale=scale)
    monkeypatch.setattr(study_release.preprocess, "build", build_spy)
    st.evaluate_sealed()
    assert used and all(s == pytest.approx(dev_scale) for s in used)    # sealed test: the development scale
    used.clear()
    X = h["X"][:6]
    one = st.predict(X=X[:1], proba=True)["proba"][0]
    many = st.predict(X=X, proba=True)["proba"][0]
    assert np.allclose(one, many) and all(s == pytest.approx(dev_scale) for s in used)   # batch-independent


# ---- H9: Theta forecasts from the state before the sample; the host check compares every step ---------------------
def test_theta_one_step_forecast_has_no_look_ahead():
    rng = np.random.default_rng(0)
    y = 10 + 0.3 * np.arange(60) + rng.normal(0, 1, 60)
    p = online.params_of("theta_online", {"alpha": 0.4}, None)
    k = 30
    y2 = y.copy()
    y2[k] += 50.0
    _, e1, _ = online.run([y], p, 1)
    _, e2, _ = online.run([y2], p, 1)
    f1, f2 = y - e1[0], y2 - e2[0]
    assert f1[k] == pytest.approx(f2[k])                                 # forecast of y_k never sees y_k
    assert np.allclose(f1[:k + 1], f2[:k + 1], equal_nan=True) and not np.isclose(f1[k + 1], f2[k + 1])


def _c_package(d: Path, p: dict, y: np.ndarray, H=3):
    d.mkdir(parents=True, exist_ok=True)
    for f in ("sai_forecast.h", "sai_forecast.c"):
        shutil.copy(cexport.RUNTIME / f, d / f)
    (d / "sai_forecast_model.h").write_text(cexport.model_header(p, H, None, "theta_online"))
    (d / "test_main.c").write_text(cexport.TEST)
    F, E, _ = online.run([y], p, H)
    return F[0], y - E[0]


@pytest.mark.skipif(not CC, reason="no host C compiler")
def test_host_check_compares_every_step_of_theta(tmp_path):
    rng = np.random.default_rng(1)
    y = (20 + 0.2 * np.arange(80) + 3 * np.sin(np.arange(80) / 3) + rng.normal(0, .3, 80)).astype(np.float32)
    y = y.astype(np.float64)
    p = online.params_of("theta_online", {"alpha": 0.35}, None)
    d = tmp_path / "c"
    exp, steps = _c_package(d, p, y)
    tol = 1e-4 * float(np.mean(np.abs(y)))
    (d / "test_vectors.h").write_text(cexport._vectors(y, exp, tol, -1, steps=steps))
    ok = cexport.verify(d)
    assert ok["verified"], ok
    bad = steps.copy()                                                   # a single wrong middle step is caught now
    bad[40] += 1.0
    (d / "test_vectors.h").write_text(cexport._vectors(y, exp, tol, -1, steps=bad))
    r = cexport.verify(d)
    assert not r["verified"] and "step 40" in r["reason"]


@pytest.mark.skipif(not CC, reason="no host C compiler")
def test_c_sample_counter_saturates_instead_of_reinitialising(tmp_path):
    d = tmp_path / "w"
    d.mkdir()
    for f in ("sai_forecast.h", "sai_forecast.c"):
        shutil.copy(cexport.RUNTIME / f, d / f)
    (d / "m.c").write_text(r'''
#include <stdio.h>
#include "sai_forecast.h"
int main(void) {
    sai_fc_params_t p = {SAI_FC_ETS, SAI_FC_TREND_NONE, 4, 0.5f, 0.0f, 0.1f, 1.0f, 0};
    float s[4], f;
    sai_fc_state_t st;
    sai_fc_init(&st, &p, s);
    for (int i = 0; i < 8; i++) sai_fc_update(&st, 100.0f);
    st.t = 0xFFFFFFFEu;                     /* ~49.7 days at 1 kHz later */
    for (int i = 0; i < 6; i++) sai_fc_update(&st, 100.0f);
    sai_fc_forecast(&st, 1, &f);
    printf("%u %u %.3f\n", st.t, st.ph, f);
    return 0;
}
''')
    exe = d / "m"
    subprocess.run([CC, "-O2", "-std=c11", "-I", str(d), str(d / "sai_forecast.c"), str(d / "m.c"), "-o", str(exe)],
                   check=True)
    t, ph, f = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout.split()
    assert int(t) == 0xFFFFFFFF and int(ph) == (8 + 6) % 4 and abs(float(f) - 100.0) < 1e-3


def test_theta_state_bytes_include_double_welford_sums():
    p = online.params_of("theta_online", {}, 12)
    assert online.state_bytes(p) == 72 + 4 * p["season"]


# ---- H10: infinite conformal bounds ---------------------------------------------------------------------------------
def test_infinite_bound_is_valid_c_and_marked_uncalibrated(tmp_path):
    from sai_automl import calibration as CAL
    from sai_automl import forecasting
    assert cexport._f(float("inf")) == "INFINITY" and "inff" not in cexport._f(float("inf"))
    cal = forecasting.conformal(np.abs(np.random.default_rng(0).normal(size=(3, 4))), 0.1)
    assert not cal["calibrated"] and cal["uncalibrated_horizons"] == [1, 2, 3, 4]
    p = online.params_of("ets_online", {}, None)
    hdr = cexport.model_header(p, 4, cal, "ets_online")
    assert "INFINITY" in hdr and "SAI_FORECAST_INTERVAL_CALIBRATED 0" in hdr and "#include <math.h>" in hdr
    assert not cexport.finite_interval(cal)
    if CC:
        d = tmp_path / "h"
        d.mkdir()
        shutil.copy(cexport.RUNTIME / "sai_forecast.h", d / "sai_forecast.h")
        (d / "sai_forecast_model.h").write_text(hdr)
        (d / "x.c").write_text('#include "sai_forecast_model.h"\nint main(void){return sai_forecast_half_width[0] > 0'
                               ' ? 0 : 1;}\n')
        r = subprocess.run([CC, "-std=c11", "-fsyntax-only", "-I", str(d), str(d / "x.c")], capture_output=True, text=True)
        assert r.returncode == 0, r.stderr
    ev = CAL.evaluate_intervals(np.arange(5.0), np.zeros(5), {"q": float("inf"), "alpha": 0.1, "adaptive_gamma": 0.0,
                                                               "residual_quantiles": [1.0] * 40})
    assert ev["static_coverage"] is None and ev["static_calibrated"] is False       # never reported as 1.0
    rc = CAL.regression(np.abs(np.random.default_rng(1).normal(size=6)), 0.05, 0.0)
    assert rc["calibrated"] is False and rc["dev_coverage_crossfit"] is None


# ---- M14: early stopping on an inner split of the training part -----------------------------------------------------
def test_early_stopping_split_never_uses_the_scored_fold(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    from sai_automl import trial
    from sai_automl.adapters.deep import DeepAdapter
    ex = preprocess.Examples(np.zeros((40, 1)), np.zeros(40), np.array([f"r{i}" for i in range(40)], dtype=object),
                             np.array([f"g{i % 8}" for i in range(40)], dtype=object))
    fit, es = trial.early_stopping_split(ex, 0.15, 0)
    assert not set(fit) & set(es) and len(fit) + len(es) == 40
    assert not set(ex.groups[fit]) & set(ex.groups[es])                 # whole groups held out
    tiny = preprocess.Examples(np.zeros((5, 1)), np.zeros(5), np.arange(5).astype(str).astype(object), None)
    assert trial.early_stopping_split(tiny, 0.15, 0) is None             # too small: fixed epochs
    seen = []
    orig = DeepAdapter.fit

    def spy(self, train, valid, config, budget, callbacks=None):
        seen.append((len(train[0]), None if valid is None else len(valid[0])))
        return orig(self, train, valid, config, budget, callbacks)
    monkeypatch.setattr(DeepAdapter, "fit", spy)
    h = bench.synthetic("sequence_classification", 0, 120)
    aml = AutoML("sequence_classification", study="es", root=str(tmp_path), models=["cnn1d"],
                 search={"max_trials": 1, "sampler": "defaults"}, execution={"backend": "inline"},
                 quantization={"mode": "none"}, protocol={"seeds": [1]}, selection={"shortlist": 1})
    aml.fit(h["X"], h["y"], classes=h["classes"], groups=h["groups"])
    t = next(t for t in aml.study.store.trials() if t["stage"] == "defaults")
    rows = [json.loads(x) for x in (aml.study.dir / "trials" / str(t["id"]) / "metrics.jsonl").read_text().splitlines()]
    for r, (ntr, nes) in zip(rows, seen):
        assert nes is not None and nes == r["n_early_stop"] > 0 and ntr == r["n_train"]
        assert "inner split" in r["fit"]["early_stopping"]


# ---- M15: the ensemble's leaderboard score is cross-fitted ----------------------------------------------------------
def test_cross_fitted_ensemble_score_does_not_beat_members_by_construction():
    from sai_automl import ensemble as E
    rng = np.random.default_rng(0)
    n = 400
    y = rng.normal(size=n)
    preds = {k: rng.normal(size=n) for k in range(6)}                   # pure noise members
    cells = np.array([["0", str(i % 4)] for i in range(n)], dtype=object)
    mse = lambda p, i, yy: float(np.mean((yy[i] - p) ** 2))             # noqa: E731
    better = lambda a, b: a < b                                         # noqa: E731
    sc, _ = E.cell_score(lambda p, i: mse(p, i, y), cells)
    ins = E.caruana(preds, y, sc, better, 10, 6)
    cross = E.cross_fitted(preds, y, cells, mse, better, 10, 6)
    assert cross is not None and len(cross["cells"]) == 4 and len(cross["weights"]) == 2
    assert cross["primary"] > ins["primary"]                             # in-sample optimism is removed
    assert E.cross_fitted(preds, y, np.array([["0", "0"]] * n, dtype=object), mse, better, 10, 6) is None


# ---- M16 / M17: resume keeps TPE observations and does not count the pause ------------------------------------------
def test_resume_replays_tpe_values_and_pause_is_not_budget(tmp_path):
    pytest.importorskip("optuna")
    st = _tab_study(tmp_path, "tpe", search={"sampler": "tpe", "max_trials": 4, "startup_random_trials": 1},
                    models=["linear", "dummy"])
    stop = threading.Event()
    st.run(on_trial=lambda r: stop.set() if r["stage"] == "tpe" else None, stop=stop)
    assert st.state() == "PAUSED" and st.store.get("paused_at") is not None
    tpe = [t for t in st.store.trials() if t["stage"] == "tpe" and t["status"] == "COMPLETED"]
    assert tpe
    t = tpe[0]                                                          # as if interrupted mid-trial before tell()
    st.store.update(t["id"], status="RUNNING",
                    optuna={k: v for k, v in t["optuna"].items() if k not in ("values", "state")})
    time.sleep(0.3)
    st.run()
    assert st.store.get("paused_seconds", 0) >= 0.3 and st.store.get("paused_at") is None
    o = next(x for x in st.store.trials() if x["id"] == t["id"])["optuna"]
    assert o.get("values") is not None and o["state"] == "COMPLETE"
    import optuna
    s2 = optuna.create_study(direction="maximize" if not st.lower_better else "minimize")
    st.store.update(t["id"], optuna={k: v for k, v in o.items() if k not in ("values", "state")})
    st._replay_into_optuna(s2)                                           # missing values: replayed from the result
    assert all(tr.state == optuna.trial.TrialState.COMPLETE for tr in s2.trials)


# ---- M18 ------------------------------------------------------------------------------------------------------------
def test_perturbation_seed_is_stable_across_processes():
    code = ("import sys,numpy as np;sys.path.insert(0,%r);from sai_automl import robustness as R;"
            "X=np.ones((2,1,16));print(float(dict(R.perturbations(X,['noise_snr20'],3))['noise_snr20'].sum()))"
            % str(ROOT / "automl"))
    outs = {subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True,
                           env={**os.environ, "PYTHONHASHSEED": s}).stdout for s in ("1", "2")}
    assert len(outs) == 1


# ---- M19 ------------------------------------------------------------------------------------------------------------
def test_predict_uses_the_training_feature_order(tmp_path):
    st = _tab_study(tmp_path, "pc", data={"features": None})       # features inferred from the training columns
    st.run()
    st.freeze()
    d = _tab(30, seed=5)
    base = st.predict(columns={k: d[k] for k in ("a", "b", "c", "g")}, proba=True)["proba"]
    rev = st.predict(columns={k: d[k] for k in ("c", "g", "b", "a")}, proba=True)
    assert np.allclose(base, rev["proba"]) and "notes" not in rev
    extra = st.predict(columns={"zz": np.zeros(30), **{k: d[k] for k in ("b", "a", "g", "c")}}, proba=True)
    assert np.allclose(base, extra["proba"]) and "zz" in extra["notes"][0]
    with pytest.raises(StudyError, match="missing feature"):
        st.predict(columns={k: d[k] for k in ("a", "b", "g")})


# ---- M20: Python-API candidates in local worker subprocesses -------------------------------------------------------
def test_python_registered_candidate_runs_under_the_local_backend(tmp_path):
    from sai_automl import plugins, registry
    from sai_automl.space import Space
    c = registry.Candidate(id="py_nearest_mean", family="nearest_mean", tasks=("tabular_classification",),
                           input_kind="tabular", adapter="custom", space=Space([]),
                           adapter_path="automl_plugin_example:NearestMean", license_status="test")
    plugins.register_candidate(c, replace=True)
    try:
        spec = plugins.candidate_spec(c)
        assert spec["adapter_path"] == c.adapter_path and plugins.module_root(c) == str(ROOT / "tests")
        st = _tab_study(tmp_path, "py", models=["py_nearest_mean"], execution={"backend": "local"})
        st.run()
    finally:                                   # keep the process-wide registry as the other tests expect it
        registry.CANDIDATES[:] = [x for x in registry.CANDIDATES if x.id != "py_nearest_mean"]
        plugins._PYTHON.pop("py_nearest_mean", None)
    t = next(t for t in st.store.trials() if t["candidate"] == "py_nearest_mean" and t["stage"] == "defaults")
    assert t["status"] == "COMPLETED", t["reason"]
    bad = registry.Candidate(id="py_main", family="x", tasks=("tabular_classification",), input_kind="tabular",
                             adapter="custom", space=Space([]), adapter_path="__main__:Foo")
    with pytest.raises(ValueError, match="__main__"):
        plugins.candidate_spec(bad)


# ---- lows -----------------------------------------------------------------------------------------------------------
def test_elastic_net_classifier_is_seeded():
    from sai_automl.adapters.classical import _make
    assert _make("elastic_net", True, {}, 7, 1).random_state == 7


def test_test_fraction_by_cumulative_unit_fraction():
    from sai_automl import protocol
    from sai_automl.data import Dataset
    n = 100
    ds = Dataset("tabular", "tabular_classification", ["a"], np.arange(n) % 2, {"a": np.arange(n, dtype=float)},
                 entity=np.array([f"g{i}" for i in range(n)], dtype=object), classes=["0", "1"])
    for f in (0.3, 0.4):
        sp = protocol.plan(ds, {"seeds": [0], "split": "auto", "test": "group_holdout", "test_fraction": f,
                                "inner_folds": 3})
        assert abs(len(sp.test_rows) / n - f) <= 0.02
    sp2 = protocol.plan(ds, {"seeds": [0], "split": "auto", "test": "group_holdout", "test_fraction": 0.2,
                             "inner_folds": 3})
    assert len(sp2.test_rows) == 20


# ---- improvements ---------------------------------------------------------------------------------------------------
def test_sample_weights_reach_classical_models():
    from sai_automl.adapters.classical import ClassicalAdapter
    rng = np.random.default_rng(0)
    X, y = rng.normal(size=(200, 2)), (rng.normal(size=200) > 0).astype(int)
    w = np.r_[np.ones(100), np.zeros(100)]
    a, b = ClassicalAdapter("linear", True, 2), ClassicalAdapter("linear", True, 2)
    info = a.fit((X, y), None, {}, {"sample_weight": w})
    b.fit((X[:100], y[:100]), None, {}, {})
    assert info["sample_weight"] == "used" and np.allclose(a.predict(X), b.predict(X), atol=1e-4)


def test_half_created_study_is_recovered(tmp_path):
    st = _tab_study(tmp_path, "half")
    (st.dir / ".creating").write_text("1")
    with pytest.raises(StudyError, match="interrupted"):
        Study(st.dir)
    st2 = _tab_study(tmp_path, "half")
    assert not (st2.dir / ".creating").exists() and st2.state() == "CREATED"


def test_study_lock_handles_permission_error_pid_reuse_and_guards_freeze(tmp_path, monkeypatch):
    from sai_automl import study as S
    st = _tab_study(tmp_path, "lk")
    st.run()
    lk = st.dir / "coordinator.lock"
    other = os.getppid()
    lk.write_text(json.dumps({"pid": other, "start": S._proc_start(other)}))   # a live other coordinator
    with pytest.raises(StudyError, match="another coordinator"):
        st.freeze()
    with pytest.raises(StudyError, match="another coordinator"):
        st.evaluate_sealed()
    lk.write_text(json.dumps({"pid": other, "start": "not-its-start-time"}))    # PID reused: stale
    st.freeze()
    assert not lk.exists()
    real_kill = os.kill

    def kill(pid, sig):
        if pid == 999999:
            raise PermissionError("not ours")
        return real_kill(pid, sig)
    monkeypatch.setattr(os, "kill", kill)
    lk.write_text(json.dumps({"pid": 999999, "start": None}))                   # another user's live process
    with pytest.raises(StudyError, match="another coordinator"):
        st.evaluate_sealed()
    lk.write_text("12345678")                                                   # old format, dead pid: stale
    monkeypatch.setattr(os, "kill", real_kill)
    assert st.evaluate_sealed()["primary"] is not None and not lk.exists()
