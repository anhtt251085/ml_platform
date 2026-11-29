# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""AutoML roadmap "Now" (docs/AUTOML_RESEARCH.md): N1 pre-screen before training, N2 multi-objective Pareto
selection, N3 INT8-aware evaluation (PTQ / QAT), N4 ASHA, N5 front-end search with a fixed target cohort,
N6 anomaly detection with event metrics, N7 calibration and conformal intervals. No SAI compiler needed (a fake
deployment profiler stands in for it)."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "automl"))

from sai_automl import calibration as CAL  # noqa: E402
from sai_automl import config as C  # noqa: E402
from sai_automl import data as D  # noqa: E402
from sai_automl import metrics as M  # noqa: E402
from sai_automl import preprocess, profiler  # noqa: E402
from sai_automl.study import InlineExecutor, Study  # noqa: E402

pytest.importorskip("sklearn")
pytest.importorskip("torch")


class FakeProfiler:
    """RAM grows with width x layers and the window; tree / feature models are unsupported (like SAI)."""
    name = "fake"
    calls: list = []

    def evaluate(self, cid, cfg, spec, targets):
        self.calls.append((cid, json.dumps(cfg, sort_keys=True)))
        if cid not in ("cnn1d", "tcn", "gru", "lstm", "transformer_small", "reconstruction_ae"):
            return {t: {"status": "unsupported", "reason": "no lowering"} for t in targets}
        ram = int(cfg.get("width", 32)) * int(cfg.get("layers", 2)) * 100 + int(spec.get("window", 16)) * 10
        return {t: {"ram_bytes": ram, "flash_bytes": 4000 + ram, "latency_ms": ram / 1000.0,
                    "evidence": {"ram_bytes": "static_exact"}} for t in targets}


profiler.register("fake", FakeProfiler())


def _rul_csv(path: Path, engines=12, faults=False):
    rng = np.random.default_rng(1)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["engine", "cycle", "s1", "s2", "rul" if not faults else "state"])
        for e in range(engines):
            life = int(rng.integers(90, 130))
            fault_at = int(life * rng.uniform(0.5, 0.7))
            for t in range(life):
                d = (t / life) ** 2
                if faults:
                    bad = fault_at <= t < fault_at + 25
                    s1 = np.sin(t / 3) + (2.5 if bad else 0) + rng.normal(0, .1)
                    w.writerow([f"e{e}", t, f"{s1:.4f}", f"{np.cos(t / 3) + rng.normal(0, .1):.4f}", "fault" if bad else "normal"])
                else:
                    w.writerow([f"e{e}", t, f"{d + rng.normal(0, .05):.4f}", f"{2 * d + rng.normal(0, .1):.4f}", life - 1 - t])
    return path


def _seq_cfg(path, study, **kw):
    c = {"schema_version": 1, "study": study, "task": "sequence_regression",
         "data": {"path": str(path), "entity": "engine", "time": "cycle", "target": "rul", "features": ["s1", "s2"],
                  "window": 16, "hop": 8},
         "protocol": {"inner_folds": 3, "seeds": [5]}, "models": ["cnn1d"],
         "search": {"preset": "smoke", "max_trials": 5, "sampler": "random", "startup_random_trials": 5},
         "execution": {"backend": "inline"}, "selection": {"shortlist": 2},
         "quantization": {"mode": "none"}}
    for k, v in kw.items():
        c[k] = {**c.get(k, {}), **v} if isinstance(v, dict) and isinstance(c.get(k), dict) else v
    return C.validate(c)


# ---- N1 ------------------------------------------------------------------------------------------------------------
def test_n1_infeasible_configurations_are_never_trained(tmp_path):
    p = _rul_csv(tmp_path / "r.csv")
    cfg = _seq_cfg(p, "n1", constraints={"max_ram_bytes": 9000}, deployment={"profiler": "fake", "targets": ["md6605"]},
                   search={"max_trials": 3})
    st = Study.create(cfg, tmp_path / "runs")
    st.run(InlineExecutor())
    rows = st.store.trials()
    screened = [t for t in rows if (t["reason"] or "").startswith("pre-screen")]
    assert screened, "wide / deep samples (> 9000 B) must be screened out"
    for t in screened:
        assert not (st.dir / "trials" / str(t["id"])).exists()          # never trained
        assert t["resources"]["md6605"]["ram_bytes"] > 9000
    done = [t for t in rows if t["status"] == "COMPLETED"]
    assert done and all(t["resources"]["md6605"]["ram_bytes"] <= 9000 for t in done)
    # screened samples do not use up the training budget: the search still trains max_trials configurations
    trained = [t for t in rows if t["stage"] in ("defaults", "random", "tpe") and t["status"] != "SKIPPED"]
    assert len(trained) == cfg["search"]["max_trials"]
    assert all(r["feasible"] for r in st.leaderboard())


# ---- N2 ------------------------------------------------------------------------------------------------------------
def test_n2_pareto_front_and_declared_knee_pick(tmp_path):
    p = _rul_csv(tmp_path / "r.csv")
    cfg = _seq_cfg(p, "n2", deployment={"profiler": "fake", "targets": ["md6605"]},
                   search={"objectives": ["primary", "ram_bytes"], "sampler": "tpe", "max_trials": 6,
                           "startup_random_trials": 3},
                   selection={"shortlist": 3, "pick": "pareto_knee"})
    st = Study.create(cfg, tmp_path / "runs")
    st.run(InlineExecutor())
    lb = st.leaderboard()
    assert lb and all(r["objectives"] is not None for r in lb)
    front = [r for r in lb if r["pareto"]]
    assert front
    for r in front:                                    # nothing on the front is dominated
        assert not any(st._dominates(o["objectives"], r["objectives"]) for o in lb if o is not r)
    picked = [r for r in lb if r["pick"]]
    assert len(picked) == 1 and picked[0]["pareto"]
    man = st.freeze()
    assert man["trial"] == picked[0]["trial"] and man["pick_rule"] == "pareto_knee"
    tpe = [t for t in st.store.trials() if t["stage"] == "tpe" and t["optuna"]]
    assert tpe and all(len(t["optuna"].get("values") or [0, 0]) == 2 for t in tpe if t["status"] == "COMPLETED")
    with pytest.raises(C.ConfigError, match="profiler"):
        _seq_cfg(p, "n2b", search={"objectives": ["primary", "ram_bytes"]})


# ---- N3 ------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["ptq", "qat"])
def test_n3_int8_is_the_selection_basis_for_deep_models(tmp_path, mode):
    p = _rul_csv(tmp_path / "r.csv")
    cfg = _seq_cfg(p, f"n3{mode}", models=["cnn1d", "linear"], quantization={"mode": mode, "select_on": "int8"},
                   selection={"shortlist": 3},
                   search={"max_trials": 3})
    st = Study.create(cfg, tmp_path / "runs")
    st.run(InlineExecutor())
    lb = st.leaderboard()
    deep = [r for r in lb if r["candidate"] == "cnn1d"]
    lin = [r for r in lb if r["candidate"] == "linear"]
    assert deep and deep[0]["metric_basis"].startswith("int8") and deep[0]["primary"] == deep[0]["primary_int8"]
    assert abs(deep[0]["primary_int8"] - deep[0]["primary_float"]) < 0.5 * deep[0]["primary_float"]
    if lin:
        assert lin[0]["metric_basis"] == "float" and lin[0]["primary_int8"] is None
    st.freeze(deep[0]["trial"])
    res = st.evaluate_sealed()
    assert res["metric_basis"].startswith("int8") and "int8" in res and res["primary_float"] is not None


# ---- N4 ------------------------------------------------------------------------------------------------------------
def test_n4_asha_prunes_on_equal_rungs_and_keeps_pruned_off_the_leaderboard(tmp_path):
    p = _rul_csv(tmp_path / "r.csv")
    cfg = _seq_cfg(p, "n4", search={"scheduler": "asha", "asha": {"eta": 2, "min_epochs": 1}, "max_trials": 8,
                                    "startup_random_trials": 8})
    st = Study.create(cfg, tmp_path / "runs")
    st.run(InlineExecutor())
    rows = st.store.trials()
    pruned = [t for t in rows if t["status"] == "PRUNED"]
    assert pruned and all("ASHA rung" in t["reason"] for t in pruned)
    assert all(t["result"].get("rungs") for t in rows if t["status"] in ("COMPLETED", "PRUNED") and t["stage"] != "shortlist")
    assert {r["trial"] for r in st.leaderboard()}.isdisjoint({t["id"] for t in pruned})


# ---- N5 ------------------------------------------------------------------------------------------------------------
def test_n5_window_choices_predict_the_same_cohort(tmp_path):
    p = _rul_csv(tmp_path / "r.csv")
    cfg = _seq_cfg(p, "n5", search={"front_end": {"window": [8, 16, 24], "decimate": [1, 2]}, "max_trials": 4})
    ds = D.load(cfg)
    rows = np.arange(ds.n)
    ids = {w: preprocess.build(ds, rows, cfg, {"window": w}).ids.tolist() for w in (8, 16, 24)}
    assert ids[8] == ids[16] == ids[24]                 # same window ends whatever the window length
    ex = preprocess.build(ds, rows, cfg, {"window": 24, "decimate": 2})
    assert ex.X.shape[-1] == 12
    st = Study.create(cfg, tmp_path / "runs")
    sp = st.space(__import__("sai_automl").registry.get("cnn1d"))
    assert {"window", "decimate"} <= {x.name for x in sp.params}
    assert st.input_spec({"window": 24, "decimate": 2})["window"] == 12
    st.run(InlineExecutor())
    wins = {t["config"].get("window") for t in st.store.trials() if t["config"]}
    assert wins <= {8, 16, 24} and len(wins) >= 1


# ---- N6 ------------------------------------------------------------------------------------------------------------
def test_n6_event_metrics_without_point_adjust():
    y = np.array([0, 0, 1, 1, 1, 0, 0, 0, 1, 1, 0, 0])
    s = np.array([0, 0, 0, 5, 5, 0, 9, 0, 0, 0, 0, 0], float)      # event 1 detected late, event 2 missed, 1 false alarm
    m = M.anomaly(y, s, 1.0, groups=["a"] * 12, times=np.arange(12), step_seconds=60)
    assert (m["events"], m["detected_events"], m["false_alarms"]) == (2, 1, 1)
    assert m["event_recall"] == 0.5 and m["event_precision"] == 0.5 and m["event_f1"] == 0.5
    assert m["detection_delay_examples"] == 1.0
    assert m["false_alarms_per_hour"] == pytest.approx(1 / (7 * 60 / 3600))
    assert m["point_recall"] == pytest.approx(2 / 5)                # point-adjust would report 3/5
    d = M.anomaly(y, s, 1.0, groups=["a"] * 12, debounce=2)
    assert d["false_alarms"] == 0 and d["detected_events"] == 1     # the single-example alarm is debounced away


def test_n6_anomaly_study_fits_on_normal_data_and_calibrates_the_threshold(tmp_path):
    p = _rul_csv(tmp_path / "f.csv", engines=14, faults=True)
    cfg = C.validate({"schema_version": 1, "study": "n6", "task": "anomaly_detection",
                      "data": {"path": str(p), "entity": "engine", "time": "cycle", "target": "state",
                               "features": ["s1", "s2"], "window": 8, "hop": 4, "step_seconds": 4.0},
                      "protocol": {"inner_folds": 3, "seeds": [3]},
                      "models": ["robust_z", "pca", "isolation_forest", "reconstruction_ae"],
                      "search": {"max_trials": 5, "sampler": "random"}, "execution": {"backend": "inline"},
                      "calibration": {"anomaly_far": 0.02}, "selection": {"shortlist": 2}})
    assert cfg["protocol"]["primary_metric"] == "event_f1"
    st = Study.create(cfg, tmp_path / "runs")
    st.run(InlineExecutor())
    lb = st.leaderboard()
    assert lb and lb[0]["primary"] > 0.5, [(r["candidate"], r["primary"]) for r in lb]
    assert {t["candidate"] for t in st.store.trials() if t["status"] == "COMPLETED"} >= {"robust_z", "isolation_forest"}
    man = st.freeze()
    thr = man["calibration"]["threshold"]
    assert np.isfinite(thr) and man["calibration"]["far_target"] == 0.02
    res = st.evaluate_sealed()
    for k in ("event_f1", "event_recall", "false_alarms_per_hour", "auprc", "detection_delay_examples"):
        assert k in res["metrics"]


# ---- N7 ------------------------------------------------------------------------------------------------------------
def test_n7_temperature_and_conformal_units():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 600)
    logits = rng.normal(0, 1, (600, 3))
    logits[np.arange(600), y] += 1.0
    p = np.exp(4 * logits) / np.exp(4 * logits).sum(1, keepdims=True)          # over-confident
    cal = CAL.classification(p, y)
    assert cal["temperature"] > 1.5 and cal["ece_calibrated"] < cal["ece_raw"] and cal["nll_calibrated"] < cal["nll_raw"]
    r = np.abs(rng.normal(0, 1, 2000))
    rc = CAL.regression(r[:1000], 0.1, 0.02)
    assert abs(float(np.mean(r[1000:] <= rc["q"])) - 0.9) < 0.03 and abs(rc["dev_coverage_crossfit"] - 0.9) < 0.03
    # drift: residual scale doubles over the stream; adaptive (ACI) keeps coverage closer to 90% than static
    t = np.arange(1500)
    yy = rng.normal(0, 1, 1500) * (1 + t / 750)
    ev = CAL.evaluate_intervals(yy, np.zeros(1500), rc, ["m"] * 1500, t)
    assert abs(ev["adaptive_coverage"] - 0.9) < abs(ev["static_coverage"] - 0.9)
    few = CAL.anomaly_threshold(np.arange(10.0), 0.01)          # too few normals: bound reported, no false promise
    assert few["threshold"] == 9.0 and few["far_bound"] == pytest.approx(1 / 11) and "cannot certify" in few["note"]
    ok = CAL.anomaly_threshold(rng.normal(size=2000), 0.05)
    assert abs(float(np.mean(rng.normal(size=20000) > ok["threshold"])) - 0.05) < 0.015


def test_n7_study_freezes_calibration_and_reports_it_on_the_sealed_test(tmp_path):
    p = _rul_csv(tmp_path / "r.csv")
    cfg = _seq_cfg(p, "n7", models=["linear"], calibration={"alpha": 0.2})
    st = Study.create(cfg, tmp_path / "runs")
    st.run(InlineExecutor())
    man = st.freeze()
    c = man["calibration"]
    assert c["method"] == "split_conformal" and c["alpha"] == 0.2 and c["q"] > 0
    res = st.evaluate_sealed()
    assert set(res["intervals"]) >= {"static_coverage", "adaptive_coverage", "target_coverage"}
    assert (st.dir / "export").exists() is False
    st.export("native")
    assert json.loads((st.dir / "export" / "calibration.json").read_text())["q"] == c["q"]
