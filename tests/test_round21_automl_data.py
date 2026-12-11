# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Round 21, data path and config: adversarial datasets and configs fail fast with typed, clear errors; metrics
never return NaN / inf or crash on degenerate predictions."""

from __future__ import annotations

import copy
import math
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "automl"))
os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))

from sai_automl import calibration as CAL  # noqa: E402
from sai_automl import config as C  # noqa: E402
from sai_automl import data as D  # noqa: E402
from sai_automl import metrics as M  # noqa: E402
from sai_automl import preprocess, robustness  # noqa: E402
from sai_automl import advisor as AD  # noqa: E402
from sai_automl.space import F, I, Param, Space  # noqa: E402

BASE = {"schema_version": 1, "study": "s", "task": "tabular_classification", "data": {"path": "x.csv", "target": "y"}}


def _cfg(tmp_path, task="tabular_classification", **data):
    return C.validate({**BASE, "task": task, "data": {"path": str(tmp_path / "x.csv"), "target": "y", **data}})


def _csv(tmp_path, text):
    (tmp_path / "x.csv").write_text(text)
    return D.load(_cfg(tmp_path))


def _with(**kw):
    c = copy.deepcopy(BASE)
    for k, v in kw.items():
        sec, _, key = k.partition("__")
        if key:
            c.setdefault(sec, {})[key] = v
        else:
            c[sec] = v
    return c


def _checks(ds, severity=None):
    return {q["check"] for q in ds.manifest["quality"] if severity is None or q["severity"] == severity}


def _cls_cols(n=40, seed=0):
    rng = np.random.default_rng(seed)
    a = rng.normal(size=n)
    return {"a": a, "b": rng.normal(size=n), "y": np.where(a > 0, "p", "q").astype(object)}


# ---- loading: files ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("text, msg", [
    ("", "empty file"),
    ("a,y\n", "no data rows"),
    ("a,y\n\n  \n\n", "no data rows"),                       # blank lines only: used to crash in quality (min())
    ("a,b,y\n1,2,x\n3,4,z,9\n", "line 3 has 4 fields"),       # shifted row (unquoted comma)
    ("a,a,y\n1,2,x\n", "duplicate column names"),
    ("a,,y\n1,2,x\n", "empty name"),
    ("y\n" + "\n".join("xz"[i % 2] for i in range(20)), "no feature columns"),
])
def test_csv_structural_problems_are_typed(tmp_path, text, msg):
    with pytest.raises(D.DataError, match=msg):
        _csv(tmp_path, text)


def test_csv_nul_byte_and_trailing_empty_fields(tmp_path):
    (tmp_path / "x.csv").write_bytes(b"a,y\n1,x\x00\n2,z\n")
    try:                                                         # older csv modules refuse NUL: typed either way
        assert D.load(_cfg(tmp_path)).manifest["blocked"]        # 2 rows: too few examples
    except D.DataError:
        pass
    rows = "\n".join(f"{i},{'xz'[i % 2]}," for i in range(30))   # trailing commas are fine
    ds = _csv(tmp_path, "a,y\n" + rows)
    assert ds.n == 30


def test_csv_infinities_become_missing_values(tmp_path):
    rows = "\n".join(f"{'inf' if i % 7 == 0 else i},{'xz'[i % 2]}" for i in range(40))
    ds = _csv(tmp_path, "a,y\n" + rows)
    assert not np.isinf(ds.columns["a"]).any() and np.isnan(ds.columns["a"]).sum() == 6
    assert "missing_values" in _checks(ds)


def test_file_size_and_row_caps(tmp_path, monkeypatch):
    rows = "\n".join(f"{i},{'xz'[i % 2]}" for i in range(50))
    (tmp_path / "x.csv").write_text("a,y\n" + rows)
    monkeypatch.setenv("SAI_AUTOML_MAX_ROWS", "20")
    with pytest.raises(D.DataError, match="more than 20 rows"):
        D.load(_cfg(tmp_path))
    monkeypatch.delenv("SAI_AUTOML_MAX_ROWS")
    monkeypatch.setenv("SAI_AUTOML_MAX_CSV_BYTES", "100")
    with pytest.raises(D.DataError, match="CSV files are limited"):
        D.load(_cfg(tmp_path))
    monkeypatch.delenv("SAI_AUTOML_MAX_CSV_BYTES")
    monkeypatch.setenv("SAI_AUTOML_MAX_COLUMNS", "1")
    with pytest.raises(D.DataError, match="columns"):
        D.load(_cfg(tmp_path))


def test_npz_zip_bomb_and_pickle_are_rejected(tmp_path, monkeypatch):
    p = tmp_path / "d.npz"
    np.savez_compressed(p, X=np.zeros((2000, 4, 64), np.float32), y=np.arange(2000) % 2)
    monkeypatch.setenv("SAI_AUTOML_MAX_FILE_BYTES", str(1 << 20))   # small on disk, 2 MB uncompressed
    assert p.stat().st_size < (1 << 20)
    cfg = C.validate({**BASE, "task": "sequence_classification", "data": {"path": str(p), "target": "y",
                                                                          "entity": "g"}})
    with pytest.raises(D.DataError, match="expands to"):
        D.load(cfg)
    monkeypatch.delenv("SAI_AUTOML_MAX_FILE_BYTES")
    q = tmp_path / "o.npz"
    np.savez(q, X=np.array([object()], dtype=object), y=np.zeros(1))
    cfg["data"]["path"] = str(q)
    with pytest.raises(D.DataError):
        D.load(cfg)
    (tmp_path / "junk.npz").write_bytes(b"not a zip")
    cfg["data"]["path"] = str(tmp_path / "junk.npz")
    with pytest.raises(D.DataError, match="not a readable"):
        D.load(cfg)


def test_data_root_confines_paths(tmp_path, monkeypatch):
    root = tmp_path / "tenant"
    root.mkdir()
    secret = tmp_path / "other.csv"
    secret.write_text("a,y\n1,x\n")
    (root / "link.csv").symlink_to(secret)
    for path in (str(secret), str(root / ".." / "other.csv"), str(root / "link.csv")):
        with pytest.raises(D.DataError, match="outside the data directory"):
            D.load({**BASE, "data": {"path": path, "target": "y"}}, root=root)
    monkeypatch.setenv("SAI_AUTOML_DATA_ROOT", str(root))
    with pytest.raises(D.DataError, match="outside the data directory"):
        D.load({**BASE, "data": {"path": str(secret), "target": "y"}})
    monkeypatch.delenv("SAI_AUTOML_DATA_ROOT")
    with pytest.raises(D.DataError, match="not a regular file"):
        D.load({**BASE, "data": {"path": str(root), "target": "y"}})
    # config-level: validate(data_root) and load(data_root) resolve relative paths inside the root
    with pytest.raises(C.ConfigError, match="outside the data directory"):
        C.validate(_with(data__path="../../etc/passwd"), data_root=root)
    ok = C.validate(_with(data__path="sub/x.csv"), data_root=root)
    assert ok["data"]["path"] == str((root / "sub" / "x.csv").resolve())
    y = tmp_path / "s.yaml"
    y.write_text("schema_version: 1\nstudy: s\ntask: tabular_classification\ndata: {path: ../other.csv, target: y}\n")
    with pytest.raises(C.ConfigError, match="outside"):
        C.load(y, data_root=root)
    y.write_text("a: [1,\n")
    with pytest.raises(C.ConfigError, match="not valid YAML"):
        C.load(y)


# ---- loading: in-memory handles ---------------------------------------------------------------------------------
@pytest.mark.parametrize("handle, msg", [
    ({"X": np.zeros((5, 2, 8)), "y": [0, 1, 0]}, "X has 5 examples but y has 3"),
    ({"X": np.zeros((4, 2, 8)), "y": [0, 1, 0, 1], "groups": ["a"]}, "groups has 1 entries"),
    ({"X": np.zeros((4, 3, 8)), "y": [0, 1, 0, 1], "feature_names": ["a"]}, "1 feature names for 3"),
    ({"X": [np.zeros((2, 8)), np.zeros((2, 7))], "y": [0, 1]}, "equal-length windows"),   # ragged windows
    ({"X": np.zeros((0, 2, 8)), "y": []}, "no rows"),
    ({"X": np.zeros(5), "y": [0] * 5}, r"must be \[N, F\]"),
    ({"X": np.zeros((4, 2, 8)), "y": [0, 1, 5, 1], "classes": ["a", "b"]}, "label index 5"),
    ({"X": np.zeros((4, 2, 8)), "y": [0, 1, -1, 1], "classes": ["a", "b"]}, "label index -1"),  # used to wrap
    ({"X": np.zeros((4, 1, 0, 3)), "y": [0, 1, 0, 1]}, "empty"),
    ({"y": [0, 1]}, "needs X and y"),
])
def test_bad_handles_are_typed(handle, msg):
    X = handle.get("X")
    task = "image_classification" if isinstance(X, np.ndarray) and X.ndim == 4 else "sequence_classification"
    with pytest.raises(D.DataError, match=msg):
        D.load({**BASE, "task": task, "data": {"handle": True}}, handle)


def test_column_handles(tmp_path):
    cfg = _cfg(tmp_path)
    with pytest.raises(D.DataError, match="different lengths"):
        D.load(cfg, {"columns": {"a": np.arange(40.0), "y": np.array(["a", "b"] * 10)}})
    with pytest.raises(D.DataError, match="one-dimensional"):
        D.load(cfg, {"columns": {"a": np.zeros((40, 2)), "y": np.array(["a", "b"] * 20)}})
    with pytest.raises(D.DataError, match="must be numeric"):
        D.load(_cfg(tmp_path, "tabular_regression"), {"columns": {"a": np.arange(40.0), "y": np.array(["a"] * 40)}})
    cols = _cls_cols()
    cols["a"][::5] = np.inf
    ds = D.load(cfg, {"columns": cols})
    assert np.isfinite(ds.columns["a"][~np.isnan(ds.columns["a"])]).all()
    w = {**_cls_cols(), "w": -np.ones(40)}
    with pytest.raises(D.DataError, match="weights"):
        D.load(_cfg(tmp_path, weight="w"), {"columns": w})


def test_sequence_long_shorter_than_window_and_bad_time(tmp_path):
    n = 40
    cols = {"e": np.array([f"m{i % 4}" for i in range(n)], dtype=object), "t": np.arange(n, dtype=float),
            "c": np.random.default_rng(0).normal(size=n), "y": np.array(["a", "b"] * (n // 2), dtype=object)}
    cfg = C.validate({**BASE, "task": "sequence_classification",
                      "data": {"handle": True, "target": "y", "entity": "e", "time": "t", "window": 64}})
    with pytest.raises(D.DataError, match="shorter than the window"):
        D.load(cfg, {"columns": cols})
    cfg["data"]["window"] = 4
    cols["t"][3] = np.nan
    with pytest.raises(D.DataError, match="time column"):
        D.load(cfg, {"columns": cols})


# ---- quality checks: blocked up front -------------------------------------------------------------------------------
def test_degenerate_targets_block_the_study(tmp_path):
    cfg = _cfg(tmp_path)
    many = {**_cls_cols(), "y": np.array([f"c{i}" for i in range(40)], dtype=object)}
    assert "classes" in _checks(D.load(cfg, {"columns": many}), "error")          # more classes than samples
    one = {**_cls_cols(), "y": np.array(["x"] * 40, dtype=object)}
    assert "classes" in _checks(D.load(cfg, {"columns": one}), "error")
    rare = _cls_cols()
    rare["y"][0] = "rare"
    ds = D.load(cfg, {"columns": rare})
    assert "rare_classes" in _checks(ds, "warning") and not ds.manifest["blocked"]
    tiny = {k: v[:6] for k, v in _cls_cols().items()}
    assert "too_few_examples" in _checks(D.load(cfg, {"columns": tiny}), "error")
    reg = {"a": np.arange(40.0), "b": np.random.default_rng(1).normal(size=40), "y": np.full(40, 3.0)}
    assert "constant_target" in _checks(D.load(_cfg(tmp_path, "tabular_regression"), {"columns": reg}), "error")


def test_quality_unicode_mixed_and_constant_columns(tmp_path):
    cols = _cls_cols()
    cols["y"] = np.where(cols["a"] > 0, "日本", "é").astype(object)
    cols["k"] = np.array(["same"] * 40, dtype=object)
    cols["n"] = np.full(40, np.nan)
    ds = D.load(_cfg(tmp_path), {"columns": cols})
    assert ds.classes == sorted(["日本", "é"])
    assert {"constant_features", "missing_values"} <= _checks(ds)
    assert any("n: 100.0% missing" in b["detail"] for b in ds.manifest["blocked"])


def test_quality_is_vectorized_for_large_data(tmp_path):
    import time
    n = 200_000
    rng = np.random.default_rng(0)
    cols = {f"f{i}": rng.normal(size=n) for i in range(20)}
    cols["y"] = np.where(cols["f0"] + rng.normal(size=n) > 0, "a", "b").astype(object)
    t0 = time.time()
    ds = D.load(_cfg(tmp_path), {"columns": cols})
    assert time.time() - t0 < 20 and not ds.manifest["blocked"]
    dup = {k: np.concatenate([v[:100], v[:100]]) for k, v in cols.items()}
    assert "duplicates" in _checks(D.load(_cfg(tmp_path), {"columns": dup}))


def test_target_proxy_still_detected(tmp_path):
    cols = _cls_cols(80)
    cols["leak"] = np.where(cols["y"] == "p", 1.0, 0.0)
    assert "target_proxy" in _checks(D.load(_cfg(tmp_path), {"columns": cols}), "error")


# ---- config ---------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("kw, msg", [
    ({"search__max_trials": 10 ** 12}, "max_trials"),
    ({"search__max_trials": True}, "max_trials"),
    ({"search__max_trials": "5"}, "max_trials"),
    ({"search__max_wall_seconds": -1}, "max_wall_seconds"),
    ({"search__max_wall_seconds": 10 ** 9}, "max_wall_seconds"),
    ({"search__total_seconds": float("inf")}, "total_seconds"),
    ({"search__trial_timeout_seconds": -5}, "trial_timeout_seconds"),
    ({"search__trial_timeout_seconds": "x"}, "trial_timeout_seconds"),
    ({"search__seed": -1}, "search.seed"),
    ({"search__seed": 2 ** 40}, "search.seed"),
    ({"protocol__seeds": [-1]}, "protocol.seeds"),
    ({"protocol__seeds": list(range(100))}, "protocol.seeds"),
    ({"protocol__test_fraction": float("nan")}, "test_fraction"),
    ({"protocol__embargo": "x"}, "embargo"),
    ({"protocol__causal": "yes"}, "causal"),
    ({"execution__cpu_threads_per_trial": 10 ** 6}, "cpu_threads_per_trial"),
    ({"execution__parallel_trials": 0}, "parallel_trials"),
    ({"selection__shortlist": 0}, "shortlist"),
    ({"selection__ensemble": {"size": "x"}}, "selection.ensemble"),
    ({"selection__distill": {"alpha": "x"}}, "selection.distill"),
    ({"search__evolution": {"fidelity": "x"}}, "search.evolution"),
    ({"search__evolution": 3}, "search.evolution must be a mapping"),
    ({"search__front_end": {"window": [10 ** 9]}}, "front_end.window"),
    ({"quantization__calibration_examples": -1}, "calibration_examples"),
    ({"anomaly__debounce": 0}, "debounce"),
    ({"constraints": 5}, "constraints must be a mapping"),
    ({"constraints": {"max_ram_bytes": -1}}, "max_ram_bytes"),
    ({"search": 5}, "search must be a mapping"),
    ({"protocol": [1]}, "protocol must be a mapping"),
    ({"execution": "x"}, "execution must be a mapping"),
    ({"bogus": 1}, "bogus: unknown setting"),
    ({"search__max_trails": 5}, "did you mean max_trials"),
    ({"data__traget": "y"}, "did you mean target"),
    ({"data__categorical": "a"}, "data.categorical"),
    ({"data__path": "a\x00b"}, "not a valid file path"),
    ({"data__path": 5}, "data.path"),
    ({"study": "../etc"}, "study"),
    ({"study": "ab١"}, "study"),
    ({"models": ["linear"] * 1000}, "models"),
    ({"robustness__extra": {"x": "os:system"}}, "not allowed"),
    ({"robustness__extra": {"x": "builtins:eval"}}, "not allowed"),
    ({"search__pin": {"random_forest": {"n_estimators": 10 ** 9}}}, "outside the search space"),
    ({"search__pin": {"random_forest": {"nope": 1}}}, "has no parameter"),
    ({"search__pin": {"linear": {"C": [1, 2]}}}, "single number"),
])
def test_config_rejects_bad_values_with_clear_errors(kw, msg):
    with pytest.raises(C.ConfigError, match=msg) as e:
        C.validate(_with(**kw))
    assert all(isinstance(x, str) for x in e.value.problems)


def test_config_caps_from_environment_and_idempotence(monkeypatch):
    monkeypatch.setenv("SAI_AUTOML_MAX_TRIALS", "20")
    with pytest.raises(C.ConfigError, match="1..20"):
        C.validate(_with(search__max_trials=50))
    monkeypatch.delenv("SAI_AUTOML_MAX_TRIALS")
    cfg = C.validate(_with(selection__ensemble=True, selection__distill=True, search__pin={"linear": {}}))
    assert C.validate(cfg) == cfg and C.digest(C.validate(cfg)) == C.digest(cfg)    # Study.create re-validates


def test_advisor_rejects_malformed_and_out_of_range_proposals():
    cfg = C.validate(_with())
    for prop in ("nonsense", {"changes": [1, 2]}, {"changes": {"search": {"max_trials": 10 ** 12}}},
                 {"changes": {"search": {"max_trials": 5}}, "notes": "text"}):
        new, rec = AD.apply(cfg, prop, [])
        assert isinstance(rec["rejected"], list)
        if prop == {"changes": {"search": {"max_trials": 10 ** 12}}}:
            assert new == cfg and any("max_trials" in r for r in rec["rejected"])


def test_space_rejects_impossible_parameters_and_values():
    for bad in (lambda: F("x", 1, 0), lambda: F("x", 0, 1, log=True), lambda: F("x", 0, math.inf),
                lambda: Param("x", "categorical", []), lambda: Param("x", "weird")):
        with pytest.raises(ValueError):
            bad()
    sp = Space([I("n", 1, 10), F("lr", 1e-4, 1.0, log=True)])
    n, lr = sp.params
    assert sp.allows(n, 3) and not sp.allows(n, True) and not sp.allows(n, 3.5) and not sp.allows(lr, math.nan)


# ---- metrics: degenerate predictions ---------------------------------------------------------------------------
def _finite(d):
    for v in d.values():
        if isinstance(v, float):
            assert math.isfinite(v), d
        elif isinstance(v, dict) and "value" in v:
            assert v["value"] is None or math.isfinite(v["value"])


def test_classification_metrics_never_nan_or_crash():
    y = np.array([0, 1, 0, 1])
    m = M.classification(y, np.full((4, 2), np.nan), 2)
    _finite(m)
    # a model broken on more than 1 % of the rows gets no score (as regression): never a finite accuracy from NaN
    assert m["non_finite_predictions"] == 4 and m["accuracy"]["value"] is None and "not finite" in m["log_loss"]["reason"]
    yy = np.arange(200) % 2
    pp = np.eye(2)[yy].astype(float)
    pp[1] = np.nan                                     # one bad row (true class 1) in 200: still scored, as a miss
    m = M.classification(yy, pp, 2)
    assert m["non_finite_predictions"] == 1 and m["accuracy"] == pytest.approx(0.995)
    _finite(M.classification(y, np.tile([1.0, 0.0], (4, 1)), 2))            # one predicted class
    _finite(M.classification(np.array([0, 1, 2, 1]), np.tile([0.5, 0.5], (4, 1)), 3))   # a class the model never saw
    m = M.classification(y, np.array([0.2, 0.8, 0.1, 0.9]), 2)                 # a binary score vector
    assert m["accuracy"] == 1.0
    _finite(M.classification(y, np.zeros((4, 2)), 2))                         # no probability mass
    _finite(M.classification(np.array([0, 0, 0]), np.tile([0.9, 0.1], (3, 1)), 2))   # a single true class
    with pytest.raises(ValueError, match="predictions of shape"):
        M.classification(y, np.zeros((3, 2)), 2)


def test_regression_metrics_never_nan_or_inf():
    y = np.arange(5.0)
    m = M.regression(y, np.full(5, np.nan))
    assert m["rmse"]["value"] is None and "non-finite" in m["rmse"]["reason"]
    _finite(M.regression(y, np.full(5, 1e300)))
    _finite(M.regression(y, np.full(5, 1e5), rul=True))
    m = M.regression(y, np.full(5, 2.0))                                       # constant output
    _finite(m)
    assert m["rmse"] > 0
    _finite(M.regression(np.ones(5), np.ones(5)))                              # constant target: r2 undefined
    with pytest.raises(ValueError, match="predictions for"):
        M.regression(y, np.ones(3))
    gb = M.group_bootstrap("tabular_regression", np.arange(9.0), np.full(9, np.nan), np.arange(9) % 3, "rmse")
    assert gb["value"] is None


def test_anomaly_metrics_with_nan_scores():
    m = M.anomaly([0, 1, 0, 1, 0], [np.nan, 0.9, 0.1, np.nan, 0.2], 0.5)
    _finite(m)
    assert M.average_precision(np.array([0, 1, 1]), np.array([np.nan, 1.0, 2.0])) == 1.0


def test_calibration_with_degenerate_inputs():
    y = np.array([0, 1] * 10)
    out = CAL.classification(np.full((20, 2), np.nan), y)
    assert math.isfinite(out["temperature"])
    assert CAL.classification(np.tile([0.5, 0.5], (1, 1)), np.array([0]))["temperature"] == 1.0
    r = CAL.regression(np.array([np.nan, np.inf, 1.0, 2.0, 3.0]), 0.1, 0.01)
    assert r["n"] == 3 and all(math.isfinite(x) or x == math.inf for x in r["residual_quantiles"])
    assert not CAL.regression(np.array([np.nan]), 0.1, 0.01)["calibrated"]
    t = CAL.anomaly_threshold(np.array([np.nan] * 5 + [1.0, 2.0]), 0.01)
    assert math.isfinite(t["threshold"]) and t["n_normal"] == 2


# ---- preprocessing and robustness -----------------------------------------------------------------------------------
def test_pipeline_treats_inf_as_missing_and_checks_width():
    X = np.array([[1.0, np.inf], [2.0, 3.0], [np.nan, -np.inf], [4.0, 5.0]])
    ex = preprocess.Examples(X, np.zeros(4), np.arange(4), None)
    pipe = preprocess.Pipeline("table").fit(ex)
    Z = pipe.transform(ex)
    assert np.isfinite(Z).all()
    allnan = preprocess.Examples(np.full((4, 2), np.nan), np.zeros(4), np.arange(4), None)
    assert np.isfinite(preprocess.Pipeline("table").fit(allnan).transform(allnan)).all()
    with pytest.raises(ValueError, match="expected 2 input features"):
        pipe.transform(preprocess.Examples(np.zeros((2, 3)), np.zeros(2), np.arange(2), None))


def test_robustness_bad_extra_perturbation_is_a_result_not_a_crash(monkeypatch):
    robustness.register("r21_bad_shape", lambda X, rng: X[:, :1])
    robustness.register("r21_raises", lambda X, rng: 1 / 0)
    ex = preprocess.Examples(np.random.default_rng(0).normal(size=(8, 3)), np.zeros(8), np.arange(8), None)
    out = robustness.run(ex, lambda e: e.X.sum(1), lambda p: float(np.mean(p)), ["r21_bad_shape", "r21_raises",
                                                                                  "noise_snr20"])
    assert out["r21_bad_shape"].startswith("failed") and out["r21_raises"].startswith("failed")
    assert isinstance(out["noise_snr20"], float)
    Xa, idx = robustness.augment(ex.X, ["r21_raises"], np.random.default_rng(0))
    assert Xa.shape == ex.X.shape
    assert robustness.augment(ex.X, [], np.random.default_rng(0))[0].shape[0] == 0
    probs = robustness.resolve({"robustness": {"extra": {"a": "os:system", "b": "json:JSONDecoder",
                                                         "c": "x; rm -rf /"}}})
    assert len(probs) == 3 and "a" not in robustness.registered()
    monkeypatch.setenv("SAI_AUTOML_ALLOWED_IMPORTS", "backend")
    assert "not in the allowed imports" in robustness.import_problem("json:loads")
    assert robustness.import_problem("backend.automl_bridge:field_variation") is None


# ---- end to end: a bad study fails in seconds, before any trial -----------------------------------------------------
def test_bad_studies_fail_fast_end_to_end(tmp_path):
    pytest.importorskip("sklearn")
    import time

    from sai_automl.study import Study, StudyError

    def create(name, cols, task="tabular_classification"):
        cfg = {"schema_version": 1, "study": name, "task": task, "data": {"handle": True, "target": "y"},
               "models": ["linear", "dummy"], "search": {"max_trials": 2, "sampler": "defaults"},
               "execution": {"backend": "inline"}, "quantization": {"mode": "none"}}
        return Study.create(C.validate(cfg), tmp_path, handle={"columns": cols, "name": "c"})

    t0 = time.time()
    for name, cols, task, err in [
        ("many", {**_cls_cols(), "y": np.array([f"c{i}" for i in range(40)], dtype=object)},
         "tabular_classification", StudyError),
        ("constreg", {"a": np.arange(40.0), "b": np.arange(40.0) ** 2, "y": np.ones(40)}, "tabular_regression",
         StudyError),
        ("tiny", {k: v[:6] for k, v in _cls_cols().items()}, "tabular_classification", StudyError),
        ("mismatch", {"a": np.arange(40.0), "y": np.array(["a", "b"] * 10, dtype=object)},
         "tabular_classification", D.DataError),
    ]:
        with pytest.raises(err):
            create(name, cols, task)
        assert not (tmp_path / name).exists()                     # nothing half-created
    assert time.time() - t0 < 30
    cols = _cls_cols(80)
    cols["a"][::9] = np.inf                                      # +-inf features: imputed, trials still run
    st = create("inf", cols)
    st.run()
    assert any(t["status"] == "COMPLETED" and t["candidate"] == "linear" for t in st.store.trials())


def test_forecasting_series_without_covariates_still_loads():
    n = 60
    cols = {"series": np.array(["s0"] * n, dtype=object), "t": np.arange(n, dtype=float),
            "y": np.sin(np.arange(n) / 5.0)}
    cfg = C.validate({**BASE, "task": "forecasting", "data": {"handle": True, "target": "y", "entity": "series",
                                                              "time": "t"}})
    ds = D.load(cfg, {"columns": cols})
    assert ds.kind == "series" and ds.features == [] and not ds.manifest["blocked"]
