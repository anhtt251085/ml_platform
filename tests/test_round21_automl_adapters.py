# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Round 21: model adapters and export under degenerate but valid data, training divergence, library drift,
unsafe deserialisation, missing pretrained weights, ensembles / Pareto fronts at the edges, forecasting limits and
the C export's generated text."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import warnings
from pathlib import Path

os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "automl"))

pytest.importorskip("sklearn")

from sai_automl import ensemble as E  # noqa: E402
from sai_automl import pareto as P  # noqa: E402
from sai_automl.adapters import classical as CL  # noqa: E402
from sai_automl.adapters.base import Unsupported  # noqa: E402

warnings.simplefilter("ignore")
RNG = np.random.default_rng(0)
FAMILIES = ["dummy", "linear", "elastic_net", "random_forest", "extra_trees", "hist_gb", "mlp", "xgboost", "lightgbm"]


def _fam_ok(f):
    mod = {"xgboost": "xgboost", "lightgbm": "lightgbm"}.get(f)
    if mod:
        try:
            __import__(mod)
        except Exception:                        # noqa: BLE001
            return False
    return True


# ---- classical families on degenerate data ------------------------------------------------------------------------
@pytest.mark.parametrize("family", [f for f in FAMILIES if _fam_ok(f)])
def test_classical_single_class_partition_is_a_constant_predictor(family):
    X, y = RNG.normal(size=(20, 3)), np.ones(20, int)
    ad = CL.ClassicalAdapter(family, True, 3)
    info = ad.fit((X, y), None, {"n_estimators": 5}, {"seed": 0})
    p = ad.predict(X)
    assert p.shape == (20, 3) and np.allclose(p[:, 1], 1.0)
    assert any("only class" in n for n in info["notes"])


@pytest.mark.parametrize("family", [f for f in FAMILIES if _fam_ok(f)])
def test_classical_class_absent_from_fold_keeps_probability_columns(family, tmp_path):
    X, y = RNG.normal(size=(40, 3)), np.array([0, 2] * 20)          # class 1 absent (XGBoost refused this)
    ad = CL.ClassicalAdapter(family, True, 3)
    ad.fit((X, y), None, {"n_estimators": 5}, {"seed": 0})
    p = ad.predict(X)
    assert p.shape == (40, 3) and np.allclose(p[:, 1], 0) and np.allclose(p.sum(1), 1)
    ad.save(tmp_path / "m")
    ad2 = CL.ClassicalAdapter(family, True, 3)
    ad2.load(tmp_path / "m")
    assert np.allclose(ad2.predict(X), p)


@pytest.mark.parametrize("n,y", [(3, [0, 1, 0]), (50, [0] * 49 + [1])])
def test_mlp_tiny_or_rare_class_trains_without_early_stopping(n, y):
    ad = CL.ClassicalAdapter("mlp", True, 2)
    info = ad.fit((RNG.normal(size=(n, 2)), np.array(y)), None, {"max_iter": 20}, {"seed": 0})
    assert ad.predict(RNG.normal(size=(4, 2))).shape == (4, 2)
    assert any("early stopping off" in x for x in info["notes"])
    reg = CL.ClassicalAdapter("mlp", False)
    reg.fit((RNG.normal(size=(3, 2)), np.array([0.0, 1.0, 2.0])), None, {"max_iter": 20}, {"seed": 0})


def test_classical_empty_or_mismatched_partition_is_a_clear_error():
    ad = CL.ClassicalAdapter("linear", True, 2)
    with pytest.raises(ValueError, match="empty training partition"):
        ad.fit((np.zeros((0, 3)), np.zeros(0, int)), None, {}, {})
    with pytest.raises(ValueError, match="targets"):
        ad.fit((np.zeros((5, 3)), np.zeros(4, int)), None, {}, {})


def test_constructor_drops_arguments_a_newer_library_removed():
    class Est:                                   # a future estimator without `penalty` and `C`
        def __init__(self, *, l1_ratio=0.0, max_iter=100):
            self.l1_ratio, self.max_iter = l1_ratio, max_iter
    dropped = []
    e = CL._new(Est, dropped, penalty="elasticnet", C=1.0, l1_ratio=0.5, max_iter=7)
    assert (e.l1_ratio, e.max_iter) == (0.5, 7)
    assert dropped and "C, penalty" in dropped[0]


def test_logistic_regression_has_no_deprecated_arguments_on_this_sklearn():
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        warnings.simplefilter("error", DeprecationWarning)
        for fam in ("linear", "elastic_net"):
            CL._make(fam, True, {}, 0, 1)


# ---- deep sequence models -----------------------------------------------------------------------------------------
torch = pytest.importorskip("torch")
from sai_automl.adapters import anomaly as AN  # noqa: E402
from sai_automl.adapters import deep as D  # noqa: E402
from sai_automl.adapters import quant as Q  # noqa: E402


def test_cnn1d_window_too_short_for_its_pools_is_unsupported():
    ad = D.DeepAdapter("cnn1d", True, 2)
    with pytest.raises(Unsupported, match="at least 4 samples"):
        ad.fit((RNG.normal(size=(8, 1, 3)).astype(np.float32), RNG.integers(0, 2, 8)), None, {"layers": 3},
               {"epochs": 1})


@pytest.mark.parametrize("family", ["cnn1d", "tcn", "gru", "transformer_small"])
def test_deep_empty_partition_and_divergence_are_reported(family):
    ad = D.DeepAdapter(family, False)
    with pytest.raises(ValueError, match="empty training partition"):
        ad.fit((np.zeros((0, 2, 16), np.float32), np.zeros(0)), None, {}, {"epochs": 1})
    X = (RNG.normal(size=(20, 2, 16)) * 1e3).astype(np.float32)
    with pytest.raises(FloatingPointError):
        ad.fit((X, RNG.normal(size=20) * 1e6), None, {"lr": 1e9}, {"epochs": 5})


class _Boom:
    """Unpickling this writes a marker file: what a malicious resume file would do."""
    marker = None

    def __reduce__(self):
        return (Path.write_text, (Path(_Boom.marker), "pwned"))


def test_resume_state_is_loaded_without_arbitrary_unpickling(tmp_path):
    X, y = RNG.normal(size=(16, 2, 16)).astype(np.float32), RNG.integers(0, 2, 16)
    good = tmp_path / "good.pt"
    D.DeepAdapter("cnn1d", True, 2).fit((X, y), None, {}, {"epochs": 2, "save_resume": str(good)})
    ad = D.DeepAdapter("cnn1d", True, 2)
    info = ad.fit((X, y), None, {}, {"epochs": 3, "resume": str(good)})      # the real paused state still resumes
    assert info["epochs_run"] == 3
    _Boom.marker = str(tmp_path / "marker")
    bad = tmp_path / "bad.pt"
    torch.save({"net": _Boom()}, bad)
    with pytest.raises(Exception):
        D.DeepAdapter("cnn1d", True, 2).fit((X, y), None, {}, {"epochs": 3, "resume": str(bad)})
    assert not (tmp_path / "marker").exists()


def test_diverging_qat_keeps_the_float_weights():
    X, y = RNG.normal(size=(32, 2, 16)).astype(np.float32), RNG.integers(0, 2, 32)
    ad = D.DeepAdapter("cnn1d", True, 2)
    ad.fit((X, y), None, {}, {"epochs": 2})
    before = {k: v.clone() for k, v in ad.net.state_dict().items()}
    for poison in (lambda o: o * float("nan"), None):           # NaN ranges at calibration / NaN loss in training
        calls = []

        def hook(_m, _i, o, poison=poison):
            calls.append(1)
            return poison(o) if poison else (o * float("nan") if len(calls) > 2 else o)
        h = ad.net.head.register_forward_hook(hook)
        out = ad.qat_finetune((X, y), {}, {"qat_epochs": 3})
        h.remove()
        assert "diverged" in str(out["stopped"]) and out["epochs"] == 0
        for k, v in ad.net.state_dict().items():
            assert torch.equal(v, before[k]), k
    assert np.isfinite(ad.predict(X)).all() and "qat_ranges" not in ad.meta


def test_autoencoder_divergence_never_leaves_a_nan_model():
    ad = AN.AEAnomaly()
    with pytest.raises(FloatingPointError):
        ad.fit(((RNG.normal(size=(20, 1, 16)) * 1e3).astype(np.float32), None), None, {"lr": 1e9}, {"epochs": 5})
    with pytest.raises(ValueError, match="empty"):
        ad.fit((np.zeros((0, 1, 16), np.float32), None), None, {}, {"epochs": 1})


def test_int8_range_of_a_nan_network_is_a_clear_error():
    fq = Q._ActFQ()
    fq.lo, fq.hi = float("nan"), 1.0
    with pytest.raises(FloatingPointError, match="non-finite activation range"):
        fq.qparams()


def test_onnx_export_without_the_dynamo_switch(monkeypatch, tmp_path):
    calls = []

    def fake(net, x, path, **kw):
        calls.append(kw)
        if "dynamo" in kw:
            raise TypeError("export() got an unexpected keyword argument 'dynamo'")
    monkeypatch.setattr(torch.onnx, "export", fake)
    D.onnx_export(torch.nn.Linear(2, 1), torch.zeros(1, 2), tmp_path / "m.onnx")
    assert len(calls) == 2 and "dynamo" not in calls[1]


# ---- ROCKET integer arithmetic ------------------------------------------------------------------------------------
def test_minirocket_integer_inputs_never_cast_nan():
    from sai_automl.adapters import rocket as R
    c = R.to_counts(np.array([[np.nan, np.inf, -np.inf, 0.5]]), 100.0)
    assert c.tolist() == [[0, 32767, -32768, 50]]
    X = RNG.normal(size=(6, 1, 20))
    X[0, 0, 3] = np.inf
    with pytest.raises(ValueError, match="finite"):
        R.minirocket_fit(X, 84, 0, "int")


# ---- pretrained / foundation weights missing or offline -----------------------------------------------------------
def test_pretrained_weights_offline_and_corrupt_cache(monkeypatch, tmp_path):
    from sai_automl import public
    from sai_automl.adapters import pretrained_anomaly as PA
    monkeypatch.setenv("SAI_AUTOML_CACHE", str(tmp_path))
    monkeypatch.setenv("SAI_AUTOML_OFFLINE", "1")
    assert "not cached" in PA.available()
    with pytest.raises(Unsupported, match="downloads are off"):
        PA.weights_path()
    monkeypatch.delenv("SAI_AUTOML_OFFLINE")
    assert PA.available() is None

    def offline(url):
        raise OSError("network unreachable")
    monkeypatch.setattr(public, "fetch", offline)
    with pytest.raises(Unsupported, match="could not be downloaded"):
        PA.weights_path()
    # a half-written cache file is dropped and fetched again (it used to block the family for good)
    (tmp_path / "resnet18-f37072fd.pth").write_bytes(b"truncated")
    good = b"x" * 10
    import hashlib
    monkeypatch.setattr(PA, "WEIGHTS_SHA_PREFIX", hashlib.sha256(good).hexdigest()[:8])
    monkeypatch.setattr(public, "fetch", lambda url: (good, hashlib.sha256(good).hexdigest()))
    f = PA.weights_path()
    assert f.read_bytes() == good and not list(tmp_path.glob("*.tmp"))


def test_chronos_missing_weights_is_a_clean_skip(monkeypatch):
    import types

    from sai_automl.adapters import foundation as FD

    class Pipe:
        @staticmethod
        def from_pretrained(*a, **k):
            raise OSError("We couldn't connect to 'https://huggingface.co'")
    monkeypatch.setitem(sys.modules, "chronos", types.SimpleNamespace(BaseChronosPipeline=Pipe))
    fc = FD.FoundationForecaster("chronos_bolt", 4, (0.1, 0.5, 0.9))
    with pytest.raises(Unsupported, match="not available"):
        fc.fit(None, None, {}, {})
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(FD, "CHRONOS_MODEL", "nobody/not-a-cached-model")
    assert "not cached" in FD.chronos_available()
    monkeypatch.setattr(FD, "CHRONOS_MODEL", "/nonexistent/chronos")
    assert "does not exist" in FD.chronos_available()


# ---- ensembles and Pareto fronts ----------------------------------------------------------------------------------
def test_ensemble_with_no_member_or_zero_weights_is_refused():
    with pytest.raises(ValueError, match="at least one member"):
        E.EnsembleModel([])
    with pytest.raises(ValueError, match="weights"):
        E.EnsembleModel([(None, None, 0.0)])
    with pytest.raises(ValueError, match="weights"):
        E.EnsembleModel([(None, None, float("nan"))])


def test_caruana_skips_nan_scored_members_and_handles_one_or_none():
    y = np.array([0.0, 1.0, 2.0, 3.0])
    preds = {"nan": np.full(4, np.nan), "good": y + 0.1}
    score = lambda p: float(np.mean(np.abs(p - y)))           # noqa: E731 - NaN for the NaN member
    out = E.caruana(preds, y, score, lambda a, b: a < b, 5, 3)
    assert out["weights"] == {"good": 1} or set(out["weights"]) == {"good"}
    assert np.isfinite(out["primary"])
    assert E.caruana({"nan": preds["nan"]}, y, score, lambda a, b: a < b, 5, 3)["weights"] == {}
    assert E.caruana({}, y, score, lambda a, b: a < b, 5, 3)["weights"] == {}


def test_cross_fit_accepts_numeric_cells():
    y = np.arange(8.0)
    cells = np.array([[0, f] for f in (0, 0, 1, 1, 2, 2, 3, 3)])
    out = E.cross_fitted({"a": y + 0.5, "b": y - 0.1}, y, cells,
                         lambda p, i, yy: float(np.mean(np.abs(p - yy[i]))), lambda a, b: a < b, 3, 2)
    assert out is not None and np.isfinite(out["primary"])


def test_pareto_reads_numpy_scalars_as_numbers():
    pts = [{"metric": np.float32(0.9), "ram_bytes": np.int64(1000)}, {"metric": 0.8, "ram_bytes": 2000},
           {"metric": np.bool_(True), "ram_bytes": 5}]
    f = P.front(pts, ["metric", "ram_bytes"])
    assert f["front"] == [0] and f["missing"] == [2]
    assert P.fronts([], False) == {}


# ---- forecasting limits -------------------------------------------------------------------------------------------
from sai_automl import forecasting as FC  # noqa: E402


@pytest.mark.parametrize("fc,msg", [({"season": 10 ** 9}, "season"), ({"season": True}, "season"),
                                    ({"horizon": True}, "horizon"), ({"quantiles": ["a", "b"]}, "quantiles"),
                                    ({"quantiles": [0.5, 0.5]}, "quantiles")])
def test_forecast_config_limits(fc, msg):
    problems = []
    FC.validate({"forecast": fc, "data": {"time": "t"}}, problems)
    assert any(msg in p for p in problems), problems


def test_forecast_config_that_is_not_a_mapping():
    problems = []
    FC.validate({"forecast": [1], "data": {"time": "t"}}, problems)
    assert problems == ["forecast must be a mapping"]


def test_seasonal_naive_with_history_shorter_than_the_season():
    ad = FC.ForecastAdapter("seasonal_naive", 3, 12)
    ad.config = {}
    assert ad._local(np.array([1.0, 2.0, 5.0])).tolist() == [5.0, 5.0, 5.0]
    assert ad.meta["fallbacks"] == 1


def _batch(n=12, L=8, H=3):
    y = RNG.normal(size=(n, L)).astype(np.float32) + 5
    return FC.Batch(y, np.zeros((n, 0, L)), np.zeros((n, 0, H)), RNG.normal(size=(n, H)) + 5, list(y),
                    [str(i) for i in range(n)], ["s"] * n)


def test_trees_direct_stops_at_its_deadline():
    ad = FC.ForecastAdapter("trees_direct", 3, None)
    with pytest.raises(TimeoutError, match="horizon steps"):
        ad.fit(_batch(), None, {"max_iter": 5}, {"max_seconds": 0.0})


def test_mqrnn_divergence_is_reported():
    ad = FC.ForecastAdapter("mqrnn", 3, None)
    b = _batch()
    b.y_out = b.y_out * 1e30
    with pytest.raises(FloatingPointError, match="diverged"):
        ad.fit(b, None, {"lr": 1e30}, {"epochs": 5})


def test_online_models_with_horizon_longer_than_the_series():
    from sai_automl import online
    p = online.params_of("ets_online", {}, 4)
    F, err, lens = online.run([np.array([1.0, 2.0]), np.array([])], p, 50)
    assert F.shape == (2, 50) and np.isfinite(F).all()
    assert online.fit([np.array([1.0])], p) == p                    # too short to fit: the starting parameters


# ---- C export -----------------------------------------------------------------------------------------------------
from sai_automl import cexport as CX  # noqa: E402
from sai_automl import online as ON  # noqa: E402


def test_c_header_escapes_names_and_refuses_bad_constants():
    p = ON.params_of("ets_online", {}, 4)
    evil = 'ets"\n#include "/etc/passwd"\n/* */ int x = 1; //'
    h = CX.model_header(p, 3, None, evil)
    fam = next(x for x in h.splitlines() if x.startswith("#define SAI_FORECAST_FAMILY"))
    assert "\n" not in fam and fam.count('"') == 2 and '#include "/etc/passwd"' not in h
    with pytest.raises(ValueError, match="NaN"):
        CX.model_header({**p, "alpha": float("nan")}, 3, None, "x")
    assert "INFINITY" in CX.model_header({**p, "alpha": 1e300}, 3, None, "x")       # float32 overflow
    with pytest.raises(ValueError, match="season"):
        CX.model_header({**p, "season": 10 ** 7}, 3, None, "x")
    bank = {"bank": [{**p, "trend": "none"}], "lam": 0.9, "combine": "select"}
    assert "*/ int" not in CX.model_header(bank, 3, None, "x")


@pytest.mark.skipif(CX._host_cc() is None, reason="no host C compiler")
def test_c_header_with_a_hostile_name_still_compiles(tmp_path):
    p = ON.params_of("ets_online", {}, 4)
    (tmp_path / "sai_forecast_model.h").write_text(CX.model_header(p, 3, None, 'a"b\\c\n#error x */ ??/'))
    for f in ("sai_forecast.h", "sai_forecast.c"):
        (tmp_path / f).write_bytes((CX.RUNTIME / f).read_bytes())
    (tmp_path / "m.c").write_text('#include <stdio.h>\n#include "sai_forecast_model.h"\n'
                                  'int main(void){puts(SAI_FORECAST_FAMILY);return 0;}\n')
    exe = tmp_path / "m"
    r = subprocess.run([CX._host_cc(), "-std=c11", "-I", str(tmp_path), str(tmp_path / "m.c"), "-o", str(exe)],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    assert subprocess.run([str(exe)], capture_output=True, text=True).stdout == 'a"b\\c\n#error x */ ??/\n'


def test_frontend_cost_rejects_degenerate_shapes():
    from sai_automl import frontend as FE
    with pytest.raises(ValueError, match="n_fft"):
        FE.cost({"type": "logband_stft", "raw_length": 64, "n_fft": 0, "bands": 4})
    with pytest.raises(ValueError, match="positive window"):
        FE.cost({"type": "rocket", "raw_length": 0, "kernels": 10})
    assert FE.cost({"type": "logband_stft", "raw_length": 8, "n_fft": 16, "bands": 4})["ops"] == 0
