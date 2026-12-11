# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Candidate registry (spec sections 3, 4 and 7).

Every candidate declares what it can do (task, input kind, missing values, multivariate input, fit mode,
prediction type, resources, licence, version, adapter entry point, search-space version) and how it can be
deployed: `deploy.onnx` (exportable), plus named deployment paths contributed by deployment plugins (the SAI
Platform's plugin marks `deploy.sai`: "core" / "xmodels"). The engine itself is target-agnostic: whether a
candidate is deployable *for a study* is decided by the study's deployment profiler (`supports()`), when one is
configured, else by the declared paths.

Extensibility (spec: "accommodate custom research models without changing the core"): candidates can be
registered from Python (`plugins.register_candidate`), from installed packages (entry-point group
`sai_automl.plugins`), or declared in a study config (`models: [{id, adapter: "pkg.mod:Class", tasks, ...}]`).

Status:
  supported  its adapter contract tests pass in this engine
  blocked    the adapter exists but a dependency is not installed here (the reason names it)
  ongoing    planned (spec P0 extensions, P1, P2); listed so the capability matrix is honest, never run

An incompatible or unavailable candidate is SKIPPED with a reason; there is no hidden fallback."""

from __future__ import annotations

import importlib
from dataclasses import asdict, dataclass, field

from .space import C, F, I, Space

TAB = ("tabular_classification", "tabular_regression")
SEQ = ("sequence_classification", "sequence_regression")
IMG = ("image_classification", "image_regression")
ANO = ("anomaly_detection",)


@dataclass
class Candidate:
    id: str
    family: str
    tasks: tuple
    input_kind: str                       # tabular | sequence (window features) | sequence_raw | auto (both)
    adapter: str                          # classical | deep
    space: Space
    requires: tuple = ()                  # python modules
    supports_missing: bool = True         # the fold-local pipeline imputes; deep sequence windows are zero-filled
    supports_multivariate: bool = True
    fit_mode: str = "one_shot"            # one_shot | iterative (epochs = fidelity)
    prediction_type: str = "probabilities|point"
    resources: tuple = ("cpu",)
    license_status: str = "BSD-3-Clause (scikit-learn)"
    deploy: dict = field(default_factory=lambda: {"sai": None, "onnx": False})
    status: str = "supported"
    notes: str = ""
    adapter_path: str | None = None       # "pkg.module:Class" for custom / plugin adapters
    foundation: bool = False              # pretrained foundation model (weights downloaded, licence recorded)
    check: object = None                  # optional callable() -> None | "blocked: reason" (licences, tokens)
    origin: str = "builtin"               # builtin | plugin:<name> | config
    options: dict = field(default_factory=dict)   # passed to a custom adapter (e.g. an architecture spec)
    opt_in: bool = False                  # not part of models: auto (architecture search, research baselines)

    def entrypoint(self) -> str:
        if self.adapter_path:
            return self.adapter_path
        cls = {"classical": "ClassicalAdapter", "deep": "DeepAdapter", "anomaly": "ClassicalAnomaly",
               "anomaly_ae": "AEAnomaly", "forecast": "ForecastAdapter", "foundation": "FoundationAdapter",
               "pretrained_anomaly": "PretrainedAnomaly", "rocket": "RocketAdapter"}[self.adapter]
        mod = {"anomaly_ae": "anomaly", "forecast": "forecasting"}.get(self.adapter, self.adapter)
        return f"sai_automl.adapters.{mod}:{cls}"

    def available(self) -> str | None:
        for m in self.requires:
            try:
                importlib.import_module(m)
            except Exception:                    # noqa: BLE001 - an import error of any kind blocks the adapter
                return f"blocked: install {m} (pip install sai-automl[{_extra(m)}])"
        if callable(self.check):
            try:
                return self.check()
            except Exception as e:               # noqa: BLE001
                return f"blocked: {e}"
        return None

    def version(self) -> str | None:
        for m in self.requires[:1]:
            try:
                return getattr(importlib.import_module(m), "__version__", None)
            except Exception:                    # noqa: BLE001
                return None
        return None

    def info(self) -> dict:
        a = self.available()
        d = asdict(self)
        d.pop("space")
        d.pop("check", None)
        d["tasks"] = list(self.tasks)
        d["status"] = self.status if self.status != "supported" else ("blocked" if a else "supported")
        d["reason"] = a
        d["version"] = self.version()
        d["adapter_entrypoint"] = self.entrypoint()
        d["search_space_version"] = self.space.digest() if self.space.params else None
        return d


def _extra(mod: str) -> str:
    return {"sklearn": "classical", "torch": "deep", "xgboost": "boosting", "lightgbm": "boosting",
            "catboost": "boosting", "optuna": "search"}.get(mod, "all")


DEEP_COMMON = [I("width", 16, 256, log=True, default=32), I("layers", 1, 4, default=2), F("dropout", 0.0, 0.5, default=0.1),
               F("lr", 1e-5, 3e-3, log=True, default=1e-3), F("weight_decay", 1e-7, 1e-2, log=True, default=1e-4),
               C("batch", [16, 32, 64, 128, 256], default=64)]
# discrete architecture space over SAI Core operators (conv / maxpool / global average pool / dense head)
NAS_SPACE = [I("blocks", 1, 5, default=2)] + [
    p for b in range(5) for p in (
        C(f"w{b}", [8, 16, 24, 32, 48, 64], default=16 if b == 0 else 32, when={"blocks": list(range(b + 1, 6))}),
        C(f"k{b}", [3, 5, 7], default=5, when={"blocks": list(range(b + 1, 6))}),
        C(f"d{b}", [1, 2, 4], default=1, when={"blocks": list(range(b + 1, 6))}),
        C(f"p{b}", [0, 1], default=1 if b < 2 else 0, when={"blocks": list(range(b + 1, 6))}))] + [
    F("dropout", 0.0, 0.5, default=0.1), F("lr", 1e-4, 3e-3, log=True, default=1e-3),
    F("weight_decay", 1e-7, 1e-2, log=True, default=1e-4), C("batch", [32, 64, 128], default=64)]
SAI_CORE = {"sai": "core", "onnx": True}
SAI_XMODELS = {"sai": "xmodels", "onnx": True}
NO_SAI = {"sai": None, "onnx": False}
C_RUNTIME = {"sai": None, "onnx": False, "c": "sai_forecast"}     # engine C runtime, any MCU (no compiler needed)

CANDIDATES: list[Candidate] = [
    # ---- tabular + sequence (window features) classical ----------------------------------------------------------
    Candidate("dummy", "dummy", TAB + SEQ + IMG, "tabular", "classical", Space([]), ("sklearn",), notes="mandatory baseline"),
    Candidate("linear", "linear", TAB + SEQ + IMG, "tabular", "classical",
              Space([F("C", 1e-3, 1e3, log=True, default=1.0, when={"family": "classification"}),
                     F("alpha", 1e-4, 1e3, log=True, default=1.0, when={"family": "regression"})]),
              ("sklearn",), deploy={"sai": "core", "onnx": True},
              notes="logistic / ridge; SAI Core compiles it as a fully connected layer (via the platform)"),
    Candidate("elastic_net", "elastic_net", TAB + SEQ + IMG, "tabular", "classical",
              Space([F("C", 1e-3, 1e2, log=True, default=1.0, when={"family": "classification"}),
                     F("alpha", 1e-5, 1.0, log=True, default=0.01, when={"family": "regression"}),
                     F("l1_ratio", 0.05, 0.95, default=0.5)]), ("sklearn",), deploy={"sai": "core", "onnx": True}),
    Candidate("random_forest", "random_forest", TAB + SEQ + IMG, "tabular", "classical",
              Space([I("n_estimators", 50, 500, log=True, default=200), C("max_depth", [None, 4, 8, 16], default=None),
                     I("min_samples_leaf", 1, 20, log=True, default=1), C("max_features", ["sqrt", 0.5, 1.0], default="sqrt")]),
              ("sklearn",), deploy=NO_SAI, notes="tree ensembles have no SAI lowering yet (ongoing)"),
    Candidate("extra_trees", "extra_trees", TAB + SEQ + IMG, "tabular", "classical",
              Space([I("n_estimators", 50, 500, log=True, default=200), C("max_depth", [None, 4, 8, 16], default=None),
                     I("min_samples_leaf", 1, 20, log=True, default=1)]), ("sklearn",), deploy=NO_SAI),
    Candidate("hist_gb", "hist_gb", TAB + SEQ + IMG, "tabular", "classical",
              Space([F("learning_rate", 0.01, 0.3, log=True, default=0.1), I("max_leaf_nodes", 4, 128, log=True, default=31),
                     F("l2", 1e-6, 10.0, log=True, default=1e-6), I("max_iter", 50, 1000, log=True, default=200),
                     I("min_samples_leaf", 2, 60, log=True, default=20)]),
              ("sklearn",), deploy=NO_SAI),
    Candidate("xgboost", "xgboost", TAB + SEQ + IMG, "tabular", "classical",
              Space([I("n_estimators", 50, 1500, log=True, default=300), I("max_depth", 2, 10, default=6),
                     F("learning_rate", 0.005, 0.3, log=True, default=0.1), F("subsample", 0.5, 1.0, default=1.0),
                     F("colsample_bytree", 0.4, 1.0, default=1.0), F("min_child_weight", 0.5, 20.0, log=True, default=1.0),
                     F("reg_lambda", 1e-3, 30.0, log=True, default=1.0)]),
              ("xgboost", "sklearn"), license_status="Apache-2.0", deploy=NO_SAI),
    Candidate("lightgbm", "lightgbm", TAB + SEQ + IMG, "tabular", "classical",
              Space([I("n_estimators", 50, 1500, log=True, default=300), I("num_leaves", 4, 128, log=True, default=31),
                     F("learning_rate", 0.005, 0.3, log=True, default=0.1), I("min_child_samples", 2, 60, log=True, default=20),
                     F("colsample_bytree", 0.4, 1.0, default=1.0), F("subsample", 0.5, 1.0, default=1.0),
                     F("reg_lambda", 1e-3, 30.0, log=True, default=1e-3)]),
              ("lightgbm", "sklearn"), license_status="MIT", deploy=NO_SAI),
    Candidate("catboost", "catboost", TAB + SEQ + IMG, "tabular", "classical",
              Space([I("iterations", 50, 800, log=True, default=300), I("depth", 3, 10, default=6),
                     F("learning_rate", 0.01, 0.3, log=True, default=0.1)]),
              ("catboost", "sklearn"), license_status="Apache-2.0", deploy=NO_SAI),
    Candidate("mlp", "mlp", TAB + SEQ + IMG, "tabular", "classical",
              Space([I("width", 16, 256, log=True, default=64), I("layers", 1, 4, default=2),
                     F("alpha", 1e-6, 1e-1, log=True, default=1e-4), F("lr", 1e-4, 1e-2, log=True, default=1e-3)]),
              ("sklearn",), fit_mode="iterative", deploy={"sai": "core", "onnx": True},
              notes="dense ReLU network: SAI Core compiles it (via the platform)"),
    # ---- deep sequence models -------------------------------------------------------------------------------------
    Candidate("cnn1d", "cnn1d", SEQ, "sequence_raw", "deep", Space(DEEP_COMMON + [C("kernel", [3, 5, 7], default=5)]),
              ("torch",), supports_missing=False, fit_mode="iterative", resources=("cpu", "gpu"),
              license_status="BSD-3-Clause (PyTorch)", deploy=SAI_CORE),
    Candidate("cnn2d", "cnn2d", IMG + SEQ, "image_raw", "deep",
              Space([I("width", 8, 64, log=True, default=16), I("layers", 1, 4, default=2), C("kernel", [3, 5], default=3),
                     F("dropout", 0.0, 0.5, default=0.1), F("lr", 1e-4, 3e-3, log=True, default=1e-3),
                     F("weight_decay", 1e-7, 1e-2, log=True, default=1e-4), C("batch", [16, 32, 64], default=32)]),
              ("torch",), supports_missing=False, fit_mode="iterative", resources=("cpu", "gpu"),
              license_status="BSD-3-Clause (PyTorch)", deploy=SAI_CORE,
              notes="small 2-D CNN for frames / spectrograms (conv k x k SAME, max-pool 2, GAP, dense): SAI Core; "
                    "on 1-D signals when search.front_end.stft_nfft is set (spectrogram front end)"),
    Candidate("rocket", "rocket", SEQ, "sequence_raw", "rocket",
              Space([C("kernels", [50, 100, 250, 500, 1000, 2000], default=500),
                     C("keep", [1.0, 0.5, 0.25, 0.1, 0.05], default=1.0)]),
              ("sklearn",), license_status="engine (NumPy / scikit-learn)", deploy=SAI_CORE,
              notes="ROCKET: random dilated kernels + ridge (Dempster et al., 2020); on the MCU the kernels run in "
                    "the C front end (sai_rocket) and SAI Core compiles the dense head"),
    Candidate("minirocket", "minirocket", SEQ, "sequence_raw", "rocket",
              Space([C("features", [168, 420, 840, 1680, 3360, 6720], default=840),
                     C("keep", [1.0, 0.5, 0.25, 0.1, 0.05], default=1.0),
                     C("arith", ["float", "int"], default="float"),
                     C("mix", ["unit", "dilation"], default="unit"),
                     C("max_dilation", [0, 16, 8, 4, 2], default=0),
                     C("stride", [1, 2], default=1, when={"arith": ["int"]}),
                     C("prune", ["unit", "feature", "cost"], default="unit",
                       when={"keep": [0.5, 0.25, 0.1, 0.05]}),
                     # many-channel data (round 17): the units read at most this many channels (0: any), the ones
                     # a first head weighs most, so the streaming C front end's ring keeps only those rows
                     C("max_channels", [0, 12, 8, 4, 2], default=0, when={"arith": ["int"]})]),
              ("sklearn",), license_status="engine (NumPy / scikit-learn)", deploy=SAI_CORE,
              notes="MiniRocket: 84 fixed kernels, fitted biases, PPV features + ridge (Dempster et al., 2021); "
                    "on the MCU the kernels run in the C front end (sai_minirocket), SAI Core compiles the dense head"),
    Candidate("nas1d", "nas1d", SEQ, "sequence_raw", "deep", Space(NAS_SPACE), ("torch",), supports_missing=False,
              fit_mode="iterative", resources=("cpu", "gpu"), license_status="BSD-3-Clause (PyTorch)", deploy=SAI_CORE,
              opt_in=True, notes="architecture search (L1): 1-5 conv blocks, per-block width / kernel / dilation / "
                                 "pooling, SAI Core operators only; search it with sampler: evolution"),
    Candidate("tcn", "tcn", SEQ, "sequence_raw", "deep", Space(DEEP_COMMON + [C("kernel", [3, 5, 7], default=3)]),
              ("torch",), supports_missing=False, fit_mode="iterative", resources=("cpu", "gpu"),
              license_status="BSD-3-Clause (PyTorch)", deploy=SAI_CORE, notes="causal dilated convolutions"),
    Candidate("gru", "gru", SEQ, "sequence_raw", "deep", Space(DEEP_COMMON), ("torch",), supports_missing=False,
              fit_mode="iterative", resources=("cpu", "gpu"), license_status="BSD-3-Clause (PyTorch)", deploy=SAI_XMODELS,
              notes="unidirectional when the deployment is causal"),
    Candidate("lstm", "lstm", SEQ, "sequence_raw", "deep", Space(DEEP_COMMON), ("torch",), supports_missing=False,
              fit_mode="iterative", resources=("cpu", "gpu"), license_status="BSD-3-Clause (PyTorch)", deploy=SAI_XMODELS),
    Candidate("transformer_small", "transformer_small", SEQ, "sequence_raw", "deep",
              Space(DEEP_COMMON + [C("heads", [1, 2, 4], default=2)], forbidden=[]), ("torch",), supports_missing=False,
              fit_mode="iterative", resources=("cpu", "gpu"), license_status="BSD-3-Clause (PyTorch)",
              deploy=SAI_XMODELS, notes="causal mask; heads must divide the width (checked before training)"),
]
CANDIDATES += [
    # ---- anomaly detection (fit on normal data; threshold calibrated by the trial) --------------------------------
    Candidate("robust_z", "robust_z", ANO, "tabular", "anomaly", Space([]), ("numpy",), license_status="BSD (NumPy)",
              notes="median / MAD per feature; simple enough for hand-written C, SAI lowering ongoing"),
    Candidate("pca", "pca", ANO, "tabular", "anomaly", Space([F("components", 0.1, 0.9, default=0.5)]), ("sklearn",)),
    Candidate("isolation_forest", "isolation_forest", ANO, "tabular", "anomaly",
              Space([I("n_estimators", 50, 400, log=True, default=200)]), ("sklearn",)),
    Candidate("patch_gaussian", "patch_gaussian", ANO, "image_raw", "anomaly",
              Space([C("grid", [2, 3, 4, 6], default=4), F("shrinkage", 0.01, 0.5, log=True, default=0.1)]), ("numpy",),
              license_status="engine (NumPy)", notes="PaDiM-style: a Gaussian per frame patch on raw patch statistics "
                                                      "(not pretrained CNN features); score = worst patch Mahalanobis"),
    Candidate("patchcore", "patchcore", ANO, "image_raw", "pretrained_anomaly",
              Space([F("coreset", 0.02, 0.3, log=True, default=0.1)]), ("torch",), foundation=True, deploy=NO_SAI,
              check=lambda: _pretrained_check(),
              license_status="ResNet-18 ImageNet weights (torchvision; BSD-3-Clause code, ImageNet terms)",
              notes="PatchCore on pretrained ResNet-18 features (research baseline; weights downloaded once)"),
    Candidate("padim", "padim", ANO, "image_raw", "pretrained_anomaly",
              Space([C("dims", [32, 64, 100], default=64), F("shrinkage", 1e-3, 0.3, log=True, default=0.01)]),
              ("torch",), foundation=True, deploy=NO_SAI, check=lambda: _pretrained_check(),
              license_status="ResNet-18 ImageNet weights (torchvision; BSD-3-Clause code, ImageNet terms)",
              notes="PaDiM on pretrained ResNet-18 features (research baseline; weights downloaded once)"),
    Candidate("one_class_svm", "one_class_svm", ANO, "tabular", "anomaly",
              Space([F("nu", 0.01, 0.3, log=True, default=0.05), C("gamma", ["scale", "auto"], default="scale")]),
              ("sklearn",)),
    Candidate("reconstruction_ae", "reconstruction_ae", ANO, "auto", "anomaly_ae",
              Space([I("width", 8, 64, log=True, default=16), I("layers", 1, 3, default=2),
                     I("bottleneck", 2, 32, log=True, default=8), C("kernel", [3, 5, 7], default=5),
                     F("lr", 1e-4, 3e-3, log=True, default=1e-3), C("batch", [32, 64, 128], default=64)]),
              ("torch",), fit_mode="iterative", resources=("cpu", "gpu"), license_status="BSD-3-Clause (PyTorch)",
              deploy=SAI_CORE, notes="score = reconstruction error, as the platform's anomaly packages compute it"),
]

FC = ("forecasting",)
CANDIDATES += [
    # ---- forecasting (local statistical, global direct, probabilistic deep) ----------------------------------------
    Candidate("naive", "naive", FC, "series", "forecast", Space([]), ("numpy",), license_status="engine",
              prediction_type="point", notes="last value; mandatory baseline"),
    Candidate("seasonal_naive", "seasonal_naive", FC, "series", "forecast", Space([]), ("numpy",),
              license_status="engine", prediction_type="point", notes="needs forecast.season"),
    Candidate("ets", "ets", FC, "series", "forecast",
              Space([C("trend", ["add", None], default=None), C("damped", [False, True], default=False)]),
              ("statsmodels",), license_status="BSD-3-Clause (statsmodels)", prediction_type="point",
              notes="exponential smoothing (Holt-Winters), refitted on each context"),
    Candidate("theta", "theta", FC, "series", "forecast", Space([]), ("statsmodels",),
              license_status="BSD-3-Clause (statsmodels)", deploy=NO_SAI,
              notes="Theta method (M4 benchmark), deseasonalized when the 90% seasonality test fires"),
    Candidate("comb", "comb", FC, "series", "forecast", Space([]), ("statsmodels",),
              license_status="BSD-3-Clause (statsmodels)", deploy=NO_SAI,
              notes="M4 'Comb' benchmark: mean of SES, Holt and damped Holt on deseasonalized data"),
    Candidate("auto_ets", "auto_ets", FC, "series", "forecast", Space([]), ("statsmodels",),
              license_status="BSD-3-Clause (statsmodels)", deploy=NO_SAI,
              notes="exponential smoothing with the trend / seasonal form chosen by AIC"),
    Candidate("ets_online", "ets_online", FC, "series", "forecast",
              Space([C("trend", ["none", "add", "damped"], default="damped"), C("seasonal", ["none", "add"], default="add"),
                     F("alpha", 0.05, 0.9, default=0.3), F("beta", 0.0, 0.3, default=0.05),
                     F("gamma", 0.0, 0.3, default=0.1), F("phi", 0.8, 0.99, default=0.95)]),
              ("numpy", "scipy"), license_status="engine", prediction_type="point", deploy=C_RUNTIME,
              notes="on-device exponential smoothing: global parameters, O(1) state update per sample; exports as C "
                    "(runtime/sai_forecast.c, export --format c)"),
    Candidate("ets_bank", "ets_bank", FC, "series", "forecast",
              Space([C("lam", [0.8, 0.9, 0.95, 0.98], default=0.9), C("combine", ["select", "weighted"],
                                                                         default="select"),
                     C("variants", [0, 1], default=1), C("mul", [0, 1], default=0)]),
              ("numpy", "scipy"), license_status="engine", prediction_type="point", deploy=C_RUNTIME,
              notes="on-device bank of ETS / Theta forms (global parameters) with per-series online selection by "
                    "the running one-step error: constant memory, no refit; exports as C"),
    Candidate("theta_online", "theta_online", FC, "series", "forecast",
              Space([C("seasonal", ["none", "add"], default="add"), F("alpha", 0.05, 0.9, default=0.3),
                     F("gamma", 0.0, 0.3, default=0.1)]),
              ("numpy", "scipy"), license_status="engine", prediction_type="point", deploy=C_RUNTIME,
              notes="on-device Theta method (SES + half the running linear drift): exports as C"),
    Candidate("arima", "arima", FC, "series", "forecast",
              Space([I("p", 0, 3, default=1), I("d", 0, 1, default=0), I("q", 0, 2, default=0)]),
              ("statsmodels",), license_status="BSD-3-Clause (statsmodels)", prediction_type="point"),
    Candidate("linear_direct", "linear_direct", FC, "series", "forecast",
              Space([F("alpha", 1e-3, 1e2, log=True, default=1.0)]), ("sklearn",), prediction_type="point",
              notes="global ridge on scaled lags + covariates, one output per horizon step"),
    Candidate("trees_direct", "trees_direct", FC, "series", "forecast",
              Space([I("max_iter", 50, 400, log=True, default=150), F("learning_rate", 0.02, 0.3, log=True, default=0.1)]),
              ("sklearn",), prediction_type="point", notes="global gradient-boosted trees, one model per horizon step"),
    Candidate("mqrnn", "mqrnn", FC, "series", "forecast",
              Space([I("width", 8, 128, log=True, default=32), F("lr", 3e-4, 1e-2, log=True, default=3e-3),
                     C("batch", [32, 64, 128], default=64)]),
              ("torch",), fit_mode="iterative", prediction_type="quantiles", license_status="BSD-3-Clause (PyTorch)",
              deploy={"sai": "xmodels", "onnx": False},
              notes="GRU encoder + quantile head (MQ-RNN style): the probabilistic deep baseline (DeepAR-equivalent role)"),
]

def _tabpfn_check():
    from .adapters.foundation import tabpfn_licence
    return tabpfn_licence()


def _pretrained_check():
    """patchcore / padim: SKIPPED with the reason (offline without cached weights, no torch) instead of failing
    every trial."""
    from .adapters.pretrained_anomaly import available
    return available()


def _chronos_check():
    from .adapters.foundation import chronos_available
    return chronos_available()


CANDIDATES += [
    # ---- foundation-model baselines (never "auto": opt in by id; not deployable on MCUs) ----------------------------
    Candidate("tabpfn", "tabpfn", TAB, "tabular", "foundation", Space([I("n_estimators", 1, 8, default=4)]),
              ("tabpfn",), license_status="Prior Labs licence (check terms before commercial use)", foundation=True,
              check=_tabpfn_check, deploy=NO_SAI, notes="in-context, zero-shot; <=10k training rows used"),
    Candidate("tabicl", "tabicl", ("tabular_classification",), "tabular", "foundation", Space([]), ("tabicl",),
              license_status="BSD-3-Clause (TabICL)", foundation=True, deploy=NO_SAI, notes="in-context, zero-shot"),
    Candidate("chronos_bolt", "chronos_bolt", ("forecasting",), "series", "foundation", Space([]), ("chronos",),
              license_status="Apache-2.0 (Chronos-Bolt weights)", foundation=True, prediction_type="quantiles",
              deploy=NO_SAI, check=_chronos_check, notes="zero-shot quantile forecasts; covariates not used; pretraining overlap unknown"),
]

# aliases used in study files (spec section 11 example)
ALIASES = {"ridge_features": "linear", "ridge": "linear", "logistic": "linear", "rf": "random_forest",
           "histgb": "hist_gb", "transformer": "transformer_small", "cnn": "cnn1d"}

# ---- ongoing: listed, not runnable (spec P0 extensions, P1, P2) -------------------------------------------------
ONGOING = [
    ("svm", TAB, "P1", None), ("knn", TAB, "P1", None), ("ebm_gam", TAB, "P1", None),
    ("ft_transformer", TAB, "P1", None), ("realmlp", TAB, "P1", None), ("tabm", TAB, "P1", None),
    ("inceptiontime", SEQ, "P1", "core"), ("resnet1d", SEQ, "P1", "core"),
    ("cnn_rnn_hybrid", SEQ, "P1", "xmodels"), ("state_space", SEQ, "P1", None), ("pretrained_encoder", SEQ, "P1", None),
    ("tft_nbeats_patchtst", ("forecasting",), "P1", None), ("timesfm_moirai_tirex", ("forecasting",), "P1 (foundation)", None),
    ("lof_matrix_profile_usad", ("anomaly_detection",), "P1", None),
    ("small_cnn_resnet_mobilenet", ("image_classification",), "P1", "core"), ("convnext_vit_dino", ("image_classification",), "P1", None),
    ("patchcore_padim", ("image_anomaly",), "P1", None), ("late_fusion", ("multimodal",), "P1/P2", None),
    ("nlp_detection_segmentation", ("nlp", "detection", "segmentation"), "P2", None),
]


def register(c: Candidate, replace: bool = False):
    """Add a candidate (plugins, custom models). The registry is process-local; studies re-register their config
    candidates in every worker."""
    for i, x in enumerate(CANDIDATES):
        if x.id == c.id:
            if not replace:
                raise ValueError(f"candidate {c.id} already exists")
            CANDIDATES[i] = c
            return c
    CANDIDATES.append(c)
    return c


def get(cid: str) -> Candidate:
    if not isinstance(cid, str):                 # round 21: a non-string id (from a config / spec) is just unknown
        raise KeyError(f"unknown candidate {str(cid)[:80]!r} (candidate ids are strings)")
    if len(cid) > 200:
        raise KeyError(f"unknown candidate {cid[:80]!r}... (id longer than 200 characters)")
    cid = ALIASES.get(cid, cid)
    for c in CANDIDATES:
        if c.id == cid:
            return c
    if any(o[0] == cid for o in ONGOING):
        raise KeyError(f"{cid} is an ongoing feature (not available in this engine yet)")
    raise KeyError(f"unknown candidate {cid}")


BASELINES = {"dummy", "naive", "seasonal_naive"}


def compatible(c: Candidate, task: str, kind: str, deployable_only: bool = False, prof=None,
               input_spec: dict | None = None) -> str | None:
    """None if the candidate can run on this study, else the SKIPPED reason. With deployable_only, the study's
    deployment profiler decides (`supports`), else the candidate's declared deployment paths."""
    if task not in c.tasks:
        return f"does not support {task}"
    if c.input_kind == "sequence_raw" and kind in ("tabular", "image"):
        return "needs sequence windows" if kind == "tabular" else "needs 1-D sequence windows, not frames"
    if c.input_kind == "image_raw" and kind != "image":
        return "needs 2-D frames [N, C, H, W]"
    if kind == "tabular" and c.adapter == "deep":
        return "needs sequence windows"
    if (kind == "series") != (c.input_kind == "series" or (c.foundation and "forecasting" in c.tasks)):
        return "forecasting needs a forecasting model" if kind == "series" else "needs a forecasting task"
    if deployable_only and c.id not in BASELINES:
        ok = prof.supports(c.id, input_spec or {"kind": kind}) if prof is not None and hasattr(prof, "supports") \
            else (deployable(c, kind) or bool(c.deploy.get("c")))
        if not ok:
            return ("not deployable by the configured deployment path on these inputs (ongoing); deployable_only is set"
                    + (" - window features are computed in Python, no on-device feature extractor yet"
                       if c.deploy.get("sai") and kind != "tabular" else ""))
    return c.available()


def deployable(c: Candidate, kind: str, path: str = "sai") -> bool:
    """The candidate declares deployment `path` on this input kind: raw-sequence models on windows; dense models
    only on tabular inputs (on sequences they read window features, which have no on-device implementation yet)."""
    if not c.deploy.get(path):
        return False
    if kind == "image":
        return c.input_kind == "image_raw" or (c.input_kind == "auto" and c.adapter == "anomaly_ae")
    return c.input_kind in ("sequence_raw", "auto") or kind == "tabular"


def capabilities() -> dict:
    from . import plugins
    plugins.load()
    return {"candidates": [c.info() for c in CANDIDATES], "plugins": plugins.loaded(),
            "ongoing": [{"id": i, "tasks": list(t), "phase": ph, "sai": sai, "status": "ongoing"} for i, t, ph, sai in ONGOING]}
