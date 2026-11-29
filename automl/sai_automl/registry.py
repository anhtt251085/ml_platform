# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Candidate registry (spec sections 3, 4 and 7).

Every candidate declares what it can do (task, input kind, missing values, multivariate input, fit mode,
prediction type, resources, licence, version, adapter entry point, search-space version) and how it deploys:
`deploy.sai` is "core" (SAI Core compiles it), "xmodels" (SAI's front end, recurrent / attention), or None (no
SAI lowering yet: the model runs in the engine and can be exported, but not compiled for an MCU).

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

    def entrypoint(self) -> str:
        cls = {"classical": "ClassicalAdapter", "deep": "DeepAdapter", "anomaly": "ClassicalAnomaly",
               "anomaly_ae": "AEAnomaly"}[self.adapter]
        mod = "anomaly" if self.adapter.startswith("anomaly") else self.adapter
        return f"sai_automl.adapters.{mod}:{cls}"

    def available(self) -> str | None:
        for m in self.requires:
            try:
                importlib.import_module(m)
            except Exception:                    # noqa: BLE001 - an import error of any kind blocks the adapter
                return f"blocked: install {m} (pip install sai-automl[{_extra(m)}])"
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
SAI_CORE = {"sai": "core", "onnx": True}
SAI_XMODELS = {"sai": "xmodels", "onnx": True}
NO_SAI = {"sai": None, "onnx": False}

CANDIDATES: list[Candidate] = [
    # ---- tabular + sequence (window features) classical ----------------------------------------------------------
    Candidate("dummy", "dummy", TAB + SEQ, "tabular", "classical", Space([]), ("sklearn",), notes="mandatory baseline"),
    Candidate("linear", "linear", TAB + SEQ, "tabular", "classical",
              Space([F("C", 1e-3, 1e3, log=True, default=1.0, when={"family": "classification"}),
                     F("alpha", 1e-4, 1e3, log=True, default=1.0, when={"family": "regression"})]),
              ("sklearn",), deploy={"sai": "core", "onnx": True},
              notes="logistic / ridge; SAI Core compiles it as a fully connected layer (via the platform)"),
    Candidate("elastic_net", "elastic_net", TAB + SEQ, "tabular", "classical",
              Space([F("C", 1e-3, 1e2, log=True, default=1.0, when={"family": "classification"}),
                     F("alpha", 1e-5, 1.0, log=True, default=0.01, when={"family": "regression"}),
                     F("l1_ratio", 0.05, 0.95, default=0.5)]), ("sklearn",), deploy={"sai": "core", "onnx": True}),
    Candidate("random_forest", "random_forest", TAB + SEQ, "tabular", "classical",
              Space([I("n_estimators", 50, 500, log=True, default=200), C("max_depth", [None, 4, 8, 16], default=None),
                     I("min_samples_leaf", 1, 20, log=True, default=1), C("max_features", ["sqrt", 0.5, 1.0], default="sqrt")]),
              ("sklearn",), deploy=NO_SAI, notes="tree ensembles have no SAI lowering yet (ongoing)"),
    Candidate("extra_trees", "extra_trees", TAB + SEQ, "tabular", "classical",
              Space([I("n_estimators", 50, 500, log=True, default=200), C("max_depth", [None, 4, 8, 16], default=None),
                     I("min_samples_leaf", 1, 20, log=True, default=1)]), ("sklearn",), deploy=NO_SAI),
    Candidate("hist_gb", "hist_gb", TAB + SEQ, "tabular", "classical",
              Space([F("learning_rate", 0.01, 0.3, log=True, default=0.1), I("max_leaf_nodes", 8, 128, log=True, default=31),
                     F("l2", 1e-6, 10.0, log=True, default=1e-6), I("max_iter", 50, 500, log=True, default=200)]),
              ("sklearn",), deploy=NO_SAI),
    Candidate("xgboost", "xgboost", TAB + SEQ, "tabular", "classical",
              Space([I("n_estimators", 50, 800, log=True, default=300), I("max_depth", 2, 10, default=6),
                     F("learning_rate", 0.01, 0.3, log=True, default=0.1), F("subsample", 0.5, 1.0, default=1.0)]),
              ("xgboost", "sklearn"), license_status="Apache-2.0", deploy=NO_SAI),
    Candidate("lightgbm", "lightgbm", TAB + SEQ, "tabular", "classical",
              Space([I("n_estimators", 50, 800, log=True, default=300), I("num_leaves", 8, 128, log=True, default=31),
                     F("learning_rate", 0.01, 0.3, log=True, default=0.1)]),
              ("lightgbm", "sklearn"), license_status="MIT", deploy=NO_SAI),
    Candidate("catboost", "catboost", TAB + SEQ, "tabular", "classical",
              Space([I("iterations", 50, 800, log=True, default=300), I("depth", 3, 10, default=6),
                     F("learning_rate", 0.01, 0.3, log=True, default=0.1)]),
              ("catboost", "sklearn"), license_status="Apache-2.0", deploy=NO_SAI),
    Candidate("mlp", "mlp", TAB + SEQ, "tabular", "classical",
              Space([I("width", 16, 256, log=True, default=64), I("layers", 1, 4, default=2),
                     F("alpha", 1e-6, 1e-1, log=True, default=1e-4), F("lr", 1e-4, 1e-2, log=True, default=1e-3)]),
              ("sklearn",), fit_mode="iterative", deploy={"sai": "core", "onnx": True},
              notes="dense ReLU network: SAI Core compiles it (via the platform)"),
    # ---- deep sequence models -------------------------------------------------------------------------------------
    Candidate("cnn1d", "cnn1d", SEQ, "sequence_raw", "deep", Space(DEEP_COMMON + [C("kernel", [3, 5, 7], default=5)]),
              ("torch",), supports_missing=False, fit_mode="iterative", resources=("cpu", "gpu"),
              license_status="BSD-3-Clause (PyTorch)", deploy=SAI_CORE),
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

# aliases used in study files (spec section 11 example)
ALIASES = {"ridge_features": "linear", "ridge": "linear", "logistic": "linear", "rf": "random_forest",
           "histgb": "hist_gb", "transformer": "transformer_small", "cnn": "cnn1d"}

# ---- ongoing: listed, not runnable (spec P0 extensions, P1, P2) -------------------------------------------------
ONGOING = [
    ("svm", TAB, "P1", None), ("knn", TAB, "P1", None), ("ebm_gam", TAB, "P1", None),
    ("ft_transformer", TAB, "P1", None), ("realmlp", TAB, "P1", None), ("tabm", TAB, "P1", None),
    ("tabpfn", TAB, "P1 (foundation; licence check)", None), ("tabicl", TAB, "P1 (foundation)", None),
    ("minirocket", SEQ, "P1", None), ("inceptiontime", SEQ, "P1", "core"), ("resnet1d", SEQ, "P1", "core"),
    ("cnn_rnn_hybrid", SEQ, "P1", "xmodels"), ("state_space", SEQ, "P1", None), ("pretrained_encoder", SEQ, "P1", None),
    ("naive_seasonal", ("forecasting",), "P0 forecasting", None), ("ets_arima", ("forecasting",), "P0 forecasting", None),
    ("lagged_trees", ("forecasting",), "P0 forecasting", None), ("deepar", ("forecasting",), "P0 forecasting", None),
    ("tft_nbeats_patchtst", ("forecasting",), "P1", None), ("chronos_timesfm_moirai", ("forecasting",), "P1 (foundation)", None),
    ("lof_matrix_profile_usad", ("anomaly_detection",), "P1", None),
    ("small_cnn_resnet_mobilenet", ("image_classification",), "P1", "core"), ("convnext_vit_dino", ("image_classification",), "P1", None),
    ("patchcore_padim", ("image_anomaly",), "P1", None), ("late_fusion", ("multimodal",), "P1/P2", None),
    ("nlp_detection_segmentation", ("nlp", "detection", "segmentation"), "P2", None),
]


def get(cid: str) -> Candidate:
    cid = ALIASES.get(cid, cid)
    for c in CANDIDATES:
        if c.id == cid:
            return c
    if any(o[0] == cid for o in ONGOING):
        raise KeyError(f"{cid} is an ongoing feature (not available in this engine yet)")
    raise KeyError(f"unknown candidate {cid}")


def compatible(c: Candidate, task: str, kind: str, deployable_only: bool = False) -> str | None:
    """None if the candidate can run on this study, else the SKIPPED reason."""
    if task not in c.tasks:
        return f"does not support {task}"
    if c.input_kind == "sequence_raw" and kind == "tabular":
        return "needs sequence windows"
    if kind == "tabular" and c.adapter == "deep":
        return "needs sequence windows"
    if deployable_only and c.id != "dummy" and not deployable(c, kind):
        return ("no SAI lowering for this family on these inputs yet (ongoing); deployable_only is set"
                + (" - window features are computed in Python, no MCU feature extractor yet" if c.deploy.get("sai") else ""))
    return c.available()


def deployable(c: Candidate, kind: str) -> bool:
    """SAI can compile this family on this input kind: raw-sequence models on windows; dense models only on
    tabular inputs (on sequences they read window features, which have no MCU implementation yet)."""
    if not c.deploy.get("sai"):
        return False
    return c.input_kind in ("sequence_raw", "auto") or kind == "tabular"


def capabilities() -> dict:
    return {"candidates": [c.info() for c in CANDIDATES],
            "ongoing": [{"id": i, "tasks": list(t), "phase": ph, "sai": sai, "status": "ongoing"} for i, t, ph, sai in ONGOING]}
