# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Foundation-model baselines (roadmap X4): pretrained models evaluated as candidates, separately labelled.

  tabpfn          TabPFN (Prior Labs): in-context tabular classification / regression. Weights need a one-time
                  licence acceptance (TABPFN_TOKEN or the cached token); without it the candidate is blocked with
                  that reason. Licence: Prior Labs terms - check them before commercial use.
  tabicl          TabICL: open tabular in-context learner (classification).
  chronos_bolt    Chronos-Bolt (Amazon, Apache-2.0): zero-shot probabilistic forecasting.

Rules from the spec: modes are recorded (zero-shot only here; fine-tuning is ongoing), the model id and the
downloaded weights' revision are recorded per trial, possible pretraining overlap with the evaluation data is
reported as *unknown*, and none of these is deployable on an MCU (they serve as baselines and as teachers for
distillation, roadmap X1)."""

from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np

from .base import Unsupported, file_hash, read_meta, write_meta

CHRONOS_MODEL = os.environ.get("SAI_AUTOML_CHRONOS_MODEL", "amazon/chronos-bolt-tiny")


def tabpfn_licence() -> str | None:
    if os.environ.get("TABPFN_TOKEN"):
        return None
    try:
        from tabpfn.settings import settings   # noqa: F401 - recent versions cache an accepted licence token
        home = Path.home() / ".cache" / "tabpfn"
        if home.exists() and any(home.rglob("*token*")):
            return None
    except Exception:                       # noqa: BLE001
        pass
    return ("blocked: TabPFN weights need a one-time licence acceptance at https://ux.priorlabs.ai "
            "(then set TABPFN_TOKEN)")


def chronos_available() -> str | None:
    """A registry `check` for chronos_bolt: None when it can run; the reason otherwise (offline and the weights not
    in the Hugging Face cache, or a local SAI_AUTOML_CHRONOS_MODEL path that does not exist)."""
    if Path(CHRONOS_MODEL).expanduser().is_absolute() or CHRONOS_MODEL.startswith("."):
        return None if Path(CHRONOS_MODEL).expanduser().exists() else \
            f"blocked: SAI_AUTOML_CHRONOS_MODEL {CHRONOS_MODEL} does not exist"
    if not any(os.environ.get(k, "").strip().lower() in ("1", "true", "yes")
               for k in ("SAI_AUTOML_OFFLINE", "HF_HUB_OFFLINE")):
        return None
    try:
        from huggingface_hub import try_to_load_from_cache
        hit = try_to_load_from_cache(CHRONOS_MODEL, "config.json")
        if isinstance(hit, str):
            return None
    except Exception:                       # noqa: BLE001
        pass
    return f"blocked: offline and the {CHRONOS_MODEL} weights are not cached"


class FoundationAdapter:
    """Tabular foundation models (fit = condition on the training set; predict = in-context inference)."""

    def __init__(self, family: str, classification: bool, n_classes: int = 0):
        self.family, self.classification, self.n_classes = family, classification, n_classes
        self.model = None

    def fit(self, train, valid, config: dict, budget: dict, callbacks=None) -> dict:
        X, y = train
        if len(X) > 10_000:
            idx = np.random.default_rng(int(budget.get("seed", 0))).choice(len(X), 10_000, replace=False)
            X, y = X[idx], y[idx]
        if self.family == "tabpfn":
            if self.classification:
                from tabpfn import TabPFNClassifier as M
            else:
                from tabpfn import TabPFNRegressor as M
            self.model = M(device=budget.get("device", "cpu"), n_estimators=int(config.get("n_estimators", 4)),
                           random_state=int(budget.get("seed", 0)))
        elif self.family == "tabicl":
            if not self.classification:
                raise Unsupported("TabICL is a classifier")
            from tabicl import TabICLClassifier as M
            self.model = M(random_state=int(budget.get("seed", 0)))
        else:
            raise Unsupported(f"unknown tabular foundation model {self.family}")
        self.model.fit(X, y)
        return {"params": None, "mode": "zero-shot (in-context)", "pretraining_overlap": "unknown"}

    def predict(self, X, *, output_kind: str = "auto"):
        if self.classification:
            p = self.model.predict_proba(X)
            classes = list(getattr(self.model, "classes_", range(p.shape[1])))
            if self.n_classes and len(classes) != self.n_classes:
                full = np.zeros((len(X), self.n_classes))
                for j, c in enumerate(classes):
                    full[:, int(c)] = p[:, j]
                p = full
            return p
        if output_kind == "probabilities":
            raise Unsupported("a regressor has no probabilities")
        return np.asarray(self.model.predict(X), np.float64)

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "model.pkl").write_bytes(pickle.dumps(self.model, protocol=5))
        meta = {"adapter": "foundation", "family": self.family, "sha256": file_hash(path / "model.pkl")}
        write_meta(path, meta)
        return meta

    def load(self, path):
        meta = read_meta(path)
        if file_hash(Path(path) / "model.pkl") != meta["sha256"]:
            raise RuntimeError("checkpoint hash mismatch; refusing to load it")
        self.model = pickle.loads((Path(path) / "model.pkl").read_bytes())


class FoundationForecaster:
    """Chronos-Bolt zero-shot: quantile forecasts from the context alone (covariates are ignored, stated)."""

    def __init__(self, family: str, horizon: int, qlevels):
        self.family, self.H, self.q = family, horizon, tuple(qlevels)
        self.pipe, self.meta = None, {}

    def _load(self):
        if self.pipe is None:
            try:
                from chronos import BaseChronosPipeline
            except ImportError:
                raise Unsupported("blocked: install chronos-forecasting") from None
            try:
                self.pipe = BaseChronosPipeline.from_pretrained(CHRONOS_MODEL, device_map="cpu")
            except Exception as e:            # noqa: BLE001 - offline, missing or unreadable weights: a clean reason
                raise Unsupported(f"blocked: the {CHRONOS_MODEL} weights are not available ({type(e).__name__}: "
                                  f"{str(e)[:200]}); download them once or set SAI_AUTOML_CHRONOS_MODEL to a local "
                                  "copy") from None
            self.meta = {"model_id": CHRONOS_MODEL, "mode": "zero-shot", "pretraining_overlap": "unknown",
                         "revision": getattr(getattr(self.pipe, "model", None), "config", None).__dict__.get("_commit_hash")
                         if getattr(getattr(self.pipe, "model", None), "config", None) is not None else None}

    def fit(self, b, valid, config: dict, budget: dict, callbacks=None) -> dict:
        self._load()
        return {"params": None, **self.meta, "note": "zero-shot: no training; covariates are not used"}

    def predict(self, b):
        import torch
        self._load()
        if not len(b):
            return np.zeros((0, self.H)), None
        ctx = torch.tensor(b.y_ctx, dtype=torch.float32)
        q, mean = self.pipe.predict_quantiles(ctx, prediction_length=self.H, quantile_levels=list(self.q))
        q = q.numpy().astype(np.float64)
        mid = min(range(len(self.q)), key=lambda j: abs(self.q[j] - 0.5))
        return q[:, :, mid], np.sort(q, axis=2)

    def save(self, path):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "model.json").write_text(__import__("json").dumps({"model_id": CHRONOS_MODEL, **self.meta}, default=str))
        meta = {"adapter": "foundation_forecast", "family": self.family, "sha256": file_hash(path / "model.json")}
        write_meta(path, meta)
        return meta

    def load(self, path):
        meta = read_meta(path)
        if file_hash(Path(path) / "model.json") != meta["sha256"]:
            raise RuntimeError("checkpoint hash mismatch; refusing to load it")
        self._load()
