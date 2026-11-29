# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Estimator-style API: the engine from any Python application, on numpy arrays or data frames.

    from sai_automl import AutoML
    aml = AutoML("tabular_classification", study="churn_v1", preset="standard", root="runs")
    aml.fit(data=df, target="churned", entity="customer_id")           # or aml.fit(X, y, groups=...)
    aml.leaderboard(); aml.freeze(); aml.evaluate()                      # sealed test, once
    aml.predict(new_df)                                                  # frozen, refitted model (+ calibration)

Every study option of the YAML schema can be passed as a keyword (nested dicts merge into the defaults):
    AutoML("sequence_regression", data={"window": 64, "hop": 16}, protocol={"seeds": [1, 2, 3]},
           search={"sampler": "tpe", "scheduler": "asha"}, deployment={"profiler": "host"})
The same leakage policy, sealed test and reporting apply as for `automl run study.yaml`."""

from __future__ import annotations

import copy
import uuid

import numpy as np

from . import config as C
from . import data as D


class AutoML:
    def __init__(self, task: str, study: str | None = None, root: str = "runs", preset: str = "smoke",
                 models="auto", **options):
        self.task, self.root = task, root
        self.study_name = study or f"study_{uuid.uuid4().hex[:8]}"
        self.options = {"search": {"preset": preset}, "models": models, **copy.deepcopy(options)}
        self.study = None

    def _config(self, data_cfg: dict) -> dict:
        cfg = {"schema_version": 1, "study": self.study_name, "task": self.task}
        for k, v in self.options.items():
            cfg[k] = v
        cfg["data"] = {**data_cfg, **(self.options.get("data") or {})}
        return C.validate(cfg)

    def fit(self, X=None, y=None, *, data=None, target: str | None = None, groups=None, entity: str | None = None,
            time: str | None = None, features: list | None = None, feature_names: list | None = None,
            classes: list | None = None, executor=None):
        """X [N, F] (tabular) or [N, C, T] (windows) with y; or `data` (data frame / column dict) with `target`
        and optional entity / time / features columns (long-format sequences, forecasting)."""
        from .study import Study
        if data is not None:
            if not target:
                raise ValueError("give target= with data=")
            handle = {"columns": D.frame_to_columns(data), "name": "data frame"}
            dc = {"handle": True, "target": target, "entity": entity, "time": time, "features": features}
            dc = {k: v for k, v in dc.items() if v is not None}
        else:
            if X is None or y is None:
                raise ValueError("give X and y, or data= and target=")
            handle = {"X": np.asarray(X), "y": np.asarray(y), "name": "arrays"}
            if groups is not None:
                handle["groups"] = np.asarray(groups)
            if feature_names is not None:
                handle["feature_names"] = list(feature_names)
            if classes is not None:
                handle["classes"] = list(classes)
            dc = {"handle": True}
        self.study = Study.create(self._config(dc), self.root, handle=handle)
        self.study.run(executor)
        return self

    def _need(self):
        if self.study is None:
            raise RuntimeError("call fit() first")
        return self.study

    def leaderboard(self):
        return self._need().leaderboard()

    def status(self):
        return self._need().status()

    def freeze(self, trial: int | None = None):
        return self._need().freeze(trial)

    def evaluate(self):
        """Open the sealed test set (once) for the frozen selection."""
        return self._need().evaluate_sealed()

    def predict(self, X=None, *, data=None, proba: bool = False):
        st = self._need()
        if not (st.dir / "selection_manifest.json").exists():
            st.freeze()
        return st.predict(X=X, columns=D.frame_to_columns(data) if data is not None else None, proba=proba)

    def export(self, fmt: str = "onnx"):
        return self._need().export(fmt)
