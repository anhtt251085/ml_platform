# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""A custom model for the plugin test: nearest class mean (classification) / mean of the k nearest (regression).
Any package can provide such a class and name it in a study config as `adapter: "module:Class"`."""

import json
from pathlib import Path

import numpy as np


class NearestMean:
    def __init__(self, task, n_classes, classification, causal):
        self.classification, self.n_classes, self.state = classification, n_classes, None

    def fit(self, train, valid, config, budget, callbacks=None):
        X, y = np.asarray(train[0], np.float64), np.asarray(train[1])
        if self.classification:
            self.state = {"means": [X[y == c].mean(0).tolist() if (y == c).any() else [0.0] * X.shape[1]
                                    for c in range(self.n_classes)], "scale": float(config.get("scale", 1.0))}
        else:
            self.state = {"X": X.tolist(), "y": y.tolist(), "k": int(config.get("k", 5))}
        return {"params": 0}

    def predict(self, X, *, output_kind="auto"):
        X = np.asarray(X, np.float64)
        if self.classification:
            d = np.stack([((X - np.asarray(m)) ** 2).sum(1) for m in self.state["means"]], 1)
            z = -d * self.state["scale"]
            z -= z.max(1, keepdims=True)
            p = np.exp(z)
            return p / p.sum(1, keepdims=True)
        if output_kind == "probabilities":
            raise ValueError("a regressor has no probabilities")
        A, y = np.asarray(self.state["X"]), np.asarray(self.state["y"])
        d = ((X[:, None, :] - A[None]) ** 2).sum(2)
        idx = np.argsort(d, 1)[:, :self.state["k"]]
        return y[idx].mean(1)

    def save(self, path):
        from sai_automl.adapters.base import file_hash, write_meta
        Path(path).mkdir(parents=True, exist_ok=True)
        (Path(path) / "state.json").write_text(json.dumps(self.state))
        meta = {"adapter": "custom", "sha256": file_hash(Path(path) / "state.json")}
        write_meta(path, meta)
        return meta

    def load(self, path):
        self.state = json.loads((Path(path) / "state.json").read_text())
