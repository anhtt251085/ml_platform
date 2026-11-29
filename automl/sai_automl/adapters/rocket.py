# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""ROCKET (Dempster, Petitjean and Webb, 2020) in NumPy: random dilated convolutional kernels, two features per
kernel (proportion of positive values and max), ridge classifier / regressor with cross-validated alpha.

Added because the public benchmark showed it: on small UCR datasets (ECGFiveDays: 23 training series) ROCKET
reached macro-F1 1.0 where the deep candidates of a short budget reached 0.40. Research candidate for now (the PPV
pooling has no SAI lowering); classification and regression on raw windows [N, C, T]."""

from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np

from .base import Unsupported, file_hash, read_meta, write_meta, softmax


def _kernels(n: int, C: int, T: int, seed: int) -> list:
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        L = int(rng.choice([7, 9, 11]))
        w = rng.normal(0, 1, L)
        w -= w.mean()
        A = int(2 ** rng.uniform(0, np.log2(max(1.0, (T - 1) / (L - 1)))))
        pad = ((L - 1) * A) // 2 if rng.integers(2) else 0
        ch = rng.choice(C, size=int(rng.integers(1, C + 1)) if C > 1 else 1, replace=False)
        out.append((w, float(rng.uniform(-1, 1)), A, pad, ch))
    return out


def _features(X: np.ndarray, ks: list) -> np.ndarray:
    X = np.asarray(X, np.float64)
    N, C, T = X.shape
    F = np.empty((N, 2 * len(ks)))
    for j, (w, b, A, pad, ch) in enumerate(ks):
        x = X[:, ch].sum(1)                                   # channels summed (multivariate ROCKET)
        if pad:
            x = np.pad(x, ((0, 0), (pad, pad)))
        L = len(w)
        span = (L - 1) * A
        Tn = x.shape[1] - span
        if Tn < 1:
            F[:, 2 * j:2 * j + 2] = 0.0
            continue
        acc = np.full((N, Tn), b)
        for i in range(L):
            acc += w[i] * x[:, i * A:i * A + Tn]
        F[:, 2 * j] = (acc > 0).mean(1)
        F[:, 2 * j + 1] = acc.max(1)
    return F


class RocketAdapter:
    def __init__(self, classification: bool, n_classes: int = 0):
        self.classification, self.n_classes = classification, n_classes
        self.state = None

    def fit(self, train, valid, config: dict, budget: dict, callbacks=None) -> dict:
        from sklearn.linear_model import RidgeClassifierCV, RidgeCV
        from sklearn.preprocessing import StandardScaler
        X, y = np.asarray(train[0]), np.asarray(train[1])
        if X.ndim != 3:
            raise Unsupported("ROCKET reads windows [N, C, T]")
        ks = _kernels(int(config.get("kernels", 2000)), X.shape[1], X.shape[2], int(budget.get("seed", 0)))
        F = _features(X, ks)
        sc = StandardScaler().fit(F)
        alphas = np.logspace(-3, 3, 10)
        m = (RidgeClassifierCV(alphas=alphas) if self.classification else RidgeCV(alphas=alphas)).fit(sc.transform(F), y)
        self.state = {"kernels": ks, "scaler": sc, "model": m}
        if callbacks:
            callbacks(step=1, fidelity=1.0)
        return {"params": int(F.shape[1] * (self.n_classes or 1))}

    def predict(self, X, *, output_kind: str = "auto"):
        F = self.state["scaler"].transform(_features(X, self.state["kernels"]))
        m = self.state["model"]
        if self.classification:
            d = m.decision_function(F)
            if d.ndim == 1:
                d = np.stack([-d, d], 1)
            full = np.full((len(F), self.n_classes), -1e9)
            for j, c in enumerate(m.classes_):
                full[:, int(c)] = d[:, j]
            return softmax(full * 3.0)                       # ridge scores -> pseudo-probabilities
        if output_kind == "probabilities":
            raise Unsupported("a regressor has no probabilities")
        return np.asarray(m.predict(F), np.float64)

    def save(self, path: Path) -> dict:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        (path / "model.pkl").write_bytes(pickle.dumps(self.state, protocol=5))
        meta = {"adapter": "rocket", "sha256": file_hash(path / "model.pkl")}
        write_meta(path, meta)
        return meta

    def load(self, path: Path):
        meta = read_meta(path)
        f = Path(path) / "model.pkl"
        if file_hash(f) != meta["sha256"]:
            raise RuntimeError("checkpoint hash mismatch; refusing to load it")
        self.state = pickle.loads(f.read_bytes())
