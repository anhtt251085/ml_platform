# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""ROCKET (Dempster, Petitjean and Webb, 2020) in NumPy: random dilated convolutional kernels, two features per
kernel (proportion of positive values and max), ridge classifier / regressor with cross-validated alpha.
MiniRocket (Dempster, Schmidt and Webb, 2021): 84 fixed length-9 kernels (weights -1 / 2), several dilations,
biases fitted from training data, PPV features only: about 10x less work per feature than ROCKET.

Added because the public benchmark showed it: on small UCR datasets (ECGFiveDays: 23 training series) ROCKET
reached macro-F1 1.0 where the deep candidates of a short budget reached 0.40. Research candidate for now (the PPV
pooling has no SAI lowering); classification and regression on raw windows [N, C, T]."""

from __future__ import annotations

import json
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


TAPS = [(a, b, c) for a in range(9) for b in range(a + 1, 9) for c in range(b + 1, 9)]     # the 84 kernels
PHI = (np.sqrt(5.0) + 1) / 2


def _conv9(x: np.ndarray, d: int, pad: int, taps) -> np.ndarray:
    """MiniRocket kernel on x [N, T] at dilation d, zero padding pad: 3 * (sum of the three taps) - sum of all 9,
    i.e. weights 2 at the taps and -1 elsewhere. The C front end evaluates the same expression in the same order."""
    N, T = x.shape
    xp = np.pad(x, ((0, 0), (pad, pad))) if pad else x
    outs = T + 2 * pad - 8 * d
    if outs < 1:
        return np.zeros((N, 0))
    sl = [xp[:, i * d:i * d + outs] for i in range(9)]
    return 3.0 * (sl[taps[0]] + sl[taps[1]] + sl[taps[2]]) - sum(sl)


def minirocket_fit(X: np.ndarray, n_features: int, seed: int) -> dict:
    """Fit MiniRocket's parameters on training windows [N, C, T]: dilations, per (dilation, kernel) unit a channel
    subset, padding and biases (quantiles of the unit's output on one random training window, at low-discrepancy
    quantile levels). Returns JSON-able tables, the same ones the C front end reads."""
    X = np.asarray(X, np.float64)
    N, C, T = X.shape
    if T < 9:
        raise Unsupported("MiniRocket needs windows of at least 9 samples")
    rng = np.random.default_rng(seed)
    per_k = max(1, int(n_features) // 84)
    n_dil = min(per_k, 32)
    max_exp = np.log2(max(1.0, (T - 1) / 8))
    dil, cnt = np.unique(np.floor(2.0 ** np.linspace(0, max_exp, n_dil)).astype(int), return_counts=True)
    cnt = (cnt * (per_k / n_dil)).astype(int)
    i = 0
    while cnt.sum() < per_k:
        cnt[i % len(cnt)] += 1
        i += 1
    units, q_i = [], 0
    for di, (d, nb) in enumerate(zip(dil.tolist(), cnt.tolist())):
        for ki, taps in enumerate(TAPS):
            pad = 4 * d if (di + ki) % 2 == 0 else 0
            nc = int(np.clip(2 ** rng.uniform(0, np.log2(min(C, 9) + 1)), 1, C))
            chs = sorted(int(c) for c in rng.choice(C, nc, replace=False))
            ex = X[int(rng.integers(N)), chs].sum(0)[None]
            out = _conv9(ex, d, pad, taps)[0]
            qs = [((q_i + j + 1) * PHI) % 1 for j in range(nb)]
            q_i += nb
            b = np.quantile(out, qs).tolist() if out.size else [0.0] * nb
            units.append({"dilation": int(d), "pad": int(pad), "taps": list(taps), "channels": chs,
                          "biases": [float(v) for v in b]})
    return {"type": "minirocket", "n_features": sum(len(u["biases"]) for u in units), "units": units}


def minirocket_transform(X: np.ndarray, params: dict) -> np.ndarray:
    X = np.asarray(X, np.float32)
    N = X.shape[0]
    F = np.empty((N, params["n_features"]), np.float32)
    j = 0
    for u in params["units"]:
        x = X[:, u["channels"]].sum(1, dtype=np.float32)
        out = _conv9(x, u["dilation"], u["pad"], u["taps"])
        for b in u["biases"]:
            F[:, j] = (out > np.float32(b)).mean(1) if out.shape[1] else 0.0
            j += 1
    return F


class RocketAdapter:
    def __init__(self, classification: bool, n_classes: int = 0, family: str = "rocket"):
        self.classification, self.n_classes, self.family = classification, n_classes, family
        self.state = None

    def _features(self, X):
        if self.state.get("minirocket"):
            return minirocket_transform(X, self.state["minirocket"])
        return _features(X, self.state["kernels"])

    def fit(self, train, valid, config: dict, budget: dict, callbacks=None) -> dict:
        from sklearn.linear_model import RidgeClassifierCV, RidgeCV
        from sklearn.preprocessing import StandardScaler
        X, y = np.asarray(train[0]), np.asarray(train[1])
        if X.ndim != 3:
            raise Unsupported("ROCKET reads windows [N, C, T]")
        if self.family == "minirocket":
            mr = minirocket_fit(X, int(config.get("features", 840)), int(budget.get("seed", 0)))
            self.state = {"minirocket": mr}
            F = minirocket_transform(X, mr)
            ks = None
        else:
            ks = _kernels(int(config.get("kernels", 2000)), X.shape[1], X.shape[2], int(budget.get("seed", 0)))
            self.state = {"kernels": ks}
            F = _features(X, ks)
        sc = StandardScaler().fit(F)
        alphas = np.logspace(-3, 3, 10)
        m = (RidgeClassifierCV(alphas=alphas) if self.classification else RidgeCV(alphas=alphas)).fit(sc.transform(F), y)
        self.state.update(scaler=sc, model=m)
        if callbacks:
            callbacks(step=1, fidelity=1.0)
        return {"params": int(F.shape[1] * (self.n_classes or 1))}

    def predict(self, X, *, output_kind: str = "auto"):
        F = self.state["scaler"].transform(self._features(X))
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
        if self.state.get("minirocket"):           # the C front end's tables, readable without unpickling
            sc = self.state["scaler"]              # + the per-feature standardisation the head was trained with
            (path / "frontend.json").write_text(json.dumps({**self.state["minirocket"], "standardize": {
                "mean": [float(v) for v in sc.mean_], "scale": [float(v) for v in sc.scale_]}}))
        meta = {"adapter": "rocket", "family": self.family, "sha256": file_hash(path / "model.pkl")}
        write_meta(path, meta)
        return meta

    def load(self, path: Path):
        meta = read_meta(path)
        f = Path(path) / "model.pkl"
        if file_hash(f) != meta["sha256"]:
            raise RuntimeError("checkpoint hash mismatch; refusing to load it")
        self.state = pickle.loads(f.read_bytes())
