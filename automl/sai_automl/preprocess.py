# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Examples and fold-local preprocessing (spec section 5).

Examples are built from a set of row indices *after* the split: for long-format sequences, windows are cut inside
each entity (sorted by time) from that partition's rows only, so no window spans two partitions, and the target is
the value at the window's last step (causal: what the device knows at that moment).

Every learned transformation (imputation medians, scaling, category vocabularies, window feature scaling) is
fitted on the training partition of a fold and only applied to its validation partition. The fitted state is a
plain dict (inspectable, saved with the model, verified by tests)."""

from __future__ import annotations

import numpy as np

from .data import Dataset


class Examples:
    """Model-ready examples of one partition with stable ids (no row-order joins)."""

    def __init__(self, X, y, ids, groups, weight=None, cat=None, times=None):
        self.X, self.y, self.ids, self.groups, self.weight, self.cat, self.times = X, y, ids, groups, weight, cat, times

    def __len__(self):
        return len(self.y)


def build(ds: Dataset, rows: np.ndarray, cfg: dict) -> Examples:
    rows = np.asarray(rows, np.int64)
    if ds.kind == "tabular":
        num = ds.numeric_matrix(rows).astype(np.float64)
        cat = {c: ds.columns[c][rows].astype(str) for c in ds.categorical if c in ds.features}
        g = ds.entity[rows] if ds.entity is not None else None
        return Examples(num, ds.target[rows], np.array([f"r{i}" for i in rows], dtype=object), g,
                        ds.weight[rows] if ds.weight is not None else None, cat,
                        ds.time[rows] if ds.time is not None else None)
    if ds.kind == "sequence_windows":
        g = ds.entity[rows] if ds.entity is not None else None
        return Examples(ds.windows[rows].astype(np.float32), ds.target[rows],
                        np.array([f"w{i}" for i in rows], dtype=object), g)
    # sequence_long: windows inside each entity (and run) after the split
    W, hop = int(cfg["data"]["window"]), int(cfg["data"]["hop"])
    ent = ds.entity[rows]
    run = ds.run[rows] if ds.run is not None else np.array([""] * len(rows), dtype=object)
    t = ds.time[rows] if ds.time is not None else rows.astype(np.float64)
    chans = np.stack([ds.columns[c][rows].astype(np.float32) for c in ds.features])   # [C, n]
    Xs, ys, ids, gs, ts = [], [], [], [], []
    keys = sorted(set(zip(ent.tolist(), run.tolist())))
    for e, r in keys:
        m = np.flatnonzero((ent == e) & (run == r))
        m = m[np.argsort(t[m], kind="stable")]
        for s in range(0, len(m) - W + 1, hop):
            seg = m[s:s + W]
            Xs.append(chans[:, seg])
            ys.append(ds.target[rows[seg[-1]]])
            ids.append(f"{e}|{r}|{t[seg[-1]]:g}")
            gs.append(e)
            ts.append(t[seg[-1]])
    if not Xs:
        return Examples(np.zeros((0, len(ds.features), W), np.float32), ds.target[:0], np.array([], dtype=object),
                        np.array([], dtype=object))
    X = np.stack(Xs).astype(np.float32)
    if not np.isfinite(X).all():
        X = np.nan_to_num(X)              # missing samples inside a window: zero after scaling (masking is ongoing)
    return Examples(X, np.asarray(ys), np.array(ids, dtype=object), np.array(gs, dtype=object),
                    times=np.asarray(ts))


# ---- window features for classical models -------------------------------------------------------------------
def window_features(X: np.ndarray, bands: int = 4) -> tuple[np.ndarray, list[str]]:
    """Per channel: mean, std, min, max, rms, peak-to-peak, slope, last value, spectral band energies (causal:
    the whole window is the past)."""
    N, C, T = X.shape
    t = (np.arange(T) - (T - 1) / 2) / max(1, T)
    feats, names = [], []
    spec = np.abs(np.fft.rfft(X - X.mean(2, keepdims=True), axis=2)) ** 2
    edges = np.linspace(1, spec.shape[2], bands + 1).astype(int)
    for c in range(C):
        x = X[:, c, :].astype(np.float64)
        f = [x.mean(1), x.std(1), x.min(1), x.max(1), np.sqrt((x ** 2).mean(1)), np.ptp(x, 1),
             (x * t).sum(1) / max(1e-9, (t ** 2).sum()), x[:, -1]]
        names += [f"c{c}_{n}" for n in ("mean", "std", "min", "max", "rms", "p2p", "slope", "last")]
        for b in range(bands):
            f.append(np.log1p(spec[:, c, edges[b]:max(edges[b] + 1, edges[b + 1])].sum(1)))
            names.append(f"c{c}_band{b}")
        feats += f
    return np.stack(feats, 1), names


# ---- fold-local pipeline ----------------------------------------------------------------------------------------
class Pipeline:
    """fit(train examples) -> state; transform(examples) -> model input. `view` = 'table' (classical models: the
    tabular matrix, or window features for sequences) or 'sequence' (deep sequence models: [N, C, T])."""

    def __init__(self, view: str):
        self.view = view
        self.state: dict = {}

    def _table(self, ex: Examples) -> np.ndarray:
        return window_features(ex.X)[0] if ex.X.ndim == 3 else ex.X

    def fit(self, ex: Examples) -> "Pipeline":
        if self.view == "sequence":
            if ex.X.ndim != 3:
                raise ValueError("sequence models need sequence examples")
            m = ex.X.mean(axis=(0, 2))
            s = ex.X.std(axis=(0, 2))
            self.state = {"mean": m.tolist(), "std": np.where(s < 1e-8, 1.0, s).tolist()}
            return self
        Xn = self._table(ex)
        med = np.nanmedian(Xn, 0) if len(Xn) else np.zeros(Xn.shape[1])
        med = np.where(np.isfinite(med), med, 0.0)
        Xi = np.where(np.isnan(Xn), med, Xn)
        mu, sd = Xi.mean(0), Xi.std(0)
        cats = {}
        for c, v in (ex.cat or {}).items():
            vals, cnt = np.unique(v, return_counts=True)
            cats[c] = [str(x) for x, n in sorted(zip(vals, cnt), key=lambda z: -z[1])[:50]]
        self.state = {"median": med.tolist(), "mean": mu.tolist(), "std": np.where(sd < 1e-12, 1.0, sd).tolist(),
                      "categories": cats}
        return self

    def transform(self, ex: Examples) -> np.ndarray:
        st = self.state
        if self.view == "sequence":
            m = np.asarray(st["mean"], np.float32)[None, :, None]
            s = np.asarray(st["std"], np.float32)[None, :, None]
            return ((ex.X - m) / s).astype(np.float32)
        Xn = self._table(ex)
        med = np.asarray(st["median"])
        Xi = np.where(np.isnan(Xn), med, Xn)
        out = [(Xi - np.asarray(st["mean"])) / np.asarray(st["std"])]
        for c, vocab in st["categories"].items():
            v = ex.cat[c]
            oh = np.zeros((len(v), len(vocab) + 1))
            lut = {x: i for i, x in enumerate(vocab)}
            for i, x in enumerate(v):
                oh[i, lut.get(str(x), len(vocab))] = 1.0          # last column: unseen category
            out.append(oh)
        return np.concatenate(out, 1).astype(np.float32)
