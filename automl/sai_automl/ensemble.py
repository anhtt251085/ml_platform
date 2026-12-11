# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Resource-aware post-hoc ensembles (roadmap X2).

Greedy forward selection with replacement (Caruana et al., 2004) on the out-of-fold predictions of the leaderboard
models: at each step add the member that most improves the primary metric of the averaged prediction, but only if
the ensemble's *combined* resources still meet the constraints (the deployment profiler's combine(), e.g. SAI
multi-model with a shared workspace; otherwise a conservative sum). The selection uses development predictions
only; the sealed test set is never seen.

Members must share the front end (window, decimation): the ensemble reads one input window."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def combine(reports: list, profiler=None) -> dict | None:
    """Resources of several models deployed together: per target, the profiler's combine() or the sum."""
    if not reports or any(not r for r in reports):
        return None
    targets = set.intersection(*[{k for k, v in r.items() if isinstance(v, dict) and k != "error"} for r in reports])
    out = {}
    for t in sorted(targets):
        reps = [r[t] for r in reports]
        if profiler is not None and hasattr(profiler, "combine"):
            out[t] = profiler.combine(reps)
            continue
        c = {"evidence": {}}
        for k in ("ram_bytes", "flash_bytes", "latency_ms", "params"):
            vals = [x.get(k) for x in reps]
            c[k] = None if any(v is None for v in vals) else sum(vals)
            c["evidence"][k] = "sum of members (conservative)" if c[k] is not None else "unknown"
        out[t] = c
    return out


def _finite(v):
    """A metric value usable for ranking: None when undefined or NaN / infinite (a member whose out-of-fold
    predictions are NaN never seeds or joins the ensemble; NaN compares false against everything)."""
    if v is None:
        return None
    try:
        return v if np.isfinite(float(v)) else None
    except (TypeError, ValueError):
        return None


def caruana(preds: dict, y, score, better, size: int, max_members: int, feasible=None) -> dict:
    """preds: {member: OOF prediction aligned with y}; score(pred) -> primary; better(a, b) -> a better than b;
    feasible(set_of_members) -> bool. Returns {weights: {member: count}, primary, history}."""
    keys = list(preds)
    vals = {k: _finite(score(preds[k])) for k in keys}
    ok = [k for k in keys if vals[k] is not None and (feasible is None or feasible({k}))]
    if not ok:
        return {"weights": {}, "primary": None, "history": []}
    start = ok[0]
    for k in ok[1:]:
        if better(vals[k], vals[start]):
            start = k
    counts, total = {start: 1}, np.asarray(preds[start], np.float64).copy()
    hist = [{"step": 1, "add": start, "primary": vals[start]}]
    best = (vals[start], dict(counts))
    for step in range(2, size + 1):
        n = sum(counts.values())
        cand = None
        for k in ok:
            members = set(counts) | {k}
            if len(members) > max_members or (feasible is not None and not feasible(members)):
                continue
            v = _finite(score((total + np.asarray(preds[k], np.float64)) / (n + 1)))
            if v is not None and (cand is None or better(v, cand[1])):
                cand = (k, v)
        if cand is None:
            break
        k, v = cand
        counts[k] = counts.get(k, 0) + 1
        total += np.asarray(preds[k], np.float64)
        hist.append({"step": step, "add": k, "primary": v})
        if better(v, best[0]):
            best = (v, dict(counts))
    return {"weights": best[1], "primary": best[0], "history": hist}


def cross_fitted(preds: dict, y, cells: np.ndarray, metric, better, size: int, max_members: int,
                 feasible=None) -> dict | None:
    """Honest score of the greedy ensemble: the (seed, fold) cells are split in two halves by fold (alternate
    folds); the weights are fitted (caruana) on one half and the blend is scored on the other, and vice versa.
    metric(pred, idx, y) -> primary on y[idx]. Returns {primary: mean over all scored cells, cells: [per-cell
    values], weights: [weights of each half]} or None when there are not two folds to cross-fit on."""
    y = np.asarray(y)
    folds = sorted(set(cells[:, 1].tolist()), key=lambda f: (len(str(f)), str(f)))
    if len(folds) < 2:
        return None
    a = np.isin(cells[:, 1], folds[0::2])
    vals, wts = [], []
    for fit_m, sc_m in ((a, ~a), (~a, a)):
        fi, si = np.flatnonzero(fit_m), np.flatnonzero(sc_m)
        yf, ys = y[fi], y[si]
        sc_fit, _ = cell_score(lambda p, i, yy=yf: metric(p, i, yy), cells[fi])
        out = caruana({k: np.asarray(v)[fi] for k, v in preds.items()}, yf, sc_fit, better, size, max_members, feasible)
        if not out["weights"]:
            return None
        w = out["weights"]
        wts.append(w)
        blend = sum(np.asarray(preds[m], np.float64)[si] * c for m, c in w.items()) / sum(w.values())
        _, idx = cell_score(lambda p, i: None, cells[si])
        vals += [v for v in (metric(blend[i], i, ys) for i in idx) if v is not None]
    if not vals:
        return None
    return {"primary": float(np.mean(vals)), "cells": vals, "weights": wts,
            "rule": "weights fitted on alternate folds, scored on the others (2-way cross-fit)"}


class Passthrough:
    """The ensemble's 'pipeline': every member transforms the examples with its own fold-local pipeline."""
    view, bands, state = "ensemble", None, {}

    def transform(self, ex):
        return ex


class EnsembleModel:
    def __init__(self, members: list):
        members = list(members)                # [(adapter, pipeline, weight)]
        if not members:
            raise ValueError("an ensemble needs at least one member")
        ws = [float(w) for _, _, w in members]
        if not all(np.isfinite(w) and w >= 0 for w in ws) or sum(ws) <= 0:
            raise ValueError(f"ensemble weights must be finite, non-negative and not all zero (got {ws})")
        self.members = members

    def predict(self, ex, output_kind: str = "auto"):
        tot, wsum = None, 0.0
        for ad, pipe, w in self.members:
            p = np.asarray(ad.predict(pipe.transform(ex), output_kind=output_kind), np.float64) * w
            tot = p if tot is None else tot + p
            wsum += w
        return tot / wsum


def load_oof(path: Path, key: str = "pred") -> dict:
    """{(seed, example id): (prediction, y, group, fold, time)} of a trial's out-of-fold predictions, every seed."""
    o = json.loads(Path(path).read_text())
    k = key if o.get(key) else "pred"
    tm = o.get("time") or [None] * len(o["id"])
    return {(s, eid): (o[k][i], o["y"][i], o["group"][i], o["fold"][i], tm[i])
            for i, (eid, s) in enumerate(zip(o["id"], o["seed"]))}


def cell_score(metric, cells: np.ndarray):
    """The trial's own estimator: mean over (seed, fold) cells of the metric on that cell's examples, so a blend
    and a single model are compared exactly as the leaderboard compares trials."""
    keys = sorted(set(map(tuple, cells.tolist())))
    idx = [np.flatnonzero((cells == np.asarray(k)).all(1)) for k in keys]

    def score(p):
        vals = [metric(p[i], i) for i in idx]
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None
    return score, idx
