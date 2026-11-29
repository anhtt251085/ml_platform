# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Metrics (spec section 9), numpy only. An undefined metric is {"value": None, "reason": ...}, never 0.

RUL score: the asymmetric scoring function of the PHM08 / C-MAPSS challenge, d = predicted - true,
s = sum(exp(-d / 13) - 1) for d < 0 (early), sum(exp(d / 10) - 1) for d >= 0 (late); reported as the mean per
example so it does not grow with the test size (the sum is reported alongside)."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np


def _undef(reason):
    return {"value": None, "reason": reason}


def classification(y: np.ndarray, proba: np.ndarray, n_classes: int) -> dict:
    y = np.asarray(y, np.int64)
    pred = proba.argmax(1)
    k = n_classes
    cm = np.zeros((k, k), np.int64)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    support = cm.sum(1)
    rec = np.divide(cm.diagonal(), support, out=np.zeros(k), where=support > 0)
    pp = cm.sum(0)
    prec = np.divide(cm.diagonal(), pp, out=np.zeros(k), where=pp > 0)
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros(k), where=(prec + rec) > 0)
    present = support > 0
    out = {"n": int(len(y)), "accuracy": float((pred == y).mean()) if len(y) else None,
           "balanced_accuracy": float(rec[present].mean()) if present.any() else None,
           "macro_f1": float(f1[present].mean()) if present.any() else None,
           "confusion": cm.tolist(), "per_class_count": support.tolist()}
    eps = 1e-12
    out["log_loss"] = float(-np.mean(np.log(np.clip(proba[np.arange(len(y)), y], eps, 1)))) if len(y) else None
    onehot = np.eye(k)[y]
    out["brier"] = float(np.mean(np.sum((proba - onehot) ** 2, 1))) if len(y) else None
    if present.sum() < 2:
        out["auroc"] = _undef("a single class in the evaluated data")
    else:
        aucs = [_auc(y == c, proba[:, c]) for c in range(k) if 0 < support[c] < len(y)]
        out["auroc"] = float(np.mean(aucs)) if aucs else _undef("no class with both positives and negatives")
    return out


def _auc(pos: np.ndarray, score: np.ndarray) -> float:
    order = np.argsort(score, kind="mergesort")
    s = score[order]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):                      # average ranks for ties
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2 + 1
        i = j + 1
    r = np.empty(len(s))
    r[order] = ranks
    npos, nneg = pos.sum(), (~pos).sum()
    return float((r[pos].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def regression(y: np.ndarray, pred: np.ndarray, rul: bool = False) -> dict:
    y, pred = np.asarray(y, np.float64), np.asarray(pred, np.float64)
    if not len(y):
        return {"n": 0, "rmse": None, "mae": None}
    e = pred - y
    out = {"n": int(len(y)), "rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))),
           "median_ae": float(np.median(np.abs(e)))}
    var = float(np.var(y))
    out["r2"] = float(1 - np.mean(e ** 2) / var) if var > 0 else _undef("constant target")
    if rul:
        s = np.where(e < 0, np.exp(-e / 13.0) - 1, np.exp(e / 10.0) - 1)
        out["rul_score"] = float(s.mean())
        out["rul_score_sum"] = float(s.sum())
        out["rul_score_formula"] = "d=pred-true; exp(-d/13)-1 if d<0 else exp(d/10)-1; mean over examples"
    return out


def compute(task: str, y, pred, n_classes: int = 0, rul: bool = False) -> dict:
    return classification(y, pred, n_classes) if task.endswith("classification") else regression(y, pred, rul)


def value(m: dict, name: str):
    v = m.get(name)
    return v.get("value") if isinstance(v, dict) else v


def per_group(task: str, y, pred, groups, primary: str, n_classes: int = 0, rul: bool = False) -> dict:
    if groups is None:
        return {}
    out = {}
    for g in sorted(set(np.asarray(groups).tolist()), key=str):
        m = np.asarray(groups) == g
        out[str(g)] = {"n": int(m.sum()), primary: value(compute(task, np.asarray(y)[m], np.asarray(pred)[m], n_classes, rul), primary)}
    return out


def worst_group(groups_metrics: dict, primary: str, lower_better: bool):
    vals = [v[primary] for v in groups_metrics.values() if v.get(primary) is not None and not (isinstance(v[primary], float) and math.isnan(v[primary]))]
    if not vals:
        return None
    return max(vals) if lower_better else min(vals)


def group_bootstrap(task, y, pred, groups, primary, n_classes=0, rul=False, n_boot=200, seed=0) -> dict:
    """Confidence interval by resampling whole groups (machines / runs), never overlapping windows."""
    if groups is None:
        return _undef("no groups: bootstrap by group is not defined")
    g = np.asarray(groups)
    uniq = sorted(set(g.tolist()), key=str)
    if len(uniq) < 3:
        return _undef(f"{len(uniq)} groups: too few for a group bootstrap")
    rng = np.random.default_rng(seed)
    idx = {u: np.flatnonzero(g == u) for u in uniq}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(len(uniq), len(uniq), replace=True)
        rows = np.concatenate([idx[uniq[i]] for i in pick])
        v = value(compute(task, np.asarray(y)[rows], np.asarray(pred)[rows], n_classes, rul), primary)
        if v is not None:
            vals.append(v)
    if not vals:
        return _undef("metric undefined on resamples")
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "p2.5": float(np.percentile(vals, 2.5)),
            "p97.5": float(np.percentile(vals, 97.5)), "groups": len(uniq), "resamples": len(vals)}


def class_counts(y) -> dict:
    return {str(k): v for k, v in Counter(np.asarray(y).tolist()).items()}
