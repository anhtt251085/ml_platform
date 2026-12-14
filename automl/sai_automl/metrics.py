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


def _proba(proba, n: int, k: int) -> tuple[np.ndarray, int]:
    """Probabilities as a finite [n, k] matrix whose rows sum to 1. A model that saw fewer classes (missing columns)
    gets zero columns; a 1-D binary score becomes [1 - p, p]; rows with NaN / inf / no mass become uniform (a model
    that does not know), so a broken prediction scores badly instead of turning every metric into NaN.
    Returns (matrix, number of repaired rows)."""
    P = np.asarray(proba, np.float64)
    if P.ndim == 1 and k <= 2:
        P = np.stack([1 - P, P], 1)
    if P.ndim != 2 or len(P) != n:
        raise ValueError(f"predictions of shape {list(P.shape)} for {n} examples and {k} classes")
    if P.shape[1] < k:
        P = np.concatenate([P, np.zeros((n, k - P.shape[1]))], 1)
    elif P.shape[1] > k:
        raise ValueError(f"predictions have {P.shape[1]} columns for {k} classes")
    bad = ~np.isfinite(P).all(1)
    P = np.where(np.isfinite(P), np.clip(P, 0, None), 0.0)
    tot = P.sum(1)
    bad |= tot <= 0
    P = np.divide(P, tot[:, None], out=np.full_like(P, 1.0 / max(k, 1)), where=~bad[:, None])
    return P, int(bad.sum())


def classification(y: np.ndarray, proba: np.ndarray, n_classes: int) -> dict:
    y = np.asarray(y, np.int64).reshape(-1)
    k = max(int(n_classes), int(y.max()) + 1 if len(y) else 0, 1)
    if len(y) and y.min() < 0:
        raise ValueError(f"class index {int(y.min())} is negative")
    proba, repaired = _proba(proba, len(y), k)
    pred = proba.argmax(1)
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
    if repaired:
        out["non_finite_predictions"] = repaired
    eps = 1e-12
    out["log_loss"] = float(-np.mean(np.log(np.clip(proba[np.arange(len(y)), y], eps, 1)))) if len(y) else None
    onehot = np.eye(k)[y]
    out["brier"] = float(np.mean(np.sum((proba - onehot) ** 2, 1))) if len(y) else None
    if present.sum() < 2:
        out["auroc"] = _undef("a single class in the evaluated data")
    else:
        aucs = [_auc(y == c, proba[:, c]) for c in range(k) if 0 < support[c] < len(y)]
        out["auroc"] = float(np.mean(aucs)) if aucs else _undef("no class with both positives and negatives")
    if repaired > max(1, 0.01 * len(y)):      # a model that is broken on more than 1 % of the rows: no score at all
        why = f"{repaired} of {len(y)} predictions are not finite"
        for k_ in ("accuracy", "balanced_accuracy", "macro_f1", "log_loss", "brier", "auroc"):
            if k_ in out:
                out[k_] = _undef(why)
    return out


def _auc(pos: np.ndarray, score: np.ndarray) -> float:
    score = np.asarray(score, np.float64)
    score = np.where(np.isnan(score), -np.inf, score)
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
    y, pred = np.asarray(y, np.float64).reshape(-1), np.asarray(pred, np.float64)
    if pred.ndim == 2 and pred.shape[1] == 1:
        pred = pred[:, 0]
    if pred.shape != y.shape:
        raise ValueError(f"{pred.shape[0] if pred.ndim else 0} predictions for {len(y)} targets")
    if not len(y):
        return {"n": 0, "rmse": None, "mae": None}
    bad = int((~np.isfinite(pred)).sum()) + int((~np.isfinite(y)).sum())
    if bad:                                    # never NaN / inf metrics: undefined, with the reason
        why = f"{bad} non-finite predictions or targets"
        out = {"n": int(len(y)), "non_finite_predictions": bad}
        for k_ in ("rmse", "mae", "median_ae", "r2") + (("rul_score", "rul_score_sum") if rul else ()):
            out[k_] = _undef(why)
        return out
    with np.errstate(over="ignore", invalid="ignore"):
        e = pred - y
        out = _regression_values(y, e, rul)
    for k_, v in list(out.items()):            # overflow (predictions ~1e200): undefined, not inf
        if isinstance(v, float) and not math.isfinite(v):
            out[k_] = _undef("overflow: predictions are out of range")
    return out


def _regression_values(y, e, rul):
    out = {"n": int(len(y)), "rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))),
           "median_ae": float(np.median(np.abs(e)))}
    var = float(np.var(y))
    out["r2"] = float(1 - np.mean(e ** 2) / var) if var > 0 else _undef("constant target")
    if rul:                                    # exponent capped: a wild prediction is very bad, never inf
        s = np.where(e < 0, np.exp(np.minimum(-e / 13.0, 700)) - 1, np.exp(np.minimum(e / 10.0, 700)) - 1)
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
        if v is not None and math.isfinite(v):
            vals.append(v)
    if not vals:
        return _undef("metric undefined on resamples")
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "p2.5": float(np.percentile(vals, 2.5)),
            "p97.5": float(np.percentile(vals, 97.5)), "groups": len(uniq), "resamples": len(vals)}


def class_counts(y) -> dict:
    return {str(k): v for k, v in Counter(np.asarray(y).tolist()).items()}


# ---- anomaly detection (roadmap N6) ---------------------------------------------------------------------------------
def average_precision(y: np.ndarray, score: np.ndarray):
    y = np.asarray(y, bool)
    if not y.any() or y.all():
        return _undef("needs both normal and anomalous examples")
    sc = np.asarray(score, np.float64)
    order = np.argsort(-np.where(np.isnan(sc), -np.inf, sc), kind="mergesort")
    yt = y[order]
    tp = np.cumsum(yt)
    prec = tp / np.arange(1, len(yt) + 1)
    return float(np.sum(prec[yt]) / yt.sum())


def _runs(flags: np.ndarray) -> list[tuple[int, int]]:
    """[start, end] index pairs of consecutive True runs."""
    out, i, n = [], 0, len(flags)
    while i < n:
        if flags[i]:
            j = i
            while j + 1 < n and flags[j + 1]:
                j += 1
            out.append((i, j))
            i = j + 1
        else:
            i += 1
    return out


def anomaly(y, score, threshold: float, groups=None, times=None, debounce: int = 1, tolerance: int = 0,
            step_seconds: float | None = None) -> dict:
    """Point metrics (AUROC, AUPRC, F1 at the threshold) and event metrics without point-adjustment:
    per group in time order, an *event* is a run of consecutive anomalous examples; an *alarm* is a run of at least
    `debounce` consecutive examples scoring above the threshold. An event is detected when an alarm overlaps it
    (± `tolerance` examples); an alarm overlapping no event is a false alarm. Detection delay = examples from
    the event's start to the first alarm example inside it."""
    y = np.asarray(y, np.int64)
    sc = np.asarray(score, np.float64).reshape(-1)
    if len(sc) != len(y):
        raise ValueError(f"{len(sc)} scores for {len(y)} examples")
    sc = np.where(np.isnan(sc), -np.inf, sc)           # a NaN score never raises an alarm and ranks lowest
    out = {"n": int(len(y)), "anomalies": int(y.sum()), "threshold": float(threshold)}
    if len(set(y.tolist())) == 2:
        out["auroc"] = _auc(y == 1, sc)
    else:
        out["auroc"] = _undef("needs both normal and anomalous examples")
    out["auprc"] = average_precision(y == 1, sc)
    raw = sc > threshold
    tp, fp, fn = int((raw & (y == 1)).sum()), int((raw & (y == 0)).sum()), int((~raw & (y == 1)).sum())
    out["point_precision"] = tp / (tp + fp) if tp + fp else _undef("no alarm")
    out["point_recall"] = tp / (tp + fn) if tp + fn else _undef("no anomaly")
    pp, rr = value(out, "point_precision"), value(out, "point_recall")
    out["point_f1"] = 2 * pp * rr / (pp + rr) if pp is not None and rr is not None and pp + rr > 0 else 0.0 if pp is not None and rr is not None else _undef("undefined precision or recall")
    g = np.asarray(groups) if groups is not None else np.zeros(len(y), dtype=object)
    t = np.asarray(times, np.float64) if times is not None else np.arange(len(y), dtype=np.float64)
    events = detected = alarms = false_alarms = 0
    delays, normal_examples = [], int((y == 0).sum())
    for grp in sorted(set(g.tolist()), key=str):
        m = np.flatnonzero(g == grp)
        m = m[np.argsort(t[m], kind="stable")]
        yy, aa = y[m] == 1, raw[m]
        if debounce > 1:                           # an alarm needs `debounce` consecutive raw alarms
            deb = np.zeros_like(aa)
            for s_, e_ in _runs(aa):
                if e_ - s_ + 1 >= debounce:
                    deb[s_ + debounce - 1:e_ + 1] = True
            aa = deb
        ev, al = _runs(yy), _runs(aa)
        events += len(ev)
        alarms += len(al)
        for s_, e_ in ev:
            hit = [a for a in al if a[1] >= s_ - tolerance and a[0] <= e_ + tolerance]
            if hit:
                detected += 1
                first = min(max(a[0], s_) for a in hit)
                delays.append(max(0, first - s_))
        for a in al:
            if not any(a[1] >= s_ - tolerance and a[0] <= e_ + tolerance for s_, e_ in ev):
                false_alarms += 1
    out.update(events=events, detected_events=detected, alarms=alarms, false_alarms=false_alarms)
    out["event_recall"] = detected / events if events else _undef("no anomalous event in the data")
    true_alarms = alarms - false_alarms
    out["event_precision"] = true_alarms / alarms if alarms else _undef("no alarm")
    er, ep = value(out, "event_recall"), value(out, "event_precision")
    if er is None:
        out["event_f1"] = _undef("no anomalous event in the data")
    elif ep is None:
        out["event_f1"] = 0.0
    else:
        out["event_f1"] = 2 * ep * er / (ep + er) if ep + er > 0 else 0.0
    out["detection_delay_examples"] = float(np.mean(delays)) if delays else _undef("no detected event")
    if step_seconds:
        hours = normal_examples * step_seconds / 3600.0
        out["false_alarms_per_hour"] = false_alarms / hours if hours > 0 else _undef("no normal time")
        out["detection_delay_seconds"] = (float(np.mean(delays)) * step_seconds) if delays else _undef("no detected event")
    else:
        out["false_alarms_per_hour"] = _undef("time step unknown (data.step_seconds)")
    return out
