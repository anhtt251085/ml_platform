# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Calibration and conformal uncertainty (roadmap N7). Everything is fitted on out-of-fold development predictions
(never on the test set) and exported as a few constants an MCU can apply:

  classification  temperature T: p ∝ p_raw^(1/T) (= logits / T); reported ECE / NLL before and after, measured
                  with 2-fold cross-fitting on the out-of-fold predictions so the report is not optimistic
  regression      split-conformal half-width q at level 1 - alpha (|residual| quantile with the finite-sample
                  correction), and adaptive conformal inference (ACI, Gibbs & Candès): the level is updated online,
                  alpha_t+1 = alpha_t + gamma (alpha - err_t), keeping long-run coverage under drift
  anomaly         threshold = conformal quantile of normal scores at 1 - target false-alarm rate (per example,
                  under exchangeability of normal data)

Exchangeability is an assumption: coverage under distribution shift is reported, never promised."""

from __future__ import annotations

import math

import numpy as np


def conformal_quantile(values: np.ndarray, level: float) -> float:
    """Smallest v such that at least ceil((n + 1) level) of n calibration values are <= v (inf if n too small)."""
    v = np.sort(np.asarray(values, np.float64))
    n = len(v)
    k = math.ceil((n + 1) * level)
    if n == 0 or k > n:
        return float("inf")
    return float(v[max(k, 1) - 1])


# ---- classification ---------------------------------------------------------------------------------------------
def _nll(logp: np.ndarray, y: np.ndarray, T: float) -> float:
    z = logp / T
    z = z - z.max(1, keepdims=True)
    lse = np.log(np.exp(z).sum(1))
    return float(np.mean(lse - z[np.arange(len(y)), y]))


def apply_temperature(p: np.ndarray, T: float) -> np.ndarray:
    z = np.log(np.clip(p, 1e-12, 1)) / T
    z -= z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def fit_temperature(p: np.ndarray, y: np.ndarray) -> float:
    logp = np.log(np.clip(p, 1e-12, 1))
    lo, hi = math.log(0.05), math.log(20.0)
    for _ in range(60):                         # golden-section search on log T (NLL is unimodal in T)
        a, b = lo + 0.382 * (hi - lo), lo + 0.618 * (hi - lo)
        if _nll(logp, y, math.exp(a)) < _nll(logp, y, math.exp(b)):
            hi = b
        else:
            lo = a
    return float(math.exp((lo + hi) / 2))


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for i in range(bins):
        m = (conf > edges[i]) & (conf <= edges[i + 1])
        if m.any():
            e += m.mean() * abs(float((pred[m] == y[m]).mean()) - float(conf[m].mean()))
    return float(e)


def classification(p: np.ndarray, y: np.ndarray, groups=None) -> dict:
    from .metrics import _proba
    y = np.asarray(y, np.int64).reshape(-1)
    k = max(np.asarray(p).shape[1] if np.asarray(p).ndim == 2 else 2, int(y.max()) + 1 if len(y) else 0)
    p, _ = _proba(p, len(y), k)               # finite rows that sum to 1 (NaN rows: uniform)
    if len(y) < 2:
        return {"method": "temperature", "temperature": 1.0, "ece_raw": None, "ece_calibrated": None,
                "nll_raw": None, "nll_calibrated": None, "n": int(len(y)),
                "fitted_on": "too few out-of-fold predictions: not calibrated (T = 1)"}
    T = fit_temperature(p, y)
    # 2-fold cross-fit for an honest before / after report (split by group when groups exist)
    idx = np.arange(len(y))
    if groups is not None:
        ug = sorted(set(np.asarray(groups).tolist()), key=str)
        half = set(ug[::2])
        a = np.array([g in half for g in np.asarray(groups)])
    else:
        a = idx % 2 == 0
    raw_e, cal_e, raw_n, cal_n = [], [], [], []
    for tr, te in ((a, ~a), (~a, a)):
        if tr.sum() < 5 or te.sum() < 5:
            continue
        t = fit_temperature(p[tr], y[tr])
        raw_e.append(ece(p[te], y[te]))
        cal_e.append(ece(apply_temperature(p[te], t), y[te]))
        raw_n.append(_nll(np.log(np.clip(p[te], 1e-12, 1)), y[te], 1.0))
        cal_n.append(_nll(np.log(np.clip(p[te], 1e-12, 1)), y[te], t))
    return {"method": "temperature", "temperature": T,
            "ece_raw": float(np.mean(raw_e)) if raw_e else None, "ece_calibrated": float(np.mean(cal_e)) if cal_e else None,
            "nll_raw": float(np.mean(raw_n)) if raw_n else None, "nll_calibrated": float(np.mean(cal_n)) if cal_n else None,
            "n": int(len(y)), "fitted_on": "out-of-fold development predictions; report cross-fitted (2 folds)"}


# ---- regression -------------------------------------------------------------------------------------------------
def regression(residual_abs: np.ndarray, alpha: float, gamma: float, groups=None) -> dict:
    r = np.asarray(residual_abs, np.float64).reshape(-1)
    r = r[np.isfinite(r)]                     # a non-finite residual (a broken prediction) cannot calibrate anything
    if not len(r):
        return {"method": "split_conformal", "alpha": alpha, "q": float("inf"), "adaptive_gamma": gamma,
                "calibrated": False, "dev_coverage_crossfit": None, "n": 0,
                "residual_quantiles": [float("inf")] * 40, "assumption": "no finite residuals: not calibrated"}
    q = conformal_quantile(r, 1 - alpha)
    # cross-fitted coverage on the development data (half -> other half)
    a = np.arange(len(r)) % 2 == 0
    # an infinite half-width (too few residuals for the level) covers everything by construction: not a coverage
    qs = [conformal_quantile(r[tr], 1 - alpha) for tr in (a, ~a)]
    cov = [float(np.mean(r[te] <= qq)) for qq, te in zip(qs, (~a, a)) if math.isfinite(qq)]
    return {"method": "split_conformal", "alpha": alpha, "q": q, "adaptive_gamma": gamma,
            "calibrated": bool(math.isfinite(q)),
            "dev_coverage_crossfit": float(np.mean(cov)) if cov else None, "n": int(len(r)),
            "residual_quantiles": np.quantile(r, np.linspace(0.5, 0.995, 40)).tolist(),
            "assumption": "exchangeable residuals; adaptive (ACI) intervals track drift online"}


def _q_at(rq: list, level: float, q_fallback: float) -> float:
    """Residual quantile at `level` from the stored quantile grid (0.5 .. 0.995)."""
    grid = np.linspace(0.5, 0.995, len(rq))
    if level <= grid[0]:
        return float(rq[0])
    if level >= grid[-1]:
        return float(rq[-1]) if level < 1 else float("inf")
    return float(np.interp(level, grid, rq))


def evaluate_intervals(y, pred, cal: dict, groups=None, times=None) -> dict:
    """Static split-conformal coverage and ACI coverage on a stream (per group in time order)."""
    y, pred = np.asarray(y, np.float64), np.asarray(pred, np.float64)
    err = np.abs(y - pred)
    finite = math.isfinite(float(cal["q"]))
    static_cov = float(np.mean(err <= cal["q"])) if finite else None     # an infinite bound is not a coverage
    g = np.asarray(groups) if groups is not None else np.zeros(len(y), dtype=object)
    t = np.asarray(times, np.float64) if times is not None else np.arange(len(y), dtype=np.float64)
    alpha, gamma = cal["alpha"], cal["adaptive_gamma"]
    hits, widths = [], []
    for grp in sorted(set(g.tolist()), key=str):
        m = np.flatnonzero(g == grp)
        m = m[np.argsort(t[m], kind="stable")]
        a_t = alpha
        for i in m:
            q = _q_at(cal["residual_quantiles"], 1 - a_t, cal["q"])
            miss = float(err[i] > q)
            hits.append(1 - miss)
            widths.append(2 * q if math.isfinite(q) else float("nan"))
            a_t = min(max(a_t + gamma * (alpha - miss), 0.0), 0.5)
    return {"target_coverage": 1 - alpha, "static_coverage": static_cov, "static_width": 2 * cal["q"],
            "static_calibrated": finite,
            "adaptive_coverage": float(np.mean(hits)) if hits else None,
            "adaptive_mean_width": float(np.nanmean(widths)) if widths else None}


def anomaly_threshold(normal_scores: np.ndarray, far: float) -> dict:
    """Conformal threshold: P(normal score > threshold) <= far for exchangeable normal data. With fewer than
    1/far - 1 calibration examples that level is unreachable: the threshold is then the largest calibration score and
    the guaranteed bound is 1 / (n + 1), reported as `far_bound` (never silently claimed as the target)."""
    v = np.asarray(normal_scores, np.float64).reshape(-1)
    v = v[~np.isnan(v)]                       # a NaN score carries no information about the normal range
    n = len(v)
    thr = conformal_quantile(v, 1 - far)
    out = {"method": "conformal_quantile", "far_target": far, "threshold": thr, "n_normal": int(n), "far_bound": far,
           "note": None}
    if not math.isfinite(thr):
        if n == 0:
            out["note"] = "no normal calibration examples"
            return out
        out["threshold"] = float(v.max())
        out["far_bound"] = 1.0 / (n + 1)
        out["note"] = (f"{n} normal calibration examples cannot certify a {far} false-alarm rate; the guaranteed bound "
                       f"is {1.0 / (n + 1):.3g} (collect more normal data)")
    return out
