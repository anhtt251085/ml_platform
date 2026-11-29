# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Online forecasters for devices: exponential smoothing whose state is updated once per sample.

`ets_online`   additive Holt-Winters: level, trend (none / additive / damped), additive season of `m` steps.
`theta_online` Theta method (Hyndman & Billah, 2003): simple exponential smoothing plus half the series' linear
               drift (slope by Welford's running covariance), additive season.

The state is a few numbers plus one value per season step, so a microcontroller keeps it for its own sensor stream
and forecasts at any moment; there is no refit on the device. The smoothing parameters are global: one set for all
series, fitted on the training histories (minimum scaled one-step-ahead squared error, Nelder-Mead) starting from
the trial's configuration. The C runtime (runtime/sai_forecast.c) implements the same recursion in float32; the
export ships test vectors and the engine checks the C against this module.

Recursion (t = samples seen; season index i = t mod m):
    initialisation   seasonal: the first m samples fill the season, then level = their mean, season -= level
                     otherwise: level = first sample; trend = 0
    one step ahead   ets:   l + phi * b + s[i]
                     theta: l + b0 / 2 * (1 / alpha - (1 - alpha)^t / alpha) + s[i]
    update           ets:   l' = alpha (y - s[i]) + (1 - alpha)(l + phi b); b' = beta (l' - l) + (1 - beta) phi b
                     theta: l' = alpha (y - s[i]) + (1 - alpha) l
                     both:  s[i] = gamma (y - l') + (1 - gamma) s[i]
    h steps ahead    ets:   l + (phi + ... + phi^h) b + s[(t + h - 1) mod m]
                     theta: l + b0 / 2 * ((h - 1) + 1 / alpha - (1 - alpha)^t / alpha) + s[(t + h - 1) mod m]
Before initialisation completes, the forecast is the last value (naive)."""

from __future__ import annotations

import numpy as np

KINDS = ("ets", "theta")
TRENDS = ("none", "add", "damped")


def params_of(family: str, config: dict, season: int | None) -> dict:
    kind = "theta" if family == "theta_online" else "ets"
    m = int(season) if season and config.get("seasonal", "add") == "add" and int(season) > 1 else 1
    trend = "none" if kind == "theta" else config.get("trend", "damped")
    return {"kind": kind, "trend": trend, "season": m,
            "alpha": float(config.get("alpha", 0.3)), "beta": float(config.get("beta", 0.05)),
            "gamma": float(config.get("gamma", 0.1) if m > 1 else 0.0),
            "phi": float(config.get("phi", 0.98)) if trend == "damped" else 1.0}


def run(series: list, p: dict, H: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All series at once (float64). -> (forecasts [S, H], one-step errors [S, maxlen] (nan where none), lengths)."""
    S = len(series)
    lens = np.array([len(y) for y in series], np.int64)
    T = int(lens.max()) if S else 0
    Y = np.full((S, T), np.nan)
    for k, y in enumerate(series):
        Y[k, :len(y)] = y
    m, a, be, g, ph = p["season"], p["alpha"], p["beta"], p["gamma"], p["phi"]
    theta, trend = p["kind"] == "theta", p["trend"] != "none"
    l, b, s = np.zeros(S), np.zeros(S), np.zeros((S, m))
    last = np.zeros(S)
    mt, my, cty, vt, decay = np.zeros(S), np.zeros(S), np.zeros(S), np.zeros(S), np.ones(S)
    err = np.full((S, T), np.nan)
    rows = np.arange(S)
    for t in range(T):
        on = t < lens
        y = np.where(on, Y[:, t], 0.0)
        if theta:                                      # Welford: running slope of y on t (every sample)
            n = t + 1.0
            dt = t - mt
            mt_n = mt + dt / n
            my_n = my + (y - my) / n
            cty_n = cty + dt * (y - my_n)
            vt_n = vt + dt * (t - mt_n)
            mt, my, cty, vt = (np.where(on, v1, v0) for v1, v0 in ((mt_n, mt), (my_n, my), (cty_n, cty), (vt_n, vt)))
        last = np.where(on, y, last)
        if m > 1 and t < m:                            # initialisation: the first season
            s[:, t] = np.where(on, y, s[:, t])
            if t == m - 1:
                lv = s.mean(1)
                l = np.where(on, lv, l)
                s = np.where(on[:, None], s - lv[:, None], s)
            continue
        if m == 1 and t == 0:
            l = np.where(on, y, l)
            continue
        i = t % m
        si = s[rows, i]
        if theta:
            b0 = np.where(vt > 0, cty / np.where(vt > 0, vt, 1.0), 0.0)
            pred = l + b0 / 2 * (1 / a - decay / a) + si
            ln = a * (y - si) + (1 - a) * l
            bn = b
        else:
            pred = l + ph * b + si
            ln = a * (y - si) + (1 - a) * (l + ph * b)
            bn = be * (ln - l) + (1 - be) * ph * b if trend else b
        sn = g * (y - ln) + (1 - g) * si if m > 1 else si
        err[:, t] = np.where(on, y - pred, np.nan)
        l, b = np.where(on, ln, l), np.where(on, bn, b)
        s[rows, i] = np.where(on, sn, si)
        if theta:
            decay = np.where(on, decay * (1 - a), decay)
    F = np.zeros((S, H))
    ready = lens >= (m if m > 1 else 1)
    b0 = np.where(vt > 0, cty / np.where(vt > 0, vt, 1.0), 0.0)
    cum = np.zeros(S)
    for h in range(1, H + 1):
        idx = (lens + h - 1) % m
        sh = s[rows, idx] if m > 1 else 0.0
        if theta:
            f = l + b0 / 2 * ((h - 1) + 1 / a - decay / a) + sh
        else:
            cum = cum + ph ** h * b
            f = l + cum + sh
        F[:, h - 1] = np.where(ready, f, last)
    return F, err, lens


def fit(series: list, p0: dict, max_iter: int = 200) -> dict:
    """Global smoothing parameters for all series: minimise the mean squared one-step error, each series scaled by
    its mean absolute first difference (scale-free across series). Starts from p0 (the trial's configuration)."""
    series = [np.asarray(y, np.float64) for y in series if len(y) > max(2, p0["season"]) + 1]
    if not series:
        return dict(p0)
    sc = np.array([max(np.mean(np.abs(np.diff(y))), 1e-9) for y in series])
    names = ["alpha"] + (["beta"] if p0["trend"] != "none" else []) + (["gamma"] if p0["season"] > 1 else []) \
        + (["phi"] if p0["trend"] == "damped" else [])
    lo = {"alpha": 0.01, "beta": 0.0, "gamma": 0.0, "phi": 0.8}
    hi = {"alpha": 0.99, "beta": 0.5, "gamma": 0.5, "phi": 0.999}

    def unpack(v):
        q = dict(p0)
        for n, x in zip(names, v):
            q[n] = float(np.clip(x, lo[n], hi[n]))
        return q

    def loss(v):
        _, e, _ = run(series, unpack(v), 1)
        z = (e / sc[:, None]) ** 2
        val = np.nanmean(z)
        return float(val) if np.isfinite(val) else 1e12

    from scipy.optimize import minimize
    x0 = np.array([p0[n] for n in names])
    r = minimize(loss, x0, method="Nelder-Mead", options={"maxiter": max_iter, "xatol": 1e-4, "fatol": 1e-8})
    best = unpack(r.x) if r.fun <= loss(x0) else dict(p0)
    best["fit"] = {"objective": "mean scaled squared one-step error", "start": {n: p0[n] for n in names},
                   "value": float(min(r.fun, loss(x0))), "iterations": int(r.nit)}
    return best


def state_bytes(p: dict) -> int:
    """Device RAM per series: the C state struct plus the season buffer (float32)."""
    return 48 + 4 * p["season"]
