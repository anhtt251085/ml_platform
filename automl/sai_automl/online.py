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
                     (b0: the running slope of the samples seen *before* the one forecast; the forecast of y_t
                     never uses y_t. The Welford sums are float64 here and double in C, so they do not drift.)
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


def _safe(v):
    """Divisor guard of the multiplicative season (the C runtime uses the same): |v| >= 1e-6, sign kept."""
    v = np.asarray(v, np.float64)
    return np.where(np.abs(v) >= 1e-6, v, np.where(v < 0, -1e-6, 1e-6))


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
    mul = bool(p.get("mul")) and m > 1 and not theta          # multiplicative season (ratios, not offsets)
    l, b, s = np.zeros(S), np.zeros(S), np.zeros((S, m))
    last = np.zeros(S)
    mt, my, cty, vt, decay = np.zeros(S), np.zeros(S), np.zeros(S), np.zeros(S), np.ones(S)
    err = np.full((S, T), np.nan)
    rows = np.arange(S)
    for t in range(T):
        on = t < lens
        y = np.where(on, Y[:, t], 0.0)
        # the one-step forecast uses the slope of the samples *before* y_t (no look-ahead; the C runtime forecasts
        # from the state before sai_fc_update)
        b0_prev = np.where(vt > 0, cty / np.where(vt > 0, vt, 1.0), 0.0) if theta else None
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
                s = np.where(on[:, None], s / _safe(lv)[:, None] if mul else s - lv[:, None], s)
            continue
        if m == 1 and t == 0:
            l = np.where(on, y, l)
            continue
        i = t % m
        si = s[rows, i]
        if theta:
            pred = l + b0_prev / 2 * (1 / a - decay / a) + si
            ln = a * (y - si) + (1 - a) * l
            bn = b
        elif mul:
            pred = (l + ph * b) * si
            ln = a * (y / _safe(si)) + (1 - a) * (l + ph * b)
            bn = be * (ln - l) + (1 - be) * ph * b if trend else b
        else:
            pred = l + ph * b + si
            ln = a * (y - si) + (1 - a) * (l + ph * b)
            bn = be * (ln - l) + (1 - be) * ph * b if trend else b
        if mul:
            sn = g * (y / _safe(ln)) + (1 - g) * si
        else:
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
            f = (l + cum) * sh if mul else l + cum + sh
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


STATE_STRUCT_BYTES = 72       # sai_fc_state_t on a 32-bit MCU: 2 pointers, 2 counters, 4 floats, 5 doubles (Welford)


def state_bytes(p: dict) -> int:
    """Device RAM per series: the C state struct plus the season buffer (float32)."""
    return STATE_STRUCT_BYTES + 4 * p["season"]


# ---- a bank of online models with per-series online selection (ets_bank) -----------------------------------------
# Each device series runs every member of a small bank (ETS forms with and without season, Theta), each with
# global parameters. Per member it keeps an exponentially weighted mean absolute one-step error,
#     score = |e|  (first error),  score = lam * score + (1 - lam) * |e|  (afterwards),
# and forecasts with the member of lowest score ("select"; ties -> the first) or with weights 1 / score^2
# ("weighted"). This is online model choice per series: what AutoETS does with AIC over a whole history, with
# constant memory (sum of the members' states + one score each) and no refit on the device.

def bank_members(season: int | None, positive: bool = False) -> list[dict]:
    """The bank's forms. positive (every training value > 0): multiplicative-season ETS members too."""
    m = int(season) if season and int(season) > 1 else 1
    forms = [("ets", "damped", m, False), ("ets", "add", m, False), ("ets", "none", m, False)]
    if m > 1 and positive:
        forms += [("ets", "damped", m, True), ("ets", "none", m, True)]
    if m > 1:
        forms += [("ets", "damped", 1, False), ("ets", "none", 1, False)]
    forms += [("theta", "none", m, False)] + ([("theta", "none", 1, False)] if m > 1 else [])
    return [{"kind": k, "trend": tr, "season": s, "mul": mul, "alpha": 0.3, "beta": 0.05,
             "gamma": 0.1 if s > 1 else 0.0, "phi": 0.95 if tr == "damped" else 1.0} for k, tr, s, mul in forms]


def fit_bank(series: list, season: int | None, lam: float, combine: str, max_iter: int = 120,
             variants: bool = False, mul: bool = False) -> dict:
    """Every member fitted globally. variants: each member also with alpha halved and doubled (per-series
    parameter choice through the online selection, at the cost of 3x the state). mul: multiplicative-season
    members too, when every training value is positive (M4 Monthly: worse, more members to choose from)."""
    positive = mul and (all(np.min(np.asarray(y, np.float64)) > 0 for y in series) if series else False)
    bank = [fit(series, p0, max_iter) for p0 in bank_members(season, positive)]
    if variants:
        extra = []
        for p in bank:
            for f in (0.5, 2.0):
                extra.append({**p, "alpha": float(np.clip(p["alpha"] * f, 0.01, 0.99)), "fit": {"variant_of": "alpha"}})
        bank += extra
    return {"bank": bank, "lam": float(lam), "combine": combine}


def run_bank(series: list, model: dict, H: int) -> tuple[np.ndarray, np.ndarray]:
    """-> (forecasts [S, H], chosen member per series [S] (select) or -1 (weighted))."""
    F, E = [], []
    for p in model["bank"]:
        f, e, _ = run(series, p, H)
        F.append(f)
        E.append(e)
    F, E = np.stack(F), np.stack(E)                  # [K, S, H], [K, S, T]
    K, S, T = E.shape
    lam = model["lam"]
    sc, init = np.zeros((K, S)), np.zeros((K, S), bool)
    for t in range(T):
        e = np.abs(E[:, :, t])
        ok = np.isfinite(e)
        e = np.nan_to_num(e)
        sc = np.where(ok, np.where(init, lam * sc + (1 - lam) * e, e), sc)
        init |= ok
    big = np.where(init, sc, np.inf)
    if model["combine"] == "weighted":
        w = np.where(init, 1.0 / np.maximum(sc, 1e-12) ** 2, 0.0)
        tot = w.sum(0)
        w = np.where(tot > 0, w / np.where(tot > 0, tot, 1.0), np.eye(K)[0][:, None])
        return (w[:, :, None] * F).sum(0), np.full(S, -1)
    best = np.where(np.isfinite(big).any(0), big.argmin(0), 0)
    return F[best, np.arange(S)], best


def bank_state_bytes(model: dict) -> int:
    return sum(state_bytes(p) + 8 for p in model["bank"])


# ---- anomaly alarms from the bank's one-step error ----------------------------------------------------------------
# At every new sample the device knows the one-step forecast of its currently best member (lowest running error)
# and that member's running mean absolute error. score = |y - forecast| / running error is scale-free; an alarm is
# score > threshold, the threshold a conformal quantile of development scores at the target false-alarm rate.

def bank_anomaly_scores(series: list, model: dict) -> list:
    """Per series, the anomaly score of every sample (nan before any member has a running error). Same recursion
    as the C runtime (sai_fc_bank_anomaly)."""
    out = []
    lam = model["lam"]
    for y in series:
        y = np.asarray(y, np.float64)
        E = np.stack([run([y], p, 1)[1][0] for p in model["bank"]])      # one-step errors [K, T] (nan in init)
        K, T = E.shape
        sc, seen = np.zeros(K), np.zeros(K, bool)
        s = np.full(T, np.nan)
        for t in range(T):
            if seen.any():
                best = int(np.argmin(np.where(seen, sc, np.inf)))
                e = E[best, t]
                if np.isfinite(e):
                    s[t] = abs(e) / max(sc[best], 1e-9)
            e_all = np.abs(E[:, t])
            ok = np.isfinite(e_all)
            sc = np.where(ok, np.where(seen, lam * sc + (1 - lam) * np.nan_to_num(e_all), np.nan_to_num(e_all)), sc)
            seen |= ok
        out.append(s)
    return out


def alarm_threshold(scores: list, far: float) -> dict:
    """Conformal threshold: the (1 - far) quantile of development scores (finite-sample corrected)."""
    from .calibration import conformal_quantile
    v = np.concatenate([np.asarray(s)[np.isfinite(s)] for s in scores]) if scores else np.zeros(0)
    if not len(v):
        return {"threshold": None, "far": far, "n": 0}
    return {"threshold": float(conformal_quantile(v, 1 - far)), "far": float(far), "n": int(len(v))}


# ---- change detection: two-sided CUSUM on the bank's signed residual ---------------------------------------------
# r = (y - one-step forecast of the best member) / that member's running mean absolute error. A level shift or a
# drift makes r persistently one-signed: g+ = max(0, g+ + r - k), g- = max(0, g- - r - k); a change alarm when
# either exceeds h, then both restart. k is the allowance (half the shift to detect, in running-error units); h
# is set on development data for a target number of false change alarms per 1,000 samples.

def bank_residuals(series: list, model: dict) -> list:
    """Per series, the signed scale-free one-step residual of every sample (nan before any member is ready); the
    anomaly score is its absolute value."""
    out = []
    lam = model["lam"]
    for y in series:
        y = np.asarray(y, np.float64)
        E = np.stack([run([y], p, 1)[1][0] for p in model["bank"]])
        K, T = E.shape
        sc, seen = np.zeros(K), np.zeros(K, bool)
        r = np.full(T, np.nan)
        for t in range(T):
            if seen.any():
                best = int(np.argmin(np.where(seen, sc, np.inf)))
                e = E[best, t]
                if np.isfinite(e):
                    r[t] = e / max(sc[best], 1e-9)
            e_all = np.abs(E[:, t])
            ok = np.isfinite(e_all)
            sc = np.where(ok, np.where(seen, lam * sc + (1 - lam) * np.nan_to_num(e_all), np.nan_to_num(e_all)), sc)
            seen |= ok
        out.append(r)
    return out


def cusum(r: np.ndarray, k: float, h: float) -> list:
    """Indices where the two-sided CUSUM alarms (state restarts after each alarm); nan residuals are skipped."""
    gp = gn = 0.0
    alarms = []
    for t, v in enumerate(np.asarray(r, np.float64)):
        if not np.isfinite(v):
            continue
        gp = max(0.0, gp + v - k)
        gn = max(0.0, gn - v - k)
        if gp > h or gn > h:
            alarms.append(t)
            gp = gn = 0.0
    return alarms


def change_threshold(residuals: list, per_1000: float = 1.0, k: float = 1.0) -> dict:
    """The smallest h whose false change alarms on development residuals stay at or under per_1000 per 1,000
    samples (development data is taken as change-free)."""
    rs = [np.asarray(r) for r in residuals]
    n = sum(int(np.isfinite(r).sum()) for r in rs)
    if not n:
        return {"k": k, "h": None, "per_1000": per_1000, "n": 0}
    hs = np.concatenate([np.linspace(0.5, 10, 39), np.linspace(10.5, 60, 100)])
    for h in hs:
        a = sum(len(cusum(r, k, float(h))) for r in rs)
        if 1000.0 * a / n <= per_1000:
            return {"k": float(k), "h": float(h), "per_1000": float(per_1000), "n": n,
                    "dev_rate_per_1000": 1000.0 * a / n}
    return {"k": float(k), "h": float(hs[-1]), "per_1000": float(per_1000), "n": n,
            "note": "the development data keeps alarming at every threshold tried"}
