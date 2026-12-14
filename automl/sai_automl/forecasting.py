# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Forecasting (spec sections 4, 5, 6, 9; roadmap X5).

Data: long format, one row per (series, time): `entity` (series id, optional: one series), `time`, `target`,
`past_covariates` (known only up to the forecast origin) and `future_covariates` (known for the horizon, e.g.
calendar, set-points). Config `forecast: {horizon, context, season, quantiles, backtests, test_windows, stride}`.

Protocol: per series, the last `test_windows x horizon` steps are the sealed test; development folds are
rolling-origin backtests (origins every `horizon` steps before the test). A fold trains on everything before its
origin and is scored on the next `horizon` steps; past covariates are cut at the origin, future covariates are
read for the horizon (that is what "known future" means). No example ever reads a value after its origin.

Models (`forecast` adapter): naive, seasonal naive, ETS and ARIMA (local, refitted on each context; statsmodels),
global direct models on scaled lag features (ridge, gradient-boosted trees), an MQ-RNN-style GRU with quantile
outputs (the probabilistic deep baseline standing in for DeepAR) and, as a foundation baseline, Chronos-Bolt
zero-shot (adapters/foundation.py). Point-only models get split-conformal intervals per horizon step from the
backtest residuals.

Metrics: MAE, RMSE, MASE (scale = in-sample seasonal-naive MAE of the history; undefined when 0), sMAPE (0/0 = 0,
stated), mean pinball loss over the quantiles, interval coverage, per-horizon MAE; all per series and pooled."""

from __future__ import annotations

import time

import numpy as np

from .data import Dataset
from .protocol import SplitError, SplitPlan

QUANTILES = (0.1, 0.5, 0.9)
MAX_SEASON = 10000


def settings(cfg: dict) -> dict:
    f = cfg.get("forecast") or {}
    return {"horizon": int(f.get("horizon", 12)), "context": int(f.get("context", 48)),
            "season": int(f["season"]) if f.get("season") else None,
            "quantiles": tuple(f.get("quantiles") or QUANTILES), "backtests": int(f.get("backtests", 3)),
            "test_windows": int(f.get("test_windows", 1)), "stride": int(f.get("stride", 1))}


# ---- data views -------------------------------------------------------------------------------------------------
def series_index(ds: Dataset, rows: np.ndarray | None = None) -> dict:
    """series id -> row indices sorted by time (within `rows` when given)."""
    rows = np.arange(ds.n) if rows is None else np.asarray(rows)
    ent = ds.entity[rows] if ds.entity is not None else np.array(["s0"] * len(rows), dtype=object)
    out = {}
    for e in sorted(set(ent.tolist()), key=str):
        r = rows[ent == e]
        out[e] = r[np.argsort(ds.time[r], kind="stable")]
    return out


def _cov(ds: Dataset, names: list, r: np.ndarray) -> np.ndarray:
    if not names:
        return np.zeros((0, len(r)), np.float32)
    return np.stack([ds.columns[n][r].astype(np.float32) for n in names])


def plan(ds: Dataset, cfg: dict) -> SplitPlan:
    fs = settings(cfg)
    H, k, tw = fs["horizon"], fs["backtests"], fs["test_windows"]
    test, dev = [], []
    folds = [([], []) for _ in range(k)]
    for e, r in series_index(ds).items():
        n = len(r)
        need = fs["context"] + (k + tw) * H
        if n < need:
            raise SplitError(f"series {e}: {n} steps; context {fs['context']} + {k} backtests + {tw} test windows of "
                             f"{H} need {need}")
        cut = n - tw * H
        test.append(r[cut:])
        dev.append(r[:cut])
        for i in range(k):
            origin = cut - (k - i) * H
            folds[i][0].append(r[:origin])
            folds[i][1].append(r[origin:origin + H])
    cat = lambda xs: np.concatenate(xs) if xs else np.zeros(0, np.int64)      # noqa: E731
    sp = SplitPlan("series", cat(test), cat(dev), [(cat(a), cat(b)) for a, b in folds], "rolling_origin_backtest",
                   "last_horizon", sorted(series_index(ds)), None, 0.0,
                   [f"horizon {H}, context {fs['context']}, {k} backtest origins, {tw} sealed test window(s) per series"])
    check(ds, sp)
    return sp


def check(ds: Dataset, sp: SplitPlan):
    if np.intersect1d(sp.test_rows, sp.dev_rows).size:
        raise SplitError("rows are both development and test")
    for e, r in series_index(ds, sp.test_rows).items():
        d = series_index(ds, sp.dev_rows).get(e)
        if d is not None and len(d) and ds.time[r].min() <= ds.time[d].max():
            raise SplitError(f"series {e}: test data is not after the development data")
    for i, (a, b) in enumerate(sp.folds):
        for e, rb in series_index(ds, b).items():
            ra = series_index(ds, a).get(e)
            if ra is None or not len(ra) or ds.time[rb].min() <= ds.time[ra].max():
                raise SplitError(f"fold {i}, series {e}: the validation horizon does not follow its training data")


def seasonal(y: np.ndarray, m: int) -> bool:
    """The M4 benchmarks' seasonality test: |ACF(m)| above the 90% band of an MA(m-1) process."""
    y = np.asarray(y, np.float64)
    n = len(y)
    if m <= 1 or n < 3 * m:
        return False
    z = y - y.mean()
    den = float(z @ z) or 1.0
    r = np.array([float(z[k:] @ z[:n - k]) / den for k in range(m + 1)])
    limit = 1.645 * np.sqrt((1 + 2 * np.sum(r[1:m] ** 2)) / n)
    return abs(r[m]) > limit


def deseasonalize(y: np.ndarray, m: int) -> tuple:
    """Classical multiplicative decomposition when the seasonality test fires (positive series): -> (y / s, indices)."""
    y = np.asarray(y, np.float64)
    if not (m and m > 1 and (y > 0).all() and seasonal(y, m)):
        return y, None
    ma = np.convolve(y, np.ones(m) / m, mode="valid")
    if m % 2 == 0:
        ma = np.convolve(ma, [0.5, 0.5], mode="valid")
    off = (len(y) - len(ma)) // 2
    ratio = np.full(len(y), np.nan)
    ratio[off:off + len(ma)] = y[off:off + len(ma)] / ma
    idx = np.array([np.nanmean(ratio[k::m]) for k in range(m)])
    idx = idx / idx.mean()
    return y / idx[np.arange(len(y)) % m], idx


def reseason(idx, n: int, H: int) -> np.ndarray:
    if idx is None:
        return np.ones(H)
    m = len(idx)
    return idx[(n + np.arange(H)) % m]


class Batch:
    """Forecast examples: context y [N, L], past covariates [N, P, L], future covariates [N, F, H], targets [N, H],
    history (for MASE scale) per example, ids and series."""

    def __init__(self, y_ctx, past, fut, y_out, scale_hist, ids, series):
        self.y_ctx, self.past, self.fut, self.y_out = y_ctx, past, fut, y_out
        self.scale_hist, self.ids, self.series = scale_hist, ids, series

    def __len__(self):
        return len(self.y_ctx)


def examples(ds: Dataset, cfg: dict, hist_rows: np.ndarray, target_rows: np.ndarray | None = None,
             trial_cfg: dict | None = None, train: bool = False) -> Batch:
    """train=True: sliding (context, next H) pairs inside hist_rows. Otherwise one example per series: context =
    last L of hist_rows, targets = the series' target_rows (the first H of them)."""
    fs = settings(cfg)
    L = int((trial_cfg or {}).get("window") or fs["context"])
    H = fs["horizon"]
    pc = list((cfg["data"].get("past_covariates") or []))
    fc = list((cfg["data"].get("future_covariates") or []))
    Y, P, Fu, O, S, ids, ser = [], [], [], [], [], [], []
    hidx = series_index(ds, hist_rows)
    tidx = series_index(ds, target_rows) if target_rows is not None else {}
    for e, r in hidx.items():
        y = ds.target[r].astype(np.float32)
        if train:
            for s in range(0, len(r) - L - H + 1, fs["stride"]):
                Y.append(y[s:s + L]); O.append(y[s + L:s + L + H])
                P.append(_cov(ds, pc, r[s:s + L])); Fu.append(_cov(ds, fc, r[s + L:s + L + H]))
                S.append(y[:s + L]); ids.append(f"{e}|{ds.time[r[s + L - 1]]:g}"); ser.append(e)
        else:
            t = tidx.get(e)
            if t is None or len(t) < H or len(r) < L:
                continue
            t = t[:H]
            Y.append(y[-L:]); O.append(ds.target[t].astype(np.float32))
            P.append(_cov(ds, pc, r[-L:])); Fu.append(_cov(ds, fc, t))
            S.append(y); ids.append(f"{e}|{ds.time[r[-1]]:g}"); ser.append(e)
    if not Y:
        return Batch(np.zeros((0, L), np.float32), np.zeros((0, len(pc), L)), np.zeros((0, len(fc), H)),
                     np.zeros((0, H)), [], [], [])
    return Batch(np.stack(Y), np.stack(P), np.stack(Fu), np.stack(O), S, ids, ser)


# ---- metrics -----------------------------------------------------------------------------------------------------
def metrics(b: Batch, point: np.ndarray, quant: np.ndarray | None, qlevels, season: int | None) -> dict:
    y, f = b.y_out.astype(np.float64), np.asarray(point, np.float64)
    err = f - y
    m = season or 1
    scales = []
    for h in b.scale_hist:
        h = np.asarray(h, np.float64)
        scales.append(np.mean(np.abs(h[m:] - h[:-m])) if len(h) > m else np.nan)
    scales = np.asarray(scales)
    ok = np.isfinite(scales) & (scales > 0)
    out = {"n_forecasts": int(len(y)), "horizon": int(y.shape[1]) if y.ndim == 2 else 0,
           "mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err ** 2))),
           "mae_by_horizon": np.mean(np.abs(err), 0).round(6).tolist()}
    out["mase"] = float(np.mean(np.mean(np.abs(err[ok]), 1) / scales[ok])) if ok.any() else \
        {"value": None, "reason": "constant history: seasonal-naive scale is 0"}
    den = np.abs(f) + np.abs(y)
    sm = np.where(den > 0, 200 * np.abs(f - y) / np.where(den > 0, den, 1), 0.0)
    out["smape"] = float(np.mean(sm))
    out["smape_zero_policy"] = "terms with forecast = actual = 0 count as 0"
    if quant is not None:
        q = np.asarray(quant, np.float64)
        pl = []
        for j, a in enumerate(qlevels):
            d = y - q[:, :, j]
            pl.append(np.mean(np.maximum(a * d, (a - 1) * d)))
        out["pinball"] = float(np.mean(pl))
        lo, hi = q[:, :, 0], q[:, :, -1]
        out["coverage"] = float(np.mean((y >= lo) & (y <= hi)))
        out["coverage_target"] = float(qlevels[-1] - qlevels[0])
    else:
        out["pinball"] = {"value": None, "reason": "point forecast (see conformal intervals)"}
        out["coverage"] = {"value": None, "reason": "point forecast"}
    return out


# ---- adapters ----------------------------------------------------------------------------------------------------
def _lag_features(b: Batch) -> tuple[np.ndarray, np.ndarray]:
    """Scale each example by its context (mean |y|); features = scaled context, scaled past covariates (last
    values), future covariates. Returns (X, scale)."""
    sc = np.abs(b.y_ctx).mean(1, keepdims=True) + 1e-6
    parts = [b.y_ctx / sc]
    if b.past.shape[1]:
        parts.append(b.past.reshape(len(b), -1))
    if b.fut.shape[1]:
        parts.append(b.fut.reshape(len(b), -1))
    return np.concatenate(parts, 1).astype(np.float32), sc


ONLINE = ("ets_online", "theta_online", "ets_bank")


def _longest_histories(b: Batch) -> list:
    """One history per series (the longest prefix among its training windows), for global parameter fitting."""
    best: dict = {}
    for h, y, s in zip(b.scale_hist, b.y_out, b.series):
        full = np.concatenate([np.asarray(h, np.float64), np.asarray(y, np.float64)])
        if s not in best or len(full) > len(best[s]):
            best[s] = full
    return list(best.values())


class ForecastAdapter:
    def __init__(self, family: str, horizon: int, season: int | None, qlevels=QUANTILES):
        self.family, self.H, self.m, self.q = family, horizon, season, tuple(qlevels)
        self.model, self.meta = None, {}

    def fit(self, b: Batch, valid, config: dict, budget: dict, callbacks=None) -> dict:
        self.config = config
        f = self.family
        if f in ONLINE:                              # global smoothing parameters, one recursion per series
            from . import online
            hist = _longest_histories(b)
            if f == "ets_bank":
                self.model = online.fit_bank(hist, self.m, float(config.get("lam", 0.9)),
                                             config.get("combine", "select"),
                                             variants=bool(int(config.get("variants", 1))),
                                             mul=bool(int(config.get("mul", 0))))
                if callbacks:
                    callbacks(step=1, fidelity=1.0)
                return {"params": 4 * len(self.model["bank"]),
                        "state_bytes_per_series": online.bank_state_bytes(self.model)}
            self.model = online.fit(hist, online.params_of(f, config, self.m))
            if callbacks:
                callbacks(step=1, fidelity=1.0)
            return {"params": 4, "state_bytes_per_series": online.state_bytes(self.model)}
        if f in ("naive", "seasonal_naive", "ets", "arima", "theta", "comb", "auto_ets"):
            if f == "seasonal_naive" and not self.m:
                raise ValueError("seasonal_naive needs forecast.season")
            return {"params": 0}                     # local models: fitted on each context at prediction time
        if len(b) < 4:
            raise ValueError("too few training windows (context + horizon longer than the series?)")
        X, sc = _lag_features(b)
        Y = b.y_out / sc
        if f == "linear_direct":
            from sklearn.linear_model import Ridge
            self.model = Ridge(alpha=config.get("alpha", 1.0)).fit(X, Y)
        elif f == "trees_direct":
            from sklearn.ensemble import HistGradientBoostingRegressor
            deadline = time.time() + float(budget.get("max_seconds", 1e9))
            self.model = []
            for h in range(self.H):                  # one model per step: a long horizon is checked as it goes
                if h and time.time() > deadline:
                    raise TimeoutError(f"trees_direct: the time budget ran out after {h} of {self.H} horizon steps")
                self.model.append(HistGradientBoostingRegressor(max_iter=config.get("max_iter", 150),
                                                                learning_rate=config.get("learning_rate", 0.1),
                                                                random_state=int(budget.get("seed", 0))).fit(X, Y[:, h]))
        elif f == "mqrnn":
            self._fit_mqrnn(b, valid, config, budget, callbacks)
        else:
            raise ValueError(f"unknown forecast family {f}")
        if callbacks:
            callbacks(step=1, fidelity=1.0)
        return {"params": None}

    def _fit_mqrnn(self, b, valid, config, budget, callbacks):
        import torch
        torch.manual_seed(int(budget.get("seed", 0)))
        torch.set_num_threads(int(budget.get("threads", 1)))
        self.dims = {"w": int(config.get("width", 32)), "Q": len(self.q), "H": self.H, "P": b.past.shape[1],
                     "F": b.fut.shape[1]}
        self.model = mqrnn_net(**self.dims)
        sc = np.abs(b.y_ctx).mean(1, keepdims=True) + 1e-6
        yt = torch.tensor(b.y_ctx / sc, dtype=torch.float32)
        pt, ft = torch.tensor(b.past, dtype=torch.float32), torch.tensor(b.fut, dtype=torch.float32)
        ot = torch.tensor(b.y_out / sc, dtype=torch.float32)
        qs = torch.tensor(self.q, dtype=torch.float32)
        opt = torch.optim.AdamW(self.model.parameters(), lr=float(config.get("lr", 3e-3)))
        bs, epochs = int(config.get("batch", 64)), max(1, int(budget.get("epochs", 20)))
        deadline = time.time() + float(budget.get("max_seconds", 1e9))
        g = torch.Generator().manual_seed(int(budget.get("seed", 0)))
        for ep in range(epochs):
            self.model.train()
            perm = torch.randperm(len(yt), generator=g)
            tot = 0.0
            for i in range(0, len(yt), bs):
                k = perm[i:i + bs]
                opt.zero_grad()
                d = ot[k].unsqueeze(-1) - self.model(yt[k], pt[k], ft[k])
                loss = torch.maximum(qs * d, (qs - 1) * d).mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"mqrnn training diverged: non-finite loss at epoch {ep}")
                loss.backward()
                opt.step()
                tot += loss.item() * len(k)
                if time.time() > deadline:
                    break
            if callbacks:
                callbacks(step=ep + 1, fidelity=(ep + 1) / epochs, value=tot / len(yt))
            if time.time() > deadline:
                break
        self.model.eval()

    def _local(self, y: np.ndarray) -> np.ndarray:
        f, H, m = self.family, self.H, self.m
        if f == "naive":
            return np.repeat(y[-1], H)
        if f == "seasonal_naive":
            if len(y) < m:                          # less than one season of history: naive, counted as fallback
                self.meta["fallbacks"] = self.meta.get("fallbacks", 0) + 1
                return np.repeat(y[-1], H)
            return np.array([y[len(y) - m + (h % m)] for h in range(H)])
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                if f == "theta":
                    from statsmodels.tsa.forecasting.theta import ThetaModel
                    seas = bool(m and m > 1 and seasonal(y, m))
                    mod = ThetaModel(y.astype(np.float64), period=m if seas else 1, deseasonalize=seas,
                                     method="additive" if (y <= 0).any() else "auto").fit()
                    return np.asarray(mod.forecast(H))
                if f == "comb":                    # M4 "Comb": mean of SES, Holt and damped Holt, deseasonalized
                    from statsmodels.tsa.holtwinters import ExponentialSmoothing, Holt, SimpleExpSmoothing
                    z, idx = deseasonalize(y, m)
                    init = {"initialization_method": "estimated"}
                    fc = [SimpleExpSmoothing(z, **init).fit().forecast(H), Holt(z, **init).fit().forecast(H),
                          ExponentialSmoothing(z, trend="add", damped_trend=True, **init).fit().forecast(H)]
                    return np.mean(fc, 0) * reseason(idx, len(y), H)
                if f == "auto_ets":                # ETS forms chosen by AIC (trend none / add / damped x seasonal)
                    from statsmodels.tsa.holtwinters import ExponentialSmoothing
                    best = None
                    seas_opts = [None] + (["add"] + (["mul"] if (y > 0).all() else [])
                                          if m and m > 1 and len(y) >= 2 * m else [])
                    for tr, dmp in ((None, False), ("add", False), ("add", True)):
                        for se in seas_opts:
                            try:
                                fit = ExponentialSmoothing(y.astype(np.float64), trend=tr, damped_trend=dmp, seasonal=se,
                                                           seasonal_periods=m if se else None).fit()
                            except Exception:          # noqa: BLE001
                                continue
                            if np.isfinite(fit.aic) and (best is None or fit.aic < best.aic):
                                best = fit
                    if best is None:
                        raise ValueError("no ETS form could be fitted")
                    return np.asarray(best.forecast(H))
                if f == "ets":
                    from statsmodels.tsa.holtwinters import ExponentialSmoothing
                    seas = "add" if m and len(y) >= 2 * m else None
                    mod = ExponentialSmoothing(y.astype(np.float64), trend=self.config.get("trend") or None,
                                               damped_trend=bool(self.config.get("damped")) and bool(self.config.get("trend")),
                                               seasonal=seas, seasonal_periods=m if seas else None).fit()
                    return np.asarray(mod.forecast(H))
                from statsmodels.tsa.arima.model import ARIMA
                order = (int(self.config.get("p", 1)), int(self.config.get("d", 0)), int(self.config.get("q", 0)))
                return np.asarray(ARIMA(y.astype(np.float64), order=order).fit().forecast(H))
        except ImportError:
            raise ImportError("ETS / ARIMA need statsmodels (pip install sai-automl[forecast])") from None
        except Exception:                          # noqa: BLE001 - a local fit that fails falls back to naive, recorded
            self.meta["fallbacks"] = self.meta.get("fallbacks", 0) + 1
            return np.repeat(y[-1], H)

    def predict(self, b: Batch):
        """-> (point [N, H], quantiles [N, H, Q] or None)."""
        f = self.family
        if f in ONLINE:                              # the device's view: the state after the whole history
            from . import online
            hist = [np.asarray(h, np.float64) if h is not None and len(h) >= len(y) else np.asarray(y, np.float64)
                    for h, y in zip(b.scale_hist, b.y_ctx)]
            if not len(b):
                return np.zeros((0, self.H)), None
            if f == "ets_bank":
                return online.run_bank(hist, self.model, self.H)[0], None
            return online.run(hist, self.model, self.H)[0], None
        if f in ("naive", "seasonal_naive", "ets", "arima", "theta", "comb", "auto_ets"):
            # local models see each series' whole history (as AutoETS does), not only the model context
            hist = [np.asarray(h, np.float64) if h is not None and len(h) >= len(y) else y
                    for h, y in zip(b.scale_hist, b.y_ctx)]
            return np.stack([self._local(np.asarray(h)) for h in hist]) if len(b) else np.zeros((0, self.H)), None
        X, sc = _lag_features(b)
        if f == "linear_direct":
            return self.model.predict(X) * sc, None
        if f == "trees_direct":
            return np.stack([m.predict(X) for m in self.model], 1) * sc, None
        import torch
        with torch.no_grad():
            q = self.model(torch.tensor(b.y_ctx / sc, dtype=torch.float32), torch.tensor(b.past, dtype=torch.float32),
                           torch.tensor(b.fut, dtype=torch.float32)).numpy() * sc[:, :, None]
        q = np.sort(q, axis=2)                      # quantiles never cross
        mid = min(range(len(self.q)), key=lambda j: abs(self.q[j] - 0.5))
        return q[:, :, mid], q

    def save(self, path):
        import pickle
        from pathlib import Path

        from .adapters.base import file_hash, write_meta
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        model = self.model
        if self.family == "mqrnn" and model is not None:          # torch modules are stored as state dicts
            model = {"state_dict": {k: v.numpy() for k, v in model.state_dict().items()}, "dims": self.dims}
        (path / "model.pkl").write_bytes(pickle.dumps({"model": model, "config": getattr(self, "config", {})}, protocol=5))
        meta = {"adapter": "forecast", "family": self.family, "horizon": self.H, "season": self.m,
                "quantiles": list(self.q), "sha256": file_hash(path / "model.pkl")}
        write_meta(path, meta)
        return meta

    def load(self, path):
        import pickle
        from pathlib import Path

        from .adapters.base import file_hash, read_meta
        meta = read_meta(path)
        if file_hash(Path(path) / "model.pkl") != meta["sha256"]:
            raise RuntimeError("checkpoint hash mismatch; refusing to load it")
        d = pickle.loads((Path(path) / "model.pkl").read_bytes())
        self.model, self.config = d["model"], d["config"]
        if self.family == "mqrnn" and isinstance(self.model, dict):
            import torch
            self.dims = self.model["dims"]
            net = mqrnn_net(**self.dims)
            net.load_state_dict({k: torch.tensor(v) for k, v in self.model["state_dict"].items()})
            net.eval()
            self.model = net


def mqrnn_net(w: int, Q: int, H: int, P: int, F: int):
    """MQ-RNN-style network: GRU over (y, past covariates) -> dense head with future covariates -> H x Q quantiles."""
    import torch
    nn = torch.nn

    class MQRNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.rnn = nn.GRU(1 + P, w, batch_first=True)
            self.head = nn.Sequential(nn.Linear(w + F * H, w), nn.ReLU(), nn.Linear(w, H * Q))

        def forward(self, y, past, fut):
            x = torch.cat([y.unsqueeze(-1), past.transpose(1, 2)], -1)
            _, h = self.rnn(x)
            z = torch.cat([h[-1], fut.reshape(len(y), -1)], -1)
            return self.head(z).view(len(y), H, Q)
    return MQRNN()


def make(cand, cfg) -> object:
    fs = settings(cfg)
    if cand.adapter == "foundation":
        from .adapters.foundation import FoundationForecaster
        return FoundationForecaster(cand.family, fs["horizon"], fs["quantiles"])
    if cand.adapter == "custom":
        from .plugins import make_custom
        return make_custom(cand, task="forecasting", horizon=fs["horizon"], season=fs["season"], quantiles=fs["quantiles"])
    return ForecastAdapter(cand.family, fs["horizon"], fs["season"], fs["quantiles"])


# ---- trial ---------------------------------------------------------------------------------------------------------
def run_trial(spec: dict, ds: Dataset, cand, tdir, t0, cost_fn) -> dict:
    import json
    cfg = spec["cfg"]
    fs = settings(cfg)
    primary = cfg["protocol"]["primary_metric"]
    rows, resid, info = [], [], {}
    fallbacks, n_fc = 0, 0
    mlog = open(tdir / "metrics.jsonl", "w")
    for seed in spec["seeds"]:
        for fi, (tr, va) in enumerate(spec["folds"]):
            tr, va = np.asarray(tr), np.asarray(va)
            btr = examples(ds, cfg, tr, None, spec["config"], train=True)
            bva = examples(ds, cfg, tr, va, spec["config"])
            if not len(bva):
                raise ValueError(f"fold {fi}: no series with a full context and horizon")
            ad = make(cand, cfg)
            budget = {"seed": int(seed) * 1000 + fi, "threads": spec["budget"].get("threads", 1),
                      "epochs": max(1, int(round(spec["budget"].get("max_epochs", 20) * spec["fidelity"]))),
                      "max_seconds": min(spec["budget"].get("trial_seconds", 1800),
                                         max(1.0, (spec["budget"].get("deadline") or 1e18) - time.time()))
                      / max(1, len(spec["folds"]) * len(spec["seeds"]))}
            info = ad.fit(btr, bva, spec["config"], budget, None) or {}
            fb0 = (getattr(ad, "meta", None) or {}).get("fallbacks", 0)
            point, quant = ad.predict(bva)
            fallbacks += (getattr(ad, "meta", None) or {}).get("fallbacks", 0) - fb0
            n_fc += len(bva)
            m = metrics(bva, point, quant, fs["quantiles"], fs["season"])
            v = m.get(primary)
            v = v.get("value") if isinstance(v, dict) else v
            row = {"seed": seed, "fold": fi, primary: v, "metrics": {k: x for k, x in m.items() if k != "mae_by_horizon"},
                   "mae_by_horizon": m["mae_by_horizon"], "n_valid": len(bva), "n_train": len(btr)}
            mlog.write(json.dumps(row, default=float) + "\n")
            rows.append(row)
            if seed == spec["seeds"][0]:
                resid.append(np.abs(point - bva.y_out))
            if fi == 0 and seed == spec["seeds"][0]:
                ad.save(tdir / "checkpoint")
    mlog.close()
    vals = [r[primary] for r in rows if r[primary] is not None]
    if not vals:
        return {"status": "FAILED", "reason": f"{primary} undefined on every fold"}
    if n_fc and fallbacks >= n_fc:              # every local fit failed: this is the naive forecast, say so
        return {"status": "FAILED", "reason": f"every local {cand.id} fit failed ({fallbacks} of {n_fc} forecasts "
                                              "fell back to naive); see the model's requirements"}
    agg = {}
    for k in rows[0]["metrics"]:
        xs = [r["metrics"][k] for r in rows if isinstance(r["metrics"].get(k), (int, float))]
        if xs:
            agg[k] = {"mean": float(np.mean(xs)), "std": float(np.std(xs))}
    R = np.concatenate(resid) if resid else np.zeros((0, fs["horizon"]))
    (tdir / "predictions_dev.json").write_text(json.dumps({"abs_residuals": R.tolist()}))
    return {"status": "COMPLETED", "primary": float(np.mean(vals)), "primary_std": float(np.std(vals)),
            "primary_float": float(np.mean(vals)), "primary_int8": None, "metric_basis": "float",
            "first_fold": rows[0][primary], "metrics": agg, "per_group": {}, "worst_group": None,
            "folds": len(spec["folds"]), "seeds": spec["seeds"], "n_examples": int(sum(r["n_valid"] for r in rows)),
            "fit": info, "mae_by_horizon": np.mean([r["mae_by_horizon"] for r in rows], 0).tolist(),
            "local_fallbacks": {"naive_fallbacks": fallbacks, "forecasts": n_fc} if fallbacks else None,
            "cost": cost_fn(t0, info)}


def conformal(abs_resid: np.ndarray, alpha: float) -> dict:
    from .calibration import conformal_quantile
    q = [conformal_quantile(abs_resid[:, h], 1 - alpha) for h in range(abs_resid.shape[1])]
    bad = [h + 1 for h, v in enumerate(q) if not np.isfinite(v)]
    out = {"method": "split_conformal_per_horizon", "alpha": alpha, "q_by_horizon": q, "n": int(len(abs_resid)),
           "calibrated": not bad}
    if bad:                     # ceil((n + 1)(1 - alpha)) > n: no finite bound reaches the level with n backtests
        out["uncalibrated_horizons"] = bad
        out["note"] = (f"{len(abs_resid)} development backtests are too few for {100 * (1 - alpha):g} % coverage: "
                       f"the interval is unbounded (uncalibrated) at horizon(s) {bad}")
    return out


def evaluate(ds_dev: Dataset, ds_test: Dataset, cfg: dict, ad, trial_cfg: dict, cal: dict | None,
             anomaly: dict | None = None) -> dict:
    """Sealed test: context from the end of the development data (and earlier test windows, already observed by
    then), targets from the test windows."""
    fs = settings(cfg)
    H, tw = fs["horizon"], fs["test_windows"]
    full = _concat(ds_dev, ds_test)
    nd = ds_dev.n
    out_b, points, quants = [], [], []
    for w in range(tw):
        hist, tgt = [], []
        for e, r in series_index(full).items():
            dev_r = r[r < nd]
            test_r = r[r >= nd]
            hist.append(np.concatenate([dev_r, test_r[:w * H]]))
            tgt.append(test_r[w * H:(w + 1) * H])
        b = examples(full, cfg, np.concatenate(hist), np.concatenate(tgt), trial_cfg)
        p, q = ad.predict(b)
        out_b.append(b); points.append(p); quants.append(q)
    b = Batch(np.concatenate([x.y_ctx for x in out_b]), np.concatenate([x.past for x in out_b]),
              np.concatenate([x.fut for x in out_b]), np.concatenate([x.y_out for x in out_b]),
              sum([x.scale_hist for x in out_b], []), sum([x.ids for x in out_b], []), sum([x.series for x in out_b], []))
    P = np.concatenate(points)
    Q = np.concatenate(quants) if all(q is not None for q in quants) else None
    m = metrics(b, P, Q, fs["quantiles"], fs["season"])
    if Q is None and cal and cal.get("q_by_horizon"):
        qh = np.asarray(cal["q_by_horizon"], np.float64)
        fin = np.isfinite(qh)
        m["conformal_target"] = 1 - cal["alpha"]
        m["conformal_calibrated"] = bool(fin.all())
        if fin.any():           # coverage over the calibrated horizons only: an infinite bound covers by construction
            m["conformal_coverage"] = float(np.mean(np.abs(P - b.y_out)[:, fin] <= qh[None, fin]))
        else:
            m["conformal_coverage"] = None
        if not fin.all():
            m["conformal_uncalibrated_horizons"] = [int(h) + 1 for h in np.flatnonzero(~fin)]
    per = {}
    for s in sorted(set(b.series), key=str):
        k = np.array([x == s for x in b.series])
        per[str(s)] = {"n": int(k.sum()), "mae": float(np.mean(np.abs(P[k] - b.y_out[k])))}
    out = {"metrics": m, "per_group": per, "n": int(len(b)), "ids": b.ids, "pred": P.tolist()}
    if anomaly and anomaly.get("threshold") is not None and getattr(ad, "family", "") == "ets_bank":
        # alarms over the test samples (the device sees dev history then the test samples one by one)
        from . import online
        alarms = n_test = changes = 0
        flags, cflags = {}, {}
        cu = anomaly.get("cusum") or {}
        for e, r in series_index(full).items():
            res = online.bank_residuals([full.target[r].astype(np.float64)], ad.model)[0]
            s = np.abs(res)
            test = r >= nd
            st = s[test]
            a = np.isfinite(st) & (st > anomaly["threshold"])
            alarms += int(a.sum())
            n_test += int(len(st))
            flags[str(e)] = np.flatnonzero(a).tolist()
            if cu.get("h") is not None:          # the CUSUM runs over the whole history, alarms counted on test
                first = int(np.flatnonzero(test)[0]) if test.any() else len(res)
                ch = [i - first for i in online.cusum(res, cu["k"], cu["h"]) if i >= first]
                cflags[str(e)] = ch
                changes += len(ch)
        out["anomaly"] = {"threshold": anomaly["threshold"], "target_far": anomaly["far"], "test_points": n_test,
                          "alarms": alarms, "alarm_rate": alarms / max(n_test, 1), "alarm_index_by_series": flags}
        if cu.get("h") is not None:
            out["anomaly"].update(change_alarms=changes, change_index_by_series=cflags, cusum=cu)
    return out


def _concat(a: Dataset, b: Dataset) -> Dataset:
    cols = {k: np.concatenate([a.columns[k], b.columns[k]]) for k in a.columns}
    cat = lambda x, y: None if x is None else np.concatenate([x, y])       # noqa: E731
    return Dataset(a.kind, a.task, a.features, np.concatenate([a.target, b.target]), cols, a.categorical,
                   cat(a.entity, b.entity), cat(a.run, b.run), cat(a.time, b.time), cat(a.weight, b.weight))


def validate(cfg: dict, problems: list):
    f = cfg.setdefault("forecast", {})
    if not isinstance(f, dict):
        problems.append("forecast must be a mapping")
        return
    isint = lambda v: isinstance(v, int) and not isinstance(v, bool)      # noqa: E731 - true is not a horizon
    for k, lo, hi in (("horizon", 1, 10000), ("context", 2, 100000), ("backtests", 1, 50), ("test_windows", 1, 50),
                      ("stride", 1, 10000)):
        v = f.setdefault(k, {"horizon": 12, "context": 48, "backtests": 3, "test_windows": 1, "stride": 1}[k])
        if not isint(v) or not lo <= v <= hi:
            problems.append(f"forecast.{k} must be an integer {lo}..{hi}")
    # the season is a state buffer per series (online models, the device's RAM) and a lag table: bounded like the
    # horizon (a yearly season of hourly data is 8,760)
    if f.get("season") is not None and (not isint(f["season"]) or not 2 <= f["season"] <= MAX_SEASON):
        problems.append(f"forecast.season must be an integer 2..{MAX_SEASON}")
    q = f.setdefault("quantiles", list(QUANTILES))
    if not isinstance(q, list) or len(q) < 2 or len(q) > 99 or \
            not all(isinstance(x, (int, float)) and not isinstance(x, bool) and 0 < x < 1 for x in q) or \
            any(b <= a for a, b in zip(q, q[1:])):
        problems.append("forecast.quantiles: an increasing list of 2 to 99 levels in (0, 1)")
    d = cfg.get("data") or {}
    if not d.get("time") and not d.get("handle"):
        problems.append("forecasting needs data.time")
    for k in ("past_covariates", "future_covariates"):
        if d.get(k) is not None and not isinstance(d[k], list):
            problems.append(f"data.{k} must be a list of column names")
