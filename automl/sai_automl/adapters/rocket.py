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


def to_counts(X: np.ndarray, q: float) -> np.ndarray:
    """Integer MiniRocket's input: normalised windows on an int16 grid of q counts per unit (int64 for the sums).
    NaN (a missing sample at inference) counts as 0, +-inf saturates: never an undefined integer cast."""
    v = np.nan_to_num(np.asarray(X, np.float64) * q, nan=0.0, posinf=32767.0, neginf=-32768.0)
    return np.clip(np.round(v), -32768, 32767).astype(np.int64)


def minirocket_fit(X: np.ndarray, n_features: int, seed: int, arith: str = "float", mix: str = "unit",
                   max_dilation: int = 0, stride: int = 1) -> dict:
    """Fit MiniRocket's parameters on training windows [N, C, T]: dilations, per (dilation, kernel) unit a channel
    subset, padding and biases (quantiles of the unit's output on one random training window, at low-discrepancy
    quantile levels). Returns JSON-able tables, the same ones the C front end reads.
    arith "int": the windows become int16 counts (q counts per normalised unit, the peak at 80 % of the range) and
    the biases integer thresholds on the integer kernel output, so the MCU runs it without floating point.
    mix "dilation": one channel subset per dilation (all 84 kernels of a dilation read the same channels), so the
    C front end computes the channel sum and the nine-tap sum once per dilation instead of once per unit.
    stride (integer arithmetic only: 1, 2 or 4): the features count every stride-th output position, so the MCU does
    about stride times less work; the biases are still quantiles of every position."""
    stride = int(stride or 1)
    if stride not in (1, 2, 4) or (stride > 1 and arith != "int"):
        raise Unsupported("MiniRocket stride is 1, 2 or 4, and above 1 needs integer arithmetic")
    q = None
    if arith == "int":
        m = float(np.max(np.abs(X))) if np.size(X) else 0.0
        if not np.isfinite(m):
            raise ValueError("MiniRocket integer arithmetic needs finite windows (NaN or infinite values found)")
        q = 32767.0 / (1.25 * m) if m > 0 else 1.0
        X = to_counts(X, q)
    else:
        X = np.asarray(X, np.float64)
    N, C, T = X.shape
    if T < 9:
        raise Unsupported("MiniRocket needs windows of at least 9 samples")
    rng = np.random.default_rng(seed)
    per_k = max(1, int(n_features) // 84)
    n_dil = min(per_k, 32)
    # max_dilation > 0 caps the receptive field (8 * dilation + 1 samples): a streaming front end then keeps only
    # that many samples per channel instead of the window
    reach = (T - 1) / 8 if not max_dilation else min((T - 1) / 8, float(max_dilation))
    max_exp = np.log2(max(1.0, reach))
    dil, cnt = np.unique(np.floor(2.0 ** np.linspace(0, max_exp, n_dil)).astype(int), return_counts=True)
    cnt = (cnt * (per_k / n_dil)).astype(int)
    i = 0
    while cnt.sum() < per_k:
        cnt[i % len(cnt)] += 1
        i += 1
    units, q_i = [], 0
    for di, (d, nb) in enumerate(zip(dil.tolist(), cnt.tolist())):
        if mix == "dilation":
            nc = int(np.clip(2 ** rng.uniform(0, np.log2(min(C, 9) + 1)), 1, C))
            chs_d = sorted(int(c) for c in rng.choice(C, nc, replace=False))
        for ki, taps in enumerate(TAPS):
            pad = 4 * d if (di + ki) % 2 == 0 else 0
            if mix == "dilation":
                chs = chs_d
            else:
                nc = int(np.clip(2 ** rng.uniform(0, np.log2(min(C, 9) + 1)), 1, C))
                chs = sorted(int(c) for c in rng.choice(C, nc, replace=False))
            ex = X[int(rng.integers(N)), chs].sum(0)[None]
            out = _conv9(ex, d, pad, taps)[0]
            qs = [((q_i + j + 1) * PHI) % 1 for j in range(nb)]
            q_i += nb
            b = np.quantile(out, qs).tolist() if out.size else [0.0] * nb
            # integer thresholds sorted within the unit (the same features, permuted): the streaming C front end
            # then counts one kernel output with a binary search and one histogram increment
            b = sorted(int(np.floor(v)) for v in b) if q else [float(v) for v in b]
            units.append({"dilation": int(d), "pad": int(pad), "taps": list(taps), "channels": chs, "biases": b})
    out = {"type": "minirocket", "n_features": sum(len(u["biases"]) for u in units), "units": units}
    if q:
        out.update(arith="int", q=q)
    if stride > 1:
        out["stride"] = stride
    return out


def minirocket_transform(X: np.ndarray, params: dict) -> np.ndarray:
    if params.get("arith") == "int":                 # exact integers, as the C runs them
        Xc = to_counts(X, params["q"])
        F = np.empty((Xc.shape[0], params["n_features"]), np.float32)
        j = 0
        for u in params["units"]:
            out = _conv9(Xc[:, u["channels"]].sum(1), u["dilation"], u["pad"], u["taps"])[:, ::params.get("stride", 1)]
            for b in u["biases"]:
                F[:, j] = (out > int(b)).mean(1) if out.shape[1] else 0.0
                j += 1
        return F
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


# Instructions of the streaming integer C front end (sai_minirocket_stream_push, RV32 -O2), fitted to QEMU instruction
# counts (tools/fit_frontend_cost.py): per group tap evaluation (nine taps; + per channel), per unit output (+ per
# binary-search step over sorted thresholds, or per feature when unsorted), per sample (+ per ring channel: the
# channels the units read, round 17's channel remap; + per unit: the push loop visits every unit), per feature (the
# window's output). Re-fitted in round 17 (remapped ring) on 61 configurations (1-24 channels, 51-256 samples,
# stride 1 / 2 / 4, spread or unit-pruned, sorted or not, 2-6 of 12 / 24 channels read): median error 2.1 %, max 10.6 %.
STREAM_COST = {"group": 2.22, "group_ch": 91.71, "unit": 64.0, "unit_step": 11.34, "unit_feat": 11.6,
               "sample": 0.0, "sample_ch": 32.12, "sample_unit": 9.92, "feature": 128.64}


def stream_evaluations(params: dict, T: int) -> dict:
    """How often the streaming C front end evaluates each group's taps and each unit's kernel in one window of T
    samples (replays its loop: positions whose last tap is the current sample, every stride-th position, the padded
    units' last positions at the window end)."""
    s = int(params.get("stride", 1))
    units = params["units"]
    out = {"groups": [], "units": []}
    i = 0
    while i < len(units):
        j = i + 1
        key = (units[i]["dilation"], tuple(units[i]["channels"]))
        while j < len(units) and (units[j]["dilation"], tuple(units[j]["channels"])) == key:
            j += 1
        d = int(key[0])
        lasts = set()
        for u in units[i:j]:
            outs = T + 2 * int(u["pad"]) - 8 * d
            n = (outs + s - 1) // s if outs > 0 else 0
            out["units"].append((n, len(u["biases"]), u["biases"] == sorted(u["biases"])))
            lasts.update(p + 8 * d - int(u["pad"]) for p in range(0, max(0, outs), s))
        out["groups"].append((len(lasts), len(key[1])))
        i = j
    return out


def ring_channels(params: dict) -> list:
    """The input channels the units read, sorted: the rows the streaming C front end keeps in its ring (channel
    remap, round 17). Unit pruning on many-channel data often leaves only a few of them."""
    return sorted({int(c) for u in params["units"] for c in u["channels"]})


def stream_cost(params: dict, T: int, channels: int) -> float:
    """Instructions per window of the streaming integer front end on the MCU (see STREAM_COST). channels: the rows
    of its ring (len(ring_channels(params)): the per-sample normalisation runs for those only)."""
    import math
    k, ev = STREAM_COST, stream_evaluations(params, T)
    c = sum(n * (k["group"] + k["group_ch"] * nch) for n, nch in ev["groups"])
    for n, nb, srt in ev["units"]:
        c += n * (k["unit"] + (k["unit_step"] * max(1, math.ceil(math.log2(nb + 1))) if srt else k["unit_feat"] * nb))
    return (c + T * (k["sample"] + k["sample_ch"] * channels + k["sample_unit"] * len(params["units"]))
            + k["feature"] * params["n_features"])


def unit_cost(u: dict, T: int, stride: int = 1) -> float:
    """One unit's share of stream_cost, as if it were alone in its group (for cost-aware pruning)."""
    return stream_cost({"units": [u], "stride": stride, "n_features": 0}, T, 0) - T * STREAM_COST["sample"]
    # (includes the unit's share of the per-sample loop, T * sample_unit)


def n_features(family: str, config: dict) -> int:
    """Features the head reads for a configuration, after pruning (`keep`: the fraction of features, or of ROCKET
    kernels, kept by the head's weight magnitude). Deterministic, so a deployment spec can be built from the config."""
    keep = float(config.get("keep", 1.0))
    if family == "minirocket":
        total = 84 * max(1, int(config.get("features", 840)) // 84)
        return total if keep >= 1 else max(8, int(round(keep * total)))
    k = int(config.get("kernels", 2000))
    return 2 * (k if keep >= 1 else max(1, int(round(keep * k))))


def prune_minirocket(params: dict, cols) -> dict:
    """MiniRocket tables restricted to feature columns `cols` (sorted): each unit keeps the biases whose features
    survive, units with none are dropped. Feature order is preserved, so transform(pruned) == transform(full)[:, cols]."""
    keep, j, units = set(int(c) for c in cols), 0, []
    for u in params["units"]:
        bs = [b for i, b in enumerate(u["biases"]) if j + i in keep]
        j += len(u["biases"])
        if bs:
            units.append({**u, "biases": bs})
    return {**params, "units": units, "n_features": sum(len(u["biases"]) for u in units),
            "pruned_from": params.get("pruned_from", params["n_features"])}


def best_channels(X: np.ndarray, y: np.ndarray, k: int, classification: bool, n_features: int, seed: int,
                  arith: str = "float", mix: str = "unit", max_dilation: int = 0, stride: int = 1) -> list:
    """The k input channels a MiniRocket ridge head weighs most (sorted): a MiniRocket of at most 840 features on
    every channel, a ridge head, and per channel the |weight| of the features of the units that read it (shared
    equally among a unit's channels)."""
    from sklearn.linear_model import RidgeClassifierCV, RidgeCV
    from sklearn.preprocessing import StandardScaler
    C = X.shape[1]
    p = minirocket_fit(X, min(int(n_features), 840), seed + 7919, arith, mix, max_dilation, stride)
    F = StandardScaler().fit_transform(minirocket_transform(X, p))
    alphas = np.logspace(-3, 3, 10)
    m = (RidgeClassifierCV(alphas=alphas) if classification else RidgeCV(alphas=alphas)).fit(F, y)
    imp = np.abs(np.atleast_2d(m.coef_)).sum(0)
    score, j = np.zeros(C), 0
    for u in p["units"]:
        w = float(imp[j:j + len(u["biases"])].sum()) / len(u["channels"])
        j += len(u["biases"])
        for c in u["channels"]:
            score[c] += w
    return sorted(int(c) for c in np.argsort(-score, kind="stable")[:k])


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
            arith = config.get("arith", "float")
            fit_args = (int(config.get("features", 840)), int(budget.get("seed", 0)), arith, config.get("mix", "unit"),
                        int(config.get("max_dilation", 0)), int(config.get("stride", 1)) if arith == "int" else 1)
            mc = int(config.get("max_channels", 0) or 0)
            if 0 < mc < X.shape[1]:
                # many-channel data: the units may read only the mc channels the head weighs most (a first, smaller
                # MiniRocket ranks them), so the streaming C front end keeps mc ring rows instead of C (round 17)
                chosen = best_channels(X, y, mc, self.classification, *fit_args)
                mr = minirocket_fit(X[:, chosen], *fit_args)
                mr["units"] = [{**u, "channels": [chosen[c] for c in u["channels"]]} for u in mr["units"]]
                mr["max_channels"] = mc
            else:
                mr = minirocket_fit(X, *fit_args)
            self.state = {"minirocket": mr}
            F = minirocket_transform(X, mr)
            ks = None
        else:
            ks = _kernels(int(config.get("kernels", 2000)), X.shape[1], X.shape[2], int(budget.get("seed", 0)))
            self.state = {"kernels": ks}
            F = _features(X, ks)
        alphas = np.logspace(-3, 3, 10)

        def ridge(F_):
            sc_ = StandardScaler().fit(F_)
            m_ = (RidgeClassifierCV(alphas=alphas) if self.classification else RidgeCV(alphas=alphas)).fit(
                sc_.transform(F_), y)
            return sc_, m_
        sc, m = ridge(F)
        n_keep = n_features(self.family, config)
        if n_keep < F.shape[1]:                  # prune: keep what the head weighs most, refit on it
            imp = np.abs(np.atleast_2d(m.coef_)).sum(0)
            if self.family == "minirocket" and config.get("prune", "unit") in ("unit", "cost"):
                # whole (kernel, dilation) units: the MCU's time is per unit (one convolution each), so keep the
                # units the head weighs most (mean |weight| of their features) with all their features; the last
                # one is trimmed to its best features so exactly n_keep remain. "cost": the units with the most
                # head weight per instruction of the streaming C front end (fewer channels, larger dilations)
                spans, j = [], 0
                for u in self.state["minirocket"]["units"]:
                    spans.append((j, j + len(u["biases"])))
                    j += len(u["biases"])
                if config.get("prune") == "cost":
                    mr_, T_ = self.state["minirocket"], X.shape[2]
                    cost_ = [unit_cost(u, T_, mr_.get("stride", 1)) for u in mr_["units"]]
                    score = [float(imp[a:b].sum()) / c if c > 0 else 0.0 for (a, b), c in zip(spans, cost_)]
                    order = sorted(range(len(spans)), key=lambda k: -score[k])
                else:
                    order = sorted(range(len(spans)), key=lambda k: -float(imp[spans[k][0]:spans[k][1]].mean()))
                cols_l = []
                for k in order:
                    a, b = spans[k]
                    take = np.arange(a, b)
                    if len(cols_l) + len(take) > n_keep:
                        take = take[np.argsort(-imp[a:b], kind="stable")[:n_keep - len(cols_l)]]
                    cols_l += take.tolist()
                    if len(cols_l) >= n_keep:
                        break
                cols = np.sort(np.asarray(cols_l, int))
                self.state["minirocket"] = prune_minirocket(self.state["minirocket"], cols)
            elif self.family == "minirocket":
                cols = np.sort(np.argsort(-imp, kind="stable")[:n_keep])
                self.state["minirocket"] = prune_minirocket(self.state["minirocket"], cols)
            else:
                kimp = imp[0::2] + imp[1::2]
                kept = np.sort(np.argsort(-kimp, kind="stable")[:n_keep // 2])
                cols = np.stack([2 * kept, 2 * kept + 1], 1).reshape(-1)
                self.state.update(kernels=[ks[i] for i in kept], keep=[int(i) for i in kept])
            F = F[:, cols]
            sc, m = ridge(F)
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
        sc = self.state["scaler"]                  # the C front end's tables + the head's per-feature scaler,
        std = {"mean": [float(v) for v in sc.mean_], "scale": [float(v) for v in sc.scale_]}   # without unpickling
        if self.state.get("minirocket"):
            (path / "frontend.json").write_text(json.dumps({**self.state["minirocket"], "standardize": std}))
        else:
            (path / "frontend.json").write_text(json.dumps({"type": "rocket", "keep": self.state.get("keep"),
                                                            "n_features": int(len(sc.mean_)), "standardize": std}))
        meta = {"adapter": "rocket", "family": self.family, "sha256": file_hash(path / "model.pkl")}
        write_meta(path, meta)
        return meta

    def load(self, path: Path):
        meta = read_meta(path)
        f = Path(path) / "model.pkl"
        if file_hash(f) != meta["sha256"]:
            raise RuntimeError("checkpoint hash mismatch; refusing to load it")
        self.state = pickle.loads(f.read_bytes())
