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


def front_end(cfg: dict, trial_cfg: dict | None = None) -> dict:
    """Window / decimation / spectral bands of a trial: searched values from the trial config (N5), else the
    study's data settings. `align` is the largest searched window, so every window choice predicts the same
    examples (identical example ids: the target cohort never changes with the window)."""
    tc = trial_cfg or {}
    sfe = (cfg.get("search") or {}).get("front_end") or {}
    d = cfg.get("data") or {}
    W = int(tc.get("window") or d.get("window") or 64)
    align = max([W] + [int(x) for x in sfe.get("window") or []] + [int(d.get("window") or W)])
    out = {"window": W, "align": align, "decimate": int(tc.get("decimate") or 1), "bands": int(tc.get("bands") or 4)}
    fmts = sfe.get("input_format") or [d.get("input_format") or "float32"]
    out["input_format"] = tc.get("input_format") or fmts[0]
    if sfe.get("stft_nfft"):                    # spectrogram front end for 2-D models on 1-D signals
        out["stft"] = {"n_fft": int(tc.get("stft_nfft") or sfe["stft_nfft"][0]),
                       "bands": int(tc.get("stft_bands") or (sfe.get("stft_bands") or [16])[0])}
    return out


def band_edges(nb: int, bands: int) -> np.ndarray:
    """Exactly min(bands, nb) non-empty, log-spaced frequency bands over nb bins (narrow bands at low frequency)."""
    B = min(int(bands), nb)
    e = np.round(np.geomspace(1, nb + 1, B + 1)).astype(int) - 1
    e[0] = 0
    for i in range(1, B + 1):                 # at least one bin per band, then keep the top edge at nb
        e[i] = max(e[i], e[i - 1] + 1)
    for i in range(B, 0, -1):
        e[i] = min(e[i], nb - (B - i))
    e[-1] = nb
    return e


def spectrogram(X: np.ndarray, n_fft: int, bands: int) -> np.ndarray:
    """Windows [N, C, T] -> log band spectrogram [N, C, bands, frames]: Hann-windowed STFT (hop n_fft / 2), magnitude
    pooled into `bands` log-spaced frequency bands, log1p. Raises when the window is shorter than n_fft."""
    X = np.asarray(X, np.float64)
    N, C, T = X.shape
    hop = max(1, n_fft // 2)
    if T < n_fft:
        raise ValueError(f"window of {T} samples is shorter than the STFT size {n_fft}")
    frames = 1 + (T - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(frames)[:, None]
    seg = X[:, :, idx] * np.hanning(n_fft)                   # [N, C, frames, n_fft]
    mag = np.abs(np.fft.rfft(seg, axis=-1))                  # [N, C, frames, n_fft/2+1]
    nb = mag.shape[-1]
    edges = band_edges(nb, bands)
    pooled = np.stack([mag[..., a:b].mean(-1) for a, b in zip(edges[:-1], edges[1:])], -1)
    return np.log1p(pooled).transpose(0, 1, 3, 2).astype(np.float32)     # [N, C, bands, frames]


def input_scale(cfg: dict, ds: Dataset, rows: np.ndarray | None = None) -> float:
    """Sensor units per int16 count for int16 inputs: data.input_scale (the device's ADC scale) when given, else the
    peak of the given rows (default: every row of `ds`) with 25 % headroom (the platform's rule), so no training
    value saturates. The scale is a fitted constant like any other: inside a trial it comes from the fold's
    training rows, for the release from all development rows; it is then frozen in the selection manifest and
    reused for the sealed test, predict() and the exports (never recomputed from the data being scored)."""
    given = (cfg.get("data") or {}).get("input_scale")
    if given:
        return float(given)
    if ds.kind == "sequence_windows":
        W = ds.windows if rows is None else ds.windows[np.asarray(rows, np.int64)]
        m = float(np.nanmax(np.abs(W))) if W.size else 0.0
    else:
        sel = slice(None) if rows is None else np.asarray(rows, np.int64)
        m = max([float(np.nanmax(np.abs(ds.columns[c][sel].astype(np.float64))))
                 for c in ds.features if len(ds.columns[c][sel])] or [0.0])
    return (m * 1.25 / 32767.0) if np.isfinite(m) and m > 0 else 1.0


def as_int16(X: np.ndarray, scale: float) -> np.ndarray:
    """What an int16 device input keeps of a window: values rounded to the count grid, saturated at int16."""
    return (np.clip(np.round(X / scale), -32768, 32767) * scale).astype(np.float32)


def _decimate(X: np.ndarray, d: int) -> np.ndarray:
    if d <= 1:
        return X
    T = X.shape[-1] // d * d
    if T < d:
        raise ValueError(f"window too short to decimate by {d}")
    return X[..., X.shape[-1] - T:].reshape(*X.shape[:-1], T // d, d).mean(-1).astype(np.float32)


def build(ds: Dataset, rows: np.ndarray, cfg: dict, trial_cfg: dict | None = None,
          scale: float | None = None) -> Examples:
    """scale: the int16 input scale to quantize with (int16 inputs only). Callers pass the fitted one (the fold's
    training scale, or the frozen development scale); None computes it from every row of `ds`."""
    rows = np.asarray(rows, np.int64)
    fe = front_end(cfg, trial_cfg)
    if fe["input_format"] == "int16" and scale is None:
        scale = input_scale(cfg, ds)
    if ds.kind == "tabular":
        num = ds.numeric_matrix(rows).astype(np.float64)
        cat = {c: ds.columns[c][rows].astype(str) for c in ds.categorical if c in ds.features}
        g = ds.entity[rows] if ds.entity is not None else None
        return Examples(num, ds.target[rows], np.array([f"r{i}" for i in rows], dtype=object), g,
                        ds.weight[rows] if ds.weight is not None else None, cat,
                        ds.time[rows] if ds.time is not None else None)
    if ds.kind == "image":                     # frames / spectrograms: no windowing, ids are dataset rows
        src = getattr(ds, "source_rows", None)
        g = ds.entity[rows] if ds.entity is not None else None
        return Examples(ds.windows[rows].astype(np.float32), ds.target[rows],
                        np.array([f"w{i}" for i in (src[rows] if src is not None else rows)], dtype=object), g,
                        times=(src[rows] if src is not None else rows).astype(np.float64))
    if ds.kind == "sequence_windows":
        g = ds.entity[rows] if ds.entity is not None else None
        X = ds.windows[rows].astype(np.float32)
        tc = trial_cfg or {}
        if tc.get("window"):                       # searched window: the last W samples of each stored window (causal)
            if int(tc["window"]) > X.shape[-1]:
                raise ValueError(f"window {tc['window']} is longer than the stored windows ({X.shape[-1]})")
            X = X[..., X.shape[-1] - int(tc["window"]):]
        if fe["input_format"] == "int16":
            X = as_int16(X, scale)
        src = getattr(ds, "source_rows", None)
        order = (src[rows] if src is not None else rows).astype(np.float64)
        return Examples(_decimate(X, fe["decimate"]), ds.target[rows],
                        np.array([f"w{i}" for i in (src[rows] if src is not None else rows)], dtype=object), g,
                        times=order)
    # sequence_long: windows inside each entity (and run) after the split
    W, hop, align = fe["window"], int(cfg["data"]["hop"]), fe["align"]
    ent = ds.entity[rows]
    run = ds.run[rows] if ds.run is not None else np.array([""] * len(rows), dtype=object)
    t = ds.time[rows] if ds.time is not None else rows.astype(np.float64)
    chans = np.stack([ds.columns[c][rows].astype(np.float32) for c in ds.features])   # [C, n]
    Xs, ys, ids, gs, ts = [], [], [], [], []
    keys = sorted(set(zip(ent.tolist(), run.tolist())))
    for e, r in keys:
        m = np.flatnonzero((ent == e) & (run == r))
        m = m[np.argsort(t[m], kind="stable")]
        for e_ in range(align - 1, len(m), hop):          # same window ends for every window choice
            seg = m[e_ - W + 1:e_ + 1]
            Xs.append(chans[:, seg])
            ys.append(ds.target[rows[seg[-1]]])
            ids.append(f"{e}|{r}|{t[seg[-1]]:g}")
            gs.append(e)
            ts.append(t[seg[-1]])
    if not Xs:
        return Examples(np.zeros((0, len(ds.features), W), np.float32), ds.target[:0], np.array([], dtype=object),
                        np.array([], dtype=object))
    X = np.stack(Xs).astype(np.float32)
    if fe["input_format"] == "int16":
        X = as_int16(X, scale)
    X = _decimate(X, fe["decimate"])
    if not np.isfinite(X).all():          # missing samples inside a window: zero after scaling (masking is ongoing);
        X = np.where(np.isfinite(X), X, 0.0).astype(np.float32)     # +-inf too (nan_to_num would make them 3e38)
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
def image_features(X: np.ndarray, grid: int = 4) -> np.ndarray:
    """Per channel: mean, std, min, max, gradient energy and a grid x grid block-average map (classical models and
    anomaly baselines on frames)."""
    X = np.asarray(X, np.float64)
    N, C, H, W = X.shape
    out = [X.mean((2, 3)), X.std((2, 3)), X.min((2, 3)), X.max((2, 3)),
           np.abs(np.diff(X, axis=2)).mean((2, 3)) + np.abs(np.diff(X, axis=3)).mean((2, 3))]
    gh, gw = min(grid, H), min(grid, W)
    hb, wb = np.linspace(0, H, gh + 1).astype(int), np.linspace(0, W, gw + 1).astype(int)
    for i in range(gh):
        for j in range(gw):
            out.append(X[:, :, hb[i]:hb[i + 1], wb[j]:wb[j + 1]].mean((2, 3)))
    return np.concatenate(out, 1)


class Pipeline:
    """fit(train examples) -> state; transform(examples) -> model input. `view` = 'table' (classical models: the
    tabular matrix, or window features for sequences) or 'sequence' (deep sequence models: [N, C, T])."""

    def __init__(self, view: str, bands: int = 4, stft: dict | None = None):
        self.view = view
        self.bands = int(bands)
        self.state: dict = {"stft": stft} if stft else {}

    def _frames(self, X: np.ndarray) -> np.ndarray:
        """Image view on 1-D windows: the spectrogram front end (settings kept in the pipeline state)."""
        st = self.state.get("stft")
        if X.ndim == 3 and st:
            return spectrogram(X, st["n_fft"], st["bands"])
        return X

    def _table(self, ex: Examples) -> np.ndarray:
        if ex.X.ndim == 4:
            return image_features(ex.X)
        return window_features(ex.X, self.bands)[0] if ex.X.ndim == 3 else ex.X

    def fit(self, ex: Examples) -> "Pipeline":
        if self.view == "image":
            F = self._frames(ex.X)
            if F.ndim != 4:
                raise ValueError("image models need [N, C, H, W] examples (or 1-D windows with a spectrogram front end)")
            m, s = F.mean(axis=(0, 2, 3)), F.std(axis=(0, 2, 3))
            self.state = {**({"stft": self.state["stft"]} if self.state.get("stft") else {}),
                          "mean": m.tolist(), "std": np.where(s < 1e-8, 1.0, s).tolist()}
            return self
        if self.view == "sequence":
            if ex.X.ndim != 3:
                raise ValueError("sequence models need sequence examples")
            Xs = np.where(np.isfinite(ex.X), ex.X, np.nan)
            m = np.nan_to_num(np.nanmean(Xs, axis=(0, 2))) if np.isfinite(Xs).any() else np.zeros(ex.X.shape[1])
            s = np.nan_to_num(np.nanstd(Xs, axis=(0, 2))) if np.isfinite(Xs).any() else np.ones(ex.X.shape[1])
            self.state = {"mean": m.tolist(), "std": np.where(s < 1e-8, 1.0, s).tolist()}
            return self
        Xn = np.asarray(self._table(ex), np.float64)
        Xn = np.where(np.isinf(Xn), np.nan, Xn)            # +-inf is missing, like NaN (imputed, never scaled)
        if len(Xn) and np.isnan(Xn).all(0).any():
            med = np.zeros(Xn.shape[1])                    # an all-missing column: imputed with 0 (no warning noise)
            ok = ~np.isnan(Xn).all(0)
            med[ok] = np.nanmedian(Xn[:, ok], 0)
        else:
            med = np.nanmedian(Xn, 0) if len(Xn) else np.zeros(Xn.shape[1])
        med = np.where(np.isfinite(med), med, 0.0)
        Xi = np.where(np.isnan(Xn), med, Xn)
        mu, sd = (Xi.mean(0), Xi.std(0)) if len(Xi) else (np.zeros(Xi.shape[1]), np.ones(Xi.shape[1]))
        cats = {}
        for c, v in (ex.cat or {}).items():
            vals, cnt = np.unique(v, return_counts=True)
            cats[c] = [str(x) for x, n in sorted(zip(vals, cnt), key=lambda z: -z[1])[:50]]
        self.state = {"median": med.tolist(), "mean": mu.tolist(), "std": np.where(sd < 1e-12, 1.0, sd).tolist(),
                      "categories": cats}
        return self

    def transform(self, ex: Examples) -> np.ndarray:
        st = self.state
        if self.view == "image":
            m = np.asarray(st["mean"], np.float32)[None, :, None, None]
            s = np.asarray(st["std"], np.float32)[None, :, None, None]
            return ((self._frames(ex.X) - m) / s).astype(np.float32)
        if self.view == "sequence":
            m = np.asarray(st["mean"], np.float32)[None, :, None]
            s = np.asarray(st["std"], np.float32)[None, :, None]
            return ((ex.X - m) / s).astype(np.float32)
        Xn = np.asarray(self._table(ex), np.float64)
        med = np.asarray(st["median"])
        if Xn.ndim != 2 or Xn.shape[1] != len(med):
            raise ValueError(f"expected {len(med)} input features, got {Xn.shape[1] if Xn.ndim == 2 else Xn.shape}")
        Xi = np.where(np.isfinite(Xn), Xn, med)
        out = [(Xi - np.asarray(st["mean"])) / np.asarray(st["std"])]
        for c, vocab in st["categories"].items():
            v = ex.cat[c]
            oh = np.zeros((len(v), len(vocab) + 1))
            lut = {x: i for i, x in enumerate(vocab)}
            for i, x in enumerate(v):
                oh[i, lut.get(str(x), len(vocab))] = 1.0          # last column: unseen category
            out.append(oh)
        return np.concatenate(out, 1).astype(np.float32)
