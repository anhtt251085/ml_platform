# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Robustness suite (roadmap L5, spec section 9 shift tests): how the frozen model holds up when the inputs
degrade the way field data does.

Perturbations act on the raw examples (windows [N, C, T] or the numeric feature table) *before* the fitted
pipeline, inside the single opening of the sealed test set (they never select a model):

  noise_snr30 / 20 / 10   additive Gaussian noise at a signal-to-noise ratio (dB), per channel / feature
  gain_drift              per-channel gain error, uniform +-10 %
  offset_drift            per-channel offset, uniform +-5 % of the channel RMS
  dead_channel_<i>        one channel (sequence) or feature (tabular) stuck at zero / missing
  speed_5pct              time stretch +-5 % (machine speed / supply frequency change; sequences only)

Hosts add domain perturbations with `register(name, fn)`; fn(X, rng) -> X of the same shape (the SAI Platform
registers its bearing / motor physics model). The unseen-machine case is the group holdout itself
(worst group in the test report)."""

from __future__ import annotations

import zlib

import numpy as np

_EXTRA: dict = {}
DEFAULT = ["noise_snr30", "noise_snr20", "noise_snr10", "gain_drift", "offset_drift", "dead_channel", "speed_5pct"]


def register(name: str, fn):
    _EXTRA[name] = fn


def resolve(cfg: dict) -> list:
    """Register the perturbations a study declares as import paths (robustness.extra: {name: "pkg.mod:fn"}), so
    trial workers in other processes have them too. Returns problems (a failing import is reported, not fatal)."""
    import importlib
    bad = []
    for name, path in ((cfg.get("robustness") or {}).get("extra") or {}).items():
        if name in _EXTRA:
            continue
        try:
            mod, fn = str(path).split(":", 1)
            register(name, getattr(importlib.import_module(mod), fn))
        except Exception as e:                  # noqa: BLE001
            bad.append(f"{name}: {type(e).__name__}: {e}"[:200])
    return bad


def names_for(cfg: dict, key: str = "perturbations") -> list:
    sec = cfg.get("augment" if key == "train" else "robustness") or {}
    given = sec.get("perturbations")
    return list(given) if given else DEFAULT + sorted(set(registered()) | set(((cfg.get("robustness") or {})
                                                                               .get("extra") or {})))


def augment(X: np.ndarray, names: list, rng: np.random.Generator, copies: int = 1):
    """Training-time field augmentation (the same perturbations the robustness suite tests): `copies` extra
    copies of the examples, each example perturbed by one perturbation drawn at random. Returns (X_aug, index into
    the original examples)."""
    X = np.asarray(X, np.float64)
    outs, idx = [], []
    usable = [n for n in names if n != "dead_channel"] + (["dead_channel"] if "dead_channel" in names else [])
    for _ in range(max(0, int(copies))):
        pick = rng.integers(len(usable), size=len(X))
        Y = X.copy()
        for k, name in enumerate(usable):
            m = np.flatnonzero(pick == k)
            if not len(m):
                continue
            if name == "dead_channel":
                c = rng.integers(X.shape[1], size=len(m))
                Y[m, c] = 0.0 if X.ndim >= 3 else np.nan
                continue
            got = dict(perturbations(X[m], [name], int(rng.integers(1 << 30))))
            if name in got:
                Y[m] = got[name]
        outs.append(Y)
        idx.append(np.arange(len(X)))
    if not outs:
        return X[:0], np.zeros(0, np.int64)
    return np.concatenate(outs), np.concatenate(idx)


def registered() -> list:
    return sorted(_EXTRA)


def _axis_rms(X):
    if X.ndim >= 3:
        ax = tuple(range(2, X.ndim))
        return np.sqrt(np.nanmean(X ** 2, axis=ax, keepdims=True)) + 1e-9
    return np.nanstd(X, axis=0, keepdims=True) + 1e-9


def _noise(X, rng, snr_db):
    return X + rng.normal(size=X.shape) * _axis_rms(X) / (10 ** (snr_db / 20))


def _per_channel(X, rng, lo, hi):
    shape = (X.shape[0], X.shape[1]) + (1,) * (X.ndim - 2) if X.ndim >= 3 else (1, X.shape[1])
    return rng.uniform(lo, hi, shape)


def _speed(X, rng, pct):
    N, C, T = X.shape
    out = np.empty_like(X)
    t = np.arange(T)
    for i in range(N):
        src = np.clip(t * (1 + rng.uniform(-pct, pct) / 100), 0, T - 1)
        out[i] = np.stack([np.interp(src, t, X[i, c]) for c in range(C)])
    return out


def perturbations(X: np.ndarray, names: list, seed: int = 0):
    """Yield (name, perturbed X) for each requested perturbation that applies to this input kind."""
    X = np.asarray(X, np.float64)
    seq = X.ndim == 3
    for name in names:
        # stable across processes (str hash() is salted per process): reproducible perturbations and reports
        rng = np.random.default_rng(seed + (zlib.crc32(name.encode()) % 10_000))
        if name.startswith("noise_snr"):
            yield name, _noise(X, rng, float(name[len("noise_snr"):]))
        elif name == "gain_drift":
            yield name, X * (1 + _per_channel(X, rng, -0.10, 0.10))
        elif name == "offset_drift":
            yield name, X + _per_channel(X, rng, -0.05, 0.05) * _axis_rms(X)
        elif name == "dead_channel":
            for c in range(min(X.shape[1], 8)):
                Y = X.copy()
                if X.ndim >= 3:
                    Y[:, c] = 0.0
                else:
                    Y[:, c] = np.nan                       # the fitted pipeline imputes a missing feature
                yield f"dead_channel_{c}", Y
        elif name.startswith("speed_") and seq and X.ndim == 3:
            yield name, _speed(X, rng, float(name[len("speed_"):].rstrip("pct")))
        elif name in _EXTRA:
            Y = _EXTRA[name](X.copy(), rng)
            if Y is not None:                          # None: not applicable to this input kind
                yield name, np.asarray(Y, np.float64)


def run(ex, predict, score, names: list, seed: int = 0) -> dict:
    """predict(examples) -> predictions; score(predictions) -> primary. Returns {name: primary}."""
    from .preprocess import Examples
    out = {}
    for name, Xp in perturbations(ex.X, names, seed):
        exp = Examples(Xp.astype(ex.X.dtype if ex.X.dtype != object else np.float64), ex.y, ex.ids, ex.groups,
                       ex.weight, ex.cat, ex.times)
        try:
            out[name] = score(predict(exp))
        except Exception as e:                  # noqa: BLE001 - a perturbation the model cannot take is a result
            out[name] = f"failed: {type(e).__name__}: {e}"[:200]
    return out
