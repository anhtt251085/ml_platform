# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Simulated INT8 for deep candidates (roadmap N3): what an INT8 deployment (SAI is INT8) would score.

Weights: symmetric per-output-channel INT8 (Conv / Linear; per-tensor for recurrent and attention matrices).
Activations: asymmetric per-tensor INT8 at the network input and at the output of every Conv, Linear, recurrent,
attention and normalization module, with ranges observed on calibration examples (PTQ) or tracked with an
exponential moving average while training (QAT, straight-through estimator via torch's fake-quantize ops).

This is a simulation for *ranking* candidates: SAI's own quantizer and bit-exact program decide the deployed
numbers (the platform checks them when a winner becomes a project)."""

from __future__ import annotations

import copy

import numpy as np

QMIN, QMAX = -128, 127


def _torch():
    import torch
    return torch


class _WeightFQ:
    """Parametrization: per-channel symmetric fake-quant of a weight to `bits` bits (8, or 4 for the research-only
    INT4 comparison, roadmap L6); gradients pass straight through."""

    def __init__(self, per_channel: bool, bits: int = 8):
        self.per_channel, self.bits = per_channel, bits

    def module(self):
        torch = _torch()
        per_channel = self.per_channel
        qmax = 2 ** (self.bits - 1) - 1
        qmin = -qmax - 1

        class FQ(torch.nn.Module):
            def forward(self, w):
                if per_channel and w.dim() >= 2:
                    amax = w.detach().abs().reshape(w.shape[0], -1).amax(1).clamp_min(1e-8)
                    scale = (amax / qmax).float()
                    zp = torch.zeros(w.shape[0], dtype=torch.int32, device=w.device)
                    return torch.fake_quantize_per_channel_affine(w, scale, zp, 0, qmin, qmax)
                amax = float(w.detach().abs().max().clamp_min(1e-8))
                return torch.fake_quantize_per_tensor_affine(w, amax / qmax, 0, qmin, qmax)
        return FQ()


class _ActFQ:
    """Observer + fake-quant for one activation tensor."""

    def __init__(self, momentum: float = 0.01):
        self.lo, self.hi, self.mode, self.m = None, None, "observe", momentum

    def observe(self, x):
        lo, hi = float(x.detach().min()), float(x.detach().max())
        if self.lo is None:
            self.lo, self.hi = lo, hi
        elif self.mode == "qat":
            self.lo += self.m * (lo - self.lo)
            self.hi += self.m * (hi - self.hi)
        else:
            self.lo, self.hi = min(self.lo, lo), max(self.hi, hi)

    def qparams(self):
        if not (np.isfinite(self.lo) and np.isfinite(self.hi)):
            # a diverged network (or inf / NaN inputs) has no INT8 grid: say so instead of a NaN zero point
            raise FloatingPointError(f"non-finite activation range [{self.lo}, {self.hi}]: cannot quantize to INT8")
        lo, hi = min(self.lo, 0.0), max(self.hi, 0.0)
        scale = max((hi - lo) / 255.0, 1e-8)
        zp = int(round(QMIN - lo / scale))
        return scale, max(QMIN, min(QMAX, zp))

    def __call__(self, x):
        torch = _torch()
        if self.mode in ("observe", "qat"):
            self.observe(x)
        if self.mode == "observe":
            return x
        s, z = self.qparams()
        return torch.fake_quantize_per_tensor_affine(x, s, z, QMIN, QMAX)


def _fq_output(fq):
    def hook(_mod, _inp, out):
        if isinstance(out, tuple):                 # RNN (output, state) / attention (output, weights)
            return (fq(out[0]),) + tuple(out[1:])
        return fq(out)
    return hook


def attach(net, qat: bool = False, weight_bits: int = 8):
    """Add fake-quant (INT8 activations, `weight_bits` weights) to a network in place. Returns a handle with
    .calibrate(X) and .freeze()."""
    torch = _torch()
    from torch.nn.utils import parametrize
    nn = torch.nn
    acts, hooks = [], []
    for mod in list(net.modules()):
        if isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Linear)):
            parametrize.register_parametrization(mod, "weight", _WeightFQ(True, weight_bits).module())
        elif isinstance(mod, (nn.GRU, nn.LSTM, nn.RNN)):
            for name, _ in list(mod.named_parameters(recurse=False)):
                if name.startswith("weight"):
                    parametrize.register_parametrization(mod, name, _WeightFQ(False, weight_bits).module())
        if isinstance(mod, (nn.Conv1d, nn.Conv2d, nn.Linear, nn.GRU, nn.LSTM, nn.RNN, nn.MultiheadAttention,
                            nn.LayerNorm, nn.BatchNorm1d)) or getattr(mod, "fq_output", False):
            # (fq_output: a wrapper whose inner layer is applied functionally, e.g. a SAME-padded convolution)
            fq = _ActFQ()
            acts.append(fq)
            hooks.append(mod.register_forward_hook(_fq_output(fq)))
    inp = _ActFQ()
    acts.append(inp)
    hooks.append(net.register_forward_pre_hook(lambda _m, args: (inp(args[0]),) + tuple(args[1:])))
    for a in acts:
        a.mode = "qat" if qat else "observe"

    class Handle:
        def calibrate(self, X, batch: int = 128):
            net.eval()
            with torch.no_grad():
                for i in range(0, len(X), batch):
                    net(torch.tensor(X[i:i + batch], dtype=torch.float32))
            self.freeze()

        def freeze(self):
            for a in acts:
                if a.lo is None:
                    a.lo, a.hi = -1.0, 1.0
                a.mode = "quant"

        def ranges(self):
            return [(a.lo, a.hi) for a in acts]

        def remove(self):
            for h in hooks:
                h.remove()
    hd = Handle()
    hd.acts = acts
    return hd


def int8_copy(adapter, X_calib: np.ndarray, n: int = 256, weight_bits: int = 8):
    """A deep adapter's simulated quantized twin (PTQ): copy, attach fake-quant, calibrate on up to n examples.
    A model fine-tuned with QAT (round 18) keeps the activation ranges it was trained with (meta["qat_ranges"],
    the ranges an export would ship) instead of recalibrating. weight_bits=4 gives the research-only INT4-weight
    twin (SAI deploys INT8 today)."""
    q = copy.deepcopy(adapter)
    h = attach(q.net, weight_bits=weight_bits)
    rr = (getattr(adapter, "meta", None) or {}).get("qat_ranges")
    if rr and weight_bits == 8 and len(rr) == len(h.acts):
        for a, (lo, hi) in zip(h.acts, rr):
            a.lo, a.hi = float(lo), float(hi)
        h.freeze()
    else:
        h.calibrate(X_calib[:n])
    q.net.eval()
    return q, h


def int8_twin(adapter, X_calib: np.ndarray, n: int = 256):
    """The INT8 twin the engine scores: the adapter's own (`adapter.int8_twin`, e.g. a platform architecture that
    quantizes exactly as its exporter does) or the generic simulated one (int8_copy)."""
    own = getattr(adapter, "int8_twin", None)
    if callable(own):
        return own(X_calib, n)
    return int8_copy(adapter, X_calib, n)


def drop(float_v, int8_v, lower_better: bool, relative: bool = False):
    """How much INT8 loses against float (positive: worse), in the metric's units; relative to |float| for
    lower-is-better error metrics (relative=True). None when either is undefined."""
    if float_v is None or int8_v is None:
        return None
    d = (float(int8_v) - float(float_v)) if lower_better else (float(float_v) - float(int8_v))
    return d / max(abs(float(float_v)), 1e-12) if relative else d
