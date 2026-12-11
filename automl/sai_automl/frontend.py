# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""What a feature front end costs on the device, for any deployment profiler (static estimate).

A model that reads features (spectrogram, ROCKET / MiniRocket kernels) needs, besides the model's own memory:
RAM for the raw input (the window, or for a streaming int16 spectrogram only n_fft samples per channel), a work
buffer, a float feature buffer (none when features are quantized straight into the int8 model input) and the model
input; flash for the generated tables; and time. The search uses these numbers as part of every resource
constraint and objective (ram_total_bytes, flash_total_bytes), so a configuration whose front end does not fit is
rejected before it is trained. A profiler that measures the front end itself (the SAI Platform compiles it)
reports a "frontend" entry and this estimate is not used."""

from __future__ import annotations

import math

import numpy as np


def _shape(fe: dict) -> tuple[int, int]:
    """(feature count, work floats) of a front end."""
    T, C = int(fe["raw_length"]), int(fe.get("channels") or 1)
    if T < 1 or C < 1:
        raise ValueError(f"front end needs a positive window and channel count (got {T} x {C})")
    if fe["type"] == "logband_stft":
        nf = int(fe["n_fft"])
        if nf < 2 or int(fe["bands"]) < 1:
            raise ValueError(f"logband_stft needs n_fft >= 2 and bands >= 1 (got {nf}, {fe['bands']})")
        frames = 1 + (T - nf) // max(1, nf // 2) if T >= nf else 0
        return C * min(int(fe["bands"]), nf // 2 + 1) * frames, 2 * nf
    from .adapters.rocket import n_features
    keep = float(fe.get("keep_fraction") or 1.0)
    if fe["type"] == "rocket":
        return n_features("rocket", {"kernels": int(fe["kernels"]), "keep": keep}), T
    if fe["type"] == "minirocket":
        if fe.get("params"):
            return int(fe["params"]["n_features"]), 3 * T
        return n_features("minirocket", {"features": int(fe.get("n_features") or 840), "keep": keep}), 3 * T
    raise ValueError(f"unknown front end {fe['type']}")


def cost(fe: dict) -> dict:
    T, C = int(fe["raw_length"]), int(fe.get("channels") or 1)
    i16 = fe.get("input") == "int16"
    n_feat, work = _shape(fe)
    held = int(fe["n_fft"]) if (i16 and fe["type"] == "logband_stft") else T
    raw = (2 if i16 else 4) * C * held
    table, ops = (8 * C if i16 else 0), 0
    if fe["type"] == "logband_stft":
        nf = int(fe["n_fft"])
        frames = n_feat // max(1, C * min(int(fe["bands"]), nf // 2 + 1))
        table += 4 * (int(fe["bands"]) + 1) + 8 * nf + 12      # band edges + window, cos, sin tables + their struct
        ops = C * frames * (5 * nf * int(math.log2(nf)) + 4 * nf)
    elif fe["type"] == "rocket":
        from .adapters.rocket import _kernels
        ks = _kernels(int(fe["kernels"]), C, T, int(fe.get("seed", 0)))[:n_feat // 2]
        table += sum(16 + 4 * len(w) + len(ch) + 16 for w, _, _, _, ch in ks)       # + the per-feature scaler
        ops = sum(len(ch) * T + len(w) * (T + 2 * pad - (len(w) - 1) * A) for w, _, A, pad, ch in ks)
    else:
        from .adapters.rocket import minirocket_fit
        p = fe.get("params")
        if not p:
            from .adapters.rocket import prune_minirocket
            mc = int(fe.get("max_channels") or 0)       # the units read at most mc channels (round 17)
            p = minirocket_fit(np.zeros((1, min(C, mc) if mc > 0 else C, T)), int(fe.get("n_features") or 840),
                               int(fe.get("seed", 0)),
                               fe.get("arith") or "float", "unit", int(fe.get("max_dilation") or 0),
                               int(fe.get("stride") or 1))
            if p["n_features"] > n_feat:          # pruned: features spread over the units
                p = prune_minirocket(p, np.unique(np.linspace(0, p["n_features"] - 1, n_feat).astype(int)))
        u = p["units"]
        table += sum(14 + 12 * len(x["biases"]) + len(x["channels"]) for x in u)      # + per-feature scaler
        ops = sum(len(x["channels"]) * T + max(0, T + 2 * x["pad"] - 8 * x["dilation"]) * (11 + len(x["biases"]))
                  for x in u)
        if p.get("arith") == "int" and i16:            # the streaming C front end: its fitted instruction count
            from .adapters.rocket import ring_channels, stream_cost
            ops = stream_cost(p, T, len(ring_channels(p)))
            table += len(ring_channels(p))                # the ring's channel remap
    feat = 0 if i16 else 4 * n_feat
    p_ = fe.get("params") or {}
    if fe["type"] == "minirocket" and i16 and (p_.get("arith") or fe.get("arith")) == "int":
        # streaming integer MiniRocket: the receptive field of every channel the units read (the ring keeps only
        # those: channel remap, round 17) and one uint16 count per feature
        from .adapters.rocket import ring_channels
        dmax = max((int(x["dilation"]) for x in p["units"]), default=0)
        raw = 2 * len(ring_channels(p)) * (8 * dmax + 1)
        work = (2 * n_feat + 84 + 3) // 4           # 2 bytes per feature + the stream state (19 words + 8), in floats below
    return {"type": fe["type"], "input": "int16" if i16 else "float32", "raw_bytes": raw, "work_bytes": 4 * work,
            "feature_bytes": feat, "input_bytes": n_feat, "ram_bytes": raw + 4 * work + feat + n_feat,
            "table_bytes": table, "code_bytes": None, "flash_bytes": table, "ops": int(ops),
            "latency_ms": None, "streaming": bool(i16 and fe["type"] == "logband_stft"),
            "evidence": {"ram_bytes": "static_estimate (engine)", "flash_bytes": "static_estimate (tables only)",
                         "ops": "operation count (estimate)"}}


def add_estimate(rep: dict, fe: dict) -> dict:
    """Add the front end to a profiler's report: rep["frontend"], ram_total_bytes, flash_total_bytes."""
    fr = cost(fe)
    rep["frontend"] = fr
    if rep.get("ram_bytes") is not None:
        rep["ram_total_bytes"] = rep["ram_bytes"] + fr["ram_bytes"]
    if rep.get("flash_bytes") is not None:
        rep["flash_total_bytes"] = rep["flash_bytes"] + fr["flash_bytes"]
    return rep
