# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Fit the streaming integer MiniRocket cost model (sai_automl.adapters.rocket.STREAM_COST) to instruction counts.

Builds the streaming C front end (frontends/sai_features.c) for RV32 (the MD6605 port, -O2) with generated tables for
varied configurations (channels, window, features, stride, sorted / unsorted thresholds), runs one window on QEMU with
instruction counting, and fits the model's terms by non-negative least squares. Prints the constants, the per-config
error, and with --write updates STREAM_COST in place.

    python tools/fit_frontend_cost.py [--write]

Needs SAI_MD6605_GCC (riscv-none-elf-gcc) and qemu-system-riscv32; does not need the SAI compiler."""

from __future__ import annotations

import argparse
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "automl")]
H = ROOT / "harness"

BENCH = r"""
#include <stdint.h>
#include "sai_hil_port.h"
#include "sai_features.h"
#include "sai_frontend_config.h"
#include "vec.h"
static void puts_(const char *s) { while (*s) port_putc(*s++); }
static void putu(uint32_t v) { char b[11]; int i = 10; b[i] = 0; do { b[--i] = (char)('0' + v % 10u); v /= 10u; } while (v); puts_(b + i); }
static int16_t ring[SAI_FRONTEND_RING_CHANNELS * SAI_FRONTEND_RING_LEN];
static uint16_t counts[NF];
static float out[NF];
int main(void) {
    port_init();
    sai_minirocket_stream_t s;
    if (sai_minirocket_stream_init_remap(&s, SAI_FRONTEND_CHANNELS, SAI_FRONTEND_RAW_LENGTH, SAI_FRONTEND_STRIDE,
            (int)(sizeof sai_frontend_units / sizeof sai_frontend_units[0]), sai_frontend_units,
            sai_frontend_thresholds, sai_frontend_ring_chans, sai_frontend_qa, sai_frontend_qb, sai_frontend_feat_a,
            sai_frontend_feat_b, ring, SAI_FRONTEND_RING_LEN, counts, sai_frontend_ring_src,
            SAI_FRONTEND_RING_CHANNELS)) { puts_("BAD\n"); port_exit(1); }
    uint32_t best = 0xffffffffu;
    for (int w = 0; w < 2; w++) {
        uint32_t t0 = port_cycles();
        for (int t = 0; t < SAI_FRONTEND_RAW_LENGTH; t++) {
            int16_t smp[SAI_FRONTEND_CHANNELS];
            for (int c = 0; c < SAI_FRONTEND_CHANNELS; c++) smp[c] = raw[c * SAI_FRONTEND_RAW_LENGTH + t];
            sai_minirocket_stream_push(&s, smp, out, 0, 0);
        }
        uint32_t dt = port_cycles() - t0;
        if (dt < best) best = dt;
    }
    puts_("CYC "); putu(best); puts_("\n");
    port_exit(0);
}
"""

# (channels, window, features, keep fraction, max dilation, stride, selection, seed). selection: "spread" (features
# at random: units keep one or a few sorted thresholds), "units" (whole units, sorted: what unit pruning keeps),
# "unsorted" (whole units, thresholds unsorted: models frozen before round 13)
CONFIGS = [(c, t, f, k, md, s, sel, seed)
           for seed, (c, t) in enumerate([(1, 128), (2, 200), (3, 256), (6, 100), (3, 64), (4, 160), (3, 206)])
           for f, k, md, s, sel in [(840, 0.2, 8, 1, "spread"), (1680, 0.1, 8, 2, "spread"),
                                    (6720, 0.05, 8, 1, "units"), (6720, 0.05, 8, 2, "units"),
                                    (840, 0.25, 4, 4, "units"), (3360, 0.05, 0, 1, "units"),
                                    (840, 0.2, 8, 1, "unsorted"), (6720, 0.05, 8, 2, "unsorted")]]
# many-channel data with the channel remap (round 17): the units read a few of 12 / 24 channels
CONFIGS += [(c, t, 6720, 0.05, 8, s, sel, 20 + i)
            for i, (c, t, s, sel) in enumerate([(24, 51, 1, "units:4"), (24, 51, 2, "units:2"), (12, 100, 1, "units:3"),
                                                (24, 51, 1, "units"), (12, 100, 2, "units:6")])]


def columns(p: dict, T: int, C: int) -> list:
    """The cost model's terms for one configuration (STREAM_COST order)."""
    from sai_automl.adapters.rocket import ring_channels, stream_evaluations
    ev = stream_evaluations(p, T)
    C = len(ring_channels(p))                # the per-sample loop normalises the ring's channels only (round 17)
    g = sum(n for n, _ in ev["groups"])
    gc = sum(n * nch for n, nch in ev["groups"])
    u = sum(n for n, _, _ in ev["units"])
    us = sum(n * max(1, math.ceil(math.log2(nb + 1))) for n, nb, srt in ev["units"] if srt)
    uf = sum(n * nb for n, nb, srt in ev["units"] if not srt)
    return [g, gc, u, us, uf, T, T * C, T * len(p["units"]), p["n_features"]]


KEYS = ["group", "group_ch", "unit", "unit_step", "unit_feat", "sample", "sample_ch", "sample_unit", "feature"]


def measure(cfg, work: Path) -> tuple[list, int]:
    from backend import features
    from sai_automl.adapters.rocket import minirocket_fit, prune_minirocket
    C, T, nfeat, keep, md, stride, sel, seed = cfg
    rng = np.random.default_rng(seed)
    X = (rng.normal(0, 1, (2, C, T)) + np.sin(np.arange(T) / 5)).astype(np.float32)
    mc = int(sel.split(":")[1]) if ":" in sel else 0
    if mc:                                   # the units read mc of the C channels (max_channels): ring remap
        chosen = sorted(rng.choice(C, mc, replace=False).tolist())
        p = minirocket_fit(X[:, chosen], nfeat, seed, "int", "unit", md, stride)
        p["units"] = [{**u, "channels": [chosen[c] for c in u["channels"]]} for u in p["units"]]
    else:
        p = minirocket_fit(X, nfeat, seed, "int", "unit", md, stride)
    n_keep = max(8, int(round(keep * p["n_features"])))
    if sel == "spread":                      # features spread at random (units with one or a few thresholds)
        cols = np.sort(rng.choice(p["n_features"], n_keep, replace=False))
    else:                                    # whole units, as unit pruning keeps them (many thresholds per unit)
        cols, j = [], 0
        for k_ in rng.permutation(len(p["units"])):
            a_ = sum(len(u["biases"]) for u in p["units"][:k_])
            cols += list(range(a_, a_ + len(p["units"][k_]["biases"])))
            if len(cols) >= n_keep:
                break
        cols = np.sort(np.asarray(cols[:n_keep]))
    p = prune_minirocket(p, cols)
    if sel == "unsorted":
        p = {**p, "units": [{**u, "biases": u["biases"][::-1]} for u in p["units"]]}
    p["standardize"] = {"mean": [0.5] * p["n_features"], "scale": [0.1] * p["n_features"]}
    fe = {"type": "minirocket", "raw_length": T, "channels": C, "params": p, "input": "int16",
          "input_scale": features.choose_input_scale(X), "norm": {"mean": [0.0] * C, "std": [1.0] * C}}
    (work / "sai_frontend_config.h").write_text(features.config_header(fe))
    xs = features.quantize_input(fe, X[:1])[0]
    (work / "vec.h").write_text(f"#define NF {p['n_features']}\nstatic const int16_t raw[] = "
                                f"{{{', '.join(map(str, xs.ravel().tolist()))}}};\n")
    (work / "bench.c").write_text(BENCH)
    cc = os.environ.get("SAI_MD6605_GCC") or "riscv-none-elf-gcc"
    elf = work / "b.elf"
    r = subprocess.run([cc, "-march=rv32imafc_zicsr", "-mabi=ilp32", "-O2", "-ffunction-sections", "-fdata-sections",
                        "-fsigned-char", "-msmall-data-limit=8", "-I", str(work), "-I", str(features.SRC), "-I", str(H),
                        str(work / "bench.c"), str(features.SRC / "sai_features.c"), str(H / "ports" / "qemu_virt_rv32.c"),
                        str(H / "startup_rv32.S"), "-nostartfiles", "--specs=nano.specs", "--specs=nosys.specs",
                        "-Wl,--gc-sections", "-T", str(H / "ld" / "qemu_virt_rv32.ld"), "-lm", "-lgcc", "-o", str(elf)],
                       capture_output=True, text=True)
    if r.returncode:
        raise SystemExit(r.stderr[-2000:])
    q = subprocess.run(["qemu-system-riscv32", "-M", "virt", "-bios", "none", "-nographic", "-monitor", "none",
                        "-icount", "shift=0", "-kernel", str(elf)], capture_output=True, text=True, timeout=600)
    m = re.search(r"CYC (\d+)", q.stdout)
    if not m:
        raise SystemExit(f"no count for {cfg}: {q.stdout[-300:]}")
    return columns(p, T, C), int(m.group(1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--write", action="store_true", help="update STREAM_COST in sai_automl/adapters/rocket.py")
    a = ap.parse_args()
    from scipy.optimize import nnls
    rows, ys = [], []
    with tempfile.TemporaryDirectory() as d:
        for cfg in CONFIGS:
            x, y = measure(cfg, Path(d))
            rows.append(x)
            ys.append(y)
            print(cfg, y, flush=True)
    A, y = np.asarray(rows, float), np.asarray(ys, float)
    w = 1.0 / y                                          # relative error: small and large windows alike
    coef, _ = nnls(A * w[:, None], y * w)
    pred = A @ coef
    err = pred / y - 1
    const = {k: round(float(v), 2) for k, v in zip(KEYS, coef)}
    print("STREAM_COST =", const)
    print(f"relative error: median {np.median(np.abs(err)):.1%}, max {np.max(np.abs(err)):.1%} over {len(y)} configs")
    if a.write:
        f = ROOT / "automl" / "sai_automl" / "adapters" / "rocket.py"
        s = f.read_text()
        s2 = re.sub(r"STREAM_COST = \{[^}]*\}", "STREAM_COST = " + repr(const).replace("'", '"'), s, count=1)
        f.write_text(s2)
        print("wrote", f)


if __name__ == "__main__":
    main()
