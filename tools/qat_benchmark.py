# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Round 18: float vs PTQ INT8 vs QAT INT8 of the MCU-deployable networks on the benchmark datasets
(tools/benchmark_suite.py: UCR / UEA official TRAIN / TEST splits and the platform demo tasks).

Per (dataset, method, seed), with benchmark_suite's training recipe (AdamW, early stopping on a stratified 20 % of
TRAIN, per-channel normalisation from TRAIN):
  * float accuracy on TEST;
  * PTQ INT8 accuracy on TEST: the engine's INT8 twin, calibrated on TRAIN (the platform's exporter scheme for the
    architecture-library networks, the engine's generic simulation for the built-in cnn1d / recurrent ones);
  * QAT INT8 accuracy on TEST: the engine's QAT fine-tune (`--qat-epochs`, default 3, at least `--qat-min-steps`
    optimiser steps, default 200, as the engine; a tenth of the learning rate, the PTQ ranges fixed) on a copy, then
    its INT8 twin;
  * the engine's decision (sai_automl.trial.qat_step's rule): auto fine-tunes when PTQ loses more than 1 point
    against float on the 20 % early-stopping part, and keeps QAT only when its INT8 is better there. "final" is the
    INT8 accuracy of what auto would keep. QAT is always measured, so its effect is reported even where auto skips it.

    python tools/qat_benchmark.py [--jobs 3] [--only GunPoint ...] [--methods cnn1d lib:cnn-1d-s] [--seeds 17]

Results are cached in var/qat_benchmark_cache.jsonl (an interrupted run resumes); the summary is printed as
Markdown and written to var/qat_benchmark.json."""

from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "automl"), str(ROOT / "tools")]
import _toolenv  # noqa: E402

_toolenv.isolate("sai-qatbench-")

from benchmark_suite import DEMO, UCR, UEA, _norm, _split, lib_layers, load  # noqa: E402

METHODS = ["cnn1d", "lib:cnn-1d-s", "lib:ds-tcn-s", "lib:res-tcn-s", "lib:gru-s"]
CACHE = ROOT / "var" / "qat_benchmark_cache.jsonl"
THRESHOLD = 0.01


def _acc(p, y):
    return float((np.argmax(p, 1) == y).mean())


def run_one(job: tuple) -> dict:
    name, method, seed, qat_epochs, min_steps = job
    import torch
    torch.set_num_threads(1)
    from sai_automl.adapters.quant import int8_twin
    Xtr, ytr, Xte, yte, _ = load(name)
    Xtr, Xte = _norm(Xtr, Xte)
    classes = np.unique(np.concatenate([ytr, yte]))
    ytr, yte = np.searchsorted(classes, ytr), np.searchsorted(classes, yte)
    K = len(classes)
    tr, va = _split(ytr, seed)
    steps = math.ceil(len(tr) / 32)
    epochs = int(min(400, max(40, math.ceil(600 / steps))))
    if method == "cnn1d":
        from sai_automl.adapters.deep import DeepAdapter
        ad = DeepAdapter("cnn1d", True, K, True)
        cfg = {"width": 32, "layers": 2, "kernel": 5, "lr": 1e-3, "batch": 32}
    else:
        from backend.automl_spec import SpecAdapter
        ad = SpecAdapter(task="sequence_classification", n_classes=K, classification=True,
                         options={"layers": lib_layers(method.split(":", 1)[1])})
        cfg = {"width": 1.0, "lr": 1e-3, "batch": 32}
    t0 = time.time()
    ad.fit((Xtr[tr], ytr[tr]), (Xtr[va], ytr[va]) if len(va) else None, cfg,
           {"seed": seed, "epochs": epochs, "patience": max(10, epochs // 8)})
    t_fit = time.time() - t0
    qa, _ = int8_twin(ad, Xtr[tr])
    row = {"dataset": name, "method": method, "seed": seed, "classes": int(K), "fit_s": round(t_fit, 1),
           "float": _acc(ad.predict(Xte), yte), "ptq": _acc(qa.predict(Xte), yte),
           "val_float": _acc(ad.predict(Xtr[va]), ytr[va]), "val_ptq": _acc(qa.predict(Xtr[va]), ytr[va]),
           "twin": "exact (platform exporter)" if callable(getattr(ad, "_exact", None)) and ad._exact() is not None
           else "generic"}
    qad = copy.deepcopy(ad)
    t1 = time.time()
    info = qad.qat_finetune((Xtr[tr], ytr[tr]), cfg, {"qat_epochs": qat_epochs, "qat_min_steps": min_steps,
                                                    "seed": seed})
    qqa, _ = int8_twin(qad, Xtr[tr])
    row.update(qat=_acc(qqa.predict(Xte), yte), val_qat=_acc(qqa.predict(Xtr[va]), ytr[va]),
               qat_s=round(time.time() - t1, 2), qat_epochs=info["epochs"])
    row["triggered"] = row["val_float"] - row["val_ptq"] > THRESHOLD
    row["kept"] = row["triggered"] and row["val_qat"] > row["val_ptq"]
    row["final"] = row["qat"] if row["kept"] else row["ptq"]
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--methods", nargs="*", default=METHODS)
    ap.add_argument("--seeds", nargs="*", type=int, default=[17])
    ap.add_argument("--qat-epochs", type=int, default=3)
    ap.add_argument("--qat-min-steps", type=int, default=200)
    ap.add_argument(_toolenv.USE_PLATFORM_DATA, action="store_true", help=_toolenv.HELP)
    a = ap.parse_args()
    sets = a.only or (UCR + UEA + [f"demo:{d}" for d in DEMO])
    done = {}
    if CACHE.exists():
        for line in CACHE.read_text().splitlines():
            r = json.loads(line)
            done[(r["dataset"], r["method"], r["seed"], r.get("qat_epochs_asked", 3), r.get("qat_min_steps", 0))] = r
    tag = (a.qat_epochs, a.qat_min_steps)
    jobs = [(d, m, s, *tag) for d in sets for m in a.methods for s in a.seeds if (d, m, s, *tag) not in done]
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.jobs) as ex, open(CACHE, "a") as f:
        for r in ex.map(run_one, jobs):
            r["qat_epochs_asked"], r["qat_min_steps"] = tag
            done[(r["dataset"], r["method"], r["seed"], *tag)] = r
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{r['dataset']:28s} {r['method']:14s} {r['seed']} float {r['float']:.3f} ptq {r['ptq']:.3f} "
                  f"qat {r['qat']:.3f} kept {r['kept']} ({r['qat_s']} s)", flush=True)
    rows = [r for k, r in done.items() if k[0] in sets and k[1] in a.methods and k[2] in a.seeds and k[3:] == tag]
    (ROOT / "var" / "qat_benchmark.json").write_text(json.dumps(rows, indent=1))
    print("\n| dataset | method | seeds | float | PTQ | QAT | QAT - PTQ | auto keeps | final (auto) | QAT s |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    from collections import defaultdict
    g = defaultdict(list)
    for r in rows:
        g[(r["dataset"], r["method"])].append(r)
    for (d, m), rs in sorted(g.items()):
        mean = lambda k: float(np.mean([r[k] for r in rs]))      # noqa: E731
        print(f"| {d} | {m} | {len(rs)} | {mean('float'):.3f} | {mean('ptq'):.3f} | {mean('qat'):.3f} | "
              f"{mean('qat') - mean('ptq'):+.3f} | {sum(r['kept'] for r in rs)}/{len(rs)} | {mean('final'):.3f} | "
              f"{mean('qat_s'):.1f} |")


if __name__ == "__main__":
    main()
