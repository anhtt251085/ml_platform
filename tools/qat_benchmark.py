# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Rounds 18 / 19: float vs PTQ INT8 vs QAT INT8 of the MCU-deployable networks on the benchmark datasets
(tools/benchmark_suite.py: UCR / UEA official TRAIN / TEST splits and the platform demo tasks).

Per (dataset, method, seed), with benchmark_suite's training recipe (AdamW, early stopping on a stratified 20 % of
TRAIN, per-channel normalisation from TRAIN):
  * float accuracy on TEST;
  * PTQ INT8 accuracy on TEST: the engine's INT8 twin, calibrated on TRAIN (the platform's exporter scheme for the
    architecture-library networks, the engine's generic simulation for the built-in cnn1d / recurrent ones);
  * QAT INT8 accuracy on TEST: the engine's QAT fine-tune (`--qat-epochs`, default 3, at least `--qat-min-steps`
    optimiser steps, default 200, as the engine; a tenth of the learning rate, the PTQ ranges fixed) on a copy, then
    its INT8 twin;
  * round 19: what a decision rule can see (the windows of the 20 % early-stopping part each model gets right, the
    cross-entropy there, how often the PTQ / QAT twins pick float's class on the fit part and on that part), so the
    QAT decision rules are compared offline on the same fits: round 18's auto (fine-tune when PTQ loses more than 1
    point on the early-stopping part, keep QAT when strictly better there), the engine's current rule
    (sai_automl.trial.qat_trigger / qat_keep) and variants. The rules are compared on a selection half (every other
    dataset, the first seed) and reported on the held-out half (the other datasets, the other seeds) and on all runs.
    QAT is always measured, so its effect is reported even where a rule skips it.

    python tools/qat_benchmark.py [--jobs 3] [--only GunPoint ...] [--methods cnn1d lib:cnn-1d-s] [--seeds 17 18 19]
    python tools/qat_benchmark.py --report --seeds 17 18 19      # the comparison from the cache, no new fits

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
    # round 19: what a decision rule can see, per window, so rules are compared offline on the same fits
    P = {k: (m.predict(Xtr[tr]), m.predict(Xtr[va])) for k, m in (("float", ad), ("ptq", qa), ("qat", qqa))}
    row.update(n_train=int(len(tr)), n_val=int(len(va)),
               **{f"val_ok_{k}": "".join("1" if c else "0" for c in np.argmax(P[k][1], 1) == ytr[va]) for k in P},
               **{f"tr_{k}": _acc(P[k][0], ytr[tr]) for k in P},
               **{f"agree_{k}_{part}": float((np.argmax(P[k][i], 1) == np.argmax(P["float"][i], 1)).mean())
                  for k in ("ptq", "qat") for i, part in ((0, "tr"), (1, "va"))},
               **{f"val_nll_{k}": float(-np.mean(np.log(np.clip(P[k][1][np.arange(len(va)), ytr[va]], 1e-12, 1))))
                  for k in P},
               test_agree_ptq=float((np.argmax(qa.predict(Xte), 1) == np.argmax(ad.predict(Xte), 1)).mean()))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--methods", nargs="*", default=METHODS)
    ap.add_argument("--seeds", nargs="*", type=int, default=[17])
    ap.add_argument("--qat-epochs", type=int, default=3)
    ap.add_argument("--qat-min-steps", type=int, default=200)
    ap.add_argument("--report", action="store_true", help="only summarise the cached runs (no new fits)")
    ap.add_argument(_toolenv.USE_PLATFORM_DATA, action="store_true", help=_toolenv.HELP)
    a = ap.parse_args()
    sets = a.only or (UCR + UEA + [f"demo:{d}" for d in DEMO])
    done = {}
    if CACHE.exists():
        for line in CACHE.read_text().splitlines():
            r = json.loads(line)
            if "n_val" not in r:            # rows of round 18 lack what the decision rules need
                continue
            done[(r["dataset"], r["method"], r["seed"], r.get("qat_epochs_asked", 3), r.get("qat_min_steps", 0))] = r
    tag = (a.qat_epochs, a.qat_min_steps)
    jobs = [(d, m, s, *tag) for d in sets for m in a.methods for s in a.seeds if (d, m, s, *tag) not in done
            and not a.report]
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.jobs) as ex, open(CACHE, "a") as f:
        for r in ex.map(run_one, jobs):
            r["qat_epochs_asked"], r["qat_min_steps"] = tag
            done[(r["dataset"], r["method"], r["seed"], *tag)] = r
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{r['dataset']:28s} {r['method']:14s} {r['seed']} float {r['float']:.3f} ptq {r['ptq']:.3f} "
                  f"qat {r['qat']:.3f} n_val {r['n_val']} ({r['qat_s']} s)", flush=True)
    rows = [r for k, r in done.items() if k[0] in sets and k[1] in a.methods and k[2] in a.seeds and k[3:] == tag]
    rows.sort(key=lambda r: (sets.index(r["dataset"]), a.methods.index(r["method"]), r["seed"]))
    for r in rows:
        decide(r)
    (ROOT / "var" / "qat_benchmark.json").write_text(json.dumps(rows, indent=1))
    print("\n| dataset | method | seeds | float | PTQ | QAT | QAT - PTQ | old auto keeps | old auto | new auto keeps | "
          "new auto | QAT s |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    from collections import defaultdict
    g = defaultdict(list)
    for r in rows:
        g[(r["dataset"], r["method"])].append(r)
    for (d, m), rs in sorted(g.items()):
        mean = lambda k: float(np.mean([r[k] for r in rs]))      # noqa: E731
        print(f"| {d} | {m} | {len(rs)} | {mean('float'):.3f} | {mean('ptq'):.3f} | {mean('qat'):.3f} | "
              f"{mean('qat') - mean('ptq'):+.3f} | {sum(r['kept'] for r in rs)}/{len(rs)} | {mean('final'):.3f} | "
              f"{sum(r['new_kept'] for r in rs)}/{len(rs)} | {mean('new_final'):.3f} | {mean('qat_s'):.1f} |")
    rules_report(rows, sets, a.seeds)


# ---- round 19: decision rules compared offline on the same fits --------------------------------------------------
def _dis(r, k):
    """(argmax disagreements with float, windows) of the PTQ / QAT INT8 twin over the training part + early-stop part."""
    return (int(round((1 - r[f"agree_{k}_tr"]) * r["n_train"])) + int(round((1 - r[f"agree_{k}_va"]) * r["n_val"])),
            r["n_train"] + r["n_val"])


def _trigger(r, how):
    from sai_automl.trial import qat_trigger
    d = r["val_float"] - r["val_ptq"]
    if how == "old":
        return d > THRESHOLD
    if how == "always":
        return True
    return qat_trigger("auto", d, r["n_val"], THRESHOLD)[0]                      # "engine" (round 19)


def _keep(r, how):
    from sai_automl.trial import qat_keep
    q, p = r["val_qat"], r["val_ptq"]
    if how == "strict":                  # round 18
        return q > p
    if how == "all":                     # QAT always kept (reference)
        return True
    if how == "tie":                     # keep unless worse
        return q >= p
    if how == "tie_agree":               # tie -> the twin closer to float on the fit + decision parts
        return q > p or (q == p and _dis(r, "qat")[0] <= _dis(r, "ptq")[0])
    if how == "one_window":              # keep unless worse by more than one window
        return q >= p - 1.0 / max(1, r["n_val"]) - 1e-9
    return qat_keep(q, p, False, r["val_nll_qat"] < r["val_nll_ptq"])           # "engine" (round 19)


RULES = {"old auto (round 18)": ("old", "strict"),
         "always + strict keep": ("always", "strict"), "always + keep unless worse": ("always", "tie"),
         "size rule + strict keep": ("engine", "strict"), "size rule + keep unless worse": ("engine", "tie"),
         "size rule + tie by agreement": ("engine", "tie_agree"),
         "size rule + keep within one window": ("engine", "one_window"),
         "new auto (engine 0.20: size rule + tie by cross-entropy)": ("engine", "engine"), "QAT always kept": ("always", "all")}


def decide(r):
    """old (round 18) and new (engine) auto decisions on one row."""
    r["triggered"] = _trigger(r, "old")
    r["kept"] = r["triggered"] and _keep(r, "strict")
    r["final"] = r["qat"] if r["kept"] else r["ptq"]
    r["new_triggered"] = _trigger(r, "engine")
    r["new_kept"] = r["new_triggered"] and _keep(r, "engine")
    r["new_final"] = r["qat"] if r["new_kept"] else r["ptq"]


def _score(rows, trig, keep):
    out = {"runs": len(rows), "ran": 0, "kept": 0, "worse": 0, "better": 0, "acc": [], "qat_s": 0.0}
    for r in rows:
        ran = _trigger(r, trig)
        kept = ran and _keep(r, keep)
        fin = r["qat"] if kept else r["ptq"]
        out["ran"] += ran
        out["kept"] += kept
        out["worse"] += fin < r["ptq"] - 1e-9
        out["better"] += fin > r["ptq"] + 1e-9
        out["acc"].append(fin)
        out["qat_s"] += r["qat_s"] if ran else 0.0
    out["acc"] = float(np.mean(out["acc"])) if out["acc"] else float("nan")
    out["qat_s"] /= max(1, len(rows))
    return out


def rules_report(rows, sets, seeds):
    """Rules chosen on the selection half (every other dataset, first seed), reported on the held-out half (the
    other datasets, the other seeds) and on everything."""
    sel_sets, held_sets = set(sets[0::2]), set(sets[1::2])
    s0, rest = seeds[0], set(seeds[1:])
    parts = {"selection (half the datasets, seed %d)" % s0: [r for r in rows if r["dataset"] in sel_sets
                                                               and r["seed"] == s0],
             "held out (other datasets, seeds %s)" % "/".join(map(str, sorted(rest))):
                 [r for r in rows if r["dataset"] in held_sets and r["seed"] in rest],
             "held-out datasets, seed %d" % s0: [r for r in rows if r["dataset"] in held_sets and r["seed"] == s0],
             "selection datasets, seeds %s" % "/".join(map(str, sorted(rest))):
                 [r for r in rows if r["dataset"] in sel_sets and r["seed"] in rest],
             "all": rows}
    for name, rs in parts.items():
        if not rs:
            continue
        fit = float(np.mean([r["fit_s"] for r in rs]))
        print(f"\n{name}: {len(rs)} runs; float {np.mean([r['float'] for r in rs]):.4f}, "
              f"PTQ {np.mean([r['ptq'] for r in rs]):.4f}, fit {fit:.1f} s")
        print("| rule | INT8 acc | Δ vs PTQ | fine-tuned | kept | worse than PTQ (TEST) | better | QAT s / run |")
        print("|---|---|---|---|---|---|---|---|")
        ptq = float(np.mean([r["ptq"] for r in rs]))
        for rn, (t, k) in RULES.items():
            o = _score(rs, t, k)
            print(f"| {rn} | {o['acc']:.4f} | {o['acc'] - ptq:+.4f} | {o['ran']} | {o['kept']} | {o['worse']} | "
                  f"{o['better']} | {o['qat_s']:.2f} |")
    print("\nper network, all runs:")
    print("| network | float | PTQ | old auto | new auto | always + strict keep | new auto fine-tuned / kept | "
          "new worse than PTQ (TEST) | old worse | QAT s (when run) | fit s |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for m in dict.fromkeys(r["method"] for r in rows):
        rs = [r for r in rows if r["method"] == m]
        o, n, al = _score(rs, "old", "strict"), _score(rs, "engine", "engine"), _score(rs, "always", "strict")
        print(f"| {m} | {np.mean([r['float'] for r in rs]):.4f} | {np.mean([r['ptq'] for r in rs]):.4f} | "
              f"{o['acc']:.4f} | {n['acc']:.4f} | {al['acc']:.4f} | {n['ran']} / {n['kept']} of {len(rs)} | "
              f"{n['worse']} | {o['worse']} | {np.mean([r['qat_s'] for r in rs]):.1f} | "
              f"{np.mean([r['fit_s'] for r in rs]):.1f} |")


if __name__ == "__main__":
    main()
