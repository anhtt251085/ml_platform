# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Benchmark of the MCU-deployable sequence classifiers on public and platform data (docs/BENCHMARK.md).

Datasets: UCR / UEA archive classification sets with their official TRAIN / TEST splits (fixed length, moderate
size) and the platform's synthetic demo tasks (train and test drawn independently). Methods, all deployable on the
MD6605 / Cortex-M7 (SAI Core or the C front end + SAI head), at fixed default configurations (no search, so the
comparison is reproducible), 3 seeds each:

    cnn1d            the engine's built-in 1-D CNN (width 32, 2 layers, kernel 5)
    lib:cnn-1d-s     architecture library CNN-1D S          (round 15: library architectures as candidates)
    lib:ds-tcn-s     architecture library DS-TCN S
    minirocket       integer MiniRocket, 336 features (5 % of 6,720, unit pruning), max dilation 8, ridge head
    minirocket_cost  the same with cost-aware unit pruning (round 14)

Deep models train with AdamW (lr 1e-3, batch 32) for at least ~600 optimiser steps (40-400 epochs), early stopping
on a stratified 20 % of TRAIN (patience epochs / 8, at least 10), per-channel normalisation from TRAIN. Statistics: accuracy mean +- std over seeds per dataset; per method the mean accuracy, the mean rank
over datasets with a bootstrap 95 % interval (datasets resampled), pairwise wins / ties / losses and Wilcoxon
signed-rank p-values against cnn1d. Resources: SAI's plan on the MD6605 for every (dataset, method) at seed 17
(RAM / flash / latency of the model; the C front end added for MiniRocket).

    python tools/benchmark_suite.py [--jobs 4] [--only GunPoint ...] [--no-sai] [--recost]
    python tools/benchmark_suite.py --search [--only NATOPS ...] [--trials 8] [--search-seeds 17] [--families ...]

`--search` (round 17) replaces the fixed configurations by a small AutoML study per (dataset, family): the engine's
smoke preset with a few configurations, inline backend, the official TRAIN split as development data and TEST as the
sealed test, every configuration pre-screened for the MD6605 (SAI + C front end, or the front end's estimate alone
without SAI). It writes the report's second section ("Benchmark with search") and keeps the first; cached in
var/benchmark_search_cache.jsonl, the studies themselves run in the scratch data directory.

Results of every run are cached (var/benchmark_cache.jsonl), so an interrupted run resumes. `--only` runs some
datasets and merges them with the previous results (docs/BENCHMARK.json); `--replace` writes only those datasets.
SAI resources are reused from the previous results; only (dataset, method) pairs missing there are costed
(`--recost` re-costs the datasets of this run). The platform modules run on a scratch data directory with SQLite
even when SAI_PLATFORM_DATA / SAI_PLATFORM_DB_URL are exported (`--use-platform-data` to use them)."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "automl"), str(ROOT / "tools")]
import _toolenv  # noqa: E402

_toolenv.isolate("sai-bench-")              # the platform modules it uses never touch a production install

UCR = ["GunPoint", "ECG200", "Coffee", "ItalyPowerDemand", "TwoLeadECG", "MoteStrain", "SonyAIBORobotSurface1",
       "SonyAIBORobotSurface2", "ECGFiveDays", "Plane", "Trace", "CBF", "SyntheticControl", "FaceFour", "Beef",
       "ArrowHead", "ToeSegmentation1", "Meat"]
UEA = ["BasicMotions", "Epilepsy", "ERing", "RacketSports", "NATOPS", "ArticularyWordRecognition", "Libras",
       "UWaveGestureLibrary"]
DEMO = ["bearing", "motor_current", "har", "ecg"]
METHODS = ["cnn1d", "lib:cnn-1d-s", "lib:ds-tcn-s", "minirocket", "minirocket_cost"]
SEEDS = [17, 18, 19]
CACHE = ROOT / "var" / "benchmark_cache.jsonl"


def load(name: str):
    """(Xtr, ytr, Xte, yte, source) with X [N, C, T] float32."""
    if name.startswith("demo:"):
        from backend import synth
        g = name.split(":", 1)[1]
        Xa, ya, _ = synth.generate(g, 60, seed=7)
        Xb, yb, _ = synth.generate(g, 40, seed=99)
        return Xa[:, :, 0, :], ya, Xb[:, :, 0, :], yb, "platform demo (synthetic, independent train / test draws)"
    from sai_automl import public
    u = public.ucr(name)
    X, y = u["handle"]["X"].astype(np.float32), u["handle"]["y"]
    n_tr = sum(1 for v in u["manifest"].values() if v == "dev")
    return X[:n_tr], y[:n_tr], X[n_tr:], y[n_tr:], u["source"]["split"]


def _norm(Xtr, Xte):
    mu, sd = Xtr.mean((0, 2), keepdims=True), Xtr.std((0, 2), keepdims=True) + 1e-8
    return (Xtr - mu) / sd, (Xte - mu) / sd


def _split(y, seed):
    rng = np.random.default_rng(seed)
    va = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        rng.shuffle(idx)
        va += idx[:max(1, int(round(0.2 * len(idx))))].tolist() if len(idx) > 2 else []
    va = np.array(sorted(va), int)
    tr = np.setdiff1d(np.arange(len(y)), va)
    return tr, va


def lib_layers(aid: str) -> list:
    from backend import archlib
    return archlib.get(aid)["layers"]


def run_one(job: tuple) -> dict:
    """One (dataset, method, seed): test accuracy (and, at seed 17, what the resource estimate needs)."""
    name, method, seed = job
    import torch
    torch.set_num_threads(1)
    Xtr, ytr, Xte, yte, _ = load(name)
    Xtr, Xte = _norm(Xtr, Xte)
    classes = np.unique(np.concatenate([ytr, yte]))
    ytr = np.searchsorted(classes, ytr)
    yte = np.searchsorted(classes, yte)
    K = len(classes)
    t0 = time.time()
    extra = {}
    if method.startswith("minirocket"):
        from sai_automl.adapters.rocket import RocketAdapter
        ad = RocketAdapter(True, K, "minirocket")
        cfg = {"features": 6720, "keep": 0.05, "arith": "int", "max_dilation": 8,
               "prune": "cost" if method == "minirocket_cost" else "unit"}
        ad.fit((Xtr, ytr), None, cfg, {"seed": seed})
        pr = ad.predict(Xte)
        if seed == SEEDS[0]:
            extra["params"] = ad.state["minirocket"]
    else:
        tr, va = _split(ytr, seed)
        steps = math.ceil(len(tr) / 32)                 # at least ~600 optimiser steps, also on small sets
        epochs = int(min(400, max(40, math.ceil(600 / steps))))
        budget = {"seed": seed, "epochs": epochs, "patience": max(10, epochs // 8)}
        if method == "cnn1d":
            from sai_automl.adapters.deep import DeepAdapter
            ad = DeepAdapter("cnn1d", True, K, True)
            cfg = {"width": 32, "layers": 2, "kernel": 5, "lr": 1e-3, "batch": 32}
        else:
            from backend.automl_spec import SpecAdapter
            ad = SpecAdapter(task="sequence_classification", n_classes=K, classification=True,
                             options={"layers": lib_layers(method.split(":", 1)[1])})
            cfg = {"width": 1.0, "lr": 1e-3, "batch": 32}
        ad.fit((Xtr[tr], ytr[tr]), (Xtr[va], ytr[va]) if len(va) else None, cfg, budget)
        pr = ad.predict(Xte)
    pred = np.argmax(pr, 1) if np.ndim(pr) == 2 else np.asarray(pr)
    return {"dataset": name, "method": method, "seed": seed, "accuracy": float((pred == yte).mean()),
            "seconds": round(time.time() - t0, 1), "shape": list(Xtr.shape[1:]), "classes": int(K), **extra}


def resources(name: str, method: str, shape, K: int, params: dict | None) -> dict:
    """SAI's MD6605 plan for the method's model (+ the C front end for MiniRocket)."""
    from backend import automl_bridge, automl_spec
    C, T = int(shape[0]), int(shape[1])
    ispec = {"kind": "sequence", "channels": C, "window": T, "n_out": K}
    prof = automl_bridge.SaiProfiler(ROOT / "var" / "benchmark_profile")
    if method.startswith("minirocket"):
        fe = {"type": "minirocket", "raw_length": T, "channels": C, "params": params, "input": "int16"}
        rep = prof.evaluate("minirocket", {"features": 6720, "keep": 0.05}, {**ispec, "front_end": fe}, ["md6605"])
    elif method == "cnn1d":
        rep = prof.evaluate("cnn1d", {"width": 32, "layers": 2, "kernel": 5}, ispec, ["md6605"])
    else:
        from sai_automl import plugins
        aid = method.split(":", 1)[1]
        models, _ = automl_spec.models_for([{"name": aid, "layers": lib_layers(aid), "source": "library", "key": aid}],
                                           "sequence_classification", ispec, K, structure=False)
        plugins.register_config_models({"models": models})
        rep = prof.evaluate(models[0]["id"], {"width": 1.0}, ispec, ["md6605"])
    r = rep.get("md6605") or {}
    fe = r.get("frontend") or {}
    return {"ram": r.get("ram_total_bytes") or r.get("ram_bytes"), "flash": r.get("flash_total_bytes") or r.get("flash_bytes"),
            "model_latency_ms": r.get("latency_ms") if not fe else (r.get("latency_ms") or 0) - (fe.get("latency_ms") or 0),
            "frontend_minstr": round(fe["ops"] / 1e6, 3) if fe.get("ops") else None,
            "fits": r.get("fits_board"), "status": r.get("status"), "reason": r.get("reason")}


def stats(rows: list, datasets: list) -> dict:
    from scipy.stats import rankdata, wilcoxon
    acc = {(r["dataset"], r["method"]): [] for r in rows}
    for r in rows:
        acc[(r["dataset"], r["method"])].append(r["accuracy"])
    ds = [d for d in datasets if all((d, m) in acc and len(acc[(d, m)]) == len(SEEDS) for m in METHODS)]
    A = np.array([[np.mean(acc[(d, m)]) for m in METHODS] for d in ds])
    R = np.array([rankdata(-row) for row in A])                      # 1 = best; ties share the mean rank
    rng = np.random.default_rng(0)
    boot = np.array([R[rng.integers(0, len(ds), len(ds))].mean(0) for _ in range(2000)])
    out = {"datasets": ds, "per_method": {}, "pairwise": {}}
    for j, m in enumerate(METHODS):
        out["per_method"][m] = {"mean_accuracy": float(A[:, j].mean()), "mean_rank": float(R[:, j].mean()),
                                "rank_ci95": [float(np.percentile(boot[:, j], 2.5)), float(np.percentile(boot[:, j], 97.5))]}
        if m != "cnn1d":
            d = A[:, j] - A[:, 0]
            p = float(wilcoxon(A[:, j], A[:, 0]).pvalue) if np.any(d != 0) else 1.0
            out["per_method"][m]["vs_cnn1d"] = {"wins": int((d > 1e-9).sum()), "ties": int((abs(d) <= 1e-9).sum()),
                                                "losses": int((d < -1e-9).sum()), "wilcoxon_p": p}
    return out


def table(rows: list, res: dict, st: dict, sources: dict) -> str:
    acc = {}
    for r in rows:
        acc.setdefault((r["dataset"], r["method"]), []).append(r["accuracy"])
    head = ("# Benchmark: MCU-deployable sequence classifiers\n\nGenerated by `tools/benchmark_suite.py` on "
            f"{time.strftime('%Y-%m-%d')}. Official UCR / UEA TRAIN / TEST splits and the platform's demo tasks; "
            f"fixed default configurations, seeds {', '.join(map(str, SEEDS))}; accuracy on the test split (mean "
            "± std over seeds). Every method deploys on the MD6605 (SAI Core, or the C front end + a SAI head).\n\n")
    lines = ["## Summary", "", "| Method | Mean accuracy | Mean rank (95 % CI) | vs cnn1d: W / T / L (Wilcoxon p) | "
             "Fits the MD6605 | Median RAM |", "|---|---|---|---|---|---|"]
    for m in METHODS:
        pm = st["per_method"][m]
        vs = pm.get("vs_cnn1d")
        rs = [res.get(f"{d}|{m}") or {} for d in st["datasets"]]
        fits = sum(1 for x in rs if x.get("fits"))
        rams = sorted(x["ram"] for x in rs if x.get("ram"))
        fit_s = f"{fits} / {len(rs)}" if res else "–"
        ram_s = f"{rams[len(rams) // 2]:,} B" if rams else "–"
        lines.append(f"| {m} | {pm['mean_accuracy']:.3f} | {pm['mean_rank']:.2f} ({pm['rank_ci95'][0]:.2f}–"
                     f"{pm['rank_ci95'][1]:.2f}) | " + (f"{vs['wins']} / {vs['ties']} / {vs['losses']} "
                                                        f"(p = {vs['wilcoxon_p']:.3g})" if vs else "reference")
                     + f" | {fit_s} | {ram_s} |")
    lines += ["", f"{len(st['datasets'])} datasets with every method and seed. Rank 1 is best; the interval resamples "
              "datasets (bootstrap, 2,000 draws).", "", "## Per dataset", "",
              "| Dataset | C × T, classes | " + " | ".join(METHODS) + " |", "|---|---|" + "---|" * len(METHODS)]
    shapes = {r["dataset"]: (r["shape"], r["classes"]) for r in rows}
    for d in st["datasets"]:
        (c, t), k = shapes[d]
        cells = []
        best = max(np.mean(acc[(d, m)]) for m in METHODS)
        for m in METHODS:
            v = acc[(d, m)]
            s = f"{np.mean(v):.3f} ± {np.std(v):.3f}"
            cells.append(f"**{s}**" if np.mean(v) >= best - 1e-9 else s)
        lines.append(f"| {d} | {c} × {t}, {k} | " + " | ".join(cells) + " |")
    if res:
        lines += ["", "## MD6605 resources (SAI plan at seed 17; MiniRocket: model + C front end)", "",
                  "| Dataset | " + " | ".join(f"{m} RAM / flash / ms" for m in METHODS) + " |",
                  "|---|" + "---|" * len(METHODS)]
        for d in st["datasets"]:
            cells = []
            for m in METHODS:
                x = res.get(f"{d}|{m}") or {}
                if not x.get("ram"):
                    cells.append(f"– ({(x.get('reason') or x.get('status') or 'unknown')[:40]})")
                    continue
                ms = x.get("model_latency_ms")
                fe = f" + {x['frontend_minstr']} M instr" if x.get("frontend_minstr") else ""
                cells.append(f"{x['ram']:,} / {x['flash']:,} / {ms:.2f}{fe}" + ("" if x.get("fits") else " (does not fit)")
                             if ms is not None else f"{x['ram']:,} / {x['flash']:,}{fe}")
            lines.append(f"| {d} | " + " | ".join(cells) + " |")
        lines += ["", "RAM / flash in bytes. Model latency: SAI's estimate for the MD6605; MiniRocket's front end in "
                  "instructions per window (fitted cost model, round 14), a lower bound in time until board runs "
                  "calibrate it."]
    lines += ["", "## Sources", ""] + [f"- {d}: {s}" for d, s in sorted(sources.items())]
    return head + "\n".join(lines) + "\n"


def merge_previous(prev: dict, rows: list, run_sets: list, done: dict, sources: dict) -> tuple[list, list]:
    """`--only` keeps the previous run's other datasets: their rows come from the cache, else from the previous JSON.
    Returns (rows, datasets); `sources` is completed in place."""
    old_sets = [d for d in (prev.get("stats") or {}).get("datasets", []) if d not in run_sets]
    rows = list(rows)
    have = {(r["dataset"], r["method"], r["seed"]) for r in rows}
    for k, r in done.items():
        if k[0] in old_sets and k not in have:
            rows.append(r)
            have.add(k)
    for r in prev.get("runs", []):
        k = (r["dataset"], r["method"], r["seed"])
        if r["dataset"] in old_sets and k not in have:
            rows.append(r)
            have.add(k)
    for d in old_sets:
        sources.setdefault(d, (prev.get("sources") or {}).get(d) or "see the previous run")
    return rows, old_sets + list(run_sets)


def plan_costing(prev: dict, datasets: list, recost: list, done: dict) -> tuple[dict, list]:
    """Reuse the previous SAI resources (they don't depend on seeds); return them and the (dataset, method) pairs
    still to cost: missing from the previous results (or in `recost`) and with a seed-17 run to cost from."""
    res = {k: v for k, v in (prev.get("resources") or {}).items()
           if k.split("|")[0] in datasets and k.split("|")[0] not in recost}
    missing = [(d, m) for d in datasets for m in METHODS if f"{d}|{m}" not in res and (d, m, SEEDS[0]) in done]
    return res, missing


# ---- benchmark with search (round 17) ---------------------------------------------------------------------------------
SEARCH_FAMILIES = ["minirocket", "cnn1d"]
SEARCH_CACHE = ROOT / "var" / "benchmark_search_cache.jsonl"
SEARCH_HEAD = "## Benchmark with search"


class Md6605FrontEndProfiler:
    """The search's deployment profiler: SAI's plan + the C front end when SAI is available (what the platform
    registers), else the C front end's estimate alone for ROCKET / MiniRocket (its RAM must fit the MD6605's 2 KB of
    application memory; the head is not costed) and unknown resources for the others (no pre-screen)."""
    name = "bench_md6605"

    def __init__(self, workdir: Path):
        from backend import automl_bridge, sai_engine
        self.sai = automl_bridge.SaiProfiler(workdir) if sai_engine.available() else None

    def evaluate(self, candidate_id, cfg, input_spec, targets):
        if self.sai:
            return self.sai.evaluate(candidate_id, cfg, input_spec, targets)
        from backend import automl_bridge
        fe = input_spec.get("front_end")
        out = {}
        for t in targets:
            if isinstance(fe, dict):
                rep = automl_bridge.add_frontend({"ram_bytes": 0, "flash_bytes": 0}, fe, t)
                rep.update(status="frontend_only", reason="no SAI: the C front end's estimate only")
                out[t] = rep
            else:
                out[t] = {"status": "unknown", "reason": "no SAI on this machine"}
        return out


def _search_handle(name: str, out: Path) -> tuple[dict, Path]:
    """(engine handle, split manifest CSV): the official TRAIN rows are the study's development data, TEST its
    sealed test (demo tasks: the independent train / test draws)."""
    if name.startswith("demo:"):
        Xtr, ytr, Xte, yte, _ = load(name)
        X, y = np.concatenate([Xtr, Xte]), np.concatenate([ytr, yte])
        classes = np.unique(y)
        h = {"X": X.astype(np.float32), "y": np.searchsorted(classes, y), "classes": [str(c) for c in classes],
             "groups": np.arange(len(X))}
        man = {str(i): ("dev" if i < len(Xtr) else "test") for i in range(len(X))}
    else:
        from sai_automl import public
        u = public.ucr(name)
        h, man = u["handle"], u["manifest"]
        h = {**h, "X": h["X"].astype(np.float32)}
    p = out / "manifests" / f"{name.replace(':', '_')}.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("unit,partition\n" + "\n".join(f"{u},{v}" for u, v in man.items()) + "\n")
    return h, p


def run_search(job: tuple) -> dict:
    """One (dataset, family, seed): a smoke AutoML study restricted to the family (inline backend, `trials`
    configurations, the defaults stage first), frozen and scored once on the official TEST split."""
    name, family, seed, trials, root = job
    import torch
    torch.set_num_threads(1)
    from backend import automl_bridge, features
    automl_bridge.engine()
    from sai_automl import config as C
    from sai_automl import profiler
    from sai_automl.study import SEARCH_STAGES, InlineExecutor, Study
    out = Path(root)
    profiler.register("bench_md6605", Md6605FrontEndProfiler(out / "profile"))
    h, man = _search_handle(name, out)
    sid = "".join(ch if ch.isalnum() else "_" for ch in f"{name}_{family}_{seed}")
    t0 = time.time()
    cfg = C.validate({"schema_version": 1, "study": sid, "task": "sequence_classification", "data": {"handle": True},
                      "protocol": {"seeds": [seed], "test": "manifest", "split_manifest": str(man)},
                      "models": [family],
                      "search": {"preset": "smoke", "max_trials": int(trials), "seed": seed},
                      "execution": {"backend": "inline", "cpu_threads_per_trial": 1},
                      "deployment": {"profiler": "bench_md6605", "targets": ["md6605"], "deployable_only": True}})
    st = Study.create(cfg, out / "studies", handle=h)
    st.run(InlineExecutor())
    st.freeze()
    r = st.evaluate_sealed()
    trials_ = st.store.trials()
    sel = json.loads((st.dir / "selection_manifest.json").read_text())
    row = {"dataset": name, "family": family, "seed": seed, "accuracy": float(r["metrics"]["accuracy"]),
           "primary": r["primary"], "primary_metric": st.primary, "config": sel.get("config"),
           "trials": sum(1 for t in trials_ if t["status"] == "COMPLETED" and t["stage"] in SEARCH_STAGES),
           "prescreened": sum(1 for t in trials_ if (t["reason"] or "").startswith("pre-screen")),
           "seconds": round(time.time() - t0, 1), "shape": list(h["X"].shape[1:]), "classes": len(h["classes"])}
    fj = st.dir / "final" / "model" / "frontend.json"
    if family == "minirocket" and fj.exists():     # the frozen front end's MD6605 RAM (streaming when integer)
        p = json.loads(fj.read_text())
        C_, T_ = row["shape"]
        fe = {"type": "minirocket", "raw_length": T_, "channels": C_, "params": p,
              **({"input": "int16", "input_scale": 1.0} if p.get("arith") == "int" else {})}
        fr = features.resources(fe, C_)
        row["frontend"] = {"ram_bytes": fr["ram_bytes"], "raw_bytes": fr["raw_bytes"], "kind": fr["kind"],
                           "ring_channels": len(features.ring_channels(fe)) if p.get("arith") == "int" else C_,
                           "fits_md6605": fr["ram_bytes"] <= 2048, "minstr": round(fr["ops"] / 1e6, 3)}
    return row


def search_markdown(sr: dict, fixed: dict) -> str:
    """The second section of docs/BENCHMARK.md: per dataset and family, the test accuracy after a smoke search
    next to the family's fixed configuration."""
    rows = sr.get("runs") or []
    acc: dict = {}
    for r in rows:
        acc.setdefault((r["dataset"], r["family"]), []).append(r)
    fixed_acc: dict = {}
    for r in fixed.get("runs") or []:
        fixed_acc.setdefault((r["dataset"], r["method"]), []).append(r["accuracy"])
    fams = sr.get("families") or SEARCH_FAMILIES
    lines = ["", SEARCH_HEAD, "",
             f"Generated by `tools/benchmark_suite.py --search` on {sr.get('generated', '?')}. Per dataset and family a "
             f"small AutoML study instead of a fixed configuration: preset smoke, at most {sr.get('trials')} "
             "configurations (the defaults stage first: for MiniRocket the benchmark configuration above), inline "
             f"backend, seed(s) {', '.join(map(str, sr.get('seeds') or []))}, selection on the development folds "
             "(macro-F1) of the official TRAIN split, scored once on the official TEST split (accuracy). The search "
             "pre-screens every configuration for the MD6605: "
             + ("with SAI's plan + the C front end." if sr.get("sai") else
                "SAI was not available, so only the C front end's estimate (it must fit the 2 KB of application "
                "RAM; the head is not costed) - the CNN is not pre-screened.") + " MiniRocket's space includes "
             "`max_channels` (round 17: the units read at most 12 / 8 / 4 / 2 channels and the streaming front end "
             "keeps a ring for those only) and max dilation 2; when the benchmark configuration does not fit, the "
             "defaults stage tries smaller streaming rings of it, largest first. Front-end RAM: the frozen model's "
             "streaming (integer) or batch (float) C front end, without the head.", "",
             "| Dataset | C × T, classes | " + " | ".join(f"{f} fixed | {f} search" for f in fams)
             + " | MiniRocket selected (front-end RAM, ring channels) |", "|---|---|" + "---|---|" * len(fams) + "---|"]
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))
    means = {f: ([], []) for f in fams}
    for d in datasets:
        any_r = next(r for r in rows if r["dataset"] == d)
        cells = []
        for f in fams:
            fx = fixed_acc.get((d, f))
            se = [r["accuracy"] for r in acc.get((d, f), [])]
            cells += [f"{np.mean(fx):.3f}" if fx else "–", f"{np.mean(se):.3f}" if se else "–"]
            if fx and se:
                means[f][0].append(np.mean(fx))
                means[f][1].append(np.mean(se))
        mr = (acc.get((d, "minirocket")) or [{}])[0]
        fr = mr.get("frontend") or {}
        cfg = mr.get("config") or {}
        sel = (f"{cfg.get('features')} × {cfg.get('keep')}, {cfg.get('arith')}, md {cfg.get('max_dilation')}"
               + (f", max_channels {cfg['max_channels']}" if cfg.get("max_channels") else "")
               + (f" ({fr['ram_bytes']:,} B{'' if fr.get('fits_md6605') else ', does not fit'}, {fr['ring_channels']})"
                  if fr else "")) if cfg else "–"
        (c, t), k = any_r["shape"], any_r["classes"]
        lines.append(f"| {d} | {c} × {t}, {k} | " + " | ".join(cells) + f" | {sel} |")
    lines += ["", "Mean over the datasets with both: " + "; ".join(
        f"{f} fixed {np.mean(a):.3f} vs search {np.mean(b):.3f} ({len(a)} datasets)" for f, (a, b) in means.items() if a)
        + ". Fixed = the configuration of the first section (mean of its seeds); search = the frozen study's test "
        "accuracy. The CNN's search runs the smoke preset's 12 epochs (the fixed CNN trains 40-400 epochs)."]
    if sr.get("notes"):
        lines += [""] + [f"- {n}" for n in sr["notes"]]
    return "\n".join(lines) + "\n"


def _with_search(md: str, sr: dict | None, fixed: dict) -> str:
    """The fixed-config markdown with the search section (replaced, or appended)."""
    i = md.find("\n" + SEARCH_HEAD)
    base = md if i < 0 else md[:i].rstrip("\n") + "\n"
    return base + search_markdown(sr, fixed) if sr and sr.get("runs") else base


def main_search(a, prev: dict, prev_path: Path):
    datasets = a.only or ["GunPoint", "ECG200", "CBF", "SyntheticControl", "BasicMotions", "ERing", "RacketSports",
                          "NATOPS"]
    seeds = a.search_seeds
    fams = a.families or SEARCH_FAMILIES
    root = Path(os.environ.get("SAI_PLATFORM_DATA") or ROOT / "var") / "benchmark_search"
    root.mkdir(parents=True, exist_ok=True)
    for d in datasets:                        # download / cache once in this process
        _search_handle(d, root)
    SEARCH_CACHE.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if SEARCH_CACHE.exists():
        for ln in SEARCH_CACHE.read_text().splitlines():
            r = json.loads(ln)
            if r.get("max_trials") == a.trials:
                done[(r["dataset"], r["family"], r["seed"])] = r
    todo = [(d, f, s, a.trials, str(root)) for d in datasets for f in fams for s in seeds if (d, f, s) not in done]
    print(f"search: {len(done)} cached, {len(todo)} studies to run", flush=True)
    with ProcessPoolExecutor(a.jobs) as ex, SEARCH_CACHE.open("a") as f:
        futs = {ex.submit(run_search, j): j for j in todo}
        from concurrent.futures import as_completed
        for fu in as_completed(futs):
            j = futs[fu]
            try:
                r = {**fu.result(), "max_trials": a.trials}
            except Exception as e:            # noqa: BLE001 - reported, the others go on
                print(f"{j[0]} {j[1]} {j[2]} failed: {type(e).__name__}: {e}", flush=True)
                continue
            done[(r["dataset"], r["family"], r["seed"])] = r
            f.write(json.dumps(r, default=float) + "\n")
            f.flush()
            print(f"{r['dataset']:24s} {r['family']:12s} {r['seed']} acc {r['accuracy']:.3f} ({r['seconds']} s, "
                  f"{r['trials']} trials, {r['prescreened']} pre-screened)", flush=True)
    from backend import sai_engine
    sr = {"generated": time.strftime("%Y-%m-%d"), "trials": a.trials, "seeds": seeds, "families": fams,
          "sai": sai_engine.available(),
          "runs": [r for k, r in done.items() if k[0] in datasets and k[1] in fams and k[2] in seeds]}
    prev = {**prev, "search": sr}
    prev_path.write_text(json.dumps(prev, indent=1, default=float))
    md = Path(a.out).read_text() if Path(a.out).exists() else ""
    Path(a.out).write_text(_with_search(md, sr, prev))
    print(search_markdown(sr, prev))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--no-sai", action="store_true")
    ap.add_argument("--out", default=str(ROOT / "docs" / "BENCHMARK.md"))
    ap.add_argument("--recost", action="store_true", help="re-run SAI for the resources of this run's datasets "
                    "(default: reuse the previous ones and cost only the missing pairs)")
    ap.add_argument("--replace", action="store_true",
                    help="with --only: write only these datasets (default: merge with the previous results)")
    ap.add_argument("--search", action="store_true",
                    help="benchmark with search: a small AutoML study per (dataset, family) instead of the fixed "
                         "configurations (default datasets: 8 of the suite; --only to choose); writes the second "
                         "section of the report")
    ap.add_argument("--trials", type=int, default=8, help="--search: configurations per study (smoke preset)")
    ap.add_argument("--search-seeds", type=int, nargs="*", default=[17], help="--search: study seeds")
    ap.add_argument("--families", nargs="*", help=f"--search: engine families (default {' '.join(SEARCH_FAMILIES)})")
    ap.add_argument(_toolenv.USE_PLATFORM_DATA, action="store_true", help=_toolenv.HELP)
    a = ap.parse_args()
    prev_path = Path(a.out).with_suffix(".json")
    prev = {}
    if prev_path.exists():
        try:
            prev = json.loads(prev_path.read_text())
        except ValueError:
            print(f"ignoring unreadable {prev_path}", flush=True)
    if a.search:
        return main_search(a, prev, prev_path)
    datasets =a.only or (UCR + UEA + [f"demo:{d}" for d in DEMO])
    sources = {}
    for d in datasets:                        # download / cache in this process (and drop unloadable ones)
        try:
            sources[d] = load(d)[4]
        except Exception as e:                # noqa: BLE001
            print(f"skip {d}: {e}", flush=True)
    datasets = [d for d in datasets if d in sources]
    run_sets = list(datasets)
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    done = {}
    if CACHE.exists():
        for ln in CACHE.read_text().splitlines():
            r = json.loads(ln)
            done[(r["dataset"], r["method"], r["seed"])] = r
    todo = [(d, m, s) for d in datasets for m in METHODS for s in SEEDS if (d, m, s) not in done]
    print(f"{len(done)} cached, {len(todo)} to run", flush=True)
    with ProcessPoolExecutor(a.jobs) as ex, CACHE.open("a") as f:
        for r in ex.map(run_one, todo):
            done[(r["dataset"], r["method"], r["seed"])] = r
            f.write(json.dumps(r) + "\n")
            f.flush()
            print(f"{r['dataset']:28s} {r['method']:16s} {r['seed']} acc {r['accuracy']:.3f} ({r['seconds']} s)", flush=True)
    rows = [r for k, r in done.items() if k[0] in datasets]
    if a.only and not a.replace:
        rows, datasets = merge_previous(prev, rows, run_sets, done, sources)
    from backend import db
    db.init()
    res, missing = plan_costing(prev, datasets, run_sets if a.recost else [], done)
    if not a.no_sai and missing:              # cost only the pairs the previous results don't have
        from backend import sai_engine
        if sai_engine.available():
            print(f"costing {len(missing)} (dataset, method) pair(s) with SAI", flush=True)
            for d, m in missing:
                r = done[(d, m, SEEDS[0])]
                try:
                    res[f"{d}|{m}"] = resources(d, m, r["shape"], r["classes"], r.get("params"))
                except Exception as e:          # noqa: BLE001 - reported in the table
                    res[f"{d}|{m}"] = {"status": "error", "reason": f"{type(e).__name__}: {e}"}
        else:
            print("SAI not available: no resource columns for the missing pairs", flush=True)
    st = stats(rows, datasets)
    out_j = {"stats": st, "resources": res, "sources": sources,
             "runs": [{k: v for k, v in r.items() if k != "params"} for r in rows]}
    if prev.get("search"):                    # the search section (--search) is kept
        out_j["search"] = prev["search"]
    Path(a.out).write_text(_with_search(table(rows, res, st, sources), out_j.get("search"), out_j))
    Path(a.out).with_suffix(".json").write_text(json.dumps(out_j, indent=1, default=float))
    print(json.dumps(st["per_method"], indent=1))


if __name__ == "__main__":
    main()
