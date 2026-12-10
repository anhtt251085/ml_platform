# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Round 20: the project pipeline's QAT decision, old rule vs the AutoML engine's hold-out-aware rule
(backend/qat_rule), measured with project-default training.

Per (dataset, size, seed), the way backend/pipeline.run_train trains a project with default settings: the
template's architecture for that size, the platform split (70 / 15 / 15, stratified; seeded here so seeds differ),
default preprocessing (normalisation fit on train), trainer defaults (30 epochs, extended to 1,500 steps on small
data, early stopping on the validation split), PTQ export to INT8 QDQ ONNX (onnxruntime), then the QAT fine-tune the
pipeline runs (max(5, epochs / 3) epochs, at least 300 steps, a tenth of the learning rate, the PTQ ranges fixed).
QAT is always measured, so both rules are applied offline to the same fits:
  * old rule (before round 20): fine-tune when INT8 loses more than 0.01 on the validation split, keep when strictly
    better there;
  * new rule (round 20 = engine 0.20.0): qat_rule.trigger / qat_rule.keep on the validation split;
and every model is scored on the TEST split, which no rule sees.

Datasets: the built-in templates' synthetic demo data (classification, regression, anomaly) and UCR / UEA sets
(official TRAIN + TEST pooled, then split like a project), trained with a template architecture; a few larger
projects (validation split of 299+ windows) show the rule there.

    python tools/project_qat_benchmark.py [--jobs 3] [--seeds 0 1 2 3 4] [--sizes tiny small base] [--only ...]
    python tools/project_qat_benchmark.py --report

Cache: var/project_qat_benchmark_cache.jsonl (an interrupted run resumes)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "automl"), str(ROOT / "tools")]
import _toolenv  # noqa: E402

_toolenv.isolate("sai-projqat-")

CACHE = ROOT / "var" / "project_qat_benchmark_cache.jsonl"
# (name, template id, per class): demo data at a small-project size
DEMO = [("demo:bearing-fault", 80), ("demo:motor-current", 80), ("demo:dc-arc-fault", 80), ("demo:dcdc-fault", 80),
        ("demo:har-imu", 80), ("demo:ecg-rhythm", 80), ("demo:gas-sense", 80), ("demo:battery-soh", 120),
        ("demo:vibration-anomaly", 120)]
UCR = ["GunPoint", "ECG200", "Coffee", "TwoLeadECG", "MoteStrain", "SonyAIBORobotSurface1", "ECGFiveDays",
       "Trace", "CBF", "SyntheticControl", "Beef", "ToeSegmentation1", "BasicMotions", "ERing", "NATOPS", "Libras"]
# larger projects (a validation split of 299+ windows, where the new rule is the old trigger): demo data at 500 per
# class ("@500" in the name) and a larger UEA set
LARGE = [("demo:ecg-rhythm@500", None), ("demo:bearing-fault@500", None), ("demo:har-imu@500", None),
         ("UWaveGestureLibrary", None)]
UCR_TEMPLATE = "har-imu"           # a generic conv / depthwise network of the catalogue


def _data(name: str, per: int | None):
    """X [N, C, 1, T] float32, y, labels, template."""
    from backend import catalog, synth
    if name.startswith("demo:"):
        tid = name.split(":", 1)[1]
        if "@" in tid:
            tid, per = tid.split("@")[0], int(tid.split("@")[1])
        tpl = catalog.builtin()[tid]
        X, y, labels = synth.generate(tpl["synth"], per, seed=7)
        return X, y, labels, tpl
    from benchmark_suite import load
    Xtr, ytr, Xte, yte, _ = load(name)
    X = np.concatenate([Xtr, Xte])[:, :, None, :].astype(np.float32)
    yy = np.concatenate([ytr, yte])
    classes = np.unique(yy)
    return X, np.searchsorted(classes, yy), [str(c) for c in classes], catalog.builtin()[UCR_TEMPLATE]


def run_one(job: tuple) -> list:
    name, per, size, seed = job
    import torch
    torch.set_num_threads(1)
    from backend import archspec, preprocess, qat_rule, qexport, trainer
    from backend.pipeline import float_outputs, int8_outputs
    X, y, labels, tpl = _data(name, per)
    task = tpl["task"]
    meta = {"task": task}
    pcfg = preprocess.normalize_cfg(None, meta, X.shape[1:], task)
    idx = trainer.split(y, task, seed=seed)
    y_stats = (float(y[idx["train"]].mean()), float(y[idx["train"]].std() + 1e-6)) if task == "regression" else None
    X = preprocess.window_ops(X, pcfg)
    off, sc = preprocess.fit_norm(X[idx["train"]], pcfg)
    Xn = preprocess.apply_norm(X, off, sc, pcfg["clip"])
    try:
        spec = trainer.build_spec(tpl["variants"][size], X, task, len(labels))
    except archspec.SpecError as e:
        return [{"dataset": name, "size": size, "seed": seed, "skipped": str(e)}]
    tcfg = trainer.normalize_training({"seed": seed})
    t0 = time.time()
    net, _ = trainer.train(spec, Xn, y, idx, task, epochs=tcfg["epochs"], cfg=tcfg, augment=pcfg["augment"],
                           class_weights=pcfg["class_weights"], y_stats=y_stats, lr=5e-3)
    fit_s = time.time() - t0
    xv, yv, xt, yt = Xn[idx["val"]], y[idx["val"]], Xn[idx["test"]], y[idx["test"]]
    thr = None
    if task == "anomaly":
        with torch.no_grad():
            vo = net(torch.from_numpy(xv)).numpy().reshape(len(xv), -1)
        thr = float(np.percentile(((vo - xv.reshape(len(xv), -1)) ** 2).mean(1), 99))

    def m(out, xs, ys):
        if task == "anomaly" and not (ys == 1).any():
            return -round(float(((out - xs.reshape(len(xs), -1)) ** 2).mean()), 6)
        return trainer.metrics(task, ys, out, labels, y_stats, xs.reshape(len(xs), -1), thr)["value"]

    def sc_(ys, out, xs):
        return qat_rule.score(task, ys, out, m(out, xs, ys))

    import tempfile
    tmp = Path(tempfile.mkdtemp(prefix="pqb-"))
    rng = np.random.default_rng(0)
    calib = Xn[rng.choice(idx["train"], size=min(512, len(idx["train"])), replace=False)]
    net.fold_bn()
    v = {"q": qexport.export_qdq(net, calib, tmp / "ptq.onnx")}
    fo_v, po_v = float_outputs(net, xv), int8_outputs(v, tmp / "ptq.onnx", xv)
    row = {"dataset": name, "size": size, "seed": seed, "task": task, "n_train": len(idx["train"]),
           "n_val": len(xv), "n_test": len(xt), "fit_s": round(fit_s, 2),
           "val_float": sc_(yv, fo_v, xv), "val_ptq": sc_(yv, po_v, xv),
           "float": m(float_outputs(net, xt), xt, yt), "ptq": m(int8_outputs(v, tmp / "ptq.onnx", xt), xt, yt)}
    act, _ = qexport.calibrate(net, calib)
    t1 = time.time()
    net, qh = trainer.qat_finetune(net, act, Xn, y, idx, task, epochs=tcfg["qat_epochs"] or max(5, tcfg["epochs"] // 3),
                                   y_stats=y_stats, cfg=tcfg)
    vq = {"q": qexport.export_qdq(net, calib, tmp / "qat.onnx", q=act)}
    qo_v = int8_outputs(vq, tmp / "qat.onnx", xv)
    row.update(qat_s=round(time.time() - t1, 2), qat_epochs=len(qh), val_qat=sc_(yv, qo_v, xv),
               qat=m(int8_outputs(vq, tmp / "qat.onnx", xt), xt, yt))
    if task == "classification":
        row["val_nll_ptq"] = qat_rule.engine_trial().class_nll(qat_rule.softmax(po_v), yv, len(labels))
        row["val_nll_qat"] = qat_rule.engine_trial().class_nll(qat_rule.softmax(qo_v), yv, len(labels))
    # the two rules, on the validation split only
    trig = qat_rule.trigger("auto", task, row["val_float"], row["val_ptq"], len(xv))
    kp = qat_rule.keep(task, row["val_ptq"], row["val_qat"], yv, po_v, qo_v, len(labels))
    row.update(new_ran=trig["run"], new_kept=bool(trig["run"] and kp["kept"]), new_reason=trig["reason"],
               old_ran=qat_rule.old_rule("auto", task, row["val_float"], row["val_ptq"], row["val_qat"])[0],
               old_kept=qat_rule.old_rule("auto", task, row["val_float"], row["val_ptq"], row["val_qat"])[1])
    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    return [row]


def _final(r, rule):
    return r["qat"] if r[f"{rule}_kept"] else r["ptq"]


def report(rows):
    rows = [r for r in rows if "skipped" not in r and r.get("float") is not None and r.get("ptq") is not None]
    mean = lambda v: float(np.mean(v)) if v else float("nan")      # noqa: E731
    out = []
    groups = [("classification, demo data", lambda r: r["task"] == "classification" and r["dataset"].startswith("demo:")
               and "@" not in r["dataset"]),
              ("classification, UCR / UEA", lambda r: r["task"] == "classification" and not r["dataset"].startswith("demo:")
               and r["dataset"] != "UWaveGestureLibrary"),
              ("classification, larger projects", lambda r: r["task"] == "classification"
               and ("@" in r["dataset"] or r["dataset"] == "UWaveGestureLibrary")),
              ("classification, all", lambda r: r["task"] == "classification"),
              ("classification, hold-out < 299 windows", lambda r: r["task"] == "classification" and r["n_val"] < 299),
              ("classification, hold-out >= 299 windows", lambda r: r["task"] == "classification" and r["n_val"] >= 299),
              ("regression (R²)", lambda r: r["task"] == "regression"),
              ("anomaly (AUC)", lambda r: r["task"] == "anomaly")]
    out.append("| Part (runs) | Float | PTQ | Old rule | **New rule** | QAT always kept |")
    out.append("|---|---|---|---|---|---|")
    for g, f in groups:
        rs = [r for r in rows if f(r) and r.get("qat") is not None]
        if not rs:
            continue
        out.append(f"| {g} ({len(rs)}) | {mean([r['float'] for r in rs]):.4f} | {mean([r['ptq'] for r in rs]):.4f} | "
                   f"{mean([_final(r, 'old') for r in rs]):.4f} | **{mean([_final(r, 'new') for r in rs]):.4f}** | "
                   f"{mean([r['qat'] for r in rs]):.4f} |")
    out.append("")
    out.append("| Rule (all runs) | Fine-tuned | Kept | Final INT8 worse than PTQ on TEST | Better | QAT s per run |")
    out.append("|---|---|---|---|---|---|")
    for rule in ("old", "new"):
        ran = [r for r in rows if r[f"{rule}_ran"]]
        kept = [r for r in rows if r[f"{rule}_kept"]]
        out.append(f"| {rule} | {len(ran)} of {len(rows)} | {len(kept)} | {sum(r['qat'] < r['ptq'] for r in kept)} | "
                   f"{sum(r['qat'] > r['ptq'] for r in kept)} | {mean([r['qat_s'] if r in ran else 0 for r in rows]):.2f} |")
    out.append("")
    fit = mean([r["fit_s"] for r in rows])
    out.append(f"Training (float fit) {fit:.1f} s per run on average; the QAT fine-tune {mean([r['qat_s'] for r in rows]):.1f} s "
               f"when it runs. Validation (hold-out) windows: median {int(np.median([r['n_val'] for r in rows]))}, "
               f"{sum(r['n_val'] >= 299 for r in rows)} of {len(rows)} runs at 299 or more.")
    out.append("")
    out.append("| Dataset | Task | Size | Runs | Hold-out | Float | PTQ | QAT | Old | New | Old ran/kept | New ran/kept |")
    out.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    from collections import defaultdict
    g = defaultdict(list)
    for r in rows:
        g[(r["dataset"], r["size"])].append(r)
    for (d, s), rs in g.items():
        mm = lambda k: mean([r[k] for r in rs])      # noqa: E731
        out.append(f"| {d} | {rs[0]['task']} | {s} | {len(rs)} | {int(mm('n_val'))} | {mm('float'):.4f} | {mm('ptq'):.4f} | "
                   f"{mm('qat'):.4f} | {mean([_final(r, 'old') for r in rs]):.4f} | {mean([_final(r, 'new') for r in rs]):.4f} | "
                   f"{sum(r['old_ran'] for r in rs)}/{sum(r['old_kept'] for r in rs)} | "
                   f"{sum(r['new_ran'] for r in rs)}/{sum(r['new_kept'] for r in rs)} |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=3)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--sizes", nargs="*", default=["tiny", "small", "base"])
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--report", action="store_true")
    ap.add_argument(_toolenv.USE_PLATFORM_DATA, action="store_true", help=_toolenv.HELP)
    a = ap.parse_args()
    sets = [(d, p) for d, p in DEMO] + [(u, None) for u in UCR] + LARGE
    if a.only:
        sets = [(d, p) for d, p in sets if d in a.only]
    done = {}
    if CACHE.exists():
        for line in CACHE.read_text().splitlines():
            r = json.loads(line)
            done[(r["dataset"], r["size"], r["seed"])] = r
    jobs = [(d, p, s, sd) for d, p in sets for s in a.sizes for sd in a.seeds
            if (d, s, sd) not in done and not a.report]
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.jobs) as ex, open(CACHE, "a") as f:
        futs = [ex.submit(run_one, j) for j in jobs]
        for fu, j in zip(futs, jobs):
            try:
                rs = fu.result()
            except Exception as e:                      # noqa: BLE001 - one bad dataset must not stop the run
                rs = [{"dataset": j[0], "size": j[2], "seed": j[3], "skipped": f"{type(e).__name__}: {e}"}]
            for r in rs:
                done[(r["dataset"], r["size"], r["seed"])] = r
                f.write(json.dumps(r, default=float) + "\n")
                f.flush()
                print(json.dumps({k: r.get(k) for k in ("dataset", "size", "seed", "n_val", "float", "ptq", "qat",
                                                        "new_ran", "new_kept", "old_ran", "old_kept", "fit_s", "qat_s",
                                                        "skipped")}), flush=True)
    names = [d for d, _ in sets]
    rows = [r for k, r in done.items() if k[0] in names and k[1] in a.sizes and k[2] in a.seeds]
    rows.sort(key=lambda r: (names.index(r["dataset"]), a.sizes.index(r["size"]), r["seed"]))
    md = report(rows)
    print(md)
    (ROOT / "var" / "project_qat_benchmark.md").write_text(md + "\n")


if __name__ == "__main__":
    main()
