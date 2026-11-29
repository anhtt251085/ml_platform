# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""One trial: a candidate configuration evaluated across the inner folds (and seeds) of the development data.

The trial receives a *development-only* data handle (data/dev.npz); test rows are not in it and the trial spec
holds no path to them. Per fold: build examples (windows after the split), fit the fold-local pipeline on the
training part, fit the model, predict the validation part. Results: per-fold metrics (metrics.jsonl),
out-of-fold predictions keyed by example id (predictions_dev.json), aggregated metrics, cost and the fitted
state of fold 0 (checkpoint/) for inspection and replay.

Run in a subprocess by the local executor (`python -m sai_automl.worker spec.json`) or inline."""

from __future__ import annotations

import json
import os
import resource
import time
import traceback
from pathlib import Path

import numpy as np

from . import metrics as M
from . import preprocess, registry
from .config import LOWER_IS_BETTER, task_family

# ---- development / sealed data handles ---------------------------------------------------------------------------
def save_subset(ds, rows: np.ndarray, path: Path):
    from .data import Dataset  # noqa: F401
    rows = np.asarray(rows, np.int64)
    arrays = {"target": ds.target[rows], "source_rows": rows}
    for k in ("entity", "run", "time", "weight"):
        v = getattr(ds, k)
        if v is not None:
            arrays[k] = v[rows].astype(str) if v.dtype == object else v[rows]
    if ds.windows is not None:
        arrays["windows"] = ds.windows[rows]
    for i, f in enumerate(ds.features):
        if f in ds.columns:
            col = ds.columns[f][rows]
            arrays[f"col{i}"] = col.astype(str) if col.dtype == object else col
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **arrays)
    meta = {"kind": ds.kind, "task": ds.task, "features": ds.features, "categorical": ds.categorical,
            "classes": ds.classes, "n": int(len(rows))}
    Path(str(path) + ".json").write_text(json.dumps(meta))


def load_subset(path: Path):
    from .data import Dataset
    meta = json.loads(Path(str(path) + ".json").read_text())
    with np.load(path, allow_pickle=False) as z:
        a = {k: z[k] for k in z.files}
    obj = lambda k: a[k].astype(object) if k in a and a[k].dtype.kind == "U" else a.get(k)   # noqa: E731
    cols = {}
    for i, f in enumerate(meta["features"]):
        if f"col{i}" in a:
            cols[f] = a[f"col{i}"].astype(object) if a[f"col{i}"].dtype.kind == "U" else a[f"col{i}"]
    ds = Dataset(meta["kind"], meta["task"], meta["features"], a["target"], cols, meta["categorical"],
                 obj("entity"), obj("run"), a.get("time"), a.get("weight"), a.get("windows"), meta["classes"])
    ds.source_rows = a["source_rows"]
    return ds


def make_adapter(cand, ds, cfg):
    n_classes = len(ds.classes)
    if cand.adapter == "classical":
        from .adapters.classical import ClassicalAdapter
        return ClassicalAdapter(cand.family, ds.classification, n_classes)
    from .adapters.deep import DeepAdapter
    return DeepAdapter(cand.family, ds.classification, n_classes, bool(cfg["protocol"].get("causal", True)))


def view_of(cand) -> str:
    return "sequence" if cand.input_kind == "sequence_raw" else "table"


def _rusage():
    s, c = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return s.ru_utime + s.ru_stime + c.ru_utime + c.ru_stime, max(s.ru_maxrss, c.ru_maxrss) * 1024


def run_trial(spec: dict) -> dict:
    """spec: {trial_id, study_dir, cfg, candidate, config, folds, seeds, fidelity, budget, dev_data, prune}."""
    t0 = time.time()
    cpu0, _ = _rusage()
    tdir = Path(spec["study_dir"]) / "trials" / str(spec["trial_id"])
    tdir.mkdir(parents=True, exist_ok=True)
    (tdir / "config.json").write_text(json.dumps({k: spec[k] for k in ("candidate", "config", "seeds", "fidelity",
                                                                     "stage")}, indent=1, default=str))
    hb = tdir / "heartbeat"
    cfg = spec["cfg"]
    task = cfg["task"]
    primary = cfg["protocol"]["primary_metric"]
    lower = primary in LOWER_IS_BETTER
    rul = primary == "rul_score" or "rul" in str(cfg["data"].get("target", "")).lower()
    try:
        cand = registry.get(spec["candidate"])
        why = cand.available()
        if why:
            return {"status": "SKIPPED", "reason": why}
        if "sealed" in str(spec["dev_data"]):
            raise PermissionError("a trial was given the sealed test data")
        ds = load_subset(Path(spec["dev_data"]))
        if cand.space.params:
            bad = cand.space.valid(spec["config"])
            if bad:
                return {"status": "SKIPPED", "reason": bad}
        n_classes = len(ds.classes)
        fold_rows, oof = [], {"id": [], "y": [], "pred": [], "group": [], "fold": [], "seed": []}
        info = {}
        mlog = open(tdir / "metrics.jsonl", "w")
        for seed in spec["seeds"]:
            for fi, (tr, va) in enumerate(spec["folds"]):
                ex_tr = preprocess.build(ds, np.asarray(tr), cfg)
                ex_va = preprocess.build(ds, np.asarray(va), cfg)
                if len(ex_tr) < 2 or len(ex_va) < 1:
                    raise ValueError(f"fold {fi}: {len(ex_tr)} training / {len(ex_va)} validation examples "
                                     "(window longer than the entities?)")
                pipe = preprocess.Pipeline(view_of(cand)).fit(ex_tr)
                Xtr, Xva = pipe.transform(ex_tr), pipe.transform(ex_va)
                ad = make_adapter(cand, ds, cfg)
                budget = {"seed": int(seed) * 1000 + fi, "threads": spec["budget"].get("threads", 1),
                          "device": spec["budget"].get("device", "cpu"),
                          "epochs": max(1, int(round(spec["budget"].get("max_epochs", 30) * spec["fidelity"]))),
                          "max_seconds": spec["budget"].get("trial_seconds", 1800) / max(1, len(spec["folds"]) * len(spec["seeds"]))}

                def cb(step, fidelity, value=None):
                    hb.write_text(json.dumps({"t": time.time(), "fold": fi, "step": step}))
                info = ad.fit((Xtr, ex_tr.y), (Xva, ex_va.y), spec["config"], budget, cb)
                pred = ad.predict(Xva, output_kind="auto")
                m = M.compute(task, ex_va.y, pred, n_classes, rul)
                row = {"seed": seed, "fold": fi, "n_train": len(ex_tr), "n_valid": len(ex_va),
                       primary: M.value(m, primary), "metrics": {k: v for k, v in m.items() if k != "confusion"},
                       "fit": info, "time": time.time() - t0}
                mlog.write(json.dumps(row, default=float) + "\n")
                mlog.flush()
                fold_rows.append(row)
                pv = pred.tolist() if pred.ndim == 1 else pred.tolist()
                oof["id"] += ex_va.ids.tolist()
                oof["y"] += np.asarray(ex_va.y).tolist()
                oof["pred"] += pv
                oof["group"] += (ex_va.groups.tolist() if ex_va.groups is not None else [None] * len(ex_va))
                oof["fold"] += [fi] * len(ex_va)
                oof["seed"] += [seed] * len(ex_va)
                if fi == 0 and seed == spec["seeds"][0]:
                    ad.save(tdir / "checkpoint")
                    (tdir / "checkpoint" / "pipeline.json").write_text(json.dumps(pipe.state))
                # median pruning after the first fold (single owner: this engine; no scheduler pruning)
                pr = spec.get("prune")
                v = row[primary]
                if pr and fi == 0 and seed == spec["seeds"][0] and pr.get("first_fold") and v is not None:
                    med = float(np.median(pr["first_fold"]))
                    if (v > med) if lower else (v < med):
                        mlog.close()
                        return {"status": "PRUNED", "reason": f"fold 0 {primary} {v:.4g} worse than median {med:.4g}",
                                "first_fold": v, "cost": _cost(t0, cpu0, info)}
        mlog.close()
        vals = [r[primary] for r in fold_rows if r[primary] is not None]
        if not vals:
            return {"status": "FAILED", "reason": f"{primary} undefined on every fold"}
        agg = {}
        for k in fold_rows[0]["metrics"]:
            xs = [r["metrics"][k] for r in fold_rows if isinstance(r["metrics"].get(k), (int, float))]
            if xs:
                agg[k] = {"mean": float(np.mean(xs)), "std": float(np.std(xs))}
        pred_arr = np.asarray(oof["pred"])
        pg = M.per_group(task, oof["y"], pred_arr, oof["group"] if oof["group"][0] is not None else None, primary,
                         n_classes, rul)
        (tdir / "predictions_dev.json").write_text(json.dumps(oof, default=str))
        best_epochs = [r["fit"].get("best_epoch") for r in fold_rows if r["fit"].get("best_epoch")]
        return {"status": "COMPLETED", "primary": float(np.mean(vals)), "primary_std": float(np.std(vals)),
                "first_fold": fold_rows[0][primary], "metrics": agg, "per_group": pg,
                "worst_group": M.worst_group(pg, primary, lower), "folds": len(spec["folds"]), "seeds": spec["seeds"],
                "n_examples": len(oof["id"]), "fit": info,
                "best_epoch": int(np.median(best_epochs)) if best_epochs else None,
                "cost": _cost(t0, cpu0, info)}
    except Exception as e:                       # noqa: BLE001 - every failure is recorded with its reason
        (tdir / "error.txt").write_text(traceback.format_exc())
        kind = "OOM" if "out of memory" in str(e).lower() else type(e).__name__
        return {"status": "FAILED", "reason": f"{kind}: {e}"[:500]}


def _cost(t0, cpu0, info):
    cpu, rss = _rusage()
    return {"wall_s": round(time.time() - t0, 3), "cpu_s": round(cpu - cpu0, 3), "peak_rss_bytes": int(rss),
            "params": (info or {}).get("params")}


def main(spec_path: str):
    spec = json.loads(Path(spec_path).read_text())
    os.environ.setdefault("OMP_NUM_THREADS", str(spec["budget"].get("threads", 1)))
    res = run_trial(spec)
    out = Path(spec_path).with_name("result.json")
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(res, default=float))
    tmp.replace(out)                              # atomic: a reader never sees half a result
