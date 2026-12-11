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
import math
import os
import resource
import time
import traceback
from pathlib import Path

import numpy as np

from . import metrics as M
from . import preprocess, registry
from .config import LOWER_IS_BETTER

# ---- development / sealed data handles ---------------------------------------------------------------------------
def save_subset(ds, rows: np.ndarray, path: Path):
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
    if cand.adapter == "custom":
        from .plugins import make_custom
        return make_custom(cand, task=ds.task, n_classes=n_classes, classification=ds.classification,
                           causal=bool(cfg["protocol"].get("causal", True)))
    if cand.adapter == "foundation":
        from .adapters.foundation import FoundationAdapter
        return FoundationAdapter(cand.family, ds.classification, n_classes)
    if cand.adapter == "classical":
        from .adapters.classical import ClassicalAdapter
        return ClassicalAdapter(cand.family, ds.classification, n_classes)
    if cand.adapter == "anomaly":
        from .adapters.anomaly import ClassicalAnomaly
        return ClassicalAnomaly(cand.family)
    if cand.adapter == "anomaly_ae":
        from .adapters.anomaly import AEAnomaly
        return AEAnomaly()
    if cand.adapter == "rocket":
        from .adapters.rocket import RocketAdapter
        return RocketAdapter(ds.classification, n_classes, cand.family)
    if cand.adapter == "pretrained_anomaly":
        from .adapters.pretrained_anomaly import PretrainedAnomaly
        return PretrainedAnomaly(cand.family)
    from .adapters.deep import DeepAdapter
    return DeepAdapter(cand.family, ds.classification, n_classes, bool(cfg["protocol"].get("causal", True)))


def view_of(cand, kind: str | None = None) -> str:
    if cand.input_kind == "image_raw" or (cand.input_kind == "auto" and kind == "image"):
        return "image"
    if cand.input_kind == "sequence_raw" or (cand.input_kind == "auto" and kind and kind not in ("tabular", "image")):
        return "sequence"
    return "table"


def quantizable(cand) -> bool:
    """Deep models get a simulated INT8 twin (N3); classical, custom and foundation models are evaluated in float."""
    return cand is not None and (cand.adapter in ("deep", "anomaly_ae")
                                 or (cand.adapter == "custom" and bool(cand.deploy.get("int8_twin"))))


def augmenting(cfg: dict, trial_cfg: dict | None) -> bool:
    au = cfg.get("augment") or {}
    return bool(au.get("enabled") or (au.get("search") and int((trial_cfg or {}).get("augment", 0))))


def augmented(ex, cfg: dict, seed: int):
    """The training examples plus field-perturbed copies (labels, groups and times repeated; ids suffixed)."""
    from . import robustness as RB
    au = cfg.get("augment") or {}
    Xa, idx = RB.augment(ex.X, RB.names_for(cfg, "train"), np.random.default_rng(seed), int(au.get("copies", 1)))
    if not len(idx):
        return ex
    cat = {k: np.concatenate([v, v[idx]]) for k, v in (ex.cat or {}).items()} or None
    return preprocess.Examples(np.concatenate([ex.X, Xa.astype(ex.X.dtype)]), np.concatenate([np.asarray(ex.y),
                               np.asarray(ex.y)[idx]]), np.concatenate([ex.ids, np.array([f"{i}~aug" for i in
                                                                                         ex.ids[idx]], dtype=object)]),
                               np.concatenate([ex.groups, ex.groups[idx]]) if ex.groups is not None else None,
                               np.concatenate([ex.weight, ex.weight[idx]]) if ex.weight is not None else None, cat,
                               np.concatenate([ex.times, ex.times[idx]]) if ex.times is not None else None)


class Pruned(Exception):
    pass


def _rusage():
    s, c = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return s.ru_utime + s.ru_stime + c.ru_utime + c.ru_stime, max(s.ru_maxrss, c.ru_maxrss) * 1024


def asha_rungs(max_epochs: int, min_epochs: int, eta: int) -> list[int]:
    out, r = [], min_epochs
    while r < max_epochs:
        out.append(int(r))
        r *= eta
    return out


def _split_normals(ex, frac: float, seed: int):
    """Normal training examples -> (fit, calibration) for the anomaly threshold; by group when groups exist."""
    norm = np.flatnonzero(np.asarray(ex.y) == 0)
    if ex.groups is not None:
        gs = sorted(set(np.asarray(ex.groups)[norm].tolist()), key=str)
        if len(gs) >= 4:
            rng = np.random.default_rng(seed)
            cal_g = set(rng.choice(gs, max(1, int(round(len(gs) * frac))), replace=False).tolist())
            m = np.array([g in cal_g for g in np.asarray(ex.groups)[norm]])
            return norm[~m], norm[m]
    if ex.times is not None:                       # no usable groups: the latest normal examples calibrate
        norm = norm[np.argsort(np.asarray(ex.times)[norm], kind="stable")]
    k = max(1, int(round(len(norm) * frac)))
    return norm[:-k], norm[-k:]


def _subset(ex, idx):
    return preprocess.Examples(ex.X[idx], np.asarray(ex.y)[idx], ex.ids[idx],
                               ex.groups[idx] if ex.groups is not None else None,
                               ex.weight[idx] if ex.weight is not None else None,
                               {k: v[idx] for k, v in (ex.cat or {}).items()} or None,
                               ex.times[idx] if ex.times is not None else None)


EARLY_STOP_FRACTION = 0.15       # inner early-stopping split of a fold's training part (iterative models)


def early_stopping_split(ex, frac: float, seed: int):
    """A fold's training examples -> (fit, early-stopping) indices, so an iterative model never early-stops (or
    restores its best epoch) on the scored validation fold. By group when there are at least 4 groups (whole groups
    held out, as the outer folds do), else the latest examples in time, else a seeded random part. None when the
    part is too small to split (the model then trains its fixed epoch budget)."""
    n = len(ex)
    if n < 10:
        return None
    if ex.groups is not None:
        gs = sorted(set(np.asarray(ex.groups).tolist()), key=str)
        if len(gs) >= 4:
            rng = np.random.default_rng(seed)
            es_g = set(rng.choice(np.asarray(gs, dtype=object), max(1, int(round(len(gs) * frac))),
                                  replace=False).tolist())
            m = np.array([g in es_g for g in np.asarray(ex.groups)])
            if 2 <= (~m).sum() and m.sum() >= 1:
                return np.flatnonzero(~m), np.flatnonzero(m)
    k = max(1, int(round(n * frac)))
    if ex.times is not None:
        order = np.argsort(np.asarray(ex.times, np.float64), kind="stable")
    else:
        order = np.random.default_rng(seed).permutation(n)
    return np.sort(order[:-k]), np.sort(order[-k:])


def iterative(cand, ad) -> bool:
    """Models that early-stop on the `valid` argument of fit() (epochs, best-epoch restore)."""
    if cand.adapter in ("deep", "anomaly_ae"):
        return True
    from .adapters.deep import DeepAdapter
    return isinstance(ad, DeepAdapter) or (cand.adapter == "custom" and cand.fit_mode == "iterative")


def weight_note(cand, ad, weight) -> str | None:
    """What happened to data.weight for this adapter (None: no weights)."""
    if weight is None:
        return None
    if getattr(ad, "accepts_sample_weight", None) and ad.accepts_sample_weight():
        return "used (sample_weight)"
    return f"ignored: {cand.id} does not take sample weights"


QAT_MIN_DROP = 0.01          # auto: fine-tune when INT8 loses more than this (metric units; relative for errors)
QAT_CONFIDENCE = 0.95        # round 19: how sure auto must be that INT8 loses at most qat_min_drop before it skips


def qat_min_windows(threshold: float, confidence: float = QAT_CONFIDENCE) -> int:
    """Fewest held-out windows on which "no INT8 loss seen" bounds the true loss by `threshold` at `confidence`:
    with n windows and no loss seen, the loss can still be up to 1 - (1 - c)^(1/n) (~3/n). Below this size the
    decision part cannot resolve the threshold (0.01 -> 299 windows)."""
    if threshold <= 0:
        return 1 << 62
    if threshold >= 1:
        return 1
    return int(math.ceil(math.log(1.0 - confidence) / math.log1p(-threshold)))


def qat_trigger(mode: str, drop_d, n_decide: int, threshold: float) -> tuple:
    """Round 19: whether to fine-tune; (run, reason). auto fine-tunes when INT8 loses more than `threshold` on the
    decision part (the held-out early-stopping part), and also when that part has fewer than
    qat_min_windows(threshold) windows: too few to see such a loss (round 18 skipped there and missed most of the
    cases where QAT helps on small data). It skips only when a large enough decision part shows a loss within the
    threshold. (INT8-vs-float agreement on the fit part is no substitute: the network fits those windows confidently,
    so it overstates the agreement on unseen data.)"""
    if mode == "off":
        return False, "off"
    if mode == "always":
        return True, "always"
    if drop_d is None:
        return False, "INT8 metric undefined on the decision part"
    if drop_d > threshold:
        return True, f"PTQ loses {drop_d:.4g} > {threshold:g} on the decision part"
    need = qat_min_windows(threshold)
    if n_decide < need:
        return True, (f"PTQ loses {drop_d:.4g} on {n_decide} held-out windows, too few to resolve {threshold:g} "
                      f"(needs {need}): fine-tune and compare")
    return False, f"PTQ loses {drop_d:.4g} <= {threshold:g} on {n_decide} windows: not needed"


def qat_keep(q_d, p_d, lower: bool, tie_break: bool | None = None) -> bool:
    """Round 19: keep the fine-tuned copy when its INT8 twin scores better than PTQ on the decision part, or equal
    there and `tie_break` (classification: a lower cross-entropy of the true class on that part; None: no such
    evidence, PTQ stays). On a few dozen windows ties are the common case, and round 18's strict rule threw those
    fine-tunes away. Never keeps a copy that scores worse than PTQ on the decision part."""
    if q_d is None:
        return False
    if p_d is None:
        return True
    if q_d != p_d:
        return (q_d < p_d) if lower else (q_d > p_d)
    return bool(tie_break)


def class_nll(probs, y, n_classes):
    """Mean cross-entropy of the true class (None when the outputs are not class probabilities)."""
    p = np.asarray(probs, np.float64)
    if not n_classes or p.ndim != 2 or p.shape[1] < 2 or len(p) != len(y):
        return None
    try:
        yi = np.asarray(y).astype(np.int64)
    except (TypeError, ValueError):
        return None
    if len(yi) == 0 or yi.min() < 0 or yi.max() >= p.shape[1] or np.any(p < -1e-6) or \
            not np.allclose(p.sum(1), 1.0, atol=1e-3):
        return None
    return float(-np.mean(np.log(np.clip(p[np.arange(len(yi)), yi], 1e-12, 1.0))))


def qat_mode(q: dict) -> str:
    """auto | always | off (quantization.qat; the legacy quantization.mode "qat" means always)."""
    m = q.get("qat")
    if m in ("auto", "always", "off"):
        return m
    return "always" if q.get("mode") == "qat" else "auto"


def qat_step(ad, qa, train, decide, Xva, config, budget, q, task, n_classes, rul, primary, lower, fold_t0):
    """Quantization-aware fine-tuning of one fold's fitted model, kept only when it does not hurt (rounds 18, 19).

    The trigger and the keep decision are measured on the fold's early-stopping part (`decide`, held out of the
    fit, never the scored validation fold), taking its size into account: see qat_trigger and qat_keep. The fine-tune runs on a copy,
    within what is left of the fold's time share (the study's deadline included), so a study's budget is never
    exceeded for it. Returns (record, (adapter, twin) to keep or None)."""
    import copy

    from .adapters.quant import drop, int8_twin
    mode = qat_mode(q)
    rec = {"mode": mode, "ran": False}
    if mode == "off":
        rec["reason"] = "off"
        return rec, None
    if not callable(getattr(ad, "qat_finetune", None)):
        rec["reason"] = "this model's trainer has no QAT"
        return rec, None
    if decide is None:
        rec["reason"] = "no held-out part of the fold's training data to decide on"
        return rec, None
    Xd, yd = decide
    val = lambda p_: M.value(M.compute(task, yd, p_, n_classes, rul), primary)      # noqa: E731
    fo_d, po_d = ad.predict(Xd, output_kind="auto"), qa.predict(Xd, output_kind="auto")
    f_d, p_d = val(fo_d), val(po_d)
    thr = float(q.get("qat_min_drop", QAT_MIN_DROP))
    d = drop(f_d, p_d, lower, relative=lower)
    rec.update(decide_float=f_d, decide_ptq=p_d, decide_drop=d, threshold=thr, decide_windows=int(len(Xd)))
    run, why = qat_trigger(mode, d, len(Xd), thr)
    if not run:
        rec["reason"] = why
        return rec, None
    rec["trigger"] = why
    deadline = min(fold_t0 + float(budget.get("max_seconds", 1e9)), float(budget.get("deadline") or 1e18))
    if time.time() >= deadline:
        rec["reason"] = "no time left in this trial's budget"
        return rec, None
    qad = copy.deepcopy(ad)
    info = qad.qat_finetune(train, config, {"qat_epochs": int(q.get("qat_epochs", 3)), "deadline": deadline,
                                           "qat_min_steps": int(q.get("qat_min_steps", 0)),
                                           "seed": budget.get("seed", 0),
                                           "calibration_examples": int(q.get("calibration_examples", 256))})
    if not info.get("epochs"):
        rec["reason"] = info.get("stopped") or "no time left in this trial's budget"   # e.g. diverged: float kept
        return rec, None
    qqa, _ = int8_twin(qad, train[0], int(q.get("calibration_examples", 256)))
    qo_d = qqa.predict(Xd, output_kind="auto")
    q_d = val(qo_d)
    tie = None
    if q_d is not None and q_d == p_d:
        nq, np_ = class_nll(qo_d, yd, n_classes), class_nll(po_d, yd, n_classes)
        if nq is not None and np_ is not None:
            tie = nq < np_
            rec.update(decide_nll_ptq=np_, decide_nll_qat=nq)
    better = qat_keep(q_d, p_d, lower, tie)
    rec.update(ran=True, kept=bool(better), decide_qat=q_d, epochs=info["epochs"], seconds=info["seconds"],
               stopped=info.get("stopped"), pred_qat=qqa.predict(Xva, output_kind="auto"),
               reason=("QAT INT8 better on the decision part" if better and q_d != p_d else
                       "QAT INT8 as good on the decision part, lower cross-entropy: kept" if better else
                       "QAT INT8 worse on the decision part: PTQ model kept" if q_d != p_d else
                       "QAT INT8 as good on the decision part, no lower cross-entropy: PTQ model kept"))
    return rec, ((qad, qqa) if better else None)


def qat_summary(fold_rows: list, primary: str, q: dict) -> dict | None:
    """Per trial: PTQ and QAT INT8 (validation folds; QAT only where it ran), folds where QAT ran / was kept."""
    recs = [r.get("qat") for r in fold_rows if r.get("qat") is not None]
    if not recs:
        return None
    ptq = [r["int8_ptq_" + primary] for r in fold_rows if r.get("int8_ptq_" + primary) is not None]
    pairs = [(r["int8_ptq_" + primary], r["int8_qat_" + primary]) for r in fold_rows
             if r.get("int8_qat_" + primary) is not None and r.get("int8_ptq_" + primary) is not None]
    ran = [x for x in recs if x.get("ran")]
    kept = [x for x in ran if x.get("kept")]
    mean = lambda v: float(np.mean(v)) if v else None      # noqa: E731
    return {"mode": qat_mode(q), "folds": len(recs), "folds_ran": len(ran), "folds_kept": len(kept),
            "kept": len(kept) * 2 > len(recs), "seconds": round(sum(x.get("seconds") or 0 for x in ran), 3),
            "epochs": max([x.get("epochs") or 0 for x in ran] or [0]),
            "ptq": mean(ptq),                                   # PTQ INT8, every fold
            "qat": mean([b for _, b in pairs]),                 # QAT INT8, folds where it ran (kept or not)
            "ptq_same_folds": mean([a for a, _ in pairs]),      # PTQ INT8 on those folds (paired with qat)
            "reasons": sorted({x.get("reason") for x in recs if x.get("reason")})}


def run_trial(spec: dict) -> dict:
    """spec: {trial_id, study_dir, cfg, candidate, config, folds, seeds, fidelity, budget, dev_data, prune}."""
    from . import calibration as CAL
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
    q = cfg.get("quantization") or {"mode": "none"}
    an = cfg.get("anomaly") or {}
    cal_cfg = cfg.get("calibration") or {}
    is_anom = task == "anomaly_detection"
    pr = spec.get("prune") or {}
    robust_sel = (cfg.get("robustness") or {}).get("select_on") == "mean_perturbed"
    asha = pr.get("asha")
    rung_values: dict = {}
    mlog = None
    try:
        from . import plugins
        from . import robustness as RB
        plugins.register_config_models(cfg)
        plugins.register_spec_candidates(spec.get("custom_candidates"))   # Python-API candidates (M20)
        rb_problems = RB.resolve(cfg)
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
        if task == "forecasting":
            from . import forecasting
            return forecasting.run_trial(spec, ds, cand, tdir, t0, lambda t0_, info_: _cost(t0_, cpu0, info_))
        n_classes = len(ds.classes)
        fe = preprocess.front_end(cfg, spec["config"])
        do_q = q.get("mode", "none") != "none" and quantizable(cand)
        fold_rows = []
        oof = {"id": [], "y": [], "pred": [], "group": [], "fold": [], "seed": [], "time": []}
        if do_q:
            oof["pred_int8"] = []
        info = {}
        teacher = spec.get("teacher")              # X1: {candidate, config, alpha, temperature}
        tcand = registry.get(teacher["candidate"]) if teacher else None
        folds, seeds = spec["folds"], spec["seeds"]
        if spec.get("probe"):                      # X3 freeze-thaw probe: fold 0, first seed, a few epochs
            folds, seeds = folds[:1], seeds[:1]
        mlog = open(tdir / "metrics.jsonl", "w")
        weight_info = None
        for seed in seeds:
            for fi, (tr, va) in enumerate(folds):
                # int16 inputs: the scale is fitted on this fold's training rows and applied to its validation rows
                sc16 = preprocess.input_scale(cfg, ds, np.asarray(tr)) if fe["input_format"] == "int16" else None
                ex_tr = preprocess.build(ds, np.asarray(tr), cfg, spec["config"], scale=sc16)
                ex_va = preprocess.build(ds, np.asarray(va), cfg, spec["config"], scale=sc16)
                if len(ex_tr) < 2 or len(ex_va) < 1:
                    raise ValueError(f"fold {fi}: {len(ex_tr)} training / {len(ex_va)} validation examples "
                                     "(window longer than the entities?)")
                cal_part = None
                if is_anom:                                # fit on normal examples only; calibrate the threshold
                    fit_idx, cal_idx = _split_normals(ex_tr, float(an.get("calibration_fraction", 0.25)), int(seed) + fi)
                    if len(fit_idx) < 4 or len(cal_idx) < 2:
                        raise ValueError(f"fold {fi}: too few normal examples to fit and calibrate")
                    cal_part = _subset(ex_tr, cal_idx)
                    ex_tr = _subset(ex_tr, fit_idx)
                ad = make_adapter(cand, ds, cfg)
                fold_t0 = time.time()
                ex_es = None                       # early stopping: an inner part of the training part, never `va`
                if iterative(cand, ad):
                    sp_ = early_stopping_split(ex_tr, EARLY_STOP_FRACTION, int(seed) * 1000 + fi)
                    if sp_ is not None:
                        ex_es, ex_tr = _subset(ex_tr, sp_[1]), _subset(ex_tr, sp_[0])
                if augmenting(cfg, spec["config"]) and not is_anom:
                    ex_tr = augmented(ex_tr, cfg, int(seed) * 1000 + fi)
                pipe = preprocess.Pipeline(view_of(cand, ds.kind), fe["bands"], fe.get("stft")).fit(ex_tr)
                Xtr, Xva = pipe.transform(ex_tr), pipe.transform(ex_va)
                Xes = pipe.transform(ex_es) if ex_es is not None else None
                weight_info = weight_note(cand, ad, ex_tr.weight)
                budget = {"seed": int(seed) * 1000 + fi, "threads": spec["budget"].get("threads", 1),
                          "device": spec["budget"].get("device", "cpu"),
                          "epochs": max(1, int(round(spec["budget"].get("max_epochs", 30) * spec["fidelity"]))),
                          "max_seconds": min(spec["budget"].get("trial_seconds", 1800),
                                             max(1.0, (spec["budget"].get("deadline") or 1e18) - time.time()))
                          / max(1, len(spec["folds"]) * len(spec["seeds"])),
                          "qat_epochs": 0}            # QAT runs after the fit, kept only when it helps (round 18)
                if ex_tr.weight is not None:
                    budget["sample_weight"] = np.asarray(ex_tr.weight, np.float64)
                first = fi == 0 and seed == spec["seeds"][0]
                if first and spec.get("probe"):
                    budget["save_resume"] = str(tdir / "resume.pt")
                if first and spec.get("resume_from"):
                    budget["resume"] = str(Path(spec["resume_from"]) / "resume.pt")
                ytr = ex_tr.y
                if tcand is not None:                  # teacher fitted on this fold's training part only
                    tcfg = {**teacher["config"], **{k: spec["config"][k] for k in ("window", "decimate", "bands")
                                                    if k in spec["config"]}}
                    tpipe = preprocess.Pipeline(view_of(tcand, ds.kind), fe["bands"], fe.get("stft")).fit(ex_tr)
                    tad = make_adapter(tcand, ds, cfg)
                    tad.fit((tpipe.transform(ex_tr), ex_tr.y),
                            (tpipe.transform(ex_es), ex_es.y) if ex_es is not None else None, tcfg,
                            {**budget, "save_resume": None, "resume": None, "qat_epochs": 0}, None)
                    tpred = tad.predict(tpipe.transform(ex_tr), output_kind="auto")
                    if ds.classification:
                        budget.update(soft_targets=tpred, kd_alpha=teacher["alpha"], kd_temperature=teacher["temperature"])
                    else:                              # regression: blended targets, any student adapter
                        ytr = (1 - teacher["alpha"]) * np.asarray(ex_tr.y, np.float64) + teacher["alpha"] * tpred

                def cb(step, fidelity, value=None):
                    hb.write_text(json.dumps({"t": time.time(), "fold": fi, "step": step}))
                    # ASHA (N4): at each rung, continue only if in the top 1/eta of trials that reached it
                    # (same fold, same fidelity, same cohort: fold 0 of the first seed, validation loss)
                    if asha and first and value is not None and step in asha["rungs"]:
                        rung_values[str(step)] = float(value)
                        others = asha["seen"].get(str(step), [])
                        if len(others) >= asha["eta"] - 1:
                            allv = sorted(others + [float(value)])
                            keep = max(1, len(allv) // asha["eta"])
                            if float(value) > allv[keep - 1]:
                                raise Pruned(f"ASHA rung {step} epochs: validation loss {value:.4g} not in the top "
                                             f"1/{asha['eta']} of {len(allv)}")
                valid = None if Xes is None else ((Xes, None) if is_anom else (Xes, ex_es.y))
                info = ad.fit((Xtr, ytr), valid, spec["config"], budget, cb)
                if info is not None and Xes is not None:
                    info = {**info, "early_stopping": f"inner split of the fold's training part ({len(Xes)} examples)"}
                pred = ad.predict(Xva, output_kind="auto")
                pred_q = None
                qrec = None
                if do_q:
                    from .adapters.quant import int8_copy, int8_twin
                    qa, _ = int8_twin(ad, Xtr, int(q.get("calibration_examples", 256)))
                    pred_q = qa.predict(Xva, output_kind="auto")
                    if not is_anom:
                        qrec, kept = qat_step(ad, qa, (Xtr, ytr), (Xes, ex_es.y) if Xes is not None else None,
                                              Xva, spec["config"], budget, q, task, n_classes, rul, primary, lower,
                                              fold_t0)
                        if qrec.get("ran"):
                            qrec["pred_ptq"] = pred_q
                            if kept is not None:
                                ad, qa = kept
                                pred_q = qrec["pred_qat"]
                pred_q4 = None
                if do_q and 4 in (q.get("research_bits") or []) and not is_anom:
                    qa4, _ = int8_copy(ad, Xtr, int(q.get("calibration_examples", 256)), weight_bits=4)
                    pred_q4 = qa4.predict(Xva, output_kind="auto")
                if is_anom:
                    Xcal = pipe.transform(cal_part)
                    cal_scores = ad.predict(Xcal)
                    thr = CAL.anomaly_threshold(cal_scores, float(cal_cfg.get("anomaly_far", 0.01)))["threshold"]
                    kw = dict(groups=ex_va.groups, times=ex_va.times, debounce=int(an.get("debounce", 1)),
                              tolerance=int(an.get("tolerance", 0)), step_seconds=cfg["data"].get("step_seconds"))
                    m = M.anomaly(ex_va.y, pred, thr, **kw)
                    mq = None
                    if pred_q is not None:
                        thr_q = CAL.anomaly_threshold(qa.predict(Xcal), float(cal_cfg.get("anomaly_far", 0.01)))["threshold"]
                        mq = M.anomaly(ex_va.y, pred_q, thr_q, **kw)
                else:
                    m = M.compute(task, ex_va.y, pred, n_classes, rul)
                    mq = M.compute(task, ex_va.y, pred_q, n_classes, rul) if pred_q is not None else None
                row = {"seed": seed, "fold": fi, "n_train": len(ex_tr), "n_valid": len(ex_va),
                       "n_early_stop": len(ex_es) if ex_es is not None else 0,
                       primary: _finite(M.value(m, primary)), "metrics": {k: v for k, v in m.items() if k != "confusion"},
                       "fit": info, "time": time.time() - t0}
                if mq is not None:
                    row["int8_" + primary] = M.value(mq, primary)
                if qrec is not None:               # round 18: PTQ and QAT INT8 on this validation fold, both measured
                    if qrec.get("ran"):
                        row["int8_ptq_" + primary] = M.value(M.compute(task, ex_va.y, qrec.pop("pred_ptq"), n_classes,
                                                                       rul), primary)
                        row["int8_qat_" + primary] = M.value(M.compute(task, ex_va.y, qrec.pop("pred_qat"), n_classes,
                                                                       rul), primary)
                    else:
                        row["int8_ptq_" + primary] = row.get("int8_" + primary)
                    row["qat"] = qrec
                if pred_q4 is not None:
                    row["int4_" + primary] = M.value(M.compute(task, ex_va.y, pred_q4, n_classes, rul), primary)
                if robust_sel and not is_anom:          # declared basis: mean of clean + field perturbations
                    rr = RB.run(ex_va, lambda e: ad.predict(pipe.transform(e), output_kind="auto"),
                                lambda p_: M.value(M.compute(task, ex_va.y, p_, n_classes, rul), primary),
                                RB.names_for(cfg), int(seed) + fi)
                    vals_ = [v for v in [row[primary], *rr.values()] if isinstance(v, (int, float)) and math.isfinite(v)]
                    if vals_:
                        row["robust_" + primary] = float(np.mean(vals_))
                        row["robust_worst"] = min(vals_) if not lower else max(vals_)
                mlog.write(json.dumps(row, default=float) + "\n")
                mlog.flush()
                fold_rows.append(row)
                oof["id"] += ex_va.ids.tolist()
                oof["y"] += np.asarray(ex_va.y).tolist()
                oof["pred"] += pred.tolist()
                if do_q:
                    oof["pred_int8"] += pred_q.tolist()
                oof["group"] += (ex_va.groups.tolist() if ex_va.groups is not None else [None] * len(ex_va))
                oof["time"] += (np.asarray(ex_va.times).tolist() if ex_va.times is not None else [None] * len(ex_va))
                oof["fold"] += [fi] * len(ex_va)
                oof["seed"] += [seed] * len(ex_va)
                if first:
                    ad.save(tdir / "checkpoint")
                    (tdir / "checkpoint" / "pipeline.json").write_text(json.dumps(pipe.state))
                # median pruning after the first fold (alternative single owner to ASHA)
                v = row[primary]
                if pr.get("first_fold") and first and v is not None:
                    med = float(np.median(pr["first_fold"]))
                    if (v > med) if lower else (v < med):
                        mlog.close()
                        return {"status": "PRUNED", "reason": f"fold 0 {primary} {v:.4g} worse than median {med:.4g}",
                                "first_fold": v, "rungs": rung_values, "cost": _cost(t0, cpu0, info)}
        mlog.close()
        vals = [r[primary] for r in fold_rows if r[primary] is not None]
        if not vals:
            return {"status": "FAILED", "reason": f"{primary} undefined on every fold", "rungs": rung_values}
        qvals = [r.get("int8_" + primary) for r in fold_rows if r.get("int8_" + primary) is not None]
        qat_sum = qat_summary(fold_rows, primary, q)
        q4 = [r["int4_" + primary] for r in fold_rows if r.get("int4_" + primary) is not None]
        rob = [r["robust_" + primary] for r in fold_rows if r.get("robust_" + primary) is not None]
        agg = {}
        for k in fold_rows[0]["metrics"]:
            xs = [r["metrics"][k] for r in fold_rows if isinstance(r["metrics"].get(k), (int, float))]
            if xs:
                agg[k] = {"mean": float(np.mean(xs)), "std": float(np.std(xs))}
        groups = oof["group"] if oof["group"] and oof["group"][0] is not None else None
        if is_anom:
            pg = {}
        else:
            pg = M.per_group(task, oof["y"], np.asarray(oof["pred"]), groups, primary, n_classes, rul)
        (tdir / "predictions_dev.json").write_text(json.dumps(oof, default=str))
        best_epochs = [r["fit"].get("best_epoch") for r in fold_rows if r["fit"].get("best_epoch")]
        p_float = float(np.mean(vals))
        p_int8 = float(np.mean(qvals)) if qvals else None
        use_int8 = p_int8 is not None and q.get("select_on") == "int8"
        sel = p_int8 if use_int8 else p_float
        sd = float(np.std(qvals if use_int8 else vals))
        basis = None
        if robust_sel and rob:
            sel, sd = float(np.mean(rob)), float(np.std(rob))
            basis = "robust: mean of clean + field perturbations (float)"
        return {"status": "COMPLETED", "primary": sel, "primary_std": sd, "primary_float": p_float,
                "primary_int8": p_int8, "primary_int4": float(np.mean(q4)) if q4 else None,
                "primary_robust": float(np.mean(rob)) if rob else None, "augmented": augmenting(cfg, spec["config"]),
                "perturbation_problems": rb_problems or None,
                "primary_int8_ptq": (qat_sum or {}).get("ptq"), "primary_int8_qat": (qat_sum or {}).get("qat"),
                "qat": qat_sum,
                "metric_basis": basis or (("int8 (simulated PTQ + QAT)" if (qat_sum or {}).get("folds_kept")
                                           else "int8 (simulated PTQ)") if use_int8 else "float"),
                "first_fold": fold_rows[0][primary], "metrics": agg, "per_group": pg,
                "worst_group": M.worst_group(pg, primary, lower) if pg else None, "folds": len(folds),
                "seeds": spec["seeds"], "n_examples": len(oof["id"]), "fit": info, "rungs": rung_values,
                # what an adapter changed on any fold (single-class fallback, early stopping off, dropped keywords)
                "fit_notes": sorted({str(n) for r in fold_rows for n in ((r.get("fit") or {}).get("notes") or [])})
                or None,
                "best_epoch": int(np.median(best_epochs)) if best_epochs else None,
                "front_end": fe, "cost": _cost(t0, cpu0, info), "curve": (fold_rows[0]["fit"] or {}).get("curve"),
                "sample_weight": weight_info,
                "probe": bool(spec.get("probe")), "teacher": teacher}
    except Pruned as e:
        return {"status": "PRUNED", "reason": str(e), "rungs": rung_values}
    except Exception as e:                       # noqa: BLE001 - every failure is recorded with its reason
        try:
            (tdir / "error.txt").write_text(traceback.format_exc())
        except OSError:                          # disk full / file cap: the reason below is still returned
            pass
        oom = isinstance(e, MemoryError) or "out of memory" in str(e).lower()
        kind = "OOM" if oom else type(e).__name__
        return {"status": "FAILED", "reason": f"{kind}: {e or type(e).__name__}"[:500], "rungs": rung_values}
    finally:
        if mlog is not None and not mlog.closed:
            mlog.close()


def _finite(v):
    """A fold's primary value, or None when it is not a finite number (NaN / inf never reach the ranking)."""
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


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
