# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Round 20: the project pipeline's QAT decision is the AutoML engine's hold-out-aware rule (engine 0.20.0,
sai_automl.trial: qat_min_windows / qat_trigger / qat_keep / class_nll; docs/AUTOML_RESEARCH.md, rounds 19 / 20).

The decision data is the project's validation split: the hold-out the trainer early-stops on, never the test split
the job reports. With training.qat "auto" a size is fine-tuned when its PTQ INT8 loses more than
training.qat_min_drop (default 0.01) there, or when that split has fewer windows than it takes to see such a loss
(qat_min_windows: 299 for 1 point, the rule of three). The fine-tune is kept only when its INT8 scores better than
PTQ there, or equal with a lower cross-entropy of the true class (classification; a tie keeps PTQ for other tasks).
"always" fine-tunes every size and applies the same keep rule; "off" never fine-tunes.

Before round 20 the pipeline fine-tuned only when PTQ lost more than 0.01 on the validation split (whatever its
size) and kept the copy only when strictly better there; `old_rule` keeps that rule for the benchmark."""

from __future__ import annotations

import numpy as np

DEFAULT_MIN_DROP = 0.01


def engine_trial():
    """sai_automl.trial (installed, or this repository's automl/ directory: see automl_bridge.engine)."""
    from .automl_bridge import engine
    engine()
    from sai_automl import trial
    return trial


def score(task: str, y, out, value):
    """The decision score of one model on the hold-out: classification the exact fraction of windows right (the
    reported metric is rounded to 4 decimals, which could hide a one-window loss on a large hold-out); other tasks
    the job's own metric value (higher is better: R², AUC, or minus the reconstruction error)."""
    if task == "classification" and out is not None and len(y):
        return float((np.asarray(out).reshape(len(y), -1).argmax(1) == np.asarray(y)).mean())
    return None if value is None else float(value)


def hold_out_drop(task: str, f, p):
    """What INT8 loses against float on the hold-out (positive: worse), in metric units. Anomaly keeps the
    pipeline's scale: a tenth of the relative change (a 10 % worse reconstruction error or AUC is 0.01)."""
    if f is None or p is None:
        return None
    if task == "anomaly":
        return (p - f) / max(abs(f), 1e-9) * -0.1 if f else 0.0
    return f - p


def trigger(mode: str, task: str, f, p, n_hold: int, threshold: float = DEFAULT_MIN_DROP) -> dict:
    """Whether to fine-tune one size: a record {mode, threshold, hold_out_windows, min_windows, float, ptq, drop,
    run, reason}."""
    tr = engine_trial()
    d = hold_out_drop(task, f, p)
    run, why = tr.qat_trigger(mode, d, int(n_hold), float(threshold))
    why = why.replace("decision part", "hold-out")
    return {"mode": mode, "threshold": float(threshold), "hold_out_windows": int(n_hold),
            "min_windows": int(tr.qat_min_windows(float(threshold))), "float": f, "ptq": p,
            "drop": None if d is None else round(float(d), 6), "run": bool(run), "ran": False, "kept": False,
            "trigger": why, "reason": why}


def softmax(out):
    z = np.asarray(out, np.float64)
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def keep(task: str, p, q, y=None, out_ptq=None, out_qat=None, n_classes: int | None = None) -> dict:
    """Keep the fine-tuned size? {kept, qat, reason} plus, on a classification tie, nll_ptq / nll_qat (mean
    cross-entropy of the true class on the hold-out). Never keeps a copy that scores worse than PTQ there."""
    tr = engine_trial()
    rec = {"qat": q}
    tie = None
    if q is not None and p is not None and q == p and task == "classification" and out_ptq is not None \
            and out_qat is not None:
        k = n_classes or np.asarray(out_ptq).reshape(len(y), -1).shape[1]
        nq = tr.class_nll(softmax(np.asarray(out_qat).reshape(len(y), -1)), y, k)
        np_ = tr.class_nll(softmax(np.asarray(out_ptq).reshape(len(y), -1)), y, k)
        if nq is not None and np_ is not None:
            tie = nq < np_
            rec.update(nll_ptq=round(np_, 6), nll_qat=round(nq, 6))
    kept = bool(tr.qat_keep(q, p, False, tie))
    rec["kept"] = kept
    rec["reason"] = ("QAT INT8 better on the hold-out: kept" if kept and q != p else
                     "QAT INT8 as good on the hold-out, lower cross-entropy: kept" if kept else
                     "QAT INT8 undefined on the hold-out: PTQ kept" if q is None else
                     "QAT INT8 worse on the hold-out: PTQ kept" if q != p else
                     "QAT INT8 as good on the hold-out, no lower cross-entropy: PTQ kept")
    return rec


def old_rule(mode: str, task: str, f, p, q):
    """Before round 20 (benchmark only): (fine-tuned, kept). Fine-tune when the drop exceeds 0.01 on the hold-out,
    keep when QAT is strictly better there. q: the QAT score (ignored when it did not fine-tune)."""
    d = hold_out_drop(task, f, p)
    ran = mode == "always" or (mode == "auto" and (d or 0) > 0.01)
    return ran, bool(ran and (q or 0) > (p or 0))


def summary(rec: dict | None) -> str:
    """One log / UI line for a size's record."""
    if not rec:
        return ""
    if rec["mode"] == "off":
        return "QAT off"
    s = (f"QAT {rec['mode']}: hold-out {rec['hold_out_windows']} windows (needs {rec['min_windows']} to see a "
         f"{rec['threshold']:g} loss), PTQ {_f(rec.get('ptq'))} vs float {_f(rec.get('float'))}")
    if not rec.get("ran"):
        return s + f"; not fine-tuned: {rec['reason']}"
    s += f"; fine-tuned ({rec.get('trigger')}); QAT {_f(rec.get('qat'))}"
    if rec.get("nll_qat") is not None:
        s += f", cross-entropy QAT {rec['nll_qat']:.4f} vs PTQ {rec['nll_ptq']:.4f}"
    return s + f"; {rec['reason']}"


def _f(x):
    return "n/a" if x is None else f"{x:.4f}"
