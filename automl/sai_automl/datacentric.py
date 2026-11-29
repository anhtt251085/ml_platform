# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Data-centric loop (roadmap L4): which labels look wrong, and which unlabelled examples to label next.

label_issues: confident learning (Northcutt et al., 2021) on *out-of-fold* predictions, so a model never judges
a label it was trained on. Per class j, the threshold t_j is the mean predicted probability of j over the
examples labelled j; an example labelled i is suspicious when some other class j clears its threshold and is the
most probable such class. Ranked by self-confidence (probability of the given label, low first), averaged over
seeds. Regression: robust z-score of the out-of-fold residual (|z| > 3.5). Only development rows are used;
the sealed test set is never read.

rank_for_labelling: active learning by uncertainty of the frozen model on unlabelled data: classification by
margin (top-1 minus top-2 probability, small first), anomaly detection by distance to the alarm threshold,
regression by the conformal interval width when it varies (else by distance to the training median).

Every flag is a suggestion for a person (the platform's labelling tool), never an automatic relabel."""

from __future__ import annotations

import json
from collections import defaultdict

import numpy as np


def _row_of(eid: str):
    """Source row of an example id: 'w12' (stored windows) / 'r12' (table rows); None for long-format windows."""
    s = str(eid)
    return int(s[1:]) if s[:1] in ("w", "r") and s[1:].isdigit() else None


def _oof(study, trial: int | None):
    if trial is None:
        man = study.dir / "selection_manifest.json"
        if man.exists():
            trial = json.loads(man.read_text())["trial"]
        else:
            lb = study.leaderboard()
            if not lb:
                raise ValueError("no completed trial")
            trial = lb[0]["trial"]
    f = study.dir / "trials" / str(trial) / "predictions_dev.json"
    if not f.exists():
        raise ValueError(f"trial {trial} has no out-of-fold predictions")
    return trial, json.loads(f.read_text())


def label_issues(study, trial: int | None = None, limit: int = 100) -> dict:
    trial, o = _oof(study, trial)
    meta = json.loads((study.dir / "data" / "dev.npz.json").read_text())
    classes = meta["classes"]
    task = meta["task"]
    if task in ("anomaly_detection", "forecasting"):
        return {"trial": trial, "method": None, "issues": [], "note": f"label review is not defined for {task}"}
    acc: dict = defaultdict(list)
    info = {}
    for i, eid in enumerate(o["id"]):
        acc[eid].append(o["pred"][i])
        info[eid] = (o["y"][i], o["group"][i])
    ids = list(acc)
    P = np.asarray([np.mean(np.asarray(acc[e], np.float64), 0) for e in ids])
    y = np.asarray([info[e][0] for e in ids])
    out = []
    if classes:
        y = y.astype(np.int64)
        K = P.shape[1]
        t = np.array([P[y == j, j].mean() if (y == j).any() else 1.0 for j in range(K)])
        for n, e in enumerate(ids):
            above = [j for j in range(K) if P[n, j] >= t[j]]
            if not above:
                continue
            best = max(above, key=lambda j: P[n, j])
            if best != y[n]:
                out.append({"id": e, "row": _row_of(e), "group": info[e][1], "given": classes[y[n]],
                            "suggested": classes[best], "self_confidence": float(P[n, y[n]]),
                            "suggested_probability": float(P[n, best])})
        out.sort(key=lambda r: r["self_confidence"])
        method = "confident learning on out-of-fold probabilities (per-class thresholds)"
        stats = {"thresholds": dict(zip(classes, map(float, t)))}
    else:
        r = y.astype(np.float64) - P.reshape(len(P))
        med = np.median(r)
        mad = np.median(np.abs(r - med)) * 1.4826 + 1e-12
        z = (r - med) / mad
        for n in np.argsort(-np.abs(z)):
            if abs(z[n]) <= 3.5:
                break
            e = ids[n]
            out.append({"id": e, "row": _row_of(e), "group": info[e][1], "given": float(y[n]),
                        "predicted": float(P[n, 0] if P.ndim > 1 else P[n]), "robust_z": float(z[n])})
        method = "robust z-score of out-of-fold residuals (|z| > 3.5)"
        stats = {"residual_median": float(med), "residual_mad": float(mad)}
    return {"trial": trial, "method": method, "n_examples": len(ids), "n_flagged": len(out),
            "share_flagged": len(out) / max(1, len(ids)), "issues": out[:limit], **stats}


def rank_for_labelling(study, X=None, columns: dict | None = None, limit: int = 50) -> dict:
    """Uncertainty ranking of unlabelled examples under the frozen, refitted model."""
    res = study.predict(X=X, columns=columns, proba=True)
    task = study.cfg["task"]
    if "proba" in res:
        P = np.sort(np.asarray(res["proba"]), 1)
        u = 1 - (P[:, -1] - P[:, -2]) if P.shape[1] > 1 else 1 - P[:, -1]
        how = "margin (1 - (top-1 - top-2 probability))"
    elif "score" in res:
        s = np.asarray(res["score"], np.float64)
        u = -np.abs(np.log(np.maximum(s, 1e-12)) - np.log(max(res["threshold"], 1e-12)))
        how = "closeness of the anomaly score to the alarm threshold (log scale)"
    elif "value" in res:
        v = np.asarray(res["value"], np.float64)
        u = np.abs(v - np.median(v))
        how = "distance from the median prediction (interval width is constant under split conformal)"
    else:
        raise ValueError(f"no uncertainty for {task}")
    order = np.argsort(-u)[:limit]
    return {"method": how, "ranked": [{"index": int(i), "id": res["ids"][i], "row": _row_of(res["ids"][i]),
                                       "uncertainty": float(u[i])} for i in order]}
