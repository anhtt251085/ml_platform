# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Search on the data owner's site (roadmap L2).

The whole study (data loading, splits, trials, freeze, the sealed test) runs where the data lives; only a
*shareable report* leaves the site. share() builds it from a finished study by allow-list: study status, split
sizes and hashes, the leaderboard (candidates, configurations, development metrics, resources), the frozen
selection (hashes and recipe, not the model), sealed-test metrics, robustness, calibration constants and advisor
notes. It never contains rows, labels, example ids, column names, predictions, model weights or file paths.

A deployment profiler may run elsewhere: HTTPProfiler (sai_automl.profiler) sends only the candidate, its
configuration and the input shape (channels, window, outputs), never data."""

from __future__ import annotations

import json

LB_KEYS = ("rank", "trial", "candidate", "config", "stage", "primary", "primary_std", "worst_group", "feasible",
           "violations", "resources", "deploy", "metric_basis", "primary_float", "primary_int8", "primary_int4",
           "pareto", "pick", "teacher", "members", "seeds", "folds")
TEST_KEYS = ("candidate", "n", "primary", "metric_basis", "primary_float", "dev_primary", "generalization_gap",
             "worst_group", "bootstrap_by_group", "int8", "calibration", "intervals", "robustness")
MAN_KEYS = ("trial", "candidate", "config", "config_hash", "seeds", "primary_metric", "dev_primary", "dev_primary_std",
            "refit", "model_sha256", "threshold_policy", "metric_basis", "calibration", "deploy", "pick_rule",
            "objectives", "resources", "ensemble", "distilled_from", "dataset_sha256", "split_hash")


def _metrics_only(m: dict | None) -> dict | None:
    """Scalar metrics only (drops confusion matrices and per-group tables, which name groups)."""
    if not isinstance(m, dict):
        return None
    return {k: v for k, v in m.items() if isinstance(v, (int, float)) or v is None}


def share(study, include_test: bool = True) -> dict:
    d = study.dir
    sp = json.loads((d / "splits.json").read_text())
    st = study.status()
    rep = {"engine_report": 1, "study": study.cfg["study"], "task": study.cfg["task"], "primary_metric": study.primary,
           "state": st["state"], "trials": st["trials"], "stages": st["stages"], "notes": st["notes"],
           "skipped": [{"candidate": s["candidate"], "reason": (s["reason"] or "")[:200]} for s in st["skipped"]],
           "splits": {k: sp.get(k) for k in ("scheme", "test_scheme", "n_dev", "n_test", "hash")},
           "leaderboard": [{k: r.get(k) for k in LB_KEYS} for r in study.leaderboard()]}
    for r in rep["leaderboard"]:
        r["config"] = r["config"] if r["candidate"] != "ensemble" else {"members": [m["trial"] for m in r.get("members") or []]}
    man = d / "selection_manifest.json"
    if man.exists():
        m = json.loads(man.read_text())
        rep["selection"] = {k: m.get(k) for k in MAN_KEYS}
    t = d / "final_test_metrics.json"
    if include_test and t.exists():
        tm = json.loads(t.read_text())
        rep["test"] = {k: tm.get(k) for k in TEST_KEYS}
        rep["test"]["metrics"] = _metrics_only(tm.get("metrics"))
        if isinstance(rep["test"].get("int8"), dict):
            rep["test"]["int8"] = _metrics_only(rep["test"]["int8"])
    adv = d / "advisor.json"
    if adv.exists():
        a = json.loads(adv.read_text())
        rep["advisor"] = {k: a.get(k) for k in ("advisor", "accepted", "rejected", "notes")}
    return rep
