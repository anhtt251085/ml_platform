# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Pareto fronts of a study (round 18): the INT8 metric against the deployment costs the profiler recorded for
every configuration (RAM, flash, latency), per target.

Rules:
  * the metric is maximized (minimized for error metrics), every cost minimized;
  * a point dominates another when it is at least as good on every axis and strictly better on one, so equal
    points (ties) never dominate each other and both stay on the front;
  * a point with a missing or non-finite value on an axis of a front is left out of that front (listed in
    `missing`), never assumed good or bad.

`study_points` reads a study: its leaderboard rows plus completed search trials whose configuration is not on the
leaderboard (a search trial ran on fewer seeds; its stage says so)."""

from __future__ import annotations

import math
import numbers

import numpy as np

AXES = ("ram_bytes", "flash_bytes", "latency_ms")


def _num(v):
    """A finite number, or None. NumPy scalars count (a profiler may report np.int64 bytes); booleans do not."""
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (numbers.Real, np.integer, np.floating)):
        return None
    return float(v) if math.isfinite(float(v)) else None


def dominates(a, b, senses) -> bool:
    """a dominates b; senses[i] = +1 maximize, -1 minimize; values must be numbers."""
    better = False
    for x, y, s in zip(a, b, senses):
        if (x - y) * s < 0:
            return False
        if (x - y) * s > 0:
            better = True
    return better


def front(points: list[dict], keys: list[str], maximize: tuple = ("metric",)) -> dict:
    """{"front": [indices on the front], "dominated": {index: index of a point dominating it},
    "missing": [indices with an unknown value on one of `keys`]}."""
    senses = [1 if k in maximize else -1 for k in keys]
    vals, missing = {}, []
    for i, p in enumerate(points):
        v = [_num(p.get(k)) for k in keys]
        if any(x is None for x in v):
            missing.append(i)
        else:
            vals[i] = v
    on, dom = [], {}
    for i, v in vals.items():
        by = next((j for j, w in vals.items() if j != i and dominates(w, v, senses)), None)
        if by is None:
            on.append(i)
        else:
            dom[i] = by
    return {"front": on, "dominated": dom, "missing": missing}


def _total(rep: dict, key: str):
    if key in ("ram_bytes", "flash_bytes") and rep.get(key.replace("_bytes", "_total_bytes")) is not None:
        return rep[key.replace("_bytes", "_total_bytes")]
    return rep.get(key)


def study_points(st) -> list[dict]:
    """One point per evaluated configuration: trial, candidate, stage, config, metric (INT8 when the trial has an
    INT8 twin, else float, with `basis`), float / PTQ / QAT values, feasibility and the costs per target."""
    from . import config as C
    rows = st.leaderboard()
    seen = {(r["candidate"], C.digest(r["config"])) for r in rows}
    out = []
    for r in rows:
        out.append(_point(r, r["stage"], r.get("pick", False), r.get("feasible", False)))
    from .study import SEARCH_STAGES
    for t in st.store.trials():
        if t["status"] != "COMPLETED" or t["stage"] not in SEARCH_STAGES or not t["resources"]:
            continue
        if (t["candidate"], C.digest(t["config"])) in seen:
            continue
        seen.add((t["candidate"], C.digest(t["config"])))
        res = t["result"] or {}
        ok, viol, _ = st.feasibility(t["resources"])
        r = {"trial": t["id"], "candidate": t["candidate"], "config": t["config"], "primary": res.get("primary"),
             "primary_float": res.get("primary_float"), "primary_int8": res.get("primary_int8"),
             "primary_int8_ptq": res.get("primary_int8_ptq"), "primary_int8_qat": res.get("primary_int8_qat"),
             "qat": res.get("qat"), "metric_basis": res.get("metric_basis", "float"), "resources": t["resources"],
             "violations": viol}
        out.append(_point(r, t["stage"], False, ok))
    return out


def _point(r: dict, stage: str, pick: bool, feasible: bool) -> dict:
    int8 = r.get("primary_int8")
    p = {"trial": r["trial"], "candidate": r["candidate"], "config": r.get("config"), "stage": stage,
         "metric": int8 if int8 is not None else r.get("primary"), "basis": "int8" if int8 is not None else
         str(r.get("metric_basis") or "float"), "float": r.get("primary_float"), "ptq": r.get("primary_int8_ptq"),
         "qat": r.get("primary_int8_qat"), "qat_kept": bool((r.get("qat") or {}).get("kept")),
         "feasible": bool(feasible), "violations": r.get("violations") or [], "pick": bool(pick), "costs": {}}
    for tg, rep in (r.get("resources") or {}).items():
        if not isinstance(rep, dict) or tg == "error":
            continue
        p["costs"][tg] = {k: _num(_total(rep, k)) for k in AXES}
        p["costs"][tg]["fits_board"] = rep.get("fits_board")
        if rep.get("status") in ("unsupported", "unknown"):
            p["costs"][tg]["status"] = rep.get("status")
            p["costs"][tg]["reason"] = rep.get("reason")
    return p


def fronts(points: list[dict], lower_better: bool) -> dict:
    """Per target: the front over every cost axis known for some point, and one front per axis (metric vs that
    cost). Returns {target: {"axes", "front", "fronts": {axis: [...]}, "dominated", "missing"}} (trial ids)."""
    targets = sorted({t for p in points for t in p["costs"]})
    maxi = () if lower_better else ("metric",)
    out = {}
    for tg in targets:
        flat = [{"metric": p["metric"], **{k: (p["costs"].get(tg) or {}).get(k) for k in AXES}} for p in points]
        axes = [k for k in AXES if any(_num(f[k]) is not None for f in flat)]
        full = front(flat, ["metric"] + axes, maxi) if axes else {"front": [], "dominated": {}, "missing":
                                                                  list(range(len(flat)))}
        ids = lambda xs: [points[i]["trial"] for i in xs]          # noqa: E731
        per = {}
        for k in AXES:
            f = front(flat, ["metric", k], maxi)
            per[k] = {"front": ids(f["front"]), "missing": ids(f["missing"])}
        out[tg] = {"axes": axes, "front": ids(full["front"]), "missing": ids(full["missing"]),
                   "dominated": {points[i]["trial"]: points[j]["trial"] for i, j in full["dominated"].items()},
                   "fronts": per}
    return out
