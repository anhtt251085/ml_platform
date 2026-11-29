# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Warm start from past studies (roadmap X6): a portfolio of configurations that won before, tried first.

After a study completes, its meta-features (task, kind, examples, features / channels, window, classes, class
imbalance, missing share, groups) and its best configurations per candidate are appended to a portfolio file.
A new study with the same task finds the nearest past studies (standardized log meta-features) and evaluates
their winning configurations as a `warmstart` stage, right after the fixed defaults.

Privacy: only meta-features, candidate ids, configurations and scores are stored, never data, column names or
labels. A host serving several tenants keeps one portfolio per tenant (the path is configurable)."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

KEYS = ("n", "features", "channels", "window", "classes", "imbalance", "missing", "groups")


def meta_features(manifest: dict, input_spec: dict, cfg: dict) -> dict:
    sch = manifest.get("schema") or {}
    q = manifest.get("quality") or []
    miss = 0.0
    for x in q:
        if x["check"] == "missing_values":
            try:
                miss = max(miss, float(x["detail"].split(":")[1].split("%")[0]) / 100)
            except (IndexError, ValueError):
                pass
    imb = 1.0
    for x in q:
        if x["check"] == "class_imbalance":
            try:
                a, b = x["detail"].split()[-1].split(":")
                imb = float(a) / max(1.0, float(b))
            except ValueError:
                pass
    return {"task": cfg["task"], "kind": sch.get("kind"), "n": manifest.get("rows") or 0,
            "features": len(sch.get("features") or []), "channels": input_spec.get("channels") or 0,
            "window": input_spec.get("window") or 0, "classes": len(sch.get("classes") or []),
            "imbalance": imb, "missing": miss, "groups": manifest.get("entities") or 0}


def _vec(m: dict) -> list:
    return [math.log1p(float(m.get(k) or 0)) for k in KEYS]


def load(path: Path) -> list:
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else []


def record(path: Path, study: str, meta: dict, top: list, primary: str, lower_better: bool):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    entries = [e for e in load(p) if e.get("study") != study]
    entries.append({"study": study, "recorded": time.time(), "meta": meta, "primary": primary,
                    "lower_better": lower_better, "configs": top})
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(entries[-500:], indent=1, default=float))
    tmp.replace(p)


def suggest(path: Path, meta: dict, k: int, exclude_study: str | None = None) -> list:
    """Up to k (candidate, config, source) from the nearest past studies of the same task and kind."""
    pool = [e for e in load(path) if e["meta"].get("task") == meta["task"] and e["meta"].get("kind") == meta["kind"]
            and e.get("study") != exclude_study]
    if not pool:
        return []
    v = _vec(meta)
    dist = sorted(pool, key=lambda e: sum((a - b) ** 2 for a, b in zip(v, _vec(e["meta"]))))
    out, seen = [], set()
    for e in dist:
        for c in e["configs"]:
            key = (c["candidate"], json.dumps(c["config"], sort_keys=True))
            if key in seen:
                continue
            seen.add(key)
            out.append({"candidate": c["candidate"], "config": c["config"], "source": e["study"]})
            if len(out) >= k:
                return out
    return out
