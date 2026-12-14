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


def _num(v) -> float:
    try:
        f = float(v or 0)
    except (TypeError, ValueError):
        return 0.0
    return f if math.isfinite(f) and f > -1 else 0.0


def _vec(m: dict) -> list:
    return [math.log1p(_num(m.get(k))) for k in KEYS]


def _valid(e) -> bool:
    return (isinstance(e, dict) and isinstance(e.get("meta"), dict) and isinstance(e.get("configs"), list)
            and all(isinstance(c, dict) and isinstance(c.get("candidate"), str) and isinstance(c.get("config"), dict)
                    for c in e["configs"]))


def load(path: Path) -> list:
    """The portfolio's entries. Round 21: a missing, truncated or hand-edited file is an empty / partial portfolio
    (malformed entries are left out), never a crash of the study that reads it."""
    p = Path(path)
    try:
        data = json.loads(p.read_text())
    except (OSError, ValueError):
        return []
    return [e for e in data if _valid(e)] if isinstance(data, list) else []


def record(path: Path, study: str, meta: dict, top: list, primary: str, lower_better: bool):
    """Add (or replace) a study's entry. Read-modify-write under an exclusive file lock, written through a temporary
    file of its own: studies finishing at the same time never lose each other's entries or tear the file."""
    import os
    import uuid
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lockf = open(p.with_name(p.name + ".lock"), "a+")
    try:
        try:
            import fcntl
            fcntl.flock(lockf, fcntl.LOCK_EX)
        except ImportError:                       # no fcntl (Windows): single-writer hosts only
            pass
        entries = [e for e in load(p) if e.get("study") != study]
        entries.append({"study": study, "recorded": time.time(), "meta": meta, "primary": primary,
                        "lower_better": lower_better, "configs": top})
        tmp = p.with_name(f".{p.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp")
        try:
            tmp.write_text(json.dumps(entries[-500:], indent=1, default=float))
            os.replace(tmp, p)
        finally:
            tmp.unlink(missing_ok=True)
    finally:
        lockf.close()                             # releases the lock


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
            out.append({"candidate": c["candidate"], "config": c["config"], "source": e.get("study")})
            if len(out) >= k:
                return out
    return out
