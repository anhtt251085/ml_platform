# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""What an AutoML study on a dataset would try, before it starts (round 17): per candidate family that would run,
its defaults-stage configuration, its pre-screen board fit (RAM / flash / latency of that configuration: SAI's plan
plus the C front end when SAI is available, else the front-end estimate only, flagged) and an expected accuracy
range from the benchmark priors (docs/BENCHMARK.json: the nearest benchmark datasets by channels, length, classes
and training samples). The range is a prior from other datasets, not a prediction for this one."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np

from . import config, sai_engine

BENCHMARK = config.ROOT / "docs" / "BENCHMARK.json"
# engine candidate -> benchmark method whose configuration the defaults stage tries (fixed-config section)
PRIOR_METHOD = {"minirocket": "minirocket", "cnn1d": "cnn1d"}
NEAREST = 5
_PRIORS: dict = {}


def _benchmark(path: Path = BENCHMARK) -> dict | None:
    """docs/BENCHMARK.json reduced to per-dataset meta-features and per-method mean accuracies (cached by mtime)."""
    try:
        st = path.stat()
    except OSError:
        return None
    key = (str(path), st.st_mtime_ns)
    if key in _PRIORS:
        return _PRIORS[key]
    try:
        raw = json.loads(path.read_text())
    except ValueError:
        return None
    ds: dict = {}
    for r in raw.get("runs") or []:
        d = ds.setdefault(r["dataset"], {"channels": r["shape"][0], "length": r["shape"][1], "classes": r["classes"],
                                         "acc": {}})
        d["acc"].setdefault(r["method"], []).append(float(r["accuracy"]))
    sources = dict(raw.get("sources") or {})
    if not sources and path.with_suffix(".md").exists():     # older results: the report's "Sources" list
        for ln in path.with_suffix(".md").read_text().splitlines():
            m = re.match(r"- (\S+): (.*)$", ln)
            if m:
                sources[m.group(1)] = m.group(2)
    for name, src in sources.items():
        m = re.search(r"TRAIN (\d+)", str(src))
        if name in ds and m:
            ds[name]["n"] = int(m.group(1))
    search: dict = {}
    for r in ((raw.get("search") or {}).get("runs") or []):
        search.setdefault(r["dataset"], {}).setdefault(r["family"], []).append(float(r["accuracy"]))
    out = {"datasets": ds, "search": search, "generated": (raw.get("stats") or {}).get("generated")}
    _PRIORS.clear()
    _PRIORS[key] = out
    return out


def _distance(a: dict, b: dict) -> float:
    """Distance in log2 meta-features (channels, length, classes, training samples where both know it)."""
    terms = [(math.log2(max(1, a[k])) - math.log2(max(1, b[k]))) ** 2
             for k in ("channels", "length", "classes", "n") if a.get(k) and b.get(k)]
    return math.sqrt(sum(terms) / max(1, len(terms)))


def prior(candidate: str, meta: dict, task: str, bench: dict | None = None) -> dict | None:
    """Expected test accuracy of the family's defaults-stage configuration: the range of its benchmark mean
    accuracy over the NEAREST benchmark datasets. None when the benchmark has no such method or the task is not
    classification."""
    if not task.endswith("classification") or task == "image_classification":
        return None
    bench = bench if bench is not None else _benchmark()
    method = PRIOR_METHOD.get(candidate)
    if not bench or not method:
        return None
    have = [(n, d) for n, d in bench["datasets"].items() if d["acc"].get(method)]
    if not have:
        return None
    near = sorted(have, key=lambda nd: (_distance(meta, nd[1]), nd[0]))[:NEAREST]
    accs = [float(np.mean(d["acc"][method])) for _, d in near]
    out = {"metric": "accuracy (test split)", "low": min(accs), "median": float(np.median(accs)), "high": max(accs),
           "method": method, "datasets": [n for n, _ in near],
           "note": f"prior: the benchmark's {method} accuracy on the {len(near)} most similar benchmark datasets "
                   "(channels, length, classes, training samples), not a prediction for this dataset"}
    srch = [float(np.mean(bench["search"][n][candidate])) for n, _ in near
            if candidate in bench["search"].get(n, {})]
    if srch:
        out["after_search"] = {"low": min(srch), "median": float(np.median(srch)), "high": max(srch),
                               "datasets": len(srch), "note": "the same prior after a small smoke search"}
    return out


def _board(cid: str, cfg: dict, ispec: dict, targets: list, sai: bool, workdir: Path) -> dict:
    """Pre-screen resources of one configuration per target: SAI's plan (+ front end) when SAI is available, else
    the C front end's estimate alone (flagged), else nothing known."""
    from . import automl_bridge
    from sai_automl.study import kernel_front_end
    fe = kernel_front_end(cid, cfg, ispec, 17) if cid in ("rocket", "minirocket") and ispec.get("window") else None
    spec = {**ispec, "front_end": fe} if fe else ispec
    if sai:
        try:
            return automl_bridge.SaiProfiler(workdir).evaluate(cid, cfg, spec, targets)
        except Exception as e:                    # noqa: BLE001 - a profiler failure is unknown resources
            return {t: {"status": "unknown", "reason": f"{type(e).__name__}: {e}"[:200]} for t in targets}
    out = {}
    for t in targets:
        if fe:
            try:
                fr = automl_bridge.add_frontend({}, fe, t)["frontend"]
            except Exception as e:                # noqa: BLE001
                out[t] = {"status": "unknown", "reason": f"{type(e).__name__}: {e}"[:200]}
                continue
            out[t] = {"status": "frontend_only", "ram_total_bytes": fr["ram_bytes"],
                      "flash_total_bytes": fr["flash_bytes"], "latency_ms": fr.get("latency_ms"),
                      "frontend": {k: fr.get(k) for k in ("kind", "ram_bytes", "raw_bytes", "work_bytes",
                                                          "flash_bytes", "ops", "latency_ms", "streaming")},
                      "fits_board": None if not fr["violations"] else False, "violations": fr["violations"],
                      "reason": "SAI compiler not available: the C front end's estimate only, the model head is "
                                "not costed (a lower bound)"}
        else:
            out[t] = {"status": "unknown", "reason": "SAI compiler not available on this server: no estimate"}
    return out


def _constraint_violations(rep: dict, constraints: dict) -> list:
    from sai_automl.study import total
    keymap = {"max_ram_bytes": "ram_bytes", "max_flash_bytes": "flash_bytes", "max_latency_ms": "latency_ms",
              "max_params": "params"}
    out = []
    for ck, lim in (constraints or {}).items():
        if ck not in keymap or not isinstance(lim, (int, float)) or not lim:
            continue
        v = total(rep, keymap[ck])
        if isinstance(v, (int, float)) and v > lim:
            out.append(f"{ck}: {v:g} > {lim:g}")
    return out


def preview(h: dict, task: str, targets: list, constraints: dict | None = None, models: list | None = None,
            deployable_only: bool = True, workdir: Path | None = None) -> dict:
    """The preview of a study on handle h (automl_bridge.handle_for) for task: candidate families in the defaults
    stage's order, each with its first configuration, board fit per target and accuracy prior."""
    from . import automl_bridge
    automl_bridge.engine()
    from sai_automl import config as C
    from sai_automl import registry
    from sai_automl.study import SEQUENCE_FIRST, SEQUENCE_TASKS, ring_fallbacks
    targets = [t for t in (targets or []) if t in sai_engine.MCU_TARGETS] or ["md6605"]
    sai = sai_engine.available()
    notes = []
    if task == "forecasting" or "X" not in h:
        return {"task": task, "families": [], "skipped": [], "sai": sai, "targets": targets,
                "notes": ["forecasting studies: the preview covers windowed datasets (the forecasters run as C code, "
                          "not a SAI network)"]}
    X = np.asarray(h["X"])
    kind = "image" if X.ndim == 4 else "sequence"
    N, Cn = int(X.shape[0]), int(X.shape[1])
    classes = len(h["classes"]) if "classes" in h else (len(np.unique(h["y"])) if task.endswith("classification") else 1)
    meta = {"n": N, "channels": Cn, "length": int(X.shape[-1]), "classes": int(classes)}
    ispec = {"kind": "sequence_windows" if kind == "sequence" else "image", "channels": Cn, "task": task,
             "features": [], "n_out": int(classes) if task.endswith("classification") else 1}
    if kind == "sequence":
        ispec.update(window=int(X.shape[2]), raw_window=int(X.shape[2]), decimate=1)
    else:
        ispec.update(height=int(X.shape[2]), width=int(X.shape[3]))
    auto = [c.id for c in registry.CANDIDATES if not c.foundation and not c.opt_in and c.origin != "config"]
    ids = auto if not models else [m for m in models if isinstance(m, str)]
    run, skipped = [], []
    for cid in ids:
        try:
            c = registry.get(cid)
        except KeyError as e:
            skipped.append({"candidate": cid, "reason": str(e).strip("'\"")})
            continue
        why = registry.compatible(c, task, kind, deployable_only, None, ispec)
        (skipped.append({"candidate": cid, "reason": why}) if why else run.append(c))
    if task in SEQUENCE_TASKS:
        run.sort(key=lambda c: c.id != SEQUENCE_FIRST[0])
    ctx = {"family": C.task_family(task)}
    bench = _benchmark()
    if bench is None:
        notes.append("no benchmark results on this server (docs/BENCHMARK.json): no accuracy priors")
    if not sai:
        notes.append("SAI compiler not available: board fit from the C front-end estimates only (flagged); model "
                     "heads and neural networks are not costed")
    wd = Path(workdir or (config.DATA_DIR / "automl_preview"))
    fams = []
    for i, c in enumerate(run):
        first = task in SEQUENCE_TASKS and c.id == SEQUENCE_FIRST[0]
        cfg = c.space.defaults(ctx, prefer=SEQUENCE_FIRST[1] if first else None)
        # the study's defaults stage: when the first configuration fails the pre-screen, smaller streaming rings of
        # it, largest first (Study.default_fallbacks)
        tries = [cfg] + (ring_fallbacks(cfg, c.space, Cn, int(X.shape[-1])) if first and kind == "sequence" else [])
        fallback_from = None
        for k, cfg_k in enumerate(tries):
            boards = _board(c.id, cfg_k, ispec, targets, sai, wd)
            for t, rep in boards.items():
                if isinstance(rep, dict):
                    rep["constraint_violations"] = _constraint_violations(rep, constraints or {})
                    ok = rep.get("fits_board")
                    rep["prescreen"] = ("fails" if (ok is False or rep["constraint_violations"]) else
                                        "passes" if ok and rep.get("status") != "frontend_only" else "unknown")
            if (boards.get(targets[0]) or {}).get("prescreen") != "fails" or k == len(tries) - 1:
                if k:
                    fallback_from = tries[0]
                cfg = cfg_k
                break
        fams.append({"candidate": c.id, "order": i + 1, "first": first, "config": cfg,
                     **({"fallback_from": fallback_from} if fallback_from else {}),
                     "boards": boards, "prior": prior(c.id, meta, task, bench) if bench else None})
    return {"task": task, "dataset": meta, "sai": sai, "targets": targets, "families": fams, "skipped": skipped,
            "notes": notes + ["accuracy ranges are priors from benchmark datasets (docs/BENCHMARK.md), not "
                              "predictions; the study measures the real score"]}
