# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Calibration runs: a fixed reference set of programs on one board, and what they say about the latency model.

A `calibration` job (Board Farm -> Calibrate) builds every reference program for the board's target, queues one
board run per (program, plan objective) on that board, waits for the lab agent (or the in-process emulated lab),
and fits per target:
  * cycles = a * MACs + b per plan objective (fast / min-ram / min-code), from the model programs;
  * cycles per counted operation per front-end kind (spectrogram, streaming integer MiniRocket), from the C front
    ends run on raw windows ahead of a small model.

Reference set: the tiny variants of built-in model types (benchmark corpus, `mlperf.corpus`), two MLPerf Tiny
graphs where the board has the memory for them, and the two C front ends. Random weights: resources and time do
not depend on trained weights, and every board run is still checked bit-exactly against the host build.

Evidence discipline (docs/LAB_SETUP.md): the evidence of a point comes from the `boards` row of the board that ran
it (`boards.evidence_of`), never from the agent's result. A physical board at the reference clock gives
`measured`; QEMU gives `emulated_instructions` / `emulated_icount` and never becomes `measured`. Physical runs
also feed the platform's latency model through `boards.complete` (the `calibration`, `frontend_calibration` and
`measurements` tables), so plan latencies switch from `heuristic` to `calibrated` as soon as a real board reports.
Fits never mix evidence kinds; the report (`report`) sets emulated counts, fits and physical measurements side by
side with their errors.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

import numpy as np

from . import archspec, boards, db, features, sai_engine

# ---- reference set -------------------------------------------------------------------------------------------------
# Model programs: (id, source, targets). MLPerf graphs only where their weights / activations fit the board.
REFERENCE_MODELS = [
    {"id": "tpl-gas-sense", "template": "gas-sense"},
    {"id": "tpl-battery-soh", "template": "battery-soh"},
    {"id": "tpl-dcdc-fault", "template": "dcdc-fault"},
    {"id": "tpl-bearing-fault", "template": "bearing-fault"},
    {"id": "tpl-thermal-presence", "template": "thermal-presence"},
    {"id": "mlperf-ad-fcae", "mlperf": "mlperf-ad-fcae", "targets": ["cortex-m7"]},
    {"id": "mlperf-kws-dscnn", "mlperf": "mlperf-kws-dscnn", "targets": ["cortex-m7"]},
]
# C front ends ahead of a small model: (id, front-end type)
REFERENCE_FRONTENDS = [
    {"id": "fe-spectrogram", "frontend": "logband_stft"},
    {"id": "fe-minirocket-stream", "frontend": "minirocket"},
]
N_VECTORS = 4
MEASURED = "measured"
EMULATED = ("emulated_instructions", "emulated_icount")


def reference_set(target: str, only: list[str] | None = None) -> list[dict]:
    out = [e for e in REFERENCE_MODELS + REFERENCE_FRONTENDS if target in e.get("targets", sai_engine.MCU_TARGETS)]
    if only:
        unknown = set(only) - {e["id"] for e in REFERENCE_MODELS + REFERENCE_FRONTENDS}
        if unknown:
            raise ValueError(f"unknown reference program(s): {sorted(unknown)}")
        other = set(only) - {e["id"] for e in out}
        if other:
            raise ValueError(f"not in the reference set of {target} (does not fit the board): {sorted(other)}")
        out = [e for e in out if e["id"] in only]
    return out


def _spec(entry: dict) -> dict:
    if entry.get("mlperf"):
        from . import mlperf
        return next(e["spec"] for e in mlperf.corpus([]) if e["id"] == entry["mlperf"])
    from . import regression, store
    t = next((t for t in store.templates() if t["id"] == entry["template"]), None)
    if not t:
        raise ValueError(f"model type {entry['template']} is not in the catalog")
    return regression._spec(t)


def _export(spec: dict, path: Path, seed: int = 0) -> tuple[dict, np.ndarray]:
    """Random-weight INT8 export of a spec and N_VECTORS quantized input vectors."""
    import torch
    from . import qexport
    torch.manual_seed(seed)
    net = archspec.SpecNet(spec).eval()
    net.fold_bn()
    i = spec["input"]
    calib = np.random.default_rng(seed).normal(size=(32, i["channels"], i["height"], i["width"])).astype(np.float32)
    q = qexport.export_qdq(net, calib, path)
    return q, qexport.quantize_input(calib[:N_VECTORS], q["input"])


def _expected(model: Path, xq: np.ndarray, work: Path) -> np.ndarray:
    from . import exact_eval
    try:
        return exact_eval.run_exact(model, work, xq)
    finally:
        shutil.rmtree(work, ignore_errors=True)


def _compile(model: Path, target: str, objective: str, out: Path) -> str | None:
    sai_engine.compile_build(model, target, objective, out)
    return (json.loads((out / "manifest.json").read_text()) if (out / "manifest.json").exists() else {}).get(
        "plan_digest")


def prepare_model(entry: dict, target: str, objectives: list[str], d: Path) -> list[dict]:
    """One model program per objective: build dir, vectors (hil_vectors.npz) and the expected outputs."""
    d.mkdir(parents=True, exist_ok=True)
    spec = _spec(entry)
    _, xq = _export(spec, d / "model.onnx")
    expected = _expected(d / "model.onnx", xq, d / "exact")
    macs = int(archspec.summary(spec)["macs"])
    items = []
    for obj in objectives:
        rd = d / obj
        rd.mkdir(parents=True, exist_ok=True)
        digest = _compile(d / "model.onnx", target, obj, rd / "build")
        np.savez(rd / "hil_vectors.npz", x=xq, expected=expected)
        items.append({"item": entry["id"], "scope": "model", "key": obj, "objective": obj, "macs": macs, "ops": None,
                      "plan_digest": digest, "build_dir": str(rd / "build"), "vectors_dir": str(rd),
                      "model_path": str(d / "model.onnx"), "expected": expected, "frontend": None})
    return items


def _signal(n: int, C: int, T: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 2, n)
    t = np.arange(T)
    X = rng.normal(0, 1, (n, C, T)) + (y[:, None, None] * 2 - 1) * np.sin(t / (3 + 2 * y[:, None, None]))
    return X.astype(np.float32)


def frontend_config(kind: str) -> tuple[dict, np.ndarray]:
    """The reference front end of a type and its raw windows (sensor units): a streaming int16 log-band
    spectrogram, or a streaming integer MiniRocket (fitted on the synthetic windows, a quarter of its units)."""
    if kind == "logband_stft":
        X = _signal(16, 2, 256)
        return {"type": "logband_stft", "raw_length": 256, "n_fft": 32, "bands": 8, "channels": 2, "input": "int16",
                "input_scale": features.choose_input_scale(X)}, X
    if kind == "minirocket":
        from .automl_bridge import engine
        engine()
        from sai_automl.adapters.rocket import minirocket_fit, prune_minirocket
        X = _signal(16, 2, 128)
        mu, sd = X.mean((0, 2)), X.std((0, 2))
        Xn = (X - mu[None, :, None]) / sd[None, :, None]
        mr = minirocket_fit(Xn, 420, 0, "int", "unit", 0, 1)
        mr = prune_minirocket(mr, np.unique(np.linspace(0, mr["n_features"] - 1, 105).astype(int)))
        fe = {"type": "minirocket", "raw_length": 128, "channels": 2, "input": "int16",
              "input_scale": features.choose_input_scale(X), "norm": {"mean": mu.tolist(), "std": sd.tolist()},
              "params": mr}
        F = features.apply(fe, X)[:, 0, 0]
        fe["params"] = {**mr, "standardize": {"mean": F.mean(0).tolist(), "scale": (F.std(0) + 1e-6).tolist()}}
        return fe, X
    raise ValueError(f"no reference front end of type {kind}")


def prepare_frontend(entry: dict, target: str, d: Path) -> list[dict]:
    """Raw windows -> the package's C front end -> a small model (fast plan), with the example firmware files the
    front-end harness compiles (main_example.c, sai_app.h, sai_frontend_config.h)."""
    from . import qexport
    from .firmware import _app_header, _app_qab, _example_main
    d.mkdir(parents=True, exist_ok=True)
    fe, X = frontend_config(entry["frontend"])
    F = features.apply(fe, X)
    if fe["type"] == "logband_stft":                    # [N, C, bands, frames]: per-channel normalisation
        mean, std = F.mean((0, 2, 3)), F.std((0, 2, 3)) + 1e-6
        spec = archspec.normalize({"input": {"channels": F.shape[1], "height": F.shape[2], "width": F.shape[3]},
                                   "layers": [{"op": "conv", "out": 8, "k": 3}, {"op": "gap"}], "outputs": 3})
        Fn = (F - mean[None, :, None, None]) / std[None, :, None, None]
        labels = ["a", "b", "c"]
    else:                                               # [N, 1, 1, features]
        mean, std = np.array([F.mean()]), np.array([F.std() + 1e-6])
        spec = archspec.normalize({"input": {"channels": 1, "height": 1, "width": F.shape[-1]}, "layers": [],
                                   "outputs": 2})
        Fn = (F - mean[0]) / std[0]
        labels = ["a", "b"]
    import torch
    torch.manual_seed(0)
    net = archspec.SpecNet(spec).eval()
    net.fold_bn()
    q = qexport.export_qdq(net, Fn.astype(np.float32), d / "model.onnx")
    pre = {"mean": [float(v) for v in mean], "std": [float(v) for v in std], "input": q["input"],
           "output": q["output"], "labels": labels, "task": "classification", "frontend": fe}
    tpl = {"name": entry["id"], "labels": labels}
    (d / "main_example.c").write_text(_example_main(pre, tpl))
    (d / "sai_app.h").write_text(_app_header(pre, tpl))
    (d / "sai_frontend_config.h").write_text(features.config_header(fe))
    a, b = _app_qab(pre)
    a_, b_ = (a[None, :, None, None], b[None, :, None, None]) if fe["type"] == "logband_stft" else (a[0], b[0])
    qq = np.clip(F[:N_VECTORS] * a_ + b_, -128, 127)
    xq = np.where(qq >= 0, np.trunc(qq + np.float32(.5)), np.trunc(qq - np.float32(.5))).astype(np.int8)
    expected = _expected(d / "model.onnx", xq, d / "exact")
    raw = features.quantize_input(fe, X[:N_VECTORS])
    stream = bool(fe["type"] == "logband_stft") or features.is_stream_minirocket(fe)
    np.savez(d / "hil_fe_vectors.npz", raw=raw, x=xq, expected=expected, int16=True, stream=stream)
    np.savez(d / "hil_vectors.npz", x=xq, expected=expected)
    digest = _compile(d / "model.onnx", target, "fast", d / "build")
    res = features.resources(fe, int(fe["channels"]))
    return [{"item": entry["id"], "scope": "frontend", "key": res["kind"], "objective": "fast",
             "macs": int(archspec.summary(spec)["macs"]), "ops": int(res["ops"]), "plan_digest": digest,
             "build_dir": str(d / "build"), "vectors_dir": str(d), "model_path": str(d / "model.onnx"),
             "expected": expected, "frontend": {"kind": res["kind"], "ops": int(res["ops"])}}]


# ---- fitting ---------------------------------------------------------------------------------------------------
_MAX_POINT = 1e15                   # cycles / MACs beyond this are a broken measurement, not a board


def _clean(points) -> np.ndarray:
    """The usable (x, y) points: finite, x >= 0, 0 < y <= _MAX_POINT (a board run that reports NaN, infinity,
    negative or absurd counts never turns a calibration into NaN). ValueError when none is left."""
    try:
        m = np.asarray(points, float).reshape(-1, 2)
    except (TypeError, ValueError):
        raise ValueError("calibration points must be pairs of numbers") from None
    ok = np.isfinite(m).all(1) & (m[:, 0] >= 0) & (m[:, 0] <= _MAX_POINT) & (m[:, 1] > 0) & (m[:, 1] <= _MAX_POINT)
    m = m[ok]
    if not len(m):
        raise ValueError("no points to fit")
    return m


def fit_line(points: list[tuple[float, float]]) -> dict:
    """cycles = slope * x + overhead by least squares (x = MACs). A negative overhead (noise on few points) refits
    through the origin; one point or one distinct x gives the ratio. residual: median |relative error| of the fit."""
    m = _clean(points)
    x, y = m[:, 0], m[:, 1]
    if len(m) >= 2 and np.ptp(x) > 0:
        a, b = np.polyfit(x, y, 1)
        if b < 0 or a <= 0:
            a, b = float((x * y).sum() / max((x * x).sum(), 1e-12)), 0.0
    else:
        a, b = float(y.mean() / max(x.mean(), 1.0)), 0.0
    pred = a * x + b
    resid = float(np.median(np.abs(pred - y) / np.maximum(np.abs(y), 1.0)))
    return {"slope": float(a), "overhead": float(b), "samples": int(len(m)), "residual": round(resid, 6)}


def fit_ratio(points: list[tuple[float, float]]) -> dict:
    """counted / ops (front ends): the median ratio; residual as fit_line."""
    m = _clean(points)
    r = m[:, 1] / np.maximum(m[:, 0], 1.0)
    k = float(np.median(r))
    resid = float(np.median(np.abs(k * m[:, 0] - m[:, 1]) / np.maximum(np.abs(m[:, 1]), 1.0)))
    return {"slope": k, "overhead": 0.0, "samples": int(len(m)), "residual": round(resid, 6)}


def fit_points(points: list[dict]) -> list[dict]:
    """Fits per (target, scope, key, evidence): model points -> cycles per MAC (+ overhead) per objective, front-end
    points -> cycles per op per kind. Evidence kinds are never mixed; points without evidence are ignored."""
    groups: dict[tuple, list] = {}
    for p in points:
        if not p.get("evidence") or not p.get("counted"):
            continue
        x = p["macs"] if p["scope"] == "model" else p["ops"]
        if not x:
            continue
        groups.setdefault((p["target"], p["scope"], p["key"], p["evidence"]), []).append((x, p["counted"]))
    out = []
    for (target, scope, key, ev), pts in sorted(groups.items()):
        try:
            f = fit_line(pts) if scope == "model" else fit_ratio(pts)
        except ValueError:                 # every point of the group was a broken measurement
            continue
        out.append({"target": target, "scope": scope, "key": key, "evidence": ev, **f})
    return out


# ---- the job ---------------------------------------------------------------------------------------------------
def _board(board_id: str) -> dict | None:
    return next((b for b in boards.list_boards() if b["id"] == board_id), None)


def check_board(board_id: str) -> dict:
    b = _board(board_id)
    if not b:
        raise KeyError("unknown board")
    if b["kind"] not in ("physical", "emulated"):
        raise ValueError(f"board {board_id} is {b['kind']}: calibration needs a physical or an emulated board "
                         "(simulated cycles are the planning model itself)")
    return b


def _request(it: dict, target: str) -> dict:
    lat = sai_engine.latency(target, it["objective"], it["macs"], boards.calibration(), None)
    return {"calibration": True, "item": it["item"], "objective": it["objective"], "macs": it["macs"],
            "plan_digest": it["plan_digest"], "build_dir": it["build_dir"], "vectors_dir": it["vectors_dir"],
            "model_path": it["model_path"], "expected_outputs": it["expected"].tolist(),
            "frontend": bool(it["frontend"]), "frontend_estimate": it["frontend"],
            "estimated_cycles": lat["cycles"], "estimated_ms": lat["ms"], "estimate_evidence": lat["evidence"],
            "allowed_kinds": ["physical", "emulated"]}


def run(ctx, p: dict):
    try:
        _run(ctx, p)
    finally:                    # builds and vectors are reproducible; keep only the points, fits and the result
        shutil.rmtree(ctx.dir / "ref", ignore_errors=True)


def _run(ctx, p: dict):
    board_id = p["board_id"]
    b = check_board(board_id)
    target = b["target"]
    objectives = [o for o in (p.get("objectives") or sai_engine.OBJECTIVES) if o in sai_engine.OBJECTIVES]
    if not objectives:
        raise ValueError(f"objectives must be among {sai_engine.OBJECTIVES}")
    entries = reference_set(target, p.get("models"))
    if not sai_engine.available():
        raise RuntimeError("the SAI compiler is not available on this worker: reference programs cannot be built")
    with db.conn() as c:
        org = (c.execute("SELECT org_id FROM jobs WHERE id=?", (ctx.id,)).fetchone() or [None])[0]
    ctx.log(f"calibration of {board_id} ({b['kind']}, {target}): {len(entries)} reference program(s) x "
            f"objectives {', '.join(objectives)}")

    ctx.stage("prepare")
    items, skipped = [], []
    for n, e in enumerate(entries):
        if ctx.cancelled():
            raise InterruptedError("cancelled")
        d = ctx.dir / "ref" / e["id"]
        try:
            got = prepare_frontend(e, target, d) if e.get("frontend") else prepare_model(e, target, objectives, d)
            items += got
            ctx.log(f"{e['id']}: built {len(got)} program(s)"
                    + (f", {got[0]['macs']:,} MACs" if got else "")
                    + (f", front end {got[0]['frontend']['kind']} {got[0]['ops']:,} ops" if got and got[0]["frontend"] else ""))
        except InterruptedError:                      # a cancel (sai_engine.Cancelled) ends the job, never a skip
            raise
        except Exception as ex:                       # noqa: BLE001 - one reference program must not stop the run
            skipped.append({"item": e["id"], "error": f"{type(ex).__name__}: {str(ex)[-300:]}"})
            ctx.log(f"{e['id']}: skipped ({skipped[-1]['error']})")
        ctx.progress_within("prepare", (n + 1) / max(len(entries), 1))
    if not items:
        raise RuntimeError("no reference program could be built for " + target)
    ctx.stage("prepare", "done")

    ctx.stage("run")
    runs = []
    for it in items:
        r = boards.request_run(ctx.id, target, board_id, _request(it, target), org)
        runs.append((r["id"], it))
    ctx.log(f"queued {len(runs)} run(s) on {board_id}")
    states = _wait(ctx, [rid for rid, _ in runs], board_id, float(p.get("timeout_s") or 3 * 3600))
    ctx.stage("run", "done")

    ctx.stage("fit")
    kind = boards.board_kind(_board_row(board_id))           # evidence from the boards row, never the result
    points, failures = [], []
    for rid, it in runs:
        run_ = boards.get_run(rid)
        res = run_.get("result") or {}
        if run_["status"] != "succeeded":
            failures.append({"run": rid, "item": it["item"], "key": it["key"],
                             "error": res.get("error") or ("outputs differ from the host build"
                                                           if res.get("outputs_match") is False else run_["status"])})
            continue
        ev = boards.evidence_of(kind, target, res)
        if ev is None:
            failures.append({"run": rid, "item": it["item"], "key": it["key"], "error": "no evidence (simulated board)"})
            continue
        base = {"job_id": ctx.id, "run_id": rid, "board_id": board_id, "target": target, "evidence": ev,
                "plan_digest": it["plan_digest"]}
        if res.get("cycles"):
            points.append({**base, "item": it["item"] if it["scope"] == "model" else f"{it['item']}:model",
                           "scope": "model", "key": it["objective"], "macs": it["macs"], "ops": None,
                           "counted": int(res["cycles"])})
        if it["scope"] == "frontend" and res.get("frontend_cycles"):
            points.append({**base, "item": it["item"], "scope": "frontend", "key": it["key"], "macs": None,
                           "ops": it["ops"], "counted": int(res["frontend_cycles"])})
    fits = fit_points(points)
    record(ctx.id, board_id, points, fits)
    for f in fits:
        unit = "cycles/MAC" if f["scope"] == "model" else "cycles/op"
        ctx.log(f"fit {f['target']}:{f['key']} ({f['evidence']}, {f['samples']} pt): {f['slope']:.4f} {unit}"
                + (f" + {f['overhead']:.0f}" if f["overhead"] else "") + f", residual {f['residual']:.1%}")
    for fl in failures:
        ctx.log(f"no point from {fl['item']} ({fl['key']}): {fl['error']}")
    if kind == "physical":
        ctx.log("physical board: measured points also calibrate the platform's latency estimates")
    else:
        ctx.log(f"{kind} board: counts are labelled {', '.join(sorted({p['evidence'] for p in points})) or '-'}; "
                "they never become `measured` and never replace the latency heuristic")
    ctx.stage("fit", "done")
    ctx.result({"board_id": board_id, "board_kind": kind, "target": target, "objectives": objectives,
                "points": points, "fits": fits, "failures": failures, "skipped": skipped, "runs": [rid for rid, _ in runs],
                "states": states, "report": report(target)})


def _board_row(board_id: str) -> dict | None:
    with db.conn() as c:
        return db.row(c.execute("SELECT * FROM boards WHERE id=?", (board_id,)).fetchone())


def _wait(ctx, rids: list[str], board_id: str, timeout_s: float) -> dict:
    """Wait for the board runs; cancellation, a quarantined board or the timeout fail the runs still queued."""
    t0, seen, last = time.time(), set(), 0.0
    while True:
        rs = [boards.get_run(r) for r in rids]
        for r in rs:
            if r["status"] in ("succeeded", "failed") and r["id"] not in seen:
                seen.add(r["id"])
                res = r.get("result") or {}
                ctx.log(f"run {r['id']} ({r['request'].get('item')}, {r['request'].get('objective')}): {r['status']}"
                        + (f", {res.get('cycles'):,} counted" if res.get("cycles") else "")
                        + (f", front end {res.get('frontend_cycles'):,}" if res.get("frontend_cycles") else "")
                        + (f" - {res['error'][:200]}" if res.get("error") else ""))
        ctx.progress_within("run", len(seen) / max(len(rids), 1))
        if len(seen) == len(rids):
            break
        stop = None
        if ctx.cancelled():
            stop = "calibration job cancelled"
        elif time.time() - t0 > timeout_s:
            stop = f"calibration job timed out after {int(timeout_s)} s"
        elif (_board(board_id) or {}).get("status") == "quarantined":
            stop = f"board {board_id} was quarantined"
        if stop:
            with db.conn() as c:
                for r in rs:
                    if r["status"] == "queued":
                        c.execute("UPDATE hil_runs SET status='failed', result=?, updated=? WHERE id=? AND"
                                  " status='queued'", (db.j({"ok": False, "error": stop}), db.now(), r["id"]))
            ctx.log(stop + ": runs still queued were failed")
            if stop.endswith("cancelled"):
                raise InterruptedError("cancelled")
            break
        if time.time() - last > 60:
            ctx.log(f"waiting for {board_id}: {len(seen)}/{len(rids)} run(s) finished")
            last = time.time()
        time.sleep(1.0)
    return {r: boards.get_run(r)["status"] for r in rids}


def record(job_id: str, board_id: str, points: list[dict], fits: list[dict]):
    now = db.now()
    with db.conn() as c:
        for p in points:
            c.execute("INSERT INTO calibration_points VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                      (job_id, p["run_id"], board_id, p["target"], p["item"], p["scope"], p["key"], p["macs"], p["ops"],
                       p["counted"], p["evidence"], p.get("plan_digest"), now))
        for f in fits:
            c.execute("INSERT INTO calibration_fits VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                      (job_id, board_id, f["target"], f["scope"], f["key"], f["slope"], f["overhead"], f["samples"],
                       f["evidence"], f["residual"], now))


# ---- planning numbers and the report -----------------------------------------------------------------------------
def frontend_cycles_per_op(target: str, kind: str) -> tuple[float, str]:
    """Cycles per counted front-end operation the latency estimate uses, and its evidence text: board runs of this
    kind on this target (measured wins over emulated instruction counts), else the planning heuristic."""
    cal = boards.frontend_calibration().get(f"{target}:{kind}")
    if cal:
        return cal["cycles_per_op"], (f"calibrated: {cal['runs']} board run(s), "
                                      + ("measured cycles" if cal["evidence"] == "measured"
                                         else "emulated instruction counts (lower bound)"))
    if kind == "minirocket_stream":
        return 1.0, ("fitted instruction count x 1 cycle per instruction: a lower bound (no board run of this front "
                     "end yet)")
    return (sai_engine.CYCLES_PER_MAC.get((target, "fast"), 3.0),
            "operation count x cycles/MAC heuristic (no board run of this front end yet)")


def _rel(a, b):
    return None if a is None or not b else round(a / b - 1.0, 4)


def report(target: str | None = None) -> dict:
    """Per target and reference program: the emulated count, the fitted estimate (measured fit when a physical
    board reported, else the emulated fit), the platform's current planning estimate and, when present, the
    physical measurement, with the errors against the measurement (or, before any, the fit against emulation)."""
    with db.conn() as c:
        pts = [db.row(r) for r in c.execute("SELECT * FROM calibration_points ORDER BY created")]
        fit_rows = [db.row(r) for r in c.execute("SELECT * FROM calibration_fits ORDER BY created")]
    if target:
        pts = [p for p in pts if p["target"] == target]
        fit_rows = [f for f in fit_rows if f["target"] == target]
    fits: dict[tuple, dict] = {}
    for f in fit_rows:                                 # the latest fit per (target, scope, key, evidence)
        fits[(f["target"], f["scope"], f["key"], f["evidence"])] = f
    cal = boards.calibration()
    rows: dict[tuple, dict] = {}
    for p in pts:
        k = (p["target"], p["item"], p["scope"], p["key"])
        r = rows.setdefault(k, {"target": p["target"], "item": p["item"], "scope": p["scope"], "key": p["key"],
                                "x": p["macs"] if p["scope"] == "model" else p["ops"], "emulated": None,
                                "_measured": [], "boards": set()})
        if p["evidence"] in EMULATED:                  # the latest emulated count
            r["emulated"] = {"count": p["counted"], "evidence": p["evidence"], "board": p["board_id"],
                             "job": p["job_id"]}
        elif p["evidence"] == MEASURED:
            r["_measured"].append(p["counted"])
            r["boards"].add(p["board_id"])
    out = []
    for (tgt, item, scope, key), r in sorted(rows.items()):
        x = r["x"] or 0
        meas = {"cycles": float(np.median(r["_measured"])), "runs": len(r["_measured"]),
                "boards": sorted(r["boards"])} if r["_measured"] else None
        f = fits.get((tgt, scope, key, MEASURED)) or next(
            (fits[(tgt, scope, key, e)] for e in EMULATED if (tgt, scope, key, e) in fits), None)
        fit = None if not f else {"cycles": round(f["slope"] * x + f["overhead"]), "evidence": f["evidence"],
                                  "slope": f["slope"], "samples": f["samples"], "board": f["board_id"]}
        if scope == "model":
            lat = sai_engine.latency(tgt, key, x, cal, None)
            planning = {"cycles": lat["cycles"], "evidence": lat["evidence"], "basis": lat["basis"]}
        else:
            cpo, basis = frontend_cycles_per_op(tgt, key)
            planning = {"cycles": round(cpo * x), "evidence": "calibrated" if basis.startswith("calibrated")
                        else "heuristic", "basis": basis}
        emu = (r["emulated"] or {}).get("count")
        m = meas and meas["cycles"]
        out.append({"target": tgt, "item": item, "scope": scope, "key": key,
                    ("macs" if scope == "model" else "ops"): x, "emulated": r["emulated"], "fit": fit,
                    "planning": planning, "measured": meas,
                    "error": {"emulated_vs_measured": _rel(emu, m), "fit_vs_measured": _rel(fit and fit["cycles"], m),
                              "planning_vs_measured": _rel(planning["cycles"], m),
                              "fit_vs_emulated": None if m else _rel(fit and fit["cycles"], emu)}})
    summary = []
    for (tgt, scope, key) in sorted({(f[0], f[1], f[2]) for f in fits}):
        em = next((fits[(tgt, scope, key, e)] for e in EMULATED if (tgt, scope, key, e) in fits), None)
        me = fits.get((tgt, scope, key, MEASURED))
        if scope == "model":
            c_ = cal.get(f"{tgt}:{key}")
            heur, basis = ((c_["cycles_per_mac"], f"calibrated: fit of {c_['samples']} board measurements")
                           if c_ and c_.get("samples", 0) >= 2 else
                           (sai_engine.CYCLES_PER_MAC.get((tgt, key)), "planning heuristic"))
        else:
            heur, basis = frontend_cycles_per_op(tgt, key)
        summary.append({"target": tgt, "scope": scope, "key": key, "unit": "cycles/MAC" if scope == "model" else
                        "cycles/op", "emulated": em and {"slope": em["slope"], "overhead": em["overhead"],
                                                         "samples": em["samples"], "evidence": em["evidence"]},
                        "measured": me and {"slope": me["slope"], "overhead": me["overhead"], "samples": me["samples"]},
                        "planning": heur, "planning_basis": basis, "emulation_off_by": _rel(em and em["slope"], me and me["slope"])})
    physical = [b["id"] for b in boards.list_boards() if b["kind"] == "physical" and (not target or b["target"] == target)]
    return {"target": target, "rows": out, "summary": summary, "physical_boards": physical,
            "note": None if any(r["measured"] for r in out) else
            "No physical-board measurement yet: emulated counts are instruction counts (QEMU), not cycles. The first "
            "calibration run on a physical board fills the measured column and the errors."}


def references() -> dict:
    """The reference set per target (what a calibration run builds and runs)."""
    return {t: [{"id": e["id"], "kind": "frontend" if e.get("frontend") else "model"} for e in reference_set(t)]
            for t in sai_engine.MCU_TARGETS}

