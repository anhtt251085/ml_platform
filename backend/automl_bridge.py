# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""The SaaS side of the AutoML engine (automl/sai_automl, a separate package; docs/AUTOML_SPEC_v1.0.md).

* runs an engine study on a platform dataset as an `automl` job (windows + recordings as groups -> the engine's
  grouped split; the engine never sees the test rows until the sealed evaluation);
* registers the "sai" DeploymentProfiler: SAI-deployable candidates (cnn1d, tcn, mlp / linear on tabular inputs:
  SAI Core; gru, lstm, transformer_small: SAI's front end / XModels) are mapped to the platform's architecture
  spec, exported with random INT8 weights (resources do not depend on trained weights) and planned by SAI on the
  chosen boards: RAM, flash, latency with SAI's evidence labels. Families SAI cannot lower yet (tree ensembles,
  window-feature models whose feature extraction has no MCU implementation) are reported "unsupported" and
  tracked as ongoing; a constraint on them is never assumed to pass;
* turns a frozen SAI-deployable selection into a platform project (custom architecture), which trains, compiles
  and packages through the normal pipeline.
"""

from __future__ import annotations

import logging
import math
import os
import re
import shutil
import signal
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from . import archspec, config, data, sai_engine

_ENGINE = Path(__file__).resolve().parents[1] / "automl"


def engine():
    """The engine package: installed (pip install ./automl), or from this repository's automl/ directory."""
    try:
        import sai_automl
    except ImportError:
        sys.path.insert(0, str(_ENGINE))
        import sai_automl
    _platform_plugins()
    return sai_automl


_PLUGINS = []


def _platform_plugins():
    """What the platform adds to the engine: the physics model as a robustness perturbation (L5)."""
    if _PLUGINS:
        return
    _PLUGINS.append(1)
    from sai_automl import robustness
    robustness.register("physics_field_variation", field_variation)


def field_variation(X, rng):
    """The platform's physics model as a perturbation (sensor gain / offset, speed change, noise): used by the
    robustness suite and, with augment, in training. Trial workers import it as backend.automl_bridge:field_variation."""
    from . import physics
    if X.ndim != 3:
        return None                                   # tabular inputs: not applicable
    return physics.augment_real(X[:, :, None, :].astype(np.float32), rng)[:, :, 0, :]


ROOT = lambda: config.DATA_DIR / "automl"           # noqa: E731
log = logging.getLogger(__name__)


# ---- user-facing errors (round 21): a useful reason, never a server path ---------------------------------------
_ABS_PATH = re.compile(r"(?<![\w.:/])(?:/[^\s/:'\"(),;]+){2,}/?")      # not URLs (scheme://host/...)


def scrub(msg: str) -> str:
    """A message as a customer may see it: server paths (data directory, code, temp files) removed."""
    out = str(msg)
    for root in sorted({str(config.DATA_DIR), str(Path(config.DATA_DIR).resolve()), str(_ENGINE.parent)},
                       key=len, reverse=True):
        out = out.replace(root + "/", "").replace(root, "")
    return _ABS_PATH.sub(lambda m: Path(m.group(0)).name or "<path>", out)


class AutoMLError(RuntimeError):
    """A study failure with a reason fit for the customer (scrubbed of server paths)."""


# ---- server-side limits of a study request (round 21): every tenant input bounded, whatever the plan -----------
def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name) or default)
    except ValueError:
        return default


LIMITS = {"seeds": 5, "max_trials": 5000, "max_minutes": 7 * 24 * 60, "models": 40, "architectures": 20,
          "templates": 20, "custom_specs": 20, "custom_layers": 64, "targets": 8, "horizon": 10_000,
          "context": 100_000, "season": 10_000, "pin_values": 64}


def max_active_per_org() -> int:
    """Studies one organisation may have queued or running at once (SAI_AUTOML_MAX_ACTIVE_PER_ORG, default 3)."""
    return max(1, _env_int("SAI_AUTOML_MAX_ACTIVE_PER_ORG", 3))


# parameters a pin may fix next to a candidate's own space (the study adds them from search.front_end)
_PIN_EXTRA = {"window", "decimate", "bands", "stft_nfft", "stft_bands", "augment", "input_format"}


def _finite_number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def check_request(p: dict) -> list[str]:
    """What is wrong with a study request (empty: fine). Bounds that hold for every plan: the number of seeds,
    trials, minutes, candidates and custom architectures, the forecasting sizes, and pinned values inside each
    candidate's search space (a pin cannot ask for a model larger than the search would ever try)."""
    bad = []
    seeds = p.get("seeds") or []
    if len(seeds) > LIMITS["seeds"]:
        bad.append(f"seeds: at most {LIMITS['seeds']}")
    elif len(set(seeds)) != len(seeds):
        bad.append("seeds: each seed once")
    mt = p.get("max_trials")
    if mt is not None and not 1 <= int(mt) <= LIMITS["max_trials"]:
        bad.append(f"max_trials: 1 to {LIMITS['max_trials']}")
    mm = p.get("max_minutes")
    if mm is not None and not (_finite_number(mm) and 0 < mm <= LIMITS["max_minutes"]):
        bad.append(f"max_minutes: a number of minutes above 0 and at most {LIMITS['max_minutes']} (7 days)")
    for k in ("models", "architectures", "templates", "custom_specs", "targets"):
        v = p.get(k) or []
        if len(v) > LIMITS[k]:
            bad.append(f"{k}: at most {LIMITS[k]}")
    for i, cs in enumerate((p.get("custom_specs") or [])[:LIMITS["custom_specs"]]):
        if isinstance(cs, dict) and isinstance(cs.get("layers"), list) and len(cs["layers"]) > LIMITS["custom_layers"]:
            bad.append(f"custom_specs[{i}]: at most {LIMITS['custom_layers']} layers")
    for k in ("horizon", "context", "season"):
        v = p.get(k)
        if v is not None and not 1 <= int(v) <= LIMITS[k]:
            bad.append(f"{k}: 1 to {LIMITS[k]}")
    for k, lo, hi in (("anomaly_far", 0.0, 0.5), ("qat_min_drop", 0.0, 1.0)):
        v = p.get(k)
        if v is not None and not (_finite_number(v) and lo < v <= hi if k == "anomaly_far" else
                                  _finite_number(v) and lo <= v <= hi):
            bad.append(f"{k}: a number in {'(' if k == 'anomaly_far' else '['}{lo}, {hi}]")
    for k, v in (p.get("constraints") or {}).items():
        if v and not (_finite_number(v) and v > 0):
            bad.append(f"constraints.{k}: a positive number")
    bad += _check_pin(p.get("pin") or {})
    return bad


def _check_pin(pin: dict) -> list[str]:
    engine()
    from sai_automl import registry
    bad = []
    if not isinstance(pin, dict):
        return ["pin: {candidate id: {parameter: value}}"]
    if sum(len(v) if isinstance(v, dict) else 1 for v in pin.values()) > LIMITS["pin_values"]:
        return [f"pin: at most {LIMITS['pin_values']} values"]
    for cid, vals in pin.items():
        try:
            c = registry.get(str(cid))
        except KeyError:
            bad.append(f"pin: unknown candidate {str(cid)[:60]!r}")
            continue
        if not isinstance(vals, dict):
            bad.append(f"pin.{cid}: {{parameter: value}}")
            continue
        space = {q.name: q for q in c.space.params}
        for name, v in vals.items():
            q = space.get(name)
            if q is None:
                if name in _PIN_EXTRA and (isinstance(v, str) and v in ("float32", "int16")
                                           or isinstance(v, int) and not isinstance(v, bool) and 0 <= v <= 4096):
                    continue
                bad.append(f"pin.{cid}.{str(name)[:40]}: not a parameter of {cid}")
            elif q.kind in ("categorical", "ordinal"):
                if v not in (q.choices or []):
                    bad.append(f"pin.{cid}.{name}: one of {list(q.choices or [])[:20]}")
            elif not (_finite_number(v) and q.low <= v <= q.high):
                bad.append(f"pin.{cid}.{name}: a number in [{q.low}, {q.high}]")
    return bad


def light_handle(dataset_id: str, meta: dict | None = None) -> tuple[dict, str]:
    """handle_for without reading the samples (request validation, preview): the task, shapes and classes from the
    dataset's meta.json. X is a read-only zero view of the right shape (no memory), so a preview of a dataset of
    any size costs the same."""
    m = data.load_meta(dataset_id)
    if m.get("kind") == "series" or (meta or {}).get("kind") == "series":
        return {"columns": {}, "name": dataset_id}, "forecasting"
    shape, n = m.get("shape"), m.get("n")
    if not (isinstance(shape, list) and len(shape) == 3 and isinstance(n, int) and n >= 0):
        return handle_for(dataset_id, meta or m)          # an older dataset without the sizes: read it
    C, H, W = (int(v) for v in shape)
    task = m.get("task") or (meta or {}).get("task") or "classification"
    image = H != 1
    X = np.broadcast_to(np.zeros((), np.float32), (n, C, H, W) if image else (n, C, W))
    h = {"X": X, "y": np.zeros(0), "name": dataset_id}
    if task in ("classification", "anomaly"):
        h["classes"] = np.array([str(v) for v in m.get("labels") or []])
    if image:
        if task not in ("classification", "anomaly", "regression"):
            raise ValueError(f"2-D {task} is not an AutoML task")
        return h, {"classification": "image_classification", "anomaly": "anomaly_detection",
                   "regression": "image_regression"}[task]
    return h, {"classification": "sequence_classification", "anomaly": "anomaly_detection"}.get(task, "sequence_regression")


# ---- trial processes of a study (round 21): cancel kills the running trial; a restart reaps orphans -------------
def trial_processes(study_dir: Path) -> list[int]:
    """PIDs of the trial workers (python -m sai_automl.worker <study>/trials/<id>/spec.json) of this study on this
    machine (Linux /proc; empty elsewhere). Each is the leader of its own process group (start_new_session)."""
    roots = {str(Path(study_dir)) + "/trials/", str(Path(study_dir).resolve()) + "/trials/"}
    out = []
    try:
        entries = os.listdir("/proc")
    except OSError:
        return out
    for e in entries:
        if not e.isdigit() or int(e) == os.getpid():
            continue
        try:
            argv = Path(f"/proc/{e}/cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        args = [a.decode("utf-8", "replace") for a in argv if a]
        if "sai_automl.worker" in args and any(a.startswith(r) for a in args for r in roots):
            out.append(int(e))
    return out


def kill_trials(study_dir: Path, grace: float = 5.0) -> list[int]:
    """Terminate every trial worker of the study (its whole process group): SIGTERM, then SIGKILL after `grace`."""
    pids = trial_processes(study_dir)
    for pid in pids:
        try:
            os.killpg(pid, signal.SIGTERM)
        except (ProcessLookupError, PermissionError):
            pass
    end = time.time() + grace
    while pids and time.time() < end and any(_alive(p) for p in pids):
        time.sleep(0.1)
    for pid in pids:
        if _alive(pid):
            try:
                os.killpg(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
    return pids


def _alive(pid: int) -> bool:
    try:
        st = Path(f"/proc/{pid}/stat").read_text()
        return st.rsplit(")", 1)[1].split()[0] != "Z"      # a zombie has exited
    except OSError:
        return False


def _coordinator_alive(study_dir: Path) -> bool:
    """Whether another live process holds the study lock (then its trials are not orphans)."""
    import json
    lk = Path(study_dir) / "coordinator.lock"
    try:
        pid = int(json.loads(lk.read_text()).get("pid"))
    except (OSError, ValueError, TypeError, AttributeError):
        return False
    return pid != os.getpid() and _alive(pid)


class CancellableExecutor:
    """The study's executor with cancellation: once `stop` is set, no trial starts and the running one reports
    CANCELLED (run_job's watcher kills its process group, so a cancel never waits for a trial to finish)."""

    accepts_stop = True                            # the engine passes its stop signal; the local executor polls it

    def __init__(self, inner, stop: threading.Event):
        self.inner, self.stop, self.name = inner, stop, getattr(inner, "name", "local")

    def run(self, spec: dict, stop=None) -> dict:
        if self.stop.is_set():
            return {"status": "CANCELLED", "reason": "cancelled by the user before it started"}
        if getattr(self.inner, "accepts_stop", False):   # the engine kills the trial's group itself within a poll
            res = self.inner.run(spec, stop=stop if stop is not None else self.stop)
        else:
            res = self.inner.run(spec)
        if self.stop.is_set() and res.get("status") != "COMPLETED":
            return {"status": "CANCELLED", "reason": "cancelled by the user (the running trial was stopped)"}
        return res


# ---- mapping engine candidates -> platform architecture spec --------------------------------------------------
def to_spec(candidate: str, cfg: dict, input_spec: dict) -> dict:
    """Architecture spec (backend/archspec) of an engine candidate, or raise ValueError('unsupported: ...')."""
    from . import automl_spec
    if automl_spec.is_spec(candidate):            # a library / pool / custom architecture (backend/automl_spec)
        return automl_spec.to_spec(candidate, cfg, input_spec)
    n_out = int(input_spec.get("n_out") or 1)
    kind = input_spec["kind"]
    if candidate in ("rocket", "minirocket"):      # C kernel front end -> dense head (ridge-like) on its features
        engine()
        from sai_automl.adapters.rocket import n_features
        nf = n_features(candidate, {"kernels": 500, "features": 840, **cfg})
        return archspec.normalize({"input": {"channels": 1, "height": 1, "width": nf}, "layers": [],
                                   "outputs": n_out})
    w, L = int(cfg.get("width", 32)), int(cfg.get("layers", 2))
    if kind == "tabular":
        F = len(input_spec["features"])
        inp = {"channels": 1, "height": 1, "width": F}
        if candidate in ("linear", "elastic_net"):
            return archspec.normalize({"input": inp, "layers": [], "outputs": n_out})
        if candidate == "mlp":
            return archspec.normalize({"input": inp, "layers": [{"op": "fc", "out": w, "relu": True}] * L,
                                       "outputs": n_out})
        if candidate == "reconstruction_ae":
            z = int(cfg.get("bottleneck", 8))
            return archspec.normalize({"input": inp, "layers": [{"op": "fc", "out": w, "relu": True},
                                                                {"op": "fc", "out": z, "relu": True},
                                                                {"op": "fc", "out": w, "relu": True}], "outputs": F})
        raise ValueError(f"unsupported: {candidate} has no SAI lowering yet (ongoing)")
    if kind == "image" and candidate == "reconstruction_ae":   # 2-D autoencoder: conv stride 2, dense, C*H*W
        k, z = int(cfg.get("kernel", 3)) | 1, int(cfg.get("bottleneck", 8))
        inp = {"channels": int(input_spec["channels"]), "height": int(input_spec["height"]),
               "width": int(input_spec["width"])}
        layers = [{"op": "conv", "out": w, "k": k, "stride": 2, "relu": True} for _ in range(L)]
        return archspec.normalize({"input": inp, "layers": layers + [{"op": "fc", "out": z, "relu": True}],
                                   "outputs": inp["channels"] * inp["height"] * inp["width"]})
    if kind == "image":                            # 2-D frames: SAI Core 2-D convolutions (SAME padding)
        if candidate != "cnn2d":
            raise ValueError(f"unsupported: {candidate} on 2-D frames has no SAI lowering yet (ongoing)")
        k = int(cfg.get("kernel", 3))
        inp = {"channels": int(input_spec["channels"]), "height": int(input_spec["height"]),
               "width": int(input_spec["width"])}
        layers, h_, w_ = [], inp["height"], inp["width"]
        for i in range(L):
            layers.append({"op": "conv", "out": w, "k": k, "relu": True})
            if i < L - 1 and h_ >= 4 and w_ >= 4:
                layers.append({"op": "maxpool", "k": 2})
                h_, w_ = h_ // 2, w_ // 2
        return archspec.normalize({"input": inp, "layers": layers + [{"op": "gap"}], "outputs": n_out})
    C, T = int(input_spec["channels"]), int(input_spec["window"])
    inp = {"channels": C, "height": 1, "width": T}
    if candidate == "reconstruction_ae":          # autoencoder: conv (stride 2) encoder, dense bottleneck, C*T head
        k, z = int(cfg.get("kernel", 5)), int(cfg.get("bottleneck", 8))
        layers = [{"op": "conv", "out": w, "k": k, "stride": 2, "relu": True} for _ in range(L)]
        return archspec.normalize({"input": inp, "layers": layers + [{"op": "fc", "out": z, "relu": True}],
                                   "outputs": C * T})
    if candidate == "cnn1d":
        k = int(cfg.get("kernel", 5))
        layers = []
        for i in range(L):
            layers.append({"op": "conv", "out": w, "k": k, "relu": True})
            if i < L - 1:
                layers.append({"op": "maxpool", "k": 2})
        return archspec.normalize({"input": inp, "layers": layers + [{"op": "gap"}], "outputs": n_out})
    if candidate == "nas1d":                      # architecture-search genome (L1): SAI Core operators only
        layers, t = [], T
        for b in range(int(cfg.get("blocks", 2))):
            layers.append({"op": "conv", "out": int(cfg.get(f"w{b}", 32)), "k": int(cfg.get(f"k{b}", 5)),
                           "dilation": int(cfg.get(f"d{b}", 1)), "relu": True})
            if int(cfg.get(f"p{b}", 0)) and t >= 4:
                layers.append({"op": "maxpool", "k": 2})
                t //= 2
        return archspec.normalize({"input": inp, "layers": layers + [{"op": "gap"}], "outputs": n_out})
    if candidate == "tcn":
        k = int(cfg.get("kernel", 3))
        layers = [{"op": "pwconv", "out": w, "relu": False}]
        layers += [{"op": "conv", "out": w, "k": k, "dilation": 2 ** i, "relu": True} for i in range(L)]
        return archspec.normalize({"input": inp, "layers": layers + [{"op": "gap"}], "outputs": n_out})
    if candidate in ("gru", "lstm"):
        layers = [{"op": candidate, "units": w, "sequences": i < L - 1} for i in range(L)]
        return archspec.normalize({"input": inp, "layers": layers, "outputs": n_out})
    if candidate == "transformer_small":
        heads = int(cfg.get("heads", 2))
        layers = [{"op": "fc", "out": w, "relu": False}] + [{"op": "attention", "heads": heads}, {"op": "layernorm"}] * L
        return archspec.normalize({"input": inp, "layers": layers, "outputs": n_out})
    if candidate in ("linear", "elastic_net", "mlp"):
        raise ValueError("unsupported: window features are computed in Python; their extraction has no MCU "
                         "implementation yet (ongoing) - use cnn1d / tcn / gru / lstm for deployable sequence models")
    raise ValueError(f"unsupported: {candidate} has no SAI lowering yet (ongoing)")


class SaiProfiler:
    """DeploymentProfiler backed by the SAI compiler (random-weight INT8 graph -> SAI plan per board)."""
    name = "sai"

    def __init__(self, workdir: Path):
        self.workdir = Path(workdir)

    def evaluate(self, candidate_id: str, cfg: dict, input_spec: dict, targets: list[str]) -> dict:
        targets = [t for t in (targets or sai_engine.MCU_TARGETS) if t in sai_engine.MCU_TARGETS]
        try:
            spec = to_spec(candidate_id, cfg, input_spec)
        except (ValueError, archspec.SpecError) as e:
            return {t: {"status": "unsupported", "reason": str(e)} for t in targets}
        if not sai_engine.available():
            return {t: {"status": "unknown", "reason": "SAI compiler not available on this server"} for t in targets}
        summ = archspec.summary(spec)
        self.workdir.mkdir(parents=True, exist_ok=True)
        # a directory of its own per call: two studies (or previews) profiling the same configuration at once never
        # share (or delete) each other's files
        wd = Path(tempfile.mkdtemp(prefix="prof_", dir=self.workdir))
        try:
            plans = self._plans(candidate_id, cfg, spec, summ, targets, wd)
        finally:
            shutil.rmtree(wd, ignore_errors=True)
        return self._report(candidate_id, spec, summ, plans, targets, input_spec)

    def _plans(self, candidate_id, cfg, spec, summ, targets, wd: Path) -> dict:
        import hashlib
        h = hashlib.sha256(str(sorted(cfg.items())).encode()).hexdigest()[:8]
        name = re.sub(r"[^A-Za-z0-9_]+", "_", str(candidate_id))[:60] + f"_{h}"
        if spec.get("layout") == "sequence":
            from . import archlib
            return archlib.random_plans(spec, targets, wd, "min-ram", None, name=name)
        import torch

        from . import boards, qexport
        torch.manual_seed(0)
        net = archspec.SpecNet(spec)
        net.eval()
        net.fold_bn()
        i = spec["input"]
        calib = np.random.default_rng(0).normal(0, 1, (32, i["channels"], i["height"], i["width"])).astype(np.float32)
        path = wd / f"{name}.onnx"
        qexport.export_qdq(net, calib, path)
        return sai_engine.plan_search(path, summ["macs"], summ["spatial_axes"], targets, "min-ram", None,
                                      boards.calibration(), explore_seconds=3, measurements=boards.measurements(),
                                      explore_builds=0)

    def _report(self, candidate_id, spec, summ, plans, targets, input_spec) -> dict:
        out = {}
        for t in targets:
            cands = [c for c in plans.get("candidates", []) if c["target"] == t]
            fit = [c for c in cands if c.get("fits")]
            best = min(fit or cands, key=lambda c: c["ram"]) if cands else None
            if not best:
                out[t] = {"status": "unknown", "reason": "; ".join(plans.get("errors") or ["no plan"])[:300]}
                continue
            out[t] = {"ram_bytes": best["ram"], "flash_bytes": best["flash"],
                      "latency_ms": (best.get("latency") or {}).get("ms"), "params": summ["params"],
                      "macs": summ["macs"], "fits_board": bool(best.get("fits")), "schedule": best.get("schedule"),
                      "backend": "xmodels" if spec.get("layout") == "sequence" else "core",
                      "evidence": {"ram_bytes": best.get("workspace_evidence") or "compiled_artifact",
                                   "flash_bytes": best.get("flash_evidence") or "compiled_artifact",
                                   "latency_ms": (best.get("latency") or {}).get("evidence") or "unknown",
                                   "kind": "compiled_artifact (random weights; SAI plan)"}}
            if candidate_id == "tcn":
                out[t]["note"] = "TCN mapped to dilated convolutions; residual adds not modelled"
        fe = input_spec.get("front_end")
        if isinstance(fe, dict):
            for t, rep in out.items():
                if "ram_bytes" in rep:
                    add_frontend(rep, fe, t)
        return out

    def combine(self, reports: list) -> dict:
        """An ensemble on one board with SAI's multi-model plugin: members run one after another and share one
        workspace, but each keeps its own static and I/O buffers, so the shared RAM lies between the largest
        member's and the sum (measured once: 2,856 B shared vs 1,996 B largest member vs 5,232 B separate).
        Hard limits use the upper bound (the sum) so an ensemble that does not fit is never accepted; the
        multi-model build reports the exact shared workspace."""
        def tot(k, f):
            v = [r.get(k) for r in reports]
            return None if any(x is None for x in v) else f(v)
        return {"ram_bytes": tot("ram_bytes", sum), "ram_bytes_lower_bound": tot("ram_bytes", max),
                "flash_bytes": tot("flash_bytes", sum), "latency_ms": tot("latency_ms", sum),
                "params": tot("params", sum), "backend": "multimodel",
                "fits_board": all(r.get("fits_board") for r in reports),
                "evidence": {"ram_bytes": "upper bound: sum of members (the multi-model build shares a workspace "
                                          "and reports the exact figure)",
                             "flash_bytes": "sum of members (estimate)", "latency_ms": "sum of members (sequential)"}}


# ---- datasets -> engine handle ---------------------------------------------------------------------------------
def handle_for(dataset_id: str, meta: dict) -> tuple[dict, str]:
    if meta.get("kind") == "series":            # long-format time series -> a forecasting study
        cols, _ = data.load_series(dataset_id)
        return {"columns": cols, "name": dataset_id}, "forecasting"
    X, y, labels, _ = data.load(dataset_id)
    groups = data.load_groups(dataset_id)
    task = meta.get("task", "classification")
    image = X.shape[2] != 1                     # frames / spectrograms [N, C, H, W]
    names = None
    h = {"X": (X if image else X[:, :, 0, :]).astype(np.float32), "y": y, "name": dataset_id}
    if groups is not None:
        h["groups"] = np.array([str(g) for g in groups])
    if task in ("classification", "anomaly"):
        h["classes"] = np.array(labels)
    if names:
        h["feature_names"] = names
    if image:
        if task not in ("classification", "anomaly", "regression"):
            raise ValueError(f"2-D {task} is not an AutoML task")
        return h, {"classification": "image_classification", "anomaly": "anomaly_detection",
                   "regression": "image_regression"}[task]
    return h, {"classification": "sequence_classification", "anomaly": "anomaly_detection"}.get(task, "sequence_regression")


def study_config(job_id: str, p: dict, task: str) -> dict:
    engine()  # ensures the package is importable before validation
    tpl = p.get("_template") or {}
    fs, hop = (tpl.get("input") or {}).get("sample_rate_hz"), tpl.get("hop")
    cfg = {"schema_version": 1, "study": job_id, "task": task,
           "data": {"handle": True, "window": 64, "hop": 32,
                    "step_seconds": (hop / fs) if fs and hop else None},
           "protocol": {"split": "auto", "test": p.get("test", "group_holdout"), "inner_folds": int(p.get("inner_folds", 3)),
                        "seeds": [int(s) for s in (p.get("seeds") or [17])], "causal": True,
                        "primary_metric": p.get("primary_metric") or ("macro_f1" if task.endswith("classification")
                                                                       else "auprc" if task == "anomaly_detection" else "rmse")},
           "models": p.get("models") or "auto",
           "search": {"preset": p.get("preset", "smoke"), "sampler": p.get("sampler", "tpe"),
                      "scheduler": p.get("scheduler") or None,
                      "warm_start": int(p.get("warm_start") or 0),
                      "advisor": "heuristic" if p.get("advisor") else None,
                      "portfolio": str(ROOT() / "_portfolio" / f"{p.get('_org') or 'default'}.json"),
                      "objectives": ["primary"] + [o for o in (p.get("objectives") or []) if o != "primary"]
                      if p.get("targets") else ["primary"],
                      "front_end": {k: v for k, v in (p.get("front_end") or {}).items() if v},
                      "pin": p.get("pin") or {}},
           "execution": {"backend": "local", "cpu_threads_per_trial": max(1, min(int(p.get("threads") or 2), 8))},
           "selection": {"shortlist": int(p.get("shortlist", 3)), "refit": True, "pick": p.get("pick") or "primary",
                         "ensemble": bool(p.get("ensemble")) and task not in ("anomaly_detection", "forecasting"),
                         "distill": bool(p.get("distill")) and task not in ("anomaly_detection", "forecasting")},
           "quantization": {"mode": p.get("quantization") or "ptq", "select_on": "int8",
                            "research_bits": [4] if p.get("int4") and (p.get("quantization") or "ptq") != "none" else [],
                            # QAT when INT8 loses more than qat_min_drop or the hold-out is too small to tell (auto), always, off
                            "qat": p.get("qat") or ("always" if p.get("quantization") == "qat" else "auto"),
                            "qat_min_drop": float(p["qat_min_drop"]) if p.get("qat_min_drop") is not None else 0.01,
                            "qat_epochs": int(p.get("qat_epochs") or 3)},
           "calibration": {"anomaly_far": float(p.get("anomaly_far") or 0.01)},
           "robustness": {"extra": {"physics_field_variation": "backend.automl_bridge:field_variation"},
                          "select_on": "mean_perturbed" if p.get("robust_select") else "clean"},
           "augment": {"enabled": bool(p.get("augment")) and task not in ("anomaly_detection", "forecasting")},
           "constraints": {k: v for k, v in (p.get("constraints") or {}).items() if v},
           "deployment": {"profiler": "sai" if p.get("targets") else None, "targets": p.get("targets") or [],
                          "deployable_only": bool(p.get("deployable_only", True))}}
    if task == "forecasting":                    # long-format series: rolling-origin backtests, last horizon sealed
        H = int(p.get("horizon") or 12)
        cfg["data"] = {"handle": True, "target": "y", "entity": "series", "time": "t"}
        cfg["forecast"] = {"horizon": H, "season": int(p["season"]) if p.get("season") else None,
                           "context": int(p.get("context") or max(2 * H, 24)), "test_windows": 1}
        cfg["protocol"]["primary_metric"] = p.get("primary_metric") or "mase"
        cfg["protocol"].pop("test", None)
        cfg["protocol"]["split"] = "auto"
        cfg["quantization"] = {"mode": "none"}
        cfg["robustness"] = {"select_on": "clean"}
        cfg["search"]["front_end"] = {}
        cfg["search"]["objectives"] = ["primary"]
        cfg["constraints"] = {}
        # on-device forecasters (C runtime) are the deployable ones; SAI profiles neural networks, not these
        cfg["deployment"] = {"profiler": None, "targets": [], "deployable_only": bool(p.get("deployable_only", True))}
    customs = custom_models(p, task)
    if customs[0]:                               # library / pool / custom architectures next to the families
        cfg["models"] = list(p.get("models") or ["auto"]) + customs[0]
    if p.get("max_trials"):
        cfg["search"]["max_trials"] = int(p["max_trials"])
    if p.get("max_minutes"):
        cfg["search"]["max_wall_seconds"] = int(float(p["max_minutes"]) * 60)
    return cfg


def automl_spec_name(candidate_id: str) -> str | None:
    """The display name of a custom-architecture candidate (None for the built-in families)."""
    from . import automl_spec
    if not automl_spec.is_spec(candidate_id):
        return None
    engine()
    from sai_automl import registry
    try:
        return registry.get(candidate_id).options.get("name")
    except KeyError:
        return None


def custom_models(p: dict, task: str) -> tuple[list, list]:
    """The study-config models for the architectures a study asked for (p: architectures / templates /
    custom_specs), and the ones skipped on this dataset with why."""
    from . import automl_spec
    if not (p.get("architectures") or p.get("templates") or p.get("custom_specs")) or not p.get("dataset_id"):
        return [], []
    meta = data.load_meta(p["dataset_id"])
    C, H, W = (int(v) for v in meta["shape"])
    ispec = ({"kind": "image", "channels": C, "height": H, "width": W} if H != 1 else
             {"kind": "sequence", "channels": C, "window": W})
    n_out = len(meta.get("labels") or []) if task.endswith("classification") else 1
    return automl_spec.models_for(automl_spec.sources(p, p.get("_org")), task, ispec, max(1, n_out),
                                  structure=bool(p.get("arch_structure", True)))


def run_job(ctx, p: dict):
    """Pipeline job `automl`: create (or resume) the engine study for this job and run it.

    Lifecycle (round 21): a cancel is polled every few seconds and kills the running trial's process group (the
    job ends within seconds, the study is CANCELLED); a resumed job (worker restart) first reaps trial processes
    the dead coordinator left behind; a failure marks the study FAILED with the reason, and the job's error is the
    reason without server paths."""
    eng = engine()
    from sai_automl import profiler as eng_profiler
    from sai_automl.study import Study, StudyError
    ctx.stage("data")
    try:
        meta = data.load_meta(p["dataset_id"])
        h, task = handle_for(p["dataset_id"], meta)
    except (data.DataError, ValueError, OSError, KeyError) as e:
        raise AutoMLError(scrub(e)) from None
    from . import store
    org = pipeline_org(ctx.id)
    cfg = study_config(ctx.id, {**p, "_org": org, "_template": store.template(p.get("template_id") or "") or {}}, task)
    for s in custom_models({**p, "_org": org}, task)[1]:
        ctx.log(f"architecture {s['name']}: skipped ({s['reason']})")
    eng_profiler.register("sai", SaiProfiler(ROOT() / "_profile"))
    sdir = ROOT() / ctx.id
    if not _coordinator_alive(sdir):
        reaped = kill_trials(sdir)                 # a previous worker died: its trials are orphans now
        if reaped:
            ctx.log(f"resumed: stopped {len(reaped)} trial process(es) left by the previous worker")
    try:
        st = Study.create(cfg, ROOT(), handle=h)
    except StudyError as e:
        raise AutoMLError(scrub(e)) from None
    except ValueError as e:                        # config.ConfigError: every problem of the study settings
        probs = getattr(e, "problems", None) or [str(e)]
        raise AutoMLError("invalid study settings: " + "; ".join(scrub(x) for x in probs)[:1000]) from None
    del h                                          # the study keeps its own copy of the data
    sp = (st.dir / "splits.json").read_text()
    import json
    spj = json.loads(sp)
    ctx.log(f"engine {eng.__version__}: {spj['scheme']} folds, {spj['test_scheme']} test "
            f"({spj['n_test']} test / {spj['n_dev']} development windows; split hash {spj['hash'][:12]})")
    for n in spj.get("notes") or []:
        ctx.log("note: " + n)
    ctx.stage("data", "done")
    ctx.stage("search")
    stop = threading.Event()
    done = threading.Event()

    def on_trial(t):
        pr = f"{t['primary']:.4g}" if isinstance(t.get("primary"), (int, float)) else "-"
        ctx.log(f"trial {t['id']} [{t['stage']}] {t['candidate']}: {t['status']} {cfg['protocol']['primary_metric']} {pr}"
                + (f" ({scrub(t['reason'])})" if t.get("reason") else ""))
        if ctx.cancelled():
            stop.set()

    def watch():                                   # a cancel does not wait for the running trial to finish
        while not done.wait(CANCEL_POLL_S):
            try:
                cancelled = ctx.cancelled()
            except Exception:                      # noqa: BLE001 - a busy database: look again
                continue
            if cancelled:
                stop.set()
                kill_trials(st.dir)
                return

    w = threading.Thread(target=watch, daemon=True, name=f"automl-cancel-{ctx.id}")
    w.start()
    try:
        res = st.run(executor=CancellableExecutor(st._executor(), stop), stop=stop, on_trial=on_trial)
    except StudyError as e:
        _mark(st, "FAILED", scrub(e))
        raise AutoMLError(scrub(e)) from None
    except Exception as e:
        log.exception("AutoML study %s failed", ctx.id)
        _mark(st, "FAILED", f"{type(e).__name__}: {scrub(e)}")
        raise AutoMLError(f"the study stopped on an internal error ({type(e).__name__}: {scrub(e)[:300]})") from None
    finally:
        done.set()
        if stop.is_set():
            kill_trials(st.dir)
    if stop.is_set():
        _mark(st, "CANCELLED", "cancelled by the user")
        raise InterruptedError("cancelled")
    ctx.stage("search", "done")
    ctx.stage("profile")
    lb = st.leaderboard()
    for r in lb[:5]:
        ctx.log(f"#{r['rank']} {r['candidate']} {cfg['protocol']['primary_metric']} {r['primary']:.4g} ± "
                f"{r['primary_std']:.2g} feasible={r['feasible']}" + (f" ({'; '.join(r['violations'])})" if r["violations"] else ""))
    ctx.stage("profile", "done")
    # no server path in the result: the API shows it to the customer
    ctx.result({"status": res, "leaderboard": lb[:20], "task": task, "engine_version": eng.__version__})


CANCEL_POLL_S = 2.0


def _mark(st, state: str, reason: str):
    """The study's terminal state and why (the study page shows it next to the job's)."""
    try:
        if hasattr(st, "set_state"):               # the engine's own record (status()["state_reason"])
            st.set_state(state, reason[:500])
        else:
            st.store.set("state", state)
        st.store.set("ended_reason", reason[:500])
    except Exception:                              # noqa: BLE001 - never hide the original failure
        log.exception("could not record the study state")


def forecast_view(st, dataset_id: str | None, series: str | None = None, n_hist: int | None = None) -> dict:
    """What the study page draws for a frozen forecaster: per series the recent history, the forecast from the end of
    the development data with its conformal interval, the bank member in use, and, once the sealed test is open, the
    test values, per-series error and alarms (with precision / recall when the dataset has anomaly labels)."""
    import json
    engine()
    from sai_automl import forecasting, online
    from sai_automl.trial import load_subset
    man = json.loads((st.dir / "selection_manifest.json").read_text())
    man_, cand, ad, _ = st._final()
    ds = load_subset(st.dir / "data" / "dev.npz")
    idx = forecasting.series_index(ds)
    ids = [str(k) for k in idx]
    if not ids:
        return {"series": [], "selected": None}
    sel = series if series in ids else ids[0]
    key = next(k for k in idx if str(k) == sel)
    r = idx[key]
    hist = ds.target[r].astype(np.float64)
    tm = ds.time[r].astype(np.float64)
    H = int(ad.H)
    n_hist = n_hist or max(48, 4 * H)              # enough history to read the forecast against
    fs = forecasting.settings(st.cfg)
    L = min(int(man["config"].get("window") or fs["context"]), len(hist))
    b = forecasting.Batch(hist[-L:][None].astype(np.float32), np.zeros((1, 0, L), np.float32),
                          np.zeros((1, 0, H), np.float32), np.zeros((1, H)), [hist], [f"{sel}|origin"], [key])
    point, _ = ad.predict(b)
    member = None
    if getattr(ad, "family", "") == "ets_bank":
        _, ch = online.run_bank([hist], ad.model, H)
        p = ad.model["bank"][int(ch[0])]
        member = f"{p['kind']} trend={p['trend']} season={p['season']}"
    q = (man.get("calibration") or {}).get("q_by_horizon")
    step = float(np.median(np.diff(tm))) if len(tm) > 1 else 1.0
    out = {"series": ids[:500], "selected": sel, "candidate": man["candidate"], "member": member,
           "history": {"t": tm[-n_hist:].tolist(), "y": hist[-n_hist:].tolist()},
           "forecast": {"t": (tm[-1] + step * np.arange(1, H + 1)).tolist(), "y": point[0].tolist(),
                        "half_width": list(q) if q else None, "coverage": (1 - man["calibration"]["alpha"]) if q else None},
           "test": None}
    fin = st.dir / "final_test_metrics.json"
    if fin.exists():                              # the sealed test is open: its values may be shown now
        ft = json.loads(fin.read_text())
        dt = load_subset(st.dir / "sealed" / "test.npz")
        ti = forecasting.series_index(dt)
        tk = next((k for k in ti if str(k) == sel), None)
        test = {"per_series_mae": {k: v["mae"] for k, v in (ft.get("per_group") or {}).items()},
                "mae_by_horizon": (ft.get("metrics") or {}).get("mae_by_horizon"), "metrics": ft.get("metrics")}
        if tk is not None:
            rr = ti[tk][:H]
            test.update(t=dt.time[rr].astype(float).tolist(), y=dt.target[rr].astype(float).tolist())
        an = ft.get("anomaly")
        if an:
            test["alarms"] = an["alarm_index_by_series"].get(sel, [])
            test["changes"] = (an.get("change_index_by_series") or {}).get(sel, [])
            test["anomaly"] = {k: an.get(k) for k in ("threshold", "target_far", "test_points", "alarms", "alarm_rate",
                                                      "change_alarms")}
            if an.get("cusum"):
                test["anomaly"]["change_per_1000"] = an["cusum"].get("per_1000")
            if dataset_id:
                test["anomaly"].update(_alarm_scores(dataset_id, an, H))
        out["test"] = test
    return out


def _alarm_scores(dataset_id: str, an: dict, H: int) -> dict:
    """Precision / recall of the alarms on the sealed test samples (the last H of every series) against the
    dataset's anomaly labels, when it has them."""
    cols, meta = data.load_series(dataset_id)
    lab = meta.get("_label")
    if lab is None:
        return {}
    s = cols["series"].astype(str)
    tp = fp = fn = 0
    for sid in sorted(set(s.tolist())):
        lt = lab[s == sid][-H:]
        flagged = set(an["alarm_index_by_series"].get(sid, []))
        for i, v in enumerate(lt.tolist()):
            if i in flagged:
                tp += int(v == 1)
                fp += int(v == 0)
            else:
                fn += int(v == 1)
    prec = tp / (tp + fp) if tp + fp else None
    rec = tp / (tp + fn) if tp + fn else None
    return {"labelled": True, "true_alarms": tp, "false_alarms": fp, "missed": fn, "precision": prec, "recall": rec}


def open_study(job_id: str):
    engine()
    from sai_automl.study import Study
    return Study(ROOT() / job_id)


# ---- distillation into a platform project ------------------------------------------------------------------------
def fit_teacher(dspec: dict, X: np.ndarray, y: np.ndarray, train_idx, labels: list, task: str, seed: int = 0,
                log=lambda m: None) -> dict:
    """The AutoML teacher of a distilled selection, refitted by the engine on the project's *training* rows only
    (no validation or test window of the project reaches it), then run on every window. Returns the trainer's kd
    argument: soft probabilities (classification) or predictions (regression)."""
    engine()
    from sai_automl import preprocess as EP
    from sai_automl import registry
    from sai_automl.trial import make_adapter, view_of
    cand = registry.get(dspec["candidate"])
    X3 = np.asarray(X[:, :, 0, :] if X.ndim == 4 else X, np.float32)
    cls = task == "classification"
    ids = np.array([f"w{i}" for i in range(len(X3))], dtype=object)
    tr = np.asarray(train_idx)
    ex_all = EP.Examples(X3, np.asarray(y), ids, None)
    ex_tr = EP.Examples(X3[tr], np.asarray(y)[tr], ids[tr], None)
    ds = type("TeacherData", (), {"classes": list(labels) if cls else [], "classification": cls, "kind": "sequence_windows",
                                  "task": "sequence_classification" if cls else "sequence_regression"})()
    conf = {k: v for k, v in (dspec.get("config") or {}).items() if k not in ("window", "decimate")}  # applied already
    pipe = EP.Pipeline(view_of(cand, "sequence_windows"), int(conf.get("bands", 4))).fit(ex_tr)
    ad = make_adapter(cand, ds, {"protocol": {"causal": True}})
    ad.fit((pipe.transform(ex_tr), ex_tr.y), None, conf, {"seed": seed, "epochs": int(dspec.get("epochs") or 30),
                                                          "patience": 10 ** 6, "threads": 2}, None)
    pred = ad.predict(pipe.transform(ex_all), output_kind="auto")
    log(f"distillation teacher {cand.id}: refitted on {len(tr)} training windows")
    out = {"alpha": float(dspec.get("alpha", 0.5)), "T": float(dspec.get("temperature") or 2.0)}
    if cls:
        out["soft"] = np.asarray(pred, np.float64)
    else:
        out["target"] = np.asarray(pred, np.float64)
    return out


# ---- ensemble -> one multi-model package -------------------------------------------------------------------------
def _pkg_dir():
    d = ROOT() / "_packages"
    d.mkdir(parents=True, exist_ok=True)
    return d


def package_record(study_job: str, member_jobs: list, target: str, name: str, org_id, user_id) -> dict:
    """A pending package: once every member project has finished, the multi-model build starts by itself (an
    after-job hook; nothing waits on a worker)."""
    import json
    import uuid as _uuid
    rec = {"id": "pkg_" + _uuid.uuid4().hex[:10], "study": study_job, "member_jobs": member_jobs, "target": target,
           "name": name, "org_id": org_id, "user_id": user_id, "status": "waiting", "multimodel_job": None,
           "error": None}
    (_pkg_dir() / f"{rec['id']}.json").write_text(json.dumps(rec, indent=1))
    return rec


def packages(study_job: str | None = None) -> list:
    import json
    out = [json.loads(f.read_text()) for f in sorted(_pkg_dir().glob("pkg_*.json"))]
    return [r for r in out if study_job is None or r["study"] == study_job]


def package_hook(job_id: str, kind: str, status: str):
    """After-job hook: advance the pending packages that wait for this project."""
    import json

    from . import pipeline
    if kind != "train":
        return
    for f in _pkg_dir().glob("pkg_*.json"):
        rec = json.loads(f.read_text())
        if rec["status"] != "waiting" or job_id not in rec["member_jobs"]:
            continue
        states = [(pipeline.get(j) or {}).get("status") for j in rec["member_jobs"]]
        if any(s in ("failed", "cancelled") for s in states):
            rec.update(status="failed", error="a member project did not finish: " + ", ".join(
                f"{j}={s}" for j, s in zip(rec["member_jobs"], states)))
        elif all(s == "succeeded" for s in states):
            j = pipeline.create("multimodel", {"name": rec["name"], "job_ids": rec["member_jobs"],
                                               "target": rec["target"], "budgets": {}},
                                org_id=rec["org_id"], user_id=rec["user_id"], priority=1)
            rec.update(status="building", multimodel_job=j["id"])
        else:
            continue
        tmp = f.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1))
        tmp.replace(f)


def add_frontend(rep: dict, fe: dict, target: str) -> dict:
    """Add a C feature front end (STFT, ROCKET, ...) to a SAI report: its RAM and flash, its time (operation count x
    the target's cycles/MAC heuristic), and whether model + front end fit the board's application memory: the AI
    arena, AI ROM and stack are reserved, the front end lives in the rest."""
    from . import calibrate, features
    b = sai_engine.TARGETS[target]
    fr = features.resources(fe, int(fe.get("channels") or 1))
    # cycles per operation learnt from board runs of this kind of front end on this target, else the heuristic
    # (streaming MiniRocket: its operation count is already a fitted RV32 instruction count, x 1 cycle)
    cyc, fr["evidence"]["latency_ms"] = calibrate.frontend_cycles_per_op(target, fr["kind"])
    fr["cycles_per_op"] = cyc
    fr["latency_ms"] = fr["ops"] * cyc / b["clock_hz"] * 1000 if b.get("clock_hz") else None
    app_ram = b["ram_total"] - b["budget"]["workspace"] - b["budget"].get("stack", 0)
    app_flash = b["flash_total"] - b["budget"]["flash"]
    viol = []
    if fr["ram_bytes"] > app_ram:
        viol.append(f"front end needs {fr['ram_bytes']:,} B of application RAM; {target} leaves {app_ram:,} B")
    if fr["code_bytes"] is not None and fr["flash_bytes"] > app_flash:
        viol.append(f"front end needs {fr['flash_bytes']:,} B of application flash; {target} leaves {app_flash:,} B")
    fr["violations"] = viol
    rep["frontend"] = fr
    rep["ram_total_bytes"] = (rep.get("ram_bytes") or 0) + fr["ram_bytes"]
    rep["flash_total_bytes"] = (rep.get("flash_bytes") or 0) + fr["flash_bytes"]
    if rep.get("latency_ms") is not None and fr["latency_ms"] is not None:
        rep["latency_ms"] = rep["latency_ms"] + fr["latency_ms"]
    if viol:
        rep["fits_board"] = False
        rep["note"] = "; ".join(viol)
    return rep


def site_report(rep: dict) -> dict | None:
    """Keep only the allow-listed keys of an on-site study report (sai_automl.site.share) and cap its size."""
    import json
    keep = ("engine_report", "study", "task", "primary_metric", "state", "trials", "stages", "notes", "skipped",
            "splits", "leaderboard", "selection", "test", "advisor")
    out = {k: rep.get(k) for k in keep if k in rep}
    if not isinstance(out.get("leaderboard"), list):
        return None
    out["leaderboard"] = out["leaderboard"][:50]
    raw = json.dumps(out, default=str)
    if len(raw) > 2_000_000:
        return None
    return json.loads(raw)


def pipeline_org(job_id: str) -> str | None:
    """The organisation of a job: warm-start portfolios are kept per organisation (never shared across tenants)."""
    from . import db
    with db.conn() as c:
        r = c.execute("SELECT org_id FROM jobs WHERE id=?", (job_id,)).fetchone()
    return r[0] if r else None


# ---- Pareto view (round 18) -------------------------------------------------------------------------------------
def pareto(st, frozen: dict | None = None) -> dict:
    """The study's points (INT8 metric vs the SAI-planned RAM / flash / latency of every evaluated configuration),
    the non-dominated fronts per target (sai_automl.pareto), the board budget lines and the study's choice with why.
    `frozen`: the selection manifest when the selection is frozen."""
    engine()
    from sai_automl import pareto as P
    pts = P.study_points(st)
    names = {m["id"]: (m.get("options") or {}).get("name") for m in st.cfg.get("models") or []
             if isinstance(m, dict) and (m.get("options") or {}).get("name")}
    for p in pts:
        p["name"] = names.get(p["candidate"]) or p["candidate"]
    fr = P.fronts(pts, st.lower_better)
    cons = st.cfg.get("constraints") or {}
    for tg, f in fr.items():
        b = (sai_engine.TARGETS.get(tg) or {}).get("budget") or {}
        f["budget"] = {"ram_bytes": (b["workspace"] + b.get("stack", 0)) if b.get("workspace") else None,
                       "flash_bytes": b.get("flash"), "latency_ms": None,
                       "note": "board AI arena + stack reserve (RAM), AI ROM budget (flash)"}
        f["limits"] = {"ram_bytes": cons.get("max_ram_bytes"), "flash_bytes": cons.get("max_flash_bytes"),
                       "latency_ms": cons.get("max_latency_ms")}
    rule = st.cfg["selection"].get("pick", "primary")
    by_id = {p["trial"]: p for p in pts}
    if frozen:
        chosen, source = by_id.get(frozen.get("trial")), "frozen"
    else:
        chosen, source = next((p for p in pts if p["pick"]), None), "pick rule"
    picked = None
    if chosen:
        basis = "INT8" if chosen["basis"] == "int8" else chosen["basis"]
        if source == "frozen":
            why = [f"frozen selection: trial {chosen['trial']} ({chosen['name']})"]
        elif rule == "pareto_knee":
            why = ["pick rule pareto_knee: the point of the front over " + ", ".join(st.objectives)
                   + " closest to the ideal point (each objective scaled to the front's range)"]
        else:
            why = [f"pick rule primary: the best {basis} {st.primary} among feasible configurations "
                   "(ties: worst group, training cost, name)"]
        on = {}
        for tg, f in fr.items():
            if chosen["trial"] in f["front"]:
                on[tg] = True
                why.append(f"{tg}: on the front (" + ", ".join(["metric"] + f["axes"]) + ")")
            elif chosen["trial"] in f["dominated"]:
                on[tg] = False
                d = by_id[f["dominated"][chosen["trial"]]]
                why.append(f"{tg}: dominated by trial {d['trial']} ({d['name']}), at least as good on every axis "
                           "and better on one; use it from the Pareto view if that trade-off suits you")
            else:
                on[tg] = None
                why.append(f"{tg}: a cost is unknown, so it is on no front")
        picked = {"trial": chosen["trial"], "candidate": chosen["candidate"], "name": chosen["name"],
                  "source": source, "rule": rule, "on_front": on, "why": why}
    return {"metric": st.primary, "lower_better": st.lower_better, "axes": list(P.AXES), "points": pts,
            "targets": fr, "picked": picked, "frozen": (frozen or {}).get("trial")}
