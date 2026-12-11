# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Study configuration (spec section 11): schema_version 1, validated before anything runs.

Invalid configurations are rejected with every problem listed (gate A0). Presets fill the search / execution
budget; explicit values win. The validated config is frozen into the study manifest (study.yaml) and its hash
identifies the study's question."""

from __future__ import annotations

import copy
import difflib
import hashlib
import json
import math
import os
from pathlib import Path

SCHEMA_VERSION = 1
TASKS = ("tabular_classification", "tabular_regression", "sequence_classification", "sequence_regression",
         "forecasting", "anomaly_detection", "image_classification", "image_regression")
P0_TASKS = ("tabular_classification", "tabular_regression", "sequence_classification", "sequence_regression",
            "anomaly_detection", "forecasting", "image_classification", "image_regression")
SPLITS = ("auto", "kfold", "stratified_kfold", "group_kfold", "leave_group_out", "rolling_origin")
TESTS = ("holdout", "group_holdout", "later_interval", "manifest")
SAMPLERS = ("random", "tpe", "defaults", "evolution")
PRESETS = {
    "smoke": {"max_trials": 10, "max_wall_seconds": 15 * 60},
    "standard": {"max_trials": 50, "max_wall_seconds": 4 * 3600},
    "thorough": {"max_trials": 200, "max_wall_seconds": 24 * 3600},
}
METRICS = {
    "classification": ("macro_f1", "accuracy", "balanced_accuracy", "log_loss", "auroc", "brier"),
    "regression": ("rmse", "mae", "r2", "median_ae", "rul_score"),
    "anomaly": ("event_f1", "auprc", "auroc", "point_f1", "event_recall"),
    "forecast": ("mase", "mae", "rmse", "smape", "pinball"),
}
OBJECTIVES = ("primary", "ram_bytes", "flash_bytes", "latency_ms", "params")      # multi-objective search (N2)
LOWER_IS_BETTER = {"rmse", "mae", "median_ae", "log_loss", "brier", "rul_score", "mase", "smape", "pinball"}


class ConfigError(ValueError):
    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = problems


# ---- what a config may contain (unknown keys are rejected: a typo such as `max_trails` must not run silently with
# the default budget) and how large a study may be (a multi-tenant host must bound every run) -------------------------
TOP_KEYS = {"schema_version", "study", "task", "data", "protocol", "models", "search", "execution", "selection",
            "quantization", "calibration", "robustness", "augment", "anomaly", "constraints", "deployment", "forecast",
            "preset", "description"}
SECTION_KEYS = {
    "data": {"path", "handle", "target", "features", "categorical", "entity", "time", "run", "weight", "normal_label",
             "tabular", "window", "hop", "input_format", "input_scale", "past_covariates", "future_covariates",
             "step_seconds"},
    "protocol": {"split", "test", "split_manifest", "group", "inner_folds", "test_fraction", "seeds", "causal",
                 "embargo", "primary_metric", "group_weighting"},
    "search": {"preset", "max_trials", "max_wall_seconds", "sampler", "evolution", "startup_random_trials",
               "scheduler", "freeze_thaw", "asha", "objectives", "total_seconds", "focus", "advisor", "warm_start",
               "portfolio", "mo_sampler", "pin", "front_end", "trial_timeout_seconds", "seed"},
    "execution": {"backend", "cpu_threads_per_trial", "parallel_trials", "device", "memory_mb_per_trial", "max_file_mb"},
    "selection": {"shortlist", "refit", "ensemble", "distill", "final_test", "tie_breakers", "pick"},
}
SECTIONS = ("data", "protocol", "search", "execution", "selection", "quantization", "calibration", "robustness",
            "augment", "anomaly", "constraints", "deployment")
MAX_SEED = 2 ** 32 - 1                # numpy / Optuna seeds


def _env_cap(name: str, default: int) -> int:
    try:
        v = int(float(os.environ.get(name, "")))
        return v if v > 0 else default
    except ValueError:
        return default


def caps() -> dict:
    """Upper bounds of one study (a host lowers them with SAI_AUTOML_MAX_* environment variables)."""
    return {"max_trials": _env_cap("SAI_AUTOML_MAX_TRIALS", 10_000),
            "max_wall_seconds": _env_cap("SAI_AUTOML_MAX_WALL_SECONDS", 30 * 86400),
            "trial_timeout_seconds": _env_cap("SAI_AUTOML_MAX_TRIAL_SECONDS", 7 * 86400),
            "cpu_threads_per_trial": _env_cap("SAI_AUTOML_MAX_THREADS", 64),
            "parallel_trials": _env_cap("SAI_AUTOML_MAX_PARALLEL", 64)}


def _isint(v, lo=None, hi=None) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and (lo is None or v >= lo) and (hi is None or v <= hi)


def _isnum(v, lo=None, hi=None) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) \
        and (lo is None or v >= lo) and (hi is None or v <= hi)


def _unknown(where: str, d: dict, known: set, p: list):
    for k in d:
        if k not in known:
            close = difflib.get_close_matches(str(k), sorted(known), 1, 0.75)
            p.append(f"{where}{k}: unknown setting" + (f" (did you mean {close[0]}?)" if close else ""))


def _path_problem(v, what: str) -> str | None:
    if not isinstance(v, str) or not v.strip():
        return f"{what} must be a file path"
    if "\x00" in v or len(v) > 4096 or any(ord(ch) < 32 for ch in v):
        return f"{what}: not a valid file path"
    return None


def check_paths(cfg: dict, data_root) -> list[str]:
    """data.path and protocol.split_manifest must stay inside `data_root` (the tenant's data directory). Relative
    paths are taken relative to it and made absolute in `cfg`; symlinks and `..` are resolved before the check."""
    root = Path(data_root).resolve()
    out = []
    for sec, key in (("data", "path"), ("protocol", "split_manifest"), ("search", "portfolio")):
        v = (cfg.get(sec) or {}).get(key)
        if not v or _path_problem(v, key):
            continue
        q = Path(v)
        q = (q if q.is_absolute() else root / q).resolve()
        try:
            q.relative_to(root)
        except ValueError:
            out.append(f"{sec}.{key}: {v!r} is outside the data directory")
            continue
        cfg[sec][key] = str(q)
    return out


def task_family(task: str) -> str:
    if task == "anomaly_detection":
        return "anomaly"
    if task == "forecasting":
        return "forecast"
    return "classification" if task.endswith("classification") else "regression"


def load(path: str | Path, data_root=None) -> dict:
    """Read and validate a YAML config; relative paths are relative to the config file. `data_root` (or
    $SAI_AUTOML_DATA_ROOT): the directory every data path must stay inside."""
    import yaml
    try:
        with open(path) as f:
            raw = yaml.safe_load(f)
    except yaml.YAMLError as e:
        raise ConfigError([f"{Path(path).name}: not valid YAML ({str(e)[:200]})"]) from None
    base = Path(path).resolve().parent
    cfg = validate(raw)
    d = cfg["data"]
    if d.get("path") and not Path(d["path"]).is_absolute():
        d["path"] = str((base / d["path"]).resolve())
    sm = cfg["protocol"].get("split_manifest")
    if sm and not Path(sm).is_absolute():
        cfg["protocol"]["split_manifest"] = str((base / sm).resolve())
    root = data_root or os.environ.get("SAI_AUTOML_DATA_ROOT")
    if root:
        bad = check_paths(cfg, root)
        if bad:
            raise ConfigError(bad)
    return cfg


def validate(raw: dict, data_root=None) -> dict:
    """Return a normalized copy with defaults, or raise ConfigError listing every problem. `data_root`: when given,
    data.path / protocol.split_manifest must resolve inside it (relative paths are relative to it)."""
    p: list[str] = []
    if not isinstance(raw, dict):
        raise ConfigError(["the config must be a mapping"])
    try:
        c = copy.deepcopy(raw)
    except Exception as e:                       # noqa: BLE001 - e.g. an object that cannot be copied
        raise ConfigError([f"the config holds a value that is not plain data ({type(e).__name__})"]) from None
    if not all(isinstance(k, str) for k in c):
        raise ConfigError(["config keys must be strings"])
    _unknown("", c, TOP_KEYS, p)
    for sec in SECTIONS:                         # every section is a mapping (or absent)
        if c.get(sec) is None:
            c[sec] = {}
        elif not isinstance(c[sec], dict):
            p.append(f"{sec} must be a mapping")
            c[sec] = {}
    for sec, known in SECTION_KEYS.items():
        _unknown(f"{sec}.", c[sec], known, p)
    if c.get("schema_version") != SCHEMA_VERSION or isinstance(c.get("schema_version"), bool):
        p.append(f"schema_version must be {SCHEMA_VERSION}")
    study = c.get("study")
    if not isinstance(study, str) or not study or len(study) > 64 \
            or not all((ch.isascii() and ch.isalnum()) or ch in "_-" for ch in study) or study[0] in "-_":
        p.append("study: 1-64 ASCII letters, digits, _ or - (starting with a letter or digit)")
    task = c.get("task")
    if task not in TASKS:
        p.append(f"task must be one of {', '.join(TASKS)}")
    elif task not in P0_TASKS:
        p.append(f"task {task} is an ongoing feature (spec P0/P1 extension) and not available in this engine yet")
    d = c["data"]
    if not d.get("path") and not d.get("handle"):
        p.append("data.path is required")
    elif d.get("path") and not d.get("handle") and _path_problem(d["path"], "data.path"):
        p.append(_path_problem(d["path"], "data.path"))
    if not d.get("target") and not d.get("handle"):
        p.append("data.target is required")
    if d.get("target") is not None and not isinstance(d["target"], str):
        p.append("data.target must be a column name")
    if not isinstance(d.get("categorical", []), list) or not all(isinstance(x, str) for x in d.get("categorical") or []):
        p.append("data.categorical must be a list of column names")
    if d.get("step_seconds") is not None and not _isnum(d["step_seconds"]) or (_isnum(d.get("step_seconds"))
                                                                                and d["step_seconds"] <= 0):
        p.append("data.step_seconds: a positive number of seconds between samples (or null)")
    if d.get("normal_label") is not None and not isinstance(d["normal_label"], (str, int)):
        p.append("data.normal_label: the target value of normal examples")
    feats = d.get("features")
    if feats is not None and (not isinstance(feats, list) or not feats or not all(isinstance(x, str) for x in feats)):
        p.append("data.features must be a non-empty list of column names (or omitted: every other numeric column)")
    for k in ("entity", "time", "run", "weight"):
        if d.get(k) is not None and not isinstance(d[k], str):
            p.append(f"data.{k} must be a column name")
    d.setdefault("categorical", [])
    seq = isinstance(task, str) and (task.startswith("sequence") or (task == "anomaly_detection" and d.get("entity")
                                                                         and d.get("time") and not d.get("tabular")))
    if task == "anomaly_detection":
        d.setdefault("normal_label", "normal")
    if seq:
        w = d.setdefault("window", 64)
        if not _isint(w, 4, 100_000):
            p.append("data.window must be an integer 4..100000")
        h = d.setdefault("hop", max(1, (w if _isint(w) else 64) // 2))
        if not _isint(h, 1, 100_000):
            p.append("data.hop must be an integer 1..100000")
        if not d.get("entity") and not d.get("handle"):
            p.append("sequence tasks need data.entity (machine / engine / recording id): windows are built after "
                     "the split, inside each entity")
    pr = c["protocol"]
    pr.setdefault("split", "auto")
    if pr["split"] not in SPLITS:
        p.append(f"protocol.split must be one of {', '.join(SPLITS)}")
    pr.setdefault("test", "group_holdout" if d.get("entity") else "holdout")
    if pr["test"] not in TESTS:
        p.append(f"protocol.test must be one of {', '.join(TESTS)}")
    if pr["test"] == "manifest" and not pr.get("split_manifest"):
        p.append("protocol.test: manifest needs protocol.split_manifest")
    elif pr.get("split_manifest") is not None and _path_problem(pr["split_manifest"], "protocol.split_manifest"):
        p.append(_path_problem(pr["split_manifest"], "protocol.split_manifest"))
    pr.setdefault("group", d.get("entity"))
    pr.setdefault("inner_folds", 3)
    if not _isint(pr["inner_folds"], 2, 20):
        p.append("protocol.inner_folds must be 2..20")
    pr.setdefault("test_fraction", 0.2)
    if not _isnum(pr["test_fraction"], 0.05, 0.5):
        p.append("protocol.test_fraction must be 0.05..0.5")
    pr.setdefault("seeds", [17])
    if not isinstance(pr["seeds"], list) or not 1 <= len(pr["seeds"]) <= 20 \
            or not all(_isint(s, 0, MAX_SEED) for s in pr["seeds"]):
        p.append(f"protocol.seeds must be a list of 1..20 integers in [0, {MAX_SEED}]")
    pr.setdefault("causal", True)
    if not isinstance(pr["causal"], bool):
        p.append("protocol.causal: true or false")
    pr.setdefault("embargo", 0)
    if not _isnum(pr["embargo"], 0):
        p.append("protocol.embargo: a non-negative number (time units of data.time)")
    if pr.get("group") is not None and not isinstance(pr["group"], str):
        p.append("protocol.group must be a column name")
    fam = task_family(task) if task in TASKS else "classification"
    pr.setdefault("primary_metric", {"classification": "macro_f1", "regression": "rmse",
                                     "anomaly": "event_f1", "forecast": "mase"}[fam])
    if task == "forecasting":
        from .forecasting import validate as fv
        fv(c, p)
    if not isinstance(pr["primary_metric"], str) or pr["primary_metric"] not in METRICS[fam]:
        p.append(f"protocol.primary_metric for {fam} must be one of {', '.join(METRICS[fam])}")
    pr.setdefault("group_weighting", "sample")
    if pr["group_weighting"] not in ("sample", "macro"):
        p.append("protocol.group_weighting must be sample or macro")
    models = c.setdefault("models", "auto")
    if models != "auto" and (not isinstance(models, list) or not models or len(models) > 200
                             or not all(isinstance(m, str) or isinstance(m, dict) for m in models)):
        p.append("models must be 'auto' or a list of 1..200 candidate ids / custom model definitions")
    elif isinstance(models, list):
        from .plugins import candidate_from_config
        for m in models:
            if isinstance(m, dict):
                try:
                    candidate_from_config(m)
                except (ValueError, KeyError) as e:
                    p.append(f"models: {e}")
    s = c["search"]
    preset = s.get("preset", c.get("preset", "smoke"))
    if not isinstance(preset, str) or (preset not in PRESETS and preset != "research"):
        p.append(f"search.preset must be one of {', '.join(PRESETS)} or research")
    for k, v in PRESETS.get(preset if isinstance(preset, str) else "smoke", PRESETS["smoke"]).items():
        s.setdefault(k, v)
    s["preset"] = preset
    s.setdefault("sampler", "tpe")
    for sub in ("evolution", "freeze_thaw", "asha", "pin", "front_end"):
        if s.get(sub) is not None and not isinstance(s[sub], dict):
            p.append(f"search.{sub} must be a mapping")
            s[sub] = {}
    ev = s.setdefault("evolution", {})
    ev.setdefault("population", 12)
    ev.setdefault("tournament", 4)
    ev.setdefault("fidelity", 0.5)
    if not (_isint(ev["population"], 2, 10_000) and _isint(ev["tournament"], 1)
            and ev["tournament"] <= ev["population"] and _isnum(ev["fidelity"], 0.05, 1.0)):
        p.append("search.evolution: population >= 2, 1 <= tournament <= population, fidelity in [0.05, 1]")
    if not isinstance(s["sampler"], str) or s["sampler"] not in SAMPLERS:
        p.append(f"search.sampler must be one of {', '.join(SAMPLERS)}")
    s.setdefault("startup_random_trials", min(10, max(1, (s["max_trials"] if _isint(s.get("max_trials")) else 10) // 3)))
    s.setdefault("scheduler", None)
    if s["scheduler"] not in (None, "none", "median", "asha", "freeze_thaw"):
        p.append("search.scheduler: none, median, asha or freeze_thaw (BOHB / PBT are ongoing features)")
    ft = s.setdefault("freeze_thaw", {})
    ft.setdefault("probe_epochs", 4)
    ft.setdefault("eta", 3)
    if not (_isint(ft["probe_epochs"], 2, 1000) and _isint(ft["eta"], 2, 100)):
        p.append("search.freeze_thaw: probe_epochs >= 2 and eta >= 2 (integers)")
    a = s.setdefault("asha", {})
    a.setdefault("eta", 3)
    a.setdefault("min_epochs", 2)
    if not _isint(a["eta"], 2, 100) or not _isint(a["min_epochs"], 1, 1000):
        p.append("search.asha: eta >= 2 and min_epochs >= 1 (integers)")
    obj = s.setdefault("objectives", ["primary"])
    if not isinstance(obj, list) or not obj or obj[0] != "primary" or any(o not in OBJECTIVES for o in obj) \
            or len(set(obj)) != len(obj):
        p.append(f"search.objectives: a list starting with primary, from {', '.join(OBJECTIVES)}")
    s.setdefault("total_seconds", None)           # whole-study wall budget: search + shortlist + refit + test
    cap = caps()
    if s["total_seconds"] is not None and (not _isnum(s["total_seconds"], 0, cap["max_wall_seconds"])
                                           or s["total_seconds"] <= 0):
        p.append(f"search.total_seconds: a positive number of seconds up to {cap['max_wall_seconds']} (or null)")
    s.setdefault("focus", 3)                      # after the defaults, search only the best k families (0 = all)
    if not _isint(s["focus"], 0, 1000):
        p.append("search.focus: number of best families to keep searching after the defaults (0 = all)")
    s.setdefault("advisor", None)                 # None | "heuristic" | a host-registered advisor (L3)
    if s["advisor"] is not None and not isinstance(s["advisor"], str):
        p.append("search.advisor: the name of a registered advisor")
    s.setdefault("warm_start", 0)
    s.setdefault("portfolio", None)
    if not _isint(s["warm_start"], 0, 10_000):
        p.append("search.warm_start: number of portfolio configurations to try first (0 = off)")
    s.setdefault("mo_sampler", "tpe")
    if s["portfolio"] is not None and _path_problem(s["portfolio"], "search.portfolio"):
        p.append(_path_problem(s["portfolio"], "search.portfolio"))
    if s["mo_sampler"] not in ("tpe", "nsga2"):
        p.append("search.mo_sampler: tpe or nsga2")
    pin = s.setdefault("pin", {})
    if not isinstance(pin, dict) or not all(isinstance(v, dict) for v in pin.values()):
        p.append("search.pin: {candidate id: {parameter: value}}")
    else:
        p += _pin_problems(pin)
    fe = s.setdefault("front_end", {})
    for k in ("window", "decimate", "bands", "stft_nfft", "stft_bands"):
        v = fe.get(k)
        if v is not None and (not isinstance(v, list) or not v or len(v) > 32
                              or not all(_isint(x, 1, 100_000) for x in v)):
            p.append(f"search.front_end.{k} must be a list of 1..32 positive integers (at most 100000)")
    fmt = fe.get("input_format")
    if fmt is not None and (not isinstance(fmt, list) or not fmt or any(f not in ("float32", "int16") for f in fmt)):
        p.append("search.front_end.input_format: a list from float32, int16 (int16: the device reads int16 samples)")
    dd = c.get("data") or {}
    if not isinstance(dd.get("input_format", "float32"), str) or dd.get("input_format", "float32") not in ("float32", "int16"):
        p.append("data.input_format: float32 or int16")
    if dd.get("input_scale") is not None and not (_isnum(dd["input_scale"]) and dd["input_scale"] > 0):
        p.append("data.input_scale: sensor units per int16 count (a positive number)")
    if fe.get("stft_nfft") and any((v & (v - 1)) or not 4 <= v <= 1024 for v in fe["stft_nfft"]
                                   if isinstance(v, int)):
        p.append("search.front_end.stft_nfft: powers of two from 4 to 1024 (the on-device FFT is radix-2)")
    for k, hi in (("max_trials", cap["max_trials"]), ("max_wall_seconds", cap["max_wall_seconds"]),
                  ("startup_random_trials", cap["max_trials"])):
        if not _isint(s.get(k), 1, hi):
            p.append(f"search.{k} must be an integer 1..{hi}")
    s.setdefault("trial_timeout_seconds", 1800)
    if not _isnum(s["trial_timeout_seconds"], 1, cap["trial_timeout_seconds"]):
        p.append(f"search.trial_timeout_seconds: a number of seconds 1..{cap['trial_timeout_seconds']}")
    s.setdefault("seed", 0)
    if not _isint(s["seed"], 0, MAX_SEED):
        p.append(f"search.seed: an integer in [0, {MAX_SEED}]")
    e = c["execution"]
    e.setdefault("backend", "local")
    if e["backend"] not in ("local", "inline"):
        p.append("execution.backend: local (subprocess per trial) or inline (debugging); ray_local is ongoing")
    e.setdefault("cpu_threads_per_trial", 2)
    e.setdefault("parallel_trials", 1)
    for k in ("cpu_threads_per_trial", "parallel_trials"):
        if not _isint(e[k], 1, cap[k]):
            p.append(f"execution.{k} must be an integer 1..{cap[k]}")
    # per-trial address-space and file-size caps (round 21; the worker applies them with setrlimit; unset: the host's
    # SAI_AUTOML_TRIAL_MEMORY_MB / SAI_AUTOML_TRIAL_FILE_MB, else none)
    for k, lo in (("memory_mb_per_trial", 64), ("max_file_mb", 1)):
        if e.get(k) is not None and not _isnum(e[k], lo, 2 ** 20):
            p.append(f"execution.{k}: a number of MB from {lo} to {2 ** 20}")
    e.setdefault("device", "auto")
    if e["device"] not in ("auto", "cpu", "cuda"):
        p.append("execution.device must be auto, cpu or cuda")
    sel = c["selection"]
    sel.setdefault("shortlist", 3)
    if not _isint(sel["shortlist"], 1, 50):
        p.append("selection.shortlist: an integer 1..50")
    sel.setdefault("refit", True)
    if not isinstance(sel["refit"], bool):
        p.append("selection.refit: true or false")
    sel.setdefault("ensemble", False)
    if not isinstance(sel["ensemble"], (bool, dict)):
        p.append("selection.ensemble: false, true or {size, max_members}")
    elif sel["ensemble"]:
        en = sel["ensemble"] if isinstance(sel["ensemble"], dict) else {}
        size, mm = en.get("size", 20), en.get("max_members", 4)
        if not _isint(size, 1, 1000) or not _isint(mm, 1, 50) or set(en) - {"size", "max_members"}:
            p.append("selection.ensemble: {size: 1..1000, max_members: 1..50}")
            size, mm = 20, 4
        sel["ensemble"] = {"size": size, "max_members": mm}
        if c.get("task") in ("anomaly_detection", "forecasting"):
            p.append("selection.ensemble: classification and regression tasks only")
    sel.setdefault("distill", False)
    if not isinstance(sel["distill"], (bool, dict)):
        p.append("selection.distill: false, true or {alpha, temperature, students}")
    elif sel["distill"]:
        dd = sel["distill"] if isinstance(sel["distill"], dict) else {}
        al, te = dd.get("alpha", 0.5), dd.get("temperature", 2.0)
        if not _isnum(al) or not _isnum(te):
            al, te = -1.0, -1.0                      # reported below
        sel["distill"] = {"alpha": float(al), "temperature": float(te), "students": dd.get("students", "deployable")}
        if not 0 < sel["distill"]["alpha"] <= 1 or not 0 < sel["distill"]["temperature"] <= 100:
            p.append("selection.distill: alpha in (0, 1], temperature > 0")
        if c.get("task") in ("anomaly_detection", "forecasting"):
            p.append("selection.distill: classification and regression tasks only")
    sel.setdefault("final_test", "sealed")
    if sel["final_test"] != "sealed":
        p.append("selection.final_test must be sealed (the test set is opened once, by the evaluator)")
    sel.setdefault("tie_breakers", ["primary", "worst_group", "cost", "model_id"])
    sel.setdefault("pick", "primary")
    if sel["pick"] not in ("primary", "pareto_knee"):
        p.append("selection.pick: primary (best primary among feasible) or pareto_knee (declared knee rule)")
    q = c["quantization"]
    q.setdefault("mode", "ptq")
    q.setdefault("select_on", "int8")
    q.setdefault("calibration_examples", 256)
    if not _isint(q["calibration_examples"], 1, 1_000_000):
        p.append("quantization.calibration_examples: an integer 1..1000000")
    q.setdefault("qat_epochs", 3)
    q.setdefault("research_bits", [])
    q.setdefault("qat", "always" if q.get("mode") == "qat" else "auto")   # rounds 18 / 19: auto | always | off
    q.setdefault("qat_min_drop", 0.01)
    q.setdefault("qat_min_steps", 200)            # small data: at least this many QAT optimiser steps
    if not isinstance(q["qat_min_steps"], int) or isinstance(q["qat_min_steps"], bool) or \
            not 0 <= q["qat_min_steps"] <= 100000:
        p.append("quantization.qat_min_steps: an integer in [0, 100000]")
    if not isinstance(q["qat"], str) or q["qat"] not in ("auto", "always", "off"):
        p.append("quantization.qat: auto (fine-tune when INT8 loses more than qat_min_drop, or when the held-out part "
                 "is too small to tell), always or off")
    if not isinstance(q["qat_min_drop"], (int, float)) or isinstance(q["qat_min_drop"], bool) or \
            not 0 <= q["qat_min_drop"] <= 1:
        p.append("quantization.qat_min_drop: a number in [0, 1] (metric units; relative for error metrics)")
    if not isinstance(q["qat_epochs"], int) or isinstance(q["qat_epochs"], bool) or not 1 <= q["qat_epochs"] <= 100:
        p.append("quantization.qat_epochs: an integer in [1, 100]")
    if not isinstance(q["research_bits"], list) or any(isinstance(b, bool) or b not in (4,) for b in q["research_bits"]):
        p.append("quantization.research_bits: [] or [4] (simulated INT4 weights, reported next to INT8, never selected on)")
    if not isinstance(q["mode"], str) or q["mode"] not in ("none", "ptq", "qat"):
        p.append("quantization.mode: none, ptq (simulated INT8 evaluation) or qat")
    if not isinstance(q["select_on"], str) or q["select_on"] not in ("int8", "float"):
        p.append("quantization.select_on: int8 or float")
    cal = c["calibration"]
    cal.setdefault("classification", "temperature")
    cal.setdefault("alpha", 0.1)
    cal.setdefault("adaptive_gamma", 0.01)
    cal.setdefault("anomaly_far", 0.01)
    cal.setdefault("change_per_1000", 1.0)              # false change alarms (CUSUM) per 1,000 samples
    cal.setdefault("change_k", 1.0)                     # CUSUM allowance, in running-error units
    if cal["classification"] not in ("temperature", "none"):
        p.append("calibration.classification: temperature or none")
    for k, lo, hi in (("alpha", 0.001, 0.5), ("adaptive_gamma", 0.0, 0.5), ("anomaly_far", 0.0001, 0.5)):
        if not _isnum(cal[k], lo, hi):
            p.append(f"calibration.{k} must be in [{lo}, {hi}]")
    if not _isnum(cal["change_per_1000"]) or cal["change_per_1000"] <= 0 or not _isnum(cal["change_k"], 0):
        p.append("calibration.change_per_1000: a positive number; calibration.change_k: a non-negative number")
    rb = c["robustness"]
    rb.setdefault("enabled", True)
    rb.setdefault("perturbations", None)          # None = robustness.DEFAULT plus host-registered ones
    rb.setdefault("extra", {})                    # {name: "pkg.module:function"}: importable in trial workers too
    rb.setdefault("select_on", "clean")           # clean | mean_perturbed (declared selection basis)
    if rb["select_on"] not in ("clean", "mean_perturbed"):
        p.append("robustness.select_on: clean or mean_perturbed")
    if not isinstance(rb["extra"], dict) or any(":" not in str(v) for v in rb["extra"].values()):
        p.append("robustness.extra: {name: 'package.module:function'}")
    else:
        from .robustness import import_problem
        for k, v in rb["extra"].items():
            why = import_problem(v)
            if why:
                p.append(f"robustness.extra.{k}: {why}")
    au = c["augment"]
    au.setdefault("enabled", False)               # train on field-perturbed copies too
    au.setdefault("search", False)                # or let the search decide per configuration (augment: 0 / 1)
    au.setdefault("copies", 1)
    au.setdefault("perturbations", None)
    if not _isint(au["copies"], 1, 4):
        p.append("augment.copies: 1..4")
    if (au["enabled"] or au["search"]) and c.get("task") in ("forecasting", "anomaly_detection"):
        p.append("augment: classification and regression tasks only")
    if rb["perturbations"] is not None and (not isinstance(rb["perturbations"], list)
                                            or not all(isinstance(x, str) for x in rb["perturbations"])):
        p.append("robustness.perturbations: a list of names (see sai_automl.robustness)")
    an = c["anomaly"]
    an.setdefault("debounce", 1)
    an.setdefault("tolerance", 0)
    an.setdefault("calibration_fraction", 0.25)
    if not _isint(an["debounce"], 1, 100_000) or not _isint(an["tolerance"], 0, 100_000) \
            or not _isnum(an["calibration_fraction"], 0.05, 0.9):
        p.append("anomaly: debounce an integer >= 1, tolerance an integer >= 0, calibration_fraction in [0.05, 0.9]")
    cons = c["constraints"]
    for k, v in cons.items():
        if k not in ("max_ram_bytes", "max_flash_bytes", "max_latency_ms", "max_params") or not _isnum(v) or v <= 0:
            p.append(f"constraints.{k}: unknown constraint or not a positive number")
    dep = c["deployment"]
    dep.setdefault("profiler", None)
    dep.setdefault("targets", [])
    dep.setdefault("deployable_only", False)
    dep.setdefault("prescreen", True)
    dep.setdefault("require_board_fit", True)     # a profile that says "does not fit the board" is infeasible
    if len(obj if isinstance(obj, list) else []) > 1 and not dep.get("profiler"):
        p.append("resource objectives need a deployment profiler (deployment.profiler)")
    if not isinstance(dep["targets"], list) or not all(isinstance(t, str) for t in dep["targets"]):
        p.append("deployment.targets: a list of target names")
    if dep["profiler"] is not None and not isinstance(dep["profiler"], str):
        p.append("deployment.profiler: the name of a registered profiler (or null)")
    if data_root is not None and not p:
        p += check_paths(c, data_root)
    if p:
        raise ConfigError(p)
    return c


FRONT_END_PARAMS = {"window", "decimate", "bands", "augment", "input_format", "stft_nfft", "stft_bands"}


def _pin_problems(pin: dict) -> list[str]:
    """Pinned values bypass the search space, so they are checked against it here: a pin of a built-in candidate
    must name one of its parameters and lie inside that parameter's range (n_estimators: 10**9 must not reach a
    worker). Candidates registered later (plugins, custom architectures) get the scalar check only."""
    from . import registry
    out = []
    for cid, vals in pin.items():
        try:
            cand = registry.get(cid)
        except KeyError:
            cand = None
        params = {q.name: q for q in cand.space.params} if cand is not None else {}
        for name, v in vals.items():
            if not (v is None or isinstance(v, (str, bool)) or (isinstance(v, (int, float)) and math.isfinite(v))):
                out.append(f"search.pin.{cid}.{name}: a single number, string or boolean")
            elif cand is not None and name in params:
                if not cand.space.allows(params[name], v):
                    q = params[name]
                    rng = q.choices if q.choices else f"[{q.low}, {q.high}]"
                    out.append(f"search.pin.{cid}.{name}: {v!r} is outside the search space {rng}")
            elif cand is not None and name not in FRONT_END_PARAMS:
                out.append(f"search.pin.{cid}.{name}: {cid} has no parameter {name}")
    return out


def digest(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()
