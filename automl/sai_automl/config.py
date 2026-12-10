# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Study configuration (spec section 11): schema_version 1, validated before anything runs.

Invalid configurations are rejected with every problem listed (gate A0). Presets fill the search / execution
budget; explicit values win. The validated config is frozen into the study manifest (study.yaml) and its hash
identifies the study's question."""

from __future__ import annotations

import copy
import hashlib
import json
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


def task_family(task: str) -> str:
    if task == "anomaly_detection":
        return "anomaly"
    if task == "forecasting":
        return "forecast"
    return "classification" if task.endswith("classification") else "regression"


def load(path: str | Path) -> dict:
    import yaml
    with open(path) as f:
        raw = yaml.safe_load(f)
    base = Path(path).resolve().parent
    cfg = validate(raw)
    d = cfg["data"]
    if d.get("path") and not Path(d["path"]).is_absolute():
        d["path"] = str((base / d["path"]).resolve())
    sm = cfg["protocol"].get("split_manifest")
    if sm and not Path(sm).is_absolute():
        cfg["protocol"]["split_manifest"] = str((base / sm).resolve())
    return cfg


def validate(raw: dict) -> dict:
    """Return a normalized copy with defaults, or raise ConfigError listing every problem."""
    p: list[str] = []
    if not isinstance(raw, dict):
        raise ConfigError(["the config must be a mapping"])
    c = copy.deepcopy(raw)
    if c.get("schema_version") != SCHEMA_VERSION:
        p.append(f"schema_version must be {SCHEMA_VERSION}")
    study = str(c.get("study") or "")
    if not study or not all(ch.isalnum() or ch in "_-" for ch in study) or len(study) > 64:
        p.append("study: 1-64 letters, digits, _ or -")
    task = c.get("task")
    if task not in TASKS:
        p.append(f"task must be one of {', '.join(TASKS)}")
    elif task not in P0_TASKS:
        p.append(f"task {task} is an ongoing feature (spec P0/P1 extension) and not available in this engine yet")
    d = c.setdefault("data", {})
    if not isinstance(d, dict):
        p.append("data must be a mapping")
        d = c["data"] = {}
    if not d.get("path") and not d.get("handle"):
        p.append("data.path is required")
    if not d.get("target") and not d.get("handle"):
        p.append("data.target is required")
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
        if not isinstance(w, int) or not 4 <= w <= 100_000:
            p.append("data.window must be an integer 4..100000")
        h = d.setdefault("hop", max(1, (w if isinstance(w, int) else 64) // 2))
        if not isinstance(h, int) or h < 1:
            p.append("data.hop must be a positive integer")
        if not d.get("entity") and not d.get("handle"):
            p.append("sequence tasks need data.entity (machine / engine / recording id): windows are built after "
                     "the split, inside each entity")
    pr = c.setdefault("protocol", {})
    pr.setdefault("split", "auto")
    if pr["split"] not in SPLITS:
        p.append(f"protocol.split must be one of {', '.join(SPLITS)}")
    pr.setdefault("test", "group_holdout" if d.get("entity") else "holdout")
    if pr["test"] not in TESTS:
        p.append(f"protocol.test must be one of {', '.join(TESTS)}")
    if pr["test"] == "manifest" and not pr.get("split_manifest"):
        p.append("protocol.test: manifest needs protocol.split_manifest")
    pr.setdefault("group", d.get("entity"))
    pr.setdefault("inner_folds", 3)
    if not isinstance(pr["inner_folds"], int) or not 2 <= pr["inner_folds"] <= 20:
        p.append("protocol.inner_folds must be 2..20")
    pr.setdefault("test_fraction", 0.2)
    if not isinstance(pr["test_fraction"], (int, float)) or not 0.05 <= pr["test_fraction"] <= 0.5:
        p.append("protocol.test_fraction must be 0.05..0.5")
    pr.setdefault("seeds", [17])
    if not isinstance(pr["seeds"], list) or not pr["seeds"] or not all(isinstance(s, int) for s in pr["seeds"]):
        p.append("protocol.seeds must be a non-empty list of integers")
    pr.setdefault("causal", True)
    pr.setdefault("embargo", 0)
    fam = task_family(task) if task in TASKS else "classification"
    pr.setdefault("primary_metric", {"classification": "macro_f1", "regression": "rmse",
                                     "anomaly": "event_f1", "forecast": "mase"}[fam])
    if task == "forecasting":
        from .forecasting import validate as fv
        fv(c, p)
    if pr["primary_metric"] not in METRICS[fam]:
        p.append(f"protocol.primary_metric for {fam} must be one of {', '.join(METRICS[fam])}")
    pr.setdefault("group_weighting", "sample")
    if pr["group_weighting"] not in ("sample", "macro"):
        p.append("protocol.group_weighting must be sample or macro")
    models = c.setdefault("models", "auto")
    if models != "auto" and (not isinstance(models, list) or not models
                             or not all(isinstance(m, str) or isinstance(m, dict) for m in models)):
        p.append("models must be 'auto' or a list of candidate ids / custom model definitions")
    elif isinstance(models, list):
        from .plugins import candidate_from_config
        for m in models:
            if isinstance(m, dict):
                try:
                    candidate_from_config(m)
                except (ValueError, KeyError) as e:
                    p.append(f"models: {e}")
    s = c.setdefault("search", {})
    preset = s.get("preset", c.get("preset", "smoke"))
    if preset not in PRESETS and preset != "research":
        p.append(f"search.preset must be one of {', '.join(PRESETS)} or research")
    for k, v in PRESETS.get(preset, PRESETS["smoke"]).items():
        s.setdefault(k, v)
    s["preset"] = preset
    s.setdefault("sampler", "tpe")
    ev = s.setdefault("evolution", {})
    ev.setdefault("population", 12)
    ev.setdefault("tournament", 4)
    ev.setdefault("fidelity", 0.5)
    if not (isinstance(ev["population"], int) and ev["population"] >= 2 and isinstance(ev["tournament"], int)
            and 1 <= ev["tournament"] <= ev["population"] and 0.05 <= float(ev["fidelity"]) <= 1.0):
        p.append("search.evolution: population >= 2, 1 <= tournament <= population, fidelity in [0.05, 1]")
    if s["sampler"] not in SAMPLERS:
        p.append(f"search.sampler must be one of {', '.join(SAMPLERS)}")
    s.setdefault("startup_random_trials", min(10, max(1, s.get("max_trials", 10) // 3)))
    s.setdefault("scheduler", None)
    if s["scheduler"] not in (None, "none", "median", "asha", "freeze_thaw"):
        p.append("search.scheduler: none, median, asha or freeze_thaw (BOHB / PBT are ongoing features)")
    ft = s.setdefault("freeze_thaw", {})
    ft.setdefault("probe_epochs", 4)
    ft.setdefault("eta", 3)
    if not (isinstance(ft["probe_epochs"], int) and ft["probe_epochs"] >= 2 and isinstance(ft["eta"], int) and ft["eta"] >= 2):
        p.append("search.freeze_thaw: probe_epochs >= 2 and eta >= 2 (integers)")
    a = s.setdefault("asha", {})
    a.setdefault("eta", 3)
    a.setdefault("min_epochs", 2)
    if not isinstance(a["eta"], int) or a["eta"] < 2 or not isinstance(a["min_epochs"], int) or a["min_epochs"] < 1:
        p.append("search.asha: eta >= 2 and min_epochs >= 1 (integers)")
    obj = s.setdefault("objectives", ["primary"])
    if not isinstance(obj, list) or not obj or obj[0] != "primary" or any(o not in OBJECTIVES for o in obj) \
            or len(set(obj)) != len(obj):
        p.append(f"search.objectives: a list starting with primary, from {', '.join(OBJECTIVES)}")
    s.setdefault("total_seconds", None)           # whole-study wall budget: search + shortlist + refit + test
    if s["total_seconds"] is not None and (not isinstance(s["total_seconds"], (int, float)) or s["total_seconds"] <= 0):
        p.append("search.total_seconds: a positive number of seconds (or null)")
    s.setdefault("focus", 3)                      # after the defaults, search only the best k families (0 = all)
    if not isinstance(s["focus"], int) or s["focus"] < 0:
        p.append("search.focus: number of best families to keep searching after the defaults (0 = all)")
    s.setdefault("advisor", None)                 # None | "heuristic" | a host-registered advisor (L3)
    if s["advisor"] is not None and not isinstance(s["advisor"], str):
        p.append("search.advisor: the name of a registered advisor")
    s.setdefault("warm_start", 0)
    s.setdefault("portfolio", None)
    if not isinstance(s["warm_start"], int) or s["warm_start"] < 0:
        p.append("search.warm_start: number of portfolio configurations to try first (0 = off)")
    s.setdefault("mo_sampler", "tpe")
    if s["mo_sampler"] not in ("tpe", "nsga2"):
        p.append("search.mo_sampler: tpe or nsga2")
    pin = s.setdefault("pin", {})
    if not isinstance(pin, dict) or not all(isinstance(v, dict) for v in pin.values()):
        p.append("search.pin: {candidate id: {parameter: value}}")
    fe = s.setdefault("front_end", {})
    for k in ("window", "decimate", "bands", "stft_nfft", "stft_bands"):
        v = fe.get(k)
        if v is not None and (not isinstance(v, list) or not v or not all(isinstance(x, int) and x >= 1 for x in v)):
            p.append(f"search.front_end.{k} must be a list of positive integers")
    fmt = fe.get("input_format")
    if fmt is not None and (not isinstance(fmt, list) or not fmt or any(f not in ("float32", "int16") for f in fmt)):
        p.append("search.front_end.input_format: a list from float32, int16 (int16: the device reads int16 samples)")
    dd = c.get("data") or {}
    if dd.get("input_format", "float32") not in ("float32", "int16"):
        p.append("data.input_format: float32 or int16")
    if dd.get("input_scale") is not None and not (isinstance(dd["input_scale"], (int, float)) and dd["input_scale"] > 0):
        p.append("data.input_scale: sensor units per int16 count (a positive number)")
    if fe.get("stft_nfft") and any((v & (v - 1)) or not 4 <= v <= 1024 for v in fe["stft_nfft"]
                                   if isinstance(v, int)):
        p.append("search.front_end.stft_nfft: powers of two from 4 to 1024 (the on-device FFT is radix-2)")
    for k in ("max_trials", "max_wall_seconds", "startup_random_trials"):
        if not isinstance(s.get(k), int) or s[k] < 1:
            p.append(f"search.{k} must be a positive integer")
    s.setdefault("trial_timeout_seconds", 1800)
    s.setdefault("seed", 0)
    e = c.setdefault("execution", {})
    e.setdefault("backend", "local")
    if e["backend"] not in ("local", "inline"):
        p.append("execution.backend: local (subprocess per trial) or inline (debugging); ray_local is ongoing")
    e.setdefault("cpu_threads_per_trial", 2)
    e.setdefault("parallel_trials", 1)
    e.setdefault("device", "auto")
    if e["device"] not in ("auto", "cpu", "cuda"):
        p.append("execution.device must be auto, cpu or cuda")
    sel = c.setdefault("selection", {})
    sel.setdefault("shortlist", 3)
    sel.setdefault("refit", True)
    sel.setdefault("ensemble", False)
    if not isinstance(sel["ensemble"], (bool, dict)):
        p.append("selection.ensemble: false, true or {size, max_members}")
    if sel["ensemble"]:
        en = sel["ensemble"] if isinstance(sel["ensemble"], dict) else {}
        sel["ensemble"] = {"size": int(en.get("size", 20)), "max_members": int(en.get("max_members", 4))}
        if c.get("task") in ("anomaly_detection", "forecasting"):
            p.append("selection.ensemble: classification and regression tasks only")
    sel.setdefault("distill", False)
    if not isinstance(sel["distill"], (bool, dict)):
        p.append("selection.distill: false, true or {alpha, temperature, students}")
    if sel["distill"]:
        dd = sel["distill"] if isinstance(sel["distill"], dict) else {}
        sel["distill"] = {"alpha": float(dd.get("alpha", 0.5)), "temperature": float(dd.get("temperature", 2.0)),
                          "students": dd.get("students", "deployable")}
        if not 0 < sel["distill"]["alpha"] <= 1 or sel["distill"]["temperature"] <= 0:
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
    q = c.setdefault("quantization", {})
    q.setdefault("mode", "ptq")
    q.setdefault("select_on", "int8")
    q.setdefault("calibration_examples", 256)
    q.setdefault("qat_epochs", 3)
    q.setdefault("research_bits", [])
    q.setdefault("qat", "always" if q.get("mode") == "qat" else "auto")   # rounds 18 / 19: auto | always | off
    q.setdefault("qat_min_drop", 0.01)
    q.setdefault("qat_min_steps", 200)            # small data: at least this many QAT optimiser steps
    if not isinstance(q["qat_min_steps"], int) or isinstance(q["qat_min_steps"], bool) or \
            not 0 <= q["qat_min_steps"] <= 100000:
        p.append("quantization.qat_min_steps: an integer in [0, 100000]")
    if q["qat"] not in ("auto", "always", "off"):
        p.append("quantization.qat: auto (fine-tune when INT8 loses more than qat_min_drop, or when the held-out part "
                 "is too small to tell), always or off")
    if not isinstance(q["qat_min_drop"], (int, float)) or isinstance(q["qat_min_drop"], bool) or \
            not 0 <= q["qat_min_drop"] <= 1:
        p.append("quantization.qat_min_drop: a number in [0, 1] (metric units; relative for error metrics)")
    if not isinstance(q["qat_epochs"], int) or isinstance(q["qat_epochs"], bool) or not 1 <= q["qat_epochs"] <= 100:
        p.append("quantization.qat_epochs: an integer in [1, 100]")
    if not isinstance(q["research_bits"], list) or any(b not in (4,) for b in q["research_bits"]):
        p.append("quantization.research_bits: [] or [4] (simulated INT4 weights, reported next to INT8, never selected on)")
    if q["mode"] not in ("none", "ptq", "qat"):
        p.append("quantization.mode: none, ptq (simulated INT8 evaluation) or qat")
    if q["select_on"] not in ("int8", "float"):
        p.append("quantization.select_on: int8 or float")
    cal = c.setdefault("calibration", {})
    cal.setdefault("classification", "temperature")
    cal.setdefault("alpha", 0.1)
    cal.setdefault("adaptive_gamma", 0.01)
    cal.setdefault("anomaly_far", 0.01)
    cal.setdefault("change_per_1000", 1.0)              # false change alarms (CUSUM) per 1,000 samples
    cal.setdefault("change_k", 1.0)                     # CUSUM allowance, in running-error units
    if cal["classification"] not in ("temperature", "none"):
        p.append("calibration.classification: temperature or none")
    for k, lo, hi in (("alpha", 0.001, 0.5), ("adaptive_gamma", 0.0, 0.5), ("anomaly_far", 0.0001, 0.5)):
        if not isinstance(cal[k], (int, float)) or not lo <= cal[k] <= hi:
            p.append(f"calibration.{k} must be in [{lo}, {hi}]")
    rb = c.setdefault("robustness", {})
    rb.setdefault("enabled", True)
    rb.setdefault("perturbations", None)          # None = robustness.DEFAULT plus host-registered ones
    rb.setdefault("extra", {})                    # {name: "pkg.module:function"}: importable in trial workers too
    rb.setdefault("select_on", "clean")           # clean | mean_perturbed (declared selection basis)
    if rb["select_on"] not in ("clean", "mean_perturbed"):
        p.append("robustness.select_on: clean or mean_perturbed")
    if not isinstance(rb["extra"], dict) or any(":" not in str(v) for v in rb["extra"].values()):
        p.append("robustness.extra: {name: 'package.module:function'}")
    au = c.setdefault("augment", {})
    au.setdefault("enabled", False)               # train on field-perturbed copies too
    au.setdefault("search", False)                # or let the search decide per configuration (augment: 0 / 1)
    au.setdefault("copies", 1)
    au.setdefault("perturbations", None)
    if not isinstance(au["copies"], int) or not 1 <= au["copies"] <= 4:
        p.append("augment.copies: 1..4")
    if (au["enabled"] or au["search"]) and c.get("task") in ("forecasting", "anomaly_detection"):
        p.append("augment: classification and regression tasks only")
    if rb["perturbations"] is not None and not isinstance(rb["perturbations"], list):
        p.append("robustness.perturbations: a list of names (see sai_automl.robustness)")
    an = c.setdefault("anomaly", {})
    an.setdefault("debounce", 1)
    an.setdefault("tolerance", 0)
    an.setdefault("calibration_fraction", 0.25)
    cons = c.setdefault("constraints", {})
    for k, v in cons.items():
        if k not in ("max_ram_bytes", "max_flash_bytes", "max_latency_ms", "max_params") or not isinstance(v, (int, float)):
            p.append(f"constraints.{k}: unknown constraint or not a number")
    dep = c.setdefault("deployment", {})
    dep.setdefault("profiler", None)
    dep.setdefault("targets", [])
    dep.setdefault("deployable_only", False)
    dep.setdefault("prescreen", True)
    dep.setdefault("require_board_fit", True)     # a profile that says "does not fit the board" is infeasible
    if len(obj if isinstance(obj, list) else []) > 1 and not dep.get("profiler"):
        p.append("resource objectives need a deployment profiler (deployment.profiler)")
    if p:
        raise ConfigError(p)
    return c


def digest(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()
