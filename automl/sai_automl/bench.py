# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Benchmark suites (roadmap X7): the engine against other AutoML systems on the same splits and budget.

    automl bench builtin --out bench_out                 # offline synthetic suite, no download
    automl bench suite.yaml --out bench_out

suite.yaml:
    name: my_suite
    budget_seconds: 120           # wall-clock budget per (dataset, system, repeat); the same for every system
    repeats: [0, 1, 2]            # seeds; each repeat re-splits the data
    systems: [sai_automl, flaml, autogluon]
    preset: smoke
    datasets:
      - {name: churn, task: tabular_classification, path: churn.csv, target: churned, entity: customer}
      - {name: synth_cls, builtin: tabular_classification}

Fairness rules: every system sees the same development rows and is scored once on the same sealed test rows
with the study's primary metric; budgets are wall-clock and identical; a system that is not installed is
reported as blocked (never silently skipped); results keep the per-repeat values, not only means. External
systems run on tabular datasets (their native setting); the engine runs on every task."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from . import config as C
from . import metrics as M

SYSTEMS = ("sai_automl", "flaml", "autogluon", "aeon_rocket", "statsforecast")
APPLIES = {"flaml": ("tabular_",), "autogluon": ("tabular_",), "aeon_rocket": ("sequence_",),
           "statsforecast": ("forecasting",)}


def synthetic(kind: str, seed: int = 0, n: int = 600) -> dict:
    """Small offline datasets with known structure (handles for Study.create)."""
    rng = np.random.default_rng(1000 + seed)
    if kind == "tabular_classification":
        X = rng.normal(size=(n, 8))
        logit = 1.5 * X[:, 0] - X[:, 1] + 0.8 * X[:, 2] * X[:, 3] + rng.normal(0, .5, n)
        y = np.digitize(logit, [-0.8, 0.8])
        return {"X": X, "y": y, "classes": ["low", "mid", "high"], "groups": np.arange(n) % 40}
    if kind == "tabular_regression":
        X = rng.normal(size=(n, 6))
        y = 2 * X[:, 0] + np.sin(2 * X[:, 1]) + X[:, 2] ** 2 + rng.normal(0, .3, n)
        return {"X": X, "y": y, "groups": np.arange(n) % 40}
    if kind == "sequence_classification":
        t = np.arange(32)
        y = rng.integers(0, 3, n // 2)
        f = np.array([0.1, 0.2, 0.35])[y]
        X = np.stack([np.sin(2 * np.pi * f[:, None] * t + rng.uniform(0, 6, (len(y), 1))),
                      rng.normal(0, .3, (len(y), 32))], 1) + rng.normal(0, .3, (len(y), 2, 32))
        return {"X": X.astype(np.float32), "y": y, "classes": ["a", "b", "c"], "groups": np.arange(len(y)) % 30}
    raise ValueError(f"no builtin dataset {kind}")


BUILTIN = {"name": "builtin", "budget_seconds": 60, "repeats": [0], "systems": list(SYSTEMS), "preset": "smoke",
           "datasets": [{"name": "synth_tab_cls", "builtin": "tabular_classification"},
                        {"name": "synth_tab_reg", "builtin": "tabular_regression"},
                        {"name": "synth_seq_cls", "builtin": "sequence_classification"}]}


def load_suite(path: str) -> dict:
    """'builtin' (offline synthetic), a public suite name (ucr-lite, uea-lite, openml-lite), or a suite YAML."""
    if path == "builtin":
        return json.loads(json.dumps(BUILTIN))
    from .public import SUITES
    if path in SUITES:
        return {"name": path, "budget_seconds": 60, "repeats": [0], "preset": "smoke",
                "systems": list(SYSTEMS), "datasets": json.loads(json.dumps(SUITES[path]))}
    import yaml
    s = yaml.safe_load(Path(path).read_text())
    base = Path(path).parent
    for d in s.get("datasets", []):
        if d.get("path") and not Path(d["path"]).is_absolute():
            d["path"] = str(base / d["path"])
    s.setdefault("budget_seconds", 60)
    s.setdefault("repeats", [0])
    s.setdefault("systems", ["sai_automl"])
    s.setdefault("preset", "smoke")
    bad = [x for x in s["systems"] if x not in SYSTEMS]
    if bad:
        raise ValueError(f"unknown systems {bad}; known: {', '.join(SYSTEMS)}")
    return s


def _installed(system: str) -> str | None:
    """None when the system can run here, else the reason it is blocked."""
    try:
        if system == "flaml":
            from flaml import AutoML as F
            if F is None:
                raise ImportError
        elif system == "autogluon":
            import autogluon.tabular  # noqa: F401 - availability check
        elif system == "aeon_rocket":
            from aeon.classification.convolution_based import RocketClassifier  # noqa: F401
        elif system == "statsforecast":
            from statsforecast.models import AutoETS  # noqa: F401
    except Exception:              # noqa: BLE001 - missing package or missing extras
        return f"blocked: install {'flaml[automl]' if system == 'flaml' else system}"
    return None


def safe_name(name) -> str:
    """A suite dataset name as a file name: letters, digits, _ and - only (a name like '../../x' cannot write
    outside the output directory)."""
    s = "".join(ch if ch.isascii() and (ch.isalnum() or ch in "_-") else "_" for ch in str(name))[:80]
    return s.strip("_") or "dataset"


def resolve(d: dict, seed: int, out: Path) -> dict:
    """A suite dataset -> {handle, data, protocol, task, source} (builtin, public archive or local file)."""
    from . import public
    if d.get("builtin"):
        return {"handle": synthetic(d["builtin"], seed), "data": {"handle": True}, "protocol": {},
                "task": d["builtin"], "source": {"archive": "builtin synthetic", "name": d["builtin"]}}
    if d.get("ucr"):
        p_ = public.ucr(d["ucr"])
        man = out / "manifests" / f"{safe_name(d['name'])}.csv"
        man.parent.mkdir(parents=True, exist_ok=True)
        man.write_text("unit,partition\n" + "\n".join(f"{u},{v}" for u, v in p_["manifest"].items()) + "\n")
        return {"handle": p_["handle"], "data": {"handle": True}, "task": d.get("task") or p_["task"],
                "protocol": {"test": "manifest", "split_manifest": str(man.resolve())}, "source": p_["source"]}
    if d.get("openml"):
        p_ = public.openml(int(d["openml"]))
        return {"handle": {"columns": p_["columns"], "name": p_["source"]["name"]},
                "data": {"handle": True, "target": p_["target"]}, "task": d.get("task") or p_["task"],
                "protocol": {}, "source": p_["source"]}
    if d.get("cmapss") or d.get("nab") or d.get("m4"):
        p_ = public.cmapss(d["cmapss"]) if d.get("cmapss") else public.nab(d["nab"]) if d.get("nab") else \
            public.m4(d["m4"], int(d.get("series", 50)))
        prot = dict(p_.get("protocol") or {})
        if p_.get("manifest"):
            man = out / "manifests" / f"{safe_name(d['name'])}.csv"
            man.parent.mkdir(parents=True, exist_ok=True)
            man.write_text("unit,partition\n" + "\n".join(f"{u},{v}" for u, v in p_["manifest"].items()) + "\n")
            prot.update(test="manifest", split_manifest=str(man.resolve()))
        return {"handle": {"columns": p_["columns"], "name": d["name"]}, "data": {"handle": True, **p_["data"]},
                "task": d.get("task") or p_["task"], "protocol": prot, "source": p_["source"],
                "forecast": p_.get("forecast")}
    return {"handle": None, "protocol": {}, "task": d.get("task"), "source": {"path": d.get("path")},
            "data": {k: d[k] for k in ("path", "target", "entity", "time", "features", "window", "hop") if k in d}}


def _study_cfg(d: dict, suite: dict, seed: int, study: str, src: dict) -> dict:
    task, data = src["task"], src["data"]
    return C.validate({"schema_version": 1, "study": study, "task": task, "data": data,
                       "protocol": {"seeds": [seed], **src["protocol"]},   # the split follows the first seed
                       **({"forecast": src["forecast"]} if src.get("forecast") else {}),
                       "models": d.get("models", "auto"),
                       "search": {"preset": suite["preset"],    # search gets 60%: shortlist + refit use the rest
                                  "max_wall_seconds": max(5, int(0.6 * suite["budget_seconds"])),
                                  "total_seconds": float(suite["budget_seconds"]),
                                  "max_trials": int(d.get("max_trials", 200)), "seed": seed},
                       "quantization": {"mode": "none"},
                       # subprocess per trial: a trial is terminated at the study's budget (search.total_seconds)
                       "execution": {"backend": suite.get("executor", "local"), "cpu_threads_per_trial": 2}})


def _table(st):
    """The study's development and sealed-test rows as a numeric table (for the external systems)."""
    from . import preprocess
    from .trial import load_subset
    out = []
    sc = None
    for part in (st.dir / "data" / "dev.npz", st.dir / "sealed" / "test.npz"):
        ds = load_subset(part)
        if sc is None and preprocess.front_end(st.cfg)["input_format"] == "int16":
            sc = preprocess.input_scale(st.cfg, ds)          # the development scale, reused for the test rows
        ex = preprocess.build(ds, np.arange(ds.n), st.cfg, scale=sc)
        out.append((ex, ds))
    (ex_d, ds_d), (ex_t, _) = out
    pipe = preprocess.Pipeline("table").fit(ex_d)
    return pipe.transform(ex_d), np.asarray(ex_d.y), pipe.transform(ex_t), np.asarray(ex_t.y), ds_d


class _ETS:
    """statsforecast AutoETS per series, as a forecasting adapter for the engine's own sealed-test evaluation."""

    def __init__(self, season):
        self.season = season

    def predict(self, b):
        from statsforecast.models import AutoETS
        H = b.y_out.shape[1]
        out = []
        for hist in b.scale_hist:
            h = np.asarray(hist, np.float64)
            m = AutoETS(season_length=self.season or 1)
            try:
                out.append(m.forecast(y=h, h=H)["mean"])
            except Exception:                # noqa: BLE001 - too short for the seasonal model: naive
                out.append(np.repeat(h[-1], H))
        return np.asarray(out), None


def _external_sequence(system: str, st, seed: int) -> dict:
    """aeon ROCKET (random convolutional kernels + ridge) on the study's raw development / test windows."""
    from . import preprocess
    from .trial import load_subset
    t0 = time.time()
    parts = []
    sc = None
    for f in (st.dir / "data" / "dev.npz", st.dir / "sealed" / "test.npz"):
        ds = load_subset(f)
        if sc is None and preprocess.front_end(st.cfg)["input_format"] == "int16":
            sc = preprocess.input_scale(st.cfg, ds)          # the development scale, reused for the test rows
        parts.append((preprocess.build(ds, np.arange(ds.n), st.cfg, scale=sc), ds))
    (ed, ds_d), (et, _) = parts
    cls = ds_d.classification
    if cls:
        from aeon.classification.convolution_based import RocketClassifier
        m = RocketClassifier(n_kernels=2000, random_state=seed)
        m.fit(ed.X.astype(np.float64), np.asarray(ed.y))
        pr = m.predict_proba(et.X.astype(np.float64))
        full = np.zeros((len(pr), len(ds_d.classes)))
        for j, c in enumerate(m.classes_):
            full[:, int(c)] = pr[:, j]
        pred = full
    else:
        from aeon.regression.convolution_based import RocketRegressor
        m = RocketRegressor(n_kernels=2000, random_state=seed)
        m.fit(ed.X.astype(np.float64), np.asarray(ed.y, np.float64))
        pred = m.predict(et.X.astype(np.float64))
    rul = st.primary == "rul_score" or "rul" in str(st.cfg["data"].get("target", "")).lower()
    mm = M.compute(st.cfg["task"], et.y, np.asarray(pred, np.float64), len(ds_d.classes), rul)
    return {"primary": M.value(mm, st.primary), "wall_s": time.time() - t0, "n_test": int(len(et.y))}


def _external_forecast(st) -> dict:
    from . import forecasting
    from .trial import load_subset
    t0 = time.time()
    fs = forecasting.settings(st.cfg)
    ev = forecasting.evaluate(load_subset(st.dir / "data" / "dev.npz"), load_subset(st.dir / "sealed" / "test.npz"),
                              st.cfg, _ETS(fs["season"]), {}, None)
    return {"primary": M.value(ev["metrics"], st.primary), "wall_s": time.time() - t0, "n_test": ev["n"]}


def _external(system: str, st, budget: float, seed: int) -> dict:
    if system == "aeon_rocket":
        return _external_sequence(system, st, seed)
    if system == "statsforecast":
        return _external_forecast(st)
    Xd, yd, Xt, yt, ds = _table(st)
    cls = ds.classification
    t0 = time.time()
    if system == "flaml":
        from flaml import AutoML as F
        m = F()
        m.fit(Xd, yd, task="classification" if cls else "regression", time_budget=budget, seed=seed, verbose=0)
        pred = m.predict_proba(Xt) if cls else m.predict(Xt)
    else:
        import pandas as pd
        from autogluon.tabular import TabularPredictor
        cols = [f"f{i}" for i in range(Xd.shape[1])]
        dtr = pd.DataFrame(Xd, columns=cols)
        dtr["y"] = yd
        p = TabularPredictor(label="y", problem_type=("multiclass" if len(ds.classes) > 2 else "binary") if cls
                             else "regression", verbosity=0).fit(dtr, time_limit=budget)
        dte = pd.DataFrame(Xt, columns=cols)
        pred = p.predict_proba(dte).to_numpy() if cls else p.predict(dte).to_numpy()
    if cls and pred.shape[1] < len(ds.classes):          # a class absent from training gets probability 0
        full = np.zeros((len(pred), len(ds.classes)))
        full[:, :pred.shape[1]] = pred
        pred = full
    m = M.compute(st.cfg["task"], yt, np.asarray(pred, np.float64), len(ds.classes))
    return {"primary": M.value(m, st.primary), "wall_s": time.time() - t0, "n_test": int(len(yt))}


def run(suite: dict, out: str | Path) -> dict:
    from .study import InlineExecutor, Study
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in suite["datasets"]:
        for seed in suite["repeats"]:
            sid = "".join(ch if ch.isalnum() or ch in "_-" else "_" for ch in d["name"])[:56] + f"_r{seed}"
            try:
                src = resolve(d, seed, out)
                st = Study.create(_study_cfg(d, suite, seed, sid, src), out / "studies", handle=src["handle"])
            except Exception as e:          # noqa: BLE001 - an unavailable dataset is a result, not a crash
                for system in suite["systems"]:
                    rows.append({"dataset": d["name"], "task": d.get("task"), "repeat": seed, "system": system,
                                 "primary_metric": None, "budget_s": suite["budget_seconds"],
                                 "status": f"dataset unavailable: {type(e).__name__}: {e}"[:300]})
                continue
            task = src["task"]
            ex_ = InlineExecutor() if suite.get("executor") == "inline" else None
            for system in suite["systems"]:
                row = {"dataset": d["name"], "task": task, "repeat": seed, "system": system, "primary_metric": st.primary,
                       "budget_s": suite["budget_seconds"], "source": src["source"]}
                try:
                    if system == "sai_automl":
                        t0 = time.time()
                        st.run(ex_)
                        st.freeze()
                        r = st.evaluate_sealed()
                        row.update(status="ok", primary=r["primary"], wall_s=time.time() - t0, n_test=r["n"],
                                   selected=r["candidate"],
                                   within_budget=(time.time() - t0) <= 1.1 * float(suite["budget_seconds"]),
                                   budget_notes=[n for n in st.status()["notes"] if n.startswith("budget")])
                        if d.get("cmapss"):         # official C-MAPSS scoring: each test engine's last cycle
                            row["official"] = last_cycle_rul(st)
                    elif not task.startswith(APPLIES.get(system, ("",))):
                        row.update(status=f"not applicable: {system} runs on {', '.join(APPLIES[system])} tasks")
                    elif _installed(system):
                        row.update(status=_installed(system))
                    else:
                        row.update(status="ok", **_external(system, st, float(suite["budget_seconds"]), seed))
                except Exception as e:      # noqa: BLE001 - a failing system is a result, not a crash
                    row.update(status=f"failed: {type(e).__name__}: {e}"[:300])
                rows.append(row)
    res = {"suite": suite.get("name"), "budget_seconds": suite["budget_seconds"], "repeats": suite["repeats"],
           "rows": rows, "summary": summarize(rows)}
    (out / "results.json").write_text(json.dumps(res, indent=1, default=float))
    (out / "results.md").write_text(markdown(res))
    return res


def last_cycle_rul(st) -> dict:
    """RMSE and the PHM08 score on the last window of each test engine (the C-MAPSS convention)."""
    pr = json.loads((st.dir / "predictions_test.json").read_text())
    last: dict = {}
    for i, y, p in zip(pr["id"], pr["y"], pr["pred"]):
        e, _, t = str(i).split("|")
        if e not in last or float(t) > last[e][0]:
            last[e] = (float(t), float(y), float(p))
    y = np.array([v[1] for v in last.values()])
    p = np.array([v[2] for v in last.values()])
    d = p - y
    score = float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))
    return {"engines": len(last), "last_cycle_rmse": float(np.sqrt(np.mean(d ** 2))), "phm08_score": score}


def summarize(rows: list) -> dict:
    """Mean primary per (dataset, system) and the mean rank of each system over datasets where all ran."""
    from collections import defaultdict
    by = defaultdict(list)
    for r in rows:
        if r.get("status") == "ok" and r.get("primary") is not None:
            by[(r["dataset"], r["system"])].append(r["primary"])
    means = {f"{d}|{s}": float(np.mean(v)) for (d, s), v in by.items()}
    ranks = defaultdict(list)
    for d in sorted({r["dataset"] for r in rows}):
        pm = next(r["primary_metric"] for r in rows if r["dataset"] == d)
        lower = pm in C.LOWER_IS_BETTER
        sc = {k.split("|")[1]: m for k, m in means.items() if k.split("|")[0] == d}
        if len(sc) < 2:
            continue
        order = sorted(sc, key=lambda s: sc[s] if lower else -sc[s])
        for i, s in enumerate(order):
            ranks[s].append(i + 1)
    return {"mean": means, "mean_rank": {s: float(np.mean(v)) for s, v in ranks.items()}}


def markdown(res: dict) -> str:
    lines = [f"# Benchmark: {res['suite']}", "",
             f"Budget {res['budget_seconds']} s per (dataset, system, repeat); repeats {res['repeats']}. "
             "Each system is scored once on the same sealed test rows.", "",
             "| dataset | repeat | system | metric | value | wall (s) | status |", "|---|---|---|---|---|---|---|"]
    for r in res["rows"]:
        v = f"{r['primary']:.4f}" if r.get("primary") is not None else ""
        w = f"{r['wall_s']:.1f}" if r.get("wall_s") is not None else ""
        lines.append(f"| {r['dataset']} | {r['repeat']} | {r['system']} | {r['primary_metric'] or ''} | {v} | {w} | {r['status']} |")
    if res["summary"]["mean_rank"]:
        lines += ["", "Mean rank (datasets where at least two systems ran): " +
                  ", ".join(f"{s} {v:.2f}" for s, v in sorted(res["summary"]["mean_rank"].items(), key=lambda kv: kv[1]))]
    return "\n".join(lines) + "\n"
