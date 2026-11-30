# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Study orchestration (spec sections 3, 7, 8, 10): one coordinator per study, resumable.

    runs/<study_id>/study.yaml               frozen, validated config (its hash names the question)
                    dataset_manifest.json    content hash, schema, quality findings
                    splits.json              split plan manifest (row hashes per partition and fold)
                    environment.json         python, packages, git commit / dirty, device
                    search_space.json        every candidate's typed space and version
                    data/dev.npz             development rows only: what trials see
                    sealed/test.npz          test rows: opened only by `evaluate`
                    study.sqlite             trials (single writer: this coordinator)
                    trials/<id>/...          config, metrics.jsonl, predictions_dev.json, checkpoint/
                    leaderboard.json/.csv    selection_manifest.json   final/   final_test_metrics.json
                    model_card.md   report.html   export/

Search stages: fixed defaults -> seeded random -> TPE (Optuna; conditional per candidate) -> shortlist
re-evaluation across seeds -> selection. Trials are persisted QUEUED before they run; after an interruption
`resume` re-runs unfinished trials under the same id and never repeats a finished one."""

from __future__ import annotations

import csv
import json
import os
import platform
import shutil
import sqlite3
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import __version__, config as C
from . import data as D
from . import metrics as M
from . import preprocess, profiler, protocol, registry
from .space import C as Cat
from .space import Space
from .trial import asha_rungs, load_subset, make_adapter, quantizable, run_trial, save_subset, view_of

STATES = ("CREATED", "RUNNING", "PAUSED", "COMPLETED", "FAILED", "CANCELLED")
TRIAL_STATES = ("QUEUED", "RUNNING", "PRUNED", "COMPLETED", "FAILED", "SKIPPED", "CANCELLED")
def total(rep: dict, key: str):
    """A resource of the whole deployment: model + C feature front end when the report has one (ram_total_bytes,
    flash_total_bytes; latency_ms already includes the front end), else the model's own number."""
    if key in ("ram_bytes", "flash_bytes") and rep.get(key.replace("_bytes", "_total_bytes")) is not None:
        return rep[key.replace("_bytes", "_total_bytes")]
    return rep.get(key)


SEARCH_STAGES = ("defaults", "warmstart", "random", "tpe", "thaw", "evolution")
LEADER_STAGES = ("shortlist", "distill", "ensemble")
EPOCHS = {"smoke": 12, "standard": 40, "thorough": 80, "research": 60}


class StudyError(RuntimeError):
    pass


# ---- environment ---------------------------------------------------------------------------------------------------
def environment() -> dict:
    pk = {}
    for m in ("numpy", "sklearn", "torch", "optuna", "xgboost", "lightgbm", "catboost", "onnx", "onnxruntime", "yaml"):
        try:
            pk[m] = getattr(__import__(m), "__version__", "?")
        except Exception:                       # noqa: BLE001
            pk[m] = None
    root = Path(__file__).resolve().parents[1]
    git = {}
    try:
        git["commit"] = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True,
                                       timeout=5).stdout.strip() or None
        git["dirty"] = bool(subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--", "."],
                                           capture_output=True, text=True, timeout=5).stdout.strip())
    except Exception:                           # noqa: BLE001
        pass
    dev = {"cpu_count": os.cpu_count(), "cuda": False}
    if pk.get("torch"):
        import torch
        dev["cuda"] = torch.cuda.is_available()
        if dev["cuda"]:
            dev["gpu"] = torch.cuda.get_device_name(0)
            dev["cuda_version"] = torch.version.cuda
    return {"engine": __version__, "python": platform.python_version(), "platform": platform.platform(),
            "packages": pk, "git": git, "device": dev}


# ---- store ---------------------------------------------------------------------------------------------------------
SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS trials (id INTEGER PRIMARY KEY, stage TEXT, candidate TEXT, config TEXT, seeds TEXT,
    fidelity REAL, status TEXT, reason TEXT, result TEXT, resources TEXT, optuna TEXT, created REAL, started REAL,
    finished REAL);
"""


class Store:
    def __init__(self, path: Path):
        self.path = path
        with self.conn() as c:
            c.executescript(SCHEMA)

    def conn(self):
        c = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        c.row_factory = sqlite3.Row
        return c

    def get(self, key, default=None):
        with self.conn() as c:
            r = c.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return json.loads(r[0]) if r else default

    def set(self, key, value):
        with self.conn() as c:
            c.execute("INSERT INTO meta VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                      (key, json.dumps(value, default=str)))

    def add(self, stage, candidate, cfg, seeds, fidelity, status="QUEUED", reason=None, optuna=None) -> int:
        with self.conn() as c:
            cur = c.execute("INSERT INTO trials (stage, candidate, config, seeds, fidelity, status, reason, optuna, created)"
                            " VALUES (?,?,?,?,?,?,?,?,?)", (stage, candidate, json.dumps(cfg, default=str),
                                                           json.dumps(seeds), fidelity, status, reason,
                                                           json.dumps(optuna) if optuna else None, time.time()))
            return int(cur.lastrowid)

    def update(self, tid, **kw):
        sets = ", ".join(f"{k}=?" for k in kw)
        vals = [json.dumps(v, default=float) if isinstance(v, (dict, list)) else v for v in kw.values()]
        with self.conn() as c:
            c.execute(f"UPDATE trials SET {sets} WHERE id=?", (*vals, tid))

    def trials(self, status=None) -> list[dict]:
        q, a = "SELECT * FROM trials", ()
        if status:
            q, a = q + " WHERE status=?", (status,)
        with self.conn() as c:
            rows = [dict(r) for r in c.execute(q + " ORDER BY id", a)]
        for r in rows:
            for k in ("config", "seeds", "result", "resources", "optuna"):
                r[k] = json.loads(r[k]) if r.get(k) else None
        return rows


# ---- executors -----------------------------------------------------------------------------------------------------
class InlineExecutor:
    """Runs a trial in this process (debugging, tests). No isolation, no hard timeout."""
    name = "inline"

    def run(self, spec: dict) -> dict:
        return run_trial(spec)


class LocalExecutor:
    """One subprocess per trial (`python -m sai_automl.worker`), thread quota by environment, hard timeout that
    terminates the whole process group."""
    name = "local"

    def __init__(self, timeout: float = 1800, threads: int = 2):
        self.timeout, self.threads = timeout, threads

    def run(self, spec: dict) -> dict:
        tdir = Path(spec["study_dir"]) / "trials" / str(spec["trial_id"])
        tdir.mkdir(parents=True, exist_ok=True)
        sp = tdir / "spec.json"
        sp.write_text(json.dumps(spec, default=str))
        (tdir / "result.json").unlink(missing_ok=True)
        env = {**os.environ, "OMP_NUM_THREADS": str(self.threads), "MKL_NUM_THREADS": str(self.threads),
               "OPENBLAS_NUM_THREADS": str(self.threads),
               "PYTHONPATH": os.pathsep.join([str(Path(__file__).resolve().parents[1]), os.environ.get("PYTHONPATH", "")])}
        p = subprocess.Popen([sys.executable, "-m", "sai_automl.worker", str(sp)], env=env, start_new_session=True,
                             stdout=open(tdir / "stdout.txt", "w"), stderr=subprocess.STDOUT)
        timeout = self.timeout
        dl = (spec.get("budget") or {}).get("deadline")
        if dl:                                    # whole-study budget: a trial cannot outlive it
            timeout = max(1.0, min(timeout, dl - time.time()))
        try:
            p.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            import signal
            try:
                os.killpg(p.pid, signal.SIGTERM)
                p.wait(timeout=10)
            except Exception:                   # noqa: BLE001
                os.killpg(p.pid, signal.SIGKILL)
            why = "study budget (search.total_seconds) reached" if timeout < self.timeout else "timeout"
            return {"status": "FAILED", "reason": f"{why} after {timeout:.0f} s (process group terminated)"}
        r = tdir / "result.json"
        if not r.exists():
            tail = (tdir / "stdout.txt").read_text()[-400:] if (tdir / "stdout.txt").exists() else ""
            return {"status": "FAILED", "reason": f"worker exited {p.returncode} without a result: {tail}"}
        return json.loads(r.read_text())


# ---- the study -----------------------------------------------------------------------------------------------------
class Study:
    def __init__(self, path: Path):
        self.dir = Path(path)
        if not (self.dir / "study.yaml").exists():
            raise StudyError(f"no study at {self.dir}")
        import yaml
        self.cfg = yaml.safe_load((self.dir / "study.yaml").read_text())
        self.store = Store(self.dir / "study.sqlite")

    # -- creation ----------------------------------------------------------------------------------------------
    @classmethod
    def create(cls, cfg: dict, root: str | Path = "runs", handle: dict | None = None) -> "Study":
        import yaml
        cfg = C.validate(cfg)
        sdir = Path(root) / cfg["study"]
        digest = C.digest(cfg)
        if (sdir / "study.yaml").exists():
            st = cls(sdir)
            if st.store.get("config_digest") != digest:
                raise StudyError(f"study {cfg['study']} exists with a different configuration; studies are immutable "
                                 "(choose a new study name)")
            return st
        ds = D.load(cfg, handle)
        if ds.manifest["blocked"]:
            raise StudyError("data checks failed: " + "; ".join(f"{b['check']}: {b['detail']}" for b in ds.manifest["blocked"]))
        man = protocol.load_manifest_file(cfg["protocol"]["split_manifest"]) if cfg["protocol"]["test"] == "manifest" else None
        if cfg["task"] == "forecasting":
            from . import forecasting
            sp = forecasting.plan(ds, cfg)
        else:
            sp = protocol.plan(ds, cfg["protocol"], man)
        advice = None
        if cfg["search"].get("advisor"):          # L3: assistive proposal, validated, recorded; never sees the test
            from . import advisor as AD
            runnable = [c.id for c in registry.CANDIDATES if cfg["task"] in c.tasks and not c.available()]
            cc = np.bincount(np.asarray(ds.target, np.int64)).tolist() if ds.classes else None
            b = AD.brief(cfg, ds.manifest, ds.windows.shape if ds.windows is not None else None, runnable, cc)
            adv = AD.get(cfg["search"]["advisor"])
            try:
                prop = adv.propose(b)
            except Exception as e:                # noqa: BLE001 - an advisor failure never blocks the study
                prop = {"changes": {}, "notes": [f"advisor failed: {type(e).__name__}: {e}"[:300]]}
            cfg, rec = AD.apply(cfg, prop, runnable)
            advice = {"advisor": cfg["search"]["advisor"], "brief": b, "proposal": prop, **rec}
        sdir.mkdir(parents=True, exist_ok=True)
        tmp = sdir / ".creating"
        tmp.write_text("1")
        save_subset(ds, sp.dev_rows, sdir / "data" / "dev.npz")
        save_subset(ds, sp.test_rows, sdir / "sealed" / "test.npz")
        os.chmod(sdir / "sealed", 0o700)
        pos = {int(r): i for i, r in enumerate(sp.dev_rows)}
        folds = [([pos[int(x)] for x in a], [pos[int(x)] for x in b]) for a, b in sp.folds]
        (sdir / "data" / "folds.json").write_text(json.dumps(folds))
        (sdir / "dataset_manifest.json").write_text(json.dumps(ds.manifest, indent=1, default=str))
        (sdir / "splits.json").write_text(json.dumps(sp.to_manifest(), indent=1))
        (sdir / "environment.json").write_text(json.dumps(environment(), indent=1))
        (sdir / "search_space.json").write_text(json.dumps(
            {c.id: c.space.to_json() for c in registry.CANDIDATES}, indent=1, default=str))
        (sdir / "study.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        if advice is not None:
            (sdir / "advisor.json").write_text(json.dumps(advice, indent=1, default=str))
        st = cls(sdir)
        st.store.set("config_digest", digest)
        st.store.set("state", "CREATED")
        st.store.set("created", time.time())
        st.store.set("notes", list(sp.notes or []))
        tmp.unlink()
        return st

    # -- helpers --------------------------------------------------------------------------------------------------
    @property
    def primary(self):
        return self.cfg["protocol"]["primary_metric"]

    @property
    def lower_better(self):
        return self.primary in C.LOWER_IS_BETTER

    def state(self) -> str:
        return self.store.get("state", "CREATED")

    def _candidates(self) -> tuple[list, list]:
        meta = json.loads((self.dir / "data" / "dev.npz.json").read_text())
        kind = meta["kind"] if meta["kind"] in ("tabular", "series", "image") else "sequence"
        from . import plugins
        plugins.register_config_models(self.cfg)
        ids = [c.id for c in registry.CANDIDATES if not c.foundation and not c.opt_in] \
            if self.cfg["models"] == "auto" else \
            [m["id"] if isinstance(m, dict) else m for m in self.cfg["models"]]
        prof_name = self.cfg["deployment"].get("profiler")
        prof = profiler.get(prof_name) if prof_name else None
        run, skip = [], []
        for cid in ids:
            try:
                c = registry.get(cid)
            except KeyError as e:
                skip.append((cid, str(e).strip("'\"")))
                continue
            stft_on = bool((self.cfg["search"].get("front_end") or {}).get("stft_nfft"))
            k_ = "image" if (c.input_kind == "image_raw" and kind == "sequence" and stft_on) else kind
            why = registry.compatible(c, self.cfg["task"], k_, self.cfg["deployment"].get("deployable_only"),
                                      prof, self.input_spec())
            (skip.append((c.id, why)) if why else run.append(c))
        return run, skip

    def space(self, c) -> Space:
        """The candidate's space plus the study's front-end choices (N5): window, decimation, spectral bands."""
        fe = self.cfg["search"].get("front_end") or {}
        extra = []
        base_w = self.cfg["data"].get("window")
        if fe.get("window"):
            ws = sorted(set(fe["window"]))
            extra.append(Cat("window", ws, default=base_w if base_w in ws else ws[-1]))
        if fe.get("decimate"):
            extra.append(Cat("decimate", sorted(set(fe["decimate"])), default=min(fe["decimate"])))
        if (self.cfg.get("augment") or {}).get("search"):
            extra.append(Cat("augment", [0, 1], default=0))
        if len(fe.get("input_format") or []) > 1 and self._kind() not in ("image", "tabular"):
            extra.append(Cat("input_format", list(fe["input_format"]), default=fe["input_format"][0]))
        if fe.get("stft_nfft") and c.input_kind == "image_raw" and self._kind() != "image":
            extra.append(Cat("stft_nfft", sorted(set(fe["stft_nfft"])), default=sorted(set(fe["stft_nfft"]))[0]))
            sb = sorted(set(fe.get("stft_bands") or [16]))
            extra.append(Cat("stft_bands", sb, default=sb[0]))
        if fe.get("bands") and view_of(c, self._kind()) == "table" and self._kind() != "tabular":
            extra.append(Cat("bands", sorted(set(fe["bands"])), default=4 if 4 in fe["bands"] else fe["bands"][0]))
        params = list(c.space.params) + extra
        pin = ((self.cfg["search"].get("pin") or {}).get(c.id) or {})
        if pin:                 # search.pin: fixed values (reproducible re-measurements, user-chosen settings)
            params = [Cat(p.name, [pin[p.name]], default=pin[p.name], when=p.when) if p.name in pin else p
                      for p in params]
        return Space(params, c.space.forbidden, c.space.version)

    def _kind(self) -> str:
        return json.loads((self.dir / "data" / "dev.npz.json").read_text())["kind"]

    @property
    def objectives(self) -> list:
        return list(self.cfg["search"].get("objectives") or ["primary"])

    def _prescreen_on(self) -> bool:
        d = self.cfg["deployment"]
        return bool(d.get("profiler") and d.get("prescreen", True)
                    and (self.cfg.get("constraints") or len(self.objectives) > 1 or d.get("require_board_fit", True)))

    def resources(self, cid: str, cfg: dict) -> dict | None:
        """Deployment profile of a configuration (cached by candidate + architecture + input): the profiler is
        asked once, before training (N1), and again never."""
        name = self.cfg["deployment"].get("profiler")
        if not name:
            return None
        spec = self.input_spec(cfg)
        fe_ = preprocess.front_end(self.cfg, cfg)
        st_ = fe_.get("stft")
        inp = {"input": "int16"} if fe_["input_format"] == "int16" else {}
        if st_ and registry.get(cid).input_kind == "image_raw" and spec.get("window"):
            hop = max(1, st_["n_fft"] // 2)
            spec = {**spec, "kind": "image", "height": min(st_["bands"], st_["n_fft"] // 2 + 1),
                    "width": 1 + (int(spec["window"]) - st_["n_fft"]) // hop,
                    "front_end": {"type": "logband_stft", "raw_length": int(spec["window"]), "n_fft": st_["n_fft"],
                                  "bands": st_["bands"], "channels": int(spec.get("channels") or 1), **inp}}
        if cid in ("rocket", "minirocket") and spec.get("window"):
            spec = {**spec, "front_end": {"type": cid, "raw_length": int(spec["window"]),
                                          "channels": int(spec.get("channels") or 1),
                                          **({"kernels": int(cfg.get("kernels", 500))} if cid == "rocket" else
                                             {"n_features": int(cfg.get("features", 840)),
                                              "arith": cfg.get("arith", "float"),
                                              "max_dilation": int(cfg.get("max_dilation", 0))}),
                                          "keep_fraction": float(cfg.get("keep", 1.0)),
                                          "seed": int(self.cfg["protocol"]["seeds"][0]), **inp}}
        key = json.dumps([cid, cfg, spec], sort_keys=True, default=str)
        cache_f = self.dir / "profile_cache.json"
        cache = json.loads(cache_f.read_text()) if cache_f.exists() else {}
        if key in cache:
            return cache[key]
        try:
            rep = profiler.get(name).evaluate(cid, cfg, spec, self.cfg["deployment"].get("targets") or [])
        except Exception as e:                  # noqa: BLE001 - a profiler failure is unknown resources, not a crash
            rep = {"error": f"{type(e).__name__}: {e}"[:300]}
        if isinstance(spec.get("front_end"), dict):          # a profiler that does not cost the front end itself
            from . import frontend
            for r in rep.values():
                if isinstance(r, dict) and "frontend" not in r and ("ram_bytes" in r or "flash_bytes" in r):
                    frontend.add_estimate(r, spec["front_end"])
        cache[key] = rep
        cache_f.write_text(json.dumps(cache, default=str))
        return rep

    def objective_values(self, primary: float, resources: dict | None) -> list | None:
        """[primary, resource...] on the objective target (first deployment target); None when unknown."""
        vals = [primary]
        if len(self.objectives) == 1:
            return vals
        tg = (self.cfg["deployment"].get("targets") or [None])[0]
        rep = (resources or {}).get(tg) if tg else next((v for v in (resources or {}).values() if isinstance(v, dict)), None)
        for o in self.objectives[1:]:
            v = total(rep or {}, o)
            if v is None:
                return None
            vals.append(float(v))
        return vals

    def _spec(self, tid, cand, cfg, seeds, fidelity, stage, prune=None, extra=None) -> dict:
        e = self.cfg["execution"]
        dev = e["device"]
        if dev == "auto":
            dev = "cuda" if environment()["device"].get("cuda") else "cpu"
        return {"trial_id": tid, "study_dir": str(self.dir), "cfg": self.cfg, "candidate": cand, "config": cfg,
                "folds": json.loads((self.dir / "data" / "folds.json").read_text()), "seeds": seeds,
                "fidelity": fidelity, "stage": stage, "dev_data": str(self.dir / "data" / "dev.npz"),
                "budget": {"threads": e["cpu_threads_per_trial"], "device": dev,
                           # search trials end at the study budget once one has completed (a budget too tight
                           # for any fit still yields a model); the shortlist keeps its budget-adapted plan
                           "deadline": self._trial_deadline() if stage in SEARCH_STAGES and self._has_result()
                           else None,
                           "max_epochs": EPOCHS.get(self.cfg["search"]["preset"], 30),
                           "trial_seconds": self.cfg["search"]["trial_timeout_seconds"]},
                "prune": prune, **(extra or {})}

    def _executor(self):
        e = self.cfg["execution"]
        if e["backend"] == "inline":
            return InlineExecutor()
        return LocalExecutor(self.cfg["search"]["trial_timeout_seconds"], e["cpu_threads_per_trial"])

    def _lock(self):
        lk = self.dir / "coordinator.lock"
        if lk.exists():
            try:
                pid = int(lk.read_text())
                os.kill(pid, 0)
                if pid != os.getpid():
                    raise StudyError(f"another coordinator (pid {pid}) is running this study")
            except (ProcessLookupError, ValueError):
                pass                                    # stale lock of a dead coordinator
        lk.write_text(str(os.getpid()))
        return lk

    def _execute(self, ex, tid, cand, cfg, seeds, fidelity, stage, prune=None, extra=None) -> dict:
        self.store.update(tid, status="RUNNING", started=time.time())
        if self._prescreen_on():
            self.store.update(tid, resources=self.resources(cand, cfg))
        res = ex.run(self._spec(tid, cand, cfg, seeds, fidelity, stage, prune, extra))
        st = res.get("status", "FAILED")
        self.store.update(tid, status=st if st in TRIAL_STATES else "FAILED", reason=res.get("reason"), result=res,
                          finished=time.time())
        cb = getattr(self, "_on_trial", None)
        if cb:
            cb({"id": tid, "candidate": cand, "stage": stage, "status": st, "reason": res.get("reason"),
                "primary": res.get("primary"), "config": cfg})
        return res

    # -- search -------------------------------------------------------------------------------------------------
    def run(self, executor=None, stop=None, on_trial=None) -> dict:
        """Run (or resume) the search, the shortlist re-evaluation and the deployment profiling.
        on_trial(trial_row_dict) is called after every trial (progress, cancellation by setting `stop`)."""
        lk = self._lock()
        self._on_trial = on_trial
        try:
            return self._run(executor or self._executor(), stop)
        finally:
            lk.unlink(missing_ok=True)

    def _run(self, ex, stop) -> dict:
        if self.state() in ("COMPLETED", "CANCELLED"):
            return self.status()
        s = self.cfg["search"]
        self.store.set("state", "RUNNING")
        t_start = self.store.get("started") or time.time()
        self.store.set("started", t_start)
        deadline = t_start + s["max_wall_seconds"] + self.store.get("paused_seconds", 0)
        run_c, skip_c = self._candidates()
        done = {(t["candidate"], json.dumps(t["config"], sort_keys=True)) for t in self.store.trials()}
        for cid, why in skip_c:
            if (cid, "null") not in done and not any(t["candidate"] == cid and t["status"] == "SKIPPED" for t in self.store.trials()):
                self.store.add("registry", cid, None, [], 0, "SKIPPED", why)
        if not run_c:
            self.store.set("state", "FAILED")
            raise StudyError("no candidate can run on this study: " + "; ".join(f"{c}: {w}" for c, w in skip_c))
        seed0 = self.cfg["protocol"]["seeds"][:1]
        ctx = {"family": C.task_family(self.cfg["task"])}
        # resume: unfinished trials re-run under the same id (idempotent: same spec, same seeds)
        for t in self.store.trials():
            if t["status"] in ("QUEUED", "RUNNING"):
                self._execute(ex, t["id"], t["candidate"], t["config"], t["seeds"], t["fidelity"], t["stage"],
                              None, self._extra_of(t))
        rng = np.random.default_rng(int(s["seed"]))

        def n_search():
            return sum(1 for t in self.store.trials() if t["stage"] in SEARCH_STAGES and t["status"] != "SKIPPED")

        def first_folds():
            return [t["result"]["first_fold"] for t in self.store.trials()
                    if t["status"] == "COMPLETED" and t["stage"] in SEARCH_STAGES
                    and t["result"].get("first_fold") is not None]

        def prune_info():
            if s["scheduler"] == "asha":
                a = s["asha"]
                seen: dict = {}
                for t in self.store.trials():
                    for k, v in ((t["result"] or {}).get("rungs") or {}).items():
                        seen.setdefault(k, []).append(v)
                return {"asha": {"eta": a["eta"], "seen": seen,
                                 "rungs": asha_rungs(EPOCHS.get(s["preset"], 30), a["min_epochs"], a["eta"])}}
            ff = first_folds()
            return {"first_fold": ff} if s["scheduler"] == "median" and len(ff) >= 5 else None

        prescreen = self._prescreen_on()
        n_screened = [sum(1 for t in self.store.trials() if (t["reason"] or "").startswith("pre-screen"))]

        def screen(stage, c, cfg, ot=None):
            """N1: SAI profile before training; an infeasible configuration is SKIPPED, never trained."""
            if not prescreen:
                return True, None
            rep = self.resources(c.id, cfg)
            ok, viol, _ = self.feasibility(rep)
            if ok:
                return True, rep
            tid = self.store.add(stage, c.id, cfg, seed0, 1.0, "SKIPPED", "pre-screen: " + "; ".join(viol)[:300], optuna=ot)
            self.store.update(tid, resources=rep)
            n_screened[0] += 1
            cb = getattr(self, "_on_trial", None)
            if cb:
                cb({"id": tid, "candidate": c.id, "stage": stage, "status": "SKIPPED",
                    "reason": "pre-screen: " + "; ".join(viol)[:200], "primary": None, "config": cfg})
            return False, rep

        def budget_left():
            return (n_search() < s["max_trials"] and time.time() < deadline and not (stop and stop.is_set())
                    and n_screened[0] < 10 * s["max_trials"])

        # stage 1: fixed defaults, one per runnable candidate
        have = {(t["stage"], t["candidate"]) for t in self.store.trials()}
        for c in run_c:
            if ("defaults", c.id) in have:
                continue
            if not budget_left():
                break
            d = self.space(c).defaults(ctx)
            ok, _ = screen("defaults", c, d)
            if not ok:
                continue
            tid = self.store.add("defaults", c.id, d, seed0, 1.0)
            self._execute(ex, tid, c.id, d, seed0, 1.0, "defaults", prune_info() if s["scheduler"] == "asha" else None)
        # stage 1b: warm start from the portfolio of past studies (X6)
        if s.get("warm_start") and not any(t["stage"] == "warmstart" for t in self.store.trials()):
            from . import portfolio
            run_ids = {c.id for c in run_c}
            for sug in portfolio.suggest(self.portfolio_path(), self.meta_features(), int(s["warm_start"]),
                                         exclude_study=self.cfg["study"]):
                if sug["candidate"] not in run_ids or not budget_left():
                    continue
                c = registry.get(sug["candidate"])
                names = {p_.name for p_ in self.space(c).params}
                cfg_ = {**self.space(c).defaults(ctx), **{k: v for k, v in sug["config"].items() if k in names}}
                tried = {(t["candidate"], json.dumps(t["config"], sort_keys=True)) for t in self.store.trials()}
                if (c.id, json.dumps(cfg_, sort_keys=True)) in tried:      # e.g. a past winner that was the default
                    continue
                if self.space(c).valid(cfg_) or not screen("warmstart", c, cfg_)[0]:
                    continue
                tid = self.store.add("warmstart", c.id, cfg_, seed0, 1.0)
                self._execute(ex, tid, c.id, cfg_, seed0, 1.0, "warmstart")
        # focus: after the defaults, spend the search on the k most promising families (recorded, so a resumed
        # study samples from the same set); baselines and families without a default result are left out
        k_focus = int(s.get("focus") or 0)
        if k_focus and len(run_c) > k_focus:
            foc = self.store.get("focus")
            if foc is None:
                d_ = [t for t in self.store.trials() if t["stage"] == "defaults" and t["status"] == "COMPLETED"
                      and t["candidate"] not in registry.BASELINES and t["result"].get("primary") is not None
                      and (not self._prescreen_on() or self.feasibility(t["resources"])[0])]
                d_.sort(key=lambda t: t["result"]["primary"], reverse=not self.lower_better)
                foc = [t["candidate"] for t in d_[:k_focus]]
                self.store.set("focus", foc)
                if foc:
                    notes = self.store.get("notes", [])
                    self.store.set("notes", notes + [f"search focused on {', '.join(foc)} (best {k_focus} families "
                                                     "after the defaults; search.focus: 0 searches all)"])
            if foc:
                run_c = [c for c in run_c if c.id in foc]
        # stage 2: seeded random exploration (mandatory comparator); stage 3: TPE
        tpe = None
        if s["sampler"] == "tpe":
            try:
                import optuna
                optuna.logging.set_verbosity(optuna.logging.WARNING)
                dirs = ["minimize" if self.lower_better else "maximize"] + ["minimize"] * (len(self.objectives) - 1)
                cons = (lambda t: t.user_attrs.get("constraint", [0.0])) if prescreen else None
                if len(dirs) > 1 and s.get("mo_sampler") == "nsga2":
                    sampler = optuna.samplers.NSGAIISampler(seed=int(s["seed"]), constraints_func=cons)
                else:
                    sampler = optuna.samplers.TPESampler(seed=int(s["seed"]), constraints_func=cons)
                tpe = optuna.create_study(directions=dirs, sampler=sampler)
                self._replay_into_optuna(tpe)
            except ImportError:
                notes = self.store.get("notes", [])
                if "TPE requested but optuna is not installed: random search only" not in notes:
                    self.store.set("notes", notes + ["TPE requested but optuna is not installed: random search only"])
        n_random = sum(1 for t in self.store.trials() if t["stage"] == "random")
        par = max(1, int(self.cfg["execution"].get("parallel_trials", 1)))
        while budget_left():
            batch = []
            screened_before = n_screened[0]
            for _ in range(par):
                if n_search() + len(batch) >= s["max_trials"]:
                    break
                if s["sampler"] == "defaults":
                    break
                evo = s["sampler"] == "evolution"
                if (tpe is None and not evo) or n_random < s["startup_random_trials"] \
                        or (evo and not self._population(run_c)):
                    tried = {(t["candidate"], json.dumps(t["config"], sort_keys=True)) for t in self.store.trials()}
                    for _attempt in range(20):            # never re-run an identical configuration
                        c = run_c[int(rng.integers(len(run_c)))]
                        sp_ = self.space(c)
                        cfg = sp_.sample(rng, ctx=ctx) if sp_.params else {}
                        if (c.id, json.dumps(cfg, sort_keys=True)) not in tried:
                            break
                    else:
                        n_screened[0] += 1
                        n_random += 1
                        continue
                    stage, ot = "random", None
                    n_random += 1
                    if not screen(stage, c, cfg)[0]:
                        continue
                elif evo:                          # L1: regularized evolution (aging population, tournament)
                    ev = s["evolution"]
                    pop = self._population(run_c)[-int(ev["population"]):]
                    pick = rng.choice(len(pop), min(int(ev["tournament"]), len(pop)), replace=False)
                    parent = pop[int(pick[0])]
                    for j in pick[1:]:
                        if self._better(pop[int(j)]["result"]["primary"], parent["result"]["primary"]):
                            parent = pop[int(j)]
                    c = registry.get(parent["candidate"])
                    tried = {(t["candidate"], json.dumps(t["config"], sort_keys=True)) for t in self.store.trials()}
                    for _attempt in range(20):
                        cfg = self.space(c).mutate(parent["config"], rng, ctx)
                        if (c.id, json.dumps(cfg, sort_keys=True)) not in tried:
                            break
                    else:
                        n_screened[0] += 1
                        continue
                    stage, ot = "evolution", {"parent": parent["id"]}
                    if not screen(stage, c, cfg)[0]:
                        continue
                else:
                    import optuna
                    tr = tpe.ask()
                    cid = tr.suggest_categorical("candidate", [c.id for c in run_c])
                    c = registry.get(cid)
                    sp_ = self.space(c)
                    cfg = sp_.suggest(tr, cid, ctx) if sp_.params else {}
                    stage = "tpe"
                    ot = {"number": tr.number, "params": tr.params,
                          "distributions": {k: optuna.distributions.distribution_to_json(v)
                                            for k, v in tr.distributions.items()}}
                    batch_trial = tr
                    ok, rep = screen(stage, c, cfg, None)
                    if not ok:                     # tell the sampler: infeasible (constraint > 0), never trained
                        viol = self._violation(rep)
                        tr.set_user_attr("constraint", [viol])
                        worst = self._worst_values()
                        tpe.tell(tr, worst)
                        last = self.store.trials()[-1]
                        self.store.update(last["id"], optuna={**ot, "values": worst, "constraint": [viol], "state": "COMPLETE"})
                        continue
                    tr.set_user_attr("constraint", [0.0])
                fid, ext = 1.0, None
                if s["sampler"] == "evolution" and stage in ("random", "evolution"):
                    fid = float(s["evolution"]["fidelity"])      # train-short fidelity, the same for every member
                if s["scheduler"] == "freeze_thaw" and c.adapter == "deep":
                    fid = min(1.0, s["freeze_thaw"]["probe_epochs"] / EPOCHS.get(s["preset"], 30))
                    ext = {"probe": True} if fid < 1.0 else None
                tid = self.store.add(stage, c.id, cfg, seed0, fid, optuna=ot)
                batch.append((tid, c.id, cfg, stage, ot, batch_trial if stage == "tpe" else None, fid, ext))
            if not batch:
                if n_screened[0] > screened_before:   # every sample this round was screened out: sample again
                    continue
                break
            with ThreadPoolExecutor(max_workers=par) as pool:
                futs = [pool.submit(self._execute, ex, tid, cid, cfg, seed0, fid, stage, prune_info(), ext)
                        for tid, cid, cfg, stage, _, _, fid, ext in batch]
                results = [f.result() for f in futs]
            for (tid, cid, cfg, stage, ot, tr, _f, _e), res in zip(batch, results):
                if tr is not None:
                    import optuna
                    vals = None
                    if res.get("status") == "COMPLETED":
                        row = next(t for t in self.store.trials() if t["id"] == tid)
                        vals = self.objective_values(res["primary"], row["resources"])
                    if vals is not None:
                        tpe.tell(tr, vals if len(vals) > 1 else vals[0])
                        self.store.update(tid, optuna={**ot, "values": vals, "constraint": [0.0], "state": "COMPLETE"})
                    else:
                        st_ = optuna.trial.TrialState.PRUNED if res.get("status") == "PRUNED" and len(self.objectives) == 1 \
                            else optuna.trial.TrialState.FAIL
                        tpe.tell(tr, state=st_)
                        self.store.update(tid, optuna={**ot, "state": st_.name})
            if s["scheduler"] == "freeze_thaw":
                self._thaw(ex, seed0, budget_left)
        if s["scheduler"] == "freeze_thaw" and not (stop and stop.is_set()):
            self._thaw(ex, seed0, lambda: not (stop and stop.is_set()), force_min=1)
        # stage 4: shortlist re-evaluation across seeds (full budget); 5: distillation (X1); 6: ensembles (X2)
        if not (stop and stop.is_set()):
            self._shortlist(ex, stop)
            rem = self.remaining_seconds()
            if not (stop and stop.is_set()) and self.cfg["selection"].get("distill"):
                if rem is not None and rem < 0:
                    self.store.set("notes", self.store.get("notes", []) + ["budget: distillation skipped "
                                                                           "(search.total_seconds reached)"])
                else:
                    self._distill(ex, stop)
            if not (stop and stop.is_set()):
                self._profile()
            if not (stop and stop.is_set()) and self.cfg["selection"].get("ensemble"):
                self._ensemble()
        self._write_leaderboard()
        if not (stop and stop.is_set()) and self.cfg["search"].get("warm_start") is not None:
            self._record_portfolio()
        self.store.set("state", "COMPLETED" if not (stop and stop.is_set()) else "PAUSED")
        return self.status()

    def _extra_of(self, t) -> dict | None:
        """The role of a stored trial (probe, thaw, distilled student), so a resumed study re-runs it identically."""
        if t["stage"] in ("random", "tpe") and (t["fidelity"] or 1.0) < 1.0:
            return {"probe": True}
        if t["stage"] == "thaw":
            src = self.store.get("thaw_src", {}).get(str(t["id"]))
            return {"resume_from": str(self.dir / "trials" / str(src))} if src else None
        if t["stage"] == "distill":
            te = self.store.get("teacher_of", {}).get(str(t["id"]))
            return {"teacher": te} if te else None
        return None

    # -- freeze-thaw (X3) ------------------------------------------------------------------------------------------
    def _population(self, run_c) -> list:
        """Evolution population: completed random / evolution trials of runnable candidates, oldest first."""
        ids = {c.id for c in run_c}
        return [t for t in self.store.trials() if t["stage"] in ("random", "evolution") and t["status"] == "COMPLETED"
                and t["candidate"] in ids and t["result"].get("primary") is not None]

    def _thaw(self, ex, seed0, ok_fn, force_min: int = 0):
        from . import freeze_thaw
        s = self.cfg["search"]
        trials = {t["id"]: t for t in self.store.trials()}
        probes = [(tid, (t["result"] or {}).get("curve")) for tid, t in trials.items()
                  if t["status"] == "COMPLETED" and (t["result"] or {}).get("probe")]
        src = self.store.get("thaw_src", {})
        for pid in freeze_thaw.promote(probes, set(src.values()), int(s["freeze_thaw"]["eta"]),
                                       EPOCHS.get(s["preset"], 30), force_min):
            if not ok_fn():
                return
            pt = trials[pid]
            tid = self.store.add("thaw", pt["candidate"], pt["config"], seed0, 1.0)
            src[str(tid)] = pid
            self.store.set("thaw_src", src)
            self._execute(ex, tid, pt["candidate"], pt["config"], seed0, 1.0, "thaw", None,
                          {"resume_from": str(self.dir / "trials" / str(pid))})

    # -- distillation (X1) -----------------------------------------------------------------------------------------
    def _distill(self, ex, stop=None):
        """Teacher = the best shortlisted model (by the primary metric, whatever its resources); students = the best
        other shortlisted configuration of up to three candidates (deployable ones by default). Each fold refits
        the teacher on that fold's training part, so no validation label reaches the student."""
        d = self.cfg["selection"]["distill"]
        rows = [r for r in self.leaderboard() if r["stage"] == "shortlist"]
        if len(rows) < 2:
            return
        sign = 1 if self.lower_better else -1
        teacher = min(rows, key=lambda r: sign * r["primary"])
        tdone = {(t["candidate"], json.dumps(t["config"], sort_keys=True)) for t in self.store.trials()
                 if t["stage"] == "distill"}
        prof = self.cfg["deployment"].get("profiler")
        cls = C.task_family(self.cfg["task"]) == "classification"
        seen, students = set(), []                 # a smaller configuration of the teacher's family may be a student
        for r in rows:
            c = registry.get(r["candidate"])
            if r["trial"] == teacher["trial"] or r["candidate"] in seen or c.adapter == "foundation" \
                    or (cls and c.adapter != "deep"):
                continue
            if d["students"] == "deployable":
                if not r["feasible"] or (prof == "sai" and not self._deploy(c.id).get("sai")):
                    continue
            elif isinstance(d["students"], list) and r["candidate"] not in d["students"]:
                continue
            seen.add(r["candidate"])
            students.append(r)
        te = {"candidate": teacher["candidate"], "config": teacher["config"], "trial": teacher["trial"],
              "alpha": d["alpha"], "temperature": d["temperature"]}
        tof = self.store.get("teacher_of", {})
        for r in students[:3]:
            if stop and stop.is_set():
                return
            if (r["candidate"], json.dumps(r["config"], sort_keys=True)) in tdone:
                continue
            tid = self.store.add("distill", r["candidate"], r["config"], r["seeds"], 1.0)
            tof[str(tid)] = te
            self.store.set("teacher_of", tof)
            self._execute(ex, tid, r["candidate"], r["config"], r["seeds"], 1.0, "distill", None, {"teacher": te})

    # -- ensembles (X2) --------------------------------------------------------------------------------------------
    def _ensemble(self):
        from . import ensemble as E
        from . import profiler as PR
        if any(t["stage"] == "ensemble" for t in self.store.trials()):
            return
        notes = self.store.get("notes", [])

        def note(msg):
            self.store.set("notes", notes + [msg])
        rows = [r for r in self.leaderboard() if r["stage"] in ("shortlist", "distill")]
        if len(rows) < 2:
            return note("ensemble: fewer than two leaderboard models")
        fe_key = lambda r: (lambda f: (f["window"], f["decimate"]))(preprocess.front_end(self.cfg, r["config"]))  # noqa: E731
        k0 = fe_key(rows[0])
        rows = [r for r in rows if fe_key(r) == k0]
        oofs = {}
        for r in rows:
            f = self.dir / "trials" / str(r["trial"]) / "predictions_dev.json"
            if f.exists():
                oofs[r["trial"]] = E.load_oof(f, "pred_int8" if str(r.get("metric_basis", "")).startswith("int8") else "pred")
        if len(oofs) < 2:
            return note("ensemble: fewer than two models share the front end and have out-of-fold predictions")
        ids = sorted(set.intersection(*[set(o) for o in oofs.values()]), key=lambda k: (str(k[0]), str(k[1])))
        if not ids:
            return note("ensemble: the models' out-of-fold predictions share no (seed, example)")
        first = next(iter(oofs.values()))
        meta = json.loads((self.dir / "data" / "dev.npz.json").read_text())
        n_cls = len(meta["classes"])
        y = np.asarray([first[i][1] for i in ids])
        if n_cls:
            y = y.astype(np.int64)
        rul = self.primary == "rul_score" or "rul" in str(self.cfg["data"].get("target", "")).lower()
        task = self.cfg["task"]
        preds = {tid: np.asarray([o[i][0] for i in ids], np.float64) for tid, o in oofs.items()}
        cells = np.asarray([[str(k[0]), str(first[k][3])] for k in ids], dtype=object)
        score, cell_idx = E.cell_score(lambda p, i: M.value(M.compute(task, y[i], p, n_cls, rul), self.primary), cells)
        res_by = {r["trial"]: r["resources"] for r in rows}
        prof = PR.get(self.cfg["deployment"].get("profiler")) if self.cfg["deployment"].get("profiler") else None
        cons = self.cfg.get("constraints") or {}
        feasible = (lambda ms: self.feasibility(E.combine([res_by[m] for m in ms], prof))[0]) if cons else None
        en = self.cfg["selection"]["ensemble"]
        out = E.caruana(preds, y, score, self._better, en["size"], en["max_members"], feasible)
        if len(out["weights"]) < 2:
            return note("ensemble: greedy selection kept a single model (no blend improved the primary metric "
                        "within the constraints)")
        w = out["weights"]
        blend = sum(preds[m] * c for m, c in w.items()) / sum(w.values())
        folds = np.asarray([first[i][3] for i in ids])
        per_fold = [M.value(M.compute(task, y[i], blend[i], n_cls, rul), self.primary) for i in cell_idx]
        per_fold = [v for v in per_fold if v is not None]
        groups = [first[i][2] for i in ids]
        g = groups if groups and groups[0] is not None else None
        pg = M.per_group(task, y.tolist(), blend, g, self.primary, n_cls, rul)
        lb = {r["trial"]: r for r in rows}
        members = [{"trial": m, "candidate": lb[m]["candidate"], "config": lb[m]["config"], "weight": c}
                   for m, c in sorted(w.items(), key=lambda kv: -kv[1])]
        tid = self.store.add("ensemble", "ensemble", {"members": members}, sorted({k[0] for k in ids}), 1.0,
                             "COMPLETED")
        tdir = self.dir / "trials" / str(tid)
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "predictions_dev.json").write_text(json.dumps(
            {"id": [k[1] for k in ids], "y": y.tolist(), "pred": blend.tolist(), "group": groups, "fold": folds.tolist(),
             "seed": [k[0] for k in ids], "time": [first[i][4] for i in ids]}, default=float))
        basis = {str(lb[m].get("metric_basis", "float")) for m in w}
        res = {"status": "COMPLETED", "primary": out["primary"], "primary_std": float(np.std(per_fold)) if per_fold else 0.0,
               "metric_basis": "blend of out-of-fold predictions (" + ", ".join(sorted(basis)) + ")",
               "seeds": sorted({k[0] for k in ids}), "folds": len({k[3] for k in (first[i] for i in ids)}),
               "per_group": pg, "cells": len(per_fold),
               "worst_group": M.worst_group(pg, self.primary, self.lower_better) if pg else None,
               "history": out["history"], "n_examples": len(ids),
               "cost": {"wall_s": sum(((lb[m].get("cost") or {}).get("wall_s") or 0) for m in w)}}
        self.store.update(tid, result=res, resources=E.combine([res_by[m] for m in w], prof), finished=time.time())

    def explain(self, advisor: str | None = None) -> str:
        """A plain-language reading of the development results (never the sealed test) by an advisor."""
        from . import advisor as AD
        lb = self.leaderboard()
        s = {"task": self.cfg["task"], "primary_metric": self.primary, "skipped": self.status()["skipped"],
             "leaderboard": [{k: r.get(k) for k in ("candidate", "primary", "primary_std", "worst_group", "feasible",
                                                    "violations", "metric_basis", "stage")} for r in lb[:8]]}
        return AD.get(advisor or self.cfg["search"].get("advisor") or "heuristic").explain(s)

    # -- portfolio (X6) --------------------------------------------------------------------------------------------
    def portfolio_path(self) -> Path:
        return Path(self.cfg["search"].get("portfolio") or (self.dir.parent / "portfolio.json"))

    def meta_features(self) -> dict:
        from . import portfolio
        return portfolio.meta_features(json.loads((self.dir / "dataset_manifest.json").read_text()), self.input_spec(),
                                       self.cfg)

    def _record_portfolio(self):
        from . import portfolio
        best: dict = {}
        for r in self.leaderboard():
            if r.get("candidate") == "ensemble" or not r.get("feasible", True):
                continue
            if r["candidate"] not in best:
                best[r["candidate"]] = {"candidate": r["candidate"], "config": r["config"], "primary": r["primary"]}
        top = list(best.values())[:5]
        if top:
            portfolio.record(self.portfolio_path(), self.cfg["study"], self.meta_features(), top, self.primary,
                             self.lower_better)

    def _violation(self, rep) -> float:
        """Relative amount by which a profile exceeds the constraints (unknown = 1.0): the sampler's constraint."""
        cons = self.cfg.get("constraints") or {}
        keymap = {"max_ram_bytes": "ram_bytes", "max_flash_bytes": "flash_bytes", "max_latency_ms": "latency_ms",
                  "max_params": "params"}
        best = None
        for tgt, r in (rep or {}).items():
            if not isinstance(r, dict):
                continue
            v = 0.0
            for ck, lim in cons.items():
                x = total(r, keymap[ck])
                v += 1.0 if x is None else max(0.0, (x - lim) / max(lim, 1e-9))
            best = v if best is None else min(best, v)
        return 1.0 if best is None else max(best, 1e-6)

    def _worst_values(self) -> list:
        """Objective values reported for an untrained infeasible trial (the constraint marks it infeasible)."""
        prim = 1e9 if self.lower_better else -1e9
        return [prim] + [1e12] * (len(self.objectives) - 1) if len(self.objectives) > 1 else prim

    def _replay_into_optuna(self, tpe):
        import optuna
        for t in self.store.trials():
            o = t["optuna"]
            if t["stage"] != "tpe" or not o or "distributions" not in o:
                continue
            dists = {k: optuna.distributions.json_to_distribution(v) for k, v in o["distributions"].items()}
            attrs = {"constraint": o.get("constraint", [0.0])}
            if o.get("values") is not None:
                v = o["values"]
                kw = {"values": v} if isinstance(v, list) and len(self.objectives) > 1 else {"value": v[0] if isinstance(v, list) else v}
                tpe.add_trial(optuna.trial.create_trial(params=o["params"], distributions=dists, user_attrs=attrs, **kw))
            elif t["status"] in ("PRUNED", "FAILED", "COMPLETED"):
                tpe.add_trial(optuna.trial.create_trial(params=o["params"], distributions=dists, user_attrs=attrs,
                                                        state=optuna.trial.TrialState.FAIL))

    def _ranked_search(self) -> list[dict]:
        rows = [t for t in self.store.trials() if t["status"] == "COMPLETED" and t["stage"] in SEARCH_STAGES
                and not (t["result"] or {}).get("probe")]
        best: dict = {}
        for t in rows:
            k = (t["candidate"], json.dumps(t["config"], sort_keys=True))
            if k not in best or self._better(t["result"]["primary"], best[k]["result"]["primary"]):
                best[k] = t
        return sorted(best.values(), key=lambda t: t["result"]["primary"], reverse=not self.lower_better)

    def _better(self, a, b):
        return a < b if self.lower_better else a > b

    def _shortlist(self, ex, stop=None):
        k = int(self.cfg["selection"]["shortlist"])
        seeds = self.cfg["protocol"]["seeds"]
        if len(seeds) == 1:
            seeds = [seeds[0], seeds[0] + 1, seeds[0] + 2]
        have = {(t["candidate"], json.dumps(t["config"], sort_keys=True)) for t in self.store.trials()
                if t["stage"] == "shortlist" and t["status"] in ("COMPLETED", "FAILED")}
        ranked = self._ranked_search()
        if self._prescreen_on():
            ranked = [t for t in ranked if self.feasibility(t["resources"])[0]]
        if len(self.objectives) > 1:
            pts = [(t, self.objective_values(t["result"]["primary"], t["resources"])) for t in ranked]
            pts = [(t, v) for t, v in pts if v is not None]
            front = [t for t, v in pts if not any(self._dominates(w, v) for _, w in pts)]
            ranked = front + [t for t in ranked if t not in front]
            k = max(k, min(len(front), 2 * k))
        todo = [t for t in ranked[:k] if (t["candidate"], json.dumps(t["config"], sort_keys=True)) not in have]
        if self.cfg["search"].get("total_seconds") and todo:
            todo, seeds = self._fit_budget(todo, seeds)
        for t in todo:
            if stop and stop.is_set():
                return
            tid = self.store.add("shortlist", t["candidate"], t["config"], seeds, 1.0)
            self._execute(ex, tid, t["candidate"], t["config"], seeds, 1.0, "shortlist")

    def _has_result(self) -> bool:
        return any(t["status"] == "COMPLETED" and t["stage"] in SEARCH_STAGES for t in self.store.trials())

    def _trial_deadline(self) -> float | None:
        """Absolute time by which a trial must end under the whole-study budget (a 3x per-fit reserve is kept for the
        shortlist, refit and sealed test only once the search is over; during the search, the search deadline)."""
        total = self.cfg["search"].get("total_seconds")
        if not total:
            return None
        start = self.store.get("started") or time.time()
        paused = self.store.get("paused_seconds", 0)
        return start + float(total) + paused

    def remaining_seconds(self) -> float | None:
        total = self.cfg["search"].get("total_seconds")
        if not total:
            return None
        start = self.store.get("started") or time.time()
        return start + float(total) + self.store.get("paused_seconds", 0) - time.time()

    def _fit_cost(self, t) -> float:
        """Seconds for one model fit of a search trial's configuration (its measured wall time per fold x seed)."""
        r = t["result"] or {}
        fits = max(1, int(r.get("folds") or 1) * len(r.get("seeds") or [1]))
        return float((r.get("cost") or {}).get("wall_s") or 1.0) / fits / max(float(t.get("fidelity") or 1.0), 0.05)

    def _fit_budget(self, todo: list, seeds: list) -> tuple[list, list]:
        """Whole-study budget (search.total_seconds): keep the shortlist re-evaluation, the refit and the sealed test
        inside it. Fewer seeds first, then fewer shortlist entries; the best configuration is always re-evaluated
        (with one seed when nothing else fits). Every adaptation is recorded as a note."""
        left = self.remaining_seconds()
        folds = len(json.loads((self.dir / "data" / "folds.json").read_text()))
        cost = [self._fit_cost(t) for t in todo]
        reserve = 3.0 * max(cost)                    # refit on all development data + sealed-test scoring
        notes = self.store.get("notes", [])
        for n_seeds in (len(seeds), 1):
            keep, spent = [], 0.0
            for t, c in zip(todo, cost):              # in rank order: never skip a better configuration
                need = c * folds * n_seeds * 1.2
                if spent + need + reserve > left:
                    break
                keep.append(t)
                spent += need
            if keep:
                break
        if not keep:
            keep, n_seeds = todo[:1], 1
            self.store.set("notes", notes + [f"budget: {left:.0f} s left before the shortlist; the best configuration "
                                             "is re-evaluated with one seed anyway (the study will exceed "
                                             "search.total_seconds)"])
        elif n_seeds < len(seeds) or len(keep) < len(todo):
            self.store.set("notes", notes + [f"budget: shortlist {len(keep)} of {len(todo)} configurations with "
                                             f"{n_seeds} seed(s) to stay within search.total_seconds"])
        return keep, seeds[:n_seeds]

    def input_spec(self, cfg: dict | None = None) -> dict:
        """What the deployed model reads: kind, channels and *effective* window (after the searched window and
        decimation of this configuration), outputs."""
        meta = json.loads((self.dir / "data" / "dev.npz.json").read_text())
        out = {"kind": meta["kind"], "features": meta["features"], "n_out": len(meta["classes"]) or 1,
               "task": meta["task"]}
        cfg = cfg or {}
        if meta["kind"] == "sequence_windows":
            with np.load(self.dir / "data" / "dev.npz") as z:
                out["channels"], T = int(z["windows"].shape[1]), int(z["windows"].shape[2])
            W = int(cfg.get("window") or T)
        elif meta["kind"] == "image":
            with np.load(self.dir / "data" / "dev.npz") as z:
                out["channels"], out["height"], out["width"] = (int(v) for v in z["windows"].shape[1:])
            W = None
        elif meta["kind"] == "sequence_long":
            out["channels"] = len(meta["features"])
            W = int(cfg.get("window") or self.cfg["data"]["window"])
        else:
            W = None
        if W:
            out["raw_window"], out["decimate"] = W, int(cfg.get("decimate") or 1)
            out["window"] = W // out["decimate"]
        if meta["task"] == "anomaly_detection":
            out["n_out"] = (out.get("channels") or len(meta["features"])) * (
                out["height"] * out["width"] if out.get("height") else (out.get("window") or 1))
            out["autoencoder"] = True
        if meta["kind"] == "series":
            from .forecasting import settings
            fs = settings(self.cfg)
            out.update(channels=1 + len(self.cfg["data"].get("past_covariates") or []),
                       window=int(cfg.get("window") or fs["context"]), horizon=fs["horizon"], n_out=fs["horizon"])
        return out

    def _profile(self):
        name = self.cfg["deployment"].get("profiler")
        if not name:
            return
        for t in self.store.trials():
            if t["stage"] not in ("shortlist", "distill") or t["status"] != "COMPLETED" or t["resources"]:
                continue
            self.store.update(t["id"], resources=self.resources(t["candidate"], t["config"]))

    # -- selection ----------------------------------------------------------------------------------------------
    def feasibility(self, resources: dict | None) -> tuple[bool, list[str], dict]:
        cons = self.cfg.get("constraints") or {}
        need_fit = self.cfg["deployment"].get("require_board_fit", True)
        reports_ = {k: v for k, v in (resources or {}).items() if isinstance(v, dict) and k != "error"}
        if self.cfg["deployment"].get("deployable_only") and reports_ and \
                all(r.get("status") == "unsupported" for r in reports_.values()):
            # deployable models only, and the deployment path refuses this configuration (e.g. more inputs than the
            # compiler takes): not a candidate for selection, whatever its score
            return False, [f"unsupported on {t}: {r.get('reason') or 'no reason given'}"[:200]
                           for t, r in reports_.items()], {}
        if not cons:
            # a profiler that says whether the plan fits the board (SAI: AI arena / ROM) makes that a hard limit
            fit_info = {t: r["fits_board"] for t, r in reports_.items() if "fits_board" in r}
            if need_fit and fit_info:
                ok_t = [t for t, f in fit_info.items() if f]
                if ok_t:
                    return True, [], {"target": ok_t[0]}
                return False, [f"does not fit the board on {t}" for t in fit_info], {}
            return True, [], {}
        keymap = {"max_ram_bytes": "ram_bytes", "max_flash_bytes": "flash_bytes", "max_latency_ms": "latency_ms",
                  "max_params": "params"}
        reports = {k: v for k, v in (resources or {}).items() if isinstance(v, dict) and k != "error"}
        best_target, best_viol = None, None
        for tgt, rep in reports.items():
            viol = []
            for ck, lim in cons.items():
                v = total(rep, keymap[ck])
                if v is None:
                    viol.append(f"{ck}: unknown on {tgt}")
                elif v > lim:
                    viol.append(f"{ck}: {v} > {lim} on {tgt}")
            if need_fit and rep.get("fits_board") is False:
                viol.append(f"does not fit the board on {tgt}")
            if best_viol is None or len(viol) < len(best_viol):
                best_target, best_viol = tgt, viol
        if best_viol is None:
            return False, ["resources unknown (no deployment profile)"], {}
        return not best_viol, best_viol, {"target": best_target}

    def _deploy(self, cid: str, config: dict | None = None) -> dict:
        if cid == "ensemble":                      # deployable when every member is: several models, one input
            ds_ = [self._deploy(m["candidate"]) for m in (config or {}).get("members", [])]
            return {"sai": "multimodel" if ds_ and all(d.get("sai") for d in ds_) else None,
                    "members": [d.get("sai") for d in ds_]}
        meta = json.loads((self.dir / "data" / "dev.npz.json").read_text())
        c = registry.get(cid)
        kind = meta["kind"] if meta["kind"] in ("tabular", "series", "image") else "sequence"
        return dict(c.deploy) if registry.deployable(c, kind) else {**c.deploy, "sai": None}

    def leaderboard(self) -> list[dict]:
        rows = []
        for t in self.store.trials():
            if t["status"] != "COMPLETED" or t["stage"] not in LEADER_STAGES:
                continue
            r = t["result"]
            ok, viol, info = self.feasibility(t["resources"])
            extra_ = {}
            if t["stage"] == "distill":
                extra_["teacher"] = {"candidate": r["teacher"]["candidate"], "trial": r["teacher"].get("trial")}
            if t["stage"] == "ensemble":
                extra_["members"] = t["config"]["members"]
            rows.append({"trial": t["id"], "candidate": t["candidate"], "config": t["config"], "stage": t["stage"],
                         "primary": r["primary"], "primary_std": r["primary_std"], "worst_group": r.get("worst_group"),
                         "primary_float": r.get("primary_float"), "primary_int8": r.get("primary_int8"),
                         "primary_int4": r.get("primary_int4"), "primary_robust": r.get("primary_robust"),
                         "augmented": r.get("augmented"),
                         "metric_basis": r.get("metric_basis", "float"),
                         "seeds": r["seeds"], "folds": r["folds"], "cost": r.get("cost"), "feasible": ok,
                         "violations": viol, "resources": t["resources"],
                         "deploy": self._deploy(t["candidate"], t["config"]),
                         "objectives": self.objective_values(r["primary"], t["resources"]), **info, **extra_})
        if not rows:                              # no shortlist yet (interrupted early): search trials, marked as such
            for t in self._ranked_search():
                r = t["result"]
                rows.append({"trial": t["id"], "candidate": t["candidate"], "config": t["config"], "stage": t["stage"],
                             "primary": r["primary"], "primary_std": r["primary_std"],
                             "worst_group": r.get("worst_group"), "seeds": r["seeds"], "folds": r["folds"],
                             "cost": r.get("cost"), "feasible": not self.cfg.get("constraints"),
                             "violations": [] if not self.cfg.get("constraints") else ["not profiled"],
                             "resources": None, "deploy": self._deploy(t["candidate"])})
        sign = 1 if self.lower_better else -1
        wg = lambda r: (sign * r["worst_group"]) if r.get("worst_group") is not None else float("inf")    # noqa: E731
        cost = lambda r: (r.get("cost") or {}).get("wall_s") or float("inf")                              # noqa: E731
        rows.sort(key=lambda r: (not r["feasible"], sign * r["primary"], wg(r), cost(r), r["candidate"]))
        for i, r in enumerate(rows):
            r["rank"] = i + 1
        # Pareto front among feasible rows with known objectives (N2); the declared pick rule marks one row
        pts = [r for r in rows if r["feasible"] and r.get("objectives") is not None]
        for r in rows:
            r["pareto"] = r in pts and not any(self._dominates(o["objectives"], r["objectives"]) for o in pts if o is not r)
        pick = self._pick(rows)
        for r in rows:
            r["pick"] = pick is not None and r["trial"] == pick["trial"]
        return rows

    def _dominates(self, a: list, b: list) -> bool:
        """a dominates b (primary in its direction, resources minimized)."""
        if a is None or b is None:
            return False
        sa = [(-x if (i == 0 and not self.lower_better) else x) for i, x in enumerate(a)]
        sb = [(-x if (i == 0 and not self.lower_better) else x) for i, x in enumerate(b)]
        return all(x <= y for x, y in zip(sa, sb)) and any(x < y for x, y in zip(sa, sb))

    def _pick(self, rows: list):
        feas = [r for r in rows if r["feasible"]]
        if not feas:
            return None
        if self.cfg["selection"].get("pick") != "pareto_knee" or len(self.objectives) == 1:
            return feas[0]
        front = [r for r in feas if r.get("pareto")]
        if not front:
            return feas[0]
        V = np.array([[(-x if (i == 0 and not self.lower_better) else x) for i, x in enumerate(r["objectives"])]
                      for r in front], np.float64)
        lo, hi = V.min(0), V.max(0)
        N = (V - lo) / np.where(hi - lo > 0, hi - lo, 1.0)
        return front[int(np.argmin(np.sqrt((N ** 2).sum(1))))]      # knee: closest to the utopia point

    def _write_leaderboard(self):
        lb = self.leaderboard()
        (self.dir / "leaderboard.json").write_text(json.dumps(lb, indent=1, default=float))
        with open(self.dir / "leaderboard.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["rank", "trial", "candidate", "primary", "primary_std", "worst_group", "feasible", "sai", "config"])
            for r in lb:
                w.writerow([r["rank"], r["trial"], r["candidate"], r["primary"], r["primary_std"], r["worst_group"],
                            r["feasible"], r["deploy"].get("sai"), json.dumps(r["config"])])

    def status(self) -> dict:
        tr = self.store.trials()
        from collections import Counter
        return {"study": self.cfg["study"], "state": self.state(), "task": self.cfg["task"], "primary": self.primary,
                "trials": dict(Counter(t["status"] for t in tr)), "stages": dict(Counter(t["stage"] for t in tr)),
                "notes": self.store.get("notes", []), "frozen": (self.dir / "selection_manifest.json").exists(),
                "test_opened": (self.dir / "final_test_metrics.json").exists(),
                "skipped": [{"candidate": t["candidate"], "reason": t["reason"]} for t in tr if t["status"] == "SKIPPED"]}

    # -- freeze & refit -----------------------------------------------------------------------------------------
    def freeze(self, trial_id: int | None = None) -> dict:
        if (self.dir / "selection_manifest.json").exists():
            return json.loads((self.dir / "selection_manifest.json").read_text())
        lb = self.leaderboard()
        if not lb:
            raise StudyError("nothing to freeze: no completed trial")
        pick = next((r for r in lb if r["trial"] == trial_id), None) if trial_id else (self._pick(lb) or lb[0])
        if not pick:
            raise StudyError(f"trial {trial_id} is not on the leaderboard")
        if not pick["feasible"]:
            raise StudyError(f"trial {pick['trial']} violates constraints ({'; '.join(pick['violations'])}); "
                             "no feasible model to freeze")
        t = next(x for x in self.store.trials() if x["id"] == pick["trial"])
        ds = load_subset(self.dir / "data" / "dev.npz")
        if pick["candidate"] == "ensemble":
            return self._freeze_ensemble(pick, t, ds)
        cand = registry.get(pick["candidate"])
        if self.cfg["task"] == "forecasting":
            return self._freeze_forecast(pick, t, cand, ds)
        ex = preprocess.build(ds, np.arange(ds.n), self.cfg, pick["config"])
        fe = preprocess.front_end(self.cfg, pick["config"])
        if fe["input_format"] == "int16":         # the device's int16 scale ships with the model
            fe["input_scale"] = preprocess.input_scale(self.cfg, ds)
        anom = self.cfg["task"] == "anomaly_detection"
        cal_part = None
        if anom:                                   # fit on normal development data; hold normal data out for the threshold
            from .trial import _split_normals, _subset
            fit_idx, cal_idx = _split_normals(ex, float(self.cfg["anomaly"].get("calibration_fraction", 0.25)),
                                              int(self.cfg["protocol"]["seeds"][0]))
            cal_part, ex = _subset(ex, cal_idx), _subset(ex, fit_idx)
        teacher = t["result"].get("teacher")
        info, meta = {}, {}
        if self.cfg["selection"]["refit"]:
            fdir = self.dir / "final"
            if fdir.exists():
                shutil.rmtree(fdir)
            ad, pipe, info, meta, recipe = self._refit(cand, pick["config"], t, ds, ex, fe, fdir, teacher)
        else:
            pipe = preprocess.Pipeline(view_of(cand, ds.kind), fe["bands"], fe.get("stft")).fit(ex)
            ad, recipe = make_adapter(cand, ds, self.cfg), {}
        if anom:
            recipe["fit_on"] = "all development rows (normal only; held-out normals set the threshold)"
        calib = self._calibration(t, ds, ad, pipe, cal_part, cand)
        man = {"frozen_at": time.time(), "trial": pick["trial"], "candidate": pick["candidate"],
               "config": pick["config"], "config_hash": C.digest(pick["config"]), "seeds": pick["seeds"],
               "primary_metric": self.primary, "dev_primary": pick["primary"], "dev_primary_std": pick["primary_std"],
               "refit": recipe if self.cfg["selection"]["refit"] else None, "fit": info,
               "model_sha256": meta.get("sha256") if self.cfg["selection"]["refit"] else None,
               "threshold_policy": ("argmax of temperature-scaled probabilities" if ds.classification else
                                    f"score > conformal threshold at false-alarm rate {self.cfg['calibration']['anomaly_far']}"
                                    if anom else None),
               "metric_basis": pick.get("metric_basis"), "dev_primary_float": pick.get("primary_float"),
               "dev_primary_int8": pick.get("primary_int8"), "pick_rule": self.cfg["selection"].get("pick"),
               "objectives": self.objectives, "pareto": pick.get("pareto"),
               "calibration": calib, "ensemble": None, "deploy": self._deploy(cand.id), "distilled_from": teacher,
               "dataset_sha256": json.loads((self.dir / "dataset_manifest.json").read_text())["source"]["sha256"],
               "split_hash": json.loads((self.dir / "splits.json").read_text())["hash"],
               "config_digest": self.store.get("config_digest"), "resources": pick.get("resources")}
        (self.dir / "selection_manifest.json").write_text(json.dumps(man, indent=1, default=float))
        return man

    def _refit(self, cand, config, t, ds, ex, fe, fdir: Path, teacher=None):
        """Fit one configuration on all development examples (fixed epochs: the trial's median best epoch) and save
        it with its pipeline under fdir. A distilled student first refits its teacher on the same examples."""
        from .trial import augmented, augmenting
        if augmenting(self.cfg, config) and self.cfg["task"] != "anomaly_detection":
            ex = augmented(ex, self.cfg, int(self.cfg["protocol"]["seeds"][0]))
        pipe = preprocess.Pipeline(view_of(cand, ds.kind), fe["bands"], fe.get("stft")).fit(ex)
        ad = make_adapter(cand, ds, self.cfg)
        seed = int(self.cfg["protocol"]["seeds"][0])
        epochs = t["result"].get("best_epoch") or EPOCHS.get(self.cfg["search"]["preset"], 30)
        q = self.cfg.get("quantization") or {}
        threads = self.cfg["execution"]["cpu_threads_per_trial"]
        recipe = {"fit_on": "all development rows", "seed": seed, "epochs": epochs, "early_stopping": False,
                  "front_end": fe, "quantization": q.get("mode") if quantizable(cand) else "none (classical model, float)",
                  "pipeline": "fold-local pipeline refitted on all development rows"}
        Xf = pipe.transform(ex)
        budget = {"seed": seed, "epochs": epochs, "patience": 10 ** 6, "threads": threads,
                  "qat_epochs": int(q.get("qat_epochs", 3)) if q.get("mode") == "qat" and quantizable(cand) else 0}
        y = ex.y
        if teacher:
            tc = registry.get(teacher["candidate"])
            tt = next((x for x in self.store.trials() if x["id"] == teacher.get("trial")), None)
            tcfg = {**teacher["config"], **{k: config[k] for k in ("window", "decimate", "bands") if k in config}}
            tpipe = preprocess.Pipeline(view_of(tc, ds.kind), fe["bands"], fe.get("stft")).fit(ex)
            tad = make_adapter(tc, ds, self.cfg)
            tep = ((tt or {}).get("result") or {}).get("best_epoch") or epochs
            tad.fit((tpipe.transform(ex), ex.y), None, tcfg, {"seed": seed, "epochs": tep, "patience": 10 ** 6,
                                                              "threads": threads}, None)
            tp = tad.predict(tpipe.transform(ex), output_kind="auto")
            if ds.classification:
                budget.update(soft_targets=tp, kd_alpha=teacher["alpha"], kd_temperature=teacher["temperature"])
            else:
                y = (1 - teacher["alpha"]) * np.asarray(ex.y, np.float64) + teacher["alpha"] * tp
            recipe["distillation"] = {"teacher": teacher["candidate"], "alpha": teacher["alpha"],
                                      "temperature": teacher["temperature"] if ds.classification else None,
                                      "teacher_epochs": tep}
        info = ad.fit((Xf, y), None, config, budget, None)
        meta = ad.save(fdir / "model")
        (fdir / "pipeline.json").write_text(json.dumps({"view": pipe.view, "bands": pipe.bands, "state": pipe.state,
                                                        "front_end": fe}))
        np.save(fdir / "int8_calibration_inputs.npy", Xf[:int(q.get("calibration_examples", 256))])
        return ad, pipe, info, meta, recipe

    def _freeze_ensemble(self, pick, t, ds) -> dict:
        from .adapters.base import file_hash
        if not self.cfg["selection"]["refit"]:
            raise StudyError("an ensemble needs selection.refit: true")
        members = t["config"]["members"]
        fdir = self.dir / "final"
        if fdir.exists():
            shutil.rmtree(fdir)
        ex = preprocess.build(ds, np.arange(ds.n), self.cfg, members[0]["config"])
        trials = {x["id"]: x for x in self.store.trials()}
        out = []
        for i, m in enumerate(members):
            mt = trials[m["trial"]]
            cand = registry.get(m["candidate"])
            _, _, info, meta, recipe = self._refit(cand, m["config"], mt, ds, ex, preprocess.front_end(self.cfg, m["config"]),
                                                   fdir / "members" / str(i), mt["result"].get("teacher"))
            out.append({**m, "dir": f"members/{i}", "sha256": meta["sha256"], "refit": recipe})
        (fdir / "pipeline.json").write_text(json.dumps({"view": "ensemble", "state": {}}))
        (fdir / "ensemble.json").write_text(json.dumps({"members": out}, indent=1, default=float))
        calib = self._calibration(t, ds, None, None, None, None)
        man = {"frozen_at": time.time(), "trial": pick["trial"], "candidate": "ensemble", "config": members[0]["config"],
               "config_hash": C.digest(t["config"]), "seeds": pick["seeds"], "primary_metric": self.primary,
               "dev_primary": pick["primary"], "dev_primary_std": pick["primary_std"],
               "refit": {"fit_on": "all development rows, every member"}, "fit": {},
               "model_sha256": file_hash(fdir / "ensemble.json"), "metric_basis": pick.get("metric_basis"),
               "threshold_policy": "argmax of the weighted mean of member probabilities" if ds.classification else None,
               "pick_rule": self.cfg["selection"].get("pick"), "objectives": self.objectives, "pareto": pick.get("pareto"),
               "calibration": calib, "deploy": self._deploy("ensemble", t["config"]),
               "ensemble": {"rule": "greedy forward selection with replacement on out-of-fold predictions (Caruana 2004)",
                            "members": out, "history": t["result"].get("history")},
               "dataset_sha256": json.loads((self.dir / "dataset_manifest.json").read_text())["source"]["sha256"],
               "split_hash": json.loads((self.dir / "splits.json").read_text())["hash"],
               "config_digest": self.store.get("config_digest"), "resources": pick.get("resources")}
        (self.dir / "selection_manifest.json").write_text(json.dumps(man, indent=1, default=float))
        return man

    def _freeze_forecast(self, pick, t, cand, ds) -> dict:
        from . import forecasting
        seed = int(self.cfg["protocol"]["seeds"][0])
        ad = forecasting.make(cand, self.cfg)
        b = forecasting.examples(ds, self.cfg, np.arange(ds.n), None, pick["config"], train=True)
        info = ad.fit(b, None, pick["config"], {"seed": seed, "epochs": t["result"].get("best_epoch")
                                                or EPOCHS.get(self.cfg["search"]["preset"], 30),
                                                "threads": self.cfg["execution"]["cpu_threads_per_trial"]}) or {}
        fdir = self.dir / "final"
        if fdir.exists():
            shutil.rmtree(fdir)
        meta = ad.save(fdir / "model")
        (fdir / "pipeline.json").write_text(json.dumps({"view": "series", "state": {}}))
        anomaly = None
        if cand.id == "ets_bank":                 # alarms from the one-step error, threshold on development data
            from . import online
            hist = [ds.target[r].astype(np.float64) for r in forecasting.series_index(ds).values()]
            res = online.bank_residuals(hist, ad.model)
            anomaly = online.alarm_threshold([np.abs(r) for r in res],
                                             float(self.cfg["calibration"].get("anomaly_far", 0.01)))
            anomaly["score"] = "|y - one-step forecast of the best member| / its running mean absolute error"
            anomaly["cusum"] = online.change_threshold(
                res, float(self.cfg["calibration"].get("change_per_1000", 1.0)),
                float(self.cfg["calibration"].get("change_k", 1.0)))
        f = self.dir / "trials" / str(t["id"]) / "predictions_dev.json"
        cal = None
        if f.exists():
            R = np.asarray(json.loads(f.read_text())["abs_residuals"], np.float64)
            if len(R):
                cal = forecasting.conformal(R, float(self.cfg["calibration"]["alpha"]))
        man = {"frozen_at": time.time(), "trial": pick["trial"], "candidate": pick["candidate"], "config": pick["config"],
               "config_hash": C.digest(pick["config"]), "seeds": pick["seeds"], "primary_metric": self.primary,
               "dev_primary": pick["primary"], "dev_primary_std": pick["primary_std"], "metric_basis": "float",
               "refit": {"fit_on": "all development history (sliding windows)", "seed": seed}, "fit": info,
               "model_sha256": meta.get("sha256"), "calibration": cal, "anomaly": anomaly,
               "threshold_policy": ("anomaly alarm: score > conformal threshold at false-alarm rate "
                                    f"{anomaly['far']}") if anomaly and anomaly.get("threshold") else None,
               "ensemble": None,
               "deploy": self._deploy(cand.id), "pick_rule": self.cfg["selection"].get("pick"),
               "objectives": self.objectives, "forecast": forecasting.settings(self.cfg),
               "dataset_sha256": json.loads((self.dir / "dataset_manifest.json").read_text())["source"]["sha256"],
               "split_hash": json.loads((self.dir / "splits.json").read_text())["hash"],
               "config_digest": self.store.get("config_digest"), "resources": pick.get("resources")}
        (self.dir / "selection_manifest.json").write_text(json.dumps(man, indent=1, default=float))
        return man

    def _calibration(self, t, ds, ad, pipe, cal_part, cand) -> dict | None:
        """N7: calibration constants from out-of-fold predictions of the frozen configuration (classification,
        regression) or held-out normal data (anomaly threshold), on the INT8 twin when INT8 is the selection basis."""
        from . import calibration as CAL
        c = self.cfg["calibration"]
        use_q = (self.cfg.get("quantization") or {}).get("select_on") == "int8" and quantizable(cand) \
            and (self.cfg.get("quantization") or {}).get("mode") != "none"
        if self.cfg["task"] == "anomaly_detection":
            if not self.cfg["selection"]["refit"] or cal_part is None:
                return None
            Xc = pipe.transform(cal_part)
            out = CAL.anomaly_threshold(ad.predict(Xc), float(c["anomaly_far"]))
            if use_q:
                from .adapters.quant import int8_copy
                qa, _ = int8_copy(ad, np.load(self.dir / "final" / "int8_calibration_inputs.npy"))
                out["threshold_int8"] = CAL.anomaly_threshold(qa.predict(Xc), float(c["anomaly_far"]))["threshold"]
            return out
        f = self.dir / "trials" / str(t["id"]) / "predictions_dev.json"
        if not f.exists():
            return None
        oof = json.loads(f.read_text())
        key = "pred_int8" if use_q and oof.get("pred_int8") else "pred"
        seed0 = oof["seed"][0] if oof["seed"] else None
        m = np.array([s_ == seed0 for s_ in oof["seed"]])          # one prediction per example (first seed)
        y = np.asarray(oof["y"])[m]
        pred = np.asarray(oof[key], np.float64)[m]
        groups = np.asarray(oof["group"], dtype=object)[m] if oof["group"] and oof["group"][0] is not None else None
        if ds.classification:
            if c["classification"] == "none":
                return None
            out = CAL.classification(pred, y.astype(np.int64), groups)
        else:
            out = CAL.regression(np.abs(y.astype(np.float64) - pred), float(c["alpha"]), float(c["adaptive_gamma"]), groups)
        out["basis"] = "int8" if key == "pred_int8" else "float"
        return out

    def _final(self):
        man = json.loads((self.dir / "selection_manifest.json").read_text())
        meta_ds = json.loads((self.dir / "data" / "dev.npz.json").read_text())
        from .adapters.base import file_hash, read_meta
        if man.get("ensemble"):
            from .ensemble import EnsembleModel, Passthrough
            if file_hash(self.dir / "final" / "ensemble.json") != man["model_sha256"]:
                raise StudyError("the final ensemble does not match the frozen selection manifest")
            mem = []
            for m_ in man["ensemble"]["members"]:
                mdir = self.dir / "final" / m_["dir"]
                if read_meta(mdir / "model")["sha256"] != m_["sha256"]:
                    raise StudyError(f"ensemble member {m_['dir']} does not match the frozen selection manifest")
                ad = self._adapter_for(registry.get(m_["candidate"]), meta_ds)
                ad.load(mdir / "model")
                p = json.loads((mdir / "pipeline.json").read_text())
                pipe = preprocess.Pipeline(p["view"], p.get("bands", 4))
                pipe.state = p["state"]
                mem.append((ad, pipe, float(m_["weight"])))
            return man, None, EnsembleModel(mem), Passthrough()
        cand = registry.get(man["candidate"])
        mdir = self.dir / "final" / "model"
        m = read_meta(mdir)
        if m["sha256"] != man["model_sha256"]:
            raise StudyError("the final model does not match the frozen selection manifest")
        ad = self._adapter_for(cand, meta_ds)
        ad.load(mdir)
        p = json.loads((self.dir / "final" / "pipeline.json").read_text())
        pipe = preprocess.Pipeline(p["view"], p.get("bands", 4))
        pipe.state = p["state"]
        return man, cand, ad, pipe

    def _adapter_for(self, cand, meta_ds):
        if meta_ds["task"] == "forecasting":
            from . import forecasting
            ad = forecasting.make(cand, self.cfg)
        elif cand.adapter == "classical":
            from .adapters.classical import ClassicalAdapter
            ad = ClassicalAdapter(cand.family, meta_ds["task"].endswith("classification"), len(meta_ds["classes"]))
        elif cand.adapter == "custom":
            from .plugins import make_custom
            ad = make_custom(cand, task=meta_ds["task"], n_classes=len(meta_ds["classes"]),
                             classification=meta_ds["task"].endswith("classification"),
                             causal=bool(self.cfg["protocol"].get("causal", True)))
        elif cand.adapter == "foundation":
            from .adapters.foundation import FoundationAdapter
            ad = FoundationAdapter(cand.family, meta_ds["task"].endswith("classification"), len(meta_ds["classes"]))
        elif cand.adapter == "anomaly":
            from .adapters.anomaly import ClassicalAnomaly
            ad = ClassicalAnomaly(cand.family)
        elif cand.adapter == "anomaly_ae":
            from .adapters.anomaly import AEAnomaly
            ad = AEAnomaly()
        elif cand.adapter == "rocket":
            from .adapters.rocket import RocketAdapter
            ad = RocketAdapter(meta_ds["task"].endswith("classification"), len(meta_ds["classes"]), cand.family)
        elif cand.adapter == "pretrained_anomaly":
            from .adapters.pretrained_anomaly import PretrainedAnomaly
            ad = PretrainedAnomaly(cand.family)
        else:
            from .adapters.deep import DeepAdapter
            ad = DeepAdapter(cand.family, meta_ds["task"].endswith("classification"), len(meta_ds["classes"]))
        return ad

    # -- sealed test ----------------------------------------------------------------------------------------------
    def evaluate_sealed(self) -> dict:
        if not (self.dir / "selection_manifest.json").exists():
            raise StudyError("freeze the selection first; the test set opens only for a frozen selection")
        out = self.dir / "final_test_metrics.json"
        if out.exists():
            raise StudyError("the sealed test set was already used for this study; a new evaluation is a new "
                             "(exploratory) study and cannot reuse this test as independent confirmation")
        if not self.cfg["selection"]["refit"]:
            raise StudyError("evaluation needs the refitted final model (selection.refit: true)")
        man, cand, ad, pipe = self._final()
        from . import calibration as CAL
        ds = load_subset(self.dir / "sealed" / "test.npz")
        if self.cfg["task"] == "forecasting":
            from . import forecasting
            ev = forecasting.evaluate(load_subset(self.dir / "data" / "dev.npz"), ds, self.cfg, ad, man["config"],
                                      man.get("calibration"), man.get("anomaly"))
            prim = M.value(ev["metrics"], self.primary)
            res = {"opened_at": time.time(), "selection": man["trial"], "candidate": man["candidate"], "n": ev["n"],
                   "metrics": ev["metrics"], "primary": prim, "metric_basis": "float", "dev_primary": man["dev_primary"],
                   "generalization_gap": (prim - man["dev_primary"]) if prim is not None else None,
                   "per_group": ev["per_group"], "worst_group": None, "bootstrap_by_group": None,
                   "anomaly": ev.get("anomaly")}
            out.write_text(json.dumps(res, indent=1, default=float))
            (self.dir / "predictions_test.json").write_text(json.dumps({"id": ev["ids"], "pred": ev["pred"]}, default=float))
            self.write_report(res)
            return res
        ex = preprocess.build(ds, np.arange(ds.n), self.cfg, man["config"])
        if not len(ex):
            raise StudyError("the test partition produced no examples")
        X = pipe.transform(ex)
        pred = ad.predict(X, output_kind="auto")
        q = self.cfg.get("quantization") or {}
        pred_q = None
        if q.get("mode", "none") != "none" and quantizable(cand):
            from .adapters.quant import int8_copy
            qa, _ = int8_copy(ad, np.load(self.dir / "final" / "int8_calibration_inputs.npy"))
            pred_q = qa.predict(X, output_kind="auto")
        rul = self.primary == "rul_score" or "rul" in str(self.cfg["data"].get("target", "")).lower()
        n_cls = len(ds.classes)
        cal = man.get("calibration") or {}
        use_q = man.get("metric_basis", "float").startswith("int8") and pred_q is not None
        task = self.cfg["task"]
        extra = {}
        if task == "anomaly_detection":
            kw = dict(groups=ex.groups, times=ex.times, debounce=int(self.cfg["anomaly"].get("debounce", 1)),
                      tolerance=int(self.cfg["anomaly"].get("tolerance", 0)), step_seconds=self.cfg["data"].get("step_seconds"))
            m = M.anomaly(ex.y, pred, cal.get("threshold", float("inf")), **kw)
            if pred_q is not None:
                extra["int8"] = M.anomaly(ex.y, pred_q, cal.get("threshold_int8", cal.get("threshold", float("inf"))), **kw)
            pg = {}
        else:
            m = M.compute(task, ex.y, pred, n_cls, rul)
            if pred_q is not None:
                extra["int8"] = {k: v for k, v in M.compute(task, ex.y, pred_q, n_cls, rul).items() if k != "confusion"}
            pg = M.per_group(task, ex.y, pred_q if use_q else pred, ex.groups, self.primary, n_cls, rul)
            base = pred_q if use_q else pred
            if ds.classification and cal.get("temperature"):
                pc = CAL.apply_temperature(base, cal["temperature"])
                extra["calibration"] = {"temperature": cal["temperature"], "ece_raw": CAL.ece(base, ex.y),
                                        "ece_calibrated": CAL.ece(pc, ex.y),
                                        "log_loss_raw": M.value(M.compute(task, ex.y, base, n_cls), "log_loss"),
                                        "log_loss_calibrated": M.value(M.compute(task, ex.y, pc, n_cls), "log_loss")}
            elif not ds.classification and cal.get("q") is not None:
                extra["intervals"] = CAL.evaluate_intervals(ex.y, base, cal, ex.groups, ex.times)
        prim = M.value(extra["int8"], self.primary) if use_q else M.value(m, self.primary)
        rb = self.cfg.get("robustness") or {}
        if rb.get("enabled", True) and len(ex):    # L5: shift tests in this same (single) opening
            from . import robustness as RB
            RB.resolve(self.cfg)
            names = rb.get("perturbations") or (RB.DEFAULT + RB.registered())
            if task == "anomaly_detection":
                sc = lambda p: M.value(M.anomaly(ex.y, p, cal.get("threshold", float("inf")), **kw), self.primary)  # noqa: E731
            else:
                sc = lambda p: M.value(M.compute(task, ex.y, p, n_cls, rul), self.primary)                      # noqa: E731
            rr = RB.run(ex, lambda e: ad.predict(pipe.transform(e), output_kind="auto"), sc, names,
                        int(self.cfg["protocol"]["seeds"][0]))
            base = M.value(m, self.primary)
            extra["robustness"] = {"basis": "float", "clean": base, "perturbed": rr,
                                   "delta": {k: (v - base) if isinstance(v, (int, float)) and base is not None else None
                                             for k, v in rr.items()}}
        res = {"opened_at": time.time(), "selection": man["trial"], "candidate": man["candidate"], "n": len(ex),
               "metrics": m, "primary": prim, "metric_basis": "int8 (simulated)" if use_q else "float",
               "primary_float": M.value(m, self.primary), "dev_primary": man["dev_primary"],
               "generalization_gap": (prim - man["dev_primary"]) if prim is not None else None,
               "per_group": pg, "worst_group": M.worst_group(pg, self.primary, self.lower_better) if pg else None,
               "bootstrap_by_group": M.group_bootstrap(task, ex.y, pred_q if use_q else pred, ex.groups, self.primary, n_cls, rul)
               if task != "anomaly_detection" else None,
               "classes": ds.classes, **extra}
        out.write_text(json.dumps(res, indent=1, default=float))
        (self.dir / "predictions_test.json").write_text(json.dumps(
            {"id": ex.ids.tolist(), "y": np.asarray(ex.y).tolist(), "pred": pred.tolist()}, default=float))
        self.write_report(res)
        return res

    # -- inference -------------------------------------------------------------------------------------------------
    def predict(self, X=None, columns: dict | None = None, proba: bool = False) -> dict:
        """Predictions of the frozen, refitted model on new data (no labels needed). Classification: labels (and
        temperature-calibrated probabilities with proba=True); regression: values (and conformal intervals);
        anomaly: scores and alarms at the frozen threshold."""
        man, cand, ad, pipe = self._final()
        meta = json.loads((self.dir / "data" / "dev.npz.json").read_text())
        task = self.cfg["task"]
        if task == "forecasting":                  # columns hold recent history; forecast the next horizon per series
            from . import forecasting
            cols = {k: D._as_column(v) for k, v in (columns or {}).items()}
            if not cols:
                raise StudyError("forecasting predict() takes columns (recent history of each series)")
            ds = D._from_columns(task, cols, self.cfg["data"])
            b = forecasting.Batch(*(_last_context(ds, self.cfg, man["config"])))
            point, quant = ad.predict(b)
            res = {"series": b.series, "point": point.tolist()}
            if quant is not None:
                res["quantiles"] = quant.tolist()
            elif (man.get("calibration") or {}).get("q_by_horizon"):
                qh = np.asarray(man["calibration"]["q_by_horizon"])
                res["interval"] = np.stack([point - qh, point + qh], -1).tolist()
            return res
        if columns is not None:
            cols = {k: D._as_column(v) for k, v in columns.items()}
            tgt = self.cfg["data"].get("target")
            n = len(next(iter(cols.values())))
            if tgt and tgt not in cols:                # labels are not needed to predict
                cols[tgt] = np.array([meta["classes"][0] if meta["classes"] else 0] * n, dtype=object)
            ds = D._from_columns(task, cols, self.cfg["data"])
        else:
            X = np.asarray(X)
            y = np.zeros(len(X), np.int64) if meta["classes"] else np.zeros(len(X))
            h = {"X": X, "y": y}
            if meta["classes"]:
                h["classes"] = meta["classes"]
            ds = D._from_handle(task, h)
        ex = preprocess.build(ds, np.arange(ds.n), self.cfg, man["config"])
        out = ad.predict(pipe.transform(ex), output_kind="auto")
        cal = man.get("calibration") or {}
        res = {"ids": ex.ids.tolist(), "groups": ex.groups.tolist() if ex.groups is not None else None}
        if task == "anomaly_detection":
            thr = cal.get("threshold", float("inf"))
            res.update(score=out.tolist(), alarm=(out > thr).tolist(), threshold=thr)
        elif meta["classes"]:
            from . import calibration as CAL
            p = CAL.apply_temperature(out, cal["temperature"]) if cal.get("temperature") else out
            res["label"] = [meta["classes"][int(i)] for i in p.argmax(1)]
            if proba:
                res["proba"] = p.tolist()
                res["classes"] = meta["classes"]
        else:
            res["value"] = out.tolist()
            if cal.get("q") is not None:
                res["interval"] = [[float(v - cal["q"]), float(v + cal["q"])] for v in out]
        return res

    # -- reports --------------------------------------------------------------------------------------------------
    def write_report(self, test: dict | None = None):
        from . import report
        report.write(self, test)

    # -- export -----------------------------------------------------------------------------------------------------
    def export(self, fmt: str = "onnx", tolerance: float = 1e-4) -> dict:
        if not ((self.dir / "final" / "model").exists() or (self.dir / "final" / "ensemble.json").exists()):
            raise StudyError("freeze (with refit) before exporting")
        man, cand, ad, pipe = self._final()
        out = self.dir / "export"
        out.mkdir(exist_ok=True)
        (out / "preprocessing.json").write_text(json.dumps({"view": pipe.view, "state": pipe.state}, indent=1))
        if man.get("calibration"):                 # N7 constants travel with every export
            (out / "calibration.json").write_text(json.dumps(man["calibration"], indent=1, default=float))
        if fmt == "native":
            shutil.copytree(self.dir / "final", out / "native", dirs_exist_ok=True)
            return {"format": "native", "path": str(out / "native")}
        if fmt == "c":                             # on-device forecasters: the engine's C runtime
            if cand is None or not cand.deploy.get("c"):
                raise StudyError("C export is for on-device forecasters (ets_online, theta_online)")
            from . import cexport
            return cexport.forecast(self, man, cand, ad, out)
        if fmt != "onnx":
            raise StudyError("export formats: onnx, native, c")
        if cand is None:
            raise StudyError("an ensemble exports natively (use --format native): one model file per member")
        if cand.adapter in ("anomaly", "forecast", "foundation", "custom", "pretrained_anomaly", "rocket"):
            raise StudyError(f"{cand.id} exports natively only (use --format native); ONNX for it is ongoing")
        ds = load_subset(self.dir / "data" / "dev.npz")
        ex = preprocess.build(ds, np.arange(min(ds.n, 4000)), self.cfg, man["config"])
        X = pipe.transform(ex)[:64]
        if cand.adapter in ("deep", "anomaly_ae"):
            path = ad.export_onnx(out / "model.onnx")
            import onnxruntime as ort
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            ref = ad.net(__import__("torch").tensor(X)).detach().numpy()
            got = sess.run(None, {"x": X.astype(np.float32)})[0]
        elif cand.adapter in ("anomaly", "forecast", "foundation", "custom", "pretrained_anomaly", "rocket"):
            raise StudyError(f"{cand.id} exports natively only (use --format native); ONNX for it is ongoing")
        else:
            try:
                from skl2onnx import to_onnx
            except ImportError:
                raise StudyError("ONNX export of classical models needs skl2onnx (ongoing: not installed here); "
                                 "use --format native") from None
            onx = to_onnx(ad.model, X[:1].astype(np.float32))
            path = out / "model.onnx"
            path.write_bytes(onx.SerializeToString())
            import onnxruntime as ort
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            outs = sess.run(None, {sess.get_inputs()[0].name: X.astype(np.float32)})
            got = np.asarray(outs[-1] if ds.classification else outs[0], np.float64)
            if ds.classification and got.dtype == object:
                got = np.array([[d[k] for k in sorted(d)] for d in outs[-1]])
            ref = ad.predict(X)
        diff = float(np.max(np.abs(np.asarray(got, np.float64).reshape(len(X), -1) - np.asarray(ref, np.float64).reshape(len(X), -1))))
        rep = {"format": "onnx", "path": str(path), "parity_max_abs_diff": diff, "tolerance": tolerance,
               "parity_inputs": int(len(X)), "verified": diff <= tolerance,
               "note": "inputs are the preprocessed model inputs; preprocessing.json holds the fold-local pipeline"}
        (out / "export_report.json").write_text(json.dumps(rep, indent=1))
        if not rep["verified"]:
            raise StudyError(f"exported model differs from the native one by {diff:g} > {tolerance:g}")
        return rep

    # -- replay -----------------------------------------------------------------------------------------------------
    def replay(self, trial_id: int, tolerance: float = 1e-4) -> dict:
        t = next((x for x in self.store.trials() if x["id"] == trial_id), None)
        if not t or t["status"] != "COMPLETED":
            raise StudyError(f"trial {trial_id} is not a completed trial")
        spec = self._spec(f"replay-{trial_id}", t["candidate"], t["config"], t["seeds"], t["fidelity"], t["stage"])
        res = run_trial(spec)
        a, b = t["result"]["primary"], res.get("primary")
        ok = b is not None and abs(a - b) <= tolerance * max(1.0, abs(a))
        shutil.rmtree(self.dir / "trials" / f"replay-{trial_id}", ignore_errors=True)
        return {"trial": trial_id, "recorded": a, "replayed": b, "tolerance": tolerance, "reproduced": ok}


def _last_context(ds, cfg, trial_cfg):
    """Forecast inputs from the end of each series' history (future covariates must extend H steps past it)."""
    from . import forecasting
    fs = forecasting.settings(cfg)
    L = int((trial_cfg or {}).get("window") or fs["context"])
    H = fs["horizon"]
    pc = list(cfg["data"].get("past_covariates") or [])
    fc = list(cfg["data"].get("future_covariates") or [])
    Y, P, Fu, O, S, ids, ser = [], [], [], [], [], [], []
    for e, r in forecasting.series_index(ds).items():
        y = ds.target[r].astype(np.float32)
        hist = r[:len(r) - (H if fc else 0)]           # with future covariates, the last H rows carry only them
        yh = ds.target[hist].astype(np.float32)
        if len(hist) < L:
            raise StudyError(f"series {e}: {len(hist)} steps of history, the model needs {L}")
        Y.append(yh[-L:]); O.append(np.zeros(H, np.float32)); S.append(yh)
        P.append(forecasting._cov(ds, pc, hist[-L:])); Fu.append(forecasting._cov(ds, fc, r[len(hist):len(hist) + H]))
        ids.append(f"{e}|{ds.time[hist[-1]]:g}"); ser.append(e)
        del y
    return np.stack(Y), np.stack(P), np.stack(Fu), np.stack(O), S, ids, ser


def open_study(root: str | Path, study_id: str) -> Study:
    return Study(Path(root) / study_id)
