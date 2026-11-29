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
from .trial import load_subset, make_adapter, run_trial, save_subset, view_of

STATES = ("CREATED", "RUNNING", "PAUSED", "COMPLETED", "FAILED", "CANCELLED")
TRIAL_STATES = ("QUEUED", "RUNNING", "PRUNED", "COMPLETED", "FAILED", "SKIPPED", "CANCELLED")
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
        try:
            p.wait(timeout=self.timeout)
        except subprocess.TimeoutExpired:
            import signal
            try:
                os.killpg(p.pid, signal.SIGTERM)
                p.wait(timeout=10)
            except Exception:                   # noqa: BLE001
                os.killpg(p.pid, signal.SIGKILL)
            return {"status": "FAILED", "reason": f"timeout after {self.timeout:.0f} s (process group terminated)"}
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
        sp = protocol.plan(ds, cfg["protocol"], man)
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
        kind = "tabular" if meta["kind"] == "tabular" else "sequence"
        ids = [c.id for c in registry.CANDIDATES] if self.cfg["models"] == "auto" else self.cfg["models"]
        run, skip = [], []
        for cid in ids:
            try:
                c = registry.get(cid)
            except KeyError as e:
                skip.append((cid, str(e).strip("'\"")))
                continue
            why = registry.compatible(c, self.cfg["task"], kind, self.cfg["deployment"].get("deployable_only"))
            (skip.append((c.id, why)) if why else run.append(c))
        return run, skip

    def _spec(self, tid, cand, cfg, seeds, fidelity, stage, prune=None) -> dict:
        e = self.cfg["execution"]
        dev = e["device"]
        if dev == "auto":
            dev = "cuda" if environment()["device"].get("cuda") else "cpu"
        return {"trial_id": tid, "study_dir": str(self.dir), "cfg": self.cfg, "candidate": cand, "config": cfg,
                "folds": json.loads((self.dir / "data" / "folds.json").read_text()), "seeds": seeds,
                "fidelity": fidelity, "stage": stage, "dev_data": str(self.dir / "data" / "dev.npz"),
                "budget": {"threads": e["cpu_threads_per_trial"], "device": dev,
                           "max_epochs": EPOCHS.get(self.cfg["search"]["preset"], 30),
                           "trial_seconds": self.cfg["search"]["trial_timeout_seconds"]},
                "prune": prune}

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

    def _execute(self, ex, tid, cand, cfg, seeds, fidelity, stage, prune=None) -> dict:
        self.store.update(tid, status="RUNNING", started=time.time())
        res = ex.run(self._spec(tid, cand, cfg, seeds, fidelity, stage, prune))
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
                self._execute(ex, t["id"], t["candidate"], t["config"], t["seeds"], t["fidelity"], t["stage"])
        rng = np.random.default_rng(int(s["seed"]))

        def n_search():
            return sum(1 for t in self.store.trials() if t["stage"] in ("defaults", "random", "tpe")
                       and t["status"] != "SKIPPED")

        def budget_left():
            return n_search() < s["max_trials"] and time.time() < deadline and not (stop and stop.is_set())

        def first_folds():
            return [t["result"]["first_fold"] for t in self.store.trials()
                    if t["status"] == "COMPLETED" and t["stage"] in ("defaults", "random", "tpe")
                    and t["result"].get("first_fold") is not None]

        def prune_info():
            ff = first_folds()
            return {"first_fold": ff} if s["scheduler"] == "median" and len(ff) >= 5 else None

        # stage 1: fixed defaults, one per runnable candidate
        have = {(t["stage"], t["candidate"]) for t in self.store.trials()}
        for c in run_c:
            if ("defaults", c.id) in have:
                continue
            if not budget_left():
                break
            d = c.space.defaults(ctx)
            tid = self.store.add("defaults", c.id, d, seed0, 1.0)
            self._execute(ex, tid, c.id, d, seed0, 1.0, "defaults")
        # stage 2: seeded random exploration (mandatory comparator); stage 3: TPE
        tpe = None
        if s["sampler"] == "tpe":
            try:
                import optuna
                optuna.logging.set_verbosity(optuna.logging.WARNING)
                tpe = optuna.create_study(direction="minimize" if self.lower_better else "maximize",
                                          sampler=optuna.samplers.TPESampler(seed=int(s["seed"])))
                self._replay_into_optuna(tpe)
            except ImportError:
                notes = self.store.get("notes", [])
                if "TPE requested but optuna is not installed: random search only" not in notes:
                    self.store.set("notes", notes + ["TPE requested but optuna is not installed: random search only"])
        n_random = sum(1 for t in self.store.trials() if t["stage"] == "random")
        par = max(1, int(self.cfg["execution"].get("parallel_trials", 1)))
        while budget_left():
            batch = []
            for _ in range(par):
                if n_search() + len(batch) >= s["max_trials"]:
                    break
                if s["sampler"] == "defaults":
                    break
                if tpe is None or n_random < s["startup_random_trials"]:
                    c = run_c[int(rng.integers(len(run_c)))]
                    cfg = c.space.sample(rng, ctx=ctx) if c.space.params else {}
                    stage, ot = "random", None
                    n_random += 1
                else:
                    import optuna
                    tr = tpe.ask()
                    cid = tr.suggest_categorical("candidate", [c.id for c in run_c])
                    c = registry.get(cid)
                    cfg = c.space.suggest(tr, cid, ctx) if c.space.params else {}
                    stage = "tpe"
                    ot = {"number": tr.number, "params": tr.params,
                          "distributions": {k: optuna.distributions.distribution_to_json(v)
                                            for k, v in tr.distributions.items()}}
                    batch_trial = tr
                tid = self.store.add(stage, c.id, cfg, seed0, 1.0, optuna=ot)
                batch.append((tid, c.id, cfg, stage, ot, batch_trial if stage == "tpe" else None))
            if not batch:
                break
            with ThreadPoolExecutor(max_workers=par) as pool:
                futs = [pool.submit(self._execute, ex, tid, cid, cfg, seed0, 1.0, stage, prune_info())
                        for tid, cid, cfg, stage, _, _ in batch]
                results = [f.result() for f in futs]
            for (tid, cid, cfg, stage, ot, tr), res in zip(batch, results):
                if tr is not None:
                    import optuna
                    if res.get("status") == "COMPLETED":
                        tpe.tell(tr, res["primary"])
                    elif res.get("status") == "PRUNED":
                        tpe.tell(tr, state=optuna.trial.TrialState.PRUNED)
                    else:
                        tpe.tell(tr, state=optuna.trial.TrialState.FAIL)
        # stage 4: shortlist re-evaluation across seeds (full budget)
        if not (stop and stop.is_set()):
            self._shortlist(ex, stop)
            if not (stop and stop.is_set()):
                self._profile()
        self._write_leaderboard()
        self.store.set("state", "COMPLETED" if not (stop and stop.is_set()) else "PAUSED")
        return self.status()

    def _replay_into_optuna(self, tpe):
        import optuna
        for t in self.store.trials():
            if t["stage"] != "tpe" or not t["optuna"] or t["status"] not in ("COMPLETED", "PRUNED", "FAILED"):
                continue
            o = t["optuna"]
            dists = {k: optuna.distributions.json_to_distribution(v) for k, v in o["distributions"].items()}
            if t["status"] == "COMPLETED":
                tpe.add_trial(optuna.trial.create_trial(params=o["params"], distributions=dists, value=t["result"]["primary"]))
            else:
                tpe.add_trial(optuna.trial.create_trial(params=o["params"], distributions=dists,
                                                        state=optuna.trial.TrialState.PRUNED if t["status"] == "PRUNED"
                                                        else optuna.trial.TrialState.FAIL))

    def _ranked_search(self) -> list[dict]:
        rows = [t for t in self.store.trials() if t["status"] == "COMPLETED" and t["stage"] in ("defaults", "random", "tpe")]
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
        for t in self._ranked_search()[:k]:
            key = (t["candidate"], json.dumps(t["config"], sort_keys=True))
            if key in have:
                continue
            if stop and stop.is_set():
                return
            tid = self.store.add("shortlist", t["candidate"], t["config"], seeds, 1.0)
            self._execute(ex, tid, t["candidate"], t["config"], seeds, 1.0, "shortlist")

    def input_spec(self) -> dict:
        meta = json.loads((self.dir / "data" / "dev.npz.json").read_text())
        out = {"kind": meta["kind"], "features": meta["features"], "n_out": len(meta["classes"]) or 1,
               "task": meta["task"]}
        if meta["kind"] == "sequence_windows":
            with np.load(self.dir / "data" / "dev.npz") as z:
                out["channels"], out["window"] = int(z["windows"].shape[1]), int(z["windows"].shape[2])
        elif meta["kind"] == "sequence_long":
            out["channels"], out["window"] = len(meta["features"]), int(self.cfg["data"]["window"])
        return out

    def _profile(self):
        name = self.cfg["deployment"].get("profiler")
        if not name:
            return
        prof = profiler.get(name)
        spec = self.input_spec()
        for t in self.store.trials():
            if t["stage"] != "shortlist" or t["status"] != "COMPLETED" or t["resources"]:
                continue
            try:
                rep = prof.evaluate(t["candidate"], t["config"], {**spec, "params": t["result"].get("cost", {}).get("params")},
                                    self.cfg["deployment"].get("targets") or [])
            except Exception as e:              # noqa: BLE001 - a profiler failure is unknown resources, not a crash
                rep = {"error": f"{type(e).__name__}: {e}"[:300]}
            self.store.update(t["id"], resources=rep)

    # -- selection ----------------------------------------------------------------------------------------------
    def feasibility(self, resources: dict | None) -> tuple[bool, list[str], dict]:
        cons = self.cfg.get("constraints") or {}
        if not cons:
            return True, [], {}
        keymap = {"max_ram_bytes": "ram_bytes", "max_flash_bytes": "flash_bytes", "max_latency_ms": "latency_ms",
                  "max_params": "params"}
        reports = {k: v for k, v in (resources or {}).items() if isinstance(v, dict) and k != "error"}
        best_target, best_viol = None, None
        for tgt, rep in reports.items():
            viol = []
            for ck, lim in cons.items():
                v = rep.get(keymap[ck])
                if v is None:
                    viol.append(f"{ck}: unknown on {tgt}")
                elif v > lim:
                    viol.append(f"{ck}: {v} > {lim} on {tgt}")
            if best_viol is None or len(viol) < len(best_viol):
                best_target, best_viol = tgt, viol
        if best_viol is None:
            return False, ["resources unknown (no deployment profile)"], {}
        return not best_viol, best_viol, {"target": best_target}

    def _deploy(self, cid: str) -> dict:
        meta = json.loads((self.dir / "data" / "dev.npz.json").read_text())
        c = registry.get(cid)
        kind = "tabular" if meta["kind"] == "tabular" else "sequence"
        return dict(c.deploy) if registry.deployable(c, kind) else {**c.deploy, "sai": None}

    def leaderboard(self) -> list[dict]:
        rows = []
        for t in self.store.trials():
            if t["status"] != "COMPLETED" or t["stage"] != "shortlist":
                continue
            r = t["result"]
            ok, viol, info = self.feasibility(t["resources"])
            rows.append({"trial": t["id"], "candidate": t["candidate"], "config": t["config"], "stage": t["stage"],
                         "primary": r["primary"], "primary_std": r["primary_std"], "worst_group": r.get("worst_group"),
                         "seeds": r["seeds"], "folds": r["folds"], "cost": r.get("cost"), "feasible": ok,
                         "violations": viol, "resources": t["resources"], "deploy": self._deploy(t["candidate"]), **info})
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
        return rows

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
        pick = next((r for r in lb if r["trial"] == trial_id), None) if trial_id else lb[0]
        if not pick:
            raise StudyError(f"trial {trial_id} is not on the leaderboard")
        if not pick["feasible"]:
            raise StudyError(f"trial {pick['trial']} violates constraints ({'; '.join(pick['violations'])}); "
                             "no feasible model to freeze")
        t = next(x for x in self.store.trials() if x["id"] == pick["trial"])
        cand = registry.get(pick["candidate"])
        ds = load_subset(self.dir / "data" / "dev.npz")
        ex = preprocess.build(ds, np.arange(ds.n), self.cfg)
        pipe = preprocess.Pipeline(view_of(cand)).fit(ex)
        ad = make_adapter(cand, ds, self.cfg)
        seed = int(self.cfg["protocol"]["seeds"][0])
        epochs = t["result"].get("best_epoch") or EPOCHS.get(self.cfg["search"]["preset"], 30)
        recipe = {"fit_on": "all development rows", "seed": seed, "epochs": epochs, "early_stopping": False,
                  "pipeline": "fold-local pipeline refitted on all development rows"}
        info = {}
        if self.cfg["selection"]["refit"]:
            info = ad.fit((pipe.transform(ex), ex.y), None, pick["config"],
                          {"seed": seed, "epochs": epochs, "patience": 10 ** 6, "threads": self.cfg["execution"]["cpu_threads_per_trial"]},
                          None)
            fdir = self.dir / "final"
            if fdir.exists():
                shutil.rmtree(fdir)
            meta = ad.save(fdir / "model")
            (fdir / "pipeline.json").write_text(json.dumps({"view": pipe.view, "state": pipe.state}))
        man = {"frozen_at": time.time(), "trial": pick["trial"], "candidate": pick["candidate"],
               "config": pick["config"], "config_hash": C.digest(pick["config"]), "seeds": pick["seeds"],
               "primary_metric": self.primary, "dev_primary": pick["primary"], "dev_primary_std": pick["primary_std"],
               "refit": recipe if self.cfg["selection"]["refit"] else None, "fit": info,
               "model_sha256": meta.get("sha256") if self.cfg["selection"]["refit"] else None,
               "threshold_policy": "argmax of class probabilities" if ds.classification else None,
               "calibration": None, "ensemble": None, "deploy": self._deploy(cand.id),
               "dataset_sha256": json.loads((self.dir / "dataset_manifest.json").read_text())["source"]["sha256"],
               "split_hash": json.loads((self.dir / "splits.json").read_text())["hash"],
               "config_digest": self.store.get("config_digest"), "resources": pick.get("resources")}
        (self.dir / "selection_manifest.json").write_text(json.dumps(man, indent=1, default=float))
        return man

    def _final(self):
        man = json.loads((self.dir / "selection_manifest.json").read_text())
        cand = registry.get(man["candidate"])
        meta_ds = json.loads((self.dir / "data" / "dev.npz.json").read_text())
        from .adapters.base import read_meta
        mdir = self.dir / "final" / "model"
        m = read_meta(mdir)
        if m["sha256"] != man["model_sha256"]:
            raise StudyError("the final model does not match the frozen selection manifest")
        if cand.adapter == "classical":
            from .adapters.classical import ClassicalAdapter
            ad = ClassicalAdapter(cand.family, meta_ds["task"].endswith("classification"), len(meta_ds["classes"]))
        else:
            from .adapters.deep import DeepAdapter
            ad = DeepAdapter(cand.family, meta_ds["task"].endswith("classification"), len(meta_ds["classes"]))
        ad.load(mdir)
        p = json.loads((self.dir / "final" / "pipeline.json").read_text())
        pipe = preprocess.Pipeline(p["view"])
        pipe.state = p["state"]
        return man, cand, ad, pipe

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
        ds = load_subset(self.dir / "sealed" / "test.npz")
        ex = preprocess.build(ds, np.arange(ds.n), self.cfg)
        if not len(ex):
            raise StudyError("the test partition produced no examples")
        pred = ad.predict(pipe.transform(ex), output_kind="auto")
        rul = self.primary == "rul_score" or "rul" in str(self.cfg["data"].get("target", "")).lower()
        n_cls = len(ds.classes)
        m = M.compute(self.cfg["task"], ex.y, pred, n_cls, rul)
        pg = M.per_group(self.cfg["task"], ex.y, pred, ex.groups, self.primary, n_cls, rul)
        res = {"opened_at": time.time(), "selection": man["trial"], "candidate": man["candidate"], "n": len(ex),
               "metrics": m, "primary": M.value(m, self.primary), "dev_primary": man["dev_primary"],
               "generalization_gap": (M.value(m, self.primary) - man["dev_primary"]) if M.value(m, self.primary) is not None else None,
               "per_group": pg, "worst_group": M.worst_group(pg, self.primary, self.lower_better),
               "bootstrap_by_group": M.group_bootstrap(self.cfg["task"], ex.y, pred, ex.groups, self.primary, n_cls, rul),
               "classes": ds.classes}
        out.write_text(json.dumps(res, indent=1, default=float))
        (self.dir / "predictions_test.json").write_text(json.dumps(
            {"id": ex.ids.tolist(), "y": np.asarray(ex.y).tolist(), "pred": pred.tolist()}, default=float))
        self.write_report(res)
        return res

    # -- reports --------------------------------------------------------------------------------------------------
    def write_report(self, test: dict | None = None):
        from . import report
        report.write(self, test)

    # -- export -----------------------------------------------------------------------------------------------------
    def export(self, fmt: str = "onnx", tolerance: float = 1e-4) -> dict:
        if not (self.dir / "final" / "model").exists():
            raise StudyError("freeze (with refit) before exporting")
        man, cand, ad, pipe = self._final()
        out = self.dir / "export"
        out.mkdir(exist_ok=True)
        (out / "preprocessing.json").write_text(json.dumps({"view": pipe.view, "state": pipe.state}, indent=1))
        if fmt == "native":
            shutil.copytree(self.dir / "final", out / "native", dirs_exist_ok=True)
            return {"format": "native", "path": str(out / "native")}
        if fmt != "onnx":
            raise StudyError("export formats: onnx, native")
        ds = load_subset(self.dir / "data" / "dev.npz")
        ex = preprocess.build(ds, np.arange(min(ds.n, 4000)), self.cfg)
        X = pipe.transform(ex)[:64]
        if cand.adapter == "deep":
            path = ad.export_onnx(out / "model.onnx")
            import onnxruntime as ort
            sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            ref = ad.net(__import__("torch").tensor(X)).detach().numpy()
            got = sess.run(None, {"x": X.astype(np.float32)})[0]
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


def open_study(root: str | Path, study_id: str) -> Study:
    return Study(Path(root) / study_id)
