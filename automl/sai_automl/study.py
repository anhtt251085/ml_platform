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
from .study_release import EPOCHS, ReleaseMixin, StudyError  # noqa: F401
from .study_release import write_json_atomic as _write_json_atomic
from .trial import asha_rungs, run_trial, save_subset, view_of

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

# The defaults stage of a sequence classification / regression study tries this first (round 17). Why:
# docs/BENCHMARK.md (tools/benchmark_suite.py, 30 UCR / UEA / demo datasets, fixed configurations, 3 seeds) ranks
# integer MiniRocket with 336 features (5 % of 6,720, unit pruning) and max dilation 8 first among the
# MD6605-deployable methods: mean accuracy 0.947, mean rank 1.72 (95 % CI 1.43-2.02), 20 / 4 / 6 wins / ties /
# losses against cnn1d (0.842, rank 3.22; Wilcoxon p = 0.00036), and its streaming C front end fits the MD6605 on
# 28 of 30 sets (median 1,226 B RAM). The other candidates keep their own defaults and order.
SEQUENCE_FIRST = ("minirocket", {"features": 6720, "keep": 0.05, "arith": "int", "max_dilation": 8,
                                 "prune": "unit", "mix": "unit", "stride": 1})
SEQUENCE_TASKS = ("sequence_classification", "sequence_regression")


def ring_fallbacks(cfg: dict, space: Space, channels: int, window: int) -> list:
    """Integer MiniRocket configurations with a smaller streaming ring than cfg (channels the units read x
    receptive field 8 * dilation + 1), largest ring first: the defaults stage tries them in this order when cfg
    does not fit the board (many-channel data, round 17), so the first that fits keeps the most of the signal.
    Varies max_channels (the units read at most that many channels) and max_dilation over the space's choices.
    Measured on the benchmark's many-channel sets (fixed configuration, 3 seeds): NATOPS (24 x 51) 0.896 at 3,444 B
    (does not fit) -> max_dilation 2: 0.870 at 1,908 B, max_channels 8: 0.839 at 1,876 B; ArticularyWord-
    Recognition (9 x 144) 0.990 at 2,262 B -> max_dilation 4: 0.980 at 1,686 B, max_channels 4: 0.980 at 1,612 B."""
    if cfg.get("arith") != "int" or channels < 1 or window < 9:
        return []
    ch = {p.name: p.choices for p in space.params if p.kind == "categorical"}
    if "max_channels" not in ch or "max_dilation" not in ch:
        return []

    def eff(mc, md):              # (ring rows, largest dilation) the configuration ends up with
        reach = (window - 1) / 8 if not md else min((window - 1) / 8, md)
        return (min(channels, mc) if mc else channels), max(1, int(reach))

    def ring(mc, md):
        rows, d = eff(mc, md)
        return rows * (8 * d + 1)

    mc0, md0 = int(cfg.get("max_channels") or 0), int(cfg.get("max_dilation") or 0)
    seen, out = {eff(mc0, md0)}, []
    for mc in ch["max_channels"]:
        for md in sorted(ch["max_dilation"], key=lambda v: v != md0):    # equivalent ones: keep cfg's value
            if (mc and mc >= channels) or eff(mc, md) in seen or ring(mc, md) >= ring(mc0, md0):
                continue
            seen.add(eff(mc, md))
            out.append((ring(mc, md), len(out), {**cfg, "max_channels": mc, "max_dilation": md}))
    return [c for _, _, c in sorted(out, key=lambda x: (-x[0], x[1]))]


def kernel_front_end(cid: str, cfg: dict, spec: dict, seed: int, input_format: str | None = None) -> dict:
    """The C front end a ROCKET / MiniRocket configuration deploys with, before training (its structure: what the
    profiler costs). spec: the input spec (window, channels)."""
    inp = {"input": "int16"} if input_format == "int16" or (cid == "minirocket" and cfg.get("arith") == "int") else {}
    return {"type": cid, "raw_length": int(spec["window"]), "channels": int(spec.get("channels") or 1),
            **({"kernels": int(cfg.get("kernels", 500))} if cid == "rocket" else
               {"n_features": int(cfg.get("features", 840)), "arith": cfg.get("arith", "float"),
                "max_dilation": int(cfg.get("max_dilation", 0)),
                **({"max_channels": int(cfg["max_channels"])} if cfg.get("max_channels") else {}),
                "stride": int(cfg.get("stride", 1)) if cfg.get("arith", "float") == "int" else 1}),
            "keep_fraction": float(cfg.get("keep", 1.0)), "seed": int(seed), **inp}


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
        try:
            with self.conn() as c:
                c.executescript(SCHEMA)
        except sqlite3.DatabaseError as e:       # round 21: a corrupted / truncated store is a clear study error
            raise StudyError(f"the study store {path} is unreadable ({e}); the study cannot be resumed") from None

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
    """One subprocess per trial (`python -m sai_automl.worker`), in its own session / process group.

    Round 21 (unattended multi-tenant workers): the thread quota (OMP / MKL / OpenBLAS / NumExpr / vecLib, capped at
    the machine's CPU count), an optional address-space cap (memory_mb) and file-size cap (file_mb) applied by the
    worker before it imports anything heavy, and a private TMPDIR under the trial directory removed afterwards. The
    executor polls: a hard timeout or `stop` (cancellation) terminates the whole process group (SIGTERM, then
    SIGKILL), and whatever the worker left running in its group is killed when it exits. A crash (segfault, OOM
    kill, file-size limit) is a FAILED trial with the signal named. The worker's pid is recorded (worker.pid), so a
    coordinator that restarts after a crash kills a still-running orphan of the same trial before re-running it."""
    name = "local"
    accepts_stop = True
    POLL = 0.2

    def __init__(self, timeout: float = 1800, threads: int = 2, memory_mb: float | None = None,
                 file_mb: float | None = None):
        self.timeout, self.threads = timeout, threads
        self.memory_mb, self.file_mb = memory_mb, file_mb

    def _threads(self) -> int:
        try:
            n = int(self.threads)
        except (TypeError, ValueError):
            n = 1
        return max(1, min(n, os.cpu_count() or 1))

    def run(self, spec: dict, stop=None) -> dict:
        if spec.get("custom_candidate_error"):     # a Python-API candidate that cannot reach a subprocess
            return {"status": "FAILED", "reason": "local backend: " + spec["custom_candidate_error"]}
        import shutil
        tdir = Path(spec["study_dir"]) / "trials" / str(spec["trial_id"])
        tdir.mkdir(parents=True, exist_ok=True)
        kill_stale_worker(tdir)                   # an orphan of this trial from a crashed coordinator
        limits = {}
        if self.memory_mb and (spec.get("budget") or {}).get("device") != "cuda":
            limits["memory_bytes"] = int(float(self.memory_mb) * 2 ** 20)   # CUDA maps huge virtual ranges: no cap
        if self.file_mb:
            limits["file_bytes"] = int(float(self.file_mb) * 2 ** 20)
        sp = tdir / "spec.json"
        sp.write_text(json.dumps({**spec, "limits": limits}, default=str))
        (tdir / "result.json").unlink(missing_ok=True)
        tmpd = tdir / "tmp"
        shutil.rmtree(tmpd, ignore_errors=True)
        tmpd.mkdir()
        n = str(self._threads())
        env = {**os.environ, "OMP_NUM_THREADS": n, "MKL_NUM_THREADS": n, "OPENBLAS_NUM_THREADS": n,
               "NUMEXPR_NUM_THREADS": n, "VECLIB_MAXIMUM_THREADS": n, "TMPDIR": str(tmpd), "TEMP": str(tmpd),
               "TMP": str(tmpd), "PYTHONFAULTHANDLER": "1",
               "PYTHONPATH": os.pathsep.join([str(Path(__file__).resolve().parents[1]), *spec.get("extra_paths", []),
                                              os.environ.get("PYTHONPATH", "")])}
        timeout = float(self.timeout)
        why_cut = "timeout"
        dl = (spec.get("budget") or {}).get("deadline")
        if dl and dl - time.time() < timeout:      # whole-study budget: a trial cannot outlive it
            timeout, why_cut = max(1.0, dl - time.time()), "study budget (search.total_seconds) reached"
        hd = (spec.get("budget") or {}).get("hard_deadline")
        if hd and hd - time.time() < timeout:      # round 21: a search trial never outlives the search wall clock
            timeout, why_cut = max(1.0, hd - time.time()), "study budget (search.max_wall_seconds) reached"
        with open(tdir / "stdout.txt", "w") as out:
            p = subprocess.Popen([sys.executable, "-m", "sai_automl.worker", str(sp)], env=env,
                                 start_new_session=True, stdout=out, stderr=subprocess.STDOUT,
                                 stdin=subprocess.DEVNULL)
        pidf = tdir / "worker.pid"
        try:
            pidf.write_text(json.dumps({"pid": p.pid, "start": _proc_start(p.pid)}))
            end = time.monotonic() + timeout
            outcome = None
            while not _exited(p):
                if stop is not None and stop.is_set():
                    outcome = {"status": "CANCELLED", "reason": "cancelled while running (process group terminated)"}
                    break
                if time.monotonic() >= end:
                    outcome = {"status": "FAILED",
                               "reason": f"{why_cut} after {timeout:.0f} s (process group terminated)"}
                    break
                time.sleep(self.POLL)
        except BaseException:                      # the coordinator itself is interrupted: leave nothing running
            _kill_group(p)
            pidf.unlink(missing_ok=True)
            raise
        _kill_group(p)                             # also what the worker left behind in its group
        pidf.unlink(missing_ok=True)
        shutil.rmtree(tmpd, ignore_errors=True)
        if outcome is not None:
            return outcome
        r = tdir / "result.json"
        if not r.exists():
            return {"status": "FAILED", "reason": _exit_reason(p.returncode, tdir / "stdout.txt", self.memory_mb)}
        try:
            res = json.loads(r.read_text())
        except (OSError, ValueError) as e:
            return {"status": "FAILED", "reason": f"unreadable trial result ({type(e).__name__}: {e})"[:500]}
        if not isinstance(res, dict):
            return {"status": "FAILED", "reason": "malformed trial result (not an object)"}
        return res


def _exited(p) -> bool:
    """True once the worker has exited, WITHOUT reaping it (Linux / macOS): its process group id stays reserved
    until _kill_group has cleaned the group up, so a recycled pid can never be signalled."""
    if p.returncode is not None:
        return True
    try:
        return os.waitid(os.P_PID, p.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
    except (AttributeError, ChildProcessError, OSError):
        return p.poll() is not None


def _kill_group(p, grace: float = 5.0):
    """SIGTERM then SIGKILL to the worker's process group (its session), then reap the worker."""
    import signal
    if p.returncode is None:
        alive = not _exited(p)
        if alive:
            try:
                os.killpg(p.pid, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
            t = time.monotonic() + grace
            while not _exited(p) and time.monotonic() < t:
                time.sleep(0.05)
        try:
            os.killpg(p.pid, signal.SIGKILL)       # the leader is a zombie at worst: the group id is still ours
        except (ProcessLookupError, PermissionError):
            pass
    try:
        p.wait(timeout=30)
    except subprocess.TimeoutExpired:              # uninterruptible sleep: give up waiting, never hang the study
        pass


def _exit_reason(rc, stdout: Path, memory_mb=None) -> str:
    """Why a worker ended without a result, for the trial's reason: the signal named, plus the useful part of its
    output (a Python fatal-error header and the innermost frame of the faulthandler dump, else the last lines)."""
    import signal
    try:
        text = stdout.read_text(errors="replace")
    except OSError:
        text = ""
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    fatal = next((i for i, x in enumerate(lines) if x.startswith("Fatal Python error")), None)
    if fatal is not None:
        frame = next((x for x in lines[fatal:] if x.startswith("File ")), "")
        tail = lines[fatal] + (f" at {frame}" if frame else "")
    else:
        tail = " | ".join(lines[-4:])
    if rc is not None and rc < 0:
        try:
            sig = signal.Signals(-rc).name
        except ValueError:
            sig = f"signal {-rc}"
        what = {"SIGSEGV": "crashed in native code", "SIGBUS": "crashed in native code",
                "SIGABRT": "aborted", "SIGFPE": "crashed in native code", "SIGILL": "crashed in native code",
                "SIGXFSZ": "hit the file size limit (execution.max_file_mb)",
                "SIGKILL": "was killed (out of memory?" + (f" memory cap {memory_mb:g} MB" if memory_mb else "") + ")"
                }.get(sig, "was killed")
        msg = f"worker {what} ({sig}) without a result"
    else:
        msg = f"worker exited {rc} without a result"
    return (msg + (f": {tail[-400:]}" if tail else ""))[:500]


def kill_stale_worker(tdir: Path):
    """Kill the process group of a worker recorded in tdir/worker.pid that is still alive (same pid AND same start
    time: never a recycled pid), e.g. the orphan of a coordinator that was killed mid-trial."""
    import signal
    f = Path(tdir) / "worker.pid"
    try:
        info = json.loads(f.read_text())
        pid = int(info["pid"])
    except (OSError, ValueError, KeyError, TypeError):
        f.unlink(missing_ok=True)
        return False
    killed = False
    start = info.get("start")
    if pid > 1 and pid != os.getpid() and start is not None and _owner_alive(pid, start):
        try:
            os.killpg(pid, signal.SIGKILL)
            killed = True
        except (ProcessLookupError, PermissionError):
            pass
    f.unlink(missing_ok=True)
    return killed


class _StopSignal:
    """The study's stop condition: the caller's event, or a cancellation requested through the store by any
    process (Study.request_cancel); the store is read at most once a second."""

    def __init__(self, event, store):
        self.event, self.store, self._t, self._v = event, store, 0.0, False

    def cancel_reason(self):
        try:
            return self.store.get("cancel_requested")
        except Exception:                       # noqa: BLE001 - a busy store never breaks the poll
            return None

    def is_set(self) -> bool:
        if self.event is not None and self.event.is_set():
            return True
        if not self._v and time.monotonic() - self._t >= 1.0:
            self._t = time.monotonic()
            self._v = bool(self.cancel_reason())
        return self._v

    def set(self):
        if self.event is not None:
            self.event.set()


_CACHE_GUARD = __import__("threading").Lock()


def _read_json(path: Path, default):
    """A JSON file, or `default` when it is missing or unreadable (a cache is rebuilt, never fatal)."""
    try:
        v = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return default
    return v if isinstance(v, type(default)) else default


def _positive(v) -> float | None:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if f > 0 and f == f and f != float("inf") else None


STUDY_ID_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")


# ---- the coordinator lock ------------------------------------------------------------------------------------------
_HELD: dict = {}                 # lock file -> [owning thread, depth] (run, freeze and evaluate nest in one thread)
_HELD_GUARD = __import__("threading").Lock()


def _proc_start(pid: int):
    """The process's start time (Linux /proc; None elsewhere): tells a live owner from a reused PID."""
    try:
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]
    except Exception:                           # noqa: BLE001
        return None


def _owner_alive(pid: int, start) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:                     # the process exists (another user's): the lock is live
        pass
    except OSError:
        return False
    if start is not None:
        now = _proc_start(pid)
        if now is not None and str(now) != str(start):
            return False                        # the PID was reused by an unrelated process: stale lock
    return True


# ---- the study -----------------------------------------------------------------------------------------------------
class Study(ReleaseMixin):
    def __init__(self, path: Path, _creating: bool = False):
        self.dir = Path(path)
        if not _creating and (self.dir / ".creating").exists():
            raise StudyError(f"the creation of the study at {self.dir} was interrupted; create it again "
                             "(Study.create recovers the half-created directory)")
        if not (self.dir / "study.yaml").exists():
            raise StudyError(f"no study at {self.dir}")
        import yaml
        self.cfg = yaml.safe_load((self.dir / "study.yaml").read_text())
        self.store = Store(self.dir / "study.sqlite")
        from . import plugins                  # the study's custom models, for every process that opens it
        plugins.register_config_models(self.cfg)

    # -- creation ----------------------------------------------------------------------------------------------
    @classmethod
    def create(cls, cfg: dict, root: str | Path = "runs", handle: dict | None = None) -> "Study":
        import yaml
        # a host (the SaaS image) sets $SAI_AUTOML_DATA_ROOT: data / split-manifest / portfolio paths stay inside it
        cfg = C.validate(cfg, data_root=os.environ.get("SAI_AUTOML_DATA_ROOT") or None)
        sdir = Path(root) / cfg["study"]
        digest = C.digest(cfg)
        if (sdir / ".creating").exists():          # an interrupted creation: nothing in it was ever used; start over
            import shutil
            for p in sdir.rglob("*"):
                if p.is_dir():
                    os.chmod(p, 0o700)
            shutil.rmtree(sdir)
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
        st = cls(sdir, _creating=True)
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
        st = self.store.get("state", "CREATED")
        if st == "RUNNING" and not self.coordinator_alive():
            return "PAUSED"                         # the coordinator died (crash, SIGKILL): resumable, see status()
        return st

    def state_reason(self) -> str | None:
        if self.store.get("state") == "RUNNING" and not self.coordinator_alive():
            return "the coordinator stopped without recording an end (crash or kill); run again to resume"
        return self.store.get("state_reason")

    def _candidates(self) -> tuple[list, list]:
        meta = json.loads((self.dir / "data" / "dev.npz.json").read_text())
        kind = meta["kind"] if meta["kind"] in ("tabular", "series", "image") else "sequence"
        from . import plugins
        plugins.register_config_models(self.cfg)
        auto = [c.id for c in registry.CANDIDATES if not c.foundation and not c.opt_in and c.origin != "config"]
        if self.cfg["models"] == "auto":
            ids = auto
        else:                               # "auto" in a list: the default candidates next to the listed ones
            ids = []
            for m in self.cfg["models"]:
                for cid in (auto if m == "auto" else [m["id"] if isinstance(m, dict) else m]):
                    if cid not in ids:
                        ids.append(cid)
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

    def defaults_order(self, run_c: list) -> list:
        """The defaults stage's candidate order: SEQUENCE_FIRST's candidate first on sequence classification /
        regression studies (when it can run), the others in registry order."""
        if self.cfg["task"] not in SEQUENCE_TASKS:
            return list(run_c)
        return sorted(run_c, key=lambda c: c.id != SEQUENCE_FIRST[0])     # stable: the rest keep their order

    def default_config(self, c, ctx: dict | None = None) -> dict:
        """The configuration the defaults stage tries: the space's defaults, or on sequence classification /
        regression studies SEQUENCE_FIRST's benchmark configuration for its candidate (pinned values win)."""
        sp = self.space(c)
        if self.cfg["task"] in SEQUENCE_TASKS and c.id == SEQUENCE_FIRST[0]:
            return sp.defaults(ctx, prefer=SEQUENCE_FIRST[1])
        return sp.defaults(ctx)

    def default_fallbacks(self, c, cfg: dict) -> list:
        """When the defaults stage's first configuration fails the pre-screen: smaller streaming rings of the same
        configuration (see ring_fallbacks). Empty for other candidates and other tasks."""
        if self.cfg["task"] not in SEQUENCE_TASKS or c.id != SEQUENCE_FIRST[0]:
            return []
        sp = self.input_spec(cfg)
        return ring_fallbacks(cfg, self.space(c), int(sp.get("channels") or 1), int(sp.get("window") or 0))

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
        if cid == "minirocket" and cfg.get("arith") == "int":
            inp = {"input": "int16"}      # integer MiniRocket always deploys on int16 samples (streaming front end)
        if st_ and registry.get(cid).input_kind == "image_raw" and spec.get("window"):
            hop = max(1, st_["n_fft"] // 2)
            spec = {**spec, "kind": "image", "height": min(st_["bands"], st_["n_fft"] // 2 + 1),
                    "width": 1 + (int(spec["window"]) - st_["n_fft"]) // hop,
                    "front_end": {"type": "logband_stft", "raw_length": int(spec["window"]), "n_fft": st_["n_fft"],
                                  "bands": st_["bands"], "channels": int(spec.get("channels") or 1), **inp}}
        if cid in ("rocket", "minirocket") and spec.get("window"):
            spec = {**spec, "front_end": kernel_front_end(cid, cfg, spec, int(self.cfg["protocol"]["seeds"][0]),
                                                          inp.get("input"))}
        key =json.dumps([cid, cfg, spec], sort_keys=True, default=str)
        cache_f = self.dir / "profile_cache.json"
        cache = _read_json(cache_f, {})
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
        with _CACHE_GUARD:                          # parallel trials: merge, never lose another thread's entry
            cache = _read_json(cache_f, {})
            cache[key] = rep
            _write_json_atomic(cache_f, cache, default=str)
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
                # round 21: never more threads than the machine has (a tenant's thread count is a request)
                "budget": {"threads": LocalExecutor(threads=e["cpu_threads_per_trial"])._threads(),
                           "device": dev,
                           # search trials end at the study budget once one has completed (a budget too tight
                           # for any fit still yields a model); the shortlist keeps its budget-adapted plan
                           "deadline": self._trial_deadline() if stage in SEARCH_STAGES and self._has_result()
                           else None,
                           # round 21: once a search trial has completed, the search wall clock is a hard limit for
                           # the next ones (executor kill), like the deadline above (the first may finish)
                           "hard_deadline": self._search_deadline() if stage in SEARCH_STAGES and self._has_result()
                           else None,
                           "max_epochs": EPOCHS.get(self.cfg["search"]["preset"], 30),
                           "trial_seconds": self.cfg["search"]["trial_timeout_seconds"]},
                "prune": prune, **(extra or {}), **self._custom_candidates(cand, (extra or {}).get("teacher"))}

    def _custom_candidates(self, cand: str, teacher: dict | None) -> dict:
        """Python-API candidates of this trial (and its teacher) for the worker to register again (M20)."""
        from . import plugins
        out, paths = [], []
        for cid in [cand] + ([teacher["candidate"]] if teacher else []):
            c = plugins.python_candidate(cid)
            if c is None:
                continue
            try:
                out.append(plugins.candidate_spec(c))
                root = plugins.module_root(c)
            except Exception as e:              # noqa: BLE001 - refused clearly by the local backend
                return {"custom_candidate_error": str(e)[:400]}
            if root and root not in paths:
                paths.append(root)
        return {"custom_candidates": out, "extra_paths": paths} if out else {}

    def _executor(self):
        e = self.cfg["execution"]
        if e["backend"] == "inline":
            return InlineExecutor()
        return LocalExecutor(self.cfg["search"]["trial_timeout_seconds"], e["cpu_threads_per_trial"],
                             _positive(e.get("memory_mb_per_trial") or os.environ.get("SAI_AUTOML_TRIAL_MEMORY_MB")),
                             _positive(e.get("max_file_mb") or os.environ.get("SAI_AUTOML_TRIAL_FILE_MB")))

    def _lock(self):
        """The study lock (coordinator.lock), taken by run(), freeze() and evaluate_sealed(): created atomically,
        re-entrant within this process; a lock whose owner is dead (or whose PID now belongs to another process) is
        stale and replaced. Release with _unlock()."""
        import threading
        lk = self.dir / "coordinator.lock"
        key = str(lk.resolve())
        me = threading.get_ident()
        with _HELD_GUARD:                  # round 21: re-entrant per thread, exclusive between threads
            h = _HELD.get(key)
            if h:
                if h[0] != me:
                    raise StudyError(f"another coordinator (pid {os.getpid()}, another thread) is running this study")
                h[1] += 1
                return lk
            _HELD[key] = [me, 0]           # reserved while this thread takes the file lock
        try:
            return self._lock_file(lk, key, me)
        except BaseException:
            with _HELD_GUARD:
                if _HELD.get(key, [None])[1] == 0:
                    _HELD.pop(key, None)
            raise

    def _lock_file(self, lk, key, me):
        for _ in range(5):
            try:
                fd = os.open(lk, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
            except FileExistsError:
                try:
                    raw = lk.read_text().strip()
                    info = json.loads(raw) if raw.startswith("{") else {"pid": int(raw), "start": None}
                    pid = int(info["pid"])
                except FileNotFoundError:
                    continue
                except (ValueError, KeyError, TypeError):
                    time.sleep(0.05)                    # being written right now, or garbage: look again
                    try:
                        raw2 = lk.read_text().strip()
                    except FileNotFoundError:
                        continue
                    if raw2 == raw:
                        lk.unlink(missing_ok=True)      # unreadable and unchanged: not a lock anyone holds
                    continue
                if pid != os.getpid() and _owner_alive(pid, info.get("start")):
                    raise StudyError(f"another coordinator (pid {pid}) is running this study")
                lk.unlink(missing_ok=True)              # stale: a dead coordinator, a reused PID or our own leftover
                continue
            with os.fdopen(fd, "w") as f:
                f.write(json.dumps({"pid": os.getpid(), "start": _proc_start(os.getpid()), "t": time.time()}))
            with _HELD_GUARD:
                _HELD[key] = [me, 1]
            return lk
        raise StudyError("could not take the study lock (coordinator.lock keeps changing)")

    def _unlock(self, lk):
        key = str(Path(lk).resolve())
        with _HELD_GUARD:
            h = _HELD.get(key)
            if h and h[1] > 1:
                h[1] -= 1
                return
            _HELD.pop(key, None)
        Path(lk).unlink(missing_ok=True)

    def coordinator_alive(self) -> bool:
        """A live coordinator holds this study's lock (this process or another one)."""
        lk = self.dir / "coordinator.lock"
        with _HELD_GUARD:
            if _HELD.get(str(lk.resolve()), [None, 0])[1] > 0:
                return True
        try:
            raw = lk.read_text().strip()
            info = json.loads(raw) if raw.startswith("{") else {"pid": int(raw), "start": None}
            pid = int(info["pid"])
        except (OSError, ValueError, KeyError, TypeError):
            return False
        return pid != os.getpid() and _owner_alive(pid, info.get("start"))

    def _execute(self, ex, tid, cand, cfg, seeds, fidelity, stage, prune=None, extra=None) -> dict:
        self.store.update(tid, status="RUNNING", started=time.time())
        if self._prescreen_on():
            self.store.update(tid, resources=self.resources(cand, cfg))
        spec = self._spec(tid, cand, cfg, seeds, fidelity, stage, prune, extra)
        try:
            stop = getattr(self, "_stop", None)
            res = ex.run(spec, stop=stop) if getattr(ex, "accepts_stop", False) and stop is not None else ex.run(spec)
        except Exception as e:                  # noqa: BLE001 - round 21: an executor failure fails the trial, not the study
            res = {"status": "FAILED", "reason": f"executor error: {type(e).__name__}: {e}"[:500]}
        if not isinstance(res, dict):
            res = {"status": "FAILED", "reason": f"malformed trial result ({type(res).__name__})"}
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
        self._stop = _StopSignal(stop, self.store)
        err = None
        try:
            return self._run(executor or self._executor(), self._stop)
        except BaseException as e:
            err = e
            raise
        finally:
            if self.store.get("state") == "RUNNING":     # interrupted by an error: the time until a resume is a pause
                if self._stop.cancel_reason():
                    self._cancelled(self._stop.cancel_reason())
                else:
                    why = f"{type(err).__name__}: {err}"[:500] if err is not None else "interrupted"
                    self.set_state("PAUSED", f"interrupted by an error ({why}); run again to resume")
                    self.store.set("paused_at", time.time())
            self._stop = None
            self._unlock(lk)

    def set_state(self, state: str, reason: str | None = None):
        """Every study state change records why (round 21: a SaaS study always ends with a reason)."""
        self.store.set("state", state)
        self.store.set("state_reason", reason)
        self.store.set("state_changed", time.time())

    def request_cancel(self, reason: str = "cancelled by request") -> str:
        """Cancel the study from any thread or process. A running coordinator sees it within about a second, kills
        the running trial(s) and ends CANCELLED; without a live coordinator the study is marked CANCELLED now.
        A cancelled study is terminal (run() returns its status, never resumes). Returns the resulting state."""
        if self.state() in ("COMPLETED", "FAILED", "CANCELLED"):
            return self.state()
        self.store.set("cancel_requested", str(reason)[:500])
        try:
            lk = self._lock()
        except StudyError:                      # a coordinator is running: it ends the study itself
            return "CANCELLING"
        try:
            if self.state() not in ("COMPLETED", "FAILED", "CANCELLED"):
                self._cancelled(reason)
        finally:
            self._unlock(lk)
        return self.state()

    def _cancelled(self, reason):
        for t in self.store.trials():
            if t["status"] in ("QUEUED", "RUNNING"):
                kill_stale_worker(self.dir / "trials" / str(t["id"]))
                self.store.update(t["id"], status="CANCELLED", reason=f"study cancelled: {reason}"[:500],
                                  finished=time.time())
        self.set_state("CANCELLED", str(reason)[:500])

    def _run(self, ex, stop) -> dict:
        if self.state() in ("COMPLETED", "CANCELLED"):
            return self.status()
        if stop.cancel_reason():                    # cancelled while no coordinator was running
            self._cancelled(stop.cancel_reason())
            return self.status()
        s = self.cfg["search"]
        pa = self.store.get("paused_at")
        if pa is not None:                          # resumed: the pause does not count against the budgets
            self.store.set("paused_seconds", float(self.store.get("paused_seconds", 0)) + max(0.0, time.time() - pa))
            self.store.set("paused_at", None)
        self.set_state("RUNNING", "search running")
        t_start = self.store.get("started") or time.time()
        self.store.set("started", t_start)
        deadline = t_start + s["max_wall_seconds"] + self.store.get("paused_seconds", 0)
        run_c, skip_c = self._candidates()
        done = {(t["candidate"], json.dumps(t["config"], sort_keys=True)) for t in self.store.trials()}
        for cid, why in skip_c:
            if (cid, "null") not in done and not any(t["candidate"] == cid and t["status"] == "SKIPPED" for t in self.store.trials()):
                self.store.add("registry", cid, None, [], 0, "SKIPPED", why)
        if not run_c:
            self.set_state("FAILED", "no candidate can run on this study: " + "; ".join(f"{c}: {w}" for c, w in skip_c))
            raise StudyError("no candidate can run on this study: " + "; ".join(f"{c}: {w}" for c, w in skip_c))
        seed0 = self.cfg["protocol"]["seeds"][:1]
        ctx = {"family": C.task_family(self.cfg["task"])}
        # resume: unfinished trials re-run under the same id (idempotent: same spec, same seeds)
        for t in self.store.trials():
            if stop.is_set():
                break
            if t["status"] in ("QUEUED", "RUNNING") or (t["status"] == "CANCELLED" and t["stage"] != "ensemble"):
                res_ = self._execute(ex, t["id"], t["candidate"], t["config"], t["seeds"], t["fidelity"], t["stage"],
                                     None, self._extra_of(t))
                if t["stage"] == "tpe" and t["optuna"] and "distributions" in t["optuna"]:
                    self._record_optuna_outcome(t["id"], t["optuna"], res_)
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
        for c in self.defaults_order(run_c):
            if ("defaults", c.id) in have:
                continue
            if not budget_left():
                break
            d = self.default_config(c, ctx)
            ok, _ = screen("defaults", c, d)
            for d2 in ([] if ok else self.default_fallbacks(c, d)):
                ok, _ = screen("defaults", c, d2)       # e.g. fewer channels on many-channel data
                if ok:
                    d = d2
                    break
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
        paused = bool(stop and stop.is_set())
        if paused and stop.cancel_reason():
            self._cancelled(stop.cancel_reason())
            return self.status()
        if paused:
            self.set_state("PAUSED", "stopped on request; run again to resume")
            self.store.set("paused_at", time.time())     # a resume adds the pause to paused_seconds
        else:
            self.set_state("COMPLETED", "search, shortlist and profiling finished")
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
        oofs, int8_of = {}, {}
        for r in rows:
            f = self.dir / "trials" / str(r["trial"]) / "predictions_dev.json"
            if f.exists():
                q8 = str(r.get("metric_basis", "")).startswith("int8")
                o_ = E.load_oof(f, "pred_int8" if q8 else "pred")
                oofs[r["trial"]] = o_
                # the member's blended basis: int8 only when its OOF file really holds INT8 predictions
                int8_of[r["trial"]] = bool(q8 and json.loads(f.read_text()).get("pred_int8"))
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
        # the in-sample greedy score is optimistic by construction (weights chosen on the very predictions they are
        # scored on): the ensemble's leaderboard value is cross-fitted instead (weights fitted on half of the
        # (seed, fold) cells, scored on the other half, and vice versa), comparable with its members' scores
        cross = E.cross_fitted(preds, y, cells, lambda p, i, yy: M.value(M.compute(task, yy[i], p, n_cls, rul),
                                                                           self.primary),
                               self._better, en["size"], en["max_members"], feasible)
        if cross is None:
            return note("ensemble: not comparable with its members (fewer than two (seed, fold) cells to cross-fit "
                        "the blend weights); not added to the leaderboard")
        w = out["weights"]
        blend = sum(preds[m] * c for m, c in w.items()) / sum(w.values())
        folds = np.asarray([first[i][3] for i in ids])
        per_fold = cross["cells"]
        groups = [first[i][2] for i in ids]
        g = groups if groups and groups[0] is not None else None
        pg = M.per_group(task, y.tolist(), blend, g, self.primary, n_cls, rul)
        lb = {r["trial"]: r for r in rows}
        members = [{"trial": m, "candidate": lb[m]["candidate"], "config": lb[m]["config"], "weight": c,
                    "int8": int8_of.get(m, False)}
                   for m, c in sorted(w.items(), key=lambda kv: -kv[1])]
        tid = self.store.add("ensemble", "ensemble", {"members": members}, sorted({k[0] for k in ids}), 1.0,
                             "COMPLETED")
        tdir = self.dir / "trials" / str(tid)
        tdir.mkdir(parents=True, exist_ok=True)
        (tdir / "predictions_dev.json").write_text(json.dumps(
            {"id": [k[1] for k in ids], "y": y.tolist(), "pred": blend.tolist(), "group": groups, "fold": folds.tolist(),
             "seed": [k[0] for k in ids], "time": [first[i][4] for i in ids]}, default=float))
        basis = {str(lb[m].get("metric_basis", "float")) for m in w}
        res = {"status": "COMPLETED", "primary": cross["primary"],
               "primary_std": float(np.std(per_fold)) if per_fold else 0.0,
               "primary_in_sample": out["primary"], "cross_fit": {k: v for k, v in cross.items() if k != "cells"},
               "metric_basis": "cross-fitted blend of out-of-fold predictions (" + ", ".join(sorted(basis)) + ")",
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

    def _record_optuna_outcome(self, tid, ot: dict, res: dict):
        """Store the sampler's view of a finished TPE trial (values or PRUNED / FAIL) with its row, so a resumed
        study replays what the trial really gave."""
        vals = None
        if res.get("status") == "COMPLETED" and res.get("primary") is not None:
            row = next(t for t in self.store.trials() if t["id"] == tid)
            vals = self.objective_values(res["primary"], row["resources"])
        if vals is not None:
            self.store.update(tid, optuna={**ot, "values": vals, "constraint": ot.get("constraint", [0.0]),
                                           "state": "COMPLETE"})
        else:
            st_ = "PRUNED" if res.get("status") == "PRUNED" and len(self.objectives) == 1 else "FAIL"
            self.store.update(tid, optuna={**{k: v for k, v in ot.items() if k != "values"}, "state": st_})

    def _replay_into_optuna(self, tpe):
        import optuna
        for t in self.store.trials():
            o = t["optuna"]
            if t["stage"] != "tpe" or not o or "distributions" not in o:
                continue
            dists = {k: optuna.distributions.json_to_distribution(v) for k, v in o["distributions"].items()}
            attrs = {"constraint": o.get("constraint", [0.0])}
            if o.get("values") is None and t["status"] == "COMPLETED" and (t["result"] or {}).get("primary") is not None:
                # finished (e.g. re-run after a resume) but its values were never told: replay from the result
                v_ = self.objective_values(t["result"]["primary"], t["resources"])
                if v_ is not None:
                    o = {**o, "values": v_}
            if o.get("values") is not None:
                v = o["values"]
                kw = {"values": v} if isinstance(v, list) and len(self.objectives) > 1 else {"value": v[0] if isinstance(v, list) else v}
                tpe.add_trial(optuna.trial.create_trial(params=o["params"], distributions=dists, user_attrs=attrs, **kw))
            elif t["status"] in ("PRUNED", "FAILED", "COMPLETED"):
                st_ = optuna.trial.TrialState.PRUNED if (t["status"] == "PRUNED" and len(self.objectives) == 1) \
                    else optuna.trial.TrialState.FAIL
                tpe.add_trial(optuna.trial.create_trial(params=o["params"], distributions=dists, user_attrs=attrs,
                                                        state=st_))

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

    def _search_deadline(self) -> float | None:
        start = self.store.get("started")
        if not start:
            return None
        return float(start) + float(self.cfg["search"]["max_wall_seconds"]) + float(self.store.get("paused_seconds", 0))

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

    def _row(self, t) -> dict:
        """The leaderboard row of a completed trial (any stage)."""
        r = t["result"]
        ok, viol, info = self.feasibility(t["resources"])
        extra_ = {}
        if t["stage"] == "distill":
            extra_["teacher"] = {"candidate": r["teacher"]["candidate"], "trial": r["teacher"].get("trial")}
        if t["stage"] == "ensemble":
            extra_["members"] = t["config"]["members"]
        return {"trial": t["id"], "candidate": t["candidate"], "config": t["config"], "stage": t["stage"],
                "primary": r["primary"], "primary_std": r["primary_std"], "worst_group": r.get("worst_group"),
                "primary_float": r.get("primary_float"), "primary_int8": r.get("primary_int8"),
                "primary_int4": r.get("primary_int4"), "primary_robust": r.get("primary_robust"),
                "primary_int8_ptq": r.get("primary_int8_ptq"), "primary_int8_qat": r.get("primary_int8_qat"),
                "qat": r.get("qat"),
                "augmented": r.get("augmented"),
                "metric_basis": r.get("metric_basis", "float"),
                "seeds": r["seeds"], "folds": r["folds"], "cost": r.get("cost"), "feasible": ok,
                "violations": viol, "resources": t["resources"],
                "deploy": self._deploy(t["candidate"], t["config"]),
                "objectives": self.objective_values(r["primary"], t["resources"]), **info, **extra_}

    def leaderboard(self) -> list[dict]:
        rows = []
        for t in self.store.trials():
            if t["status"] != "COMPLETED" or t["stage"] not in LEADER_STAGES:
                continue
            rows.append(self._row(t))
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
        _write_json_atomic(self.dir / "leaderboard.json", lb, indent=1, default=float)
        with open(self.dir / "leaderboard.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["rank", "trial", "candidate", "primary", "primary_std", "worst_group", "feasible", "sai", "config"])
            for r in lb:
                w.writerow([r["rank"], r["trial"], r["candidate"], r["primary"], r["primary_std"], r["worst_group"],
                            r["feasible"], r["deploy"].get("sai"), json.dumps(r["config"])])

    def status(self) -> dict:
        tr = self.store.trials()
        from collections import Counter
        return {"study": self.cfg["study"], "state": self.state(), "state_reason": self.state_reason(),
                "task": self.cfg["task"], "primary": self.primary,
                "trials": dict(Counter(t["status"] for t in tr)), "stages": dict(Counter(t["stage"] for t in tr)),
                "notes": self.store.get("notes", []), "frozen": (self.dir / "selection_manifest.json").exists(),
                "test_opened": (self.dir / "final_test_metrics.json").exists(),
                "skipped": [{"candidate": t["candidate"], "reason": t["reason"]} for t in tr if t["status"] == "SKIPPED"]}


def open_study(root: str | Path, study_id: str) -> Study:
    """The study `study_id` under root. Round 21: the id is a study name (1-64 letters, digits, _ or -), never a path,
    so a caller-supplied id cannot reach outside root."""
    sid = str(study_id)
    if not sid or len(sid) > 64 or not set(sid) <= STUDY_ID_CHARS:
        raise StudyError(f"invalid study id {sid[:80]!r}: 1-64 letters, digits, _ or -")
    return Study(Path(root) / sid)
