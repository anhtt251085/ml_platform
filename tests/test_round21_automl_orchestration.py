# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Round 21, AutoML orchestration robustness (multi-tenant SaaS): trial failure isolation (exception, segfault,
SIGKILL, OOM under a memory cap, file-size cap, corrupt result), hung trials and their grandchildren killed at the
timeout, thread quota and private TMPDIR, cancellation mid-trial (event and cross-process request), coordinator
crash and resume (orphan worker killed, state reported with a reason), one coordinator per study across threads,
concurrent studies sharing a portfolio, corrupt state files, unknown / malicious names, determinism.

Fault injection: a custom model (written to tmp_path) whose fit() misbehaves as its options say."""

from __future__ import annotations

import csv
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "automl"))

from sai_automl import config as C  # noqa: E402
from sai_automl import portfolio, registry  # noqa: E402
from sai_automl import study as S  # noqa: E402
from sai_automl.study import InlineExecutor, LocalExecutor, Study, StudyError, open_study  # noqa: E402

pytest.importorskip("sklearn")

FAULTY = r'''
import json, os, signal, subprocess, sys, time
from pathlib import Path
import numpy as np


class Faulty:
    def __init__(self, task, n_classes, classification, causal, options=None):
        self.o = dict(options or {})
        self.n = max(int(n_classes), 2)
        self.nan = False

    def fit(self, train, valid, config, budget, callbacks=None):
        m, o = self.o.get("mode", "ok"), self.o
        if m == "raise":
            raise RuntimeError("boom inside fit")
        if m == "segv":
            import ctypes
            ctypes.string_at(0)
        if m == "sigkill":
            os.kill(os.getpid(), signal.SIGKILL)
        if m == "oom":
            x = bytearray(8 << 30)
        if m == "bigfile":
            with open(Path(o["path"]), "wb") as f:
                for _ in range(64):
                    f.write(b"x" * (1 << 20))
        if m == "badresult":
            Path(sys.argv[1]).with_name("result.json").write_text("{not json")
            os._exit(0)
        if m == "env":
            import resource, tempfile
            Path(o["path"]).write_text(json.dumps({
                "env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                       "NUMEXPR_NUM_THREADS", "TMPDIR")},
                "tempdir": tempfile.gettempdir(), "as": resource.getrlimit(resource.RLIMIT_AS)[0],
                "fsize": resource.getrlimit(resource.RLIMIT_FSIZE)[0]}))
            Path(tempfile.gettempdir(), "scratch.bin").write_bytes(b"0" * 1000)
        if m == "spawn_hang":
            c = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
            Path(o["path"]).write_text(str(c.pid))
            time.sleep(600)
        if m == "hang" or (m == "hang_once" and not Path(o["marker"]).exists()):
            if m == "hang_once":
                Path(o["marker"]).write_text(str(os.getpid()))
            if o.get("pidfile"):
                Path(o["pidfile"]).write_text(str(os.getpid()))
            time.sleep(600)
        if m == "nan":
            self.nan = True
        return {"params": 0}

    def predict(self, X, *, output_kind="auto"):
        p = np.full((len(X), self.n), 1.0 / self.n)
        if self.nan:
            p[:] = np.nan
        return p

    def save(self, path):
        from sai_automl.adapters.base import write_meta
        Path(path).mkdir(parents=True, exist_ok=True)
        meta = {"adapter": "custom", "sha256": "0"}
        write_meta(path, meta)
        return meta

    def load(self, path):
        pass
'''


@pytest.fixture()
def env(tmp_path, monkeypatch):
    mod = tmp_path / "mods"
    mod.mkdir()
    (mod / "r21_faulty.py").write_text(FAULTY)
    monkeypatch.setenv("PYTHONPATH", str(mod) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    monkeypatch.syspath_prepend(str(mod))
    p = tmp_path / "d.csv"
    rng = np.random.default_rng(0)
    with open(p, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["m", "a", "b", "label"])
        for i in range(120):
            a, b = rng.normal(size=2)
            w.writerow([f"m{i // 6}", f"{a:.5f}", f"{b:.5f}", "x" if a + 0.3 * b > 0 else "y"])
    return tmp_path, p


def _cfg(p, name, mode="ok", extra_models=(), backend="local", **opts):
    return C.validate({
        "schema_version": 1, "study": name, "task": "tabular_classification",
        "data": {"path": str(p), "target": "label", "entity": "m", "features": ["a", "b"]},
        "protocol": {"inner_folds": 2, "seeds": [1]},
        "models": [{"id": "faulty", "adapter": "r21_faulty:Faulty", "tasks": ["tabular_classification"],
                    "options": {"mode": mode, **opts}}, *extra_models],
        "search": {"preset": "smoke", "max_trials": 2, "sampler": "defaults", "trial_timeout_seconds": 60},
        "execution": {"backend": backend, "cpu_threads_per_trial": 1}, "selection": {"shortlist": 1}})


def _spec(tmp, p, name, mode, **opts):
    st = Study.create(_cfg(p, name, mode, **opts), tmp / "runs")
    return st, st._spec(1, "faulty", {}, [1], 1.0, "defaults")


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:                                         # a zombie is dead for our purposes
        return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return True


def _wait_for(cond, timeout=20.0):
    t = time.time() + timeout
    while time.time() < t:
        if cond():
            return True
        time.sleep(0.05)
    return False


# ---- trial failure isolation ----------------------------------------------------------------------------------------
@pytest.mark.parametrize("mode,expect", [("raise", "RuntimeError: boom inside fit"),
                                         ("segv", "crashed in native code (SIGSEGV)"),
                                         ("sigkill", "SIGKILL"),
                                         ("badresult", "unreadable trial result")])
def test_trial_crash_is_a_failed_trial_with_its_reason(env, mode, expect):
    tmp, p = env
    _, spec = _spec(tmp, p, "c" + mode, mode)
    r = LocalExecutor(timeout=60, threads=1).run(spec)
    assert r["status"] == "FAILED" and expect in r["reason"], r
    tdir = Path(spec["study_dir"]) / "trials" / "1"
    assert not (tdir / "worker.pid").exists() and not (tdir / "tmp").exists()


def test_segfaulting_candidate_never_stops_the_study(env):
    tmp, p = env
    st = Study.create(_cfg(p, "segstudy", "segv", extra_models=["dummy"]), tmp / "runs")
    res = st.run()
    assert res["state"] == "COMPLETED" and res["state_reason"]
    rows = {t["candidate"]: t for t in st.store.trials() if t["stage"] == "defaults"}
    assert rows["faulty"]["status"] == "FAILED" and "SIGSEGV" in rows["faulty"]["reason"]
    assert rows["dummy"]["status"] == "COMPLETED" and st.leaderboard()


def test_memory_cap_turns_a_runaway_allocation_into_an_oom_failure(env):
    tmp, p = env
    _, spec = _spec(tmp, p, "oom", "oom")
    t0 = time.time()
    r = LocalExecutor(timeout=60, threads=1, memory_mb=1536).run(spec)
    assert r["status"] == "FAILED" and r["reason"].startswith("OOM"), r
    assert time.time() - t0 < 30


def test_memory_cap_comes_from_the_config_or_environment(env, monkeypatch):
    tmp, p = env
    st = Study.create(_cfg(p, "capcfg", "ok"), tmp / "runs")
    st.cfg["execution"]["memory_mb_per_trial"] = 2048
    st.cfg["execution"]["max_file_mb"] = "junk"
    ex = st._executor()
    assert ex.memory_mb == 2048 and ex.file_mb is None
    del st.cfg["execution"]["memory_mb_per_trial"]
    monkeypatch.setenv("SAI_AUTOML_TRIAL_MEMORY_MB", "512")
    assert st._executor().memory_mb == 512


def test_file_size_cap_stops_a_trial_filling_the_disk(env):
    tmp, p = env
    big = tmp / "big.bin"
    _, spec = _spec(tmp, p, "fsz", "bigfile", path=str(big))
    r = LocalExecutor(timeout=60, threads=1, file_mb=4).run(spec)
    assert r["status"] == "FAILED" and ("File too large" in r["reason"] or "SIGXFSZ" in r["reason"]), r
    assert big.stat().st_size <= 4 << 20


def test_thread_quota_private_tmpdir_and_limits_reach_the_worker(env):
    tmp, p = env
    out = tmp / "env.json"
    _, spec = _spec(tmp, p, "envt", "env", path=str(out))
    r = LocalExecutor(timeout=60, threads=10 ** 6, memory_mb=8192, file_mb=512).run(spec)
    assert r["status"] == "COMPLETED", r
    e = json.loads(out.read_text())
    n = str(os.cpu_count() or 1)                   # an absurd thread request is capped at the machine
    assert all(e["env"][k] == n for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                            "NUMEXPR_NUM_THREADS"))
    tdir = Path(spec["study_dir"]) / "trials" / "1"
    assert e["tempdir"] == str(tdir / "tmp") and not (tdir / "tmp").exists()   # private, removed afterwards
    assert e["as"] == 8192 << 20 and e["fsize"] == 512 << 20


# ---- hung trials ------------------------------------------------------------------------------------------------------
def test_hung_trial_and_its_grandchildren_are_killed_at_the_timeout(env):
    tmp, p = env
    pidf = tmp / "child.pid"
    _, spec = _spec(tmp, p, "hang", "spawn_hang", path=str(pidf))
    t0 = time.time()
    r = LocalExecutor(timeout=3, threads=1).run(spec)
    assert r["status"] == "FAILED" and "timeout" in r["reason"] and time.time() - t0 < 15
    child = int(pidf.read_text())
    assert _wait_for(lambda: not _alive(child), 10), "the trial's grandchild survived the timeout"


def test_study_wall_clock_bounds_a_hung_search_trial(env):
    tmp, p = env
    cfg = _cfg(p, "wall", "hang", extra_models=["dummy"])
    cfg["search"]["max_wall_seconds"] = 4          # the hung trial would otherwise run trial_timeout_seconds (60)
    cfg["models"] = cfg["models"][::-1]           # dummy completes first (a first trial may always finish)
    st = Study.create(cfg, tmp / "runs")
    t0 = time.time()
    res = st.run()
    f = next(t for t in st.store.trials() if t["candidate"] == "faulty")
    assert f["status"] == "FAILED" and "search.max_wall_seconds" in f["reason"], f["reason"]
    assert res["state"] == "COMPLETED" and time.time() - t0 < 30


# ---- cancellation -----------------------------------------------------------------------------------------------------
def test_stop_mid_trial_kills_it_and_resume_reruns_it(env):
    tmp, p = env
    marker = tmp / "hung_once"
    st = Study.create(_cfg(p, "stopmid", "hang_once", marker=str(marker)), tmp / "runs")
    stop = threading.Event()
    threading.Timer(1.5, stop.set).start()
    t0 = time.time()
    res = st.run(stop=stop)
    assert time.time() - t0 < 15
    assert res["state"] == "PAUSED" and "stopped" in res["state_reason"]
    t = st.store.trials()[0]
    assert t["status"] == "CANCELLED" and "cancelled while running" in t["reason"]
    hung = int(marker.read_text())
    assert _wait_for(lambda: not _alive(hung), 10)
    res = st.run()                                   # resume: the interrupted trial runs again, now completes
    assert res["state"] == "COMPLETED"
    assert st.store.trials()[0]["status"] == "COMPLETED"


def test_request_cancel_from_another_thread_ends_the_study_cancelled(env):
    tmp, p = env
    pidf = tmp / "w.pid"
    st = Study.create(_cfg(p, "cxl", "hang", pidfile=str(pidf)), tmp / "runs")
    out = {}
    th = threading.Thread(target=lambda: out.setdefault("res", st.run()))
    th.start()
    assert _wait_for(pidf.exists, 30)
    assert Study(st.dir).request_cancel("tenant cancelled the job") == "CANCELLING"
    th.join(30)
    assert not th.is_alive()
    assert out["res"]["state"] == "CANCELLED" and out["res"]["state_reason"] == "tenant cancelled the job"
    assert all(t["status"] in ("CANCELLED", "SKIPPED") for t in st.store.trials())
    assert _wait_for(lambda: not _alive(int(pidf.read_text())), 10)
    assert st.run()["state"] == "CANCELLED"         # terminal: never resumes


def test_request_cancel_without_a_coordinator_is_immediate_and_terminal(env):
    tmp, p = env
    st = Study.create(_cfg(p, "cxl2", "ok"), tmp / "runs")
    tid = st.store.add("defaults", "faulty", {}, [1], 1.0)
    assert st.request_cancel() == "CANCELLED"
    assert st.status()["state_reason"] == "cancelled by request"
    assert next(t for t in st.store.trials() if t["id"] == tid)["status"] == "CANCELLED"
    assert st.run()["state"] == "CANCELLED" and st.request_cancel() == "CANCELLED"


# ---- crash recovery ---------------------------------------------------------------------------------------------------
def test_coordinator_crash_orphan_worker_is_killed_on_resume(env):
    tmp, p = env
    marker = tmp / "hung_once"
    st = Study.create(_cfg(p, "crash", "hang_once", marker=str(marker)), tmp / "runs")
    code = (f"import sys; sys.path.insert(0, {str(Path(S.__file__).parents[1])!r}); "
            f"from sai_automl.study import Study; Study({str(st.dir)!r}).run()")
    co = subprocess.Popen([sys.executable, "-c", code], env=os.environ.copy())
    try:
        assert _wait_for(marker.exists, 60)
    finally:
        co.kill()
        co.wait()
    orphan = int(marker.read_text())
    assert _alive(orphan)                             # the worker outlived its coordinator
    assert st.state() == "PAUSED" and "crash" in st.status()["state_reason"]
    assert st.store.trials()[0]["status"] == "RUNNING"
    res = st.run()                                    # resume: orphan killed, trial re-run under the same id
    assert _wait_for(lambda: not _alive(orphan), 10)
    assert res["state"] == "COMPLETED" and st.store.trials()[0]["status"] == "COMPLETED"
    assert len([t for t in st.store.trials() if t["stage"] == "defaults"]) == 1


def test_stale_worker_pid_of_a_recycled_pid_is_never_killed(tmp_path):
    other = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        (tmp_path / "worker.pid").write_text(json.dumps({"pid": other.pid, "start": "not-its-start"}))
        assert S.kill_stale_worker(tmp_path) is False and _alive(other.pid)
        (tmp_path / "worker.pid").write_text("garbage")
        assert S.kill_stale_worker(tmp_path) is False and not (tmp_path / "worker.pid").exists()
        (tmp_path / "worker.pid").write_text(json.dumps({"pid": other.pid, "start": S._proc_start(other.pid)}))
        assert S.kill_stale_worker(tmp_path) is True
        other.wait(10)
    finally:
        other.kill()
        other.wait()


def test_executor_exception_fails_the_trial_not_the_study(env):
    tmp, p = env
    st = Study.create(_cfg(p, "exerr", "ok", extra_models=["dummy"], backend="inline"), tmp / "runs")

    class Flaky(InlineExecutor):
        def run(self, spec):
            if spec["candidate"] == "faulty":
                raise OSError("disk full while writing the spec")
            return super().run(spec)
    res = st.run(Flaky())
    assert res["state"] == "COMPLETED"
    f = next(t for t in st.store.trials() if t["candidate"] == "faulty")
    assert f["status"] == "FAILED" and f["reason"].startswith("executor error: OSError")


def test_error_in_the_coordinator_pauses_with_the_reason(env, monkeypatch):
    tmp, p = env
    st = Study.create(_cfg(p, "coerr", "ok", backend="inline"), tmp / "runs")
    monkeypatch.setattr(Study, "_shortlist", lambda self, ex, stop=None: (_ for _ in ()).throw(ValueError("bad")))
    with pytest.raises(ValueError):
        st.run()
    assert st.state() == "PAUSED" and "ValueError: bad" in st.status()["state_reason"]


def test_non_finite_metric_is_a_failed_trial_not_a_nan_on_the_leaderboard(env):
    tmp, p = env
    cfg = _cfg(p, "nanm", "nan", extra_models=["dummy"], backend="inline")
    cfg["protocol"]["primary_metric"] = "log_loss"    # NaN probabilities: log loss NaN on every fold
    st = Study.create(cfg, tmp / "runs")
    st.run()
    f = next(t for t in st.store.trials() if t["candidate"] == "faulty")
    assert f["status"] == "FAILED" and "undefined on every fold" in f["reason"], f
    assert all(np.isfinite(r["primary"]) for r in st.leaderboard())


def test_corrupt_state_files(env):
    tmp, p = env
    st = Study.create(_cfg(p, "corrupt", "ok", backend="inline"), tmp / "runs")
    (st.dir / "profile_cache.json").write_text("{trunc")
    assert S._read_json(st.dir / "profile_cache.json", {}) == {}
    (st.dir / "study.sqlite").write_bytes(b"this is not a database" * 100)
    with pytest.raises(StudyError, match="unreadable"):
        Study(st.dir)


# ---- concurrency ------------------------------------------------------------------------------------------------------
def test_one_coordinator_per_study_across_threads(env):
    tmp, p = env
    st = Study.create(_cfg(p, "thr", "ok", backend="inline"), tmp / "runs")
    lk = st._lock()
    try:
        errs = []

        def other():
            try:
                Study(st.dir).run()
            except StudyError as e:
                errs.append(str(e))
        th = threading.Thread(target=other)
        th.start()
        th.join(30)
        assert errs and "another coordinator" in errs[0]
        assert st._lock() == lk                      # re-entrant in the owning thread
        st._unlock(lk)
    finally:
        st._unlock(lk)
    assert not (st.dir / "coordinator.lock").exists()
    assert st.run()["state"] == "COMPLETED"


def test_two_studies_in_one_process_share_a_root_and_portfolio(env):
    tmp, p = env
    out = {}

    def go(name):
        cfg = _cfg(p, name, "ok", extra_models=["dummy"], backend="inline")
        cfg["search"]["warm_start"] = 2
        out[name] = Study.create(cfg, tmp / "runs").run()
    ths = [threading.Thread(target=go, args=(n,)) for n in ("ta", "tb")]
    [t.start() for t in ths]
    [t.join(120) for t in ths]
    assert out["ta"]["state"] == out["tb"]["state"] == "COMPLETED"
    entries = portfolio.load(tmp / "runs" / "portfolio.json")
    assert {e["study"] for e in entries} == {"ta", "tb"}
    assert not [f for f in (tmp / "runs").iterdir() if f.name.endswith(".tmp")]


def test_portfolio_concurrent_records_and_corrupt_file(tmp_path):
    pf = tmp_path / "portfolio.json"
    meta = {"task": "tabular_classification", "kind": "tabular", "n": 10}
    ths = [threading.Thread(target=portfolio.record, args=(pf, f"s{i}", meta,
                                                           [{"candidate": "dummy", "config": {}, "primary": 0.5}],
                                                           "accuracy", False)) for i in range(16)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    assert len(portfolio.load(pf)) == 16
    pf.write_text("[{\"study\": \"x\", \"meta\": 3}, {broken")
    assert portfolio.load(pf) == [] and portfolio.suggest(pf, meta, 3) == []
    pf.write_text(json.dumps([{"study": "x", "meta": {**meta, "n": "lots"}, "configs": [
        {"candidate": "dummy", "config": {}}]}, {"meta": {}, "configs": "nope"}]))
    assert [s["candidate"] for s in portfolio.suggest(pf, meta, 3)] == ["dummy"]


# ---- names ------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("sid", ["../x", "a/b", "", "..", "x" * 65, "s\x00", "/etc"])
def test_open_study_refuses_paths_as_ids(tmp_path, sid):
    with pytest.raises(StudyError, match="invalid study id"):
        open_study(tmp_path, sid)


@pytest.mark.parametrize("cid", [["dummy"], {"id": "x"}, None, 3, "x" * 10_000, "../../etc/passwd"])
def test_registry_unknown_or_malicious_ids_are_key_errors(cid):
    with pytest.raises(KeyError) as e:
        registry.get(cid)
    assert len(str(e.value)) < 300


# ---- determinism ------------------------------------------------------------------------------------------------------
def test_same_seed_same_trials_and_scores(env):
    tmp, p = env
    runs = []
    for name in ("d1", "d2"):
        cfg = _cfg(p, name, "ok", extra_models=["dummy", "linear"], backend="inline")
        cfg["search"].update(max_trials=4, sampler="random", startup_random_trials=4)
        st = Study.create(cfg, tmp / "runs")
        st.run()
        runs.append([(t["stage"], t["candidate"], json.dumps(t["config"], sort_keys=True), t["status"],
                      (t["result"] or {}).get("primary")) for t in st.store.trials()])
    assert runs[0] == runs[1] and any(r[0] == "random" for r in runs[0])
