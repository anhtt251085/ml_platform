# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Round 22: the SAI compile / firmware / host-run path as a multi-tenant service sees it. Every compiler and
toolchain process is bounded (timeout, cancel, process-group kill, memory / file-size caps, private cwd and TMPDIR,
a machine-wide slot cap), tenant input never reaches a command line or generated C unchecked, and compiler output is
scrubbed before a customer sees it. A fake `sai` (shell scripts) stands in for the compiler: no SAI checkout needed."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from backend import baselines, config, db, firmware, jobqueue, opgaps, sai_engine, seqfront  # noqa: E402

db.init()


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:                                   # a zombie (exited, not yet reaped by its parent) is not running
        return Path(f"/proc/{pid}/stat").read_text().split(")")[1].split()[0] != "Z"
    except OSError:
        return False


def _wait_dead(pid: int, t: float = 5.0) -> bool:
    end = time.time() + t
    while time.time() < end:
        if not _alive(pid):
            return True
        time.sleep(0.05)
    return False


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """fake(body) -> a `sai` shell script with that body installed as SAI_BIN; slots in a private dir."""
    monkeypatch.setattr(sai_engine, "SLOT_DIR", str(tmp_path / "slots"))
    monkeypatch.setattr(sai_engine, "GRACE", 0.5)

    def make(body: str, name: str = "sai") -> Path:
        p = tmp_path / name
        p.write_text("#!/bin/sh\n" + body + "\n")
        p.chmod(0o755)
        monkeypatch.setattr(config, "SAI_BIN", str(p))
        return p
    return make


def _onnx(path: Path) -> Path:
    path.write_bytes(b"\x08\x07\x12\x04test" + b"\x00" * 32)     # starts like a ModelProto (ir_version field)
    return path


def _tmp_left() -> list:
    d = config.DATA_DIR / "tmp"
    return [p.name for p in d.iterdir() if p.name.startswith("proc-")] if d.exists() else []


# ---- timeouts, cancel, process groups ------------------------------------------------------------------------------
def test_timeout_kills_the_whole_process_group(fake, tmp_path):
    pidf = tmp_path / "child.pid"
    fake(f"sleep 60 & echo $! > {pidf}\nsleep 60")
    t0 = time.time()
    with pytest.raises(sai_engine.SaiFailure) as e:
        sai_engine.run(["estimate", "x"], timeout=1)
    assert e.value.detail.get("code") == "sai.timeout" and "timed out" in str(e.value)
    assert time.time() - t0 < 10
    assert _wait_dead(int(pidf.read_text())), "a grandchild of the compiler survived the timeout"
    assert not _tmp_left()


def test_cancel_stops_a_running_compile_within_seconds(fake, tmp_path):
    pidf = tmp_path / "child.pid"
    fake(f"sleep 60 & echo $! > {pidf}\nsleep 60")
    job = jobqueue.create("analyze", {"model_path": "x"})
    tok = opgaps.JOB.set((job["id"], "analyze", None))
    try:
        threading.Timer(1.0, jobqueue.cancel, args=(job["id"],)).start()
        t0 = time.time()
        with pytest.raises(InterruptedError):            # the job runner maps it to "cancelled"
            sai_engine.run(["compile", "x"], timeout=600)
        assert time.time() - t0 < 10
    finally:
        opgaps.JOB.reset(tok)
    assert _wait_dead(int(pidf.read_text()))
    assert not _tmp_left()


def test_cancelled_job_never_starts_the_compiler(fake, tmp_path):
    ran = tmp_path / "ran"
    fake(f"touch {ran}")
    job = jobqueue.create("analyze", {"model_path": "x"})
    jobqueue.cancel(job["id"])
    tok = opgaps.JOB.set((job["id"], "analyze", None))
    try:
        with pytest.raises(sai_engine.Cancelled):
            sai_engine.run(["compile", "x"])
    finally:
        opgaps.JOB.reset(tok)
    assert not ran.exists()


def test_build_explored_does_not_swallow_a_cancel(monkeypatch):
    def cancelled(*a, **k):
        raise sai_engine.Cancelled("cancelled")
    monkeypatch.setattr(sai_engine, "compile_build", cancelled)
    ex = {"ranking": [{"name": "full_a", "candidate_id": "c1", "workspace": {"value": 100},
                       "rank_score": {"value": 5, "basis": "kernel"}}]}
    with pytest.raises(InterruptedError):
        sai_engine.build_explored(Path("m.onnx"), "cortex-m7", ex, set(), {}, 1000, None, None, None, 3)


# ---- resource caps ---------------------------------------------------------------------------------------------------
def test_file_size_cap_stops_a_runaway_writer(fake, monkeypatch, tmp_path):
    monkeypatch.setattr(sai_engine, "FILE_MB", 1)
    fake(f"head -c 5000000 /dev/zero > {tmp_path}/huge.bin\nexit 3")
    with pytest.raises(sai_engine.SaiFailure) as e:
        sai_engine.run(["compile", "x"], timeout=30)
    assert (tmp_path / "huge.bin").stat().st_size <= 2 ** 20
    assert "exited" in str(e.value)


_GROW = ("import time\nkeep = []\nfor _ in range(60):\n    keep.append(b'x' * (20 << 20))\n    time.sleep(0.05)\n"
         "time.sleep(30)\n")
_RESERVE = ("import mmap\nnoreserve = getattr(mmap, 'MAP_NORESERVE', 0x4000)   # Linux value; Python < 3.12 lacks it\n"
            "m = mmap.mmap(-1, 1 << 40, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS | noreserve)\n"
            "m[0:1] = b'x'\nprint('reserved')\n")


def test_memory_cap_applies_to_the_compiler_and_its_children(fake, monkeypatch, tmp_path):
    """The SAI tools' cap is the resident memory of the whole process group: a child (here a grandchild of the
    worker, as an ASan harness is) that keeps allocating is stopped with a typed error."""
    monkeypatch.setattr(sai_engine, "MEMORY_MB", 300)
    (tmp_path / "grow.py").write_text(_GROW)
    fake(f"{sys.executable} {tmp_path / 'grow.py'}\necho done")          # not exec: python is a child of sh
    t0 = time.monotonic()
    with pytest.raises(sai_engine.SaiFailure, match="more than 300 MB") as e:
        sai_engine.run(["compile", "x"], timeout=60)
    assert e.value.detail["code"] == "sai.memory" and e.value.detail["rss_mb"] > 300
    assert time.monotonic() - t0 < 20


def test_sai_tools_may_reserve_address_space_like_addresssanitizer(fake, monkeypatch, tmp_path):
    """The SAI tools build and run AddressSanitizer harnesses of the C they generate; ASan reserves ~16 TB of address
    space at start-up, so an RLIMIT_AS on them made every sanitizer check fail (round 22 SAI suite)."""
    monkeypatch.setattr(sai_engine, "MEMORY_MB", 300)
    (tmp_path / "reserve.py").write_text(_RESERVE)
    fake(f"exec {sys.executable} {tmp_path / 'reserve.py'}")
    proc = sai_engine.run_bounded([str(config.SAI_BIN)], 60, watch_rss=True)
    assert proc.returncode == 0 and "reserved" in proc.stdout, proc.stderr


def test_plain_host_programs_keep_the_address_space_cap(monkeypatch, tmp_path):
    monkeypatch.setattr(sai_engine, "MEMORY_MB", 300)
    (tmp_path / "reserve.py").write_text(_RESERVE)
    proc = sai_engine.run_bounded([sys.executable, str(tmp_path / "reserve.py")], 60)
    assert proc.returncode != 0 and "reserved" not in proc.stdout
    assert "MemoryError" in proc.stderr or "Cannot allocate" in proc.stderr, proc.stderr     # refused by the cap


def test_group_rss_counts_every_process_of_the_group():
    p = subprocess.Popen([sys.executable, "-c", "import subprocess, sys, time\n"
                          "c = subprocess.Popen([sys.executable, '-c', 'b = b\"x\" * (80 << 20); import time; "
                          "time.sleep(30)'])\ntime.sleep(30)"], start_new_session=True)
    try:
        end, rss = time.time() + 15, 0
        while time.time() < end and rss < 80 << 20:
            rss = sai_engine.group_rss(p.pid)
            time.sleep(0.1)
        assert rss >= 80 << 20, rss
    finally:
        os.killpg(p.pid, signal.SIGKILL)
        p.wait()


def test_huge_output_is_refused_not_loaded(fake, monkeypatch):
    monkeypatch.setattr(sai_engine, "MAX_OUTPUT_BYTES", 1000)
    fake("head -c 50000 /dev/zero | tr '\\0' 'x'")
    with pytest.raises(sai_engine.SaiFailure) as e:
        sai_engine.run(["estimate", "x"])
    assert e.value.detail["code"] == "sai.output_too_large"


def test_crash_is_reported_with_the_signal(fake):
    fake("kill -SEGV $$")
    with pytest.raises(sai_engine.SaiFailure, match="SIGSEGV"):
        sai_engine.run(["compile", "x"])


# ---- private dirs, environment, concurrency ----------------------------------------------------------------------------
def test_each_run_has_a_private_cwd_and_tmpdir_removed_afterwards(fake, monkeypatch):
    monkeypatch.setenv("SAI_PLATFORM_SECRET_KEY", "s3cret")
    monkeypatch.setenv("SAI_PLATFORM_DB_URL", "postgresql://u:pw@h/db")
    fake('printf \'{"cwd": "%s", "tmp": "%s", "secret": "%s", "db": "%s", "safe": "%s"}\' "$PWD" "$TMPDIR" '
         '"$SAI_PLATFORM_SECRET_KEY" "$SAI_PLATFORM_DB_URL" "$PYTHONSAFEPATH"')
    outs = []
    ths = [threading.Thread(target=lambda: outs.append(sai_engine.run(["targets"]))) for _ in range(4)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    assert len(outs) == 4
    assert len({o["tmp"] for o in outs}) == 4 and len({o["cwd"] for o in outs}) == 4     # no two runs share a dir
    for o in outs:
        assert o["tmp"].startswith(o["cwd"]) and o["cwd"] != str(config.DATA_DIR)
        assert not Path(o["cwd"]).exists()
        assert o["secret"] == "" and o["db"] == "" and o["safe"] == "1"


def test_parallel_compiles_are_capped_per_machine(fake, monkeypatch, tmp_path):
    monkeypatch.setattr(sai_engine, "MAX_PARALLEL", 2)
    log = tmp_path / "log"
    fake(f"echo start $(date +%s.%N) >> {log}\nsleep 0.6\necho end $(date +%s.%N) >> {log}\necho '{{}}'")
    ths = [threading.Thread(target=sai_engine.run, args=(["compile", "x"],)) for _ in range(5)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    ev = sorted((float(ts), kind) for kind, ts in (ln.split() for ln in log.read_text().splitlines()))
    running = peak = 0
    for _, kind in ev:
        running += 1 if kind == "start" else -1
        peak = max(peak, running)
    assert len(ev) == 10 and peak <= 2


def test_cheap_commands_do_not_wait_for_a_slot(fake, monkeypatch):
    monkeypatch.setattr(sai_engine, "MAX_PARALLEL", 1)
    fake("echo '{\"targets\": []}'")
    with sai_engine.compile_slot():                     # every slot busy
        assert sai_engine.run(["targets"]) == {"targets": []}
        with pytest.raises(sai_engine.SaiFailure, match="compile slots"):
            with sai_engine.compile_slot(wait=0.3):
                pass


def test_slot_of_a_dead_worker_kills_its_orphaned_compiler(fake, monkeypatch, tmp_path):
    monkeypatch.setattr(sai_engine, "MAX_PARALLEL", 1)
    orphan = subprocess.Popen(["sleep", "60"], start_new_session=True)
    try:
        d = sai_engine._slot_dir()
        (d / "slot0").write_text(json.dumps({"pgid": orphan.pid, "start": sai_engine._proc_start(orphan.pid),
                                             "owner": 999999}))
        with sai_engine.compile_slot():
            pass
        orphan.wait(timeout=5)
        assert orphan.returncode == -signal.SIGKILL
        assert (d / "slot0").read_text() == ""
    finally:
        if orphan.poll() is None:
            orphan.kill()


# ---- SAI not installed -------------------------------------------------------------------------------------------------
def test_missing_sai_is_a_clear_typed_failure(monkeypatch, tmp_path):
    monkeypatch.setattr(config, "SAI_BIN", "/nonexistent/sai")
    with pytest.raises(sai_engine.SaiUnavailable, match="not installed"):
        sai_engine.run(["targets"])
    assert sai_engine.version() == {"sai": "unknown"}
    assert all(r.get("toolchain") for r in sai_engine.target_status() if r["status"] != "roadmap")
    monkeypatch.setattr(config, "SAI_REPO", "")
    with pytest.raises(sai_engine.SaiUnavailable, match="SAI_REPO"):
        seqfront.compile(_onnx(tmp_path / "m.onnx"), "md6605", tmp_path / "o", tmp_path / "d.npz", None, "balanced")


def test_compiler_vanishing_after_check_is_still_typed(monkeypatch):
    monkeypatch.setattr(sai_engine, "available", lambda: True)
    monkeypatch.setattr(config, "SAI_BIN", "/nonexistent/sai")
    with pytest.raises(sai_engine.SaiUnavailable, match="could not be started"):
        sai_engine.run(["compile", "x"])
    assert not _tmp_left()


# ---- hostile model files and arguments ----------------------------------------------------------------------------------
@pytest.mark.parametrize("name,data,code", [
    ("m.onnx", b"", "model.empty"),
    ("m.onnx", b"PK\x03\x04zipfile" * 4, "model.format"),
    ("m.onnx", b"\x80\x04\x95pickle" * 4, "model.format"),
    ("m.tflite", b"\x00\x00\x00\x00XXXX" * 4, "model.format"),
    ("m.py", b"import os", "model.format"),
])
def test_hostile_model_files_are_refused_before_the_compiler_runs(fake, tmp_path, name, data, code):
    ran = tmp_path / "ran"
    fake(f"touch {ran}")
    m = tmp_path / name
    m.write_bytes(data)
    with pytest.raises(sai_engine.ModelRejected) as e:
        sai_engine.compile_build(m, "cortex-m7", "fast", tmp_path / "out")
    assert e.value.detail["code"] == code and str(tmp_path) not in str(e.value)
    assert not ran.exists()


def test_oversized_and_missing_models_are_refused(fake, monkeypatch, tmp_path):
    fake("exit 0")
    monkeypatch.setattr(sai_engine, "MAX_MODEL_BYTES", 1000)
    big = tmp_path / "big.onnx"
    big.write_bytes(b"\x08\x07" + b"\x00" * 5000)
    with pytest.raises(sai_engine.ModelRejected, match="limit"):
        sai_engine.inspect(big)
    with pytest.raises(sai_engine.ModelRejected, match="not found"):
        sai_engine.plan_search(tmp_path / "gone.onnx", 1000, 1, ["cortex-m7"])
    d = tmp_path / "dir.onnx"
    d.mkdir()
    with pytest.raises(sai_engine.ModelRejected, match="not a file"):
        sai_engine.estimate(d, "cortex-m7", "fast")


@pytest.mark.parametrize("kw", [
    {"target": "cortex-m7 --output /etc"}, {"target": "../../x"}, {"objective": "--format=text"},
    {"plan": "--output=/tmp/x"}, {"plan": "a b"}, {"plan": "x;rm -rf /"}, {"plan": "ok", "candidate_id": "-v"},
    {"plan": "../../etc/passwd"},
])
def test_tenant_values_never_become_options(fake, tmp_path, kw):
    ran = tmp_path / "ran"
    fake(f"touch {ran}")
    args = {"target": "cortex-m7", "objective": "fast", "plan": None, "candidate_id": None, **kw}
    with pytest.raises(sai_engine.SaiFailure, match="invalid"):
        sai_engine.compile_build(_onnx(tmp_path / "m.onnx"), args["target"], args["objective"], tmp_path / "o",
                                 args["plan"], args["candidate_id"])
    assert not ran.exists()


def test_valid_arguments_reach_the_compiler_as_absolute_paths(fake, tmp_path, monkeypatch):
    argf = tmp_path / "args"
    fake(f'for a in "$@"; do echo "$a"; done > {argf}\necho "{{}}"')
    _onnx(tmp_path / "m.onnx")
    monkeypatch.chdir(tmp_path)                       # relative paths in, absolute paths on the command line
    sai_engine.compile_build(Path("m.onnx"), "md6605", "min-ram", Path("out"), "full_ws_123", "cand-7:a")
    args = argf.read_text().split("\n")
    assert args[:2] == ["compile", str(tmp_path / "m.onnx")]
    assert str(tmp_path / "out") in args and "full_ws_123" in args and "cand-7:a" in args


# ---- what a customer sees of compiler output ---------------------------------------------------------------------------
def test_compiler_traceback_and_private_paths_are_scrubbed(fake, monkeypatch, tmp_path):
    repo = tmp_path / "private_sai"
    monkeypatch.setattr(config, "SAI_REPO", str(repo))
    tb = (f'Traceback (most recent call last):\n  File "{repo}/sai/lowering/secret_pass.py", line 42, in lower\n'
          f'    magic = _proprietary_tile(x, 17)\n            ^^^^^^^^^^^^^^^\n'
          f'ValueError: bad tile in {repo}/sai/lowering/secret_pass.py for {config.DATA_DIR}/jobs/job_1/m.onnx\n'
          f'{repo}/src/k.h:12:3: error: oops\n   12 |   int secret_kernel_table[] = {{1,2}};\n      |   ^~~\n')
    (tmp_path / "tb.txt").write_text(tb)
    fake(f"cat {tmp_path}/tb.txt >&2\nexit 1")
    with pytest.raises(sai_engine.SaiFailure) as e:
        sai_engine.run(["compile", "x"])
    msg = str(e.value)
    assert "ValueError: bad tile" in msg and "jobs/job_1/m.onnx" in msg
    for leak in (str(repo), "secret_pass", "_proprietary_tile", "magic =", "secret_kernel_table", "line 42",
                 str(config.DATA_DIR)):
        assert leak not in msg, leak
    assert "<sai>" in msg


def test_structured_sai_error_reason_is_scrubbed(fake, monkeypatch, tmp_path):
    repo = tmp_path / "private_sai"
    monkeypatch.setattr(config, "SAI_REPO", str(repo))
    err = {"error": {"code": "graph.bad", "reason": f"cannot read {repo}/sai/x.py at /opt/build/internal/y.c"}}
    fake(f"echo '{json.dumps(err)}'\nexit 2")
    with pytest.raises(sai_engine.SaiFailure) as e:
        sai_engine.run(["estimate", "x"])
    assert str(repo) not in str(e.value) and "/opt/build" not in str(e.value) and "y.c" in str(e.value)


def test_sai_front_failure_is_scrubbed(monkeypatch, tmp_path):
    repo = tmp_path / "sai_repo"
    (repo / "sai_front").mkdir(parents=True)
    (repo / "sai_front" / "cli.py").write_text("")
    (repo / "extensions" / "sai_xmodels").mkdir(parents=True)
    monkeypatch.setattr(config, "SAI_REPO", str(repo))
    monkeypatch.setattr(sai_engine, "SLOT_DIR", str(tmp_path / "slots"))
    launcher = tmp_path / "sai-front"
    launcher.write_text(f"#!/bin/sh\necho 'Traceback (most recent call last):' >&2\n"
                        f"echo '  File \"{repo}/sai_front/q.py\", line 9, in f' >&2\necho '    hidden_code()' >&2\n"
                        f"echo 'RuntimeError: quantizer failed in {repo}/sai_front/q.py' >&2\nexit 1\n")
    launcher.chmod(0o755)
    monkeypatch.setattr(seqfront, "LAUNCHER", str(launcher))
    with pytest.raises(sai_engine.SaiFailure) as e:
        seqfront.compile(_onnx(tmp_path / "m.onnx"), "md6605", tmp_path / "out", tmp_path / "d.npz", None, "balanced")
    msg = str(e.value) + json.dumps(e.value.detail)
    assert "RuntimeError: quantizer failed" in msg
    assert str(repo) not in msg and "hidden_code" not in msg and "q.py" not in msg
    with pytest.raises(sai_engine.SaiFailure, match="invalid target"):
        seqfront.compile(_onnx(tmp_path / "m.onnx"), "md6605 --x", tmp_path / "out", tmp_path / "d.npz", None,
                         "balanced")


def test_xmodels_header_errors_are_typed(tmp_path):
    (tmp_path / "sai_xm_model.h").write_text("#define SAI_XM_INPUT_SCALE garbage\n")
    with pytest.raises(sai_engine.SaiFailure, match="SAI_XM_INPUT_SCALE"):
        seqfront.io_quant(tmp_path)
    with pytest.raises(sai_engine.SaiFailure, match="no sai_xm_model.h"):
        seqfront.io_quant(tmp_path / "missing")


# ---- generated firmware -------------------------------------------------------------------------------------------------
def _pre(task="regression", **kw):
    pre = {"mean": [0.0, 1.0], "std": [1.0, 2.0], "input": {"scale": 0.05, "zero_point": 0},
           "output": {"scale": 0.1, "zero_point": -3}, "labels": ["a", "b"], "task": task,
           "y_stats": (10.0, 2.0), "threshold": 0.5}
    pre.update(kw)
    return pre


def test_template_name_and_label_cannot_inject_code_into_generated_c(tmp_path):
    evil = "x */ int injected_symbol = 1; /* y"
    tpl = {"name": evil, "labels": [evil]}
    h = firmware._app_header(_pre(), tpl)
    m = firmware._example_main(_pre(), tpl)
    for src in (h, m):
        code = "".join(seg.split("*/", 1)[-1] for seg in src.split("/*"))           # text outside comments
        assert "injected_symbol" not in code
    import shutil
    if shutil.which("gcc") and shutil.which("nm"):                                                     # the header compiles, symbol-free
        (tmp_path / "sai_app.h").write_text(h)
        (tmp_path / "t.c").write_text('#include "sai_app.h"\nint main(void){return sai_app_decode(0) > 1e9f;}\n')
        r = subprocess.run(["gcc", "-c", "-o", str(tmp_path / "t.o"), str(tmp_path / "t.c")], capture_output=True)
        assert r.returncode == 0, r.stderr
        nm = subprocess.run(["nm", str(tmp_path / "t.o")], capture_output=True, text=True).stdout
        assert "injected_symbol" not in nm


@pytest.mark.parametrize("bad", [{"std": [1.0, 0.0]}, {"mean": [float("nan"), 0.0]},
                                 {"input": {"scale": float("inf"), "zero_point": 0}},
                                 {"y_stats": (float("nan"), 1.0)}])
def test_degenerate_quantizer_is_a_clear_error(bad):
    with pytest.raises(ValueError, match="sai_app.h"):
        firmware._app_header(_pre(**bad), {"name": "t", "labels": ["y"]})


# ---- customer-entered baseline numbers --------------------------------------------------------------------------------
def test_measured_baseline_rejects_non_finite_values(tmp_path):
    jid = "job_r22base"
    with pytest.raises(ValueError, match="finite"):
        baselines.save_measured(jid, "cortex-m7", {"ram": "nan"})
    with pytest.raises(ValueError, match="finite"):
        baselines.save_measured(jid, "cortex-m7", {"flash": -5})
    out = baselines.save_measured(jid, "cortex-m7", {"ram": 1000, "runtime": "TFLM"})
    assert out["cortex-m7"]["ram"] == 1000.0
    p = config.DATA_DIR / "jobs" / jid / "baseline_measured.json"
    p.write_text("{broken")
    assert baselines.save_measured(jid, "md6605", {"ram": 5})["md6605"]["ram"] == 5.0
    assert not [x for x in p.parent.iterdir() if x.name.endswith(".tmp")]


def test_regression_run_stops_on_cancel(monkeypatch):
    from backend import regression

    def cancelled(*a, **k):
        raise sai_engine.Cancelled("cancelled")
    monkeypatch.setattr(sai_engine, "plan_search", cancelled)
    monkeypatch.setattr(sai_engine, "version", lambda: {"sai": "t"})

    class Ctx(regression._Cli):
        def log(self, line):
            pass
    tpl = [t for t in regression.store.templates() if t["id"] == "dcdc-fault"]
    monkeypatch.setattr(regression.store, "templates", lambda: tpl)
    with pytest.raises(InterruptedError):
        regression.run(Ctx(), {"hil": False})
    assert np is not None
