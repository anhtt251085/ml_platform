# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""The platform's only door into the SAI compiler: the supported `sai` command, run as a subprocess with JSON output.

Nothing here imports compiler internals, so the platform tracks SAI releases through the CLI contract
(`sai estimate`, `sai explore`, `sai compile`, `sai verify`, `sai inspect`, `sai targets`).

Evidence discipline: SAI labels every number (static_exact, linked_exact, proven_upper_bound, measured, estimate,
unavailable). The platform keeps those labels and adds its own, clearly separated:
  * "sai_cost_model"  - SAI's kernel cost model rank score on a measured kernel catalog (uncalibrated cycles);
  * "heuristic"       - MACs x cycles-per-MAC for the target/plan family, a planning number only;
  * "calibrated"      - the same fit after board-farm measurements of similar programs;
  * "measured"        - a board run of this exact build.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

from . import config  # noqa: F401  (also used for the tmp build root)

# Board budgets come from the compiler's own profiles (profiles/*.json); clocks from the measured sessions.
TARGETS = {
    "md6605": {
        "id": "md6605", "name": "Sanken MD6605", "core": "RV32IMAFC", "clock_hz": 66_666_666,
        "flash_total": 131072, "ram_total": 8192,
        "budget": {"flash": 65536, "workspace": 4096, "stack": 2048},
        "notes": "8 KB SRAM power-control MCU. AI arena 4 KB, AI ROM 64 KB (half of ReRAM). Softmax forbidden.",
        "status": "available",
    },
    "cortex-m7": {
        "id": "cortex-m7", "name": "STM32H753 (Cortex-M7)", "core": "Cortex-M7 + DSP ext.", "clock_hz": 480_000_000,
        "flash_total": 2097152, "ram_total": 524288,
        "budget": {"flash": 1048576, "workspace": 262144, "stack": 4096},
        "notes": "NUCLEO-H753ZI reference. SMLAD/SXTB16 kernels in SAI Professional.",
        "status": "available",
    },
    "host-cpu": {
        "id": "host-cpu", "name": "Host CPU (x86-64/arm64)", "core": "hosted C", "clock_hz": None,
        "flash_total": None, "ram_total": None, "budget": {}, "notes": "Functional reference and exact accuracy check.",
        "status": "reference",
    },
}
ROADMAP_TARGETS = [
    {"id": "cortex-m4", "name": "Cortex-M4F (STM32L4/G4)", "status": "roadmap"},
    {"id": "cortex-m33", "name": "Cortex-M33 (nRF54, STM32U5)", "status": "roadmap"},
    {"id": "cortex-m55", "name": "Cortex-M55 + Ethos-U55", "status": "roadmap"},
    {"id": "esp32-s3", "name": "ESP32-S3 (Xtensa LX7)", "status": "roadmap"},
    {"id": "rv32-generic", "name": "Generic RV32IMC", "status": "roadmap"},
]
MCU_TARGETS = ("md6605", "cortex-m7")
OBJECTIVES = ("fast", "min-ram", "min-code")

# Planning heuristic, cycles per MAC by target and plan family (replaced by calibration when boards report).
# cortex-m7 fast ~1.0: MLPerf Tiny ResNet-8 (12.5 M MACs) measured 12.96 M cycles on the H753 (2026-11-12 session).
CYCLES_PER_MAC = {
    ("cortex-m7", "fast"): 1.05, ("cortex-m7", "min-ram"): 1.6, ("cortex-m7", "min-code"): 3.2,
    ("md6605", "fast"): 3.0, ("md6605", "min-ram"): 4.0, ("md6605", "min-code"): 6.0,
}
CALL_OVERHEAD_CYCLES = 1500


class SaiFailure(RuntimeError):
    def __init__(self, message: str, detail: dict | None = None):
        super().__init__(message)
        self.detail = detail or {}


class SaiUnavailable(SaiFailure):
    """No SAI compiler on this server (not installed, SAI_REPO unset, or the command cannot be started)."""


class ModelRejected(SaiFailure):
    """The model file is refused before the compiler sees it (missing, empty, too large, not ONNX / TFLite)."""


class Cancelled(InterruptedError):
    """The job was cancelled while a compiler / toolchain process ran (its process group was terminated)."""


log = logging.getLogger(__name__)


# ---- bounded subprocesses (round 22) -----------------------------------------------------------------------------
# Every process the platform starts here (the SAI compiler, the SAI front end, the host C compiler and the programs it
# builds) runs in its own session with: a wall-clock timeout, the job's cancel flag polled while it runs, the whole
# process group terminated on timeout / cancel / exit (nothing it spawned survives), an address-space cap, a file-size
# cap, no core dumps, a private working and temp directory removed afterwards, its output in files (bounded reads, no
# pipe deadlock), and a machine-wide cap on parallel compiler processes (flock slots shared by every worker process).
def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name) or default)
    except ValueError:
        return default


MEMORY_MB = _env_int("SAI_COMPILE_MEMORY_MB", 8192)          # address-space cap per compiler process (0: none)
FILE_MB = _env_int("SAI_COMPILE_FILE_MB", 1024)              # largest file a compiler process may write (0: none)
MAX_PARALLEL = _env_int("SAI_MAX_PARALLEL", max(1, min(4, os.cpu_count() or 1)))   # per machine
SLOT_WAIT_SECONDS = _env_int("SAI_SLOT_WAIT_SECONDS", 3600)   # longest wait for a free compile slot
SLOT_DIR = os.environ.get("SAI_SLOT_DIR", "")                 # default: <system temp>/sai-platform-slots-<uid>
MAX_MODEL_BYTES = _env_int("SAI_MAX_MODEL_MB", 256) * 2 ** 20  # a model the compiler is given (MCU models are small)
MAX_OUTPUT_BYTES = 64 * 2 ** 20                               # JSON report read back from a compiler process
POLL = 0.2
CANCEL_POLL = 1.0
RSS_POLL = 0.5                 # watch_rss: how often the process group's resident memory is sampled
GRACE = 3.0
# commands that hold a compile slot (the cheap metadata ones never wait behind builds)
SLOTTED = {"compile", "explore", "estimate", "verify", "certify"}


def _job_cancelled() -> bool:
    """The running job's cancel flag (the job id comes from the job runner's context)."""
    from . import opgaps
    ctx = opgaps.JOB.get()
    if not ctx or not ctx[0]:
        return False
    try:
        from . import db
        with db.conn() as c:
            r = c.execute("SELECT cancel_requested FROM jobs WHERE id=?", (ctx[0],)).fetchone()
        return bool(r and r[0])
    except Exception:                       # noqa: BLE001 - a database hiccup must not fail a build
        return False


def _proc_start(pid: int):
    """Start time of a process (Linux /proc, clock ticks since boot): tells a live pid from a recycled one."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return int(stat[stat.rindex(")") + 2:].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def _slot_dir() -> Path:
    d = Path(SLOT_DIR) if SLOT_DIR else Path(tempfile.gettempdir()) / f"sai-platform-slots-{os.getuid()}"
    d.mkdir(parents=True, exist_ok=True, mode=0o700)
    return d


def _reap_stale_slot(f) -> None:
    """A slot file still naming a process group means its holder died mid-run (a normal release empties it): kill
    that orphaned group if it is still the same process (pid and start time), so it stops using the machine."""
    try:
        f.seek(0)
        info = json.loads(f.read() or "null")
    except (OSError, ValueError):
        info = None
    if isinstance(info, dict):
        pid = info.get("pgid")
        if isinstance(pid, int) and pid > 1 and info.get("start") is not None and _proc_start(pid) == info["start"]:
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(pid, signal.SIGKILL)
                log.warning("killed orphaned compiler process group %s (its worker died)", pid)
    f.seek(0)
    f.truncate()


@contextlib.contextmanager
def compile_slot(cancelled=None, wait: float | None = None):
    """One of MAX_PARALLEL machine-wide compiler slots (an flock on a slot file; the kernel releases it when the
    holder dies). Waits for a free one, honouring the job's cancel flag; raises SaiFailure when none frees up."""
    import fcntl
    cancelled = cancelled or _job_cancelled
    n = max(1, int(MAX_PARALLEL))
    d = _slot_dir()
    end = time.monotonic() + (SLOT_WAIT_SECONDS if wait is None else wait)
    next_cancel = 0.0
    while True:
        for i in range(n):
            f = open(d / f"slot{i}", "a+")
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                f.close()
                continue
            try:
                _reap_stale_slot(f)
                yield f
            finally:
                with contextlib.suppress(OSError):
                    f.seek(0)
                    f.truncate()
                    fcntl.flock(f, fcntl.LOCK_UN)
                f.close()
            return
        now = time.monotonic()
        if now >= next_cancel:
            if cancelled():
                raise Cancelled("cancelled")
            next_cancel = now + CANCEL_POLL
        if now >= end:
            raise SaiFailure(f"all {n} compile slots of this server stayed busy; try again later",
                             {"code": "sai.busy"})
        time.sleep(POLL)


def _limits(memory_mb: int, file_mb: int, cpu_s: int | None, address_space: bool = True):
    def apply():                                # runs in the child between fork and exec: setrlimit only
        import resource
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        if address_space and memory_mb and memory_mb > 0:
            b = int(memory_mb) * 2 ** 20
            resource.setrlimit(resource.RLIMIT_AS, (b, b))
        if file_mb and file_mb > 0:
            b = int(file_mb) * 2 ** 20
            resource.setrlimit(resource.RLIMIT_FSIZE, (b, b))
        if cpu_s:                                # backstop for an orphan whose worker died: it cannot spin forever
            resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 30))
    return apply


_PAGE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096


def group_rss(pgid: int) -> int:
    """Resident bytes of every process in a process group (Linux /proc; 0 where /proc is not there)."""
    total = 0
    try:
        names = os.listdir("/proc")
    except OSError:
        return 0
    for name in names:
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat", "rb") as f:
                st = f.read()
        except OSError:                          # exited meanwhile, or not ours to read
            continue
        fields = st[st.rfind(b")") + 2:].split()
        try:                                     # after "pid (comm) ": state ppid pgrp ... rss is the 22nd
            if int(fields[2]) == pgid:
                total += int(fields[21]) * _PAGE
        except (IndexError, ValueError):
            continue
    return total


def _exited(p) -> bool:
    """True once the process has exited, without reaping it: its process group id stays ours until cleaned up."""
    if p.returncode is not None:
        return True
    try:
        return os.waitid(os.P_PID, p.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None
    except (AttributeError, ChildProcessError, OSError):
        return p.poll() is not None


def _kill_group(p, grace: float = GRACE):
    """SIGTERM then SIGKILL to the process group (also whatever the process left running in it), then reap."""
    if p.returncode is None:
        if not _exited(p):
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(p.pid, signal.SIGTERM)
            t = time.monotonic() + grace
            while not _exited(p) and time.monotonic() < t:
                time.sleep(0.05)
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(p.pid, signal.SIGKILL)
    with contextlib.suppress(subprocess.TimeoutExpired):
        p.wait(timeout=30)


def _tail(path: Path, limit: int) -> str:
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - limit))
            return f.read().decode("utf-8", "replace")
    except OSError:
        return ""


_SECRET_ENV = re.compile(r"SECRET|PASSWORD|PASSWD|TOKEN|API_KEY|PRIVATE_KEY|CREDENTIAL|^AWS_|DB_URL$|DATABASE_URL")


def run_bounded(cmd: list[str], timeout: float, *, what: str = "sai", env: dict | None = None,
                cwd: Path | None = None, slot: bool = False, memory_mb: int | None = None,
                file_mb: int | None = None, stdin_path: Path | None = None,
                max_stdout: int | None = None, cancelled=None, watch_rss: bool = False) -> subprocess.CompletedProcess:
    """Run one command under the platform's limits (see above). Returns CompletedProcess(stdout, stderr text);
    raises SaiUnavailable (cannot start), SaiFailure (timeout, output too large, out of memory, slot wait), Cancelled.

    watch_rss: the memory cap is the resident memory of the whole process group, sampled while it runs, instead of an
    address-space rlimit. The SAI tools need it: they build and run AddressSanitizer harnesses of the C they generate,
    and ASan reserves ~16 TB of address space at start-up (it cannot run under any RLIMIT_AS)."""
    cancelled = cancelled or _job_cancelled
    max_stdout = MAX_OUTPUT_BYTES if max_stdout is None else max_stdout
    if cancelled():
        raise Cancelled("cancelled")
    priv = config.DATA_DIR / "tmp" / f"proc-{uuid.uuid4().hex}"
    tmpd = priv / "tmp"
    tmpd.mkdir(parents=True)
    env = dict(_env() if env is None else env)
    env.update({"TMPDIR": str(tmpd), "TMP": str(tmpd), "TEMP": str(tmpd)})
    mem = MEMORY_MB if memory_mb is None else memory_mb
    fmb = FILE_MB if file_mb is None else file_mb
    slot_cm = compile_slot(cancelled) if slot else contextlib.nullcontext()
    try:
        with slot_cm as slot_f:
            t_end = time.monotonic() + timeout
            with open(priv / "stdout", "wb") as out, open(priv / "stderr", "wb") as err, \
                    (open(stdin_path, "rb") if stdin_path else open(os.devnull, "rb")) as inp:
                try:
                    p = subprocess.Popen(cmd, stdin=inp, stdout=out, stderr=err, env=env,
                                         cwd=str(cwd or priv), start_new_session=True,
                                         preexec_fn=_limits(mem, fmb, int(timeout * max(4, os.cpu_count() or 1)) + 60,
                                                            address_space=not watch_rss))
                except OSError as e:
                    raise SaiUnavailable(f"{what} could not be started on this server "
                                         f"({type(e).__name__}: {e.strerror or e})", {"code": "sai.unavailable"}) \
                        from None
            if slot_f is not None:
                with contextlib.suppress(OSError):
                    slot_f.seek(0)
                    slot_f.truncate()
                    slot_f.write(json.dumps({"pgid": p.pid, "start": _proc_start(p.pid), "owner": os.getpid()}))
                    slot_f.flush()
            why = None
            next_cancel = time.monotonic() + CANCEL_POLL
            rss_cap = int(mem) * 2 ** 20 if watch_rss and mem and mem > 0 else 0
            next_rss, peak = time.monotonic() + RSS_POLL, 0
            try:
                while not _exited(p):
                    now = time.monotonic()
                    if now >= t_end:
                        why = "timeout"
                        break
                    if now >= next_cancel:
                        if cancelled():
                            why = "cancel"
                            break
                        next_cancel = now + CANCEL_POLL
                    if rss_cap and now >= next_rss:
                        peak = group_rss(p.pid)
                        if peak > rss_cap:
                            why = "memory"
                            break
                        next_rss = now + RSS_POLL
                    time.sleep(POLL)
            finally:                              # also when this thread is interrupted: leave nothing running
                _kill_group(p)
        if why == "cancel":
            raise Cancelled("cancelled")
        if why == "memory":
            raise SaiFailure(f"{what} used more than {mem} MB of memory (stopped)",
                             {"code": "sai.memory", "memory_mb": mem, "rss_mb": peak >> 20})
        if why == "timeout":
            raise SaiFailure(f"{what} timed out after {timeout:g} s (stopped)", {"code": "sai.timeout",
                                                                              "timeout": timeout})
        size = (priv / "stdout").stat().st_size
        if size > max_stdout:
            raise SaiFailure(f"{what} produced {size:,} bytes of output (limit {max_stdout:,})",
                             {"code": "sai.output_too_large"})
        stdout = (priv / "stdout").read_bytes().decode("utf-8", "replace")
        stderr = _tail(priv / "stderr", 64 * 1024)
        rc = p.returncode
        if rc is not None and rc < 0:
            try:
                sig = signal.Signals(-rc).name
            except ValueError:
                sig = f"signal {-rc}"
            what_ = {"SIGXFSZ": f"hit the file size limit ({fmb} MB)", "SIGKILL": "was killed (out of memory?)",
                     "SIGXCPU": "hit the CPU time limit", "SIGSEGV": "crashed", "SIGBUS": "crashed",
                     "SIGABRT": "aborted", "SIGILL": "crashed", "SIGFPE": "crashed"}.get(sig, "was killed")
            stderr += f"\n{what} {what_} ({sig})"
        return subprocess.CompletedProcess(cmd, rc, stdout, stderr)
    finally:
        shutil.rmtree(priv, ignore_errors=True)


# ---- what a customer may see of compiler output -----------------------------------------------------------------
_ABS_PATH = re.compile(r"(?<![\w.:/])(?:/[^\s/:'\"(),;]+){2,}/?")      # absolute paths (not URLs)
_TB_DROP = ("Traceback (most recent call last)", "During handling of the above exception",
            "The above exception was the direct cause")
_GCC_CONTEXT = re.compile(r"^\s*\d*\s*\|")                               # gcc's source excerpt lines


def scrub(text) -> str:
    """Compiler output as a customer may see it: no Python traceback frames or source lines, no gcc source
    excerpts, nothing of the SAI checkout's paths (<sai>), data paths relative, other absolute paths -> file name."""
    out = str(text)
    lines = out.splitlines()
    if any(ln.startswith(_TB_DROP[0]) for ln in lines):
        lines = [ln for ln in lines if ln.strip() and not ln[:1].isspace() and not ln.startswith(_TB_DROP)]
    lines = [ln for ln in lines if not _GCC_CONTEXT.match(ln)]
    out = "\n".join(lines)
    repos = {r for r in (config.SAI_REPO, config.SAI_REPO and str(Path(config.SAI_REPO).resolve())) if r}
    for r in sorted(repos, key=len, reverse=True):
        out = re.sub(re.escape(r.rstrip("/")) + r"(?:/[^\s'\"(),;:]*)?", "<sai>", out)
    for root in sorted({str(config.DATA_DIR), str(Path(config.DATA_DIR).resolve()), str(config.ROOT)},
                       key=len, reverse=True):
        out = out.replace(root + "/", "").replace(root, "")
    out = _ABS_PATH.sub(lambda m: Path(m.group(0).rstrip("/")).name or "<path>", out)
    return out[:2000]


# ---- tenant input reaching a command line ------------------------------------------------------------------------
_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:+=@-]{0,127}$")
TIERS = ("core", "pro")
ALL_OBJECTIVES = ("fast", "min-ram", "min-code", "balanced")


def _name(kind: str, value, allowed=None) -> str:
    """A value placed on a compiler command line: from a fixed set, or a plain token (never an option, never a
    path, no whitespace or shell / C metacharacters)."""
    v = str(value)
    if (allowed is not None and v not in allowed) or (allowed is None and not _NAME.match(v)):
        raise SaiFailure(f"invalid {kind} {v[:60]!r}", {"code": "sai.bad_argument"})
    return v


def _path_arg(p) -> str:
    """A file path for a command line: absolute, so it can never be read as an option."""
    return str(Path(p).absolute())


_ONNX_FIRST = {0x08, 0x12, 0x1A, 0x22, 0x28, 0x32, 0x3A, 0x42, 0x72, 0xA2, 0xCA}   # ModelProto field tags


def check_model_file(model) -> Path:
    """Refuse a model before compiling it: missing, not a regular file, empty, over MAX_MODEL_BYTES, or not an
    ONNX (protobuf ModelProto) / TFLite (TFL3) file. Raises ModelRejected with a customer-safe reason."""
    p = Path(model)
    name = p.name
    try:
        st = p.stat()
    except OSError:
        raise ModelRejected(f"model {name} not found", {"code": "model.missing"}) from None
    if not p.is_file():
        raise ModelRejected(f"model {name} is not a file", {"code": "model.not_file"})
    if st.st_size == 0:
        raise ModelRejected(f"model {name} is empty", {"code": "model.empty"})
    if st.st_size > MAX_MODEL_BYTES:
        raise ModelRejected(f"model {name} is {st.st_size / 2 ** 20:.0f} MB; the limit is "
                            f"{MAX_MODEL_BYTES / 2 ** 20:.0f} MB", {"code": "model.too_large"})
    with open(p, "rb") as f:
        head = f.read(8)
    suffix = p.suffix.lower()
    if suffix == ".tflite":
        ok = head[4:8] == b"TFL3"
    elif suffix == ".onnx":
        ok = head[0] in _ONNX_FIRST
    else:
        raise ModelRejected(f"model {name}: only .onnx and .tflite models are compiled", {"code": "model.format"})
    if not ok:
        raise ModelRejected(f"model {name} is not a valid {suffix[1:].upper()} file", {"code": "model.format"})
    return p


def _env() -> dict:
    # the compiler reads hostile models: it gets no platform secrets, and Python never imports from its cwd
    env = {k: v for k, v in os.environ.items() if not _SECRET_ENV.search(k)}
    env["PYTHONSAFEPATH"] = "1"
    if config.SAI_MD6605_GCC:
        env["SAI_MD6605_GCC"] = config.SAI_MD6605_GCC
    if config.SAI_CORTEX_M7_GCC:
        env["SAI_CORTEX_M7_GCC"] = config.SAI_CORTEX_M7_GCC
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.setdefault("SAI_PYTHON", sys.executable)      # bin/sai runs SAI with the platform's interpreter
    return env


def available() -> bool:
    """True when a SAI compiler can be run: an in-place checkout (SAI_REPO) or a `sai` command."""
    if config.SAI_BIN == config.SAI_LAUNCHER:
        return bool(config.SAI_REPO) and (Path(config.SAI_REPO) / "sai" / "cli.py").is_file()
    return shutil.which(config.SAI_BIN) is not None


def run(args: list[str], timeout: int = 300) -> dict:
    if not available():
        raise SaiUnavailable("the SAI compiler is not installed on this server (set SAI_REPO to the SAI checkout, "
                             "or SAI_BIN to the sai command)", {"code": "sai.unavailable"})
    t0 = time.monotonic()
    try:
        proc = run_bounded([config.SAI_BIN, *args, "--format", "json"], timeout, what=f"sai {args[0] if args else ''}",
                           slot=bool(args) and args[0] in SLOTTED, watch_rss=True)
    finally:
        if args and args[0] == "compile":  # usage meter: compiles of the running job (failed ones too)
            from . import metering
            metering.note_compile(time.monotonic() - t0)
    try:
        data = json.loads(proc.stdout) if proc.stdout.strip() else {}
    except json.JSONDecodeError:
        data = {}
    if isinstance(data, dict) and isinstance(data.get("error"), dict):
        err = data["error"]
        from . import opgaps
        opgaps.from_sai_error(err, args)
        raise SaiFailure(scrub(f"{err.get('code')}: {err.get('reason')}"), err)
    if not isinstance(data, dict):
        data = {}
    if proc.returncode != 0 and (not data or args[0] in ("compile", "verify", "certify")):
        raw = (proc.stdout + proc.stderr).strip()
        log.warning("sai %s exited %s: %s", args[0] if args else "", proc.returncode, raw[-4000:])
        tail = scrub(raw).splitlines()[-6:]
        raise SaiFailure(f"sai {args[0]} exited {proc.returncode}: " + " | ".join(tail), {"exit": proc.returncode})
    return data


def version() -> dict:
    try:
        out = run_bounded([config.SAI_BIN, "version"], 30, what="sai version", cancelled=lambda: False)
        v = json.loads(out.stdout)
        return v if isinstance(v, dict) else {"sai": "unknown"}
    except (SaiFailure, OSError, json.JSONDecodeError):
        return {"sai": "unknown"}


def target_status() -> list[dict]:
    try:
        caps = run(["targets"])
        live = {t["id"]: t for t in caps.get("targets", [])}
    except Exception:          # the platform still renders if the CLI is missing
        live = {}
    rows = []
    for t in TARGETS.values():
        row = dict(t)
        info = live.get(t["id"], {})
        row["toolchain"] = (info.get("toolchain") or {}).get("status", "unknown") if isinstance(info, dict) else "unknown"
        rows.append(row)
    return rows + ROADMAP_TARGETS


def inspect(model: Path) -> dict:
    return run(["inspect", _path_arg(check_model_file(model))])


def estimate(model: Path, target: str, objective: str, tier: str | None = None) -> dict:
    return run(["estimate", _path_arg(check_model_file(model)), "--target", _name("target", target, TARGETS),
                "--objective", _name("objective", objective, ALL_OBJECTIVES),
                *(["--tier", _name("tier", tier, TIERS)] if tier else [])])


def tier_compare(model: Path, targets: list[str]) -> dict:
    """SAI Standard (tier core) vs Professional (pro) FAST plan per target: the edition upsell, from SAI itself.
    Standard is estimated (SAI builds MCU packages at the Professional tier today)."""
    out = {}
    for t in targets:
        if t not in MCU_TARGETS:
            continue
        row = {}
        for tier, key in (("core", "standard"), ("pro", "professional")):
            try:
                e = estimate(model, t, "fast", tier)
            except SaiFailure as err:
                row[key] = {"error": str(err)}
                continue
            res = e.get("resources", {})
            row[key] = {"schedule": ((e.get("provenance") or {}).get("plan") or {}).get("schedule"),
                        "workspace": (res.get("tensor_workspace") or {}).get("value"),
                        "flash": (res.get("linked_sai_flash") or {}).get("value"),
                        "stack": (res.get("stack") or {}).get("value")}
        out[t] = row
    return out


def explore(model: Path, target: str, spatial_axes: int, max_seconds: int = 20, top: int = 25) -> dict | None:
    """SAI decides the lowering (a strided 1-D graph lowers on the 2-D path), so try the expected mode first and
    switch when SAI says the graph has the other number of axes."""
    args = ["explore", _path_arg(check_model_file(model)), "--target", _name("target", target, TARGETS),
            "--max-seconds", str(max(1, min(int(max_seconds), 3600))), "--top", str(max(1, min(int(top), 200)))]
    modes = [True, False] if spatial_axes == 1 else [False, True]
    last = None
    for one_axis in modes:
        try:
            return run(args + (["--one-axis"] if one_axis else []), timeout=max_seconds + 120)
        except SaiFailure as e:
            last = e
            if e.detail.get("code") not in ("explore.two_axes", "explore.one_axis"):
                break
    return {"unavailable": str(last)}


def compile_build(model: Path, target: str, objective: str, out: Path, plan: str | None = None,
                  candidate_id: str | None = None) -> dict:
    """Objective build (SAI picks the plan), or an explored plan by name + candidate id (`--plan`)."""
    args = ["compile", _path_arg(check_model_file(model)), "--target", _name("target", target, TARGETS),
            "--output", _path_arg(out)]
    if plan:
        args += ["--plan", _name("plan", plan)]
        if candidate_id:
            args += ["--candidate-id", _name("candidate id", candidate_id)]
        return run(args, timeout=600)
    return run(args + ["--objective", _name("objective", objective, ALL_OBJECTIVES)], timeout=600)


def certify_check(build: Path, model: Path) -> dict:
    """Independent re-check of a build's memory certificate against the model and the generated C (`sai certify
    --check`): the workspace and lifetime claims are re-derived, not read back."""
    out = run(["certify", _path_arg(check_model_file(model)), "--check", _path_arg(build / "memory-certificate.json"),
               "--source", _path_arg(build / "model" / "sai_model.c")], timeout=300)
    checks = (out.get("check") or {}).get("checks", [])
    failed = [c.get("check") for c in checks if not c.get("passed")]
    if failed or not checks:
        raise SaiFailure(f"sai certify --check: failed checks {failed or 'none reported'}", {"failed": failed})
    return {"passed": sum(1 for c in checks if c.get("passed")), "total": len(checks),
            "checks": [{"check": c.get("check"), "passed": c.get("passed")} for c in checks]}


# Schema versions of the SAI JSON the platform reads (contract-tested in tests/test_sai_contract.py).
SUPPORTED_SCHEMAS = {"estimate": {"1.0"}, "explore": {"1.1"}, "explore-1d": {"1.1"}, "manifest": {"1.0"}}
COMPAT_WARNINGS: set[str] = set()


def check_schema(kind: str, version: str | None):
    v = None if version is None else str(version).rsplit("/", 1)[-1]
    if v is not None and kind in SUPPORTED_SCHEMAS and v not in SUPPORTED_SCHEMAS[kind]:
        COMPAT_WARNINGS.add(f"SAI {kind} report schema {version} is newer than the platform's tested "
                            f"{sorted(SUPPORTED_SCHEMAS[kind])}")


def verify(build: Path, model: Path) -> dict:
    """`sai verify`; raises SaiFailure unless every check passed."""
    out = run(["verify", _path_arg(build), "--model", _path_arg(check_model_file(model))], timeout=600)
    failed = [c.get("check") for c in out.get("checks", []) if not c.get("passed")]
    if failed or not out.get("checks"):
        raise SaiFailure(f"sai verify: failed checks {failed or 'none reported'}", {"failed": failed})
    return out


# ------------------------------------------------------------------------------------------------------------------
def _val(resources: dict, key: str):
    r = resources.get(key) or {}
    return r.get("value"), r.get("evidence", "unavailable")


def latency(target: str, objective: str, macs: int, calibration: dict | None, cost_scale: float | None) -> dict:
    """Cycles and milliseconds with an explicit evidence label."""
    clock = TARGETS[target]["clock_hz"]
    cal = (calibration or {}).get(f"{target}:{objective}")
    if cal and cal.get("samples", 0) >= 2:
        cycles, evidence = macs * cal["cycles_per_mac"] + cal.get("overhead", CALL_OVERHEAD_CYCLES), "calibrated"
        basis = f"fit of {cal['samples']} board measurements"
    elif cost_scale:
        cpm = CYCLES_PER_MAC.get((target, objective), 4.0) * cost_scale
        cycles, evidence = macs * cpm + CALL_OVERHEAD_CYCLES, "sai_cost_model"
        basis = f"heuristic scaled x{cost_scale:.2f} to SAI's kernel cost model for this graph (uncalibrated)"
    else:
        cpm = CYCLES_PER_MAC.get((target, objective), 4.0)
        cycles, evidence = macs * cpm + CALL_OVERHEAD_CYCLES, "heuristic"
        basis = f"{macs:,} MACs x {cpm} cycles/MAC (planning heuristic)"
    return {"cycles": int(cycles), "ms": round(cycles / clock * 1000, 4) if clock else None, "evidence": evidence,
            "basis": basis, "clock_hz": clock}


def _measured_latency(target: str, plan_digest: str | None, measurements: dict | None) -> dict | None:
    m = (measurements or {}).get(f"{target}:{plan_digest}") if plan_digest else None
    if not m:
        return None
    clock = TARGETS[target]["clock_hz"]
    return {"cycles": int(m["cycles"]), "ms": round(m["cycles"] / clock * 1000, 4), "evidence": "measured",
            "basis": f"median on {m['board']} ({m['runs']} run(s)), board farm", "clock_hz": clock}


def _row(est: dict, target: str, objective: str, space: list, budgets: dict, lat: dict) -> dict:
    res = est.get("resources", {})
    ws, ws_ev = _val(res, "tensor_workspace")
    flash, flash_ev = _val(res, "linked_sai_flash")
    stack, stack_ev = _val(res, "stack")
    sram, sram_ev = _val(res, "static_ram")
    if stack is None:
        guess = [x["stack_estimate"] for x in space if x.get("stack_estimate")]
        stack, stack_ev = (max(guess), "estimate") if guess else (512, "assumed")
    plan = (est.get("provenance") or {}).get("plan") or {}
    cand = {
        "id": f"{target}:{objective}", "target": target, "objective": objective,
        "schedule": plan.get("schedule"), "tier": plan.get("tier"), "program_id": plan.get("program_id"),
        "workspace": ws, "workspace_evidence": ws_ev, "stack": stack, "stack_evidence": stack_ev,
        "static_ram": sram or 0, "static_ram_evidence": sram_ev,
        "ram": (ws or 0) + (stack or 0) + (sram or 0), "flash": flash, "flash_evidence": flash_ev,
        "latency": lat, "plan_digest": est.get("plan_digest"), "status": est.get("status"),
    }
    cand["violations"] = _violations(cand, budgets)
    cand["fits"] = not cand["violations"]
    return cand


def pareto(points: list[dict], keys=("workspace", "rank_score")) -> list[dict]:
    """Non-dominated points (minimise every key); ties keep the first."""
    out = []
    for p in sorted(points, key=lambda x: tuple(x[k] for k in keys)):
        if not any(all(q[k] <= p[k] for k in keys) and any(q[k] < p[k] for k in keys) for q in out) and \
                not any(all(q[k] == p[k] for k in keys) for q in out):
            out.append(p)
    return out


def build_explored(model: Path, target: str, ex: dict, exclude_ws: set, budgets: dict, macs: int,
                   cost_scale: float | None, calibration: dict | None, measurements: dict | None, limit: int,
                   log=lambda m: None) -> list[dict]:
    """Compile the Pareto frontier (workspace vs SAI rank) of the explored plans that the three objectives did not
    already pick, so intermediate RAM/latency trade-offs become real candidates with exact flash and proven stack."""
    ranked = [{"name": r["name"], "candidate_id": r.get("candidate_id"),
               "workspace": (r.get("workspace") or {}).get("value"), "rank_score": (r.get("rank_score") or {}).get("value"),
               "basis": (r.get("rank_score") or {}).get("basis")}
              for r in ex.get("ranking", []) if r.get("candidate_id")]
    ranked = [r for r in ranked if r["workspace"] is not None and r["rank_score"] is not None]
    front = [r for r in pareto(ranked) if r["workspace"] not in exclude_ws][:limit]
    best = min((r["rank_score"] for r in ranked), default=None)
    rows = []
    tmp_root = config.DATA_DIR / "tmp"
    tmp_root.mkdir(parents=True, exist_ok=True)
    for r in front:
        out = tmp_root / uuid.uuid4().hex
        try:
            log(f"plan search on {target}: building explored plan {r['name']}")
            compile_build(model, target, "fast", out, r["name"], r["candidate_id"])
            est = json.loads((out / "estimate-report.json").read_text())
            est.setdefault("plan_digest", json.loads((out / "manifest.json").read_text()).get("plan_digest"))
        except InterruptedError:
            raise
        except (SaiFailure, OSError, json.JSONDecodeError) as e:
            log(f"  {r['name']}: not built ({e})")
            continue
        finally:
            shutil.rmtree(out, ignore_errors=True)
        family = "fast" if r["name"].startswith("full") else "min-ram"
        lat = _measured_latency(target, est.get("plan_digest"), measurements)
        if lat is None:
            lat = latency(target, family, macs, calibration, cost_scale)
            if r["basis"] != "MAC count" and best:
                ratio = r["rank_score"] / best      # SAI's own ranking between explored plans
                lat = {**lat, "cycles": int(lat["cycles"] * ratio) if family == "fast" else lat["cycles"],
                       "basis": lat["basis"] + f"; SAI rank ratio {ratio:.2f}"}
                if lat["clock_hz"]:
                    lat["ms"] = round(lat["cycles"] / lat["clock_hz"] * 1000, 4)
        row = _row(est, target, "explored", [], budgets, lat)
        row.update({"id": f"{target}:plan:{r['name']}", "plan_name": r["name"], "candidate_id": r["candidate_id"],
                    "rank_score": r["rank_score"]})
        row["schedule"] = row["schedule"] or r["name"]
        rows.append(row)
    return rows


def plan_search(model: Path, macs: int, spatial_axes: int, targets: list[str], goal: str = "balanced",
                budgets: dict | None = None, calibration: dict | None = None, explore_seconds: int = 15,
                log=lambda m: None, measurements: dict | None = None, explore_builds: int = 3) -> dict:
    """Ask SAI for its plan under every objective on every target, add the explored plan space, check board and
    user budgets, and recommend one plan for the user's goal.

    goal: fastest | min-ram | min-flash | balanced. budgets: {max_ram, max_flash, max_latency_ms} (optional)."""
    budgets = {k: v for k, v in (budgets or {}).items() if v not in (None, "", 0)}
    check_model_file(model)                     # a missing / oversized / non-model file: one clear error, not 6+
    candidates, spaces, errors = [], {}, []
    for target in targets:
        if target not in MCU_TARGETS:
            continue
        log(f"plan search on {target}: exploring plan space")
        ex = explore(model, target, spatial_axes, max_seconds=explore_seconds)
        cost_scale = None
        space = []
        if ex and "ranking" in ex:
            check_schema("explore-1d" if str(ex.get("schema_version", "")).startswith("sai-explore-report-1d")
                         else "explore", ex.get("schema_version"))
            for r in ex["ranking"]:
                rs = r.get("rank_score") or {}
                space.append({"name": r.get("name"), "workspace": (r.get("workspace") or {}).get("value"),
                              "stack_estimate": (r.get("stack_estimate") or {}).get("value"),
                              "rank_score": rs.get("value"), "basis": rs.get("basis")})
            kernel_model = [s for s in space if s["basis"] and s["basis"] != "MAC count" and s["rank_score"]]
            if kernel_model:
                # one per-graph scale: SAI's best FAST rank score over the FAST heuristic, applied to every plan
                best = min(s["rank_score"] for s in kernel_model)
                heur = macs * CYCLES_PER_MAC.get((target, "fast"), 4.0) + CALL_OVERHEAD_CYCLES
                cost_scale = max(best / heur, 0.05)
            spaces[target] = {"evaluated": (ex.get("search") or {}).get("evaluated"),
                              "complete": (ex.get("search") or {}).get("complete"), "plans": space[:40],
                              "measured_frontier": ex.get("measured_frontier", [])}
        elif ex:
            spaces[target] = {"unavailable": ex.get("unavailable")}
        for objective in OBJECTIVES:
            log(f"plan search on {target}: sai estimate --objective {objective}")
            try:
                est = estimate(model, target, objective)
            except SaiFailure as e:
                errors.append({"target": target, "objective": objective, "error": str(e)})
                continue
            check_schema("estimate", est.get("schema_version"))
            measured = (est.get("metrics") or {}).get("latency_cycles") or {}
            if measured.get("value"):
                clock = TARGETS[target]["clock_hz"]
                lat = {"cycles": measured["value"], "ms": round(measured["value"] / clock * 1000, 4),
                       "evidence": measured.get("evidence", "measured"), "basis": "SAI measured row", "clock_hz": clock}
            else:
                lat = _measured_latency(target, est.get("plan_digest"), measurements) or \
                    latency(target, objective, macs, calibration, cost_scale)
            candidates.append(_row(est, target, objective, space, budgets, lat))
        if ex and "ranking" in ex and explore_builds:
            have = {c["workspace"] for c in candidates if c["target"] == target}
            candidates += build_explored(model, target, ex, have, budgets, macs, cost_scale, calibration,
                                         measurements, explore_builds, log)
    # the same program can be chosen by two objectives; keep one row, remember every objective that chose it
    uniq: dict[tuple, dict] = {}
    for c in candidates:
        key = (c["target"], c["schedule"], c["workspace"], c["flash"])
        if key in uniq:
            uniq[key]["chosen_by"].append(c["objective"])
        else:
            c["chosen_by"] = [c["objective"]]
            uniq[key] = c
    rows = list(uniq.values())
    feasible = [c for c in rows if c["fits"]]
    rec = _pick(feasible, goal) if feasible else None
    for c in rows:
        c["recommended"] = rec is not None and c["id"] == rec["id"]
    return {"goal": goal, "budgets": budgets, "candidates": rows, "recommended": rec, "spaces": spaces,
            "errors": errors, "feasible": len(feasible),
            "advice": None if rec else _advice(rows, budgets)}


def _violations(c: dict, budgets: dict) -> list[str]:
    v = []
    b = TARGETS[c["target"]]["budget"]
    if c["workspace"] is not None and c["workspace"] + c["static_ram"] > b.get("workspace", 1 << 62):
        v.append(f"workspace {c['workspace'] + c['static_ram']:,} B > board AI arena {b['workspace']:,} B")
    if c["stack"] is not None and c["stack"] > b.get("stack", 1 << 62):
        v.append(f"stack {c['stack']:,} B > board stack reserve {b['stack']:,} B")
    if c["flash"] is not None and c["flash"] > b.get("flash", 1 << 62):
        v.append(f"flash {c['flash']:,} B > board AI ROM budget {b['flash']:,} B")
    if budgets.get("max_ram") and c["ram"] > float(budgets["max_ram"]):
        v.append(f"RAM {c['ram']:,} B > your limit {int(budgets['max_ram']):,} B")
    if budgets.get("max_flash") and c["flash"] is not None and c["flash"] > float(budgets["max_flash"]):
        v.append(f"flash {c['flash']:,} B > your limit {int(budgets['max_flash']):,} B")
    if budgets.get("max_latency_ms") and c["latency"]["ms"] is not None and c["latency"]["ms"] > float(budgets["max_latency_ms"]):
        v.append(f"latency {c['latency']['ms']} ms > your limit {budgets['max_latency_ms']} ms")
    return v


def _pick(rows: list[dict], goal: str) -> dict:
    flash = lambda c: c["flash"] if c["flash"] is not None else 1 << 40  # noqa: E731
    if goal == "fastest":
        return min(rows, key=lambda c: (c["latency"]["ms"] or 1e9, c["ram"]))
    if goal == "min-ram":
        return min(rows, key=lambda c: (c["ram"], c["latency"]["ms"] or 1e9))
    if goal == "min-flash":
        return min(rows, key=lambda c: (flash(c), c["ram"]))
    lo_ms = min(c["latency"]["ms"] or 1e9 for c in rows) or 1e-9
    lo_ram = min(c["ram"] for c in rows) or 1
    lo_fl = min(flash(c) for c in rows) or 1
    return min(rows, key=lambda c: (c["latency"]["ms"] or 1e9) / lo_ms + c["ram"] / lo_ram + flash(c) / lo_fl)


def _advice(rows: list[dict], budgets: dict) -> str:
    if not rows:
        return "SAI produced no plan for the selected targets; see the errors."
    best = min(rows, key=lambda c: len(c["violations"]))
    return ("No plan fits. Closest: " + f"{best['target']} {best['objective']} ({'; '.join(best['violations'])}). "
            "Try a smaller model size, a shorter input window, fewer channels, or a larger board.")
