# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform lab agent: connects MCU boards (USB) or QEMU boards to the platform's board farm.

    python agent/board_agent.py init --target cortex-m7 --serial /dev/ttyACM0      # write boards.json (or guided)
    python agent/board_agent.py doctor --boards boards.json --server URL          # checklist: tools, probes, clock
    python agent/board_agent.py register --server URL --boards boards.json        # one-shot registration check
    python agent/board_agent.py [run] --server https://platform.example --token $AGENT_TOKEN --boards boards.json

The token may also come from $SAI_AGENT_TOKEN (and the server from $SAI_AGENT_SERVER), so it never shows in `ps`,
or from a file (--token-file, $SAI_AGENT_TOKEN_FILE; what install.sh sets up): agent tokens expire (90 days by
default) and an agent with a writable token file rotates its token on its own before that (backend/tokenkeeper.py).
Installation on a lab PC (venv, systemd service): agent/install.sh, docs/LAB_SETUP.md.

boards.json (one entry per board on this PC):
    [{"id": "LAB1-H753-01", "name": "NUCLEO-H753ZI #1", "target": "cortex-m7", "port": "stm32h753-nucleo",
      "driver": "pyocd", "uid": "0668FF...", "serial": "/dev/ttyACM0", "pyocd_target": "stm32h753zitx",
      "power": {"uhubctl": ["-l", "1-1", "-p", "2"]}},
     {"id": "LAB1-MD6605-01", "name": "MD6605 EVB", "target": "md6605", "port": "md6605-evb",
      "driver": "jlink", "jlink_device": "MD6605", "serial": "/dev/ttyUSB0"},
     {"id": "CI-QEMU-M7", "name": "QEMU Cortex-M7", "target": "cortex-m7", "port": "qemu-mps2-an500", "driver": "qemu"}]

Loop: register boards -> poll every 2 s (heartbeat + health) -> for a run: download the SAI build, build the HIL
harness for the board's port (backend/hil.py, SAI's own target flags), flash, read the line protocol from the
UART, post outputs + cycles + painted stack. The server checks outputs bit-exactly; real boards calibrate latency
and turn plan rows into `measured`. A board whose run fails is power-cycled once (uhubctl) and retried.
Protocol: docs/BOARD_AGENT_PROTOCOL.md.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend import hil  # noqa: E402
from backend.tokenkeeper import TokenKeeper, read_token  # noqa: E402

import numpy as np  # noqa: E402


def objcopy_for(cc: str) -> str:
    """The objcopy of a cross gcc: only the program name's trailing `gcc` is replaced, never a `gcc` in its
    directory (/opt/gcc-arm/bin/arm-none-eabi-gcc -> /opt/gcc-arm/bin/arm-none-eabi-objcopy)."""
    p = Path(cc)
    name = p.name
    if "gcc" not in name:
        raise ValueError(f"not a gcc driver: {cc}")
    new = "objcopy".join(name.rsplit("gcc", 1))
    return new if str(p) == name else str(p.with_name(new))


class BoardDriver:
    emulated = False
    cancelled = None            # threading.Event set while a run executes: the server cancelled it

    def __init__(self, cfg: dict):
        self.cfg = cfg

    def health(self) -> dict:
        return {"probe": "unknown"}

    def run(self, elf: str, timeout: int = 60) -> dict:
        """Flash (or load) the firmware and return the parsed harness result."""
        raise NotImplementedError

    def power_cycle(self) -> bool:
        p = (self.cfg.get("power") or {}).get("uhubctl")
        if not p:
            return False
        try:
            return subprocess.run(["uhubctl", *p, "-a", "cycle"], capture_output=True, timeout=30).returncode == 0
        except (OSError, subprocess.TimeoutExpired):
            return False


class QemuDriver(BoardDriver):
    emulated = True

    def health(self):
        return {"probe": "ok" if hil.available(self.cfg["port"]) else "missing qemu/toolchain", "kind": "qemu"}

    def run(self, elf, timeout=60):
        return hil.run_emulated(elf, self.cfg["port"], timeout)


class _SerialDriver(BoardDriver):
    """Flash with a probe tool, then capture the harness's UART lines until DONE. The port is opened and flushed
    BEFORE the target starts (flash-and-run or reset), so the first lines are never lost; lines before the SAI-HIL
    header (boot noise, a previous run) are ignored by the parser."""

    def _capture(self, start, timeout: int) -> dict:
        import serial                                        # pyserial
        lines = []
        with serial.Serial(self.cfg["serial"], self.cfg.get("baud", 115200), timeout=1) as s:
            s.reset_input_buffer()
            start()
            t0 = time.time()
            while time.time() - t0 < timeout:
                if self.cancelled is not None and self.cancelled.is_set():
                    raise RunCancelled("run cancelled on the server while the board was running")
                raw = s.readline(MAX_UART_LINE).decode(errors="replace").strip()   # a board that never sends
                if raw:                                                              # a newline is bounded too
                    if len(lines) >= MAX_UART_LINES:
                        raise hil.HilError(f"board sent more than {MAX_UART_LINES} lines without DONE")
                    lines.append(raw)
                    if raw.startswith("DONE"):
                        break
        res = hil.parse("\n".join(lines))
        if res["status"] != "ok":
            raise hil.HilError(f"board did not finish: {lines[-3:]}")
        return res


class PyOcdDriver(_SerialDriver):
    """ST-LINK / CMSIS-DAP boards (NUCLEO-H753ZI)."""

    def _pyocd(self, *args, timeout=120):
        return subprocess.run(["pyocd", *args, "-t", self.cfg.get("pyocd_target", "stm32h753zitx"),
                               *(["-u", self.cfg["uid"]] if self.cfg.get("uid") else [])],
                              capture_output=True, text=True, timeout=timeout)

    _health = (0.0, {"probe": "unknown"})

    def health(self):
        """Cached for 60 s; a hung probe cannot stall the agent (10 s timeout)."""
        t, h = self._health
        if time.time() - t < 60:
            return h
        try:
            r = subprocess.run(["pyocd", "list"], capture_output=True, text=True, timeout=10)
            uid = self.cfg.get("uid")
            h = {"probe": ("ok" if uid in r.stdout else "not found") if uid else "no uid configured"}
        except (OSError, subprocess.TimeoutExpired) as e:
            h = {"probe": f"error: {type(e).__name__}"}
        self._health = (time.time(), h)
        return h

    def run(self, elf, timeout=60):
        f = self._pyocd("flash", elf)                      # flash leaves the core halted after programming
        if f.returncode:
            raise hil.HilError("pyocd flash failed: " + f.stderr[-400:])
        return self._capture(lambda: self._pyocd("reset", timeout=30), timeout)


class JLinkDriver(_SerialDriver):
    """SEGGER J-Link boards (MD6605 EVB)."""

    def run(self, elf, timeout=60):
        bin_ = Path(elf).with_suffix(".hex")
        subprocess.run([objcopy_for(hil.cc_for(self.cfg["port"])), "-O", "ihex", elf, str(bin_)], check=True,
                       timeout=60)
        script = Path(elf).with_suffix(".jlink")
        script.write_text(f"loadfile {bin_}\nr\ng\nq\n")

        def flash_and_start():               # runs with the UART already open, so no output is missed
            f = subprocess.run(["JLinkExe", "-device", self.cfg.get("jlink_device", "MD6605"), "-if", "JTAG", "-speed",
                                "4000", "-autoconnect", "1", "-CommandFile", str(script)], capture_output=True, text=True,
                               timeout=120)
            if f.returncode:
                raise hil.HilError("J-Link flash failed: " + f.stdout[-400:])
        return self._capture(flash_and_start, timeout)


DRIVERS = {"qemu": QemuDriver, "pyocd": PyOcdDriver, "jlink": JLinkDriver}

# ---- the server is a network peer: what the agent accepts from it --------------------------------------------------
MAX_ANSWER_BYTES = 8 << 20            # a JSON answer (poll, register, result)
MAX_PACKAGE_BYTES = 256 << 20         # a downloaded package
MAX_UNPACKED_BYTES = 512 << 20        # a package unpacked
MAX_PACKAGE_FILES = 4096
HEARTBEAT_S = 10
MAX_UART_LINE = 8192                  # bytes of one harness line read from a board's UART
MAX_UART_LINES = 20000
SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}")     # run ids name a work directory and a URL path


class AgentError(RuntimeError):
    """A server answer the agent refuses (too large, unsafe, checksum mismatch)."""


class RunCancelled(Exception):
    """The server told the agent (heartbeat answer) that the run it is executing is no longer its."""


def safe_extract(pkg: bytes, dest: Path) -> None:
    """Unpack a package zip into dest, refusing (not silently rewriting) any entry that is absolute, climbs out
    with '..', is a symbolic link or a device, and archives with too many or too large files."""
    import stat
    zf = zipfile.ZipFile(io.BytesIO(pkg))
    infos = zf.infolist()
    if len(infos) > MAX_PACKAGE_FILES:
        raise AgentError(f"package has {len(infos)} entries (at most {MAX_PACKAGE_FILES})")
    if sum(i.file_size for i in infos) > MAX_UNPACKED_BYTES:
        raise AgentError("package too large unpacked")
    root = dest.resolve()
    for i in infos:
        name = i.filename
        mode = i.external_attr >> 16
        if (name.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", name) or "\\" in name
                or ".." in Path(name).parts or "\x00" in name):
            raise AgentError(f"unsafe path in package: {name[:120]!r}")
        if stat.S_IFMT(mode) and not (stat.S_ISREG(mode) or stat.S_ISDIR(mode)):   # links, devices
            raise AgentError(f"package entry {name[:120]!r} is not a plain file")
        target = (root / name).resolve()
        if target != root and root not in target.parents:
            raise AgentError(f"unsafe path in package: {name[:120]!r}")
    dest.mkdir(parents=True, exist_ok=True)
    for i in infos:
        if i.is_dir():
            (root / i.filename).mkdir(parents=True, exist_ok=True)
            continue
        out = root / i.filename
        out.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(i) as src, open(out, "wb") as dst:      # zipfile stops at the declared size and checks CRC
            while chunk := src.read(1 << 20):
                dst.write(chunk)


_INCLUDE = re.compile(rb"^[ \t]*#[ \t]*(?:include|include_next|import|embed)\b[ \t]*(.*)$", re.M)
_INCBIN = re.compile(rb"\.incbin\b")


def check_package_sources(pkg_dir: Path) -> None:
    """The package's C sources and headers are compiled on this PC: an include of an absolute path, one that
    climbs out with '..', a computed (macro) include, `#embed` or `.incbin` could pull a local file (keys,
    /etc/shadow) into the firmware or into the compiler's error output, which the agent reports to the server.
    Refused before anything is compiled."""
    for f in pkg_dir.rglob("*"):
        if f.suffix.lower() not in (".c", ".h", ".s", ".inc", ".cc", ".cpp", ".hpp") or not f.is_file():
            continue
        text = f.read_bytes()
        bad = _INCBIN.search(text)
        for m in _INCLUDE.finditer(text):
            if bad:
                break
            arg = m.group(1).strip()
            q = re.match(rb'^(?:"([^"]*)"|<([^>]*)>)', arg)
            inc = (q.group(1) if q.group(1) is not None else q.group(2)) if q else None
            if m.group(0).lstrip().lstrip(b"#").lstrip().startswith(b"embed") or inc is None \
                    or inc.startswith(b"/") or b".." in inc.split(b"/") or b"\\" in inc:
                bad = m
        if bad:
            raise AgentError(f"package source {f.name} reaches outside the package "
                             f"({bad.group(0)[:80].decode(errors='replace').strip()!r}); refused")


class Agent:
    def __init__(self, server: str, token: str, boards: list[dict], work: Path = Path("agent_work"),
                 token_file: str | None = None):
        self.server, self.boards = server.rstrip("/"), boards
        self.keeper = TokenKeeper(token, token_file, "agent token")
        self.drivers = {b["id"]: DRIVERS[b.get("driver", "qemu")](b) for b in boards}
        self.work = work

    @property
    def token(self) -> str:
        return self.keeper.token

    def _req(self, method: str, path: str, body: dict | None = None, raw: bool = False, rotate: bool = True,
             with_headers: bool = False, limit: int | None = None):
        """One call to the server. The answer is read up to `limit` bytes (MAX_ANSWER_BYTES for JSON,
        MAX_PACKAGE_BYTES for a package): a server that answers without end cannot exhaust the lab PC's memory."""
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.server + path, data=data, method=method,
                                     headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"})
        cap = limit or (MAX_PACKAGE_BYTES if raw else MAX_ANSWER_BYTES)
        with urllib.request.urlopen(req, timeout=120) as r:      # noqa: S310 - operator-configured server URL
            blob = r.read(cap + 1)
            if len(blob) > cap:
                raise AgentError(f"the server's answer to {path} is larger than {cap} bytes")
            out = blob if raw else json.loads(blob or b"{}")
            headers = r.headers
        if rotate:                          # expiry headers: rotate before the token expires (token file), or warn
            self.keeper.seen(headers, lambda: self._req("POST", "/api/agent/token/rotate", {}, rotate=False))
        return (out, headers) if with_headers else out

    def register(self):
        info = [{k: v for k, v in b.items() if k not in ("power",)} | {"emulated": self.drivers[b["id"]].emulated}
                for b in self.boards]
        return self._req("POST", "/api/agent/register", {"boards": info})

    def poll_once(self) -> bool:
        health = {bid: d.health() for bid, d in self.drivers.items()}
        ans = self._req("POST", "/api/agent/poll", {"health": health})
        run = ans.get("run") if isinstance(ans, dict) else None
        if run:
            self.execute(run)
        return bool(run)

    @staticmethod
    def _backoff(delay: float) -> float:
        """Sleep `delay` (+ up to 25 % jitter, so a lab of agents does not retry in step); the next delay doubles
        up to 60 s."""
        time.sleep(delay * (1 + random.random() / 4))
        return min(delay * 2, 60)

    def loop(self):
        """Never exits and never spins: on any error (network, an HTTP error, a garbled answer) it backs off
        (2 s .. 60 s, with jitter) and keeps polling."""
        delay = 2
        while True:
            try:
                print("registered", self.register())
                break
            except Exception as e:                 # noqa: BLE001 - a lab agent must outlive a bad server answer
                print(f"register failed ({type(e).__name__}: {e}); retrying in about {delay} s")
                delay = self._backoff(delay)
        delay = 2
        while True:
            try:
                if not self.poll_once():
                    time.sleep(2)
                delay = 2
            except Exception as e:                 # noqa: BLE001
                print(f"poll failed ({type(e).__name__}: {e}); retrying in about {delay} s")
                delay = self._backoff(delay)

    def _post_result(self, rid: str, body: dict):
        """Post a run's result; network errors and 5xx are retried (5 attempts), a 4xx answer is final (the run is
        no longer ours: cancelled, reaped, or the result was refused)."""
        for attempt in range(5):
            try:
                return self._req("POST", f"/api/agent/runs/{rid}/result", body)
            except urllib.error.HTTPError as e:
                if 400 <= e.code < 500:
                    print(f"result for {rid} refused ({e.code}); not retried")
                    return None
                print(f"result post failed ({e}); attempt {attempt + 1}/5")
            except (OSError, ValueError) as e:
                print(f"result post failed ({e}); attempt {attempt + 1}/5")
            time.sleep(2 ** attempt)
        return None

    def _heartbeat_while(self, done, rid: str | None = None, cancelled=None):
        """Keep the boards online on the server during a long build/flash/run, and learn when the run is no longer
        ours (cancelled by its owner, reaped, board reset): `cancelled` is set and the run stops at its next step."""
        while not done.wait(HEARTBEAT_S):
            try:
                ans = self._req("POST", "/api/agent/poll", {"health": {}, "heartbeat_only": True,
                                                            **({"run_id": rid} if rid else {})})
                if cancelled is not None and isinstance(ans, dict) and ans.get("cancelled"):
                    cancelled.set()
            except Exception:                      # noqa: BLE001 - best effort
                pass

    def _fetch_package(self, rid: str, work: Path) -> Path:
        """Download, verify (SHA-256 from the server) and unpack the run's package into `work`; refuses archives
        with unsafe entries (absolute, '..', links, too many or too large files) and package sources that reach
        outside the package (see check_package_sources)."""
        import hashlib
        pkg, headers = self._req("GET", f"/api/agent/runs/{rid}/package", raw=True, with_headers=True)
        want = (headers.get("X-SAI-Package-SHA256") or "").strip().lower()
        if not want:
            raise AgentError("the server sent the package without its SHA-256; refusing to flash it")
        if hashlib.sha256(pkg).hexdigest() != want:
            raise AgentError("package checksum mismatch (truncated or altered download); not flashed")
        safe_extract(pkg, work)
        check_package_sources(work / "sai_package")
        return work / "sai_package"

    def execute(self, run: dict):
        import shutil
        import threading
        rid, board = run.get("id"), run.get("board_id")
        if not (isinstance(rid, str) and SAFE_ID.fullmatch(rid)):     # it names a directory and a URL path here
            print(f"ignored a run with an unsafe id {str(rid)[:80]!r}")
            return
        drv = self.drivers.get(board) if isinstance(board, str) else None
        if drv is None:
            self._post_result(rid, {"ok": False, "error": f"board {str(board)[:64]} is not configured on this agent"})
            return
        work = self.work / rid
        done, cancelled = threading.Event(), threading.Event()
        threading.Thread(target=self._heartbeat_while, args=(done, rid, cancelled), daemon=True).start()

        def step():                               # a cancelled run stops between steps (download, build, flash)
            if cancelled.is_set():
                raise RunCancelled(f"run {rid} was cancelled on the server")
        try:
            pkg_dir = self._fetch_package(rid, work)
            step()
            req = run.get("request") or {}
            if req.get("frontend"):               # raw windows -> the package's own front end -> model
                fv = json.loads((pkg_dir / "hil_fe_vectors.json").read_text())
                raw = np.array(fv["raw"], np.int16 if fv["int16"] else np.float32)
                fw = hil.build_frontend(pkg_dir, pkg_dir / "app", drv.cfg["port"], raw,
                                        bool(fv["int16"]), bool(fv["stream"]), work / "fw")
            else:
                vec = np.array(json.loads((pkg_dir / "hil_vectors.json").read_text()), np.int8)
                fw = hil.build(pkg_dir, drv.cfg["port"], vec, work / "fw")
            step()
            drv.cancelled = cancelled
            try:
                res = drv.run(fw["elf"])
            except hil.HilError:
                step()
                if not drv.power_cycle():
                    raise
                res = drv.run(fw["elf"])
            step()
            clock = hil.PORTS[drv.cfg["port"]]["clock_hz"]
            cfg_clock = res.get("config", {}).get("clock")
            if cfg_clock and cfg_clock.isdigit():
                clock = int(cfg_clock)
            self._post_result(rid, {
                "ok": True, "emulated": drv.emulated, "outputs": res["outputs"], "cycles": res["cycles"],
                "latency_ms": None if drv.emulated or not clock else round(res["cycles"] / clock * 1000, 4),
                "frontend_cycles": res.get("frontend_cycles"),
                "frontend_latency_ms": None if drv.emulated or not clock or not res.get("frontend_cycles")
                else round(res["frontend_cycles"] / clock * 1000, 4),
                "stack_painted": res["stack_painted"], "board": board, "n_vectors": len(res["outputs"]),
                "config": res.get("config", {}),
                "firmware": f"sai-hil-harness 1 ({drv.cfg['port']}, text {fw['text']} B)",
                "log": [f"agent driver {type(drv).__name__}"]})
        except RunCancelled as e:                # the server no longer wants it: nothing to post
            print(str(e))
        except Exception as e:                   # report, never crash the agent
            self._post_result(rid, {"ok": False, "error": str(e)[-800:], "board": board, "emulated": drv.emulated})
        finally:
            done.set()
            drv.cancelled = None
            shutil.rmtree(work, ignore_errors=True)


# ---- lab setup: boards.json, doctor, register ----------------------------------------------------------------------
# The clocks SAI plans for (backend/sai_engine.TARGETS): only physical runs at these clocks calibrate latency.
REFERENCE_CLOCK_HZ = {"md6605": 66_666_666, "cortex-m7": 480_000_000}
DEFAULT_DRIVER = {"cortex-m7": "pyocd", "md6605": "jlink"}
DEFAULT_PORT = {("cortex-m7", "pyocd"): "stm32h753-nucleo", ("md6605", "jlink"): "md6605-evb",
                ("cortex-m7", "qemu"): "qemu-mps2-an500", ("md6605", "qemu"): "qemu-virt-rv32"}
SERIAL_GLOBS = ("/dev/serial/by-id/*", "/dev/ttyACM*", "/dev/ttyUSB*")


def serial_candidates() -> list[str]:
    import glob
    out = []
    for g in SERIAL_GLOBS:
        out += sorted(glob.glob(g))
    return out


def make_board(target: str, driver: str | None = None, board_id: str | None = None, name: str | None = None,
               port: str | None = None, serial: str | None = None, uid: str | None = None,
               jlink_device: str | None = None, pyocd_target: str | None = None, uhubctl: list[str] | None = None,
               baud: int | None = None) -> dict:
    """One boards.json entry, validated against the harness ports (backend/hil.PORTS) and the drivers."""
    import socket
    if target not in REFERENCE_CLOCK_HZ:
        raise ValueError(f"target must be one of {sorted(REFERENCE_CLOCK_HZ)}")
    driver = driver or DEFAULT_DRIVER[target]
    if driver not in DRIVERS:
        raise ValueError(f"driver must be one of {sorted(DRIVERS)}")
    port = port or DEFAULT_PORT.get((target, driver))
    if port not in hil.PORTS:
        raise ValueError(f"no harness port for {target} with driver {driver}; ports: {sorted(hil.PORTS)}")
    if hil.PORTS[port]["target"] != target:
        raise ValueError(f"port {port} builds for {hil.PORTS[port]['target']}, not {target}")
    emulated_port = hil.PORTS[port]["emulator"] is not None
    if (driver == "qemu") != emulated_port:
        raise ValueError(f"driver {driver} cannot run port {port} "
                         f"({'an emulated' if emulated_port else 'a physical'} port)")
    host = socket.gethostname().split(".")[0].upper()[:20] or "LAB"
    b = {"id": board_id or f"{host}-{'QEMU-' if driver == 'qemu' else ''}{target.upper()}-01",
         "name": name or {"stm32h753-nucleo": "NUCLEO-H753ZI", "md6605-evb": "MD6605 EVB"}.get(port, f"QEMU {target}"),
         "target": target, "port": port, "driver": driver}
    if driver != "qemu":
        b["serial"] = serial or next(iter(serial_candidates()), None)
        if not b["serial"]:
            raise ValueError("no serial port given and none found (/dev/ttyACM*, /dev/ttyUSB*): connect the board's "
                             "UART or pass --serial")
        if baud:
            b["baud"] = int(baud)
    if driver == "pyocd":
        b["pyocd_target"] = pyocd_target or "stm32h753zitx"
        if uid:
            b["uid"] = uid
    if driver == "jlink":
        b["jlink_device"] = jlink_device or "MD6605"
    if uhubctl:
        b["power"] = {"uhubctl": list(uhubctl)}
    return b


def _ask(prompt: str, default: str | None = None, choices: list[str] | None = None) -> str | None:
    hint = f" [{'/'.join(choices)}]" if choices else ""
    while True:
        v = input(f"{prompt}{hint}{f' ({default})' if default else ''}: ").strip() or default
        if not choices or v in choices:
            return v
        print(f"  choose one of {', '.join(choices)}")


def init_boards(a) -> int:
    """Write (or extend) boards.json from flags, or from a guided prompt when no --target is given."""
    out = Path(a.out)
    boards = json.loads(out.read_text()) if a.append and out.exists() else []
    if a.target:
        b = make_board(a.target, a.driver, a.id, a.name, a.port, a.serial, a.uid, a.jlink_device, a.pyocd_target,
                       a.uhubctl.split() if a.uhubctl else None, a.baud)
    elif sys.stdin.isatty():
        print("Guided boards.json entry (Enter keeps the default)")
        t = _ask("Target", "cortex-m7", sorted(REFERENCE_CLOCK_HZ))
        d = _ask("Driver (pyocd: ST-LINK/CMSIS-DAP, jlink: SEGGER J-Link, qemu: emulated)", DEFAULT_DRIVER[t],
                 sorted(DRIVERS))
        ser = None
        if d != "qemu":
            cands = serial_candidates()
            print("  serial ports found: " + (", ".join(cands) or "none"))
            ser = _ask("UART serial port", cands[0] if cands else None)
        uid = _ask("Probe UID (pyocd list; empty: any)") if d == "pyocd" else None
        hub = _ask("uhubctl location for power cycling, e.g. '-l 1-1 -p 2' (empty: none)")
        b = make_board(t, d, _ask("Board id", None), _ask("Display name", None), None, ser, uid,
                       uhubctl=hub.split() if hub else None)
    else:
        print("init: pass --target (and --driver/--serial ...) or run it in a terminal for the guided prompt",
              file=sys.stderr)
        return 2
    boards = [x for x in boards if x.get("id") != b["id"]] + [b]
    if a.dry_run:
        print(json.dumps(boards, indent=1))
        return 0
    out.write_text(json.dumps(boards, indent=1) + "\n")
    print(f"wrote {out}: {len(boards)} board(s); {b['id']} -> {b['target']} via {b['driver']} ({b['port']})")
    return 0


OK, WARN, FAIL, SKIP = "ok", "warn", "fail", "skip"
_MARK = {OK: "[ OK ]", WARN: "[WARN]", FAIL: "[FAIL]", SKIP: "[SKIP]"}


def _tool_version(cmd: list[str], timeout: int = 10) -> str | None:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    lines = (r.stdout or r.stderr or "").strip().splitlines()
    return lines[0][:120] if lines else ""


def _exists(tool: str) -> bool:
    import shutil
    return shutil.which(tool) is not None or ("/" in tool and Path(tool).is_file())


def doctor(boards: list[dict] | None = None, server: str | None = None, token: str | None = None,
           probe_timeout: int = 15) -> list[dict]:
    """Checks a lab PC before (and after) it joins the farm: Python deps, toolchains, probe tools and the probes
    themselves, serial ports, clock configuration and the platform connection. Never raises: every problem is a
    `fail` (blocks runs) or a `warn` (runs work, evidence or convenience suffers) row with a fix."""
    rows: list[dict] = []

    def add(group, name, status, detail, fix=None):
        rows.append({"group": group, "check": name, "status": status, "detail": detail, "fix": fix})

    # -- Python
    v = sys.version_info
    add("python", "interpreter", OK if v >= (3, 10) else FAIL, f"Python {v.major}.{v.minor}.{v.micro}",
        None if v >= (3, 10) else "install Python 3.10 or newer")
    add("python", "numpy", OK, f"numpy {np.__version__}")
    physical = [b for b in boards or [] if b.get("driver", "qemu") != "qemu"]
    try:
        import serial  # noqa: F401
        add("python", "pyserial", OK, "pyserial installed")
    except ImportError:
        add("python", "pyserial", FAIL if physical else WARN, "pyserial missing (UART capture of physical boards)",
            "pip install pyserial")

    # -- boards.json
    if boards is None:
        add("boards", "boards.json", WARN, "no boards.json given: checking every toolchain and probe tool",
            "create one with: board_agent.py init")
        boards = []
        ports = ["stm32h753-nucleo", "md6605-evb"]
        drivers = {"pyocd", "jlink"}
    else:
        ports, drivers = [], set()
        ids = set()
        for b in boards:
            bid = b.get("id") or "?"
            try:
                make_board(b.get("target"), b.get("driver", "qemu"), bid, b.get("name"), b.get("port"),
                           b.get("serial") or "-", b.get("uid"), b.get("jlink_device"), b.get("pyocd_target"))
                if bid in ids:
                    raise ValueError("duplicate board id")
                ids.add(bid)
                add("boards", bid, OK, f"{b['target']} via {b.get('driver', 'qemu')} on port {b['port']}")
                ports.append(b["port"])
                drivers.add(b.get("driver", "qemu"))
            except (ValueError, KeyError, TypeError) as e:
                add("boards", bid, FAIL, f"invalid entry: {e}", "fix the entry, or recreate it with board_agent.py init")
        if not boards:
            add("boards", "boards.json", FAIL, "no boards listed", "add one with: board_agent.py init")

    # -- toolchains (SAI's own target flags; the agent cross-compiles the HIL harness)
    for port in dict.fromkeys(ports):
        cc = hil.cc_for(port)
        isa = hil.PORTS[port]["isa"]
        if _exists(cc):
            add("toolchain", f"{isa} gcc ({port})", OK, _tool_version([cc, "--version"]) or cc)
            if "jlink" in drivers or not boards:
                ocp = objcopy_for(cc)
                add("toolchain", f"{isa} objcopy", OK if _exists(ocp) else FAIL, ocp,
                    None if _exists(ocp) else "install the full toolchain (binutils) next to gcc")
        else:
            fix = ("install the xPack RISC-V toolchain (riscv-none-elf-gcc) and put it on PATH or set SAI_MD6605_GCC"
                   if isa == "riscv" else "install arm-none-eabi-gcc (Arm GNU Toolchain) and put it on PATH")
            add("toolchain", f"{isa} gcc ({port})", FAIL if boards else WARN, f"{cc} not found", fix)
        emu = hil.PORTS[port]["emulator"]
        if emu:
            add("toolchain", f"emulator ({port})", OK if _exists(emu[0]) else FAIL, emu[0],
                None if _exists(emu[0]) else f"install {emu[0]} (qemu-system-misc / qemu-system-arm)")

    # -- probe tools and the probes
    if "pyocd" in drivers:
        if _exists("pyocd"):
            listing = None
            try:
                r = subprocess.run(["pyocd", "list"], capture_output=True, text=True, timeout=probe_timeout)
                listing = r.stdout
                add("probes", "pyocd", OK, _tool_version(["pyocd", "--version"]) or "pyocd")
            except (OSError, subprocess.TimeoutExpired) as e:
                add("probes", "pyocd", FAIL, f"pyocd list failed: {type(e).__name__}", "check the probe's USB link")
            for b in boards:
                if b.get("driver") != "pyocd" or listing is None:
                    continue
                if not b.get("uid"):
                    found = "No available debug probes" not in listing and listing.strip() != ""
                    add("probes", f"{b['id']} probe", OK if found else FAIL,
                        "a probe is connected (no uid configured: the first one is used)" if found
                        else "no debug probe connected", None if found else
                        "connect the ST-LINK USB cable; set the board's uid (pyocd list) when several are connected")
                else:
                    ok = b["uid"] in listing
                    add("probes", f"{b['id']} probe", OK if ok else FAIL, f"uid {b['uid']} " +
                        ("connected" if ok else "not found in `pyocd list`"),
                        None if ok else "check the USB cable / udev rules (pyocd's udev rules for ST-LINK)")
        else:
            add("probes", "pyocd", FAIL if boards else WARN, "pyocd not found (ST-LINK / CMSIS-DAP boards)",
                "pip install pyocd (and install its udev rules)")
    if "jlink" in drivers:
        if _exists("JLinkExe"):
            add("probes", "JLinkExe", OK, "SEGGER J-Link Commander found")
            import tempfile
            with tempfile.NamedTemporaryFile("w", suffix=".jlink", delete=False) as f:
                f.write("ShowEmuList\nexit\n")
            out = None
            try:
                r = subprocess.run(["JLinkExe", "-NoGui", "1", "-CommandFile", f.name], capture_output=True, text=True,
                                   timeout=probe_timeout)
                out = r.stdout
            except (OSError, subprocess.TimeoutExpired) as e:
                add("probes", "J-Link probe", FAIL, f"JLinkExe did not answer ({type(e).__name__})",
                    "check the J-Link USB link and SEGGER's udev rules")
            finally:
                Path(f.name).unlink(missing_ok=True)
            if out is not None:
                ok = "Serial number" in out or "Serial No" in out
                add("probes", "J-Link probe", OK if ok else FAIL,
                    "a J-Link is connected" if ok else "no J-Link listed by ShowEmuList",
                    None if ok else "connect the J-Link; install SEGGER's udev rules (99-jlink.rules)")
        else:
            add("probes", "JLinkExe", FAIL if boards else WARN, "JLinkExe not found (SEGGER J-Link boards: MD6605 EVB)",
                "install the SEGGER J-Link Software Pack (JLink_Linux_*.deb)")
    if _exists("openocd"):
        add("probes", "openocd", SKIP, "found; not used by the agent's drivers (pyocd, jlink)")
    else:
        add("probes", "openocd", SKIP, "not installed; optional (the agent flashes with pyocd or J-Link)")
    if any((b.get("power") or {}).get("uhubctl") for b in boards):
        add("probes", "uhubctl", OK if _exists("uhubctl") else WARN, "power cycling of failing boards",
            None if _exists("uhubctl") else "apt install uhubctl (without it a hung board needs a hand)")

    # -- serial ports
    cands = serial_candidates()
    add("serial", "ports found", OK if cands or not physical else WARN, ", ".join(cands) or "none",
        None if cands or not physical else "connect the board's UART (ST-LINK VCP: /dev/ttyACM*, FTDI: /dev/ttyUSB*)")
    for b in physical:
        p = b.get("serial")
        if not p:
            add("serial", b.get("id", "?"), FAIL, "no serial port configured", "set \"serial\" in boards.json")
        elif not Path(p).exists():
            add("serial", b.get("id", "?"), FAIL, f"{p} does not exist", "connect the board, or fix \"serial\" "
                "(prefer a stable /dev/serial/by-id/... path)")
        elif not os.access(p, os.R_OK | os.W_OK):
            add("serial", b.get("id", "?"), FAIL, f"{p}: no read/write permission",
                "sudo usermod -aG dialout $USER (then log in again), or run the service as a dialout member")
        else:
            add("serial", b.get("id", "?"), OK, f"{p} readable and writable")

    # -- clock configuration: only physical runs at the reference clock calibrate latency
    for b in boards:
        port = b.get("port")
        if port not in hil.PORTS:
            continue
        bid, ref = b.get("id", "?"), REFERENCE_CLOCK_HZ.get(b.get("target"))
        if hil.PORTS[port]["emulator"]:
            add("clock", bid, OK, "emulated: counts are QEMU instructions, labelled emulated (never latency evidence)")
            continue
        clk = b.get("clock_hz") or hil.PORTS[port]["clock_hz"]
        if clk == ref:
            add("clock", bid, OK, f"{clk:,} Hz = reference clock of {b['target']} (the harness CFG line reports the "
                "clock actually running; runs at another clock never calibrate)")
        else:
            add("clock", bid, WARN, f"{clk:,} Hz configured, reference is {ref:,} Hz: runs are stored as "
                "measured_off_clock and never calibrate", "run the board at the reference clock")
        if port == "md6605-evb":
            src = (hil.H / "ports" / "md6605_evb.c").read_text()
            if "TODO(M4 bring-up)" in src:
                add("clock", f"{bid} UART", WARN, "harness/ports/md6605_evb.c has no UART transmit yet (vendor SDK)",
                    "fill MD6605_UART_TX / port_putc from the MD6605 SDK, and check the clock line (66.67 MHz) "
                    "(docs/LAB_SETUP.md)")

    # -- platform
    if not server:
        add("platform", "server", SKIP, "no --server given")
    else:
        try:
            with urllib.request.urlopen(server.rstrip("/") + "/api/health", timeout=10) as r:   # noqa: S310
                h = json.loads(r.read() or b"{}")
            add("platform", "server", OK if h.get("ok") else FAIL, f"{server}: version {h.get('version')}")
        except (OSError, ValueError) as e:
            add("platform", "server", FAIL, f"{server} unreachable: {str(e)[:160]}",
                "check the URL, the proxy (HTTPS_PROXY) and the firewall")
        if not token:
            add("platform", "agent token", SKIP, "no token given (SAI_AGENT_TOKEN or --token)")
        else:
            try:
                Agent(server, token, [])._req("POST", "/api/agent/poll", {"health": {}, "heartbeat_only": True})
                add("platform", "agent token", OK, "accepted by the server")
            except urllib.error.HTTPError as e:
                add("platform", "agent token", FAIL, f"rejected (HTTP {e.code})",
                    "create a token in Admin -> Lab agents (it is shown once) and pass it again")
            except (OSError, ValueError) as e:
                add("platform", "agent token", FAIL, f"not checked: {str(e)[:160]}")
    return rows


def format_doctor(rows: list[dict]) -> str:
    lines = ["SAI lab agent doctor", ""]
    group = None
    for r in rows:
        if r["group"] != group:
            group = r["group"]
            lines.append(group)
        lines.append(f"  {_MARK[r['status']]} {r['check']:<26} {r['detail']}")
        if r["fix"] and r["status"] in (FAIL, WARN):
            lines.append(f"  {'':6} {'':<26} -> {r['fix']}")
    n = {s: sum(1 for r in rows if r["status"] == s) for s in (OK, WARN, FAIL, SKIP)}
    lines += ["", f"{n[OK]} ok, {n[WARN]} warning(s), {n[FAIL]} failure(s), {n[SKIP]} skipped: "
              + ("NOT READY (fix the [FAIL] rows)" if n[FAIL] else "READY" if any(
                  r["group"] == "boards" and r["status"] == OK for r in rows) else
                 "no failures, but no boards configured yet (board_agent.py init)")]
    return "\n".join(lines)


def _load_boards(path: str | None) -> list[dict] | None:
    if not path:
        return None
    return json.loads(Path(path).read_text())


def main(argv: list[str] | None = None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmds = ("run", "doctor", "init", "register")
    cmd = argv.pop(0) if argv and argv[0] in cmds else "run"      # legacy: flags only = run
    ap = argparse.ArgumentParser(prog=f"board_agent.py {cmd}")
    env_server, env_token = os.environ.get("SAI_AGENT_SERVER"), os.environ.get("SAI_AGENT_TOKEN")
    if cmd in ("run", "register", "doctor"):
        ap.add_argument("--server", default=env_server, required=cmd != "doctor" and not env_server)
        env_file = os.environ.get("SAI_AGENT_TOKEN_FILE")
        ap.add_argument("--token", default=env_token, help="agent token (default: $SAI_AGENT_TOKEN)",
                        required=cmd != "doctor" and not env_token and not env_file)
        ap.add_argument("--token-file", default=env_file,
                        help="file holding the agent token (default: $SAI_AGENT_TOKEN_FILE); kept up to date when the "
                             "agent rotates its token")
        ap.add_argument("--boards", required=cmd != "doctor", help="JSON file listing the boards on this machine")
    if cmd == "doctor":
        ap.add_argument("--json", action="store_true", help="machine-readable output")
    if cmd == "init":
        ap.add_argument("--out", default="boards.json")
        ap.add_argument("--append", action="store_true", help="add to an existing boards.json")
        ap.add_argument("--dry-run", action="store_true", help="print the result, write nothing")
        ap.add_argument("--target", choices=sorted(REFERENCE_CLOCK_HZ))
        ap.add_argument("--driver", choices=sorted(DRIVERS))
        ap.add_argument("--id")
        ap.add_argument("--name")
        ap.add_argument("--port", choices=sorted(hil.PORTS))
        ap.add_argument("--serial")
        ap.add_argument("--baud", type=int)
        ap.add_argument("--uid", help="pyocd probe uid (pyocd list)")
        ap.add_argument("--jlink-device")
        ap.add_argument("--pyocd-target")
        ap.add_argument("--uhubctl", help="uhubctl location args for power cycling, e.g. '-l 1-1 -p 2'")
    a = ap.parse_args(argv)
    if cmd in ("run", "register", "doctor"):
        a.token = read_token(a.token, a.token_file)
        if cmd != "doctor" and not a.token:
            ap.error("give --token, --token-file, $SAI_AGENT_TOKEN or $SAI_AGENT_TOKEN_FILE")
    if cmd == "init":
        try:
            return init_boards(a)
        except ValueError as e:
            print(f"init: {e}", file=sys.stderr)
            return 2
    if cmd == "doctor":
        try:
            bl = _load_boards(a.boards)
        except (OSError, ValueError) as e:
            print(f"cannot read {a.boards}: {e}", file=sys.stderr)
            return 2
        rows = doctor(bl, a.server, a.token)
        print(json.dumps(rows, indent=1) if a.json else format_doctor(rows))
        return 1 if any(r["status"] == FAIL for r in rows) else 0
    agent = Agent(a.server, a.token, _load_boards(a.boards), token_file=a.token_file)
    if cmd == "register":
        try:
            r = agent.register()
        except (OSError, ValueError) as e:
            print(f"register failed: {e}", file=sys.stderr)
            return 1
        for b in r.get("boards", []):
            print(f"  {b['id']}: " + (f"ERROR {b['error']}" if b.get("error") else f"registered ({b['target']})"))
        print(f"agent {r.get('agent_id')}: {len(r.get('boards', []))} board(s)")
        return 1 if any(b.get("error") for b in r.get("boards", [])) or not r.get("boards") else 0
    agent.loop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
