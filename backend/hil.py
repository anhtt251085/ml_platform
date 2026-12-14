# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""HIL firmware: build the SAI harness (harness/) around a SAI build for one board port, and run it under QEMU.

Ports (harness/ports/*.c + harness/ld/*.ld):
  qemu-mps2-an500   Cortex-M7 + FPU in QEMU (MPS2 AN500)     runs in CI and on the platform  -> `emulated`
  qemu-virt-rv32    RV32IMAFC in QEMU virt                    runs in CI and on the platform  -> `emulated`
  stm32h753-nucleo  NUCLEO-H753ZI, USART3 + DWT CYCCNT        lab agent (pyOCD flash)         -> `measured`
  md6605-evb        Sanken MD6605 EVB, mcycle (UART from SDK) lab agent (J-Link flash)        -> `measured`
The compile flags are SAI's own for each target, so the harness links the package library unchanged.
Emulated cycle counts follow QEMU's -icount instruction clock: they show the program runs and its outputs are
bit-exact on the target ISA; they are never latency evidence.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from . import sai_engine

ROOT = Path(__file__).resolve().parents[1]
H = ROOT / "harness"

M7_FLAGS = ["-mcpu=cortex-m7", "-mfpu=fpv5-d16", "-mfloat-abi=hard", "-mthumb", "-O2", "-std=gnu11",
            "-ffunction-sections", "-fdata-sections", "-fsigned-char"]
RV_FLAGS = ["-march=rv32imafc_zicsr", "-mabi=ilp32", "-O2", "-ffunction-sections", "-fdata-sections",
            "-fsigned-char", "-msmall-data-limit=8"]


def _rv_cc() -> str:
    return os.environ.get("SAI_MD6605_GCC") or shutil.which("riscv-none-elf-gcc") or "riscv-none-elf-gcc"


PORTS = {
    "qemu-mps2-an500": {"target": "cortex-m7", "isa": "arm", "flags": M7_FLAGS, "startup": "startup_cm7.c",
                        "emulator": ["qemu-system-arm", "-M", "mps2-an500", "-nographic", "-monitor", "none",
                                     "-semihosting-config", "enable=on,target=native", "-icount", "shift=0",
                                     "-kernel"], "clock_hz": None},
    "qemu-virt-rv32": {"target": "md6605", "isa": "riscv", "flags": RV_FLAGS, "startup": "startup_rv32.S",
                       "emulator": ["qemu-system-riscv32", "-M", "virt", "-bios", "none", "-nographic",
                                    "-monitor", "none", "-icount", "shift=0", "-kernel"], "clock_hz": None,
                       "counts": "instructions"},
    # the same emulated core with the front end compiled for an MCU without FPU (RV32IMAC: Cortex-M0/M3-class
    # arithmetic): measures what integer front ends save there. The SAI library is linked unchanged.
    "qemu-virt-rv32-nofpu": {"target": "md6605", "isa": "riscv", "flags": RV_FLAGS, "startup": "startup_rv32.S",
                             "app_flags": ["-march=rv32imac_zicsr", "-mabi=ilp32"],
                             "emulator": ["qemu-system-riscv32", "-M", "virt", "-bios", "none", "-nographic",
                                          "-monitor", "none", "-icount", "shift=0", "-kernel"], "clock_hz": None,
                             "counts": "instructions", "port_file": "qemu-virt-rv32"},
    "stm32h753-nucleo": {"target": "cortex-m7", "isa": "arm", "flags": M7_FLAGS, "startup": "startup_cm7.c",
                         "emulator": None, "clock_hz": 480_000_000},
    "md6605-evb": {"target": "md6605", "isa": "riscv", "flags": RV_FLAGS, "startup": "startup_rv32.S",
                   "emulator": None, "clock_hz": 66_666_666},
}


class HilError(RuntimeError):
    pass


# ---- bounded toolchain / emulator processes (round 22) ------------------------------------------------------------
# Every gcc, `size`, host program and QEMU run goes through sai_engine.run_bounded: own process group killed on
# timeout / job cancel / exit, memory + file-size caps, private cwd and TMPDIR, output in files. QEMU runs also hold
# one of the machine-wide compile slots (SAI_MAX_PARALLEL) and their UART output is capped: firmware that prints
# forever is stopped at QEMU_MAX_OUTPUT_MB instead of growing memory or disk.
BUILD_TIMEOUT = 300
SIZE_TIMEOUT = 60
QEMU_MAX_OUTPUT_MB = int(os.environ.get("SAI_QEMU_MAX_OUTPUT_MB") or 16)


def _err(msg: str) -> HilError:
    """A HilError as a customer may see it (no server paths, no gcc source excerpts, bounded length)."""
    return HilError(sai_engine.scrub(msg))


def _run(cmd: list, timeout: float, what: str, **kw) -> subprocess.CompletedProcess:
    """run_bounded for the HIL toolchain: a timeout, a start failure or too much output is a HilError; a job cancel
    stays sai_engine.Cancelled (an InterruptedError)."""
    try:
        return sai_engine.run_bounded([str(c) for c in cmd], timeout, what=what, **kw)
    except sai_engine.SaiFailure as e:
        raise _err(str(e)) from None


def _abs(p) -> Path:
    return Path(p).absolute()


def cc_for(port: str) -> str:
    return "arm-none-eabi-gcc" if PORTS[port]["isa"] == "arm" else _rv_cc()


def available(port: str) -> bool:
    p = PORTS[port]
    cc_ok = shutil.which(cc_for(port)) is not None or Path(cc_for(port)).exists()
    emu_ok = p["emulator"] is None or shutil.which(p["emulator"][0]) is not None
    return cc_ok and emu_ok


def write_vectors(path: Path, x: np.ndarray):
    if len(x) == 0:
        raise HilError("no test vectors")
    x = np.ascontiguousarray(x.reshape(len(x), -1), dtype=np.int8)
    rows = ",\n".join("  {" + ",".join(str(int(v)) for v in r) + "}" for r in x)
    path.write_text("/* Generated: SAI HIL test vectors (int8, model input layout). */\n#include <stdint.h>\n"
                    f"#define SAI_HIL_N {len(x)}u\n"
                    f"static const int8_t sai_hil_inputs[{len(x)}][{x.shape[1]}] = {{\n{rows}\n}};\n")


def build(sai_build: Path, port: str, vectors: np.ndarray, out: Path, timing: bool = True) -> dict:
    """Compile the harness + port + startup and link the build's lib/libsai_model.a. Returns elf path and sizes."""
    p = PORTS[port]
    sai_build, out = _abs(sai_build), _abs(out)
    out.mkdir(parents=True, exist_ok=True)
    write_vectors(out / "hil_vectors.h", vectors)
    elf = out / f"sai_hil_{port}.elf"
    cc = cc_for(port)
    srcs = [H / "sai_hil.c", H / "ports" / f"{port.replace('-', '_')}.c", H / p["startup"]]
    cmd = [cc, *p["flags"], *([] if timing else ["-DSAI_HIL_NO_TIMING"]), "-I", str(out), "-I",
           str(sai_build / "model"), "-I", str(H), *map(str, srcs),
           str(sai_build / "lib" / "libsai_model.a"), "-nostartfiles", "--specs=nano.specs", "--specs=nosys.specs",
           "-Wl,--gc-sections", "-T", str(H / "ld" / f"{port.replace('-', '_')}.ld"), "-lm", "-lgcc", "-o", str(elf)]
    proc = _run(cmd, BUILD_TIMEOUT, f"harness build for {port}")
    if proc.returncode:
        raise _err(f"harness build for {port} failed: {proc.stderr[-1500:]}")
    size_tool = cc[:-3] + "size" if cc.endswith("gcc") else "size"
    sz = _size(size_tool, elf)
    text = data = bss = None
    m = re.search(r"^\s*(\d+)\s+(\d+)\s+(\d+)", sz.stdout, re.M)
    if m:
        text, data, bss = map(int, m.groups())
    return {"elf": str(elf), "port": port, "text": text, "data": data, "bss": bss}


def write_fe_vectors(path: Path, raw: np.ndarray, int16: bool, stream: bool):
    """Raw windows [n, C, T] for the front-end harness (int16 counts or float sensor units), channel-major."""
    if len(raw) == 0:
        raise HilError("no test vectors")
    n, C, T = raw.shape
    flat = raw.reshape(n, -1)
    ctype = "int16_t" if int16 else "float"
    fmt = (lambda v: str(int(v))) if int16 else (lambda v: f"{float(np.float32(v))!r}f")
    rows = ",\n".join("  {" + ",".join(fmt(v) for v in r) + "}" for r in flat)
    path.write_text("/* Generated: SAI HIL raw windows for the front-end harness. */\n#include <stdint.h>\n"
                    f"#define SAI_FE_N {n}u\n#define SAI_FE_C {C}\n#define SAI_FE_T {T}\n"
                    f"#define SAI_FE_INT16 {int(int16)}\n#define SAI_FE_STREAM {int(stream)}\n"
                    f"static const {ctype} sai_fe_raw[{n}][{C * T}] = {{\n{rows}\n}};\n")


def build_frontend(sai_build: Path, app_dir: Path, port: str, raw: np.ndarray, int16: bool, stream: bool,
                   out: Path, timing: bool = True) -> dict:
    """The front-end harness: harness/sai_fe_hil.c + the package's own example firmware (app_dir: main_example.c,
    sai_app.h, frontend/ with sai_frontend_config.h and the sai_features sources) + the build's libsai_model.a."""
    p = PORTS[port]
    sai_build, app_dir, out = _abs(sai_build), _abs(app_dir), _abs(out)
    out.mkdir(parents=True, exist_ok=True)
    write_fe_vectors(out / "hil_fe_vectors.h", raw, int16, stream)
    elf = out / f"sai_fe_hil_{port}.elf"
    cc = cc_for(port)
    fe = app_dir / "frontend"
    pf = p.get("port_file", port).replace("-", "_")
    inc = ["-I", str(out), "-I", str(app_dir), "-I", str(fe), "-I", str(sai_build), "-I", str(sai_build / "model"),
           "-I", str(H)]
    app_srcs = [app_dir / "main_example.c", fe / "sai_features.c"]
    objs = []
    if p.get("app_flags"):                 # the application (front end + example) for another core variant
        flags = [f for f in p["flags"] if not f.startswith(("-march", "-mabi"))] + p["app_flags"]
        for src in app_srcs:
            o = out / (src.stem + ".o")
            r = _run([cc, *flags, "-ffp-contract=off", *inc, "-c", str(src), "-o", str(o)], BUILD_TIMEOUT,
                     f"front-end build for {port}")
            if r.returncode:
                raise _err(f"front-end build for {port} failed: {r.stderr[-1500:]}")
            objs.append(str(o))
        app_srcs = []
    srcs = [H / "sai_fe_hil.c", *app_srcs, H / "ports" / f"{pf}.c", H / p["startup"]]
    cmd = [cc, *p["flags"], "-ffp-contract=off", *([] if timing else ["-DSAI_HIL_NO_TIMING"]), *inc,
           *map(str, srcs), *objs,
           str(sai_build / "lib" / "libsai_model.a"), "-nostartfiles", "--specs=nano.specs", "--specs=nosys.specs",
           "-Wl,--gc-sections", "-T", str(H / "ld" / f"{pf}.ld"), "-lm", "-lgcc", "-o", str(elf)]
    proc = _run(cmd, BUILD_TIMEOUT, f"front-end harness build for {port}")
    if proc.returncode:
        raise _err(f"front-end harness build for {port} failed: {proc.stderr[-1500:]}")
    size_tool = cc[:-3] + "size" if cc.endswith("gcc") else "size"
    sz = _size(size_tool, elf)
    text = data = bss = None
    m = re.search(r"^\s*(\d+)\s+(\d+)\s+(\d+)", sz.stdout, re.M)
    if m:
        text, data, bss = map(int, m.groups())
    return {"elf": str(elf), "port": port, "text": text, "data": data, "bss": bss}


def _size(size_tool: str, elf) -> subprocess.CompletedProcess:
    """`size` of the firmware, bounded (a hung tool never stalls the agent or the build job)."""
    try:
        return sai_engine.run_bounded([size_tool, str(_abs(elf))], SIZE_TIMEOUT, what="size", max_stdout=1 << 20)
    except sai_engine.SaiFailure:          # not installed, hung (killed), absurd output: sizes unknown
        return subprocess.CompletedProcess([size_tool], 1, "", "")


MAX_VECTORS = 4096                   # the header's vector count a board may announce


LINE = re.compile(r"^(SAI-HIL|CFG|OUT|CYCFE|CYC|STACK|DONE)\b(.*)$")


def parse(stdout: str) -> dict:
    """Parse the harness line protocol strictly: lines before the SAI-HIL header are ignored (boot noise), outputs
    are placed by index, and the result must hold exactly the header's vector count of the header's size."""
    res = {"outputs": [], "cycles": None, "stack_painted": None, "status": None, "header": None, "config": {}}
    outs: dict[int, list] = {}
    try:
        for raw in stdout.replace("\r", "").splitlines():
            m = LINE.match(raw.strip())
            if not m:
                continue
            kind, rest = m.group(1), m.group(2).split()
            if kind == "SAI-HIL":
                res["header"], outs, res["status"] = [int(v) for v in rest[:4]], {}, None
                if len(res["header"]) < 4 or not 0 <= res["header"][1] <= MAX_VECTORS \
                        or not 0 <= res["header"][3] <= 1 << 16:
                    raise HilError(f"bad harness header {rest[:4]}")
            elif res["header"] is None:
                continue
            elif kind == "CFG":
                res["config"] = dict(kv.split("=", 1) for kv in rest if "=" in kv)
            elif kind == "OUT":
                i, hexs = int(rest[0]), rest[1]
                if not 0 <= i < res["header"][1]:
                    raise HilError(f"OUT {i}: index outside the header's {res['header'][1]} vectors")
                if res["header"] and len(hexs) != 2 * res["header"][3]:
                    raise HilError(f"OUT {i}: {len(hexs) // 2} bytes, expected {res['header'][3]}")
                outs[i] = np.frombuffer(bytes.fromhex(hexs), dtype=np.int8).astype(int).tolist()
            elif kind == "CYC":
                res["cycles"], res["cycles_min"], res["cycles_max"] = map(int, rest[:3])
            elif kind == "CYCFE":
                res["frontend_cycles"], res["frontend_cycles_min"], res["frontend_cycles_max"] = map(int, rest[:3])
            elif kind == "STACK":
                res["stack_painted"] = int(rest[0])
            elif kind == "DONE":
                res["status"] = rest[0] if rest else "?"
    except (ValueError, IndexError) as e:
        raise HilError(f"garbled harness output: {e}") from None
    if res["status"] == "ok":
        n = res["header"][1] if res["header"] else 0
        if sorted(outs) != list(range(n)):
            raise HilError(f"harness reported {len(outs)} of {n} outputs (lost UART lines?)")
    res["outputs"] = [outs[i] for i in sorted(outs)]
    return res


def run_emulated(elf: str, port: str, timeout: int = 120) -> dict:
    """The firmware under QEMU, bounded: a compile slot, the timeout, job cancel (Cancelled), the whole QEMU process
    group killed afterwards, UART output capped at QEMU_MAX_OUTPUT_MB. Errors are HilError, scrubbed."""
    p = PORTS[port]
    if not p["emulator"]:
        raise HilError(f"{port} is a physical board; a lab agent flashes it")
    cap = max(1, QEMU_MAX_OUTPUT_MB)
    try:
        proc = sai_engine.run_bounded([*p["emulator"], str(_abs(elf))], timeout, what=f"QEMU ({port})", slot=True,
                                      file_mb=cap, max_stdout=cap * 2 ** 20 - 1)
    except sai_engine.SaiFailure as e:
        code = (e.detail or {}).get("code")
        if code == "sai.timeout":
            raise HilError(f"{port}: harness did not finish (timeout after {timeout:g} s; QEMU stopped)") from None
        if code == "sai.output_too_large":
            raise HilError(f"{port}: the firmware printed more than {cap} MB without finishing (QEMU stopped)") \
                from None
        raise _err(f"{port}: {e}") from None
    stdout, stderr = proc.stdout, proc.stderr
    res = parse(stdout)
    res["uart"] = stdout[-6000:]
    if res["status"] != "ok":
        raise _err(f"{port}: harness did not finish ({res['status']}); output tail: {stdout[-300:]!r}; "
                   f"qemu: {stderr.strip()[-300:]!r}")
    return res


# ---- on-device forecasters ----------------------------------------------------------------------------------------
FC_HOST = r"""#include <stdio.h>
#include <string.h>
#include <stdint.h>
#include "sai_forecast_model.h"
#include "test_vectors.h"
static float out[SAI_FORECAST_HORIZON];
int main(void) {
#ifdef SAI_FORECAST_MEMBERS
    static sai_fc_state_t st[SAI_FORECAST_MEMBERS];
    static float seasons[SAI_FORECAST_SEASON_FLOATS], scores[SAI_FORECAST_MEMBERS], tmp[SAI_FORECAST_HORIZON];
    static uint8_t seen[SAI_FORECAST_MEMBERS];
    sai_fc_bank_t bk;
    if (sai_fc_bank_init(&bk, SAI_FORECAST_MEMBERS, sai_forecast_bank, st, seasons, scores, seen, SAI_FORECAST_LAM,
                         SAI_FORECAST_COMBINE)) return 2;
    for (int i = 0; i < SAI_TV_N; i++) { sai_fc_bank_update(&bk, sai_tv_series[i]);
                                         sai_fc_bank_forecast(&bk, SAI_FORECAST_HORIZON, out, tmp); }
#else
    static float season[SAI_FORECAST_SEASON];
    sai_fc_state_t st1;
    if (sai_fc_init(&st1, &sai_forecast_params, season)) return 2;
    for (int i = 0; i < SAI_TV_N; i++) { sai_fc_update(&st1, sai_tv_series[i]);
                                         sai_fc_forecast(&st1, SAI_FORECAST_HORIZON, out); }
#endif
    unsigned char b[sizeof out];
    memcpy(b, out, sizeof b);
    for (unsigned k = 0; k < sizeof b; k++) printf("%d ", (int)(signed char)b[k]);
    printf("\n");
    return 0;
}
"""


def forecaster_expected(c_dir: Path, work: Path) -> list:
    """The forecast bytes (as int8, the harness's OUT encoding) of the same C built on the host: IEEE float32
    without FMA (-ffp-contract=off), so the MCU must print the same bytes."""
    import shutil as _sh
    cc = _sh.which("cc") or _sh.which("gcc")
    if not cc:
        raise HilError("no host C compiler to compute the expected forecast")
    c_dir, work = _abs(c_dir), _abs(work)
    work.mkdir(parents=True, exist_ok=True)
    (work / "host_fc.c").write_text(FC_HOST)
    exe = work / "host_fc"
    p = _run([cc, "-O2", "-std=c11", "-ffp-contract=off", "-I", str(c_dir), str(work / "host_fc.c"),
              str(c_dir / "sai_forecast.c"), "-o", str(exe)], BUILD_TIMEOUT, "host forecaster build")
    if p.returncode:
        raise _err("host forecaster build failed: " + p.stderr[-800:])
    r = _run([str(exe)], 120, "host forecaster run", max_stdout=4 << 20)
    if r.returncode:
        raise HilError("host forecaster run failed")
    return [[int(v) for v in r.stdout.split()]]


def build_forecaster(c_dir: Path, port: str, out: Path) -> dict:
    """The forecaster harness (harness/sai_fc_hil.c) + the exported C (c_dir: sai_forecast.c/.h,
    sai_forecast_model.h, test_vectors.h) for one board port."""
    p = PORTS[port]
    c_dir, out = _abs(c_dir), _abs(out)
    out.mkdir(parents=True, exist_ok=True)
    elf = out / f"sai_fc_hil_{port}.elf"
    cc = cc_for(port)
    pf = p.get("port_file", port).replace("-", "_")
    flags = p["flags"] if not p.get("app_flags") else \
        [f for f in p["flags"] if not f.startswith(("-march", "-mabi"))] + p["app_flags"]
    srcs = [H / "sai_fc_hil.c", c_dir / "sai_forecast.c", H / "ports" / f"{pf}.c", H / p["startup"]]
    cmd = [cc, *flags, "-ffp-contract=off", "-I", str(c_dir), "-I", str(H), *map(str, srcs), "-nostartfiles",
           "--specs=nano.specs", "--specs=nosys.specs", "-Wl,--gc-sections", "-T", str(H / "ld" / f"{pf}.ld"),
           "-lm", "-lgcc", "-o", str(elf)]
    proc = _run(cmd, BUILD_TIMEOUT, f"forecaster harness build for {port}")
    if proc.returncode:
        raise _err(f"forecaster harness build for {port} failed: {proc.stderr[-1500:]}")
    size_tool = cc[:-3] + "size" if cc.endswith("gcc") else "size"
    sz = _size(size_tool, elf)
    text = data = bss = None
    m = re.search(r"^\s*(\d+)\s+(\d+)\s+(\d+)", sz.stdout, re.M)
    if m:
        text, data, bss = map(int, m.groups())
    return {"elf": str(elf), "port": port, "text": text, "data": data, "bss": bss}
