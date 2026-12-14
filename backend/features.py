# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Python binding of frontends/sai_features.c (ctypes). Training computes features with the very C the MCU runs.

A template opts in with a `frontend` block, e.g.
    {"type": "mfcc", "raw_length": 16000, "sample_rate": 16000, "frame": 480, "stride": 320, "n_fft": 512,
     "n_mels": 40, "n_coef": 10, "f_lo": 20, "f_hi": 4000}
    {"type": "band_energy", "raw_length": 256, "n_fft": 256, "bands": 64}
    {"type": "logband_stft", "raw_length": 256, "n_fft": 32, "bands": 8}   (AutoML spectrogram front end)
    {"type": "rocket", "raw_length": 256, "channels": 3, "kernels": 200, "seed": 17}  (AutoML ROCKET features)
    {"type": "minirocket", "raw_length": 256, "channels": 3, "params": {...}}     (AutoML MiniRocket; fitted tables)
Optional keys (AutoML front ends):
    "input": "int16", "input_scale": s   the MCU feeds int16 samples (value = count * s): half the raw-window RAM,
                                         and features go straight into the model's int8 input (no float buffer);
                                         the spectrogram then streams (n_fft samples per channel held, not the window)
    "norm": {"mean": [...], "std": [...]} per-channel normalisation the engine trained the kernels on
Raw data is [N, C, T]; features come out in the model's input layout [N, C, H, W]:
    band_energy -> [N, C, 1, bands]      (1-D over bands)
    logband_stft -> [N, C, bands, frames] (2-D; every channel)
    rocket      -> [N, 1, 1, 2 * kernels]  (PPV and max per kernel; a dense head reads them)
    minirocket  -> [N, 1, 1, n_features]   (PPV per bias)
    mfcc        -> [N, 1, frames, n_coef] (2-D; channel 0 of the raw data)
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import threading
import uuid
from pathlib import Path

import numpy as np

from . import config, sai_engine

SRC = config.ROOT / "frontends"
_lib = None
_lock = threading.Lock()


BUILD_TIMEOUT = 300


def _build(cmd: list, what: str):
    """A host C build of the platform's own sources, bounded (sai_engine.run_bounded: timeout, process-group kill,
    memory / file caps, job cancel). A timeout or a missing compiler is a RuntimeError; the output file is removed."""
    try:
        return sai_engine.run_bounded([str(c) for c in cmd], BUILD_TIMEOUT, what=what)
    except sai_engine.SaiFailure as e:
        Path(cmd[cmd.index("-o") + 1]).unlink(missing_ok=True)
        raise RuntimeError(f"{what} failed: {e}") from None
    except BaseException:
        Path(cmd[cmd.index("-o") + 1]).unlink(missing_ok=True)
        raise


class _Cfg(ctypes.Structure):
    _fields_ = [("sample_rate", ctypes.c_int), ("frame", ctypes.c_int), ("stride", ctypes.c_int),
                ("n_fft", ctypes.c_int), ("n_mels", ctypes.c_int), ("n_coef", ctypes.c_int),
                ("f_lo", ctypes.c_float), ("f_hi", ctypes.c_float)]


class _RocketKernel(ctypes.Structure):
    _fields_ = [("len", ctypes.c_uint8), ("n_ch", ctypes.c_uint8), ("dilation", ctypes.c_uint16),
                ("pad", ctypes.c_uint16), ("w_off", ctypes.c_uint16), ("ch_off", ctypes.c_uint16),
                ("bias", ctypes.c_float)]


class _MiniUnit(ctypes.Structure):
    _fields_ = [("dilation", ctypes.c_uint16), ("pad", ctypes.c_uint16), ("taps", ctypes.c_uint8 * 3),
                ("n_ch", ctypes.c_uint8), ("ch_off", ctypes.c_uint16), ("b_off", ctypes.c_uint16),
                ("n_bias", ctypes.c_uint16)]


class _Q8(ctypes.Structure):
    _fields_ = [("a", ctypes.c_float), ("b", ctypes.c_float)]


class _FFTTab(ctypes.Structure):
    _fields_ = [("window", ctypes.POINTER(ctypes.c_float)), ("cos_tw", ctypes.POINTER(ctypes.c_float)),
                ("sin_tw", ctypes.POINTER(ctypes.c_float))]


def fft_tables(n_fft: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hann window (symmetric, n_fft points) and twiddles cos / sin(-2 pi j / n_fft), j < n_fft / 2, as float32: the
    tables the model ships with (computed in double precision once, never on the MCU)."""
    n = int(n_fft)
    i = np.arange(n)
    win = (0.5 - 0.5 * np.cos(2 * np.pi * i / (n - 1))) if n > 1 else np.zeros(1)
    j = np.arange(n // 2)
    return (win.astype(np.float32), np.cos(-2 * np.pi * j / n).astype(np.float32),
            np.sin(-2 * np.pi * j / n).astype(np.float32))


def _tab(n_fft: int):
    """ctypes view of the tables (the arrays are kept alive on the struct)."""
    w, c, s = fft_tables(n_fft)
    t = _FFTTab(_p(w), _p(c), _p(s))
    t._keep = (w, c, s)
    return t


class _MRStream(ctypes.Structure):
    _fields_ = [("channels", ctypes.c_int), ("n", ctypes.c_int), ("n_units", ctypes.c_int), ("ring_len", ctypes.c_int),
                ("max_reach", ctypes.c_int), ("stride", ctypes.c_int), ("units", ctypes.c_void_p), ("thresholds", ctypes.c_void_p),
                ("qa", ctypes.c_void_p), ("qb", ctypes.c_void_p), ("chans", ctypes.c_void_p),
                ("feat_a", ctypes.c_void_p), ("feat_b", ctypes.c_void_p), ("ring", ctypes.c_void_p),
                ("counts", ctypes.c_void_p), ("k", ctypes.c_int), ("sorted", ctypes.c_int),
                ("ring_channels", ctypes.c_int), ("ring_src", ctypes.c_void_p)]


class _Stream(ctypes.Structure):
    _fields_ = [("channels", ctypes.c_int), ("n", ctypes.c_int), ("n_fft", ctypes.c_int), ("bands", ctypes.c_int),
                ("frames", ctypes.c_int), ("edges", ctypes.POINTER(ctypes.c_int)),
                ("tab", ctypes.POINTER(_FFTTab)),
                ("a", ctypes.POINTER(ctypes.c_float)), ("b", ctypes.POINTER(ctypes.c_float)),
                ("ring", ctypes.POINTER(ctypes.c_int16)), ("t", ctypes.c_int), ("fill", ctypes.c_int),
                ("frame", ctypes.c_int)]


WORK = 2 * 1024 + 64
# streaming MiniRocket state besides the ring and the counts: sai_minirocket_stream_t (19 words on a 32-bit MCU:
# 6 ints, 9 pointers, k, sorted, ring_channels, ring_src = 76 bytes, checked against sizeof by the tests) and the
# int8 output quantiser of the generated example (measured in its .bss)
MR_STREAM_STATE_BYTES = 76 + 8
KERNEL_TYPES = ("rocket", "minirocket")


def feature_affine(fe: dict) -> tuple[np.ndarray, np.ndarray] | None:
    """ROCKET / MiniRocket per-feature standardisation (value * a + b, float32), from the scaler the engine's head
    was fitted with (frozen in the model's frontend.json)."""
    st = fe.get("standardize") or (fe.get("params") or {}).get("standardize")
    if not st:
        return None
    sc = np.asarray(st["scale"], np.float64)
    sc = np.where(sc > 1e-12, sc, 1.0)
    return (1.0 / sc).astype(np.float32), (-np.asarray(st["mean"], np.float64) / sc).astype(np.float32)


def minirocket_tables(fe: dict) -> tuple[list, list, list]:
    """MiniRocket's fitted tables as flat C tables: (unit rows (dilation, pad, taps, n_ch, ch_off, b_off, n_bias),
    biases, channels)."""
    rows, bs, ch = [], [], []
    for u in fe["params"]["units"]:
        rows.append((int(u["dilation"]), int(u["pad"]), tuple(int(t) for t in u["taps"]), len(u["channels"]),
                     len(ch), len(bs), len(u["biases"])))
        bs += [float(v) for v in u["biases"]]
        ch += [int(c) for c in u["channels"]]
    if len(bs) > 65535 or len(ch) > 65535:
        raise ValueError("MiniRocket tables too large for 16-bit offsets: use fewer features")
    return rows, bs, ch


def frontend_kind(fe: dict) -> str:
    """What a front end's time per counted operation depends on: its code path (type, integer or float kernels,
    streaming or batch spectrogram)."""
    if fe["type"] == "minirocket" and is_stream_minirocket(fe):
        return "minirocket_stream"
    if fe["type"] == "minirocket" and is_int_minirocket(fe):
        return "minirocket_int"
    if fe["type"] == "logband_stft" and int16_input(fe):
        return "logband_stft_stream"
    return fe["type"]


def is_int_minirocket(fe: dict) -> bool:
    return fe.get("type") == "minirocket" and (fe.get("params") or {}).get("arith") == "int"


def is_stream_minirocket(fe: dict) -> bool:
    """Integer MiniRocket on int16 samples streams on the MCU (sai_minirocket_stream_push): only the receptive
    field is held, not the window."""
    return is_int_minirocket(fe) and int16_input(fe)


def stride(fe: dict) -> int:
    """Integer MiniRocket counts every stride-th kernel output position (1, 2 or 4)."""
    return int((fe.get("params") or {}).get("stride", 1))


def ring_channels(fe: dict) -> list:
    """The input channels a streaming MiniRocket keeps in its ring (the ones its units read, sorted): on
    many-channel data the ring holds these rows only (channel remap, round 17)."""
    return sorted({int(c) for u in fe["params"]["units"] for c in u["channels"]})


def ring_chans(fe: dict) -> list:
    """The units' channel table as ring rows (what the streaming C front end reads with a channel remap)."""
    row = {c: r for r, c in enumerate(ring_channels(fe))}
    return [row[c] for c in minirocket_tables(fe)[2]]


def ring_len(fe: dict) -> int:
    """Samples per channel a streaming MiniRocket keeps: 8 * (largest dilation) + 1."""
    return 8 * max(int(u["dilation"]) for u in fe["params"]["units"]) + 1


def q15_affine(fe: dict, channels: int) -> tuple[np.ndarray, np.ndarray]:
    """Integer MiniRocket's per-channel normalisation of int16 counts in Q15: v = (x * qa + qb) >> 15, i.e.
    round(normalised value * q) with the training normalisation and the int16 input scale folded in."""
    a, b = input_affine(fe, channels)
    q = float(fe["params"]["q"])
    if not (np.isfinite(q) and q > 0):
        raise ValueError(f"integer MiniRocket: the input quantiser q must be a positive finite number, got {q!r}")
    qa = np.round(a.astype(np.float64) * q * 32768).astype(np.int64)
    qb = np.round(b.astype(np.float64) * q * 32768 + 16384).astype(np.int64)
    if np.abs(qa).max() >= 2 ** 31 or np.abs(qb).max() >= 2 ** 31:
        raise ValueError("integer MiniRocket: the input scale does not fit Q15 multipliers")
    return qa.astype(np.int32), qb.astype(np.int32)


def int16_input(fe: dict) -> bool:
    return fe.get("input") == "int16"


def input_affine(fe: dict, channels: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel (a, b) with model value = input * a + b: the int16 scale and, for the kernel front ends, the
    normalisation the engine trained on (the spectrogram's normalisation follows the features instead)."""
    sc = float(fe.get("input_scale") or 1.0) if int16_input(fe) else 1.0
    if not (np.isfinite(sc) and sc > 0):
        raise ValueError(f"input_scale must be a positive finite number (sensor units per count), got {sc!r}")
    a, b = np.full(channels, sc, np.float32), np.zeros(channels, np.float32)
    nm = fe.get("norm")
    if nm and fe["type"] in KERNEL_TYPES:
        sd = np.asarray(nm["std"], np.float64)
        mu = np.asarray(nm["mean"], np.float64)
        if not (np.all(np.isfinite(sd)) and np.all(np.isfinite(mu))):
            raise ValueError("front-end normalisation has NaN or infinite mean / std (re-fit it on finite data)")
        if np.any(sd <= 0):
            raise ValueError(f"front-end normalisation std must be > 0 for every channel, got {sd.tolist()}")
        a = (sc / sd).astype(np.float32)
        b = (-mu / sd).astype(np.float32)
        if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
            raise ValueError("front-end normalisation overflows float32 (std too small for the input scale)")
    return a, b


def quantize_input(fe: dict, raw: np.ndarray) -> np.ndarray:
    """Raw windows in sensor units -> the int16 counts the MCU would read (round, saturate). Rounds half away from
    zero like the generated C (sai_app_quantize_f: q >= 0 ? q + 0.5 : q - 0.5), not numpy's half-to-even; NaN -> 0."""
    v = np.asarray(raw, np.float64) / float(fe["input_scale"])
    r = np.where(v >= 0, np.floor(v + 0.5), np.ceil(v - 0.5))
    return np.clip(np.nan_to_num(r, nan=0.0), -32768, 32767).astype(np.int16)


def choose_input_scale(raw: np.ndarray, headroom: float = 1.25) -> float:
    """Units per int16 count when the firmware's ADC scale is not given: the data's peak with 25 % headroom."""
    m = float(np.max(np.abs(raw))) if np.size(raw) else 0.0
    return (m * headroom / 32767.0) if m > 0 else 1.0


def rocket_tables(fe: dict) -> tuple[list, list, list]:
    """The ROCKET kernels of a front end (generated by the AutoML engine from the frozen seed) as flat tables:
    (kernel rows (len, n_ch, dilation, pad, w_off, ch_off, bias), weights, channels)."""
    from .automl_bridge import engine
    engine()
    from sai_automl.adapters.rocket import _kernels
    rows, w, ch = [], [], []
    ks = _kernels(int(fe["kernels"]), int(fe["channels"]), int(fe["raw_length"]), int(fe["seed"]))
    if isinstance(fe.get("keep"), list):          # pruned: only the kernels the head reads, in the head's order
        ks = [ks[i] for i in fe["keep"]]
    elif float(fe.get("keep_fraction") or 1.0) < 1:   # before training: the size of a pruned front end
        ks = ks[:max(1, int(round(float(fe["keep_fraction"]) * len(ks))))]
    for wk, b, A, pad, chs in ks:
        rows.append((len(wk), len(chs), int(A), int(pad), len(w), len(ch), float(b)))
        w += [float(v) for v in wk]
        ch += [int(c) for c in chs]
    if len(w) > 65535 or len(ch) > 65535:
        raise ValueError("ROCKET tables too large for 16-bit offsets: use fewer kernels")
    return rows, w, ch


def lib():
    """Build (once per source digest) and load the shared library."""
    global _lib
    with _lock:
        if _lib is None:
            c, h = (SRC / "sai_features.c").read_bytes(), (SRC / "sai_features.h").read_bytes()
            tag = hashlib.sha256(c + h).hexdigest()[:12]
            so = config.DATA_DIR / f"libsai_features_{tag}.so"
            if not so.exists():          # unique per process / thread: concurrent builds never share a file
                tmp = so.with_name(f"{so.stem}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp.so")
                proc = _build([config.HOST_CC, "-O2", "-std=c11", "-fPIC", "-shared", "-ffp-contract=off",
                               "-I", str(SRC), str(SRC / "sai_features.c"), "-o", str(tmp), "-lm"],
                              "feature front end build")
                if proc.returncode:
                    tmp.unlink(missing_ok=True)
                    raise RuntimeError(sai_engine.scrub("feature front end build failed: " + proc.stderr[-800:]))
                os.replace(tmp, so)       # atomic: a reader sees no library or the whole one
            L = ctypes.CDLL(str(so))
            fp = ctypes.POINTER(ctypes.c_float)
            L.sai_band_energy.argtypes = [fp, ctypes.c_int, ctypes.c_int, ctypes.c_int, fp, fp]
            L.sai_mfcc.argtypes = [fp, ctypes.c_int, ctypes.POINTER(_Cfg), fp, fp]
            L.sai_mfcc_frames.argtypes = [ctypes.POINTER(_Cfg), ctypes.c_int]
            L.sai_logband_frames.argtypes = [ctypes.c_int, ctypes.c_int]
            L.sai_rocket.argtypes = [fp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(_RocketKernel), fp,
                                     ctypes.POINTER(ctypes.c_uint8), fp, fp, fp, fp]
            L.sai_logband_stft.argtypes = [fp, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                           ctypes.POINTER(ctypes.c_int), ctypes.POINTER(_FFTTab), fp, fp]
            i16, u8, i8 = ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int8)
            q8 = ctypes.POINTER(_Q8)
            L.sai_rocket_i16.argtypes = [i16, fp, fp, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                         ctypes.POINTER(_RocketKernel), fp, u8, fp, fp, fp, fp, i8, q8]
            L.sai_minirocket.argtypes = [fp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(_MiniUnit), fp,
                                         u8, fp, fp, fp, fp]
            L.sai_minirocket_i16.argtypes = [i16, fp, fp, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                             ctypes.POINTER(_MiniUnit), fp, u8, fp, fp, fp, fp, i8, q8]
            i32 = ctypes.POINTER(ctypes.c_int32)
            L.sai_minirocket_q15.argtypes = [i16, i32, i32, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                             ctypes.POINTER(_MiniUnit), i32, u8, fp, fp, ctypes.c_void_p, fp, i8,
                                             q8]
            L.sai_logband_stream_init.argtypes = [ctypes.POINTER(_Stream), ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                                  ctypes.c_int, ctypes.POINTER(ctypes.c_int),
                                                  ctypes.POINTER(_FFTTab), fp, fp, i16]
            L.sai_logband_stream_push.argtypes = [ctypes.POINTER(_Stream), i16, fp, fp, i8, q8]
            L.sai_minirocket_stream_init.argtypes = [ctypes.POINTER(_MRStream), ctypes.c_int, ctypes.c_int,
                                                     ctypes.c_int, ctypes.c_int, ctypes.POINTER(_MiniUnit), i32, u8, i32, i32, fp,
                                                     fp, i16, ctypes.c_int, ctypes.POINTER(ctypes.c_uint16)]
            L.sai_minirocket_stream_init_remap.argtypes = [ctypes.POINTER(_MRStream), ctypes.c_int, ctypes.c_int,
                                                           ctypes.c_int, ctypes.c_int, ctypes.POINTER(_MiniUnit), i32,
                                                           u8, i32, i32, fp, fp, i16, ctypes.c_int,
                                                           ctypes.POINTER(ctypes.c_uint16), u8, ctypes.c_int]
            L.sai_minirocket_stream_push.argtypes = [ctypes.POINTER(_MRStream), i16, fp, i8, q8]
            _lib = L
    return _lib


def _p(a):
    return a.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _cfg(fe: dict) -> _Cfg:
    return _Cfg(int(fe["sample_rate"]), int(fe["frame"]), int(fe["stride"]), int(fe["n_fft"]), int(fe["n_mels"]),
                int(fe["n_coef"]), float(fe.get("f_lo", 20.0)), float(fe.get("f_hi", fe["sample_rate"] / 2)))


def band_edges(nb: int, bands: int) -> list:
    """Log-spaced band edges over nb bins: the engine's rule (sai_automl.preprocess.band_edges), shipped to the
    device as a table so host and MCU use the same integers."""
    B = min(int(bands), nb)
    e = (np.round(np.geomspace(1, nb + 1, B + 1)).astype(int) - 1).tolist()
    e[0] = 0
    for i in range(1, B + 1):
        e[i] = max(e[i], e[i - 1] + 1)
    for i in range(B, 0, -1):
        e[i] = min(e[i], nb - (B - i))
    e[-1] = nb
    return e


def work_floats(fe: dict) -> int:
    if fe["type"] == "logband_stft":
        return 2 * int(fe["n_fft"])
    if fe["type"] == "rocket":
        return int(fe["raw_length"])
    if fe["type"] == "minirocket":
        if is_int_minirocket(fe):     # int32 sum, nine-tap sum, kernel output + int16 normalised channels
            T, C = int(fe["raw_length"]), int(fe.get("channels") or 1)
            return (12 * T + 2 * C * T + 3) // 4
        return 3 * int(fe["raw_length"])   # channel sum, nine-tap sum, kernel output
    return WORK


_CODE: dict = {}


# the C API each kind of front end calls (backend/firmware.py's generated example)
KIND_FUNCTIONS = {
    "minirocket_stream": ("sai_minirocket_stream_init_remap", "sai_minirocket_stream_push"),
    "minirocket_int": ("sai_minirocket_q15",),
    "minirocket": ("sai_minirocket",), "minirocket_i16": ("sai_minirocket_i16",),
    "rocket": ("sai_rocket",), "rocket_i16": ("sai_rocket_i16",),
    "logband_stft_stream": ("sai_logband_stream_init", "sai_logband_stream_push"),
    "logband_stft": ("sai_logband_stft",), "band_energy": ("sai_band_energy",), "mfcc": ("sai_mfcc",),
}


def code_functions(fe: dict) -> tuple:
    kind = frontend_kind(fe)
    if kind in ("rocket", "minirocket") and int16_input(fe):
        kind += "_i16"
    return KIND_FUNCTIONS.get(kind, ())


def _tool(cmd: list, timeout: float) -> subprocess.CompletedProcess:
    """An MCU toolchain call for code_bytes, bounded; a tool that is missing, hangs (killed) or floods its output
    counts as failed (exit 1), so the size is unknown. A job cancel propagates."""
    try:
        return sai_engine.run_bounded([str(c) for c in cmd], timeout, what=Path(str(cmd[0])).name,
                                      max_stdout=8 << 20)
    except sai_engine.SaiFailure:
        return subprocess.CompletedProcess(cmd, 1, "", "")


def code_bytes(functions: tuple = ()) -> tuple[int | None, str]:
    """Flash of the front-end code a firmware links for these C functions: sai_features.c with a stub that keeps
    only them, linked for the MD6605 (riscv gcc -O2, as the harness builds it, --gc-sections; libgcc / libm helpers
    they pull in included). Without functions: the whole library (an upper bound). None when no cross compiler."""
    key = tuple(functions)
    if key in _CODE:
        return _CODE[key]
    gcc = config.SAI_MD6605_GCC
    out = (None, "no MCU compiler configured")
    if gcc:
        import shutil
        import tempfile
        size = gcc[:-3] + "size" if gcc.endswith("gcc") else shutil.which("size")
        nm = gcc[:-3] + "nm" if gcc.endswith("gcc") else shutil.which("nm")
        with tempfile.TemporaryDirectory() as d:
            if key:
                stub = Path(d) / "keep.c"
                stub.write_text('#include "sai_features.h"\ntypedef void (*sai_fn)(void);\n'
                                "volatile sai_fn sai_keep[] = {" + ", ".join(f"(sai_fn){f}" for f in key) + "};\n"
                                "int main(void) { return sai_keep[0] != 0; }\n")
                elf = Path(d) / "k.elf"
                p = _tool([gcc, "-O2", "-std=c11", "-march=rv32imafc_zicsr", "-mabi=ilp32", "-ffunction-sections",
                           "-fdata-sections", "-I", str(SRC), str(stub), str(SRC / "sai_features.c"),
                           "-nostartfiles", "-Wl,-e,main", "-Wl,--gc-sections", "--specs=nano.specs",
                           "--specs=nosys.specs", "-lm", "-lgcc", "-o", str(elf)], BUILD_TIMEOUT)
                if p.returncode == 0 and size and nm:
                    r = _tool([size, "-A", str(elf)], 60)
                    sec = {ln.split()[0]: int(ln.split()[1]) for ln in r.stdout.splitlines()[2:]
                           if len(ln.split()) >= 2 and ln.split()[1].isdigit()}
                    m = _tool([nm, "-S", str(elf)], 60).stdout
                    stub_b = sum(int(ln.split()[1], 16) for ln in m.splitlines()
                                 if len(ln.split()) == 4 and ln.split()[3] in ("main", "sai_keep"))
                    total = sum(v for k, v in sec.items() if k in (".text", ".rodata", ".srodata", ".data", ".sdata"))
                    out = (total - stub_b, "riscv gcc -O2, linked with --gc-sections: " + ", ".join(key))
                _CODE[key] = out
                return out
            o = Path(d) / "f.o"
            p = _tool([gcc, "-Os", "-std=c11", "-march=rv32imfc", "-mabi=ilp32f", "-I", str(SRC), "-c",
                       str(SRC / "sai_features.c"), "-o", str(o)], BUILD_TIMEOUT)
            if p.returncode == 0 and size:
                r = _tool([size, str(o)], 60)
                try:
                    out = (int(r.stdout.splitlines()[1].split()[0]), "riscv gcc -Os text (whole sai_features.c)")
                except (IndexError, ValueError):
                    pass
    _CODE[key] = out
    return out


def resources(fe: dict, channels: int) -> dict:
    """What a front end costs on the MCU besides the model: RAM (raw input, work buffer, float feature buffer and the
    model's int8 input buffer), flash (generated tables + library code) and operations per inference (for a latency
    estimate). With int16 input the raw samples take 2 bytes, features are quantized straight into the int8 model
    input (no float feature buffer), and the spectrogram streams: n_fft samples per channel instead of the window."""
    import math
    C, T = int(channels), int(fe["raw_length"])
    if fe["type"] == "minirocket" and not fe.get("params"):
        # before training (search pre-screen): the structure of the configuration (pruning, dilation cap,
        # integer arithmetic) with unknown biases, so RAM, flash and operations follow it
        from .automl_bridge import engine
        engine()
        from sai_automl.adapters.rocket import minirocket_fit, prune_minirocket
        mc = int(fe.get("max_channels") or 0)            # the units read at most mc channels (round 17)
        p_ = minirocket_fit(np.zeros((1, min(C, mc) if mc > 0 else C, T)), int(fe.get("n_features") or 840),
                            int(fe.get("seed", 0)), fe.get("arith") or "float", "unit", int(fe.get("max_dilation") or 0),
                            int(fe.get("stride") or 1) if (fe.get("arith") == "int") else 1)
        kf = float(fe.get("keep_fraction") or 1.0)
        if kf < 1:                            # a pruned front end keeps features spread over the units
            n = p_["n_features"]
            p_ = prune_minirocket(p_, np.unique(np.linspace(0, n - 1, max(8, int(round(kf * n)))).astype(int)))
        fe = {**fe, "params": p_}
    shape = output_shape({**fe, "channels": C}, C)
    n_feat = int(np.prod(shape))
    i16 = int16_input(fe)
    feat = 0 if i16 else 4 * n_feat
    held = int(fe["n_fft"]) if (i16 and fe["type"] == "logband_stft") else T
    raw = (2 if i16 else 4) * C * held
    work = 4 * work_floats(fe)
    if fe.get("params") and is_stream_minirocket(fe):    # ring of the receptive field + one count per feature
        raw = 2 * len(ring_channels(fe)) * ring_len(fe)      # only the channels the units read (channel remap)
        work = 2 * n_feat + MR_STREAM_STATE_BYTES
    table = 8 * C if (i16 or (fe.get("norm") and fe["type"] in KERNEL_TYPES)) else 0      # per-channel affine
    ops = 0
    if fe["type"] == "logband_stft":
        nf = int(fe["n_fft"])
        frames = shape[2]
        # band edges (ints) + the FFT tables config_header emits: Hann window (n_fft floats), cos and sin twiddles
        # (n_fft / 2 floats each) = 8 * n_fft bytes, and the sai_fft_tables_t pointing at them (3 pointers)
        table += 4 * (shape[1] + 1) + 8 * nf + 12
        ops = C * frames * (5 * nf * int(math.log2(nf)) + 4 * nf)
    elif fe["type"] == "rocket":
        rows, w, ch = rocket_tables({**fe, "channels": C})
        table += 16 * len(rows) + 4 * len(w) + len(ch) + 8 * 2 * len(rows)      # + the per-feature scaler
        ops = sum(r[1] * T + r[0] * (T + 2 * r[3] - (r[0] - 1) * r[2]) for r in rows)
    elif fe["type"] == "minirocket":
        rows, bs, ch = minirocket_tables(fe)
        table += 14 * len(rows) + 12 * len(bs) + len(ch)          # + the per-feature scaler (always shipped)
        if is_stream_minirocket(fe):           # the streaming C front end: its fitted instruction count (RV32)
            from .automl_bridge import engine
            engine()
            from sai_automl.adapters.rocket import stream_cost
            ops = stream_cost(fe["params"], T, len(ring_channels(fe)))
            table += len(ring_channels(fe))     # the ring's channel remap (sai_frontend_ring_src)
        else:
            ops = sum(r[3] * T + max(0, T + 2 * r[1] - 8 * r[0]) * (11 + r[6]) for r in rows)
    elif fe["type"] == "band_energy":
        nf = int(fe["n_fft"])
        ops = C * (5 * nf * int(math.log2(nf)) + 2 * nf)
    else:
        nf, fr = int(fe["n_fft"]), shape[1]
        ops = fr * (5 * nf * int(math.log2(nf)) + int(fe["n_mels"]) * nf // 2 + int(fe["n_mels"]) * int(fe["n_coef"]))
    code, how = code_bytes(code_functions(fe))
    return {"type": fe["type"], "kind": frontend_kind(fe), "input": "int16" if i16 else "float32", "raw_bytes": raw,
            "work_bytes": work,
            "feature_bytes": feat, "input_bytes": n_feat, "ram_bytes": raw + work + feat + n_feat,
            "table_bytes": table, "code_bytes": code, "flash_bytes": table + (code or 0), "ops": int(ops),
            "streaming": bool(i16 and fe["type"] == "logband_stft") or bool(fe.get("params") and
                                                                           is_stream_minirocket(fe)),
            "evidence": {"ram_bytes": "static (buffers of the generated example)", "code_bytes": how,
                         "ops": "operation count (estimate)"}}


def output_shape(fe: dict, channels: int) -> tuple[int, int, int]:
    if fe["type"] == "rocket":
        if isinstance(fe.get("keep"), list):
            return 1, 1, 2 * len(fe["keep"])
        kf = float(fe.get("keep_fraction") or 1.0)
        k = int(fe["kernels"])
        return 1, 1, 2 * (k if kf >= 1 else max(1, int(round(kf * k))))
    if fe["type"] == "minirocket":
        return 1, 1, int(fe["params"]["n_features"]) if fe.get("params") else 84 * max(1, int(fe.get("n_features") or 840) // 84)
    if fe["type"] == "logband_stft":
        nb = int(fe["n_fft"]) // 2 + 1
        return channels, len(band_edges(nb, int(fe["bands"]))) - 1, lib().sai_logband_frames(int(fe["raw_length"]),
                                                                                          int(fe["n_fft"]))
    if fe["type"] == "band_energy":
        return channels, 1, int(fe["bands"])
    if fe["type"] == "mfcc":
        frames = lib().sai_mfcc_frames(ctypes.byref(_cfg(fe)), int(fe["raw_length"]))
        return 1, frames, int(fe["n_coef"])
    raise ValueError(f"unknown front end {fe['type']}")


def apply(fe: dict, raw: np.ndarray) -> np.ndarray:
    """raw [N, C, T] (or [N, C, 1, T]) float -> features [N, C, H, W] float32, via the C front end."""
    L = lib()
    raw = raw.reshape(raw.shape[0], raw.shape[1], -1)
    n, ch, t = raw.shape
    a, b = input_affine(fe, ch)
    if fe["type"] in KERNEL_TYPES:
        return _apply_kernels(L, fe, raw, a, b)
    if int16_input(fe):                       # the MCU's value: float(count) * a + b, in float32 like the C
        raw = quantize_input(fe, raw).astype(np.float32) * a[None, :, None] + b[None, :, None]
    raw = np.ascontiguousarray(raw, dtype=np.float32)
    work = np.zeros(WORK, np.float32)
    if fe["type"] == "band_energy":
        out = np.zeros((n, ch, 1, int(fe["bands"])), np.float32)
        row = np.zeros(int(fe["bands"]), np.float32)
        for i in range(n):
            for c in range(ch):
                x = np.ascontiguousarray(raw[i, c])
                if L.sai_band_energy(_p(x), t, int(fe["n_fft"]), int(fe["bands"]), _p(work), _p(row)):
                    raise ValueError("band_energy: bad arguments (n_fft power of two >= window, bands <= n_fft/2)")
                out[i, c, 0] = row
        return out
    if fe["type"] == "logband_stft":
        nfft = int(fe["n_fft"])
        edges = band_edges(nfft // 2 + 1, int(fe["bands"]))
        B, frames = len(edges) - 1, L.sai_logband_frames(t, nfft)
        ed = (ctypes.c_int * len(edges))(*edges)
        out = np.zeros((n, ch, B, frames), np.float32)
        buf = np.zeros(B * frames, np.float32)
        tab = _tab(nfft)
        for i in range(n):
            for c in range(ch):
                x = np.ascontiguousarray(raw[i, c])
                if L.sai_logband_stft(_p(x), t, nfft, B, ed, ctypes.byref(tab), _p(work), _p(buf)):
                    raise ValueError("logband_stft: bad arguments (n_fft power of two <= 1024, window >= n_fft)")
                out[i, c] = buf.reshape(B, frames)
        return out
    if fe["type"] == "mfcc":
        cfg = _cfg(fe)
        frames = L.sai_mfcc_frames(ctypes.byref(cfg), t)
        out = np.zeros((n, 1, frames, int(fe["n_coef"])), np.float32)
        buf = np.zeros(frames * int(fe["n_coef"]), np.float32)
        for i in range(n):
            x = np.ascontiguousarray(raw[i, 0])
            if L.sai_mfcc(_p(x), t, ctypes.byref(cfg), _p(work), _p(buf)):
                raise ValueError("mfcc: bad arguments")
            out[i, 0] = buf.reshape(frames, -1)
        return out
    raise ValueError(f"unknown front end {fe['type']}")


def _apply_kernels(L, fe: dict, raw: np.ndarray, a: np.ndarray, b: np.ndarray, q8: tuple | None = None) -> np.ndarray:
    """ROCKET / MiniRocket through the C: int16 input -> the _i16 entry point (affine inside the C); float input ->
    normalised in float32 first (what the generated firmware does), then the float entry point. q8=(a, b) returns
    the int8 model input instead (the firmware path that skips the float feature buffer)."""
    n, ch, t = raw.shape
    i16 = int16_input(fe)
    if fe["type"] == "rocket":
        rows, tw, chs = rocket_tables({**fe, "channels": ch})
        units = (_RocketKernel * len(rows))(*[_RocketKernel(*r) for r in rows])
        nf, nw = 2 * len(rows), t
    else:
        rows, tw, chs = minirocket_tables(fe)
        units = (_MiniUnit * len(rows))(*[_MiniUnit(r[0], r[1], (ctypes.c_uint8 * 3)(*r[2]), *r[3:]) for r in rows])
        nf, nw = sum(r[6] for r in rows), 3 * t          # channel sum, nine-tap sum, kernel output
    wt = np.asarray(tw, np.float32)
    ct = (ctypes.c_uint8 * len(chs))(*chs)
    wk = np.zeros(nw, np.float32)
    out = np.zeros((n, 1, 1, nf), np.int8 if q8 else np.float32)
    if i16:
        xs = quantize_input(fe, raw)
    else:
        xs = np.asarray(raw, np.float32)
        if fe.get("norm"):
            xs = xs * a[None, :, None] + b[None, :, None]
    if is_int_minirocket(fe):
        if not i16:
            raise ValueError("integer MiniRocket reads int16 samples (input: int16)")
        qa, qb = q15_affine(fe, ch)
        th = np.asarray(tw, np.int64)
        if np.abs(th).max(initial=0) >= 2 ** 31:
            raise ValueError("integer MiniRocket thresholds out of int32 range")
        th = th.astype(np.int32)
        wk = np.zeros(work_floats({**fe, "channels": ch}), np.float32)
        q_ = _Q8(*q8) if q8 else None
        fa = feature_affine(fe)
        i32p = lambda v: v.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))  # noqa: E731
        for i in range(n):
            x = np.ascontiguousarray(xs[i])
            buf = np.zeros(nf, np.int8 if q8 else np.float32)
            st = L.sai_minirocket_q15(x.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), i32p(qa), i32p(qb), ch, t,
                                      stride(fe), len(rows), units, i32p(th), ct, *((_p(fa[0]), _p(fa[1])) if fa else (None, None)),
                                      wk.ctypes.data_as(ctypes.c_void_p), None if q8 else _p(buf),
                                      buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)) if q8 else None,
                                      ctypes.byref(q_) if q8 else None)
            if st:
                raise ValueError("minirocket (integer): bad arguments")
            out[i, 0, 0] = buf
        return out
    fn = {("rocket", True): L.sai_rocket_i16, ("rocket", False): L.sai_rocket,
          ("minirocket", True): L.sai_minirocket_i16, ("minirocket", False): L.sai_minirocket}[(fe["type"], i16)]
    q = _Q8(*q8) if q8 else None
    fa = feature_affine(fe)
    extra = (_p(fa[0]), _p(fa[1])) if fa else (None, None)
    for i in range(n):
        x = np.ascontiguousarray(xs[i])
        buf = np.zeros(nf, np.int8 if q8 else np.float32)
        if i16:
            st = fn(x.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), _p(a), _p(b), ch, t, len(rows), units, _p(wt),
                    ct, *extra, _p(wk), None if q8 else _p(buf),
                    buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)) if q8 else None,
                    ctypes.byref(q) if q8 else None)
        else:
            if q8:
                raise ValueError("int8 output needs int16 input")
            st = fn(_p(x), ch, t, len(rows), units, _p(wt), ct, *extra, _p(wk), _p(buf))
        if st:
            raise ValueError(f"{fe['type']}: bad arguments")
        out[i, 0, 0] = buf
    return out


def stream_minirocket(fe: dict, raw: np.ndarray, remap: bool | None = None) -> np.ndarray:
    """The firmware's streaming integer MiniRocket, sample by sample (sai_minirocket_stream_push): to check it
    against the batch front end the head is trained on. remap: keep only the channels the units read in the ring
    (default: when that is fewer than all, as the generated firmware does); False: every channel."""
    L = lib()
    raw = raw.reshape(raw.shape[0], raw.shape[1], -1)
    n, C, t = raw.shape
    rows, bs, chs = minirocket_tables(fe)
    units = (_MiniUnit * len(rows))(*[_MiniUnit(r[0], r[1], (ctypes.c_uint8 * 3)(*r[2]), *r[3:]) for r in rows])
    th = np.asarray(bs, np.int64).astype(np.int32)
    ct = (ctypes.c_uint8 * len(chs))(*chs)
    qa, qb = q15_affine(fe, C)
    fa = feature_affine(fe)
    nf = sum(r[6] for r in rows)
    rl = ring_len(fe)
    src = ring_channels(fe)                   # the ring keeps only the channels the units read (channel remap)
    if remap is None:
        remap = len(src) < C
    if remap:
        ct = (ctypes.c_uint8 * len(chs))(*ring_chans(fe))
        rsrc = (ctypes.c_uint8 * len(src))(*src)
    rows_ring = len(src) if remap else C
    ring = np.zeros(rows_ring * rl, np.int16)
    counts = np.zeros(nf, np.uint16)
    i32p = lambda v: v.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))  # noqa: E731
    st = _MRStream()
    if L.sai_minirocket_stream_init_remap(ctypes.byref(st), C, t, stride(fe), len(rows), units, i32p(th), ct, i32p(qa),
                                          i32p(qb), *((_p(fa[0]), _p(fa[1])) if fa else (None, None)),
                                          ring.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)), rl,
                                          counts.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
                                          rsrc if remap else None, rows_ring):
        raise ValueError("minirocket stream: bad arguments")
    xs = quantize_input(fe, raw)
    out = np.zeros((n, 1, 1, nf), np.float32)
    for i in range(n):
        buf = np.zeros(nf, np.float32)
        for k in range(t):
            smp = np.ascontiguousarray(xs[i, :, k])
            r = L.sai_minirocket_stream_push(ctypes.byref(st), smp.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                                             _p(buf), None, None)
            if r < 0 or (r == 1) != (k == t - 1):
                raise ValueError("minirocket stream: unexpected state")
        out[i, 0, 0] = buf
    return out


def stream_logband(fe: dict, raw: np.ndarray, q8: list | None = None) -> np.ndarray:
    """The firmware's streaming spectrogram, sample by sample through sai_logband_stream_push (int16 input): used to
    check it against the batch front end the model was trained with. q8: per-channel (a, b) -> int8 output."""
    L = lib()
    raw = raw.reshape(raw.shape[0], raw.shape[1], -1)
    n, C, t = raw.shape
    nfft = int(fe["n_fft"])
    edges = band_edges(nfft // 2 + 1, int(fe["bands"]))
    B, F = len(edges) - 1, L.sai_logband_frames(t, nfft)
    ed = (ctypes.c_int * len(edges))(*edges)
    a, b = input_affine(fe, C)
    ring = np.zeros(C * nfft, np.int16)
    st = _Stream()
    tab = _tab(nfft)
    if L.sai_logband_stream_init(ctypes.byref(st), C, t, nfft, B, ed, ctypes.byref(tab), _p(a), _p(b),
                                 ring.ctypes.data_as(ctypes.POINTER(ctypes.c_int16))):
        raise ValueError("logband stream: bad arguments")
    xs = quantize_input(fe, raw)
    work = np.zeros(2 * nfft, np.float32)
    out = np.zeros((n, C, B, F), np.int8 if q8 else np.float32)
    qs = (_Q8 * C)(*[_Q8(*v) for v in q8]) if q8 else None
    for i in range(n):
        buf = np.zeros(C * B * F, np.int8 if q8 else np.float32)
        for k in range(t):
            smp = np.ascontiguousarray(xs[i, :, k])
            r = L.sai_logband_stream_push(ctypes.byref(st), smp.ctypes.data_as(ctypes.POINTER(ctypes.c_int16)),
                                          _p(work), None if q8 else _p(buf),
                                          buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int8)) if q8 else None, qs)
            if r < 0 or (r == 1) != (k == t - 1):
                raise ValueError("logband stream: unexpected state")
        out[i] = buf.reshape(C, B, F)
    return out


def config_header(fe: dict) -> str:
    """C header with the exact front-end parameters the model was trained with."""
    lines = ["/* Generated by SAI Platform: feature front end the model was trained with. */",
             "#ifndef SAI_FRONTEND_CONFIG_H", "#define SAI_FRONTEND_CONFIG_H", '#include "sai_features.h"', "",
             f'#define SAI_FRONTEND_TYPE "{fe["type"]}"', f"#define SAI_FRONTEND_RAW_LENGTH {int(fe['raw_length'])}"]
    C = int(fe.get("channels") or 1)
    if int16_input(fe) or (fe.get("norm") and fe["type"] in KERNEL_TYPES):
        a, b = input_affine(fe, C)
        lines += [*(["#define SAI_FRONTEND_INPUT_INT16 1",
                     f"#define SAI_FRONTEND_INPUT_SCALE {float(fe['input_scale'])!r}f /* sensor units per count */"]
                    if int16_input(fe) else []),
                  "/* model value = input * a[c] + b[c] (int16 scale and the normalisation the model trained on) */",
                  "static const float sai_frontend_in_a[] = {" + ", ".join(f"{float(v)!r}f" for v in a) + "};",
                  "static const float sai_frontend_in_b[] = {" + ", ".join(f"{float(v)!r}f" for v in b) + "};"]
    if fe["type"] == "minirocket":
        rows, bs, ch = minirocket_tables(fe)
        if is_int_minirocket(fe):
            qa, qb = q15_affine(fe, C)
            if is_stream_minirocket(fe):
                src = ring_channels(fe)
                lines += [f"#define SAI_FRONTEND_RING_LEN {ring_len(fe)} /* streaming: samples per channel kept */",
                          f"#define SAI_FRONTEND_RING_CHANNELS {len(src)} /* streaming: channels the units read */",
                          "/* channel remap: ring row r keeps input channel sai_frontend_ring_src[r]; the units' "
                          "channels as ring rows */",
                          "static const uint8_t sai_frontend_ring_src[] = {" + ", ".join(map(str, src)) + "};",
                          "static const uint8_t sai_frontend_ring_chans[] = {"
                          + ", ".join(map(str, ring_chans(fe))) + "};"]
            lines += [f"#define SAI_FRONTEND_STRIDE {stride(fe)} /* every stride-th kernel output position */"]
            lines += ["#define SAI_FRONTEND_MINIROCKET_INT 1 /* integer kernels: int32 thresholds, Q15 inputs */",
                      "static const int32_t sai_frontend_qa[] = {" + ", ".join(map(str, qa.tolist())) + "};",
                      "static const int32_t sai_frontend_qb[] = {" + ", ".join(map(str, qb.tolist())) + "};",
                      "static const int32_t sai_frontend_thresholds[] = {" + ", ".join(str(int(v)) for v in bs) + "};"]
        lines += [f"#define SAI_FRONTEND_WORK_FLOATS {work_floats({**fe, 'channels': C})}",
                  f"#define SAI_FRONTEND_CHANNELS {C}", f"#define SAI_FRONTEND_UNITS {len(rows)}",
                  f"#define SAI_FRONTEND_FEATURES {len(bs)}",
                  "static const sai_minirocket_unit_t sai_frontend_units[] = {",
                  *[f"    {{{r[0]}, {r[1]}, {{{r[2][0]}, {r[2][1]}, {r[2][2]}}}, {r[3]}, {r[4]}, {r[5]}, {r[6]}}},"
                    for r in rows], "};",
                  *([] if is_int_minirocket(fe) else
                    ["static const float sai_frontend_biases[] = {" + ", ".join(f"{v!r}f" for v in bs) + "};"]),
                  "static const uint8_t sai_frontend_channels[] = {" + ", ".join(map(str, ch)) + "};"]
        fa = feature_affine(fe)
        lines += (["/* per-feature standardisation the head was trained with: value * a + b */",
                   "#define SAI_FRONTEND_FEAT_A sai_frontend_feat_a", "#define SAI_FRONTEND_FEAT_B sai_frontend_feat_b",
                   "static const float sai_frontend_feat_a[] = {" + ", ".join(f"{float(v)!r}f" for v in fa[0]) + "};",
                   "static const float sai_frontend_feat_b[] = {" + ", ".join(f"{float(v)!r}f" for v in fa[1]) + "};"]
                  if fa else ["#define SAI_FRONTEND_FEAT_A 0", "#define SAI_FRONTEND_FEAT_B 0"])
    elif fe["type"] == "rocket":
        rows, w, ch = rocket_tables(fe)
        fa = feature_affine(fe)
        lines += (["/* per-feature standardisation the head was trained with: value * a + b */",
                   "#define SAI_FRONTEND_FEAT_A sai_frontend_feat_a", "#define SAI_FRONTEND_FEAT_B sai_frontend_feat_b",
                   "static const float sai_frontend_feat_a[] = {" + ", ".join(f"{float(v)!r}f" for v in fa[0]) + "};",
                   "static const float sai_frontend_feat_b[] = {" + ", ".join(f"{float(v)!r}f" for v in fa[1]) + "};"]
                  if fa else ["#define SAI_FRONTEND_FEAT_A 0", "#define SAI_FRONTEND_FEAT_B 0"])
        lines += [f"#define SAI_FRONTEND_WORK_FLOATS {int(fe['raw_length'])}",
                  f"#define SAI_FRONTEND_CHANNELS {int(fe['channels'])}", f"#define SAI_FRONTEND_KERNELS {len(rows)}",
                  "static const sai_rocket_kernel_t sai_frontend_kernels[] = {",
                  *[f"    {{{r[0]}, {r[1]}, {r[2]}, {r[3]}, {r[4]}, {r[5]}, {r[6]!r}f}}," for r in rows], "};",
                  "static const float sai_frontend_weights[] = {" + ", ".join(f"{v!r}f" for v in w) + "};",
                  "static const uint8_t sai_frontend_channels[] = {" + ", ".join(map(str, ch)) + "};"]
    elif fe["type"] == "band_energy":
        lines += ["#define SAI_FRONTEND_WORK_FLOATS SAI_FEAT_WORK_FLOATS",
                  f"#define SAI_FRONTEND_N_FFT {int(fe['n_fft'])}", f"#define SAI_FRONTEND_BANDS {int(fe['bands'])}"]
    elif fe["type"] == "logband_stft":
        e = band_edges(int(fe["n_fft"]) // 2 + 1, int(fe["bands"]))
        lines += [f"#define SAI_FRONTEND_WORK_FLOATS {2 * int(fe['n_fft'])}",
                  f"#define SAI_FRONTEND_N_FFT {int(fe['n_fft'])}", f"#define SAI_FRONTEND_BANDS {len(e) - 1}",
                  f"#define SAI_FRONTEND_CHANNELS {int(fe.get('channels', 1))}",
                  f"#define SAI_FRONTEND_FRAMES {1 + (int(fe['raw_length']) - int(fe['n_fft'])) // (int(fe['n_fft']) // 2)}",
                  *([f"#define SAI_FRONTEND_RING_SAMPLES {C * int(fe['n_fft'])} /* streaming: n_fft per channel */"]
                    if int16_input(fe) else []),
                  "static const int sai_frontend_edges[] = {" + ", ".join(map(str, e)) + "};"]
        w, cs, sn = fft_tables(int(fe["n_fft"]))
        flt = lambda a: ", ".join(f"{float(v)!r}f" for v in a)  # noqa: E731
        lines += ["/* FFT tables the model was trained with: no trigonometry on the MCU */",
                  f"static const float sai_frontend_window[] = {{{flt(w)}}};",
                  f"static const float sai_frontend_cos[] = {{{flt(cs)}}};",
                  f"static const float sai_frontend_sin[] = {{{flt(sn)}}};",
                  "static const sai_fft_tables_t sai_frontend_fft = { sai_frontend_window, sai_frontend_cos, "
                  "sai_frontend_sin };"]
    else:
        lines += ["#define SAI_FRONTEND_WORK_FLOATS SAI_FEAT_WORK_FLOATS", "static const sai_mfcc_cfg_t sai_frontend_mfcc = {",
                  f"    {int(fe['sample_rate'])}, {int(fe['frame'])}, {int(fe['stride'])}, {int(fe['n_fft'])},"
                  f" {int(fe['n_mels'])}, {int(fe['n_coef'])}, {float(fe.get('f_lo', 20.0))}f,"
                  f" {float(fe.get('f_hi', fe['sample_rate'] / 2))}f", "};"]
    return "\n".join(lines + ["", "#endif", ""])
