# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Bit-exact evaluation: compile the model for host-cpu with SAI, link a batch runner, run the test set.

The INT8 accuracy the customer sees is the deployed C program's, not a framework's approximation."""

from __future__ import annotations

import uuid
from pathlib import Path

import numpy as np

from . import config, sai_engine

RUNNER = Path(__file__).resolve().parent / "runner_c" / "batch_runner.c"
LINK_TIMEOUT = 300
RUN_TIMEOUT = 600
# the runner's stdout goes to a file of ours (binary): sh redirects it, run_bounded still bounds the process
_TO_FILE = 'exec "$0" "$1" > "$2"'


def _sha256(path: Path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_runner(model: Path, workdir: Path) -> Path:
    """The host build and batch runner of `model`, cached in workdir and keyed by the model's sha256: a workdir
    left from another model (a requeued job, a re-exported model) is wiped, never reused."""
    workdir = Path(workdir).absolute()
    workdir.mkdir(parents=True, exist_ok=True)
    stamp = workdir / "model.sha256"
    digest = _sha256(Path(model))
    if not stamp.exists() or stamp.read_text().strip() != digest:
        import shutil
        shutil.rmtree(workdir / "host_build", ignore_errors=True)
        (workdir / "batch_runner").unlink(missing_ok=True)
        stamp.write_text(digest)
    build = workdir / "host_build"
    if not (build / "manifest.json").exists():
        sai_engine.compile_build(model, "host-cpu", "min-code", build)
    exe = workdir / "batch_runner"
    if not exe.exists():
        tmp = exe.with_name(f"batch_runner.{uuid.uuid4().hex[:8]}.tmp")
        proc = sai_engine.run_bounded([config.HOST_CC, "-O2", "-std=c11", "-I", str(build / "model"), str(RUNNER),
                                       str(build / "lib" / "libsai_model.a"), "-o", str(tmp)], LINK_TIMEOUT,
                                      what="batch runner link")
        if proc.returncode:
            tmp.unlink(missing_ok=True)
            raise RuntimeError(sai_engine.scrub("batch runner link failed: " + proc.stderr[-800:]))
        tmp.replace(exe)                  # atomic: a killed link never leaves a half-written runner behind
    return exe


def run_exact(model: Path, workdir: Path, xq: np.ndarray) -> np.ndarray:
    """xq: [N, ...] int8 in the model's input layout. Returns [N, out_elems] int8."""
    workdir = Path(workdir).absolute()
    exe = build_runner(model, workdir)
    n = len(xq)
    tag = uuid.uuid4().hex[:8]
    inp, outp = workdir / f"in.{tag}.bin", workdir / f"out.{tag}.bin"
    try:
        inp.write_bytes(np.ascontiguousarray(xq, dtype=np.int8).tobytes())
        proc = sai_engine.run_bounded(["/bin/sh", "-c", _TO_FILE, str(exe), str(n), str(outp)], RUN_TIMEOUT,
                                      what="exact run", stdin_path=inp)
        if proc.returncode:
            raise RuntimeError(sai_engine.scrub("exact run failed: " + proc.stderr[-500:]))
        out = np.frombuffer(outp.read_bytes(), dtype=np.int8)
    finally:
        inp.unlink(missing_ok=True)
        outp.unlink(missing_ok=True)
    if n == 0 or out.size % n:
        raise RuntimeError(f"exact run returned {out.size} bytes for {n} inputs")
    return out.reshape(n, -1)
