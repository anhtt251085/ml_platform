# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Subprocess entry point of a trial: python -m sai_automl.worker <trial_spec.json>.

Round 21: the resource caps of the spec ("limits": memory_bytes -> RLIMIT_AS, file_bytes -> RLIMIT_FSIZE) and the
thread quota are applied here, before numpy / torch are imported, so they hold for the whole trial (a thread pool
sized at import time cannot escape them). A trial that exceeds the memory cap fails with MemoryError (recorded as
OOM); one that writes past the file cap is killed by SIGXFSZ (recorded with the signal)."""
import json
import os
import sys


def apply_limits(spec: dict):
    import resource
    lim = spec.get("limits") or {}
    for key, res in (("memory_bytes", resource.RLIMIT_AS), ("file_bytes", resource.RLIMIT_FSIZE)):
        v = lim.get(key)
        if not v:
            continue
        v = int(v)
        soft, hard = resource.getrlimit(res)
        if hard != resource.RLIM_INFINITY:
            v = min(v, hard)
        try:
            resource.setrlimit(res, (v, hard))
        except (ValueError, OSError):           # a platform that refuses the cap: run without it, never fail on it
            pass
    n = str(max(1, int((spec.get("budget") or {}).get("threads") or 1)))
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
              "VECLIB_MAXIMUM_THREADS"):
        os.environ.setdefault(k, n)


if __name__ == "__main__":
    try:
        with open(sys.argv[1]) as f:
            apply_limits(json.load(f))
    except (OSError, ValueError, TypeError):
        pass                                    # main() reports an unreadable spec itself
    from .trial import main
    main(sys.argv[1])
