# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Keep measurement / helper tools out of a production install.

An operator's shell often exports SAI_PLATFORM_DATA / SAI_PLATFORM_DB_URL / SAI_PLATFORM_S3_BUCKET for the running
platform. Tools that boot the platform in-process (remeasure, benchmark_suite, vpc_worker) would then create users,
datasets and jobs in production. `isolate()` - called before anything imports `backend` - points them at a scratch
data directory with SQLite and no object store, unless the operator passes USE_PLATFORM_DATA explicitly."""

from __future__ import annotations

import os
import sys
import tempfile

USE_PLATFORM_DATA = "--use-platform-data"
HELP = ("write into the exported SAI_PLATFORM_DATA / SAI_PLATFORM_DB_URL / SAI_PLATFORM_S3_BUCKET (default: a scratch "
        "data directory with SQLite, so a production install is never touched)")
_MARK = "SAI_TOOL_SCRATCH_DATA"               # child processes (process pools) reuse the parent's scratch directory


def isolate(prefix: str, argv: list | None = None) -> str | None:
    """Return the scratch data directory in use, or None when USE_PLATFORM_DATA was given."""
    argv = sys.argv if argv is None else argv
    if USE_PLATFORM_DATA in argv:
        return None
    d = os.environ.get(_MARK)
    if not d or not os.path.isdir(d):
        d = tempfile.mkdtemp(prefix=prefix)
        os.environ[_MARK] = d
    os.environ["SAI_PLATFORM_DATA"] = d
    for k in ("SAI_PLATFORM_DB_URL", "SAI_PLATFORM_S3_BUCKET"):
        os.environ.pop(k, None)
    return d
