# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Standalone job worker: `python -m backend.worker [--kinds train,fitcheck] [--threads N]`.

Run train workers on GPU machines and compile/analyze workers next to the pinned toolchains; all of them share
the job queue in the database. Set SAI_PLATFORM_INPROC_WORKERS=0 on the API when workers run separately."""

from __future__ import annotations

import argparse
import logging
import os
import socket
import threading

from . import config, db, jobqueue, observability, pipeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kinds", default="", help=f"comma list of {','.join(pipeline.KINDS)} (default all)")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    observability.configure_logging()
    db.init()
    kinds = [k for k in a.kinds.split(",") if k] or None
    pipeline.requeue_stale()
    pipeline.requeue_own_host()          # jobs a crashed or restarted worker on this host left 'running'
    threads = [threading.Thread(target=pipeline.work_forever,
                                args=(f"{socket.gethostname()}:{os.getpid()}:w{i}", kinds), daemon=True)
               for i in range(a.threads)]
    for t in threads:
        t.start()
    if config.METRICS_PORT:          # this process's job metrics and a liveness probe (docs/OBSERVABILITY.md)
        observability.serve_worker_metrics(config.METRICS_PORT, alive=jobqueue.workers_alive)
    observability.start_background()
    logging.getLogger("sai-platform.worker").info(
        "worker up: kinds=%s threads=%s%s", ",".join(kinds or []) or "all", a.threads,
        f" metrics=:{config.METRICS_PORT}" if config.METRICS_PORT else "")
    for t in threads:
        t.join()


if __name__ == "__main__":
    main()
