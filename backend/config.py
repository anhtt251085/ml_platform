# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Runtime configuration from environment variables (12-factor; the same image runs locally and in the cloud)."""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = Path(os.environ.get("SAI_PLATFORM_DATA", ROOT / "var")).resolve()
DB_PATH = DATA_DIR / "platform.sqlite3"
# PostgreSQL for several API / worker machines (postgresql://user:pass@host/db); empty: SQLite at DB_PATH
DB_URL = os.environ.get("SAI_PLATFORM_DB_URL", "").strip()
# PostgreSQL connections kept open per process (API process or worker); requests beyond it wait for a free one
DB_POOL = max(1, int(os.environ.get("SAI_PLATFORM_DB_POOL", "10")))
WORK_DIR = DATA_DIR
# The SAI compiler is never installed or copied into the platform: it runs in place from its own repository
# checkout (SAI_REPO) through bin/sai. SAI_BIN overrides the command entirely (e.g. a separately managed install).
SAI_REPO = os.environ.get("SAI_REPO", "")
SAI_LAUNCHER = str(ROOT / "bin" / "sai")
SAI_BIN = os.environ.get("SAI_BIN") or (SAI_LAUNCHER if SAI_REPO else shutil.which("sai") or "sai")
SAI_MD6605_GCC = os.environ.get("SAI_MD6605_GCC", "")
SAI_CORTEX_M7_GCC = os.environ.get("SAI_CORTEX_M7_GCC", "")
HOST_CC = os.environ.get("CC", "gcc")
MAX_UPLOAD_BYTES = int(os.environ.get("SAI_PLATFORM_MAX_UPLOAD", str(2 * 1024 * 1024 * 1024)))
# Uploads up to this size are parsed in the request (a few seconds); larger ones become an `ingest` job.
INLINE_INGEST_BYTES = int(os.environ.get("SAI_PLATFORM_INLINE_INGEST", str(16 * 1024 * 1024)))

# Deployment mode: "multi" = multi-tenant SaaS (SAI admins create customer orgs); "single" = one customer per
# install (on-prem / customer VPC): one customer org, no org management.
MODE = os.environ.get("SAI_PLATFORM_MODE", "multi")
SINGLE_ORG_NAME = os.environ.get("SAI_PLATFORM_ORG_NAME", "Customer")

# Jobs: a DB-backed queue. The API process runs INPROC_WORKERS worker threads (0 = run `python -m backend.worker`
# processes separately, e.g. GPU train workers and CPU compile workers).
INPROC_WORKERS = int(os.environ.get("SAI_PLATFORM_INPROC_WORKERS", os.environ.get("SAI_PLATFORM_WORKERS", "2")))
WORKER_KINDS = [k for k in os.environ.get("SAI_PLATFORM_WORKER_KINDS", "").split(",") if k]   # empty = all

SIM_BOARDS = os.environ.get("SAI_PLATFORM_SIM_BOARDS", "1") == "1"      # in-process simulated board agent
AGENT_TOKEN = os.environ.get("SAI_PLATFORM_AGENT_TOKEN", "dev-agent-token")
ALLOW_DEV_AGENT_TOKEN = os.environ.get("SAI_PLATFORM_ALLOW_DEV_AGENT_TOKEN", "0") == "1"
# auto (default): Secure cookie whenever the request came over HTTPS (behind a proxy: uvicorn --proxy-headers);
# 1: always (HTTPS-only deployments); 0: never (not recommended).
COOKIE_SECURE = os.environ.get("SAI_PLATFORM_COOKIE_SECURE", "auto").lower()
# the platform's public base URL (https://sai.example.com): the single sign-on redirect URI is built from it; unset,
# the URL each request came in on is used (behind a proxy: uvicorn --proxy-headers)
PUBLIC_URL = os.environ.get("SAI_PLATFORM_PUBLIC_URL", "").strip().rstrip("/")
# reverse proxies / load balancers (comma-separated addresses or CIDRs) whose X-Forwarded-For is believed when the
# client address is checked against an organisation's IP allowlist (backend/ipallow.py); empty: none (the TCP peer)
TRUSTED_PROXIES = os.environ.get("SAI_PLATFORM_TRUSTED_PROXIES", "")
# break-glass: platform admins are let through organisation IP allowlists (set on the server, audited; unset it again)
IP_ALLOWLIST_BYPASS = os.environ.get("SAI_PLATFORM_IP_ALLOWLIST_BYPASS", "0").lower() in ("1", "true", "yes")
# HTTP hardening (backend/httpsec.py, docs/THREAT_MODEL.md). Strict-Transport-Security on HTTPS responses (the request
# came over HTTPS, or SAI_PLATFORM_PUBLIC_URL is https://): the header value, or 0 / off to leave it to the proxy.
HSTS = os.environ.get("SAI_PLATFORM_HSTS", "max-age=31536000; includeSubDomains").strip()
# request bodies other than file uploads (multipart, VPC-worker files): JSON, forms, live-capture pushes
MAX_BODY_BYTES = int(os.environ.get("SAI_PLATFORM_MAX_BODY", str(32 * 1024 * 1024)))
# the OpenAPI schema and the /docs and /redoc pages (off by default: they map the whole API for anyone)
API_DOCS = os.environ.get("SAI_PLATFORM_API_DOCS", "0").lower() in ("1", "true", "yes")
BRAND_NAME =os.environ.get("SAI_PLATFORM_BRAND", "SAI Platform")         # white-label (M6)
SIGNING_KEY = os.environ.get("SAI_PLATFORM_SIGNING_KEY", "")                # Ed25519 PEM; generated when unset

# Observability (docs/OBSERVABILITY.md). /metrics answers only with `Authorization: Bearer <METRICS_TOKEN>` and is
# off (404) while no token is set; worker processes serve their own metrics on METRICS_PORT (0 = off, needs the token).
METRICS_TOKEN = os.environ.get("SAI_PLATFORM_METRICS_TOKEN", "").strip()
METRICS_PORT = int(os.environ.get("SAI_PLATFORM_METRICS_PORT", "0") or 0)
METRICS_ADDR = os.environ.get("SAI_PLATFORM_METRICS_ADDR", "0.0.0.0")
METRICS_PER_AGENT = os.environ.get("SAI_PLATFORM_METRICS_PER_AGENT", "0") == "1"   # one series per lab agent (id)
METRICS_CACHE_S = float(os.environ.get("SAI_PLATFORM_METRICS_CACHE_S", "10"))     # database-derived gauges
LOG_FORMAT = os.environ.get("SAI_PLATFORM_LOG_FORMAT", "text").strip().lower()    # text (default) | json
LOG_LEVEL = os.environ.get("SAI_PLATFORM_LOG_LEVEL", "INFO").strip().upper()
READY_MIN_FREE_MB = int(os.environ.get("SAI_PLATFORM_READY_MIN_FREE_MB", "0") or 0)  # /readyz: data-dir free space
READY_TIMEOUT_S = float(os.environ.get("SAI_PLATFORM_READY_TIMEOUT_S", "3"))        # per /readyz check


def multi_machine() -> bool:
    """Several API / worker machines (a shared database or object storage): keys generated per machine would differ,
    so the connector secret key and the package signing key must come from the environment."""
    return bool(os.environ.get("SAI_PLATFORM_DB_URL", "").strip() or os.environ.get("SAI_PLATFORM_S3_BUCKET"))


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, timeout=5).stdout.strip() or "unknown"
    except Exception:
        return "unknown"


PLATFORM_VERSION = os.environ.get("SAI_PLATFORM_VERSION") or f"0.2.0+{_git_sha()}"

for sub in ("datasets", "jobs", "studio", "uploads", "pool", "recordings"):
    (DATA_DIR / sub).mkdir(parents=True, exist_ok=True)
