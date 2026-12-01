# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Object storage for the files several machines need: datasets and the directories of finished jobs (packages,
reports, builds, AutoML studies). With SAI_PLATFORM_S3_BUCKET set (any S3-compatible store: AWS S3, GCS
interoperability, MinIO, Ceph), the machine that writes a dataset or finishes a job uploads it, and an API or worker
machine that does not have it locally downloads it on first use; the local data directory becomes a cache. Without
it, nothing changes (one machine, or a shared volume).

    SAI_PLATFORM_S3_BUCKET     bucket name (enables object storage)
    SAI_PLATFORM_S3_PREFIX     key prefix (default "sai-platform/")
    SAI_PLATFORM_S3_ENDPOINT   endpoint URL for non-AWS stores (MinIO, GCS ...); credentials from the usual
                               AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / instance role

Metadata (who owns what, job status) lives in the database (PostgreSQL for several machines, backend/db.py)."""

from __future__ import annotations

import logging
import os
from pathlib import Path

from . import config

SYNCED = ".synced"                       # marker: this local copy has every remote file of a finished job
log = logging.getLogger(__name__)


def enabled() -> bool:
    return bool(os.environ.get("SAI_PLATFORM_S3_BUCKET"))


_READY: set = set()


def _client():
    import boto3
    s3 = boto3.client("s3", endpoint_url=os.environ.get("SAI_PLATFORM_S3_ENDPOINT") or None)
    b = _bucket()
    if b not in _READY:                      # a fresh MinIO / test store: create the bucket once
        try:
            s3.head_bucket(Bucket=b)
        except Exception:                    # noqa: BLE001 - 404 (missing) or 403 (exists elsewhere): try to create
            try:
                s3.create_bucket(Bucket=b)
            except Exception as e:           # noqa: BLE001
                log.warning("object storage: bucket %s not reachable or creatable: %s", b, e)
        _READY.add(b)
    return s3


def _bucket() -> str:
    return os.environ["SAI_PLATFORM_S3_BUCKET"]


def _key(rel: str) -> str:
    return (os.environ.get("SAI_PLATFORM_S3_PREFIX") or "sai-platform/").rstrip("/") + "/" + rel.strip("/")


def _rel(local: Path) -> str:
    return Path(local).resolve().relative_to(config.DATA_DIR).as_posix()


def put_dir(local: Path) -> int:
    """Upload every file under a data-directory folder (keys mirror the relative paths). Returns the file count."""
    if not enabled() or not Path(local).is_dir():
        return 0
    s3, n = _client(), 0
    for f in sorted(Path(local).rglob("*")):
        if f.is_file() and f.name != SYNCED:
            s3.upload_file(str(f), _bucket(), _key(_rel(f)))
            n += 1
    return n


def ensure_dir(local: Path, marker: bool = False) -> int:
    """Download the files of a data-directory folder that are missing locally. With marker, a finished folder is
    fetched once (later calls only check the marker). Returns the number of files fetched."""
    local = Path(local)
    if not enabled() or (marker and (local / SYNCED).exists()):
        return 0
    s3, n = _client(), 0
    prefix = _key(_rel(local)) + "/"
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=_bucket(), Prefix=prefix):
        for o in page.get("Contents", []):
            dest = local / o["Key"][len(prefix):]
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                s3.download_file(_bucket(), o["Key"], str(dest))
                n += 1
    if marker and local.is_dir():
        (local / SYNCED).write_text("")
    return n


def delete_dir(local: Path) -> int:
    """Remove a folder's objects (a deleted dataset or job)."""
    if not enabled():
        return 0
    s3, n = _client(), 0
    prefix = _key(_rel(Path(local))) + "/"
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=_bucket(), Prefix=prefix):
        keys = [{"Key": o["Key"]} for o in page.get("Contents", [])]
        if keys:
            s3.delete_objects(Bucket=_bucket(), Delete={"Objects": keys})
            n += len(keys)
    return n


def job_dirs(jid: str) -> list[Path]:
    return [config.DATA_DIR / "jobs" / jid, config.DATA_DIR / "automl" / jid]


def sync_job(jid: str) -> int:
    """After a job ends (or writes a package): upload its folders. Never fails the caller."""
    if not enabled():
        return 0
    try:
        n = sum(put_dir(d) for d in job_dirs(jid))
        for d in job_dirs(jid):
            (d / SYNCED).unlink(missing_ok=True)       # other machines re-check what changed
        return n
    except Exception as e:                             # noqa: BLE001 - storage outages are logged, retried next time
        log.warning("object storage: uploading job %s failed: %s", jid, e)
        return 0


def ensure_job(jid: str, finished: bool) -> int:
    """Before the API reads a job's files: fetch what this machine lacks (once per finished job)."""
    if not enabled():
        return 0
    try:
        return sum(ensure_dir(d, marker=finished) for d in job_dirs(jid))
    except Exception as e:                             # noqa: BLE001
        log.warning("object storage: fetching job %s failed: %s", jid, e)
        return 0
