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

SYNCED = ".synced"                       # marker: this local copy has the remote files of a finished job up to a version
VERSIONS = "_versions"                   # one small object per job folder, rewritten by every upload (sync_job)
LAST = ("meta.json",)                    # written last, read last: its presence means the folder is complete
log = logging.getLogger(__name__)


def _order(paths, name=lambda p: p.name):
    """Upload / download order: everything else first, a folder's meta.json last. A reader that finds meta.json
    (locally or in the bucket) therefore finds the whole folder, even if a writer died half-way."""
    return sorted(paths, key=lambda p: (name(p) in LAST, str(p)))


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


def ping():
    """Raises unless the bucket answers (readiness check, /readyz): one HEAD with short timeouts, no retries."""
    import boto3
    from botocore.config import Config
    s3 = boto3.client("s3", endpoint_url=os.environ.get("SAI_PLATFORM_S3_ENDPOINT") or None,
                      config=Config(connect_timeout=2, read_timeout=3, retries={"max_attempts": 1}))
    s3.head_bucket(Bucket=_bucket())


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
    for f in _order(Path(local).rglob("*")):
        if f.is_file() and f.name != SYNCED and not f.name.startswith(".dl-"):
            s3.upload_file(str(f), _bucket(), _key(_rel(f)))
            n += 1
    return n


def _version_key(local: Path) -> str:
    return _key(VERSIONS + "/" + _rel(local))


def _remote_version(s3, local: Path) -> str | None:
    """The folder's version token (None: never written by sync_job, e.g. a dataset or an older platform)."""
    try:
        return s3.get_object(Bucket=_bucket(), Key=_version_key(local))["Body"].read().decode()
    except Exception:                    # noqa: BLE001 - NoSuchKey
        return None


def ensure_dir(local: Path, marker: bool = False) -> int:
    """Download the files of a data-directory folder that are missing (or changed) locally. With marker, a finished
    folder is fetched once per version: later calls read one small version object and compare it with the local
    marker, so files written to a finished job afterwards (a forecaster package) still reach every machine.
    Returns the number of files fetched."""
    import json
    local = Path(local)
    if not enabled():
        return 0
    s3, n = _client(), 0
    mk = local / SYNCED
    seen: dict = {}
    version = None
    if marker:
        version = _remote_version(s3, local)
        if mk.exists():
            try:
                seen = json.loads(mk.read_text() or "{}")
            except ValueError:
                seen = {}
            if version is None or seen.get("version") == version:
                return 0
    etags = dict(seen.get("etags") or {})
    prefix = _key(_rel(local)) + "/"
    root = local.resolve()
    objs = []
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=_bucket(), Prefix=prefix):
        for o in page.get("Contents", []):
            rel = o["Key"][len(prefix):]
            dest = (local / rel).resolve()
            # a folder marker ("x/") or a key that would land outside the folder ("../") is never written
            if not rel or rel.endswith("/") or rel.split("/")[-1] in ("", SYNCED) or root not in dest.parents:
                log.warning("object storage: skipping key %r under %s", o["Key"], prefix)
                continue
            objs.append((rel, dest, o))
    for rel, dest, o in _order(objs, name=lambda x: x[1].name):
        etag = o.get("ETag")
        stale = dest.exists() and rel in etags and etags[rel] != etag
        if not dest.exists() or stale:
            dest.parent.mkdir(parents=True, exist_ok=True)
            _download(s3, o["Key"], dest)
            n += 1
        etags[rel] = etag
    if marker and local.is_dir():
        mk.write_text(json.dumps({"version": version, "etags": etags}))
    return n


def _download(s3, key: str, dest: Path):
    """Download to a private temporary name next to dest, then rename: a reader (or a second machine thread
    fetching the same folder) never sees a half-written file, and a failed download leaves nothing behind."""
    import uuid
    tmp = dest.with_name(f".dl-{uuid.uuid4().hex[:8]}-{dest.name}")
    try:
        s3.download_file(_bucket(), key, str(tmp))
        os.replace(tmp, dest)
    finally:
        tmp.unlink(missing_ok=True)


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
    try:
        s3.delete_object(Bucket=_bucket(), Key=_version_key(Path(local)))
    except Exception:                    # noqa: BLE001 - none written
        pass
    return n


def job_dirs(jid: str) -> list[Path]:
    return [config.DATA_DIR / "jobs" / jid, config.DATA_DIR / "automl" / jid]


def sync_job(jid: str) -> int:
    """After a job ends (or writes a package): upload its folders. Never fails the caller."""
    if not enabled():
        return 0
    try:
        import uuid
        n = 0
        s3 = _client()
        for d in job_dirs(jid):
            k = put_dir(d)
            n += k
            if k:                                      # a new version: other machines re-check what changed
                s3.put_object(Bucket=_bucket(), Key=_version_key(d), Body=uuid.uuid4().hex.encode())
            (d / SYNCED).unlink(missing_ok=True)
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


def folder_sizes(tops) -> dict:
    """(top, folder) -> [bytes, bytes of .zip files] of every folder under these data-directory tops in the bucket
    (the usage meter's storage snapshot: the bucket holds the authoritative copy, machines only a cache)."""
    s3, out = _client(), {}
    for top in tops:
        prefix = _key(top) + "/"
        for page in s3.get_paginator("list_objects_v2").paginate(Bucket=_bucket(), Prefix=prefix):
            for o in page.get("Contents", []):
                rel = o["Key"][len(prefix):]
                name, _, rest = rel.partition("/")
                if not rest or rest.rsplit("/", 1)[-1] == SYNCED:
                    continue
                d = out.setdefault((top, name), [0, 0])
                n = int(o.get("Size") or 0)
                d[0] += n
                d[1] += n if rest.endswith(".zip") else 0
    return out
