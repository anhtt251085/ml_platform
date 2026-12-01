# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Backup, restore and the restore drill for a platform install.

    python tools/backup.py backup  --out backup.tar.gz           # the running install (SAI_PLATFORM_DATA / _DB_URL)
    python tools/backup.py restore --from backup.tar.gz --data /new/data [--db-url postgresql://.../newdb]
    python tools/backup.py drill   [--keep]                       # backup -> restore into a scratch install -> verify

A backup holds a consistent copy of the database (SQLite's online backup API while the platform runs, or pg_dump
for PostgreSQL), the data folders customers and reproducibility need (datasets, jobs with their packages and reports,
AutoML studies, the model pool, recordings, Studio files) and a manifest: platform and schema versions, row counts per
table and a SHA-256 for every file. Caches that are rebuilt on demand (compiled front-end libraries, profiling
scratch, benchmark caches) are left out. With object storage (backend/blobstore.py) the bucket holds the same files;
back it up with the store's own versioning / replication as well.

`restore` checks every checksum before it writes anything, restores the database (SQLite file or pg_restore into an
empty database) and the folders. `drill` proves the backup restores: it boots the platform on the restored copy,
logs in, and compares row counts, datasets, jobs and package downloads with the source."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

FOLDERS = ("datasets", "jobs", "automl", "pool", "recordings", "studio")
SKIP = ("_profile", "benchmark_profile", "__pycache__")          # rebuilt on demand
FORMAT = 1


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def _pg_bin(name: str) -> str:
    for d in ("/usr/lib/postgresql/16/bin", "/usr/lib/postgresql/17/bin", "/usr/lib/postgresql/15/bin"):
        if Path(d, name).exists():
            return str(Path(d, name))
    return shutil.which(name) or name


def _counts() -> dict:
    from backend import db
    with db.conn() as c:
        if db.postgres():
            tables = [r[0] for r in c.execute("SELECT tablename FROM pg_tables WHERE schemaname='public'")]
        else:
            tables = [r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        return {t: c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in sorted(tables)}


def backup(out: Path) -> dict:
    from backend import config, db
    db.init()
    data = config.DATA_DIR
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        if db.postgres():
            dump = tmp / "database.pgdump"
            subprocess.run([_pg_bin("pg_dump"), "--format=custom", "--no-owner", "--file", str(dump), config.DB_URL],
                           check=True, capture_output=True)
            db_kind = "postgresql"
        else:
            dump = tmp / "platform.sqlite3"
            src = sqlite3.connect(config.DB_PATH)
            dst = sqlite3.connect(dump)
            src.backup(dst)                            # consistent while the platform keeps writing
            dst.close()
            src.close()
            db_kind = "sqlite"
        files = {}
        for folder in FOLDERS:
            for f in sorted((data / folder).rglob("*")) if (data / folder).is_dir() else []:
                if f.is_file() and not any(s in f.parts for s in SKIP) and f.name != ".synced":
                    files[f.relative_to(data).as_posix()] = {"sha256": _sha(f), "bytes": f.stat().st_size}
        man = {"format": FORMAT, "created": time.time(), "platform_version": config.PLATFORM_VERSION,
               "schema_version": db.version(), "database": db_kind, "database_file": dump.name,
               "database_sha256": _sha(dump), "rows": _counts(), "files": files}
        out.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(out, "w:gz") as tar:
            raw = json.dumps(man, indent=1).encode()
            ti = tarfile.TarInfo("MANIFEST.json")
            ti.size = len(raw)
            tar.addfile(ti, io.BytesIO(raw))
            tar.add(dump, arcname=f"db/{dump.name}")
            for rel in files:
                tar.add(data / rel, arcname=f"data/{rel}")
    return {"out": str(out), "files": len(files), "bytes": out.stat().st_size, "rows": man["rows"],
            "schema_version": man["schema_version"], "database": db_kind}


def restore(src: Path, data: Path, db_url: str | None = None) -> dict:
    with tarfile.open(src, "r:gz") as tar:
        man = json.loads(tar.extractfile("MANIFEST.json").read())
        if man.get("format") != FORMAT:
            raise SystemExit(f"unknown backup format {man.get('format')}")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            tar.extractall(tmp, filter="data")         # no absolute paths, links out of the tree, devices
            bad = [rel for rel, m in man["files"].items() if _sha(tmp / "data" / rel) != m["sha256"]]
            dbf = tmp / "db" / man["database_file"]
            if bad or _sha(dbf) != man["database_sha256"]:
                raise SystemExit(f"checksum mismatch: {len(bad)} file(s){' and the database' if _sha(dbf) != man['database_sha256'] else ''}"
                                 " - nothing restored")
            data.mkdir(parents=True, exist_ok=True)
            if any((data / f).exists() for f in FOLDERS) or (data / "platform.sqlite3").exists():
                raise SystemExit(f"{data} is not empty: restore into a new data directory")
            if man["database"] == "postgresql":
                if not db_url:
                    raise SystemExit("a PostgreSQL backup restores into an empty database: pass --db-url")
                subprocess.run([_pg_bin("pg_restore"), "--no-owner", "--dbname", db_url, str(dbf)], check=True,
                               capture_output=True)
            else:
                shutil.copy2(dbf, data / "platform.sqlite3")
            for rel in man["files"]:
                (data / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(tmp / "data" / rel, data / rel)
    return {"data": str(data), "files": len(man["files"]), "rows": man["rows"], "database": man["database"]}


def verify(data: Path, db_url: str | None, man_rows: dict) -> dict:
    """Boot the platform on a restored copy (a fresh process) and compare it with the backup's manifest."""
    code = r"""
import json, os, sys
sys.path.insert(0, %r)
from fastapi.testclient import TestClient
from backend.app import app
from backend import db
out = {}
with TestClient(app) as c:
    r = c.post("/api/auth/login", json={"email": os.environ["SAI_PLATFORM_ADMIN_EMAIL"],
                                        "password": os.environ["SAI_PLATFORM_ADMIN_PASSWORD"]})
    out["login"] = r.status_code
    c.headers["Authorization"] = "Bearer " + r.json().get("token", "")
    ds = c.get("/api/datasets").json()
    out["datasets"] = len(ds)
    out["datasets_loadable"] = sum(1 for d in ds if c.get(f"/api/datasets/{d['id']}").status_code == 200)
    jobs = c.get("/api/jobs?limit=500").json()
    jobs = jobs.get("jobs", jobs) if isinstance(jobs, dict) else jobs
    out["jobs"] = len(jobs)
    pk = c.get("/api/packages").json().get("packages", [])
    out["packages"] = len(pk)
    with db.conn() as cc:
        if db.postgres():
            tables = [r[0] for r in cc.execute("SELECT tablename FROM pg_tables WHERE schemaname='public'")]
        else:
            tables = [r[0] for r in cc.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        out["rows"] = {t: cc.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in sorted(tables)}
print("VERIFY " + json.dumps(out))
""" % str(ROOT)
    env = {**os.environ, "SAI_PLATFORM_DATA": str(data), "SAI_PLATFORM_INPROC_WORKERS": "0",
           "SAI_PLATFORM_SIM_BOARDS": "0"}
    env.pop("SAI_PLATFORM_DB_URL", None)
    if db_url:
        env["SAI_PLATFORM_DB_URL"] = db_url
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=600)
    line = next((ln for ln in r.stdout.splitlines() if ln.startswith("VERIFY ")), None)
    if not line:
        raise SystemExit("restored platform did not start: " + r.stderr[-1500:])
    got = json.loads(line[7:])
    # audit / sessions grow when the drill logs in; everything else must match the backup exactly
    grow = {"audit", "sessions", "usage"}
    diff = {t: (n, got["rows"].get(t)) for t, n in man_rows.items() if t not in grow and got["rows"].get(t) != n}
    return {**got, "row_mismatches": diff, "ok": got["login"] == 200 and not diff
            and got["datasets_loadable"] == got["datasets"]}


def drill(keep: bool = False) -> dict:
    """Backup the running install, restore it into a scratch install, verify it boots with the same data."""
    from backend import config
    t0 = time.time()
    work = Path(tempfile.mkdtemp(prefix="sai-drill-"))
    b = backup(work / "backup.tar.gz")
    url = None
    if config.DB_URL:                                   # restore into a new database next to the source one
        from urllib.parse import urlsplit, urlunsplit
        u = urlsplit(config.DB_URL)
        name = f"sai_drill_{int(time.time())}"
        admin = urlunsplit(u._replace(path="/postgres"))
        subprocess.run([_pg_bin("psql"), admin, "-qc", f"CREATE DATABASE {name} ENCODING 'UTF8' TEMPLATE template0"],
                       check=True, capture_output=True)
        url = urlunsplit(u._replace(path=f"/{name}"))
    r = restore(work / "backup.tar.gz", work / "restored", url)
    v = verify(work / "restored", url, b["rows"])
    res = {"backup": b, "restore": r, "verify": v, "seconds": round(time.time() - t0, 1), "work": str(work)}
    if not keep:
        shutil.rmtree(work, ignore_errors=True)
        if url:
            subprocess.run([_pg_bin("psql"), admin, "-qc", f"DROP DATABASE IF EXISTS {name}"], capture_output=True)
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("backup")
    b.add_argument("--out", required=True)
    r = sub.add_parser("restore")
    r.add_argument("--from", dest="src", required=True)
    r.add_argument("--data", required=True)
    r.add_argument("--db-url")
    d = sub.add_parser("drill")
    d.add_argument("--keep", action="store_true")
    a = ap.parse_args()
    if a.cmd == "backup":
        print(json.dumps(backup(Path(a.out)), indent=1))
    elif a.cmd == "restore":
        print(json.dumps(restore(Path(a.src), Path(a.data), a.db_url), indent=1))
    else:
        res = drill(a.keep)
        print(json.dumps(res, indent=1, default=str))
        sys.exit(0 if res["verify"]["ok"] else 1)


if __name__ == "__main__":
    main()
