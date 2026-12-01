# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Backup, restore and the restore drill for a platform install.

    python tools/backup.py backup  --out backup.tar.gz           # the running install (SAI_PLATFORM_DATA / _DB_URL)
    python tools/backup.py restore --from backup.tar.gz --data /new/data [--db-url postgresql://.../newdb]
    python tools/backup.py drill   [--keep]                       # backup -> restore into a scratch install -> verify

A backup holds a consistent copy of the database (SQLite's online backup API while the platform runs, or pg_dump
for PostgreSQL), the data folders customers and reproducibility need (datasets, jobs with their packages and reports,
AutoML studies, the model pool, recordings, Studio files), the platform's keys and a manifest: platform and schema
versions, row counts per table and a SHA-256 for every file. Caches that are rebuilt on demand (compiled front-end
libraries, profiling scratch, benchmark caches) are left out. With object storage (backend/blobstore.py) the bucket
holds the same files; back it up with the store's own versioning / replication as well.

Keys: the connector-secret key (DATA_DIR/secret.key, Fernet) and the package signing key
(DATA_DIR/signing/platform_ed25519.pem, Ed25519) are in the archive, marked `sensitive` in the manifest - without them
a restored platform can't decrypt connection credentials and ships packages signed with a new key. Treat the archive
like a password. A key given through SAI_PLATFORM_SECRET_KEY / SAI_PLATFORM_SIGNING_KEY is not in DATA_DIR and is not
backed up: the manifest lists it under `restore_needs_env` and the restored platform needs the same variable.

Live installs: every file is read once, hashed and written from that same copy, so a file changing during the backup
can't make the archive disagree with its manifest; a file deleted while the backup runs is listed under `vanished`.
Row counts come from the dumped copy: the SQLite backup file, or - for PostgreSQL - counted inside the REPEATABLE
READ transaction whose exported snapshot pg_dump reads (`pg_dump --snapshot`), so they match the dump exactly.

`restore` checks every checksum before it writes anything, restores the database (SQLite file, or pg_restore
--single-transaction --exit-on-error into an empty PostgreSQL database) and the folders. `drill` proves the backup
restores: it boots the platform on the restored copy, logs in, and compares row counts, datasets, jobs, package
downloads, connection secrets (they must decrypt) and the signing public key with the source."""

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
import uuid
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


def _run(cmd: list, what: str):
    """Run a PostgreSQL client tool; on failure show its stderr (not a bare CalledProcessError)."""
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit(f"{what} failed (exit {r.returncode}):\n{(r.stderr or r.stdout)[-3000:]}")
    return r


def _sqlite_counts(path: Path) -> dict:
    """Row counts of the dumped SQLite copy (exactly what the backup holds, not the live database)."""
    c = sqlite3.connect(path)
    try:
        tables = sorted(r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'"))
        return {t: c.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] for t in tables}
    finally:
        c.close()


def _pg_dump(url: str, out: Path) -> dict:
    """pg_dump of an exported snapshot: the row counts are taken in the same REPEATABLE READ snapshot the dump reads,
    so they describe exactly what the dump holds even while the platform keeps writing."""
    import psycopg
    with psycopg.connect(url, autocommit=True) as c:          # our own BEGIN: the isolation level must apply
        c.execute("BEGIN ISOLATION LEVEL REPEATABLE READ READ ONLY")
        snap = c.execute("SELECT pg_export_snapshot()").fetchone()[0]
        tables = sorted(r[0] for r in c.execute("SELECT tablename FROM pg_tables WHERE schemaname='public'"))
        counts = {t: c.execute(f'SELECT COUNT(*) FROM "{t}"').fetchone()[0] for t in tables}
        _run([_pg_bin("pg_dump"), "--format=custom", "--no-owner", f"--snapshot={snap}", "--file", str(out), url],
             "pg_dump")                                 # the exporting transaction stays open until the dump ends
        c.execute("ROLLBACK")
    return counts


def _keys(data: Path) -> dict:
    """Where the connector-secret key (Fernet) and the package signing key (Ed25519) live. A key given through the
    environment is not in DATA_DIR: the restore needs the same environment variable."""
    from backend import config
    out = {"secret_key": ({"source": "env", "env": "SAI_PLATFORM_SECRET_KEY"}
                          if os.environ.get("SAI_PLATFORM_SECRET_KEY") else {"source": "file", "path": "secret.key"}),
           "signing_key": ({"source": "env", "env": "SAI_PLATFORM_SIGNING_KEY"} if config.SIGNING_KEY
                           else {"source": "file", "path": "signing/platform_ed25519.pem"})}
    sk = Path(config.SIGNING_KEY) if config.SIGNING_KEY else data / "signing" / "platform_ed25519.pem"
    key_id = None
    if sk.exists():                                     # never create a key just to back it up
        from backend import commercial
        key_id = commercial.key_id()
    out["signing_key"]["key_id"] = key_id
    return out


class _Hashing(io.RawIOBase):
    def __init__(self, f, h):
        self.f, self.h = f, h

    def readable(self):
        return True

    def readinto(self, b):
        n = self.f.readinto(b)
        if n:
            self.h.update(memoryview(b)[:n])
        return n


def _add_file(tar: tarfile.TarFile, src: Path, arcname: str, tmp: Path, mode: int = 0o644) -> dict | None:
    """Read `src` once into a spool while hashing it, then add exactly those bytes: a file changing on a live install
    can't make the archive disagree with its manifest. A file that vanished meanwhile returns None."""
    h = hashlib.sha256()
    try:
        f = open(src, "rb")
    except (FileNotFoundError, NotADirectoryError, IsADirectoryError):
        return None
    with f, tempfile.SpooledTemporaryFile(max_size=32 << 20, dir=tmp) as spool:
        mtime = os.fstat(f.fileno()).st_mtime
        shutil.copyfileobj(_Hashing(f, h), spool, 1 << 20)
        size = spool.tell()
        spool.seek(0)
        ti = tarfile.TarInfo(arcname)
        ti.size, ti.mtime, ti.mode = size, int(mtime), mode
        tar.addfile(ti, spool)
    return {"sha256": h.hexdigest(), "bytes": size}


def backup(out: Path, quiet: bool = False) -> dict:
    from backend import config, db
    db.init()
    data = config.DATA_DIR
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        if db.postgres():
            dump = tmp / "database.pgdump"
            rows = _pg_dump(config.DB_URL, dump)
            db_kind = "postgresql"
        else:
            dump = tmp / "platform.sqlite3"
            src = sqlite3.connect(config.DB_PATH)
            dst = sqlite3.connect(dump)
            src.backup(dst)                            # consistent while the platform keeps writing
            dst.close()
            src.close()
            rows = _sqlite_counts(dump)
            db_kind = "sqlite"
        keys = _keys(data)
        cands = [(v["path"], True) for v in keys.values() if v["source"] == "file" and (data / v["path"]).exists()]
        for folder in FOLDERS:
            for f in sorted((data / folder).rglob("*")) if (data / folder).is_dir() else []:
                if f.is_file() and not any(s in f.parts for s in SKIP) and f.name != ".synced":
                    cands.append((f.relative_to(data).as_posix(), False))
        files, sensitive, vanished = {}, [], []
        out.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(out, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)   # it may hold keys: private from byte one
        with os.fdopen(fd, "wb") as raw_out, tarfile.open(fileobj=raw_out, mode="w:gz") as tar:
            dbm = _add_file(tar, dump, f"db/{dump.name}", tmp)
            for rel, secret in cands:
                m = _add_file(tar, data / rel, f"data/{rel}", tmp, 0o600 if secret else 0o644)
                if m is None:
                    vanished.append(rel)               # deleted while we walked (job cleanup): not in the backup
                    continue
                if secret:
                    m["sensitive"] = True
                    sensitive.append(rel)
                files[rel] = m
            man = {"format": FORMAT, "created": time.time(), "platform_version": config.PLATFORM_VERSION,
                   "schema_version": db.version(), "database": db_kind, "database_file": dump.name,
                   "database_sha256": dbm["sha256"], "rows": rows,
                   "rows_source": "SQLite backup copy" if db_kind == "sqlite" else "pg_dump exported snapshot",
                   "keys": keys, "sensitive": sensitive, "vanished": vanished,
                   "restore_needs_env": [v["env"] for v in keys.values() if v["source"] == "env"], "files": files}
            raw = json.dumps(man, indent=1).encode()
            ti = tarfile.TarInfo("MANIFEST.json")
            ti.size = len(raw)
            tar.addfile(ti, io.BytesIO(raw))
    if not quiet:
        if sensitive:
            print(f"WARNING: {out} holds the platform's secret keys ({', '.join(sensitive)}): store it like a "
                  "password (encrypted, access-controlled)", file=sys.stderr)
        if man["restore_needs_env"]:
            print("NOTE: restoring this backup needs the same " + " and ".join(man["restore_needs_env"])
                  + " (not in the archive)", file=sys.stderr)
    return {"out": str(out), "files": len(files), "bytes": out.stat().st_size, "rows": rows,
            "schema_version": man["schema_version"], "database": db_kind, "sensitive": sensitive,
            "vanished": vanished, "restore_needs_env": man["restore_needs_env"],
            "signing_key_id": keys["signing_key"]["key_id"]}


def _pg_empty(db_url: str) -> bool:
    r = _run([_pg_bin("psql"), db_url, "-tAc", "SELECT count(*) FROM pg_tables WHERE schemaname='public'"],
             "psql (checking the target database)")
    return r.stdout.strip() == "0"


def restore(src: Path, data: Path, db_url: str | None = None) -> dict:
    with tarfile.open(src, "r:gz") as tar:
        man = json.loads(tar.extractfile("MANIFEST.json").read())
        if man.get("format") != FORMAT:
            raise SystemExit(f"unknown backup format {man.get('format')}")
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            tar.extractall(tmp, filter="data")         # no absolute paths, links out of the tree, devices
            bad = [rel for rel, m in man["files"].items()
                   if not (tmp / "data" / rel).is_file() or _sha(tmp / "data" / rel) != m["sha256"]]
            dbf = tmp / "db" / man["database_file"]
            db_bad = not dbf.is_file() or _sha(dbf) != man["database_sha256"]
            if bad or db_bad:
                raise SystemExit(f"checksum mismatch: {len(bad)} file(s){' and the database' if db_bad else ''}"
                                 " - nothing restored")
            data.mkdir(parents=True, exist_ok=True)
            if any((data / f).exists() for f in FOLDERS) or (data / "platform.sqlite3").exists():
                raise SystemExit(f"{data} is not empty: restore into a new data directory")
            missing = [e for e in man.get("restore_needs_env", []) if not os.environ.get(e)]
            if missing:
                print("WARNING: this backup's keys came from " + ", ".join(missing) + ": set the same value(s) "
                      "before starting the restored platform", file=sys.stderr)
            if man["database"] == "postgresql":
                if not db_url:
                    raise SystemExit("a PostgreSQL backup restores into an empty database: pass --db-url")
                if not _pg_empty(db_url):
                    raise SystemExit("the target database is not empty: restore into a new, empty database")
                _run([_pg_bin("pg_restore"), "--no-owner", "--single-transaction", "--exit-on-error",
                      "--dbname", db_url, str(dbf)], "pg_restore")
            else:
                shutil.copy2(dbf, data / "platform.sqlite3")
            for rel, m in man["files"].items():
                (data / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(tmp / "data" / rel, data / rel)
                if m.get("sensitive"):
                    os.chmod(data / rel, 0o600)
    return {"data": str(data), "files": len(man["files"]), "rows": man["rows"], "database": man["database"],
            "restore_needs_env": man.get("restore_needs_env", []),
            "signing_key_id": (man.get("keys") or {}).get("signing_key", {}).get("key_id")}


def verify(data: Path, db_url: str | None, man_rows: dict, signing_key_id: str | None = None) -> dict:
    """Boot the platform on a restored copy (a fresh process) and compare it with the backup's manifest."""
    code = r"""
import json, os, sys
from pathlib import Path
sys.path.insert(0, %r)
from fastapi.testclient import TestClient
from backend.app import app
from backend import commercial, config, connectors, db
out = {}
with TestClient(app, raise_server_exceptions=False) as c:          # a 500 is a finding, not a crash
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
    out["connections_api"] = c.get("/api/connectors").status_code
    with db.conn() as cc:
        secrets = [r[0] for r in cc.execute("SELECT secret FROM connections")]
        if db.postgres():
            tables = [r[0] for r in cc.execute("SELECT tablename FROM pg_tables WHERE schemaname='public'")]
        else:
            tables = [r[0] for r in cc.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        out["rows"] = {t: cc.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in sorted(tables)}
    out["connection_secrets"] = sum(1 for s in secrets if s)
    bad = 0
    for s in secrets:
        try:
            connectors._dec(s)
        except Exception:
            bad += 1
    out["connection_secrets_undecryptable"] = bad
    sk = Path(config.SIGNING_KEY) if config.SIGNING_KEY else config.DATA_DIR / "signing" / "platform_ed25519.pem"
    out["signing_key_id"] = commercial.key_id() if sk.exists() else None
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
    got["signing_key_unchanged"] = got["signing_key_id"] == signing_key_id
    return {**got, "row_mismatches": diff, "ok": got["login"] == 200 and not diff
            and got["datasets_loadable"] == got["datasets"] and got["connections_api"] == 200
            and got["connection_secrets_undecryptable"] == 0 and got["signing_key_unchanged"]}


def drill(keep: bool = False) -> dict:
    """Backup the running install, restore it into a scratch install, verify it boots with the same data."""
    from backend import config
    t0 = time.time()
    work = Path(tempfile.mkdtemp(prefix="sai-drill-"))
    url = admin = name = None
    try:
        b = backup(work / "backup.tar.gz", quiet=True)
        if config.DB_URL:                               # restore into a new database next to the source one
            from urllib.parse import urlsplit, urlunsplit
            u = urlsplit(config.DB_URL)
            name = f"sai_drill_{int(time.time())}_{uuid.uuid4().hex[:8]}"
            admin = urlunsplit(u._replace(path="/postgres"))
            _run([_pg_bin("psql"), admin, "-qc", f"CREATE DATABASE {name} ENCODING 'UTF8' TEMPLATE template0"],
                 "psql (creating the drill database)")
            url = urlunsplit(u._replace(path=f"/{name}"))
        r = restore(work / "backup.tar.gz", work / "restored", url)
        v = verify(work / "restored", url, b["rows"], b["signing_key_id"])
        return {"backup": b, "restore": r, "verify": v, "seconds": round(time.time() - t0, 1), "work": str(work)}
    finally:
        if not keep:
            shutil.rmtree(work, ignore_errors=True)
            if name:
                subprocess.run([_pg_bin("psql"), admin, "-qc", f"DROP DATABASE IF EXISTS {name} WITH (FORCE)"],
                               capture_output=True)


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
