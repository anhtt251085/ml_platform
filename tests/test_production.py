# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Production readiness: PostgreSQL behind the same SQL (translation and migrations), object storage for datasets and
finished jobs (S3 API, moto), and the backup -> restore -> verify drill."""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))
os.environ.setdefault("SAI_PLATFORM_ADMIN_EMAIL", "admin@test.local")
os.environ.setdefault("SAI_PLATFORM_ADMIN_PASSWORD", "admin-pass-123")
sys.path.insert(0, str(ROOT))


# ---- PostgreSQL dialect ------------------------------------------------------------------------------------------
def test_sqlite_flavoured_sql_translates_to_postgresql():
    from backend import db
    t = db.translate("INSERT OR REPLACE INTO package_approvals (job_id, org_id, status) VALUES (?,?,?)")
    assert t == ("INSERT INTO package_approvals (job_id, org_id, status) VALUES (%s,%s,%s) ON CONFLICT (job_id) "
                 "DO UPDATE SET org_id=EXCLUDED.org_id, status=EXCLUDED.status")
    assert db.translate("SELECT 1 FROM job_logs WHERE line LIKE '%warning%' AND id=?") == \
        "SELECT 1 FROM job_logs WHERE line LIKE '%%warning%%' AND id=%s"
    with pytest.raises(ValueError):
        db.translate("INSERT OR REPLACE INTO nowhere (a) VALUES (?)")
    assert db.ddl("PRAGMA journal_mode=WAL") is None
    assert db.ddl("CREATE TABLE t (id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, n INTEGER DEFAULT 0)") == \
        "CREATE TABLE t (id BIGSERIAL PRIMARY KEY, ts DOUBLE PRECISION, n BIGINT DEFAULT 0)"
    r = db.Row((1, "a"), ["id", "name"])
    assert r[0] == 1 and r["name"] == "a" and dict(r) == {"id": 1, "name": "a"}
    assert db._params((True, 2, None)) == (1, 2, None)


def test_every_insert_or_replace_has_an_upsert_key():
    import re
    from backend import db
    for f in (ROOT / "backend").rglob("*.py"):
        for m in re.finditer(r"INSERT OR REPLACE INTO (\w+)", f.read_text()):
            assert m.group(1) in db.UPSERT_KEYS, f"{f.name}: {m.group(1)}"


@pytest.mark.skipif(not os.environ.get("SAI_TEST_PG_URL"), reason="set SAI_TEST_PG_URL=postgresql://.../postgres")
def test_postgresql_migrations_and_drill(monkeypatch):
    """Against a real server: migrations, the API on PostgreSQL, and a backup / restore drill into a new database."""
    import subprocess
    import time
    from urllib.parse import urlsplit, urlunsplit
    u = urlsplit(os.environ["SAI_TEST_PG_URL"])
    name = f"sai_t_{int(time.time())}"
    psql = shutil.which("psql") or "/usr/lib/postgresql/16/bin/psql"
    subprocess.run([psql, os.environ["SAI_TEST_PG_URL"], "-qc",
                    f"CREATE DATABASE {name} ENCODING 'UTF8' TEMPLATE template0"], check=True)
    url = urlunsplit(u._replace(path=f"/{name}"))
    data = tempfile.mkdtemp(prefix="saipg-")
    code = (f"import sys; sys.path.insert(0, {str(ROOT)!r}); sys.argv = ['backup.py', 'drill']; "
            "from fastapi.testclient import TestClient; from backend.app import app\n"
            "with TestClient(app) as c:\n"
            "    t = c.post('/api/auth/login', json={'email': 'admin@test.local', 'password': 'admin-pass-123'}).json()['token']\n"
            "    assert c.post('/api/datasets/demo', json={'template_id': 'bearing-fault', 'per_class': 10},"
            " headers={'Authorization': 'Bearer ' + t}).status_code == 200\n"
            "import runpy; runpy.run_path(%r, run_name='__main__')" % str(ROOT / "tools" / "backup.py"))
    env = {**os.environ, "SAI_PLATFORM_DB_URL": url, "SAI_PLATFORM_DATA": data, "SAI_PLATFORM_INPROC_WORKERS": "0"}
    r = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=900)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    assert '"ok": true' in r.stdout


# ---- object storage -----------------------------------------------------------------------------------------------
@pytest.fixture
def s3(monkeypatch):
    moto = pytest.importorskip("moto")
    pytest.importorskip("boto3")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("SAI_PLATFORM_S3_BUCKET", "sai-test")
    monkeypatch.setenv("SAI_PLATFORM_S3_PREFIX", "unit/")
    with moto.mock_aws():
        import boto3
        boto3.client("s3").create_bucket(Bucket="sai-test")
        yield boto3.client("s3")


def test_datasets_written_on_one_machine_load_on_another(s3):
    from backend import config, data, db
    db.init()
    X = np.random.default_rng(0).normal(size=(20, 2, 1, 32)).astype(np.float32)
    meta = data.save(X, np.arange(20) % 2, ["a", "b"], {"task": "classification", "name": "t", "licence": "synthetic"})
    keys = {o["Key"] for o in s3.list_objects_v2(Bucket="sai-test", Prefix="unit/datasets/")["Contents"]}
    assert f"unit/datasets/{meta['id']}/data.npz" in keys and f"unit/datasets/{meta['id']}/meta.json" in keys
    shutil.rmtree(config.DATA_DIR / "datasets" / meta["id"])            # another machine: not on its disk
    X2, y2, labels, m2 = data.load(meta["id"])
    assert np.array_equal(X2, X) and labels == ["a", "b"] and m2["id"] == meta["id"]
    from backend import store
    store.delete_dataset(meta["id"])
    assert "Contents" not in s3.list_objects_v2(Bucket="sai-test", Prefix=f"unit/datasets/{meta['id']}/")


def test_finished_job_files_reach_the_api_machine(s3):
    from backend import blobstore, config
    jid = "job_blobtest01"
    d = config.DATA_DIR / "jobs" / jid
    (d / "build").mkdir(parents=True)
    (d / "package.zip").write_bytes(b"PK..package")
    (d / "build" / "model.c").write_text("int x;")
    assert blobstore.sync_job(jid) == 2
    shutil.rmtree(d)
    assert blobstore.ensure_job(jid, finished=True) == 2
    assert (d / "package.zip").read_bytes() == b"PK..package" and (d / blobstore.SYNCED).exists()
    assert blobstore.ensure_job(jid, finished=True) == 0                # fetched once
    assert blobstore.delete_dir(d) == 2


# ---- backup / restore drill -----------------------------------------------------------------------------------------
@pytest.mark.skipif(bool(os.environ.get("SAI_PLATFORM_DB_URL")), reason="the SQLite drill (PostgreSQL: the drill test above)")
def test_backup_restore_drill_on_sqlite():
    from fastapi.testclient import TestClient

    from backend.app import app
    with TestClient(app) as c:
        t = c.post("/api/auth/login", json={"email": os.environ["SAI_PLATFORM_ADMIN_EMAIL"],
                                            "password": os.environ["SAI_PLATFORM_ADMIN_PASSWORD"]}).json()["token"]
        assert c.post("/api/datasets/demo", json={"template_id": "bearing-fault", "per_class": 10},
                      headers={"Authorization": f"Bearer {t}"}).status_code == 200
    sys.path.insert(0, str(ROOT / "tools"))
    import backup
    res = backup.drill()
    v = res["verify"]
    assert v["ok"], v
    assert v["datasets"] >= 1 and v["datasets_loadable"] == v["datasets"] and res["backup"]["files"] >= 2
    # a tampered backup is refused before anything is written
    work = Path(tempfile.mkdtemp())
    b = backup.backup(work / "b.tar.gz")
    import tarfile
    with tarfile.open(work / "b.tar.gz") as tar:
        members = [(m, tar.extractfile(m).read() if m.isfile() else None) for m in tar.getmembers()]
    with tarfile.open(work / "bad.tar.gz", "w:gz") as tar:
        import io
        for m, raw in members:
            if raw is not None and m.name.startswith("data/datasets/") and m.name.endswith("meta.json"):
                raw = raw + b" "
                m.size = len(raw)
            tar.addfile(m, io.BytesIO(raw) if raw is not None else None)
    with pytest.raises(SystemExit, match="checksum"):
        backup.restore(work / "bad.tar.gz", work / "r")
    assert not (work / "r" / "datasets").exists() and b["files"] >= 2


def test_concurrent_first_starts_create_the_defaults_once(tmp_path):
    """Several API processes starting at once on an empty install (load-test finding): one bootstrap, no crash."""
    import subprocess
    code = ("import sys; sys.path.insert(0, %r)\n"
            "from backend import auth, db\n"
            "db.init()\n"
            "with db.exclusive('bootstrap'):\n"
            "    auth.bootstrap()\n"
            "print('ok', len(auth.orgs()))\n") % str(ROOT)
    env = {**os.environ, "SAI_PLATFORM_DATA": str(tmp_path)}
    env.pop("SAI_PLATFORM_DB_URL", None)
    procs = [subprocess.Popen([sys.executable, "-c", code], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True) for _ in range(4)]
    outs = [p.communicate(timeout=120) for p in procs]
    assert all(p.returncode == 0 for p in procs), [o[1][-500:] for o in outs]
    assert all(o[0].strip() == "ok 1" for o in outs)
