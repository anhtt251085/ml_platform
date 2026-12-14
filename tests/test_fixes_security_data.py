# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Regression tests for the 2026-12-01 review: API security, connectors, approvals, auth and data ingest
(H4, H5, H11, M1-M6, M8, M21, M22, data #7, lows and improvements). None of these need the SAI compiler."""

from __future__ import annotations

import http.server
import io
import json
import os
import sys
import tempfile
import threading
import time
import uuid
import wave
import zipfile
from pathlib import Path

os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))
os.environ.setdefault("SAI_PLATFORM_ADMIN_EMAIL", "admin@test.local")
os.environ.setdefault("SAI_PLATFORM_ADMIN_PASSWORD", "admin-pass-123")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from backend import (approvals, auth, commercial, config, connectors, data, db, inference, insight,  # noqa: E402
                     recordings, vpc)

db.init()
ROOT = Path(__file__).resolve().parents[1]


def _client():
    from fastapi.testclient import TestClient

    from backend.app import app
    return TestClient(app)


def _h(c, email, pw):
    r = c.post("/api/auth/login", json={"email": email, "password": pw})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['token']}"}


def _admin(c):
    return _h(c, os.environ["SAI_PLATFORM_ADMIN_EMAIL"], os.environ["SAI_PLATFORM_ADMIN_PASSWORD"])


def _org(c, ah, tier="professional", roles=("engineer", "researcher", "manager", "admin")):
    name = f"Fix{uuid.uuid4().hex[:6]}"
    org = c.post("/api/admin/orgs", headers=ah, json={"name": name, "tier": tier}).json()
    hs, ids = {}, {}
    for role in roles:
        email = f"{role}-{uuid.uuid4().hex[:6]}@{name.lower()}.test"
        r = c.post("/api/admin/users", headers=ah, json={"email": email, "name": role.title(), "role": role,
                                                         "password": "password-123", "org_id": org["id"]})
        assert r.status_code == 200, r.text
        hs[role], ids[role] = _h(c, email, "password-123"), r.json()["id"]
    return org, hs, ids


def _job_row(org_id, kind="train", params=None, result=None, status="succeeded"):
    jid = "job_" + uuid.uuid4().hex[:10]
    with db.conn() as c:
        c.execute("INSERT INTO jobs (id, kind, project_id, status, stage, progress, stages, result, error, params,"
                  " created, updated, org_id, user_id, priority, attempts, cancel_requested)"
                  " VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,0,0)",
                  (jid, kind, None, status, "done", 1.0, "[]", db.j(result or {}), None, db.j(params or {}),
                   db.now(), db.now(), org_id, None, 0))
    d = config.DATA_DIR / "jobs" / jid
    d.mkdir(parents=True, exist_ok=True)
    return jid, d


def _csv(n=4000, fs=1000.0, segment=False):
    t = np.arange(n) / fs
    lines = ["time,acc_x,acc_y,acc_z,label" + (",segment" if segment else "")]
    for i in range(n):
        v = np.sin(2 * np.pi * 30 * t[i]) + 0.01 * (i % 7)
        lab = "normal" if (i // 500) % 2 == 0 else "ball"
        lines.append(f"{t[i]:.6f},{v:.5f},{0.5 * v:.5f},{0.2 * v:.5f},{lab}" + (f",r{i // 1000}" if segment else ""))
    return ("\n".join(lines) + "\n").encode()


def _tpl(tid="bearing-fault"):
    from backend import store
    return store.template(tid)


# ---- H4: connection secrets bound to their endpoint; editing needs an org admin or the creator ---------------------
def test_endpoint_change_drops_the_stored_secret_and_editing_needs_admin_or_creator():
    with _client() as c:
        ah = _admin(c)
        org, hs, ids = _org(c, ah)
        con = c.post("/api/connectors", headers=hs["engineer"], json={"kind": "influxdb", "name": "plant influx",
                     "config": {"url": "https://influx.example.com", "org": "acme", "bucket": "b"},
                     "secrets": {"token": "influx-token"}}).json()
        cid = con["id"]
        assert con["secrets_set"] == ["token"] and con["created_by"] == ids["engineer"]
        # a non-admin who did not create it cannot edit or delete it
        for role in ("researcher", "manager"):
            r = c.put(f"/api/connectors/{cid}", headers=hs[role], json={"config": {**con["config"], "bucket": "x"}})
            assert r.status_code == 403
            assert c.delete(f"/api/connectors/{cid}", headers=hs[role]).status_code == 403
        # pointing it elsewhere without re-entering the token is refused: the token is never sent to the new host
        r = c.put(f"/api/connectors/{cid}", headers=hs["engineer"],
                  json={"config": {**con["config"], "url": "https://attacker.example.net"}})
        assert r.status_code == 400 and "enter the secrets again" in r.text and "url" in r.text
        assert connectors._full(cid)[1]["url"] == "https://influx.example.com"
        # a non-endpoint change keeps it; an endpoint change with the new token replaces it
        r = c.put(f"/api/connectors/{cid}", headers=hs["admin"], json={"config": {**con["config"], "bucket": "b2"}})
        assert r.status_code == 200 and r.json()["secrets_set"] == ["token"]
        r = c.put(f"/api/connectors/{cid}", headers=hs["engineer"], json={
            "config": {**con["config"], "url": "https://influx2.example.com"}, "secrets": {"token": "new-token"}})
        assert r.status_code == 200
        kind, cfg, sec = connectors._full(cid)
        assert cfg["url"] == "https://influx2.example.com" and sec == {"token": "new-token"}
        # the S3 bucket is part of the host name: it is validated and counts as an endpoint field
        s3 = c.post("/api/connectors", headers=hs["admin"], json={"kind": "s3", "name": "b", "config": {
            "bucket": "acme", "access_key": "AK"}, "secrets": {"secret_key": "sk"}}).json()
        bad = c.put(f"/api/connectors/{s3['id']}", headers=hs["admin"],
                    json={"config": {**s3["config"], "bucket": "evil.com/"}})
        assert bad.status_code == 400
        moved = c.put(f"/api/connectors/{s3['id']}", headers=hs["admin"],
                      json={"config": {**s3["config"], "bucket": "other-bucket"}})
        assert moved.status_code == 400 and "secret_key" in moved.text
        assert c.delete(f"/api/connectors/{s3['id']}", headers=hs["admin"]).status_code == 200
        assert c.delete(f"/api/connectors/{cid}", headers=hs["engineer"]).status_code == 200


def test_vpc_worker_local_secrets_are_pinned_to_their_endpoint():
    sys.path.insert(0, str(ROOT / "tools"))
    try:
        import vpc_worker
    finally:
        sys.path.remove(str(ROOT / "tools"))
    cfg = {"endpoint": "http://minio.plant:9000", "bucket": "sensors", "region": "", "access_key": "k"}
    table = {"old": {"secret_key": "s"},
             "plant": {"endpoint": "http://MINIO.plant:9000/", "bucket": "sensors", "secret_key": "s"},
             "db": {"host": "db.plant", "port": 5432, "password": "pw"}}
    with pytest.raises(vpc_worker.PinError, match='not pinned.*"endpoint"'):          # written before pins existed
        vpc_worker.secrets_for("old", table, "s3", cfg)
    assert vpc_worker.secrets_for("plant", table, "s3", cfg) == {"secret_key": "s"}
    with pytest.raises(vpc_worker.PinError, match="refused"):                           # someone moved the connection
        vpc_worker.secrets_for("plant", table, "s3", {**cfg, "endpoint": "https://attacker.example"})
    with pytest.raises(vpc_worker.PinError):
        vpc_worker.secrets_for("plant", table, "s3", {**cfg, "bucket": "other"})
    assert vpc_worker.secrets_for("db", table, "postgres", {"host": "db.plant", "port": 5432}) == {"password": "pw"}
    with pytest.raises(vpc_worker.PinError):
        vpc_worker.secrets_for("db", table, "postgres", {"host": "db.plant", "port": 6543})
    assert vpc_worker.secrets_for("none", table, "s3", cfg) == {}                       # nothing secret to protect
    task = {"kind": "test", "payload": {}, "connection": {"name": "plant", "kind": "s3",
                                                          "config": {**cfg, "endpoint": "https://elsewhere"}}}
    with pytest.raises(vpc_worker.PinError):                                            # handle() refuses the task
        vpc_worker.handle(task, table)


# ---- H5 / M22: forecasting series --------------------------------------------------------------------------------
def test_series_demo_sizes_are_clamped_before_generating():
    with _client() as c:
        ah = _admin(c)
        t0 = time.time()
        r = c.post("/api/datasets/series-demo", headers=ah, json={"series": 3, "length": 2_000_000_000, "season": 0})
        assert r.status_code == 200, r.text
        d = r.json()
        assert d["n"] <= data.MAX_SERIES_POINTS and d["n_series"] == 3 and d["season_hint"] >= 1
        assert time.time() - t0 < 60
        r = c.post("/api/datasets/series-demo", headers=ah, json={"series": 10 ** 9, "length": 10 ** 9})
        assert r.status_code == 200 and r.json()["n"] <= data.MAX_SERIES_POINTS


def test_duplicate_timestamps_check_is_vectorised_and_counts_first():
    n_series, n = 3000, 60
    s = np.repeat([f"s{i}" for i in range(n_series)], n)
    t = np.tile(np.arange(n, dtype=float), n_series)
    t[5::n * 7] = t[4::n * 7]                          # every 7th series repeats a time stamp
    t0 = time.time()
    with pytest.raises(data.DataError, match=f"{len(range(0, n_series, 7))} series have repeated time stamps"):
        data.save_series(s, t, np.ones(len(t)), {"name": "d", "licence": "synthetic"})
    assert time.time() - t0 < 5
    with pytest.raises(data.DataError, match="only 3 points"):        # count check first
        data.save_series(np.array(["a"] * 3 + ["b"] * 9), np.array([0, 0, 1] + list(range(9)), float),
                         np.ones(12), {"name": "d"})


# ---- H11: CSV without a segment column ------------------------------------------------------------------------------
def test_csv_without_segment_groups_overlapping_windows_in_blocks():
    meta = data.from_csv_bytes(_csv(), _tpl(), "one.csv", window=128, hop=64, licence="proprietary")
    groups = data.load_groups(meta["id"])
    starts = np.arange(len(groups)) * 64
    assert len(set(groups.tolist())) < len(groups) // 4                 # not one group per window
    assert len(set(groups.tolist())) >= 3
    block = data.BLOCK_WINDOWS * 128
    for g in set(groups.tolist()):
        s = starts[groups == g]
        assert s.min() // block == s.max() // block                        # contiguous blocks
    # windows of different groups share samples only at a block edge
    leaks = sum(1 for i in range(len(starts)) for j in range(i + 1, min(i + 3, len(starts)))
                if groups[i] != groups[j] and starts[j] < starts[i] + 128)
    assert leaks <= len(set(groups.tolist()))
    assert any("no segment column" in w for w in meta["warnings"])
    with_seg = data.from_csv_bytes(_csv(segment=True), _tpl(), "seg.csv", window=128, hop=64, licence="proprietary")
    assert set(data.load_groups(with_seg["id"]).tolist()) == {"r0", "r1", "r2", "r3"}
    assert not any("no segment column" in w for w in with_seg["warnings"])


# ---- M6: memory caps ---------------------------------------------------------------------------------------------
def test_csv_windowing_checks_hop_and_size_before_building(monkeypatch):
    with pytest.raises(data.DataError, match="hop must be at least 16"):
        data.from_csv_bytes(_csv(), _tpl(), "a.csv", window=128, hop=1)
    monkeypatch.setattr(data, "MAX_VALUES", 10_000)
    with pytest.raises(data.DataError, match="values"):
        data.from_csv_bytes(_csv(), _tpl(), "a.csv", window=128, hop=64)


def test_npz_and_wav_zip_guards(monkeypatch):
    monkeypatch.setattr(data, "MAX_VALUES", 100_000)
    buf = io.BytesIO()                       # 90k values (within the count) but 720 kB decoded as float64
    np.savez_compressed(buf, X=np.zeros((1000, 90), np.float64), y=np.zeros(1000, np.int8))
    with pytest.raises(data.DataError, match="too large"):
        data.from_npz_bytes(buf.getvalue(), _tpl(), "x.npz")
    monkeypatch.setattr(data, "MAX_VALUES", 1000)
    fe_tpl = {"id": "kws", "task": "classification", "frontend": {"raw_length": 200, "sample_rate": 16000}}
    zb = io.BytesIO()
    with zipfile.ZipFile(zb, "w") as z:
        for i in range(6):                                              # 6 x 200 samples > 1000 values
            w = io.BytesIO()
            with wave.open(w, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16000)
                wf.writeframes(b"\0\0" * 200)
            z.writestr(f"yes/{i}.wav", w.getvalue())
    with pytest.raises(data.DataError, match="WAV files"):
        data.from_wav_zip(zb.getvalue(), fe_tpl, "w.zip")


class _Big(http.server.BaseHTTPRequestHandler):
    size = 3_000_000

    def do_GET(self):
        self.send_response(200)
        self.send_header("Content-Length", str(self.size))
        self.end_headers()
        chunk = b"x" * 65536
        left = self.size
        while left > 0:
            self.wfile.write(chunk[:left])
            left -= 65536

    def log_message(self, *a):
        pass


def test_connector_downloads_stream_to_a_file(monkeypatch, tmp_path):
    monkeypatch.setenv("SAI_PLATFORM_ALLOW_PRIVATE_CONNECTORS", "1")
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Big)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_port}/obj"
        st, _, raw = connectors.https("GET", url, dest=tmp_path / "o.bin")
        assert st == 200 and raw == b"" and (tmp_path / "o.bin").stat().st_size == _Big.size
        with pytest.raises(connectors.ConnectorError, match="too large"):
            connectors.https("GET", url, dest=tmp_path / "p.bin", limit=1_000_000)
        assert not (tmp_path / "p.bin").exists()
        with pytest.raises(connectors.ConnectorError, match="too large"):          # in-memory reads are capped too
            connectors.https("GET", url, limit=1_000_000)
    finally:
        srv.shutdown()


def test_large_connector_object_becomes_an_ingest_job(monkeypatch):
    def fake_https(method, url, headers=None, body=None, limit=0, dest=None):
        if dest is not None:
            dest.write_bytes(_csv())
            return 200, {}, b""
        return 200, {}, b"<ListBucketResult/>"

    monkeypatch.setattr(connectors, "https", fake_https)
    monkeypatch.setattr(config, "INLINE_INGEST_BYTES", 1000)
    with _client() as c:
        ah = _admin(c)
        con = c.post("/api/connectors", headers=ah, json={"kind": "s3", "name": "big", "config": {
            "bucket": "acme", "access_key": "AK"}, "secrets": {"secret_key": "sk"}}).json()
        r = c.post(f"/api/connectors/{con['id']}/import", headers=ah,
                   json={"key": "big/run.csv", "template_id": "bearing-fault", "licence": "proprietary"})
        assert r.status_code == 202 and r.json()["job"]["id"]
        j = c.get(f"/api/jobs/{r.json()['job']['id']}", headers=ah).json()
        assert j["kind"] == "ingest" and "path" not in j["params"]                       # no server path shown
        listed = [x for x in c.get("/api/jobs?kind=ingest", headers=ah).json() if x["id"] == j["id"]]
        assert listed and "path" not in listed[0]["params"]
        for _ in range(200):                                        # the in-process worker parses it
            j = c.get(f"/api/jobs/{j['id']}", headers=ah).json()
            if j["status"] in ("succeeded", "failed"):
                break
            time.sleep(0.1)
        if j["status"] == "succeeded":
            assert j["result"]["dataset"]["source"] == "connector:s3"
        c.delete(f"/api/connectors/{con['id']}", headers=ah)


def test_vpc_file_upload_checks_content_length_first(monkeypatch):
    with _client() as c:
        ah = _admin(c)
        org = c.get("/api/me", headers=ah).json()["org_id"]
        con = c.post("/api/connectors", headers=ah, json={"kind": "azure", "name": f"vpc-{uuid.uuid4().hex[:4]}",
                     "config": {"account": "plantstore", "container": "c", "via_worker": True}}).json()
        w, tok = vpc.create_worker(org, "size test")
        t = vpc.submit(org, con["id"], "import", {"options": {"key": "a.csv", "template_id": "bearing-fault"},
                                                  "user": {"id": "x", "org_id": org}})
        claimed = None
        for _ in range(20):                                    # older queued tasks of this org may come first
            got = vpc.claim({"id": w["id"], "org_id": org})
            if not got:
                break
            if got["id"] == t["id"]:
                claimed = got
                break
            vpc.finish(got["id"], False, error="test cleanup")
        assert claimed
        monkeypatch.setattr(config, "MAX_UPLOAD_BYTES", 100)
        r = c.post(f"/api/vpc/tasks/{t['id']}/file", content=b"x" * 500,
                   headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/octet-stream"})
        assert r.status_code == 413 and vpc.get(t["id"])["status"] == "failed"
        vpc.disable_worker(w["id"])


# ---- M5: VPC-worker waits do not hold threads; per-user cap ---------------------------------------------------------
def test_via_worker_calls_wait_asynchronously_with_a_per_user_cap(monkeypatch):
    from backend.api import connectors_api
    with _client() as c:
        ah = _admin(c)
        me = c.get("/api/me", headers=ah).json()
        con = c.post("/api/connectors", headers=ah, json={"kind": "azure", "name": f"wait-{uuid.uuid4().hex[:4]}",
                     "config": {"account": "plantstore", "container": "c", "via_worker": True}}).json()
        monkeypatch.setattr(vpc, "WAIT_S", 0.3)
        r = c.post(f"/api/connectors/{con['id']}/test", headers=ah)
        assert r.status_code == 202 and r.json()["pending"] and r.json()["task"]
        assert c.get(f"/api/vpc/tasks/{r.json()['task']}", headers=ah).json()["status"] == "queued"
        # the user already has the maximum number of waits: answered at once (202 + task to poll)
        monkeypatch.setattr(vpc, "WAIT_S", 30)
        connectors_api._WAITS[me["id"]] = connectors_api.MAX_WAITS_PER_USER
        try:
            t0 = time.time()
            r = c.get(f"/api/connectors/{con['id']}/browse", headers=ah)
            assert r.status_code == 202 and time.time() - t0 < 10
        finally:
            connectors_api._WAITS.pop(me["id"], None)
        with db.conn() as cx:
            cx.execute("UPDATE vpc_tasks SET status='failed' WHERE connection_id=?", (con["id"],))
        c.delete(f"/api/connectors/{con['id']}", headers=ah)


# ---- M4: PostgreSQL connects to the checked address ------------------------------------------------------------------
def test_postgres_connects_to_the_checked_address(monkeypatch):
    seen = {}

    class _Cur:
        description = [type("D", (), {"name": "ok"})()]

        def execute(self, q):
            pass

        rows = [(1,)]

        def fetchmany(self, n):                 # a server-side cursor: batches until empty
            out, self.rows = self.rows[:n], self.rows[n:]
            return out

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _Con:
        read_only = False

        def cursor(self, name=None):
            seen["cursor_name"] = name
            return _Cur()

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _Psy:
        Error = Exception

        @staticmethod
        def connect(**kw):
            seen.update(kw)
            return _Con()

    monkeypatch.setitem(sys.modules, "psycopg", _Psy)
    monkeypatch.setattr(connectors, "_resolve", lambda host, port: "93.184.216.34")
    out = connectors.query_with("postgres", {"host": "db.example.com", "port": 5432, "database": "d", "user": "u",
                                             "sslmode": "require"}, {"password": "pw"}, "SELECT 1 AS ok")
    assert out.decode().splitlines() == ["ok", "1"]
    assert seen["hostaddr"] == "93.184.216.34" and seen["host"] == "db.example.com"
    assert seen["cursor_name"]                   # rows are streamed, never fetched whole before the limit


# ---- M8: keys in multi-machine mode; race-free key file --------------------------------------------------------------
def test_keys_are_required_with_several_machines(monkeypatch, tmp_path):
    monkeypatch.delenv("SAI_PLATFORM_SECRET_KEY", raising=False)
    monkeypatch.setattr(config, "DATA_DIR", tmp_path)
    keys = []

    def make():
        keys.append(connectors._fernet())
    ths = [threading.Thread(target=make) for _ in range(8)]
    [t.start() for t in ths]
    [t.join() for t in ths]
    token = keys[0].encrypt(b"same key")                 # public API only: every thread got the same key
    assert len(keys) == 8 and all(k.decrypt(token) == b"same key" for k in keys)
    assert (tmp_path / "secret.key").stat().st_mode & 0o777 == 0o600
    monkeypatch.setenv("SAI_PLATFORM_S3_BUCKET", "shared-bucket")
    with pytest.raises(connectors.ConnectorError, match="SAI_PLATFORM_SECRET_KEY"):
        connectors._enc({"x": "y"})
    monkeypatch.setattr(config, "SIGNING_KEY", "")
    with pytest.raises(RuntimeError, match="SAI_PLATFORM_SIGNING_KEY"):
        commercial._key()
    from cryptography.fernet import Fernet
    monkeypatch.setenv("SAI_PLATFORM_SECRET_KEY", Fernet.generate_key().decode())
    assert connectors._dec(connectors._enc({"x": "y"})) == {"x": "y"}


# ---- M1: dataset licence from recordings ---------------------------------------------------------------------------
def test_dataset_licence_is_never_more_permissive_than_its_recordings():
    L = recordings.dataset_licence
    assert L([{"licence": "cc-by-nc"}]) == "cc-by-nc"
    assert L([{"licence": "cc0"}, {"licence": "proprietary"}]) == "proprietary"
    assert L([{"licence": "cc-by-4.0"}, {"licence": "odc-by"}]) == "unknown"          # different terms, same rank
    assert L([{"licence": "proprietary"}, {"licence": "research-only"}]) == "research-only"
    with pytest.raises(data.DataError, match="cannot be proprietary"):
        L([{"licence": "cc-by-nc"}], "proprietary")
    with pytest.raises(data.DataError):
        L([{"licence": "cc-by-4.0"}], "proprietary")                                 # same rank, other terms
    assert L([{"licence": "proprietary"}], "research-only") == "research-only"        # more restrictive: fine
    assert set(recordings.LICENCE_RANK) == set(data.LICENCES)
    with _client() as c:
        ah = _admin(c)
        r = c.post("/api/recordings/upload", headers=ah, files={"file": ("x.csv", _csv())}).json()
        assert r["licence"] == "unknown"                                               # upload default
        nc = c.post("/api/recordings/upload", headers=ah, files={"file": ("x.csv", _csv())},
                    data={"licence": "cc-by-nc"}).json()
        s = c.put(f"/api/recordings/{nc['id']}/spans", headers=ah,
                  json={"spans": [{"start": 0, "end": 2000, "label": "normal"},
                                  {"start": 2000, "end": 4000, "label": "ball"}]})
        assert s.status_code == 200
        bad = c.post("/api/recordings/dataset", headers=ah, json={"recording_ids": [nc["id"]],
                     "template_id": "bearing-fault", "hop": 64, "licence": "proprietary"})
        assert bad.status_code == 400 and "cc-by-nc" in bad.text
        ok = c.post("/api/recordings/dataset", headers=ah, json={"recording_ids": [nc["id"]],
                    "template_id": "bearing-fault", "hop": 64}).json()
        assert ok["licence"] == "cc-by-nc" and ok["commercial_use"] is False


# ---- M2 / M3 / approvals ---------------------------------------------------------------------------------------------
def test_forecaster_download_follows_the_plan_and_report_is_free():
    with _client() as c:
        ah = _admin(c)
        free, hf, _ = _org(c, ah, tier="free", roles=("researcher",))
        pro, hp, _ = _org(c, ah, roles=("researcher", "manager"))
        for org, h, code in ((free, hf, 402), (pro, hp, 403)):
            jid, d = _job_row(org["id"], "automl", {"dataset_id": "ds_x"})
            (d / "package.zip").write_bytes(b"PK-forecaster")
            r = c.get(f"/api/automl/studies/{jid}/c-package.zip", headers=h["researcher"])
            assert r.status_code == code, r.text
        # report.json is free to view (its content is GET /api/jobs/{id}); the package stays gated
        jid, d = _job_row(pro["id"], "train", {"name": "p"}, {"selected": {}})
        (d / "report.json").write_text('{"ok": 1}')
        (d / "package.zip").write_bytes(b"PK")
        assert "report.json" not in approvals.GATED
        assert c.get(f"/api/jobs/{jid}/download/report.json", headers=hp["researcher"]).status_code == 200
        assert c.get(f"/api/jobs/{jid}/download/package.zip", headers=hp["researcher"]).status_code == 403


def test_approval_decisions_are_atomic_and_history_is_indexed(monkeypatch):
    with _client() as c:
        ah = _admin(c)
        org, hs, ids = _org(c, ah, roles=("engineer", "manager", "admin"))
        jid, d = _job_row(org["id"], "train", {"name": "p"}, {"selected": {}})
        (d / "package.zip").write_bytes(b"PK")
        assert c.post(f"/api/packages/{jid}/request", headers=hs["engineer"], json={"note": "go"}).status_code == 200
        job = {"id": jid, "org_id": org["id"], "kind": "train", "status": "succeeded"}
        stale = approvals.get(jid)                                 # what a second manager read a moment ago
        approvals.decide({"id": ids["admin"], "org_id": org["id"]}, job, True, "ok")
        monkeypatch.setattr(approvals, "get", lambda j: stale if j == jid else {})
        with pytest.raises(approvals.ApprovalError) as e:
            approvals.decide({"id": ids["manager"], "org_id": org["id"]}, job, False, "no")
        assert e.value.status == 409
        monkeypatch.undo()
        assert approvals.get(jid)["status"] == "approved" and approvals.get(jid)["decided_by"] == ids["admin"]
        stale = approvals.get(jid)
        approvals.revoke({"id": ids["admin"], "org_id": org["id"]}, job, "bug")
        monkeypatch.setattr(approvals, "get", lambda j: stale)
        with pytest.raises(approvals.ApprovalError) as e:
            approvals.revoke({"id": ids["manager"], "org_id": org["id"]}, job, "again")
        assert e.value.status == 409
        monkeypatch.undo()
        hist = c.get(f"/api/packages/{jid}", headers=hs["engineer"]).json()["history"]
        assert [h["action"] for h in hist] == ["package_revoked", "package_approved", "package_requested"]
        assert all(h["target"] == jid for h in hist)
        if not db.postgres():                     # the query plan uses the index (SQLite's EXPLAIN syntax)
            with db.conn() as cx:
                plan = " ".join(str(tuple(r)) for r in cx.execute(
                    "EXPLAIN QUERY PLAN SELECT * FROM audit WHERE target=? ORDER BY ts DESC", (jid,)))
            assert "audit_target_i" in plan


# ---- AutoML plan quotas -------------------------------------------------------------------------------------------
def test_automl_studies_have_plan_quotas_and_budget_clamps():
    with _client() as c:
        ah = _admin(c)
        free, _, ids = _org(c, ah, tier="free", roles=("researcher",))
        u = {"id": ids["researcher"], "org_id": free["id"], "org": {"tier": "free"}, "staff": False}
        assert commercial.automl_bounds(u, None, None, [1, 2, 3]) == (20, 15.0, [1])
        assert commercial.automl_bounds(u, 500, 600, None) == (20, 15.0, [17])
        assert commercial.automl_bounds(u, 5, 2, [4]) == (5, 2.0, [4])
        staff = {"org": {"tier": "free"}, "staff": True}
        assert commercial.automl_bounds(staff, 500, None, [1, 2]) == (500, None, [1, 2])
        commercial.check_automl(u)
        for _ in range(3):
            _job_row(free["id"], "automl", {"dataset_id": "ds_x"}, status="failed")
        with pytest.raises(Exception) as e:
            commercial.check_automl(u)
        assert getattr(e.value, "status_code", None) == 402


# ---- M21 / data #7: drift check and raw channels with a front end -----------------------------------------------------
def test_drift_check_treats_inputs_as_front_end_features(monkeypatch):
    X = np.random.default_rng(0).normal(size=(60, 1, 4, 8)).astype(np.float32)
    meta = data.save(X, np.arange(60) % 2, ["a", "b"], {"task": "classification", "name": "fe", "licence": "synthetic"})
    calls = []

    class _M:
        task, labels = "classification", ["a", "b"]

        def predict_proba(self, Xp, features_ready=False):
            calls.append(features_ready)
            assert list(Xp.shape[1:]) == [1, 4, 8]
            p = np.full((len(Xp), 2), 0.5)
            p[:, 0] += 0.1
            return p

    monkeypatch.setattr(insight, "_model", lambda jid: _M())
    jid = "job_" + uuid.uuid4().hex[:10]
    out = insight.check({"id": jid, "result": {}, "params": {"dataset_id": meta["id"]}}, X[:40], "t")
    assert calls == [True, True] and out["predictions"]["psi"] >= 0


def test_raw_channels_come_from_the_front_end():
    assert inference.raw_channels([1, 1, 840], {"type": "minirocket", "channels": 3, "raw_length": 256}) == 3
    assert inference.raw_channels([1, 49, 10], {"type": "mfcc", "raw_length": 16000}) == 1
    assert inference.raw_channels([3, 1, 64], {"type": "band_energy", "raw_length": 256}) == 3
    assert inference.raw_channels([4, 1, 128], None) == 4
    rec = {"channels": ["a", "b"]}
    with pytest.raises(ValueError, match="reads 3 channels"):
        insight.windows_from_recording(rec, [1, 1, 840], {"type": "minirocket", "channels": 3, "raw_length": 256})


# ---- lows: sign-in throttle -----------------------------------------------------------------------------------------
def test_login_throttle_is_per_account_and_client_and_in_the_database(monkeypatch):
    email = f"victim-{uuid.uuid4().hex[:6]}@t.test"
    auth.create_user(auth.PLATFORM_ORG, email, "V", "engineer", "right-password")
    for _ in range(auth.FAIL_MAX):
        with pytest.raises(PermissionError, match="wrong"):
            auth.verify_password(email, "nope", "10.0.0.66")
    with pytest.raises(PermissionError, match="too many"):
        auth.verify_password(email, "right-password", "10.0.0.66")
    assert auth.verify_password(email, "right-password", "10.0.0.7")["email"] == email   # the victim is not locked out
    with db.conn() as c:                                       # shared by every process: rows in the database
        assert c.execute("SELECT COUNT(*) FROM login_failures WHERE key=?",
                         (auth._fail_key(email, "10.0.0.66"),)).fetchone()[0] == auth.FAIL_MAX
    n = []
    real = auth.check_pw
    monkeypatch.setattr(auth, "check_pw", lambda pw, h: n.append(h) or real(pw, h))
    with pytest.raises(PermissionError):
        auth.verify_password(f"nobody-{uuid.uuid4().hex[:6]}@t.test", "x", "10.0.0.9")
    assert len(n) == 1                                         # unknown users cost one scrypt as well


# ---- lows: object storage version check ------------------------------------------------------------------------------
def test_files_added_to_a_finished_job_reach_other_machines(monkeypatch, tmp_path):
    moto = pytest.importorskip("moto")
    pytest.importorskip("boto3")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    monkeypatch.setenv("AWS_DEFAULT_REGION", "us-east-1")
    monkeypatch.setenv("SAI_PLATFORM_S3_BUCKET", "sai-fix")
    monkeypatch.setenv("SAI_PLATFORM_S3_PREFIX", "fix/")
    from backend import blobstore
    writer, api = tmp_path / "writer", tmp_path / "api"            # two machines' data directories
    jid = "job_blobfix01"
    with moto.mock_aws():
        import boto3
        boto3.client("s3").create_bucket(Bucket="sai-fix")
        blobstore._READY.clear()
        monkeypatch.setattr(config, "DATA_DIR", writer)
        (writer / "jobs" / jid).mkdir(parents=True)
        (writer / "jobs" / jid / "report.json").write_text("{}")
        assert blobstore.sync_job(jid) == 1
        monkeypatch.setattr(config, "DATA_DIR", api)
        assert blobstore.ensure_job(jid, finished=True) == 1
        assert blobstore.ensure_job(jid, finished=True) == 0       # one small version read, nothing to fetch
        # later the writer adds a package to the finished job (forecaster package) and rewrites the report
        monkeypatch.setattr(config, "DATA_DIR", writer)
        (writer / "jobs" / jid / "package.zip").write_bytes(b"PK")
        (writer / "jobs" / jid / "report.json").write_text('{"v": 2}')
        assert blobstore.sync_job(jid) == 2
        monkeypatch.setattr(config, "DATA_DIR", api)
        assert blobstore.ensure_job(jid, finished=True) == 2       # the new file and the changed one
        assert (api / "jobs" / jid / "package.zip").read_bytes() == b"PK"
        assert (api / "jobs" / jid / "report.json").read_text() == '{"v": 2}'
        assert blobstore.ensure_job(jid, finished=True) == 0
        assert blobstore.delete_dir(api / "jobs" / jid) == 2
