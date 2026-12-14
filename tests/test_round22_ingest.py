# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Round 22: dataset ingest and connectors robust for a multi-tenant SaaS. Hostile CSV / NPZ / ZIP files fail fast
with a typed DataError (no OOM, no hang, no raw traceback), datasets appear atomically, ids never reach a path,
connectors never reach internal addresses, never hang on a dripping server and never echo a secret, the PostgreSQL
connector streams its rows, object-storage sync never writes outside a folder or a half file, generators are capped.
None of these need the SAI compiler."""

from __future__ import annotations

import http.server
import io
import json
import os
import socket
import subprocess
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

from backend import blobstore, config, connectors, data, db, physics, synth  # noqa: E402

db.init()
ROOT = Path(__file__).resolve().parents[1]
TPL = {"id": "t-r22", "task": "classification", "name": "r22", "labels": ["a", "b"],
       "input": {"kind": "series", "channels": 1}}


def _csv(n=400, labels=("a", "b")):
    return ("v,label\n" + "".join(f"{(i * 7) % 11},{labels[(i // 50) % len(labels)]}\n" for i in range(n))).encode()


def _npz(**arrays) -> bytes:
    b = io.BytesIO()
    np.savez(b, **arrays)
    return b.getvalue()


def _npy_header(shape, descr="<f8") -> bytes:
    h = io.BytesIO()
    np.lib.format.write_array_header_1_0(h, {"descr": descr, "fortran_order": False, "shape": shape})
    return h.getvalue()


def _ds_dirs() -> set:
    d = config.DATA_DIR / "datasets"
    return {p.name for p in d.iterdir()} if d.exists() else set()


# ---- CSV -------------------------------------------------------------------------------------------------------------
def test_csv_hostile_shapes_fail_fast_with_a_typed_error():
    cases = {
        "field larger": b"v,label\n1," + b"x" * 200_000 + b"\n" + b"1,a\n" * 40,
        "longer than": b"v,label\n" + b"1" * (data.MAX_LINE_CHARS + 10) + b"\n",
        "columns": b",".join([b"c"] * (data.MAX_COLUMNS + 1)) + b"\n1\n2\n3\n",
    }
    for match, raw in cases.items():
        with pytest.raises(data.DataError, match=match):
            data.from_csv_bytes(raw, TPL, "x.csv", window=8, hop=4)
    for bad in ([1, 2], "label", {"label": ["v"]}, {"label": "label", "channels": "v"},
                {"label": "label", "channels": [1]}):
        with pytest.raises(data.DataError, match="mapping"):
            data.from_csv_bytes(_csv(), TPL, "x.csv", window=8, hop=4, mapping=bad)


def test_csv_blank_lines_are_skipped_and_a_path_parses_like_bytes(tmp_path):
    raw = _csv().replace(b"\n", b"\n\n", 3) + b"\n\n"
    m1 = data.from_csv_bytes(raw, TPL, "x.csv", window=8, hop=8)
    f = tmp_path / "up.csv"
    f.write_bytes(raw)
    m2 = data.ingest_bytes(f, "x.csv", TPL, window=8, hop=8)
    assert m1["n"] == m2["n"] == 50 and m1["labels"] == m2["labels"] == ["a", "b"]
    assert data.csv_preview(f)["guess"]["label"] == "label"


def test_csv_with_a_label_per_row_is_refused_quickly_not_quadratically():
    n = 60_000                     # used to take ~30 s (labels.index per window); 1M rows would take hours
    raw = ("v,label\n" + "".join(f"{i % 7},l{i}\n" for i in range(n))).encode()
    t = time.time()
    with pytest.raises(data.DataError, match="classes"):
        data.from_csv_bytes(raw, TPL, "x.csv", window=8, hop=1)
    assert time.time() - t < 10
    raw = ("v,label\n" + "".join(f"{i % 7},l{i}\n" for i in range(data.MAX_RAW_LABELS + 5))).encode()
    with pytest.raises(data.DataError, match="different labels"):
        data.from_csv_bytes(raw, TPL, "x.csv", window=8, hop=1)


# ---- NPZ -------------------------------------------------------------------------------------------------------------
def test_npz_class_index_bomb_is_refused_before_allocating():
    # y.max() = 1e9 used to build a list of 1e9 label strings (tens of GB: the worker was OOM-killed)
    raw = _npz(X=np.zeros((20, 8), np.float32), y=np.array([0] * 19 + [10 ** 9]))
    with pytest.raises(data.DataError, match="at most 1,000 classes"):
        data.from_npz_bytes(raw, TPL, "x.npz")
    raw = _npz(X=np.zeros((20, 8), np.float32), y=np.zeros(20, int), labels=np.array([f"c{i}" for i in range(1500)]))
    with pytest.raises(data.DataError, match="labels holds 1,500 names"):
        data.from_npz_bytes(raw, TPL, "x.npz")


def test_npz_members_are_checked_whatever_their_name_and_dtype():
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:          # "X" without .npy: np.load still reads it as an array
        z.writestr("X", _npy_header((3_000_000_000,)) + b"\0" * 64)
        z.writestr("y.npy", _npy_header((20,), "<i8") + b"\0" * 160)
    with pytest.raises(data.DataError, match="too large"):
        data.from_npz_bytes(b.getvalue(), TPL, "x.npz")
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("X.npy", _npy_header((20, 8), "|O") + b"\0" * 64)
        z.writestr("y.npy", _npy_header((20,), "<i8") + b"\0" * 160)
    with pytest.raises(data.DataError, match="pickle"):
        data.from_npz_bytes(b.getvalue(), TPL, "x.npz")


def test_npz_degenerate_and_corrupt_arrays_are_typed_errors():
    with pytest.raises(data.DataError, match="every size at least 1"):
        data.from_npz_bytes(_npz(X=np.zeros((20, 0, 1, 8), np.float32), y=np.zeros(20, int)), TPL, "x.npz")
    with pytest.raises(data.DataError, match="one label per window"):
        data.from_npz_bytes(_npz(X=np.random.rand(20, 8).astype(np.float32), y=np.zeros((20, 2), int)), TPL, "x")
    raw = bytearray(_npz(X=np.random.rand(20, 8).astype(np.float32), y=np.arange(20) % 2))
    i = raw.find(b"\x93NUMPY", 200)
    raw[i + 200] ^= 0xFF                         # CRC mismatch inside y.npy
    with pytest.raises(data.DataError):
        data.from_npz_bytes(bytes(raw), TPL, "x.npz")
    with pytest.raises(data.DataError, match="not a readable"):
        data.from_npz_bytes(b"PK\x03\x04garbage", TPL, "x.npz")


def test_zip_member_count_is_bounded_before_listing(monkeypatch):
    monkeypatch.setattr(data, "MAX_ZIP_MEMBERS", 50)
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for i in range(60):
            z.writestr(f"a/{i}.txt", b"")
    fe_tpl = dict(TPL, frontend={"raw_length": 160, "sample_rate": 16000, "kind": "mfcc"})
    with pytest.raises(data.DataError, match="too many files"):
        data.from_wav_zip(b.getvalue(), fe_tpl, "x.zip")


def test_wav_zip_with_a_corrupt_member_is_a_typed_error():
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for k in range(12):
            wb = io.BytesIO()
            with wave.open(wb, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(16000)
                w.writeframes(b"\x01\x00" * 160)
            z.writestr(f"a/{k}.wav", wb.getvalue())
        z.writestr("b/bad.wav", b"RIFF\xff\xff\xff\xffWAVEjunk")
    raw = bytearray(b.getvalue())
    fe_tpl = dict(TPL, frontend={"raw_length": 160, "sample_rate": 16000, "kind": "mfcc"})
    with pytest.raises(data.DataError, match="not a valid WAV"):
        data.from_wav_zip(bytes(raw), fe_tpl, "x.zip")
    raw[100] ^= 0xFF
    with pytest.raises(data.DataError, match="not a valid WAV"):
        data.from_wav_zip(bytes(raw), fe_tpl, "x.zip")


# ---- storage: atomic datasets, ids, damaged files ---------------------------------------------------------------------
def test_a_failing_save_leaves_no_half_dataset(monkeypatch):
    before = _ds_dirs()
    monkeypatch.setattr(data, "quality", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        data.from_csv_bytes(_csv(), TPL, "x.csv", window=8, hop=8)
    assert _ds_dirs() == before
    assert not list((config.DATA_DIR / "tmp").glob("dsstage_*"))


def test_an_object_storage_outage_keeps_nothing(monkeypatch):
    before, deleted = _ds_dirs(), []
    monkeypatch.setattr(blobstore, "put_dir", lambda d: (_ for _ in ()).throw(OSError("s3 down")))
    monkeypatch.setattr(blobstore, "delete_dir", lambda d: deleted.append(d.name))
    with pytest.raises(data.DataError, match="could not be written to storage"):
        data.from_csv_bytes(_csv(), TPL, "x.csv", window=8, hop=8)
    assert _ds_dirs() == before and len(deleted) == 1


def test_a_server_killed_while_writing_leaves_no_visible_dataset(tmp_path):
    """SIGKILL-like death (os._exit) in the middle of writing data.npz: datasets/ gains nothing; the staging folder
    sits under tmp/, which the retention sweep clears."""
    script = tmp_path / "die.py"
    script.write_text(
        "import os, sys, numpy as np\n"
        f"sys.path.insert(0, {str(ROOT)!r})\n"
        "from backend import data\n"
        "real = np.savez_compressed\n"
        "def die(f, **kw):\n"
        "    open(f, 'wb').write(b'PK half')\n"
        "    os._exit(9)\n"
        "np.savez_compressed = die\n"
        "X = np.random.rand(40, 1, 1, 8).astype(np.float32)\n"
        "data.save(X, np.arange(40) % 2, ['a', 'b'], {'task': 'classification', 'licence': 'proprietary'})\n")
    d = tmp_path / "data"
    env = {**os.environ, "SAI_PLATFORM_DATA": str(d)}
    r = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, timeout=120)
    assert r.returncode == 9, r.stderr[-400:]
    assert not list((d / "datasets").glob("ds_*"))
    assert list((d / "tmp").glob("dsstage_ds_*"))


def test_dataset_ids_never_reach_a_path():
    for bad in ("../../victim", "ds_../../x", "ds_0123456789/../ds_x", "", None, "DS_0123456789", "ds_0123456789\x00"):
        with pytest.raises(data.DataError, match="unknown dataset id"):
            data.load_meta(bad)
        with pytest.raises(data.DataError):
            data.load(bad)


def test_damaged_dataset_files_are_typed_errors():
    meta = data.from_csv_bytes(_csv(), TPL, "x.csv", window=8, hop=8)
    d = config.DATA_DIR / "datasets" / meta["id"]
    (d / "data.npz").write_bytes(b"PK\x03\x04 not a zip")
    with pytest.raises(data.DataError, match="damaged"):
        data.load(meta["id"])
    with pytest.raises(data.DataError, match="damaged"):
        data.load_groups(meta["id"])
    (d / "meta.json").write_text("{not json")
    with pytest.raises(data.DataError, match="damaged"):
        data.load_meta(meta["id"])
    (d / "meta.json").unlink()
    with pytest.raises(data.DataError, match="not found"):
        data.load(meta["id"])


def test_names_from_clients_are_cleaned():
    meta = data.ingest_bytes(_csv(), "evil\x00\x1b[31m" + "n" * 500 + ".csv", TPL, window=8, hop=8)
    assert "\x00" not in meta["name"] and "\x1b" not in meta["name"] and len(meta["name"]) <= data.MAX_NAME


# ---- series ----------------------------------------------------------------------------------------------------------
def test_series_csv_stops_reading_at_the_point_limit(monkeypatch):
    monkeypatch.setattr(data, "MAX_SERIES_POINTS", 100)
    raw = ("t,value\n" + "".join(f"{i},{i % 5}\n" for i in range(1000))).encode()
    with pytest.raises(data.DataError, match="more than 100 rows"):
        data.from_series_csv(raw, "s.csv")


# ---- network: addresses, deadlines, redirects, secrets ----------------------------------------------------------------
def test_public_address_refuses_internal_and_embedded_internal_addresses():
    for a in ("127.0.0.1", "10.1.2.3", "169.254.169.254", "100.100.100.200", "::1", "fe80::1%eth0", "fd00::1",
              "::ffff:127.0.0.1", "::ffff:169.254.169.254", "64:ff9b::a9fe:a9fe", "2002:7f00:1::1",
              "2001:0:4136:e378:8000:63bf:80ff:fffe", "224.0.0.1", "0.0.0.0", "not-an-ip"):
        assert not data.public_address(a), a
    for a in ("93.184.216.34", "2606:2800:220:1:248:1893:25c8:1946"):
        assert data.public_address(a), a


def test_connectors_refuse_cloud_metadata_even_through_dns(monkeypatch):
    monkeypatch.delenv("SAI_PLATFORM_ALLOW_PRIVATE_CONNECTORS", raising=False)
    monkeypatch.setattr(config, "MODE", "saas", raising=False)
    for addr in ("169.254.169.254", "::ffff:169.254.169.254"):
        fam = socket.AF_INET6 if ":" in addr else socket.AF_INET
        monkeypatch.setattr(socket, "getaddrinfo",
                            lambda *a, _x=addr, _f=fam, **k: [(_f, socket.SOCK_STREAM, 6, "", (_x, 443))])
        with pytest.raises(connectors.ConnectorError, match="private or reserved"):
            connectors.https("GET", "https://metadata.example.com/latest/meta-data/")


class _Srv:
    """A local HTTP server for connector tests (private endpoints allowed, plain http)."""

    def __init__(self, handler):
        class H(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                handler(self)

            do_POST = do_GET
        self.httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


@pytest.fixture
def private_ok(monkeypatch):
    monkeypatch.setenv("SAI_PLATFORM_ALLOW_PRIVATE_CONNECTORS", "1")


def test_a_dripping_server_is_cut_off_at_the_deadline(private_ok, monkeypatch, tmp_path):
    stop = threading.Event()

    def drip(h):
        h.send_response(200)
        h.send_header("Content-Length", "100000")
        h.end_headers()
        while not stop.is_set():
            try:
                h.wfile.write(b"x")
                h.wfile.flush()
            except OSError:
                return
            time.sleep(0.2)                       # each read succeeds well within the socket timeout
    srv = _Srv(drip)
    try:
        monkeypatch.setattr(connectors, "REQUEST_DEADLINE_S", 1.0)
        monkeypatch.setattr(data, "FETCH_DEADLINE_S", 1.0)
        t = time.time()
        with pytest.raises(connectors.ConnectorError, match="no complete answer within 1 s"):
            connectors.https("GET", srv.url + "/list")
        dest = tmp_path / "obj"
        with pytest.raises(connectors.ConnectorError, match="no complete answer"):
            connectors.https("GET", srv.url + "/obj", dest=dest)
        assert time.time() - t < 8 and not dest.exists()
    finally:
        stop.set()
        srv.close()


def test_redirects_to_internal_hosts_are_not_followed(private_ok):
    def redirect(h):
        h.send_response(302)
        h.send_header("Location", "http://169.254.169.254/latest/meta-data/")
        h.send_header("Content-Length", "0")
        h.end_headers()
    srv = _Srv(redirect)
    try:
        cfg = {"endpoint": srv.url, "region": "", "bucket": "b", "access_key": "AK", "prefix": "", "path_style": True}
        with pytest.raises(connectors.ConnectorError, match="redirected"):
            connectors.browse_with("s3", cfg, {"secret_key": "sk"})
    finally:
        srv.close()


def test_secrets_are_never_echoed_in_errors(private_ok):
    token = "tok-SUPER-secret-123"

    def echo(h):
        body = json.dumps({"message": f"bad token {h.headers.get('Authorization')} for org"}).encode()
        h.send_response(401)
        h.send_header("Content-Length", str(len(body)))
        h.end_headers()
        h.wfile.write(body)
    srv = _Srv(echo)
    try:
        cfg = {"url": srv.url, "org": "o", "bucket": "b"}
        with pytest.raises(connectors.ConnectorError) as e:
            connectors.query_with("influxdb", cfg, {"token": token}, "from(bucket: \"b\")")
        assert "HTTP 401" in str(e.value) and token not in str(e.value) and "***" in str(e.value)
    finally:
        srv.close()


def test_a_hostile_listing_is_a_typed_error(private_ok):
    def junk(h):
        body = b"<ListBucketResult><Contents><Key>k</Key><Size>NaNbytes</Size></Contents></ListBucketResult>"
        h.send_response(200)
        h.send_header("Content-Length", str(len(body)))
        h.end_headers()
        h.wfile.write(body)
    srv = _Srv(junk)
    try:
        cfg = {"endpoint": srv.url, "region": "", "bucket": "b", "access_key": "AK", "prefix": "", "path_style": True}
        with pytest.raises(connectors.ConnectorError, match="not valid"):
            connectors.browse_with("s3", cfg, {"secret_key": "sk"})
    finally:
        srv.close()


def test_connection_settings_are_validated():
    pg = {"host": "db.example.com", "database": "d", "user": "u"}
    for cfg, match in (({**pg, "port": 0}, "port"), ({**pg, "port": 10 ** 30}, "port"),
                       ({**pg, "sslmode": "bogus"}, "sslmode"), ({**pg, "host": "a b"}, "host")):
        with pytest.raises(connectors.ConnectorError, match=match):
            connectors._clean("postgres", cfg, {})
    with pytest.raises(connectors.ConnectorError, match="endpoint"):
        connectors._clean("s3", {"bucket": "b", "endpoint": "https://minio.example.com:99999"}, {})
    with pytest.raises(connectors.ConnectorError, match="url"):
        connectors._clean("influxdb", {"url": "https://user:pw@influx.example.com", "org": "o"}, {})
    with pytest.raises(connectors.ConnectorError, match="at most"):
        connectors._clean("influxdb", {"url": "https://influx.example.com", "org": "o"}, {"token": "x" * 5000})
    with pytest.raises(connectors.ConnectorError):          # a raw config with a bad port never crashes
        connectors.browse_with("s3", {"endpoint": "https://a.example.com:99999", "region": "", "bucket": "b",
                                      "access_key": "x", "prefix": ""}, {})


def test_a_changed_secret_key_does_not_break_the_organisation(monkeypatch):
    from cryptography.fernet import Fernet
    monkeypatch.setenv("SAI_PLATFORM_SECRET_KEY", Fernet.generate_key().decode())
    org = "org_" + uuid.uuid4().hex[:8]
    c = connectors.create(org, "u1", "influxdb", "n", {"url": "https://influx.example.com", "org": "o"}, {"token": "t"})
    try:
        monkeypatch.setenv("SAI_PLATFORM_SECRET_KEY", Fernet.generate_key().decode())
        lst = connectors.list_(org)               # used to raise InvalidToken: /api/connectors was a 500
        assert lst[0]["secrets_set"] == [] and "decrypted" in lst[0]["secrets_error"]
        with pytest.raises(connectors.ConnectorError, match="cannot be decrypted"):
            connectors.test(c["id"])
        u = connectors.update(c["id"], None, {"url": "https://influx.example.com", "org": "o"}, {"token": "new"})
        assert u["secrets_set"] == ["token"]
    finally:
        connectors.delete(c["id"])                # the shared test database keeps decryptable secrets only


def test_postgres_rows_are_streamed_and_capped(monkeypatch):
    calls = {"fetch": 0}

    class _Cur:
        description = [type("D", (), {"name": "v"})()]

        def __init__(self, name):
            assert name, "a client-side cursor would fetch every row before the limit is checked"

        def execute(self, q):
            pass

        def fetchmany(self, n):                   # an endless table
            calls["fetch"] += 1
            return [(i,) for i in range(n)]

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _Con:
        read_only = False

        def cursor(self, name=None):
            return _Cur(name)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class _Psy:
        Error = Exception

        @staticmethod
        def connect(**kw):
            return _Con()

    monkeypatch.setitem(sys.modules, "psycopg", _Psy)
    monkeypatch.setattr(connectors, "_resolve", lambda host, port: "93.184.216.34")
    cfg = {"host": "db.example.com", "port": 5432, "database": "d", "user": "u", "sslmode": "require"}
    with pytest.raises(connectors.ConnectorError, match="more than 12000 rows"):
        connectors.query_with("postgres", cfg, {"password": "pw"}, "SELECT v FROM big", max_rows=12_000)
    assert calls["fetch"] <= 4
    monkeypatch.setattr(connectors, "MEM_LIMIT", 1000)
    with pytest.raises(connectors.ConnectorError, match="larger than"):
        connectors.query_with("postgres", cfg, {"password": "pw"}, "SELECT v FROM big")
    with pytest.raises(connectors.ConnectorError, match="one statement"):
        connectors.query_with("postgres", cfg, {}, "SELECT 1; DROP TABLE x")


def test_time_to_seconds_handles_ragged_rows():
    out = connectors.time_to_seconds(b"time,v\n2020-01-01T00:00:00,1\n\n2020-01-01T00:00:01,2\n")
    assert out.decode().splitlines() == ["time,v", "0.000000,1", "1.000000,2"]
    with pytest.raises(connectors.ConnectorError, match="no time value"):
        connectors.time_to_seconds(b"v,time\n1,2020-01-01T00:00:00\n2\n")


# ---- object storage sync ----------------------------------------------------------------------------------------------
class _FakeS3:
    def __init__(self):
        self.objects, self.order, self.fail = {}, [], set()

    def upload_file(self, src, bucket, key):
        self.order.append(key)
        self.objects[key] = Path(src).read_bytes()

    def download_file(self, bucket, key, dest):
        Path(dest).write_bytes(self.objects[key][:3])       # half written before the failure
        if key in self.fail:
            raise OSError("connection reset")
        Path(dest).write_bytes(self.objects[key])

    def get_paginator(self, _):
        s3 = self

        class P:
            def paginate(self, Bucket, Prefix):
                yield {"Contents": [{"Key": k, "ETag": str(hash(v)), "Size": len(v)}
                                    for k, v in sorted(s3.objects.items()) if k.startswith(Prefix)]}
        return P()

    def get_object(self, Bucket, Key):
        raise KeyError(Key)


def test_blob_sync_is_confined_ordered_and_never_leaves_half_files(monkeypatch):
    s3 = _FakeS3()
    monkeypatch.setenv("SAI_PLATFORM_S3_BUCKET", "b")
    monkeypatch.setattr(blobstore, "_client", lambda: s3)
    src = config.DATA_DIR / "datasets" / "ds_aaaaaaaaaa"
    src.mkdir(parents=True, exist_ok=True)
    (src / "meta.json").write_text("{}")
    (src / "data.npz").write_bytes(b"npz")
    (src / "z_extra.bin").write_bytes(b"z")
    blobstore.put_dir(src)
    assert s3.order[-1].endswith("/meta.json")              # meta.json last: its presence means complete
    pre = blobstore._key("datasets/ds_bbbbbbbbbb") + "/"
    s3.objects.update({pre + "data.npz": b"npz-bytes", pre + "meta.json": b"{}", pre + "../../escape.txt": b"x",
                       pre + "dir/": b"", pre + "nested/../../../evil": b"x"})
    dst = config.DATA_DIR / "datasets" / "ds_bbbbbbbbbb"
    s3.fail = {pre + "data.npz"}
    with pytest.raises(OSError):
        blobstore.ensure_dir(dst)
    assert not dst.exists() or sorted(p.name for p in dst.iterdir()) == []   # no half file, no meta.json
    s3.fail = set()
    blobstore.ensure_dir(dst)
    assert sorted(p.name for p in dst.iterdir()) == ["data.npz", "meta.json"]
    assert (dst / "data.npz").read_bytes() == b"npz-bytes"
    assert not (config.DATA_DIR / "escape.txt").exists() and not (config.DATA_DIR / "evil").exists()


def test_a_storage_outage_while_loading_is_a_typed_error(monkeypatch):
    monkeypatch.setenv("SAI_PLATFORM_S3_BUCKET", "b")
    monkeypatch.setattr(blobstore, "ensure_dir", lambda d, marker=False: (_ for _ in ()).throw(OSError("down")))
    with pytest.raises(data.DataError, match="not available right now"):
        data.load("ds_cccccccccc")


# ---- generators ------------------------------------------------------------------------------------------------------
def test_synthetic_and_physics_sizes_are_capped():
    X, y, _ = synth.generate("kws", 10 ** 9)
    assert X.size <= synth.MAX_VALUES and len(X) == 6 * synth.per_class_cap("kws")
    X, y, _ = synth.generate("gas", "lots")                 # not a number: the default
    assert len(X) > 0
    for bad in ({"gain_pct": float("nan")}, {"snr_db": 1e308}, {"speed_pct": -1}, {"bogus": 1}, {"gain_pct": "x"},
                [1, 2]):
        with pytest.raises(data.DataError):
            physics.check_augment(bad)
    assert physics.check_augment({"gain_pct": 10})["gain_pct"] == 10.0


def test_physics_build_lowers_per_class_to_the_value_budget(monkeypatch):
    from backend import store
    t = next(t for t in store.templates() if physics.MODELS and t.get("input", {}).get("kind") != "image"
             and _physics_ok(t))
    monkeypatch.setattr(physics, "MAX_VALUES", 30 * len(t["labels"]) * int(t["input"]["channels"])
                        * int(t["input"]["width"]))
    seen = {}
    monkeypatch.setattr(data, "save", lambda X, y, labels, meta, groups, tpl: seen.update(n=len(X)) or {"id": "x"})
    physics.build(t, {}, per_class=5000, name="n\x00" * 200)
    assert seen["n"] == 30 * len(t["labels"])


def _physics_ok(t):
    try:
        physics.model_for(t)
        return True
    except Exception:                     # noqa: BLE001
        return False


# ---- API ---------------------------------------------------------------------------------------------------------------
def _client():
    from fastapi.testclient import TestClient

    from backend.app import app
    return TestClient(app)


def _engineer(c):
    r = c.post("/api/auth/login", json={"email": os.environ["SAI_PLATFORM_ADMIN_EMAIL"],
                                        "password": os.environ["SAI_PLATFORM_ADMIN_PASSWORD"]})
    ah = {"Authorization": f"Bearer {r.json()['token']}"}
    name = f"R22{uuid.uuid4().hex[:6]}"
    org = c.post("/api/admin/orgs", headers=ah, json={"name": name, "tier": "professional"}).json()
    email = f"eng-{uuid.uuid4().hex[:6]}@{name.lower()}.test"
    r = c.post("/api/admin/users", headers=ah, json={"email": email, "name": "Eng", "role": "engineer",
                                                     "password": "password-123", "org_id": org["id"]})
    assert r.status_code == 200, r.text
    r = c.post("/api/auth/login", json={"email": email, "password": "password-123"})
    return {"Authorization": f"Bearer {r.json()['token']}"}


def _staged():
    return set((config.DATA_DIR / "uploads").glob("ingest_*"))


def test_upload_api_rejects_hostile_files_cleanly(monkeypatch):
    from backend.api import datasets as dsapi
    with _client() as c:
        h = _engineer(c)
        before = _staged()
        bomb = _npz(X=np.zeros((20, 8), np.float32), y=np.array([0] * 19 + [10 ** 9]))
        for name, raw, form in (("x.npz", bomb, {}), ("x.csv", _csv(), {"mapping": "[1, 2]"}),
                                ("x.csv", b"v,label\n1," + b"x" * 200_000 + b"\n", {})):
            r = c.post("/api/datasets/upload", headers=h, files={"file": (name, raw)},
                       data={"template_id": "bearing-fault", **form})
            assert r.status_code == 400, (name, r.status_code, r.text)
        monkeypatch.setattr(dsapi, "MAX_SERIES_BYTES", 1000)
        r = c.post("/api/datasets/series", headers=h, files={"file": ("s.csv", b"t,value\n" + b"1,2\n" * 1000)})
        assert r.status_code == 413
        assert _staged() == before                          # no staged file left behind


def test_a_full_disk_while_staging_is_507_and_leaves_nothing(monkeypatch):
    from backend.api import datasets as dsapi

    class _Full(io.BytesIO):
        def write(self, b):
            raise OSError(28, "No space left on device")
    real_open = open
    monkeypatch.setattr(dsapi, "open", lambda p, mode="r", *a, **k: (_Full() if "w" in mode else real_open(p, mode)),
                        raising=False)
    with _client() as c:
        h = _engineer(c)
        before = _staged()
        r = c.post("/api/datasets/upload", headers=h, files={"file": ("x.csv", _csv())},
                   data={"template_id": "bearing-fault"})
        assert r.status_code == 507 and "/" not in r.json().get("detail", "")
        assert _staged() == before


def test_connector_import_options_and_large_query_results(monkeypatch):
    with _client() as c:
        h = _engineer(c)
        con = c.post("/api/connectors", headers=h, json={"kind": "postgres", "name": "db", "config": {
            "host": "db.example.com", "database": "d", "user": "u"}, "secrets": {"password": "pw"}}).json()
        r = c.post(f"/api/connectors/{con['id']}/import", headers=h, json={"query": "SELECT 1", "window": "abc"})
        assert r.status_code == 422 and "window" in r.text
        r = c.post(f"/api/connectors/{con['id']}/import", headers=h, json={"query": "SELECT 1", "as": "weird"})
        assert r.status_code == 400
        big = _csv(4000)
        monkeypatch.setattr(connectors, "query", lambda cid, q: big)
        monkeypatch.setattr(config, "INLINE_INGEST_BYTES", 1000)
        r = c.post(f"/api/connectors/{con['id']}/import", headers=h,
                   json={"query": "SELECT v, label FROM t", "template_id": "bearing-fault"})
        assert r.status_code == 202 and r.json()["job"]["id"]  # parsed by a worker, not inline in the API
        r = c.put(f"/api/connectors/{con['id']}", headers=h, json={"config": {
            "host": "db.example.com", "database": "d", "user": "u", "port": 99999}})
        assert r.status_code == 400 and "port" in r.text
