# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Regression tests for the 2026-12-01 review (operations, tools, C front end, resource estimates): backups hold
the keys and the drill checks them, live-install backups, tool isolation from production, front-end resource
numbers, NaN / argument checks in the C front end, rounding parity with the generated C, physics below fs/2."""

from __future__ import annotations

import ctypes
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))
os.environ.setdefault("SAI_PLATFORM_ADMIN_EMAIL", "admin@test.local")
os.environ.setdefault("SAI_PLATFORM_ADMIN_PASSWORD", "admin-pass-123")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))


@pytest.fixture()
def client():
    from fastapi.testclient import TestClient

    from backend.app import app
    with TestClient(app) as c:
        r = c.post("/api/auth/login", json={"email": os.environ["SAI_PLATFORM_ADMIN_EMAIL"],
                                            "password": os.environ["SAI_PLATFORM_ADMIN_PASSWORD"]})
        c.headers["Authorization"] = f"Bearer {r.json()['token']}"
        yield c


def _backup():
    import backup
    return backup


@pytest.fixture()
def restore_url():
    """None on SQLite; on PostgreSQL a new empty database to restore into (dropped afterwards)."""
    from backend import config
    if not config.DB_URL:
        yield None
        return
    import uuid
    from urllib.parse import urlsplit, urlunsplit
    b = _backup()
    u = urlsplit(config.DB_URL)
    name, admin = f"sai_fx_{uuid.uuid4().hex[:10]}", urlunsplit(u._replace(path="/postgres"))
    b._run([b._pg_bin("psql"), admin, "-qc", f"CREATE DATABASE {name} ENCODING 'UTF8' TEMPLATE template0"], "psql")
    try:
        yield urlunsplit(u._replace(path=f"/{name}"))
    finally:
        subprocess.run([b._pg_bin("psql"), admin, "-qc", f"DROP DATABASE IF EXISTS {name} WITH (FORCE)"],
                       capture_output=True)


def _manifest(path: Path) -> dict:
    with tarfile.open(path) as tar:
        return json.loads(tar.extractfile("MANIFEST.json").read())


# ---- H6: keys in the backup, drill checks them ----------------------------------------------------------------------
@pytest.mark.skipif(bool(os.environ.get("SAI_PLATFORM_SECRET_KEY") or os.environ.get("SAI_PLATFORM_SIGNING_KEY")),
                    reason="keys come from the environment here (covered by the env-key test)")
def test_backup_holds_the_keys_and_the_drill_proves_secrets_and_signing_survive(client, tmp_path, restore_url):
    from backend import commercial
    r = client.post("/api/connectors", json={"kind": "s3", "name": "backup-key-check", "config": {"bucket": "b"},
                                             "secrets": {"secret_key": "s3cr3t-value"}})
    assert r.status_code == 200, r.text
    key_id = commercial.key_id()                            # the install's signing key exists
    b = _backup()
    res = b.backup(tmp_path / "b.tar.gz", quiet=True)
    assert set(res["sensitive"]) == {"secret.key", "signing/platform_ed25519.pem"} and not res["restore_needs_env"]
    man = _manifest(tmp_path / "b.tar.gz")
    assert man["files"]["secret.key"]["sensitive"] and man["keys"]["signing_key"]["key_id"] == key_id
    assert (os.stat(tmp_path / "b.tar.gz").st_mode & 0o777) == 0o600
    with tarfile.open(tmp_path / "b.tar.gz") as tar:
        assert tar.getmember("data/secret.key").mode == 0o600
    # the drill: connector secrets decrypt and the signing public key is the same after the restore
    d = b.drill()
    v = d["verify"]
    assert v["ok"], v
    assert v["connection_secrets"] >= 1 and v["connection_secrets_undecryptable"] == 0
    assert v["signing_key_id"] == key_id and v["signing_key_unchanged"]
    assert not Path(d["work"]).exists()                      # cleaned up
    # without the keys the drill fails: a restore that lost them is caught, not reported as fine
    r2 = b.restore(tmp_path / "b.tar.gz", tmp_path / "r", restore_url)
    (tmp_path / "r" / "secret.key").unlink()
    shutil.rmtree(tmp_path / "r" / "signing")
    bad = b.verify(tmp_path / "r", restore_url, res["rows"], r2["signing_key_id"])
    assert not bad["ok"] and bad["connection_secrets_undecryptable"] >= 1 and not bad["signing_key_unchanged"]
    client.delete(f"/api/connectors/{r.json()['id']}")


def test_keys_from_the_environment_are_recorded_not_archived(tmp_path):
    from cryptography.fernet import Fernet
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    pem = tmp_path / "sign.pem"
    pem.write_bytes(Ed25519PrivateKey.generate().private_bytes(serialization.Encoding.PEM,
                                                               serialization.PrivateFormat.PKCS8,
                                                               serialization.NoEncryption()))
    data = tmp_path / "data"
    code = ("import sys, json; sys.path[:0] = [%r, %r]\nimport backup\n"
            "print('RES ' + json.dumps(backup.backup(__import__('pathlib').Path(%r), quiet=True)))"
            % (str(ROOT), str(ROOT / "tools"), str(tmp_path / "e.tar.gz")))
    env = {**os.environ, "SAI_PLATFORM_DATA": str(data), "SAI_PLATFORM_SECRET_KEY": Fernet.generate_key().decode(),
           "SAI_PLATFORM_SIGNING_KEY": str(pem)}
    env.pop("SAI_PLATFORM_DB_URL", None)
    p = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-2000:]
    res = json.loads(next(ln for ln in p.stdout.splitlines() if ln.startswith("RES "))[4:])
    assert res["sensitive"] == [] and sorted(res["restore_needs_env"]) == ["SAI_PLATFORM_SECRET_KEY",
                                                                             "SAI_PLATFORM_SIGNING_KEY"]
    assert res["signing_key_id"]                             # the env key's id, so the drill can compare it
    with tarfile.open(tmp_path / "e.tar.gz") as tar:
        assert not [n for n in tar.getnames() if "secret.key" in n or "signing" in n]


# ---- H7: live installs ----------------------------------------------------------------------------------------------
def test_backup_on_a_live_install_survives_files_changing_and_vanishing(tmp_path, monkeypatch, restore_url):
    from backend import config
    b = _backup()
    d = config.DATA_DIR / "studio" / "live_backup_test"
    d.mkdir(parents=True, exist_ok=True)
    changing, vanishing = d / "changing.bin", d / "vanishing.bin"
    changing.write_bytes(b"A" * 5000)
    vanishing.write_bytes(b"gone soon")
    real = b._add_file

    def racing(tar, src, arcname, tmp, mode=0o644):
        if Path(src) == vanishing:
            vanishing.unlink()                               # deleted between the walk and the read
        m = real(tar, src, arcname, tmp, mode)
        if Path(src) == changing:
            changing.write_bytes(b"B" * 7000)                # rewritten right after it was read
        return m

    monkeypatch.setattr(b, "_add_file", racing)
    try:
        res = b.backup(tmp_path / "live.tar.gz", quiet=True)
        rel_v, rel_c = vanishing.relative_to(config.DATA_DIR).as_posix(), changing.relative_to(config.DATA_DIR).as_posix()
        man = _manifest(tmp_path / "live.tar.gz")
        assert res["vanished"] == [rel_v] and rel_v not in man["files"] and man["files"][rel_c]["bytes"] == 5000
        # the archive agrees with its manifest: it restores (the old code failed the checksum here)
        b.restore(tmp_path / "live.tar.gz", tmp_path / "r", restore_url)
        assert (tmp_path / "r" / rel_c).read_bytes() == b"A" * 5000
        # row counts come from the dumped copy that is in the archive
        with tarfile.open(tmp_path / "live.tar.gz") as tar:
            tar.extract("db/platform.sqlite3", tmp_path / "x", filter="data") if man["database"] == "sqlite" else None
        if man["database"] == "sqlite":
            assert man["rows"] == b._sqlite_counts(tmp_path / "x" / "db" / "platform.sqlite3")
            assert man["rows_source"] == "SQLite backup copy"
        else:                                                # PostgreSQL: counted in pg_dump's snapshot
            assert man["rows_source"] == "pg_dump exported snapshot" and man["rows"]
            with pytest.raises(SystemExit, match="not empty"):          # never restored over existing tables
                b.restore(tmp_path / "live.tar.gz", tmp_path / "r2", restore_url)
    finally:
        shutil.rmtree(d, ignore_errors=True)


def test_restore_refuses_a_tampered_or_incomplete_archive(tmp_path):
    b = _backup()
    b.backup(tmp_path / "ok.tar.gz", quiet=True)
    with tarfile.open(tmp_path / "ok.tar.gz") as tar:
        members = [(m, tar.extractfile(m).read() if m.isfile() else None) for m in tar.getmembers()]
    victim = next(m.name for m, _ in members if m.name.startswith("data/"))
    with tarfile.open(tmp_path / "missing.tar.gz", "w:gz") as tar:      # a listed file is not in the archive
        for m, raw in members:
            if m.name != victim:
                tar.addfile(m, io.BytesIO(raw) if raw is not None else None)
    with pytest.raises(SystemExit, match="checksum"):
        b.restore(tmp_path / "missing.tar.gz", tmp_path / "r")
    assert not (tmp_path / "r").exists() or not any((tmp_path / "r").iterdir())


def test_pg_client_failures_show_their_error_output():
    b = _backup()
    with pytest.raises(SystemExit, match="boom-stderr"):
        b._run([sys.executable, "-c", "import sys; sys.stderr.write('boom-stderr'); sys.exit(3)"], "pg_restore")


# ---- tools stay out of production ------------------------------------------------------------------------------------
@pytest.mark.parametrize("tool", ["remeasure", "benchmark_suite", "vpc_worker"])
def test_tools_never_write_into_an_exported_production_install(tool, tmp_path):
    prod = tmp_path / "production-data"
    prod.mkdir()
    code = ("import sys; sys.argv = [%r] + sys.argv[1:]; sys.path[:0] = [%r, %r]\nimport %s\n"
            "from backend import config\nprint('CFG', config.DATA_DIR, '|' + config.DB_URL + '|', "
            "__import__('os').environ.get('SAI_PLATFORM_S3_BUCKET'))") % (tool + ".py", str(ROOT), str(ROOT / "tools"),
                                                                          tool)
    env = {**os.environ, "SAI_PLATFORM_DATA": str(prod), "SAI_PLATFORM_DB_URL": "postgresql://prod.invalid/sai",
           "SAI_PLATFORM_S3_BUCKET": "prod-bucket"}
    env.pop("SAI_TOOL_SCRATCH_DATA", None)
    for flag, expect_prod in (([], False), (["--use-platform-data"], True)):
        p = subprocess.run([sys.executable, "-c", code, *flag], env=env, capture_output=True, text=True, timeout=300,
                           cwd=str(tmp_path))
        line = next((ln for ln in p.stdout.splitlines() if ln.startswith("CFG ")), None)
        assert line, p.stderr[-1500:]
        _, data_dir, url, bucket = line.split(" ")
        if expect_prod:
            assert Path(data_dir) == prod and url == "|postgresql://prod.invalid/sai|" and bucket == "prod-bucket"
        else:
            assert Path(data_dir) != prod and url == "||" and bucket == "None"
            assert not any(prod.iterdir())                   # nothing written into the production directory
            shutil.rmtree(data_dir, ignore_errors=True)


def test_benchmark_only_merges_and_costs_only_missing_pairs():
    import benchmark_suite as bs
    prev = {"stats": {"datasets": ["A", "B"]}, "sources": {"A": "src A", "B": "src B"},
            "resources": {f"{d}|{m}": {"ram": 1} for d in ("A", "B") for m in bs.METHODS if m != "minirocket"},
            "runs": [{"dataset": d, "method": m, "seed": s, "accuracy": 0.5, "shape": [1, 8], "classes": 2}
                     for d in ("A", "B") for m in bs.METHODS for s in bs.SEEDS]}
    done = {("B", m, s): {"dataset": "B", "method": m, "seed": s, "accuracy": 0.9, "shape": [1, 8], "classes": 2}
            for m in bs.METHODS for s in bs.SEEDS}
    rows = list(done.values())
    sources = {"B": "src B"}
    rows, datasets = bs.merge_previous(prev, rows, ["B"], done, sources)
    assert datasets == ["A", "B"] and sources["A"] == "src A"
    assert {(r["dataset"], r["method"], r["seed"]) for r in rows} == {(d, m, s) for d in "AB" for m in bs.METHODS
                                                                      for s in bs.SEEDS}
    assert all(r["accuracy"] == 0.9 for r in rows if r["dataset"] == "B")      # this run wins for B
    res, missing = bs.plan_costing(prev, datasets, [], done)
    assert missing == [("B", "minirocket")] and len(res) == 2 * (len(bs.METHODS) - 1)  # not all-or-nothing
    res, missing = bs.plan_costing(prev, datasets, ["B"], done)                         # --recost B
    assert sorted(missing) == sorted(("B", m) for m in bs.METHODS)


def test_remeasure_only_keeps_the_other_rows_by_default():
    src = (ROOT / "tools" / "remeasure.py").read_text()
    assert "if not a.no_merge and" in src and "--no-merge" in src


def test_verify_package_gives_the_verdict_first_and_handles_unsigned_zips(tmp_path):
    from backend import commercial
    z = tmp_path / "pkg.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("sai_package/model.c", "int x;")
    key = tmp_path / "key.pem"
    key.write_text(commercial.public_key_pem())
    tool = [sys.executable, str(ROOT / "tools" / "verify_package.py")]
    p = subprocess.run([*tool, str(z), str(key)], capture_output=True, text=True, timeout=120)
    assert p.returncode == 1 and "not a signed SAI package" in p.stdout and "Traceback" not in p.stderr
    commercial.sign_package(z, {"job": "job_x", "target": "md6605", "deployable": True})
    p = subprocess.run([*tool, str(z), str(key)], capture_output=True, text=True, timeout=120)
    assert p.returncode == 0 and p.stdout.splitlines()[0].startswith("OK") and "production package" in p.stdout
    with zipfile.ZipFile(z, "a") as f:
        f.writestr("sai_package/extra.c", "int evil;")
    p = subprocess.run([*tool, str(z), str(key)], capture_output=True, text=True, timeout=120)
    assert p.returncode == 1 and p.stdout.startswith("FAIL") and "production package" not in p.stdout


def test_capture_batches_with_a_sequence_number_are_idempotent(client):
    cap = client.post("/api/recordings/capture", json={"name": "seq", "channels": ["a", "b"], "sample_rate": 100}).json()
    url, tok = f"/api/capture/{cap['id']}/push", cap["token"]
    h = {"X-Capture-Token": tok, "Content-Type": "text/plain", "X-Capture-Session": "s1"}
    try:
        r = client.post(url, content="1,2\n3,4\n", headers={**h, "X-Capture-Seq": "0"}).json()
        assert r == {"received": 2, "samples": 2}
        r = client.post(url, content="1,2\n3,4\n", headers={**h, "X-Capture-Seq": "0"}).json()   # retried
        assert r["samples"] == 2 and r["duplicate"] and r["received"] == 0
        r = client.post(url, content="5,6\n", headers={**h, "X-Capture-Seq": "1"}).json()
        assert r == {"received": 1, "samples": 3}
        r = client.post(url, content="7,8\n", headers={**h, "X-Capture-Session": "s2", "X-Capture-Seq": "0"}).json()
        assert r["samples"] == 4                                 # another client run has its own numbering
        assert client.post(url, content="1,2\n", headers={**h, "X-Capture-Seq": "x"}).status_code == 400
        r = client.post(url, content="9,9\n", headers={"X-Capture-Token": tok, "Content-Type": "text/plain"}).json()
        assert r["samples"] == 5                                 # old clients (no seq) still append
    finally:
        client.post(f"/api/recordings/{cap['id']}/stop")


def test_capture_client_sends_session_and_increasing_seq(monkeypatch):
    import capture_client as cc
    sent = []

    class _R:
        def __init__(self, req):
            sent.append((req.headers.get("X-capture-session"), req.headers.get("X-capture-seq")))

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"samples": 1}'

    monkeypatch.setattr(cc.urllib.request, "urlopen", lambda req, timeout=30: _R(req))
    cc.send("http://x", "rec_1", "tok", ["1"])
    cc.send("http://x", "rec_1", "tok", ["2"])
    assert sent[0][0] == sent[1][0] == cc.SESSION and int(sent[1][1]) == int(sent[0][1]) + 1


# ---- front-end resources and guards ----------------------------------------------------------------------------------
def test_logband_flash_counts_the_fft_tables_the_header_ships():
    from backend import features
    for nf, bands, i16 in ((32, 8, False), (64, 16, True)):
        fe = {"type": "logband_stft", "raw_length": 256, "n_fft": nf, "bands": bands, "channels": 3,
              **({"input": "int16", "input_scale": 0.01} if i16 else {})}
        r = features.resources(fe, 3)
        hdr = features.config_header(fe)
        floats = sum(len(ln.split("{", 1)[1].split("}")[0].split(",")) for ln in hdr.splitlines()
                     if ln.startswith(("static const float sai_frontend_window", "static const float sai_frontend_cos",
                                       "static const float sai_frontend_sin")))
        assert floats == 2 * nf
        edges = hdr.split("sai_frontend_edges[] = {", 1)[1].split("}")[0].count(",") + 1
        assert r["table_bytes"] == 4 * edges + 4 * floats + 12 + (8 * 3 if i16 else 0)


def test_minirocket_stream_state_is_19_words():
    from backend import features
    # sai_minirocket_stream_t: 6 ints, 9 pointers, k, sorted, ring_channels, ring_src (round 17's channel remap)
    # -> 19 four-byte words on an ILP32 MCU
    assert len(features._MRStream._fields_) == 19
    assert features.MR_STREAM_STATE_BYTES == 19 * 4 + 8
    hdr = (ROOT / "frontends" / "sai_features.h").read_text()
    struct = hdr[hdr.index("int channels, n, n_units, ring_len, max_reach, stride;"):]
    struct = struct[:struct.index("} sai_minirocket_stream_t;")]
    names = sum(len(ln.split(";")[0].split(",")) for ln in struct.splitlines() if ";" in ln)
    assert names == 19


def test_affine_guards_reject_non_finite_and_non_positive_values():
    from backend import features
    base = {"type": "minirocket", "input": "int16", "input_scale": 0.01, "params": {"q": 64.0}}
    for bad, match in (({"norm": {"mean": [0.0, 0.0], "std": [1.0, 0.0]}}, "std must be > 0"),
                       ({"norm": {"mean": [float("nan"), 0.0], "std": [1.0, 1.0]}}, "NaN or infinite"),
                       ({"input_scale": float("inf")}, "input_scale"),
                       ({"input_scale": -1.0}, "input_scale")):
        with pytest.raises(ValueError, match=match):
            features.input_affine({**base, **bad}, 2)
    with pytest.raises(ValueError, match="positive finite"):
        features.q15_affine({**base, "params": {"q": float("nan")}}, 2)
    a, b = features.input_affine({**base, "norm": {"mean": [1.0, 2.0], "std": [2.0, 4.0]}}, 2)
    assert np.allclose(a, [0.005, 0.0025]) and np.allclose(b, [-0.5, -0.5])


def test_concurrent_library_builds_do_not_collide(tmp_path):
    code = ("import sys; sys.path.insert(0, %r)\nfrom backend import features, preprocess\n"
            "features.lib(); preprocess.lib(); print('ok')") % str(ROOT)
    env = {**os.environ, "SAI_PLATFORM_DATA": str(tmp_path)}
    env.pop("SAI_PLATFORM_DB_URL", None)
    procs = [subprocess.Popen([sys.executable, "-c", code], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                              text=True) for _ in range(4)]
    outs = [p.communicate(timeout=300) for p in procs]
    assert all(p.returncode == 0 and o[0].strip() == "ok" for p, o in zip(procs, outs)), [o[1][-500:] for o in outs]
    assert not list(tmp_path.glob("*.tmp.so"))
    assert len(list(tmp_path.glob("libsai_features_*.so"))) == 1 and len(list(tmp_path.glob("libsai_prep_*.so"))) == 1


def test_c_int8_output_maps_nan_to_the_zero_point():
    from backend import features
    L = features.lib()
    T = 32
    x = (np.arange(T, dtype=np.int16) * 50 - 700).astype(np.int16)
    a, b = np.ones(1, np.float32), np.zeros(1, np.float32)
    k = (features._RocketKernel * 1)(features._RocketKernel(9, 1, 1, 4, 0, 0, 0.0))
    w = np.array([1, -1, 2, 0, 1, 0, -2, 1, 1], np.float32)
    ch = (ctypes.c_uint8 * 1)(0)
    work = np.zeros(T, np.float32)
    q = features._Q8(2.0, 5.0)
    i16p, i8p = ctypes.POINTER(ctypes.c_int16), ctypes.POINTER(ctypes.c_int8)

    def run(fb):
        fa = np.ones(2, np.float32)
        fb = np.asarray(fb, np.float32)
        out = np.full(2, -99, np.int8)
        st = L.sai_rocket_i16(x.ctypes.data_as(i16p), features._p(a), features._p(b), 1, T, 1, k, features._p(w), ch,
                              features._p(fa), features._p(fb), features._p(work), None, out.ctypes.data_as(i8p),
                              ctypes.byref(q))
        assert st == 0
        return out

    assert run([np.nan, np.nan]).tolist() == [5, 5]          # NaN feature -> the zero point (q.b), not UB
    fin = run([0.0, 0.0])
    assert fin.tolist() != [5, 5] and np.all(np.abs(fin) <= 127)   # finite inputs unchanged


def test_c_mfcc_rejects_bad_stride_negative_f_lo_and_short_input():
    from backend import features
    L = features.lib()
    good = dict(sample_rate=16000, frame=400, stride=160, n_fft=512, n_mels=20, n_coef=10, f_lo=20.0, f_hi=8000.0)
    x = np.random.default_rng(0).normal(size=1600).astype(np.float32)
    work = np.zeros(features.WORK + 4096, np.float32)
    out = np.zeros(64 * 10, np.float32)

    def call(n=1600, **kw):
        cfg = features._Cfg(*[{**good, **kw}[f] for f, _ in features._Cfg._fields_])
        return L.sai_mfcc(features._p(x), n, ctypes.byref(cfg), features._p(work), features._p(out))

    assert call() == 0
    assert call(stride=0) == 1 and call(stride=-3) == 1
    assert call(f_lo=-5.0) == 1 and call(f_lo=float("nan")) == 1
    assert call(n=399) == 1                                  # shorter than one frame
    with pytest.raises(ValueError, match="mfcc"):
        features.apply({"type": "mfcc", "raw_length": 1600, "sample_rate": 16000, "frame": 400, "stride": 0,
                        "n_fft": 512, "n_mels": 20, "n_coef": 10}, x[None, None, :])


def test_python_int16_rounding_matches_the_generated_c():
    from backend import features
    v = np.array([0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 3.49, -3.51, 40000.0, -40000.0, np.nan])
    got = features.quantize_input({"input_scale": 1.0}, v)
    # sai_app_quantize_f: (q >= 0 ? q + 0.5 : q - 0.5) truncated toward zero, after saturation
    assert got.tolist() == [1, 2, 3, -1, -2, -3, 3, -4, 32767, -32768, 0]


def test_fit_norm_floor_is_relative_to_the_channel_magnitude():
    from backend import preprocess
    rng = np.random.default_rng(0)
    X = np.zeros((50, 2, 1, 64), np.float64)
    X[:, 0] = 1e5 + rng.normal(0, 1e-3, X[:, 0].shape)       # constant up to float noise at 1e5
    X[:, 1] = rng.normal(0, 2.0, X[:, 1].shape)
    off, sc = preprocess.fit_norm(X.astype(np.float32), {"normalization": "zscore"})
    assert sc[0] == 1.0 and abs(sc[1] - 2.0) < 0.2


# ---- physics below fs/2 ---------------------------------------------------------------------------------------------
def test_physics_rejects_signatures_above_nyquist_and_drops_aliasing_components():
    from backend import data, physics
    bear = {"id": "t", "synth": "bearing", "task": "classification", "labels": ["normal", "outer_race"],
            "input": {"kind": "timeseries", "channels": 1, "width": 1024, "sample_rate_hz": 3200}}
    physics.simulate(bear, {}, 2)                            # defaults are fine
    with pytest.raises(data.DataError, match="half the sample rate"):
        physics.simulate(bear, {"resonance_hz": 2000}, 2)
    with pytest.raises(data.DataError, match="BPFI"):
        physics.simulate(bear, {"rpm": 30000}, 2)
    motor = {"id": "m", "synth": "motor_current", "task": "classification", "labels": ["healthy", "winding_short"],
             "input": {"kind": "timeseries", "channels": 1, "width": 4000, "sample_rate_hz": 1000}}
    with pytest.raises(data.DataError, match="supply frequency"):
        physics.simulate({**motor, "input": {**motor["input"], "sample_rate_hz": 600}}, {"supply_hz": 400}, 2)
    X, y, _ = physics.simulate(motor, {"supply_hz": 200, "snr_db": 80}, 2)     # 3rd harmonic 600 Hz > 500 Hz
    spec = np.abs(np.fft.rfft(X[y == 1][0, 0, 0]))
    fr = np.fft.rfftfreq(4000, 1 / 1000)
    alias = spec[(fr > 395) & (fr < 405)].max()             # 600 Hz would fold to 400 Hz
    assert alias < 1e-3 * spec.max()
