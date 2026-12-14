# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Round 22 follow-ups: the HIL toolchain and QEMU, the bit-exact host runner, the C front-end / preprocessing
library builds and the multi-model plugin all run through sai_engine.run_bounded (own process group killed on
timeout / cancel / exit, caps, private cwd + TMPDIR, output in files, QEMU in a compile slot with capped UART
output); customer-facing HIL errors are scrubbed; models are checked before onnx.load and at upload; a cancel is
never swallowed by a broad `except Exception` in the package / archverify jobs. Shell scripts stand in for gcc,
QEMU, `size`, the runner and the plugin: no toolchain or SAI checkout needed."""

from __future__ import annotations

import ast
import os
import tempfile
import threading
import time
from pathlib import Path

os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))
os.environ.setdefault("SAI_PLATFORM_ADMIN_EMAIL", "admin@test.local")
os.environ.setdefault("SAI_PLATFORM_ADMIN_PASSWORD", "admin-pass-123")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from backend import config, db, exact_eval, hil, multimodel, opgaps, pipeline, preprocess, sai_engine  # noqa: E402

db.init()


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:
        return Path(f"/proc/{pid}/stat").read_text().split(")")[1].split()[0] != "Z"
    except OSError:
        return False


def _wait_dead(pid: int, t: float = 5.0) -> bool:
    end = time.time() + t
    while time.time() < end:
        if not _alive(pid):
            return True
        time.sleep(0.05)
    return False


def _tmp_left() -> list:
    d = config.DATA_DIR / "tmp"
    return [p.name for p in d.iterdir() if p.name.startswith("proc-")] if d.exists() else []


@pytest.fixture
def script(monkeypatch, tmp_path):
    """script(name, body) -> an executable shell script; compile slots in a private dir, short kill grace."""
    monkeypatch.setattr(sai_engine, "SLOT_DIR", str(tmp_path / "slots"))
    monkeypatch.setattr(sai_engine, "GRACE", 0.5)

    def make(name: str, body: str) -> Path:
        p = tmp_path / "bin" / name
        p.parent.mkdir(exist_ok=True)
        p.write_text("#!/bin/sh\n" + body + "\n")
        p.chmod(0o755)
        return p
    return make


@pytest.fixture
def qemu(monkeypatch, script):
    """qemu(body) -> a fake emulator installed for the qemu-virt-rv32 port."""
    def make(body: str) -> str:
        p = script("fake-qemu", body)
        monkeypatch.setitem(hil.PORTS, "qemu-virt-rv32", {**hil.PORTS["qemu-virt-rv32"], "emulator": [str(p)]})
        return "qemu-virt-rv32"
    return make


OK_UART = "echo 'SAI-HIL 1 1 4 2'; echo 'OUT 0 7f80'; echo 'DONE ok'"


# ---- QEMU --------------------------------------------------------------------------------------------------------
def test_qemu_run_parses_the_harness_output(qemu, tmp_path):
    port = qemu(OK_UART)
    res = hil.run_emulated(str(tmp_path / "fw.elf"), port, timeout=30)
    assert res["status"] == "ok" and res["outputs"] == [[127, -128]]
    assert not _tmp_left()


def test_firmware_printing_forever_is_stopped_at_the_output_cap(qemu, monkeypatch, tmp_path):
    monkeypatch.setattr(hil, "QEMU_MAX_OUTPUT_MB", 1)
    port = qemu("while :; do echo 'UART flood UART flood UART flood UART flood UART flood'; done")
    t0 = time.time()
    with pytest.raises(hil.HilError, match="printed more than 1 MB"):
        hil.run_emulated(str(tmp_path / "fw.elf"), port, timeout=60)
    assert time.time() - t0 < 30                   # not the timeout: the file cap stops it
    assert not _tmp_left()


def test_qemu_timeout_kills_the_whole_process_group(qemu, tmp_path):
    pidf = tmp_path / "child.pid"
    port = qemu(f"sleep 60 & echo $! > {pidf}\nsleep 60")
    t0 = time.time()
    with pytest.raises(hil.HilError, match="did not finish.*timeout after 1 s"):
        hil.run_emulated(str(tmp_path / "fw.elf"), port, timeout=1)
    assert time.time() - t0 < 10
    assert _wait_dead(int(pidf.read_text()))


def test_qemu_run_stops_on_job_cancel(qemu, monkeypatch, tmp_path):
    pidf = tmp_path / "child.pid"
    port = qemu(f"sleep 60 & echo $! > {pidf}\nsleep 60")
    t_cancel = time.time() + 1.0
    monkeypatch.setattr(sai_engine, "_job_cancelled", lambda: time.time() > t_cancel)
    t0 = time.time()
    with pytest.raises(InterruptedError):
        hil.run_emulated(str(tmp_path / "fw.elf"), port, timeout=120)
    assert time.time() - t0 < 10
    assert _wait_dead(int(pidf.read_text()))


def test_qemu_runs_count_against_the_machine_wide_slots(qemu, monkeypatch, tmp_path):
    monkeypatch.setattr(sai_engine, "MAX_PARALLEL", 1)
    port = qemu(OK_UART)
    held = threading.Event()

    def hold():
        with sai_engine.compile_slot(lambda: False):
            held.set()
            time.sleep(1.5)
    t = threading.Thread(target=hold)
    t.start()
    held.wait(5)
    t0 = time.time()
    hil.run_emulated(str(tmp_path / "fw.elf"), port, timeout=30)
    assert time.time() - t0 >= 1.0                 # waited for the busy slot
    t.join()


def test_qemu_failure_message_is_scrubbed(qemu, tmp_path):
    secret = config.DATA_DIR / "jobs" / "job_other_tenant" / "fw.elf"
    port = qemu(f"echo 'SAI-HIL 1 1 4 2'; echo 'DONE fail {secret}'; echo 'boom at {secret}' >&2")
    with pytest.raises(hil.HilError) as e:
        hil.run_emulated(str(tmp_path / "fw.elf"), port, timeout=30)
    assert str(config.DATA_DIR) not in str(e.value) and "did not finish" in str(e.value)


# ---- harness builds and `size` ------------------------------------------------------------------------------------
def _fake_build(monkeypatch, cc: Path):
    monkeypatch.setattr(hil, "cc_for", lambda port: str(cc))


def test_harness_build_error_is_scrubbed(script, monkeypatch, tmp_path):
    leak = f"{config.ROOT}/harness/sai_hil.c"
    cc = script("fake-gcc", f"echo '{leak}:12:3: error: boom' >&2\necho '   12 | int x = secret_source_line;' >&2"
                            "\nexit 1")
    _fake_build(monkeypatch, cc)
    with pytest.raises(hil.HilError) as e:
        hil.build(tmp_path / "b", "qemu-virt-rv32", np.zeros((1, 4), np.int8), tmp_path / "fw")
    msg = str(e.value)
    assert "harness build for qemu-virt-rv32 failed" in msg and "error: boom" in msg
    assert str(config.ROOT) not in msg and "secret_source_line" not in msg


def test_hung_harness_build_is_killed(script, monkeypatch, tmp_path):
    pidf = tmp_path / "cc.pid"
    cc = script("fake-gcc", f"sleep 60 & echo $! > {pidf}\nsleep 60")
    _fake_build(monkeypatch, cc)
    monkeypatch.setattr(hil, "BUILD_TIMEOUT", 1)
    t0 = time.time()
    with pytest.raises(hil.HilError, match="timed out"):
        hil.build(tmp_path / "b", "qemu-virt-rv32", np.zeros((1, 4), np.int8), tmp_path / "fw")
    assert time.time() - t0 < 10
    assert _wait_dead(int(pidf.read_text()))


def test_hung_size_tool_is_bounded(script, monkeypatch, tmp_path):
    size = script("fake-size", "sleep 60")
    monkeypatch.setattr(hil, "SIZE_TIMEOUT", 1)
    t0 = time.time()
    r = hil._size(str(size), tmp_path / "fw.elf")
    assert r.returncode == 1 and time.time() - t0 < 10


def test_build_reads_sizes_and_uses_absolute_paths(script, monkeypatch, tmp_path):
    cc = script("fake-gcc", 'for a; do last=$a; done; : > "$last"')
    script("fake-size", "echo '   text    data     bss'; echo '   1000      20     300 x'")
    _fake_build(monkeypatch, cc)
    monkeypatch.chdir(tmp_path)
    fw = hil.build(Path("b"), "qemu-virt-rv32", np.zeros((1, 4), np.int8), Path("fw"))
    assert Path(fw["elf"]).is_absolute() and Path(fw["elf"]).exists()
    assert (fw["text"], fw["data"], fw["bss"]) == (1000, 20, 300)


# ---- bit-exact host runner -----------------------------------------------------------------------------------------
def test_exact_runner_output_is_binary_safe(script, monkeypatch, tmp_path):
    runner = script("fake-runner", "exec cat")              # echoes the int8 inputs back
    monkeypatch.setattr(exact_eval, "build_runner", lambda model, workdir: workdir.mkdir(exist_ok=True) or runner)
    xq = np.arange(-128, 128, dtype=np.int8).reshape(8, 32)   # every byte value, newlines and 0x00 included
    out = exact_eval.run_exact(tmp_path / "m.onnx", tmp_path / "w", xq)
    assert np.array_equal(out, xq)
    assert not [p.name for p in (tmp_path / "w").iterdir()] and not _tmp_left()


def test_hung_exact_runner_is_killed(script, monkeypatch, tmp_path):
    pidf = tmp_path / "r.pid"
    runner = script("fake-runner", f"sleep 60 & echo $! > {pidf}\nsleep 60")
    monkeypatch.setattr(exact_eval, "build_runner", lambda model, workdir: workdir.mkdir(exist_ok=True) or runner)
    monkeypatch.setattr(exact_eval, "RUN_TIMEOUT", 1)
    with pytest.raises(RuntimeError, match="timed out"):
        exact_eval.run_exact(tmp_path / "m.onnx", tmp_path / "w", np.zeros((2, 4), np.int8))
    assert _wait_dead(int(pidf.read_text()))


def test_exact_runner_short_output_is_a_clear_error(script, monkeypatch, tmp_path):
    runner = script("fake-runner", "head -c 3")
    monkeypatch.setattr(exact_eval, "build_runner", lambda model, workdir: workdir.mkdir(exist_ok=True) or runner)
    with pytest.raises(RuntimeError, match="3 bytes for 2 inputs"):
        exact_eval.run_exact(tmp_path / "m.onnx", tmp_path / "w", np.zeros((2, 4), np.int8))


# ---- platform C library builds --------------------------------------------------------------------------------------
def test_hung_library_build_is_killed_and_leaves_no_file(script, monkeypatch, tmp_path):
    cc = script("fake-cc", 'for a; do last=$a; done\necho partial > "$last"; sleep 60')
    monkeypatch.setattr(preprocess, "BUILD_TIMEOUT", 1)
    out = tmp_path / "lib.tmp.so"
    with pytest.raises(RuntimeError, match="preprocessing build failed.*timed out"):
        preprocess._build([str(cc), "-o", str(out)], "preprocessing build")
    assert not out.exists()


def test_library_build_honours_cancel(script, monkeypatch, tmp_path):
    from backend import features
    cc = script("fake-cc", "sleep 60")
    monkeypatch.setattr(sai_engine, "_job_cancelled", lambda: True)
    with pytest.raises(InterruptedError):
        features._build([str(cc), "-o", str(tmp_path / "x.so")], "feature front end build")


# ---- multi-model plugin ---------------------------------------------------------------------------------------------
def test_multimodel_runs_in_its_workload_dir_and_stops_on_cancel(script, monkeypatch, tmp_path):
    wl = tmp_path / "wl"
    wl.mkdir()
    monkeypatch.setattr(multimodel, "LAUNCHER", str(script("sai-multimodel", "pwd; cat workload.yaml")))
    (wl / "workload.yaml").write_text("schema_version: 1\n")
    r = multimodel.run(["inspect", "workload.yaml"], wl, timeout=30)
    assert r.returncode == 0 and r.stdout.split()[:2] == [str(wl), "schema_version:"]

    pidf = tmp_path / "mm.pid"
    monkeypatch.setattr(multimodel, "LAUNCHER", str(script("sai-multimodel2", f"sleep 60 & echo $! > {pidf}\nsleep 60")))
    t_cancel = time.time() + 1.0
    monkeypatch.setattr(sai_engine, "_job_cancelled", lambda: time.time() > t_cancel)
    t0 = time.time()
    with pytest.raises(InterruptedError):
        multimodel.run(["eval-bundle", "workload.yaml"], wl)
    assert time.time() - t0 < 10
    assert _wait_dead(int(pidf.read_text()))


def test_multimodel_timeout_is_a_typed_failure(script, monkeypatch, tmp_path):
    monkeypatch.setattr(multimodel, "LAUNCHER", str(script("sai-multimodel", "sleep 60")))
    with pytest.raises(sai_engine.SaiFailure, match="timed out"):
        multimodel.run(["inspect", "workload.yaml"], tmp_path, timeout=1)


# ---- model checks -----------------------------------------------------------------------------------------------------
def test_operator_log_never_parses_an_oversized_or_fake_model(monkeypatch, tmp_path):
    import onnx
    calls = []
    real = onnx.load
    monkeypatch.setattr(onnx, "load", lambda *a, **k: calls.append(a) or real(*a, **k))
    fake = tmp_path / "fake.onnx"
    fake.write_bytes(b"PK\x03\x04 this is a zip, not a model")
    assert opgaps._model_ops(fake) == [] and not calls
    big = tmp_path / "big.onnx"
    with open(big, "wb") as f:                          # sparse: no disk used
        f.write(b"\x08\x07")
        f.truncate(4 << 20)
    monkeypatch.setattr(sai_engine, "MAX_MODEL_BYTES", 1 << 20)
    assert opgaps._model_ops(big) == [] and not calls
    from onnx import TensorProto, helper
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    g = helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "g", [x],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])])
    good = tmp_path / "good.onnx"
    onnx.save(helper.make_model(g), str(good))
    assert opgaps._model_ops(good) == ["Relu"] and len(calls) == 1


@pytest.fixture()
def client(monkeypatch):
    from fastapi.testclient import TestClient

    from backend.api import studio
    from backend.app import app
    created = []
    monkeypatch.setattr(studio.pipeline, "create", lambda kind, p, **kw: created.append(p) or {"id": "job_x"})
    with TestClient(app) as c:
        r = c.post("/api/auth/login", json={"email": os.environ["SAI_PLATFORM_ADMIN_EMAIL"],
                                            "password": os.environ["SAI_PLATFORM_ADMIN_PASSWORD"]})
        c.headers["Authorization"] = f"Bearer {r.json()['token']}"
        c.created = created
        yield c


@pytest.mark.parametrize("name,data,why", [("m.onnx", b"not a model at all", "not a valid ONNX"),
                                           ("m.tflite", b"\x00" * 64, "not a valid TFLITE"),
                                           ("m.onnx", b"", "empty")])
def test_explorer_upload_refuses_bad_models_at_upload(client, name, data, why):
    before = set((config.DATA_DIR / "uploads").iterdir())
    r = client.post("/api/explorer/analyze", files={"file": (name, data)}, data={"targets": "md6605"})
    assert r.status_code == 400 and why in r.json()["detail"], r.text
    assert "the uploaded model" in r.json()["detail"]
    assert set((config.DATA_DIR / "uploads").iterdir()) == before and not client.created


def test_explorer_upload_accepts_a_real_model(client):
    import io

    import onnx
    from onnx import TensorProto, helper
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 4])
    g = helper.make_graph([helper.make_node("Relu", ["x"], ["y"])], "g", [x],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4])])
    buf = io.BytesIO()
    onnx.save(helper.make_model(g), buf)
    r = client.post("/api/explorer/analyze", files={"file": ("ok.onnx", buf.getvalue())}, data={"targets": "md6605"})
    assert r.status_code == 200 and r.json()["id"] == "job_x"
    Path(client.created[0]["model_path"]).unlink()


# ---- a cancel is never swallowed --------------------------------------------------------------------------------------
class _Ctx:
    def __init__(self, d: Path):
        self.dir, self.logs = d, []

    def stage(self, *a):
        pass

    def log(self, m):
        self.logs.append(m)

    def cancelled(self):
        return False

    def progress_within(self, *a):
        pass

    def result(self, r):
        self.res = r


def test_archverify_does_not_swallow_a_cancel(monkeypatch, tmp_path):
    from backend import archlib
    monkeypatch.setattr(archlib, "all_visible", lambda *a, **k: [{"id": "a1"}, {"id": "a2"}])
    monkeypatch.setattr(sai_engine, "version", lambda: {"sai": "test"})

    def verify(a, *args, **kw):
        raise sai_engine.Cancelled("cancelled")
    monkeypatch.setattr(archlib, "verify", verify)
    with pytest.raises(InterruptedError):
        pipeline.run_archverify(_Ctx(tmp_path), {})


def _handlers_for(fn_name: str, call: str) -> list[list[str]]:
    """The except clauses (type names, in order) of every try in pipeline.<fn_name> whose body calls `call`."""
    tree = ast.parse(Path(pipeline.__file__).read_text())
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == fn_name)
    out = []
    for t in ast.walk(fn):
        if isinstance(t, ast.Try) and any(isinstance(c, ast.Call) and call in ast.unparse(c.func)
                                          for s in t.body for c in ast.walk(s)):
            out.append([ast.unparse(h.type) if h.type else "" for h in t.handlers])
    return out


@pytest.mark.parametrize("call", ["_device_eval", "_frontend_hil_vectors"])
def test_package_job_reraises_a_cancel_before_its_broad_excepts(call):
    fn = next(n.name for n in ast.walk(ast.parse(Path(pipeline.__file__).read_text()))
              if isinstance(n, ast.FunctionDef) and call in ast.unparse(n) and n.name != call)
    tries = _handlers_for(fn, call)
    assert tries
    for hs in tries:
        assert "Exception" in hs and hs.index("InterruptedError") < hs.index("Exception"), hs
