# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Round 17, real-hardware readiness: the lab agent install kit (install.sh, `init`, `doctor`), calibration runs of
the reference set on one board (job kind `calibration`), the fits (cycles per MAC per plan objective, cycles per
front-end operation), the emulated-vs-measured report, and the board-kind evidence rule."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))
os.environ.setdefault("SAI_PLATFORM_ADMIN_EMAIL", "admin@test.local")
os.environ.setdefault("SAI_PLATFORM_ADMIN_PASSWORD", "admin-pass-123")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))

import board_agent  # noqa: E402

from backend import boards, calibrate, db, hil, sai_engine  # noqa: E402


def _login(c):
    r = c.post("/api/auth/login", json={"email": os.environ["SAI_PLATFORM_ADMIN_EMAIL"],
                                        "password": os.environ["SAI_PLATFORM_ADMIN_PASSWORD"]})
    return {"Authorization": f"Bearer {r.json()['token']}"}


def _wait_job(c, jid, timeout=900):
    for _ in range(timeout):
        j = c.get(f"/api/jobs/{jid}").json()
        if j["status"] in ("succeeded", "failed", "cancelled"):
            return j
        time.sleep(1)
    raise AssertionError(f"job {jid} did not finish")


@pytest.fixture
def scrub():
    """Calibration rows written by a test's jobs are removed afterwards: the session shares one database, and other
    tests read the latency evidence of the same targets."""
    jobs: list[str] = []
    yield jobs
    with db.conn() as c:
        for jid in jobs:
            rids = [r[0] for r in c.execute("SELECT id FROM hil_runs WHERE job_id=?", (jid,))]
            for rid in rids:
                for t in ("calibration", "frontend_calibration", "measurements"):
                    c.execute(f"DELETE FROM {t} WHERE run_id=?", (rid,))
            c.execute("DELETE FROM calibration_points WHERE job_id=?", (jid,))
            c.execute("DELETE FROM calibration_fits WHERE job_id=?", (jid,))


# ---- part 1: install kit, init, doctor ----------------------------------------------------------------------------
def test_reference_clocks_match_the_platforms_targets():
    for t, hz in board_agent.REFERENCE_CLOCK_HZ.items():
        assert sai_engine.TARGETS[t]["clock_hz"] == hz
    for port in ("stm32h753-nucleo", "md6605-evb"):           # the physical ports run at the reference clock
        assert hil.PORTS[port]["clock_hz"] == board_agent.REFERENCE_CLOCK_HZ[hil.PORTS[port]["target"]]


def test_doctor_on_a_machine_without_probes_is_graceful(tmp_path, monkeypatch, capsys):
    empty = tmp_path / "bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))                    # no toolchains, no probe tools, no qemu
    monkeypatch.delenv("SAI_MD6605_GCC", raising=False)
    # no boards.json: a toolchain/probe survey, warnings only
    rows = board_agent.doctor()
    assert {r["group"] for r in rows} >= {"python", "boards", "toolchain", "probes", "serial", "platform"}
    assert not [r for r in rows if r["status"] == "fail"]
    assert any(r["check"] == "pyocd" and r["status"] == "warn" for r in rows)
    # boards.json with a NUCLEO (pyocd) and an MD6605 EVB (J-Link) whose serial ports do not exist
    bj = tmp_path / "boards.json"
    bj.write_text(json.dumps([
        board_agent.make_board("cortex-m7", "pyocd", "LAB-H7", serial="/dev/does-not-exist-0", uid="0668FF"),
        board_agent.make_board("md6605", "jlink", "LAB-MD", serial="/dev/does-not-exist-1"),
        board_agent.make_board("md6605", "qemu", "LAB-QEMU")]))
    rc = board_agent.main(["doctor", "--boards", str(bj)])
    out = capsys.readouterr().out
    assert rc == 1 and "NOT READY" in out
    rows = board_agent.doctor(json.loads(bj.read_text()))
    st = {(r["group"], r["check"]): r for r in rows}
    assert st[("probes", "pyocd")]["status"] == "fail" and "pip install pyocd" in st[("probes", "pyocd")]["fix"]
    assert st[("probes", "JLinkExe")]["status"] == "fail"
    assert st[("serial", "LAB-H7")]["status"] == "fail" and "does not exist" in st[("serial", "LAB-H7")]["detail"]
    assert st[("toolchain", "arm gcc (stm32h753-nucleo)")]["status"] == "fail"
    assert st[("toolchain", "emulator (qemu-virt-rv32)")]["status"] == "fail"
    assert st[("clock", "LAB-H7")]["status"] == "ok" and "480,000,000" in st[("clock", "LAB-H7")]["detail"]
    assert st[("clock", "LAB-MD UART")]["status"] == "warn"          # the MD6605 port's UART is still a stub
    assert st[("clock", "LAB-QEMU")]["status"] == "ok" and "emulated" in st[("clock", "LAB-QEMU")]["detail"]
    assert st[("platform", "server")]["status"] == "skip"
    # a board run off the reference clock is flagged
    off = board_agent.doctor([{**board_agent.make_board("cortex-m7", "pyocd", "LAB-H7B", serial="/dev/x"),
                               "clock_hz": 400_000_000}])
    assert next(r for r in off if r["group"] == "clock")["status"] == "warn"
    # invalid entries are reported, not raised
    bad = board_agent.doctor([{"id": "X", "target": "cortex-m7", "driver": "qemu", "port": "stm32h753-nucleo"}])
    assert next(r for r in bad if r["group"] == "boards")["status"] == "fail"
    assert board_agent.main(["doctor", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)[0]["group"] == "python"


def test_doctor_checks_the_platform_connection_and_token(tmp_path):
    import uvicorn
    from fastapi.testclient import TestClient
    from backend.app import app
    with TestClient(app) as c:
        c.headers.update(_login(c))
        token = c.post("/api/admin/agents", json={"name": "r17-doctor"}).json()["token"]
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
        th = threading.Thread(target=server.run, daemon=True)
        th.start()
        for _ in range(50):
            if server.started:
                break
            time.sleep(0.1)
        try:
            url = f"http://127.0.0.1:{port}"
            rows = {r["check"]: r for r in board_agent.doctor([], url, token) if r["group"] == "platform"}
            assert rows["server"]["status"] == "ok" and rows["agent token"]["status"] == "ok"
            rows = {r["check"]: r for r in board_agent.doctor([], url, "wrong-token") if r["group"] == "platform"}
            assert rows["agent token"]["status"] == "fail" and "Lab agents" in rows["agent token"]["fix"]
            bj = tmp_path / "b.json"
            bj.write_text(json.dumps([board_agent.make_board("md6605", "qemu", "R17-REG-QEMU")]))
            assert board_agent.main(["register", "--server", url, "--token", token, "--boards", str(bj)]) == 0
            assert any(b["id"] == "R17-REG-QEMU" and b["kind"] == "emulated" for b in boards.list_boards())
        finally:
            server.should_exit = True
            th.join(5)
    unreachable = board_agent.doctor([], "http://127.0.0.1:9", "t")
    assert next(r for r in unreachable if r["check"] == "server")["status"] == "fail"


def test_init_writes_a_validated_boards_json(tmp_path, capsys):
    out = tmp_path / "boards.json"
    assert board_agent.main(["init", "--out", str(out), "--target", "cortex-m7", "--serial", "/dev/ttyACM9",
                             "--id", "LAB-H7-01", "--uid", "0668FF", "--uhubctl", "-l 1-1 -p 2"]) == 0
    assert board_agent.main(["init", "--out", str(out), "--append", "--target", "md6605", "--serial", "/dev/ttyUSB9",
                             "--id", "LAB-MD-01"]) == 0
    b = json.loads(out.read_text())
    assert [x["id"] for x in b] == ["LAB-H7-01", "LAB-MD-01"]
    assert b[0] == {"id": "LAB-H7-01", "name": "NUCLEO-H753ZI", "target": "cortex-m7", "port": "stm32h753-nucleo",
                    "driver": "pyocd", "serial": "/dev/ttyACM9", "pyocd_target": "stm32h753zitx", "uid": "0668FF",
                    "power": {"uhubctl": ["-l", "1-1", "-p", "2"]}}
    assert b[1]["driver"] == "jlink" and b[1]["port"] == "md6605-evb" and b[1]["jlink_device"] == "MD6605"
    # the agent builds drivers from it
    agent = board_agent.Agent("http://x", "t", b)
    assert type(agent.drivers["LAB-H7-01"]).__name__ == "PyOcdDriver"
    with pytest.raises(ValueError, match="cannot run port"):
        board_agent.make_board("cortex-m7", "qemu", port="stm32h753-nucleo")
    with pytest.raises(ValueError, match="builds for"):
        board_agent.make_board("md6605", "jlink", port="stm32h753-nucleo", serial="/dev/x")
    capsys.readouterr()
    assert board_agent.main(["init", "--out", str(out), "--target", "md6605", "--driver", "pyocd",
                             "--serial", "/dev/x"]) == 2                            # no md6605 port for pyocd
    assert "no harness port" in capsys.readouterr().err


INSTALL = ROOT / "agent" / "install.sh"


def test_install_script_syntax_and_dry_run(tmp_path):
    assert subprocess.run(["bash", "-n", str(INSTALL)]).returncode == 0
    prefix = tmp_path / "opt"
    conf = tmp_path / "etc"
    env = {**os.environ, "PYTHON": sys.executable}
    r = subprocess.run(["bash", str(INSTALL), "--dry-run", "--server", "http://lab.example:8000", "--token",
                        "tok-SECRET-123", "--prefix", str(prefix), "--conf-dir", str(conf), "--target", "md6605",
                        "--serial", "/dev/ttyUSB7", "--id", "LAB-MD-DRY", "--riscv-gcc", "/opt/xpack/bin/riscv-gcc"],
                       capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0, r.stderr
    out = r.stdout
    for step in ("Copying the agent", "Python environment", "Toolchains and probe tools", "boards.json",
                 "Registering the boards", "systemd service", "Doctor"):
        assert step in out
    assert "-m venv" in out and "pyserial" in out and "systemctl enable --now sai-agent" in out
    assert '"id": "LAB-MD-DRY"' in out and '"driver": "jlink"' in out          # boards.json from the flags
    assert "ExecStart=" in out and "board_agent.py run --boards" in out and "EnvironmentFile=" in out
    assert "SAI_MD6605_GCC=/opt/xpack/bin/riscv-gcc" in out
    assert "tok-SECRET-123" not in out and "<hidden>" in out                 # the token is never printed
    assert not prefix.exists() and not conf.exists()                           # dry run changes nothing
    bad = subprocess.run(["bash", str(INSTALL), "--dry-run", "--bogus"], capture_output=True, text=True, env=env)
    assert bad.returncode == 2 and "unknown option" in bad.stderr
    h = subprocess.run(["bash", str(INSTALL), "--help"], capture_output=True, text=True, env=env)
    assert h.returncode == 0 and "--dry-run" in h.stdout


# ---- part 2: fitting math -------------------------------------------------------------------------------------------
def test_fit_line_recovers_cycles_per_mac_and_overhead():
    rng = np.random.default_rng(0)
    macs = np.array([16_000, 24_000, 39_000, 48_000, 64_000, 264_000, 2_544_768], float)
    cyc = 1.35 * macs + 2400 + rng.normal(0, 50, len(macs))
    f = calibrate.fit_line(list(zip(macs, cyc)))
    assert f["slope"] == pytest.approx(1.35, rel=1e-3) and f["overhead"] == pytest.approx(2400, abs=200)
    assert f["samples"] == 7 and f["residual"] < 0.01
    # a negative intercept (noise on few points) refits through the origin
    g = calibrate.fit_line([(1000, 900), (2000, 2100)])
    assert g["overhead"] == 0.0 and g["slope"] == pytest.approx((1000 * 900 + 2000 * 2100) / (1000 ** 2 + 2000 ** 2))
    # one point: the ratio
    assert calibrate.fit_line([(1000, 3000)])["slope"] == 3.0
    with pytest.raises(ValueError):
        calibrate.fit_line([])
    r = calibrate.fit_ratio([(1000, 31_000), (2000, 60_000), (4000, 120_400)])
    assert r["slope"] == pytest.approx(30.1) and r["overhead"] == 0.0          # median of 31, 30, 30.1


def test_fits_never_mix_evidence_kinds():
    base = {"target": "md6605", "scope": "model", "key": "fast", "ops": None}
    pts = ([{**base, "macs": m, "counted": int(2.0 * m + 1000), "evidence": "emulated_instructions"}
            for m in (10_000, 20_000, 40_000)]
           + [{**base, "macs": m, "counted": int(5.0 * m + 3000), "evidence": "measured"} for m in (10_000, 40_000)]
           + [{**base, "macs": 30_000, "counted": 1, "evidence": None}]              # no evidence: ignored
           + [{"target": "md6605", "scope": "frontend", "key": "logband_stft_stream", "macs": None, "ops": 1000,
               "counted": 25_000, "evidence": "emulated_instructions"}])
    fits = {(f["scope"], f["key"], f["evidence"]): f for f in calibrate.fit_points(pts)}
    assert set(fits) == {("model", "fast", "emulated_instructions"), ("model", "fast", "measured"),
                         ("frontend", "logband_stft_stream", "emulated_instructions")}
    assert fits[("model", "fast", "emulated_instructions")]["slope"] == pytest.approx(2.0, rel=1e-3)
    assert fits[("model", "fast", "measured")]["slope"] == pytest.approx(5.0, rel=1e-3)
    assert fits[("frontend", "logband_stft_stream", "emulated_instructions")]["slope"] == pytest.approx(25.0)


def test_reference_set_per_target():
    m7 = [e["id"] for e in calibrate.reference_set("cortex-m7")]
    md = [e["id"] for e in calibrate.reference_set("md6605")]
    assert "mlperf-kws-dscnn" in m7 and "mlperf-kws-dscnn" not in md               # 8 KB SRAM: no DS-CNN
    assert {"fe-spectrogram", "fe-minirocket-stream"} <= set(m7) & set(md)
    with pytest.raises(ValueError, match="unknown reference"):
        calibrate.reference_set("md6605", ["nope"])


# ---- part 4: the evidence of a run comes from the boards row ------------------------------------------------------
def test_physical_evidence_gating():
    db.init()
    boards.register("lab-r17-gate", [{"id": "R17-PHYS-M7", "target": "cortex-m7"},
                                     {"id": "R17-EMU-M7", "target": "cortex-m7", "emulated": True}])
    kinds = {b["id"]: b["kind"] for b in boards.list_boards()}
    assert kinds["R17-PHYS-M7"] == "physical" and kinds["R17-EMU-M7"] == "emulated"
    with db.conn() as c:
        before = c.execute("SELECT COUNT(*) FROM calibration").fetchone()[0]
    req = {"macs": 100_000, "objective": "fast", "plan_digest": "r17-gate", "expected_outputs": [[1, 2]]}
    rids = []
    # an emulated board claiming to be physical (and at the reference clock) is still emulated
    r = boards.request_run("job_r17_gate", "cortex-m7", "R17-EMU-M7", req)
    rids.append(r["id"])
    boards.claim("lab-r17-gate")
    run = boards.complete(r["id"], {"ok": True, "emulated": False, "simulated": False, "outputs": [[1, 2]],
                                    "cycles": 150_000, "config": {"clock": "480000000"}}, agent_id="lab-r17-gate")
    assert run["result"]["emulated"] is True and run["result"]["board_kind"] == "emulated"
    assert boards.evidence_of("emulated", "cortex-m7", run["result"]) == "emulated_icount"
    with db.conn() as c:
        assert c.execute("SELECT COUNT(*) FROM calibration").fetchone()[0] == before
    # a physical board claiming to be emulated is measured; another clock is never calibration
    for clock, expect in (("400000000", "measured_off_clock"), ("480000000", "measured")):
        r = boards.request_run("job_r17_gate", "cortex-m7", "R17-PHYS-M7", req)
        rids.append(r["id"])
        boards.claim("lab-r17-gate")
        run = boards.complete(r["id"], {"ok": True, "emulated": True, "outputs": [[1, 2]], "cycles": 140_000,
                                        "config": {"clock": clock}}, agent_id="lab-r17-gate")
        assert run["result"]["board_kind"] == "physical"
        assert boards.evidence_of("physical", "cortex-m7", run["result"]) == expect
    with db.conn() as c:
        assert c.execute("SELECT COUNT(*) FROM calibration").fetchone()[0] == before + 1
        for rid in rids:
            for t in ("calibration", "measurements"):
                c.execute(f"DELETE FROM {t} WHERE run_id=?", (rid,))
    assert boards.evidence_of("simulated", "cortex-m7", {}) is None and boards.evidence_of(None, "md6605", {}) is None
    assert boards.evidence_of("emulated", "md6605", {"config": {"counts": "instructions"}}) == "emulated_instructions"


class _FakeLab(threading.Thread):
    """A lab agent in the test process: claims the runs of its boards and reports cycles that follow a known law
    (cycles = 1.5 MACs + 1200, front end 40 cycles/op) with the expected outputs, at the reference clock."""

    def __init__(self, agent_id: str, emulated: bool):
        super().__init__(daemon=True)
        self.agent_id, self.emulated, self.stop = agent_id, emulated, threading.Event()

    def run(self):
        while not self.stop.is_set():
            boards.heartbeat(self.agent_id)
            run = boards.claim(self.agent_id)
            if run:
                req = boards.get_run(run["id"])["request"]
                fe = req.get("frontend_estimate") or {}
                boards.complete(run["id"], {
                    "ok": True, "outputs": req["expected_outputs"], "cycles": int(1.5 * req["macs"] + 1200),
                    "frontend_cycles": int(40 * fe["ops"]) if fe.get("ops") else None,
                    "config": {"clock": str(sai_engine.TARGETS[run["target"]]["clock_hz"])} if not self.emulated
                    else {"clock": "emulated", "counts": "instructions"}}, agent_id=self.agent_id)
            self.stop.wait(0.2)


def _fake_items(monkeypatch):
    """Reference programs without SAI: the job's prepare step returns synthetic programs (MACs of the real
    reference models, a front end with a known operation count)."""
    macs = {"tpl-gas-sense": 15_952, "tpl-battery-soh": 23_952, "tpl-dcdc-fault": 38_992}

    def model(entry, target, objectives, d):
        return [{"item": entry["id"], "scope": "model", "key": o, "objective": o, "macs": macs[entry["id"]],
                 "ops": None, "plan_digest": f"r17-{entry['id']}-{o}", "build_dir": str(d), "vectors_dir": None,
                 "model_path": str(d / "model.onnx"), "expected": np.array([[3, -4, 5]]), "frontend": None}
                for o in objectives]

    def frontend(entry, target, d):
        return [{"item": entry["id"], "scope": "frontend", "key": "logband_stft_stream", "objective": "fast",
                 "macs": 4_000, "ops": 50_000, "plan_digest": f"r17-{entry['id']}", "build_dir": str(d),
                 "vectors_dir": None, "model_path": str(d / "model.onnx"), "expected": np.array([[1, 1, 0]]),
                 "frontend": {"kind": "logband_stft_stream", "ops": 50_000}}]
    monkeypatch.setattr(calibrate, "prepare_model", model)
    monkeypatch.setattr(calibrate, "prepare_frontend", frontend)
    monkeypatch.setattr(sai_engine, "available", lambda: True)


@pytest.mark.parametrize("emulated", [False, True])
def test_calibration_job_on_a_physical_and_an_emulated_board(monkeypatch, scrub, emulated):
    """The job machinery end to end without SAI or QEMU: queue runs on one board, wait for the lab, fit, store with
    evidence and the board id; physical points replace the latency heuristic, emulated ones never do."""
    from fastapi.testclient import TestClient
    from backend.app import app
    _fake_items(monkeypatch)
    agent, bid = ("lab-r17-emu", "R17-CAL-EMU") if emulated else ("lab-r17-phys", "R17-CAL-H7")
    with TestClient(app) as c:
        c.headers.update(_login(c))
        boards.register(agent, [{"id": bid, "name": bid, "target": "cortex-m7", **({"emulated": True} if emulated
                                                                                   else {})}])
        lab = _FakeLab(agent, emulated)
        lab.start()
        try:
            with db.conn() as cc:
                cal_before = cc.execute("SELECT COUNT(*) FROM calibration").fetchone()[0]
            r = c.post(f"/api/boards/{bid}/calibrate", json={
                "models": ["tpl-gas-sense", "tpl-battery-soh", "tpl-dcdc-fault", "fe-spectrogram"],
                "objectives": ["fast", "min-ram"]})
            assert r.status_code == 200, r.text
            scrub.append(r.json()["id"])
            again = c.post(f"/api/boards/{bid}/calibrate", json={})
            assert again.status_code == 409                                   # one calibration per board at a time
            j = _wait_job(c, r.json()["id"], 120)
        finally:
            lab.stop.set()
            lab.join(5)
        assert j["status"] == "succeeded", (j["error"], [x["line"] for x in j.get("logs", [])][-20:])
        res = j["result"]
        ev = "emulated_instructions" if emulated else "measured"
        assert res["board_kind"] == ("emulated" if emulated else "physical") and not res["failures"]
        assert len(res["runs"]) == 7 and {p["evidence"] for p in res["points"]} == {ev}
        assert all(p["board_id"] == bid for p in res["points"])
        fits = {(f["scope"], f["key"]): f for f in res["fits"]}
        assert fits[("model", "fast")]["slope"] == pytest.approx(1.5, rel=1e-3)
        assert fits[("model", "fast")]["overhead"] == pytest.approx(1200, abs=5)
        assert fits[("model", "fast")]["samples"] == 4                          # 3 models + the front end's model
        assert fits[("model", "min-ram")]["samples"] == 3
        assert fits[("frontend", "logband_stft_stream")]["slope"] == pytest.approx(40.0)
        with db.conn() as cc:
            stored = cc.execute("SELECT COUNT(*), MIN(board_id), MIN(evidence) FROM calibration_fits WHERE job_id=?",
                                (j["id"],)).fetchone()
        assert stored[0] == 3 and stored[1] == bid and stored[2] == ev
        lat = sai_engine.latency("cortex-m7", "fast", 20_000, boards.calibration(), None)
        rep = c.get("/api/calibration/report?target=cortex-m7").json()
        rows = {(x["item"], x["key"]): x for x in rep["rows"]}
        gas = rows[("tpl-gas-sense", "fast")]
        if emulated:
            with db.conn() as cc:                            # emulated points never enter the latency model
                assert cc.execute("SELECT COUNT(*) FROM calibration").fetchone()[0] == cal_before
            assert gas["emulated"]["count"] == int(1.5 * 15_952 + 1200) and gas["measured"] is None
            assert gas["error"]["fit_vs_emulated"] == pytest.approx(0.0, abs=1e-3)
            assert gas["planning"]["evidence"] != "measured"
        else:
            assert lat["evidence"] == "calibrated"                            # the heuristic is replaced
            with db.conn() as cc:
                assert cc.execute("SELECT COUNT(*) FROM calibration").fetchone()[0] == cal_before + 7
            assert gas["measured"]["cycles"] == int(1.5 * 15_952 + 1200) and bid in gas["measured"]["boards"]
            assert gas["fit"]["evidence"] == "measured"
            assert gas["error"]["fit_vs_measured"] == pytest.approx(0.0, abs=1e-3)
            assert gas["planning"]["evidence"] == "calibrated"
            fe = rows[("fe-spectrogram", "logband_stft_stream")]
            assert fe["measured"]["cycles"] == 40 * 50_000 and fe["planning"]["evidence"] == "calibrated"
            assert rep["note"] is None and bid in rep["physical_boards"]
            summ = {(s["scope"], s["key"]): s for s in rep["summary"]}
            assert summ[("model", "fast")]["measured"]["slope"] == pytest.approx(1.5, rel=1e-3)
        assert c.get("/api/calibration/report?target=esp32").status_code == 404


def test_report_compares_emulated_fit_and_measured(scrub):
    """Synthetic points of one target: the emulated count, the measured median and the errors per program."""
    db.init()
    jid = "job_r17_report"
    scrub.append(jid)
    pts = [{"run_id": "r1", "target": "md6605", "item": "tpl-gas-sense", "scope": "model", "key": "min-code",
            "macs": 15_952, "ops": None, "counted": 60_000, "evidence": "emulated_instructions"},
           {"run_id": "r2", "target": "md6605", "item": "tpl-dcdc-fault", "scope": "model", "key": "min-code",
            "macs": 38_992, "ops": None, "counted": 140_000, "evidence": "emulated_instructions"},
           {"run_id": "r3", "target": "md6605", "item": "tpl-gas-sense", "scope": "model", "key": "min-code",
            "macs": 15_952, "ops": None, "counted": 90_000, "evidence": "measured"},
           {"run_id": "r4", "target": "md6605", "item": "tpl-dcdc-fault", "scope": "model", "key": "min-code",
            "macs": 38_992, "ops": None, "counted": 210_000, "evidence": "measured"}]
    calibrate.record(jid, "R17-RPT", pts, calibrate.fit_points(pts))
    rep = calibrate.report("md6605")
    rows = {(x["item"], x["key"]): x for x in rep["rows"]}
    g = rows[("tpl-gas-sense", "min-code")]
    assert g["emulated"]["count"] == 60_000 and g["measured"]["cycles"] == 90_000
    assert g["error"]["emulated_vs_measured"] == pytest.approx(60_000 / 90_000 - 1, abs=1e-4)
    assert g["fit"]["evidence"] == "measured"                    # the measured fit wins over the emulated one
    assert g["error"]["fit_vs_measured"] == pytest.approx(0.0, abs=1e-3)       # two points: an exact line
    s = next(x for x in rep["summary"] if x["key"] == "min-code")
    assert s["emulation_off_by"] == pytest.approx(s["emulated"]["slope"] / s["measured"]["slope"] - 1, abs=1e-4)
    assert s["planning"] == sai_engine.CYCLES_PER_MAC[("md6605", "min-code")]


def test_calibrate_endpoint_refuses_unknown_and_simulated_boards():
    from fastapi.testclient import TestClient
    from backend.app import app
    with TestClient(app) as c:
        c.headers.update(_login(c))
        assert c.post("/api/boards/NOPE-1/calibrate", json={}).status_code == 404
        boards.register("lab-r17-sim", [{"id": "R17-SIM-1", "target": "md6605"}], simulated=True)
        r = c.post("/api/boards/R17-SIM-1/calibrate", json={})
        assert r.status_code == 400 and "simulated" in r.json()["detail"]
        boards.register("lab-r17-x", [{"id": "R17-EMU-X", "target": "md6605", "emulated": True}])
        assert c.post("/api/boards/R17-EMU-X/calibrate", json={"objectives": ["turbo"]}).status_code == 400
        assert c.post("/api/boards/R17-EMU-X/calibrate", json={"models": ["mlperf-kws-dscnn"]}).status_code == 400
        refs = c.get("/api/calibration/references").json()
        assert {"md6605", "cortex-m7"} <= set(refs)


# ---- end to end on the in-process emulated boards (QEMU + toolchains + SAI) ---------------------------------------
def _qemu_ready(port):
    return sai_engine.available() and hil.available(port)


@pytest.mark.parametrize("board,port,models,objectives,evidence", [
    ("QEMU-RV32-01", "qemu-virt-rv32", ["tpl-gas-sense", "tpl-battery-soh", "fe-spectrogram", "fe-minirocket-stream"],
     ["fast", "min-ram"], "emulated_instructions"),
    ("QEMU-M7-01", "qemu-mps2-an500", ["tpl-gas-sense", "tpl-dcdc-fault", "fe-spectrogram"], ["fast"],
     "emulated_icount")])
def test_calibration_end_to_end_on_the_emulated_board(scrub, board, port, models, objectives, evidence):
    if not (_qemu_ready(port) and boards.EmulatedAgent.usable()):
        pytest.skip("sai, MCU toolchains or QEMU missing")
    from fastapi.testclient import TestClient
    from backend.app import app
    with TestClient(app) as c:
        c.headers.update(_login(c))
        for _ in range(30):                                   # the in-process emulated lab registers at startup
            if any(b["id"] == board and b["online"] for b in boards.list_boards()):
                break
            time.sleep(0.5)
        with db.conn() as cc:
            cal_before = cc.execute("SELECT COUNT(*) FROM calibration").fetchone()[0]
        r = c.post(f"/api/boards/{board}/calibrate", json={"models": models, "objectives": objectives})
        assert r.status_code == 200, r.text
        scrub.append(r.json()["id"])
        j = _wait_job(c, r.json()["id"], 1800)
        logs = [x["line"] for x in c.get(f"/api/jobs/{j['id']}").json().get("logs", [])]
        assert j["status"] == "succeeded", (j["error"], logs[-30:])
        res = j["result"]
        assert not res["failures"] and not res["skipped"], (res["failures"], res["skipped"])
        assert res["board_kind"] == "emulated" and {p["evidence"] for p in res["points"]} == {evidence}
        fits = {(f["scope"], f["key"]): f for f in res["fits"]}
        for o in objectives:
            assert fits[("model", o)]["slope"] > 0 and fits[("model", o)]["evidence"] == evidence
        fe_kinds = {f[1] for f in fits if f[0] == "frontend"}
        assert "logband_stft_stream" in fe_kinds
        if "fe-minirocket-stream" in models:
            assert "minirocket_stream" in fe_kinds
        with db.conn() as cc:                                # emulation never calibrates latency
            assert cc.execute("SELECT COUNT(*) FROM calibration").fetchone()[0] == cal_before
        rep = c.get(f"/api/calibration/report?target={hil.PORTS[port]['target']}").json()
        rows = [x for x in rep["rows"] if x["emulated"] and x["emulated"]["job"] == j["id"]]
        assert rows and all(x["measured"] is None or x["measured"]["runs"] for x in rows)
        assert all(x["fit"]["evidence"] in calibrate.EMULATED for x in rows if not x["measured"])
        runs = {x["id"]: x for x in boards.list_runs(j["id"], limit=50)}
        assert all(x["result"]["outputs_match"] is True for x in runs.values())   # bit-exact on the emulated ISA
