"""Round 22, board farm: the lab agent protocol as an untrusted network peer (and the agent as a client of an
untrusted server), board run leases / cancel / fairness, VPC worker limits and recordings limits."""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import tempfile
import threading
import time
import urllib.error
import uuid
import zipfile
from pathlib import Path

os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))
os.environ.setdefault("SAI_PLATFORM_ADMIN_EMAIL", "admin@test.local")
os.environ.setdefault("SAI_PLATFORM_ADMIN_PASSWORD", "admin-pass-123")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from backend import auth, boards, config, data, db, hil, recordings, vpc  # noqa: E402
from tests import lab_helper  # noqa: E402

db.init()
with db.exclusive("bootstrap"):
    auth.bootstrap()

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "agent"))
sys.path.insert(0, str(ROOT / "tools"))
import board_agent  # noqa: E402


def _uid(p: str) -> str:
    return f"{p}{uuid.uuid4().hex[:8]}"


def _client():
    from fastapi.testclient import TestClient
    from backend.app import app
    return TestClient(app)                 # no lifespan: no in-process labs or workers


def _h(tok):
    return {"Authorization": f"Bearer {tok}"}


@pytest.fixture(autouse=True)
def quiet():
    with db.conn() as c:                   # runs left queued by other tests are not this file's business
        c.execute("UPDATE hil_runs SET status='failed' WHERE status='queued'")
    with lab_helper.quiet_labs():
        yield


def _agent_board(target="md6605", **extra):
    agent, token = auth.create_agent(_uid("lab-r22-"))
    bid = _uid("R22-")
    boards.register(agent["id"], [{"id": bid, "target": target, **extra}])
    return agent["id"], token, bid


def _fail_count(bid):
    with db.conn() as c:
        return c.execute("SELECT fail_count, status FROM boards WHERE id=?", (bid,)).fetchone()


# ---- results: duplicates, replays, late results, hostile payloads ---------------------------------------------------
def test_replayed_result_after_a_stale_read_changes_nothing(monkeypatch):
    aid, _, bid = _agent_board()
    run = boards.request_run("job_r22dup", "md6605", bid, {"expected_outputs": [[1, 2]]})
    assert boards.claim(aid)["id"] == run["id"]
    stale = boards.get_run(run["id"])                      # both requests read the run while it was running
    boards.complete(run["id"], {"ok": False, "error": "flash failed"}, agent_id=aid)
    assert _fail_count(bid)[0] == 1
    monkeypatch.setattr(boards, "get_run", lambda rid: dict(stale) if rid == run["id"] else None)
    with pytest.raises(PermissionError):                   # the duplicate loses at the conditional update
        boards.complete(run["id"], {"ok": False, "error": "flash failed"}, agent_id=aid)
    monkeypatch.undo()
    assert _fail_count(bid)[0] == 1                        # not counted twice toward quarantine
    assert boards.get_run(run["id"])["status"] == "failed"


def test_late_in_process_result_after_a_reap_does_not_overwrite_or_free_a_busy_board():
    aid, _, bid = _agent_board()
    old = boards.request_run("job_r22late", "md6605", bid, {})
    assert boards.claim(aid)["id"] == old["id"]
    with db.conn() as c:
        c.execute("UPDATE hil_runs SET updated=? WHERE id=?", (db.now() - boards.RUN_LEASE_S - 5, old["id"]))
    boards.reap_runs()
    assert boards.get_run(old["id"])["status"] == "failed"
    assert _fail_count(bid)[0] == 1                        # a hung board counts toward quarantine
    new = boards.request_run("job_r22late2", "md6605", bid, {})
    assert boards.claim(aid)["id"] == new["id"]
    r = boards.complete(old["id"], {"ok": True, "outputs": []})   # in-process lab, no agent check
    assert r["status"] == "failed"
    assert _fail_count(bid)[1] == "busy" and boards.get_run(new["id"])["status"] == "running"


def test_hostile_result_payloads_are_answered_not_crashed():
    aid, token, bid = _agent_board()
    c = _client()
    for body in ('{"ok": true, "outputs": [[1, 2]], "cycles": 1e999}',                 # inf
                 '{"ok": true, "outputs": [[1, 2]], "cycles": 100000000000000000000000000000}',
                 '{"ok": "false", "outputs": [["a", {"b": 1}]], "cycles": -5, "latency_ms": NaN}',
                 '{"ok": true, "outputs": [[[[1]]]], "config": {"' + "k" * 10 + '": 1}, "log": "not a list"}',
                 '{"ok": true, "outputs": [' + ",".join(["[0]"] * 5000) + '], "cycles": 7}'):
        run = boards.request_run(_uid("job_r22h"), "md6605", bid, {"expected_outputs": [[1, 2]], "macs": 10,
                                                                     "objective": "fast", "plan_digest": "r22h"})
        assert boards.claim(aid)["id"] == run["id"]
        r = c.post(f"/api/agent/runs/{run['id']}/result", content=body,
                   headers={**_h(token), "Content-Type": "application/json"})
        assert r.status_code == 200, r.text
        got = boards.get_run(run["id"])
        res = got["result"]
        assert "cycles" not in res or 0 <= res["cycles"] <= boards.MAX_COUNT
        assert got["status"] == ("succeeded" if body.startswith('{"ok": true, "outputs": [[1, 2]]') else "failed")
        with db.conn() as cc:
            assert cc.execute("SELECT COUNT(*) FROM calibration WHERE run_id=? AND cycles<0", (run["id"],)).fetchone()[0] == 0
            cc.execute("DELETE FROM calibration WHERE run_id=?", (run["id"],))
            cc.execute("DELETE FROM measurements WHERE run_id=?", (run["id"],))
            cc.execute("UPDATE boards SET status='idle', fail_count=0 WHERE id=?", (bid,))
    # error text from the agent is scrubbed of absolute paths before customers see it
    run = boards.request_run(_uid("job_r22h"), "md6605", bid, {})
    boards.claim(aid)
    r = boards.complete(run["id"], {"ok": False, "error": "gcc: /home/lab/secret/dir/x.c: error"}, agent_id=aid)
    assert "/home/lab" not in r["result"]["error"]


def test_malformed_register_and_poll_bodies_are_400_not_500():
    _, token, _ = _agent_board()
    c = _client()
    for body in ({"boards": "abc"}, {"boards": [1, 2]}, {"boards": [{"id": "X", "target": "md6605",
                                                                     "blob": "x" * 10000}]},
                 {"boards": [{"target": "md6605"}] * 100}):
        r = c.post("/api/agent/register", json=body, headers=_h(token))
        assert r.status_code == 400, (body if len(str(body)) < 200 else "big", r.text)
    for body in ({"health": [1]}, {"health": {"b": "x" * 5000}}, {"health": {f"b{i}": {} for i in range(100)}}):
        assert c.post("/api/agent/poll", json=body, headers=_h(token)).status_code == 400


# ---- the package: only the held run, with its checksum ---------------------------------------------------------------
def test_package_only_for_the_run_the_agent_holds_and_carries_its_sha256():
    aid, token, bid = _agent_board()
    jid = _uid("job_r22pkg")
    jd = config.DATA_DIR / "jobs" / jid
    jd.mkdir(parents=True)
    (jd / "package.zip").write_bytes(b"PK-not-really-a-zip")
    run = boards.request_run(jid, "md6605", bid, {})
    c = _client()
    assert c.get(f"/api/agent/runs/{run['id']}/package", headers=_h(token)).status_code == 409   # queued, not held
    assert boards.claim(aid)["id"] == run["id"]
    r = c.get(f"/api/agent/runs/{run['id']}/package", headers=_h(token))
    assert r.status_code == 200
    assert r.headers["X-SAI-Package-SHA256"] == hashlib.sha256(b"PK-not-really-a-zip").hexdigest()
    boards.complete(run["id"], {"ok": True}, agent_id=aid)
    assert c.get(f"/api/agent/runs/{run['id']}/package", headers=_h(token)).status_code == 409   # finished


# ---- leases: an agent that restarted mid-run --------------------------------------------------------------------------
def test_idle_poll_re_leases_a_run_the_agent_lost_once_then_fails_it():
    aid, token, bid = _agent_board()
    run = boards.request_run(_uid("job_r22lease"), "md6605", None, {"expected_outputs": [[0]]}, org_id="org_r22l")
    c = _client()
    got = c.post("/api/agent/poll", json={"health": {bid: {"probe": "ok"}}}, headers=_h(token)).json()["run"]
    assert got["id"] == run["id"] and "_lease" not in got["request"]
    # the agent restarts: its first idle poll shows it does not hold the run -> queued again and handed out again
    got2 = c.post("/api/agent/poll", json={"health": {bid: {"probe": "ok"}}}, headers=_h(token)).json()["run"]
    assert got2 and got2["id"] == run["id"]
    after = boards.get_run(run["id"])
    assert after["status"] == "running" and after["request"]["_lease"]["n"] == 2
    assert after["request"]["_lease"]["any_board"] is True
    # lost again: no more leases -> failed with the reason, board free at once
    assert c.post("/api/agent/poll", json={"health": {bid: {}}}, headers=_h(token)).json()["run"] is None
    end = boards.get_run(run["id"])
    assert end["status"] == "failed" and "lost the run" in end["result"]["error"]
    assert _fail_count(bid)[1] == "idle"
    # a busy agent's heartbeat never releases its run
    run2 = boards.request_run(_uid("job_r22lease"), "md6605", bid, {})
    c.post("/api/agent/poll", json={"health": {bid: {}}}, headers=_h(token))
    ans = c.post("/api/agent/poll", json={"health": {}, "heartbeat_only": True, "run_id": run2["id"]},
                 headers=_h(token)).json()
    assert ans == {"run": None, "cancelled": False} and boards.get_run(run2["id"])["status"] == "running"


# ---- cancel ---------------------------------------------------------------------------------------------------------
def _org_user(tag):
    c = _client()
    ah = _h(c.post("/api/auth/login", json={"email": os.environ["SAI_PLATFORM_ADMIN_EMAIL"],
                                            "password": os.environ["SAI_PLATFORM_ADMIN_PASSWORD"]}).json()["token"])
    org = c.post("/api/admin/orgs", headers=ah, json={"name": f"R22 {tag}", "tier": "professional"}).json()
    email = f"eng-{tag}@r22-{tag}.test"
    r = c.post("/api/admin/users", headers=ah, json={"email": email, "name": "e", "role": "engineer",
                                                     "password": "password-123", "org_id": org["id"]})
    assert r.status_code == 200, r.text
    tok = c.post("/api/auth/login", json={"email": email, "password": "password-123"}).json()["token"]
    return org, _h(tok)


def test_cancel_a_running_board_run_frees_the_board_and_tells_the_agent():
    aid, token, bid = _agent_board()
    org, uh = _org_user(uuid.uuid4().hex[:6])
    other, oh = _org_user(uuid.uuid4().hex[:6])
    run = boards.request_run(_uid("job_r22c"), "md6605", bid, {}, org_id=org["id"])
    c = _client()
    assert c.post("/api/agent/poll", json={}, headers=_h(token)).json()["run"]["id"] == run["id"]
    assert c.post(f"/api/boards/runs/{run['id']}/cancel", headers=oh).status_code == 404      # another tenant
    r = c.post(f"/api/boards/runs/{run['id']}/cancel", headers=uh)
    assert r.status_code == 200 and r.json()["status"] == "cancelled"
    assert _fail_count(bid)[1] == "idle"
    hb = c.post("/api/agent/poll", json={"health": {}, "heartbeat_only": True, "run_id": run["id"]},
                headers=_h(token)).json()
    assert hb["cancelled"] is True
    late = c.post(f"/api/agent/runs/{run['id']}/result", json={"ok": True}, headers=_h(token))
    assert late.status_code == 409 and boards.get_run(run["id"])["status"] == "cancelled"
    # a queued and a preparing run cancel too (the preparing one cancels its build job)
    q = boards.request_run(_uid("job_r22c"), "md6605", bid, {}, org_id=org["id"])
    assert boards.cancel_run(q["id"])["status"] == "cancelled"
    jid = _uid("job_r22prep")
    with db.conn() as cc:
        cc.execute("INSERT INTO jobs (id, kind, status, stages, params, created, updated, attempts, cancel_requested,"
                   " priority, progress) VALUES (?,?,?,?,?,?,?,0,0,0,0)",
                   (jid, "boardprep", "queued", "[]", "{}", db.now(), db.now()))
    p = boards.request_run(_uid("job_r22c"), "md6605", bid, {"prep_job": jid}, status="preparing")
    assert boards.cancel_run(p["id"])["status"] == "cancelled"
    with db.conn() as cc:
        assert cc.execute("SELECT status FROM jobs WHERE id=?", (jid,)).fetchone()[0] == "cancelled"


def test_agent_stops_at_the_next_step_when_the_server_cancels(tmp_path, monkeypatch):
    monkeypatch.setattr(board_agent, "HEARTBEAT_S", 0.01)
    a = board_agent.Agent("http://server.invalid", "t", [{"id": "B1", "target": "md6605", "port": "qemu-virt-rv32",
                                                         "driver": "qemu"}], work=tmp_path / "w")
    posted, gate = [], threading.Event()

    def fake_req(method, path, body=None, **kw):
        if path == "/api/agent/poll":
            gate.set()
            return {"run": None, "cancelled": True}
        if path.endswith("/result"):
            posted.append(body)
            return {}
        raise AssertionError(path)

    def fetch(rid, work):
        assert gate.wait(5)
        time.sleep(0.05)
        return work
    monkeypatch.setattr(a, "_req", fake_req)
    monkeypatch.setattr(a, "_fetch_package", fetch)
    monkeypatch.setattr(board_agent.hil, "build", lambda *a, **k: pytest.fail("built a cancelled run"))
    a.execute({"id": "hil_0123456789", "board_id": "B1", "request": {}})
    assert posted == []                                  # nothing built, flashed or posted


# ---- fairness -----------------------------------------------------------------------------------------------------
def test_claim_gives_the_board_to_the_tenant_with_fewer_runs_on_boards():
    agent, _ = auth.create_agent(_uid("lab-r22f-"))
    b1, b2 = _uid("R22F-"), _uid("R22F-")
    boards.register(agent["id"], [{"id": b1, "target": "md6605"}])
    big, small = _uid("org_big"), _uid("org_small")
    first = boards.request_run(_uid("job_f"), "md6605", None, {}, org_id=big)
    assert boards.claim(agent["id"])["id"] == first["id"]          # big tenant now has a run on a board
    backlog = [boards.request_run(_uid("job_f"), "md6605", None, {}, org_id=big) for _ in range(3)]
    time.sleep(0.01)
    late = boards.request_run(_uid("job_f"), "md6605", None, {}, org_id=small)
    boards.register(agent["id"], [{"id": b1, "target": "md6605"}, {"id": b2, "target": "md6605"}])
    assert boards.claim(agent["id"])["id"] == late["id"]            # not the big tenant's older backlog
    for r in backlog + [first, late]:
        boards.cancel_run(r["id"])


# ---- harness output from a board -----------------------------------------------------------------------------------
def test_harness_parser_bounds_what_a_board_announces():
    t0 = time.time()
    with pytest.raises(hil.HilError):
        hil.parse("SAI-HIL 1 1000000000 4 4\nDONE ok\n")
    with pytest.raises(hil.HilError):
        hil.parse("SAI-HIL 1 1 4 1\nOUT 99999999 00\nDONE ok\n")
    assert time.time() - t0 < 1
    assert hil.parse("SAI-HIL 1 1 4 1\nOUT 0 7f\nDONE ok\n")["outputs"] == [[127]]


# ---- the agent as a client of an untrusted server ------------------------------------------------------------------
def _zip(entries: dict, links=()) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, blob in entries.items():
            z.writestr(name, blob)
        for name in links:
            zi = zipfile.ZipInfo(name)
            zi.external_attr = (0o120777 << 16)
            z.writestr(zi, "/etc/passwd")
    return buf.getvalue()


@pytest.mark.parametrize("bad", [{"../evil.txt": "x"}, {"/abs/evil.txt": "x"}, {"sai_package/../../x": "x"},
                                 {"C:/win.txt": "x"}])
def test_agent_refuses_zip_slip_entries(tmp_path, bad):
    with pytest.raises(board_agent.AgentError):
        board_agent.safe_extract(_zip(bad), tmp_path / "w")
    assert not (tmp_path / "evil.txt").exists() and not (tmp_path / "w").exists()


def test_agent_refuses_symlinks_and_too_many_files(tmp_path, monkeypatch):
    with pytest.raises(board_agent.AgentError, match="not a plain file"):
        board_agent.safe_extract(_zip({"sai_package/a.h": "x"}, links=["sai_package/link"]), tmp_path / "w")
    monkeypatch.setattr(board_agent, "MAX_PACKAGE_FILES", 3)
    with pytest.raises(board_agent.AgentError, match="entries"):
        board_agent.safe_extract(_zip({f"f{i}": "x" for i in range(5)}), tmp_path / "w2")
    board_agent.safe_extract(_zip({"sai_package/model/m.h": "int x;"}), tmp_path / "ok")
    assert (tmp_path / "ok" / "sai_package" / "model" / "m.h").read_text() == "int x;"


@pytest.mark.parametrize("src", ['#include "/etc/shadow"\n', '#  include <../../../home/lab/.ssh/id_rsa>\n',
                                 '#define F "/etc/passwd"\n#include F\n', '__asm__(".incbin \\"/etc/passwd\\"");\n',
                                 '#embed "/etc/passwd"\n'])
def test_agent_refuses_package_sources_that_reach_outside(tmp_path, src):
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "sai_model.h").write_text("#include <stdint.h>\n#include \"sai_ops.h\"\n" + src)
    with pytest.raises(board_agent.AgentError, match="outside the package"):
        board_agent.check_package_sources(tmp_path)


def test_agent_accepts_ordinary_package_sources(tmp_path):
    (tmp_path / "model").mkdir()
    (tmp_path / "model" / "sai_model.h").write_text('#include <stdint.h>\n#include "sub/x.h"\n#include <math.h>\n')
    board_agent.check_package_sources(tmp_path)


def test_agent_checks_the_package_checksum(tmp_path, monkeypatch):
    a = board_agent.Agent("http://server.invalid", "t", [], work=tmp_path)
    pkg = _zip({"sai_package/hil_vectors.json": "[[1]]"})
    for hdr, ok in (({}, False), ({"X-SAI-Package-SHA256": "0" * 64}, False),
                    ({"X-SAI-Package-SHA256": hashlib.sha256(pkg).hexdigest()}, True)):
        monkeypatch.setattr(a, "_req", lambda *x, _h=hdr, **k: (pkg, _h))
        if ok:
            assert a._fetch_package("hil_1", tmp_path / "ok") == tmp_path / "ok" / "sai_package"
        else:
            with pytest.raises(board_agent.AgentError):
                a._fetch_package("hil_1", tmp_path / "bad")


# NEVER use a real system directory (e.g. "/etc") as the hostile absolute id: run against unfixed code as root, the
# agent's cleanup would delete it (this happened once). "<abs victim>" stands for an absolute path inside tmp_path.
@pytest.mark.parametrize("rid", ["../../victim", "<abs victim>", "hil_1\nloadfile /dev/x", "", None, "a" * 200])
def test_agent_ignores_unsafe_run_ids_from_the_server(tmp_path, monkeypatch, rid):
    victim = tmp_path / "victim"
    victim.mkdir()
    (victim / "keep").write_text("x")
    if rid == "<abs victim>":
        rid = str(victim)
    a = board_agent.Agent("http://server.invalid", "t", [{"id": "B1", "target": "md6605", "port": "qemu-virt-rv32",
                                                         "driver": "qemu"}], work=tmp_path / "w" / "x")
    monkeypatch.setattr(a, "_req", lambda *x, **k: pytest.fail("contacted the server for an unsafe run id"))
    a.execute({"id": rid, "board_id": "B1"})
    assert (victim / "keep").exists()


def test_agent_does_not_retry_a_refused_result(monkeypatch):
    a = board_agent.Agent("http://server.invalid", "t", [])
    calls = []

    def refuse(*x, **k):
        calls.append(1)
        raise urllib.error.HTTPError("u", 409, "not yours", {}, None)
    monkeypatch.setattr(a, "_req", refuse)
    monkeypatch.setattr(board_agent.time, "sleep", lambda s: pytest.fail("slept before giving up on a 409"))
    assert a._post_result("hil_1", {"ok": True}) is None and calls == [1]


def test_agent_loop_backs_off_on_garbled_answers_instead_of_dying(monkeypatch):
    a = board_agent.Agent("http://server.invalid", "t", [])
    monkeypatch.setattr(a, "register", lambda: {})
    monkeypatch.setattr(a, "poll_once", lambda: (_ for _ in ()).throw(json.JSONDecodeError("garbled", "x", 0)))
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        if len(sleeps) >= 6:
            raise KeyboardInterrupt
    monkeypatch.setattr(board_agent.time, "sleep", sleep)
    with pytest.raises(KeyboardInterrupt):
        a.loop()
    assert sleeps[0] >= 2 and sleeps[-1] > sleeps[0] and all(s <= 75 for s in sleeps)


def test_agent_reads_at_most_the_answer_limit(monkeypatch):
    class Big:
        headers = {}

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self, n=-1):
            assert n > 0, "unbounded read"
            return b"x" * n
    monkeypatch.setattr(board_agent.urllib.request, "urlopen", lambda *a, **k: Big())
    a = board_agent.Agent("http://server.invalid", "t", [])
    with pytest.raises(board_agent.AgentError, match="larger"):
        a._req("POST", "/api/agent/poll", {}, rotate=False)


# ---- VPC workers -----------------------------------------------------------------------------------------------------
def test_vpc_worker_reports_cannot_corrupt_task_or_worker_rows():
    org = _uid("org_r22v")
    w, token = vpc.create_worker(org, "gw")
    c = _client()
    r = c.post("/api/vpc/claim", headers=_h(token), json={"info": {"host": "x" * 5000, "connections_with_secrets":
                                                                    ["c" * 500] * 500, "nested": {"a": [1] * 9000}}})
    assert r.status_code == 204
    assert vpc.workers(org)[0]["info"]["host"].startswith("x")          # still valid JSON
    t = vpc.submit(org, "conn_none", "automl", {"config": {"task": "classification"}})
    assert vpc.claim(vpc.worker_from_token(token))["id"] == t["id"]
    r = c.post(f"/api/vpc/tasks/{t['id']}/progress", headers=_h(token),
               json={"completed": 3, "last_candidate": "y" * 20000, "stage": {"deep": ["z" * 9000]}})
    assert r.status_code == 200
    assert vpc.get(t["id"])["result"]["progress"]["completed"] == 3     # readable: no cut JSON
    # a browse result of the wrong shape ends the task, it does not 500 and leave it running
    t2 = vpc.submit(org, "conn_none", "browse", {})
    vpc.claim(vpc.worker_from_token(token))
    r = c.post(f"/api/vpc/tasks/{t2['id']}/complete", headers=_h(token),
               json={"ok": True, "result": {"items": {"not": "a list"}}, "error": "e" * 10})
    assert r.status_code == 200 and vpc.get(t2["id"])["status"] == "succeeded"
    t3 = vpc.submit(org, "conn_none", "browse", {})
    vpc.claim(vpc.worker_from_token(token))
    r = c.post(f"/api/vpc/tasks/{t3['id']}/complete", headers=_h(token),
               json={"ok": True, "result": {"items": [1, "x", {"key": "a", "size": [1] * 1000}]}})
    items = vpc.get(t3["id"])["result"]["items"]
    assert r.status_code == 200 and len(items) == 1 and items[0]["key"] == "a" and len(items[0]["size"]) <= 200


def test_vpc_file_upload_failure_ends_the_task(monkeypatch):
    org = _uid("org_r22f")
    w, token = vpc.create_worker(org, "gw")
    t = vpc.submit(org, "conn_none", "import", {"options": {}})        # no user: the import cannot be attributed
    vpc.claim(vpc.worker_from_token(token))
    r = _client().post(f"/api/vpc/tasks/{t['id']}/file", headers={**_h(token), "X-Filename": "a.csv"},
                       content=b"a,b\n1,2\n")
    assert r.status_code == 400 and str(config.DATA_DIR) not in r.text
    assert vpc.get(t["id"])["status"] == "failed"


def test_vpc_worker_validates_task_ids_from_the_platform():
    import vpc_worker
    assert vpc_worker.valid_task({"id": "vpct_0123abcd", "connection": {}, "payload": {}}) is None
    for bad in ({"id": "../../etc"}, {"id": "vpct_1/../x", "connection": {}, "payload": {}}, [], {"id": 5},
                {"id": "vpct_ab"}):
        assert vpc_worker.valid_task(bad)
    with pytest.raises(ValueError):
        vpc_worker.run_site_study({"id": "../x", "payload": {}}, b"", "d.csv", None)


# ---- recordings --------------------------------------------------------------------------------------------------
def _recs_count():
    with db.conn() as c:
        return c.execute("SELECT COUNT(*) FROM recordings").fetchone()[0]


def test_recording_csv_errors_are_clear_and_leave_no_orphan():
    n = _recs_count()
    huge_field = b"t,a\n" + b"0," + b"9" * 200_000 + b"\n1,2\n2,3\n"
    with pytest.raises(data.DataError, match="cannot be read"):
        recordings.from_csv(huge_field, "org_r22r", None, "r", 100.0)
    with pytest.raises(data.DataError, match="NaN or infinite"):
        recordings.from_csv(b"a\n1\nnan\n2\n", "org_r22r", None, "r", 100.0)
    assert _recs_count() == n                              # no recording row without its signal


def test_recording_upload_over_the_limit_is_413_not_cut(monkeypatch):
    from backend.api import recordings_api
    monkeypatch.setattr(recordings_api, "MAX_RECORDING_CSV", 64)
    org, uh = _org_user(uuid.uuid4().hex[:6])
    body = b"a,b\n" + b"1,2\n" * 100
    r = _client().post("/api/recordings/upload", headers=uh, files={"file": ("r.csv", body, "text/csv")},
                       data={"sample_rate": "100"})
    assert r.status_code == 413


def test_recording_spans_and_dataset_size_are_bounded():
    rec = recordings.create("org_r22s", None, "r", ["a"], 100.0)
    recordings.store_array(rec, np.zeros((5000, 1), np.float32))
    with pytest.raises(data.DataError, match="at most"):
        recordings.set_spans(rec["id"], [{"start": i, "end": i + 1, "label": "x" if i % 2 else "y"}
                                         for i in range(recordings.MAX_SPANS_PER_CALL + 1)])
    r = recordings.set_spans(rec["id"], [{"start": 0, "end": 5000, "label": "on", "by": {"x": "y" * 999}}])
    assert isinstance(r["spans"][0]["by"], str) and len(r["spans"][0]["by"]) <= 64
    tpl = {"id": "t", "task": "classification", "input": {"kind": "timeseries", "width": 1000, "channels": 1}}
    old = recordings.MAX_DATASET_VALUES
    recordings.MAX_DATASET_VALUES = 100_000
    try:
        with pytest.raises(data.DataError, match="larger hop"):
            recordings.to_dataset([recordings.get(rec["id"])], tpl, "d", window=1000, hop=1)
    finally:
        recordings.MAX_DATASET_VALUES = old
    with pytest.raises(data.DataError, match="window"):
        recordings.to_dataset([recordings.get(rec["id"])], tpl, "d", window=-5)
    recordings.delete(rec["id"])


def test_capture_push_after_stop_is_refused_and_leaves_no_part_file():
    rec, tok = recordings.start_capture("org_r22p", None, "cap", ["a"], 100.0)
    recordings.push(recordings.get(rec["id"]), np.ones((3, 1), np.float32))
    stale = recordings.get(rec["id"])                       # read by a push request before the stop
    recordings.stop_capture(rec["id"])
    with pytest.raises(data.DataError, match="stopped"):
        recordings.push(stale, np.ones((2, 1), np.float32))
    with pytest.raises(data.DataError, match="stopped"):
        recordings.push_seq(stale, np.ones((2, 1), np.float32), "s1", 0)
    assert not recordings._part(rec["id"]).exists()
    assert recordings.samples(recordings.get(rec["id"])) == 3
    recordings.delete(rec["id"])
