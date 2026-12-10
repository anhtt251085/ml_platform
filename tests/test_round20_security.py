# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Round 20 - closing residual risks of the round-19 security review (docs/THREAT_MODEL.md).

1. Idle timeout of browser sessions (SAI_PLATFORM_SESSION_IDLE_MINUTES, a stricter per-organisation limit), activity
   written at most every few minutes, background polls of an idle tab not counted (X-SAI-Idle).
2. API tokens and credentials: a password change revokes the user's API tokens (unless declined), an admin's password
   reset and disabling a user end sessions and revoke tokens.
3. Expiring lab-agent and VPC-worker tokens: expiry, rotation with an overlap, self-rotation by the clients (token
   file), migration of tokens from before expiry existed, warnings.
4. Atomic rate limits: concurrent threads and processes never overshoot a limit.
5. Single sign-on email domains proven by a DNS TXT record (a fake DNS server for the stdlib resolver), manual
   verification by platform admins, migration of domains configured before.
"""

from __future__ import annotations

import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path

os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))
os.environ.setdefault("SAI_PLATFORM_ADMIN_EMAIL", "admin@test.local")
os.environ.setdefault("SAI_PLATFORM_ADMIN_PASSWORD", "admin-pass-123")

import pytest  # noqa: E402

from backend import apitokens, auth, config, db, dnstxt, ratelimit, sso, ssodomains, vpc  # noqa: E402
from backend.tokenkeeper import TokenKeeper, read_token  # noqa: E402

db.init()
auth.bootstrap()                    # the platform admin, before any test creates the first user
ROOT = Path(__file__).resolve().parents[1]


def _client(ip: str = "198.51.100.40"):
    from fastapi.testclient import TestClient

    from backend.app import app
    return TestClient(app, client=(ip, 50000))


def _login(c, email, pw="password-123"):
    r = c.post("/api/auth/login", json={"email": email, "password": pw})
    assert r.status_code == 200, r.text
    return r.json()["token"]


def _h(tok):
    return {"Authorization": f"Bearer {tok}"}


def _admin(c):
    return _h(_login(c, os.environ["SAI_PLATFORM_ADMIN_EMAIL"], os.environ["SAI_PLATFORM_ADMIN_PASSWORD"]))


def _org(c, ah, roles=("admin", "engineer")):
    tag = uuid.uuid4().hex[:6]
    org = c.post("/api/admin/orgs", headers=ah, json={"name": f"R20 {tag}", "tier": "professional"}).json()
    users = {}
    for role in roles:
        email = f"{role}-{tag}@r20-{tag}.test"
        r = c.post("/api/admin/users", headers=ah, json={"email": email, "name": role, "role": role,
                                                         "password": "password-123", "org_id": org["id"]})
        assert r.status_code == 200, r.text
        users[role] = (r.json()["id"], email, _h(_login(c, email)))
    return org, users


def _session_row(token):
    with db.conn() as c:
        return db.row(c.execute("SELECT * FROM sessions WHERE token_hash=?", (auth._th(token),)).fetchone())


def _set_session(token, **kw):
    with db.conn() as c:
        for k, v in kw.items():
            c.execute(f"UPDATE sessions SET {k}=? WHERE token_hash=?", (v, auth._th(token)))


# ---- 1. idle timeout ----------------------------------------------------------------------------------------------
def test_idle_timeout_ends_the_session_and_says_why(monkeypatch):
    monkeypatch.setattr(config, "SESSION_IDLE_MINUTES", 720.0)
    email = f"idle-{uuid.uuid4().hex[:6]}@t.test"
    auth.create_user(auth.PLATFORM_ORG, email, "I", "engineer", "password-123")
    with _client() as c:
        tok = _login(c, email)
        assert _session_row(tok)["last_seen"] == pytest.approx(time.time(), abs=5)
        _set_session(tok, last_seen=time.time() - 11.5 * 3600)               # 11.5 h idle: still fine
        assert c.get("/api/me", headers=_h(tok)).status_code == 200
        assert _session_row(tok)["last_seen"] == pytest.approx(time.time(), abs=5)     # and refreshed
        _set_session(tok, last_seen=time.time() - 12.5 * 3600)
        r = c.get("/api/me", headers=_h(tok))
        assert r.status_code == 401 and r.headers["X-SAI-Session-Ended"] == "idle"
        assert "12 h without activity" in r.json()["detail"]
        assert _session_row(tok) is None                                      # deleted, not only refused
        # the absolute lifetime still applies to an active session
        tok2 = _login(c, email)
        _set_session(tok2, expires=time.time() - 1)
        r = c.get("/api/me", headers=_h(tok2))
        assert r.status_code == 401 and r.headers["X-SAI-Session-Ended"] == "expired"
        # no session at all: a plain 401 (the SPA shows the sign-in form without an error)
        r = c.get("/api/me", headers=_h("nope"))
        assert r.status_code == 401 and "X-SAI-Session-Ended" not in r.headers


def test_activity_is_written_at_most_every_few_minutes_and_idle_tabs_do_not_count(monkeypatch):
    monkeypatch.setattr(config, "SESSION_IDLE_MINUTES", 720.0)
    email = f"touch-{uuid.uuid4().hex[:6]}@t.test"
    auth.create_user(auth.PLATFORM_ORG, email, "T", "engineer", "password-123")
    with _client() as c:
        tok = _login(c, email)
        t0 = time.time() - 120
        _set_session(tok, last_seen=t0)
        for _ in range(5):                                                    # within 5 minutes: no write
            assert c.get("/api/me", headers=_h(tok)).status_code == 200
        assert _session_row(tok)["last_seen"] == t0
        _set_session(tok, last_seen=time.time() - 400)
        c.get("/api/me", headers=_h(tok))
        assert _session_row(tok)["last_seen"] == pytest.approx(time.time(), abs=5)
        # the web app's background polls report the user idle for an hour: the session is not kept alive
        t1 = time.time() - 1800
        _set_session(tok, last_seen=t1)
        assert c.get("/api/me", headers={**_h(tok), "X-SAI-Idle": "3600"}).status_code == 200
        assert _session_row(tok)["last_seen"] == t1
        # ... but a click 10 minutes ago counts from then
        c.get("/api/me", headers={**_h(tok), "X-SAI-Idle": "600"})
        assert _session_row(tok)["last_seen"] == pytest.approx(time.time() - 600, abs=5)
        for bad in ("-5", "nan", "x", "1e99"):                                # garbage never extends a session
            assert c.get("/api/me", headers={**_h(tok), "X-SAI-Idle": bad}).status_code == 200
        # a session from before round 20 (no last_seen) keeps working and starts counting
        _set_session(tok, last_seen=None)
        assert c.get("/api/me", headers=_h(tok)).status_code == 200
        assert _session_row(tok)["last_seen"] == pytest.approx(time.time(), abs=5)


def test_organisation_idle_timeout_is_stricter_only(monkeypatch):
    monkeypatch.setattr(config, "SESSION_IDLE_MINUTES", 720.0)
    with _client() as c:
        ah = _admin(c)
        org, us = _org(c, ah)
        _, email, h = us["engineer"]
        adm = us["admin"][2]
        for bad in (2, 721, 100000):
            assert c.put("/api/org/security", headers=adm, json={"session_idle_minutes": bad}).status_code == 400, bad
        r = c.put("/api/org/security", headers=adm, json={"session_idle_minutes": 30})
        assert r.status_code == 200 and r.json()["effective_idle_minutes"] == 30
        assert r.json()["require_2fa"] is False                               # other settings unchanged
        tok = h["Authorization"][7:]
        _set_session(tok, last_seen=time.time() - 31 * 60)
        r = c.get("/api/me", headers=h)
        assert r.status_code == 401 and "30 minutes" in r.json()["detail"]
        assert c.get("/api/org/security", headers=adm).json()["policy"]["session_idle_minutes"] == 30
        # clearing it: the platform's 12 h again
        r = c.put("/api/org/security", headers=adm, json={"session_idle_minutes": 0})
        assert r.json()["session_idle_minutes"] is None and r.json()["effective_idle_minutes"] == 720
    monkeypatch.setattr(config, "SESSION_IDLE_MINUTES", 0.0)                 # platform: no idle timeout
    assert auth.idle_seconds(None) == 0 and auth.idle_seconds(45) == 45 * 60


def test_the_web_app_returns_to_sign_in_with_the_reason():
    js = (ROOT / "frontend" / "app.js").read_text()
    assert '"X-SAI-Idle"' in js and 'X-SAI-Session-Ended' in js
    api = js[js.index("async function api("):js.index("function toast(")]
    assert "showLogin(msg)" in api and 'classList.contains("signed-out")' in api     # once, with the reason
    assert "ME = null" in api


# ---- 2. API tokens and credential changes -------------------------------------------------------------------------
def test_password_change_revokes_api_tokens_unless_declined():
    email = f"pw-{uuid.uuid4().hex[:6]}@t.test"
    u = auth.create_user(auth.PLATFORM_ORG, email, "P", "engineer", "password-123")
    with _client() as c:
        tok = _login(c, email)
        other = _login(c, email)
        c.cookies.clear()
        t1 = apitokens.create(u, "ci", ["read"], 30)[1]
        assert c.get("/api/projects", headers=_h(t1)).status_code == 200
        r = c.post("/api/me/password", headers=_h(tok), json={"old": "password-123", "new": "password-456"})
        assert r.status_code == 200 and r.json()["api_tokens_revoked"] == 1 and r.json()["other_sessions_ended"] == 1
        assert c.get("/api/projects", headers=_h(t1)).status_code == 401
        assert c.get("/api/me", headers=_h(other)).status_code == 401
        assert c.get("/api/me", headers=_h(tok)).status_code == 200                # this session stays
        t2 = apitokens.create(u, "ci2", ["read"], 30)[1]
        r = c.post("/api/me/password", headers=_h(tok),
                   json={"old": "password-456", "new": "password-789", "revoke_tokens": False})
        assert r.status_code == 200 and r.json()["api_tokens_revoked"] == 0
        assert c.get("/api/projects", headers=_h(t2)).status_code == 200
        log = [x for x in auth.audit_log(None, 50) if x["action"] == "password_changed" and x["target"] == u["id"]]
        assert log and log[0]["detail"]["api_tokens_revoked"] == 0


def test_admin_password_reset_and_disable_cut_every_way_in():
    with _client() as c:
        ah = _admin(c)
        org, us = _org(c, ah)
        other, ous = _org(c, ah, roles=("admin",))
        uid, email, h = us["engineer"]
        adm = us["admin"][2]
        tok = apitokens.create(auth.user(uid), "ci", ["read"], 30)[1]
        assert c.post(f"/api/admin/users/{uid}/password", headers=ous["admin"][2],
                      json={"password": "new-pass-123"}).status_code == 404               # another organisation
        assert c.post(f"/api/admin/users/{us['admin'][0]}/password", headers=adm,
                      json={"password": "new-pass-123"}).status_code == 404               # not oneself
        assert c.post(f"/api/admin/users/{uid}/password", headers=adm, json={"password": "short"}).status_code == 400
        assert c.post(f"/api/admin/users/{uid}/password", headers=h,
                      json={"password": "new-pass-123"}).status_code == 403               # not an admin
        r = c.post(f"/api/admin/users/{uid}/password", headers=adm, json={"password": "new-pass-123"})
        assert r.status_code == 200 and r.json()["sessions_ended"] >= 1 and r.json()["api_tokens_revoked"] == 1
        assert c.get("/api/me", headers=h).status_code == 401
        assert c.get("/api/projects", headers=_h(tok)).status_code == 401
        assert c.post("/api/auth/login", json={"email": email, "password": "password-123"}).status_code == 401
        h2 = _h(_login(c, email, "new-pass-123"))
        assert "password_reset_by_admin" in [x["action"] for x in auth.audit_log(org["id"], 20)]
        # disabling revokes the tokens (not only refuses them: re-enabling later does not bring them back)
        tok2, tid2 = apitokens.create(auth.user(uid), "ci2", ["read"], 30)[1], None
        tid2 = apitokens.list_for(uid)[0]["id"]
        r = c.post(f"/api/admin/users/{uid}/disable", headers=adm)
        assert r.status_code == 200 and r.json()["api_tokens_revoked"] == 1
        assert apitokens.get(tid2)["revoked"] and c.get("/api/me", headers=h2).status_code == 401
        with db.conn() as cc:
            cc.execute("UPDATE users SET disabled=0 WHERE id=?", (uid,))
        assert c.get("/api/projects", headers=_h(tok2)).status_code == 401


def test_scim_deprovisioning_revokes_tokens():
    from backend import scim
    with _client() as c:
        ah = _admin(c)
        org, us = _org(c, ah)
        uid, email, h = us["engineer"]
        tok = apitokens.create(auth.user(uid), "ci", ["read"], 30)[1]
        scim.deprovision(uid)
        assert c.get("/api/projects", headers=_h(tok)).status_code == 401
        assert all(t["revoked"] for t in apitokens.list_for(uid))
        assert c.get("/api/me", headers=h).status_code == 401


# ---- 3. agent and VPC-worker tokens -------------------------------------------------------------------------------
def _poll(c, tok):
    return c.post("/api/agent/poll", headers=_h(tok), json={"health": {}, "heartbeat_only": True})


def _agent_row(aid):
    with db.conn() as c:
        return db.row(c.execute("SELECT * FROM agents WHERE id=?", (aid,)).fetchone())


def test_agent_tokens_expire_warn_and_migrate(monkeypatch):
    monkeypatch.setattr(config, "MACHINE_TOKEN_DAYS", 90.0)
    monkeypatch.setattr(config, "MACHINE_TOKEN_WARN_DAYS", 14.0)
    a, tok = auth.create_agent(f"exp {uuid.uuid4().hex[:5]}")
    with _client() as c:
        r = _poll(c, tok)
        assert r.status_code == 200
        exp = int(r.headers["X-SAI-Token-Expires"])
        assert abs(exp - (time.time() + 90 * 86400)) < 60 and "X-SAI-Token-Rotate" not in r.headers
        with db.conn() as cc:
            cc.execute("UPDATE agents SET expires=? WHERE id=?", (time.time() + 5 * 86400, a["id"]))
        assert _poll(c, tok).headers["X-SAI-Token-Rotate"] == "due"
        row = next(x for x in auth.agents() if x["id"] == a["id"])
        assert row["expiring_soon"] and not row["expired"] and 4.9 < row["expires_in_days"] < 5.1
        with db.conn() as cc:
            cc.execute("UPDATE agents SET expires=? WHERE id=?", (time.time() - 1, a["id"]))
        assert _poll(c, tok).status_code == 401
        # a token from before expiry existed (NULL): keeps working, gets its lifetime from now
        with db.conn() as cc:
            cc.execute("UPDATE agents SET expires=NULL WHERE id=?", (a["id"],))
        r = _poll(c, tok)
        assert r.status_code == 200 and _agent_row(a["id"])["expires"] == pytest.approx(time.time() + 90 * 86400, abs=60)
        with db.conn() as cc:
            cc.execute("UPDATE agents SET expires=NULL WHERE id=?", (a["id"],))
        assert auth.backfill_machine_expiry() >= 1                          # the start-up migration does the same
        assert _agent_row(a["id"])["expires"] == pytest.approx(time.time() + 90 * 86400, abs=60)


def test_agent_token_rotation_with_overlap(monkeypatch):
    monkeypatch.setattr(config, "MACHINE_TOKEN_OVERLAP_HOURS", 168.0)
    a, old = auth.create_agent(f"rot {uuid.uuid4().hex[:5]}")
    with _client() as c:
        ah = _admin(c)
        org, us = _org(c, ah, roles=("admin",))
        assert c.post(f"/api/admin/agents/{a['id']}/rotate", headers=us["admin"][2]).status_code == 403   # farm only
        r = c.post(f"/api/admin/agents/{a['id']}/rotate", headers=ah)
        assert r.status_code == 200
        new = r.json()["token"]
        assert new.startswith("sai_agent_") and r.json()["previous_token_until"] == pytest.approx(
            time.time() + 168 * 3600, abs=60)
        assert _poll(c, new).status_code == 200 and "X-SAI-Token-Rotate" not in _poll(c, new).headers
        r = _poll(c, old)                                                   # the overlap: the old token still works
        assert r.status_code == 200 and r.headers["X-SAI-Token-Rotate"] == "replaced"
        assert c.post("/api/agent/token/rotate", headers=_h(old)).status_code == 409   # only the current rotates
        row = next(x for x in auth.agents() if x["id"] == a["id"])
        assert row["previous_token_until"] and row["rotated"]
        with db.conn() as cc:
            cc.execute("UPDATE agents SET prev_expires=? WHERE id=?", (time.time() - 1, a["id"]))
        assert _poll(c, old).status_code == 401 and _poll(c, new).status_code == 200
        # the agent rotates itself with its current token
        r = c.post("/api/agent/token/rotate", headers=_h(new))
        assert r.status_code == 200
        newer = r.json()["token"]
        assert _poll(c, newer).status_code == 200 and _poll(c, new).status_code == 200
        # overlap 0: the old token ends at once; a disabled agent cannot be rotated
        r = c.post(f"/api/admin/agents/{a['id']}/rotate", headers=ah, json={"overlap_hours": 0})
        assert r.status_code == 200 and r.json()["previous_token_until"] is None
        assert _poll(c, newer).status_code == 401 and _poll(c, new).status_code == 401
        assert c.post(f"/api/admin/agents/{a['id']}/rotate", headers=ah, json={"overlap_hours": 9999}).status_code == 400
        auth.disable_agent(a["id"])
        assert c.post(f"/api/admin/agents/{a['id']}/rotate", headers=ah).status_code == 404
        acts = [x["action"] for x in auth.audit_log(None, 100)]
        assert acts.count("agent_token_rotated") >= 3


def test_vpc_worker_token_rotation_and_expiry():
    with _client() as c:
        ah = _admin(c)
        org, us = _org(c, ah, roles=("admin",))
        other, ous = _org(c, ah, roles=("admin",))
        w, old = vpc.create_worker(org["id"], "gw")
        r = c.post("/api/vpc/claim", headers=_h(old), json={"info": {}})
        assert r.status_code == 204 and int(r.headers["X-SAI-Token-Expires"]) > time.time() + 80 * 86400
        assert c.post(f"/api/admin/vpc-workers/{w['id']}/rotate", headers=ous["admin"][2]).status_code == 404
        r = c.post(f"/api/admin/vpc-workers/{w['id']}/rotate", headers=us["admin"][2])
        assert r.status_code == 200 and r.json()["token"].startswith("sai_vpc_")
        new = r.json()["token"]
        r = c.post("/api/vpc/claim", headers=_h(old), json={"info": {}})
        assert r.status_code == 204 and r.headers["X-SAI-Token-Rotate"] == "replaced"
        assert c.post("/api/vpc/token/rotate", headers=_h(old)).status_code == 409
        r = c.post("/api/vpc/token/rotate", headers=_h(new))
        assert r.status_code == 200
        newest = r.json()["token"]
        assert c.post("/api/vpc/claim", headers=_h(newest), json={}).status_code == 204
        ws = {x["id"]: x for x in c.get("/api/admin/vpc-workers", headers=us["admin"][2]).json()}
        assert ws[w["id"]]["expires"] and ws[w["id"]]["previous_token_until"]
        with db.conn() as cc:
            cc.execute("UPDATE vpc_workers SET expires=? WHERE id=?", (time.time() - 1, w["id"]))
        assert c.post("/api/vpc/claim", headers=_h(newest), json={}).status_code == 401
        assert vpc.worker_from_token(newest) is None


def test_token_keeper_rotates_into_its_file_or_warns(tmp_path):
    f = tmp_path / "agent.token"
    f.write_text("old-token\n")
    assert read_token(None, str(f)) == "old-token" and read_token("env", None) == "env"
    logs: list[str] = []
    k = TokenKeeper("old-token", str(f), "agent token", log=logs.append)
    assert k.seen({"X-SAI-Token-Expires": "1999999999"}, lambda: pytest.fail("not due")) is False
    calls = []

    def rotate():
        calls.append(k.token)
        return {"token": "new-token", "expires": 2e9, "previous_token_until": time.time() + 3600}
    assert k.seen({"X-SAI-Token-Rotate": "due"}, rotate) is True
    assert calls == ["old-token"] and k.token == "new-token" and f.read_text().strip() == "new-token"
    assert oct(f.stat().st_mode & 0o777) == "0o600" and "rotated" in logs[-1]
    assert k.seen({"X-SAI-Token-Rotate": "due"}, rotate) is False             # at most once an hour
    # a token from the environment: warn (once an hour), never rotate (the new token would be lost at restart)
    logs.clear()
    k2 = TokenKeeper("env-token", None, "VPC worker token", log=logs.append)
    assert k2.seen({"X-SAI-Token-Rotate": "due", "X-SAI-Token-Expires": "2000000000"},
                   lambda: pytest.fail("must not rotate")) is False
    k2.seen({"X-SAI-Token-Rotate": "due"}, lambda: pytest.fail("must not rotate"))
    assert len(logs) == 1 and "expires" in logs[0]
    # a failed rotation keeps the old token
    k3 = TokenKeeper("t", str(tmp_path / "t3"), log=logs.append)
    assert k3.seen({"X-SAI-Token-Rotate": "due"}, lambda: (_ for _ in ()).throw(OSError("down"))) is False
    assert k3.token == "t" and "could not rotate" in logs[-1]


def test_lab_agent_rotates_its_token_end_to_end(tmp_path, monkeypatch):
    """The real agent client against a real HTTP server: a token close to expiry is replaced, stored and used."""
    import uvicorn

    from backend.app import app
    sys.path.insert(0, str(ROOT / "agent"))
    try:
        import board_agent
    finally:
        sys.path.remove(str(ROOT / "agent"))
    a, tok = auth.create_agent(f"e2e {uuid.uuid4().hex[:5]}")
    with db.conn() as cc:
        cc.execute("UPDATE agents SET expires=? WHERE id=?", (time.time() + 86400, a["id"]))    # due
    f = tmp_path / "agent.token"
    f.write_text(tok)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.1)
    try:
        agent = board_agent.Agent(f"http://127.0.0.1:{port}", read_token(None, str(f)), [], work=tmp_path,
                                  token_file=str(f))
        agent._req("POST", "/api/agent/poll", {"health": {}, "heartbeat_only": True})
        new = f.read_text().strip()
        assert new != tok and agent.token == new
        assert _agent_row(a["id"])["token_hash"] == auth._th(new)
        agent._req("POST", "/api/agent/poll", {"health": {}, "heartbeat_only": True})     # with the new token
        assert agent.keeper.expires and agent.keeper.expires > time.time() + 80 * 86400
    finally:
        server.should_exit = True
        th.join(5)


def test_install_script_keeps_the_token_in_a_file_the_agent_can_rewrite(tmp_path):
    env = {**os.environ, "PYTHON": sys.executable}
    r = subprocess.run(["bash", str(ROOT / "agent" / "install.sh"), "--dry-run", "--server", "http://lab:8000",
                        "--token", "tok-SECRET-9", "--prefix", str(tmp_path / "o"), "--conf-dir", str(tmp_path / "e"),
                        "--target", "md6605", "--serial", "/dev/ttyUSB0", "--id", "LAB-X"],
                       capture_output=True, text=True, env=env, timeout=120)
    assert r.returncode == 0, r.stderr
    assert "SAI_AGENT_TOKEN_FILE=" in r.stdout and "tok-SECRET-9" not in r.stdout and "tokenkeeper.py" in r.stdout


# ---- 4. atomic rate limits ----------------------------------------------------------------------------------------
def test_rate_limit_is_atomic_across_threads(monkeypatch):
    monkeypatch.setenv("SAI_PLATFORM_RATE_LIMITS", "vpc_profile=10/60")
    subject = "threads-" + uuid.uuid4().hex[:8]
    n_threads = 32
    barrier = threading.Barrier(n_threads)
    admitted, errors = [], []

    def worker():
        try:
            barrier.wait()
            for _ in range(2):
                if ratelimit.hit("vpc_profile", subject) is None:
                    admitted.append(1)
        except Exception as e:  # noqa: BLE001
            errors.append(e)
    ts = [threading.Thread(target=worker) for _ in range(n_threads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(120)
    assert not errors, errors[:3]
    assert len(admitted) == 10
    assert ratelimit.count(f"vpc_profile:{subject}", 60)[0] == 10


_PROC = r"""
import sys, threading, time
from pathlib import Path
from backend import config, db, ratelimit
config.DB_PATH, config.DB_URL = Path(sys.argv[3]), sys.argv[4]     # exactly the database of the test process
db.init()
subject, start = sys.argv[1], float(sys.argv[2])
n = 0
lock = threading.Lock()
def run():
    global n
    while time.time() < start:
        time.sleep(0.001)
    for _ in range(3):
        if ratelimit.hit("vpc_profile", subject) is None:
            with lock:
                n += 1
ts = [threading.Thread(target=run) for _ in range(4)]
[t.start() for t in ts]
[t.join() for t in ts]
print("ADMITTED", n)
"""


def test_rate_limit_is_atomic_across_processes(tmp_path):
    """Six processes x four threads x three requests (72) race on one key limited to 15: exactly 15 pass. The same
    database the suite uses (SQLite file, or PostgreSQL with SAI_PLATFORM_DB_URL)."""
    script = tmp_path / "hit.py"
    script.write_text(_PROC)
    subject = "procs-" + uuid.uuid4().hex[:8]
    env = {**os.environ, "SAI_PLATFORM_RATE_LIMITS": "vpc_profile=15/60", "PYTHONPATH": str(ROOT)}
    start = time.time() + 4
    ps = [subprocess.Popen([sys.executable, str(script), subject, str(start), str(config.DB_PATH), config.DB_URL],
                           cwd=str(ROOT), env=env,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(6)]
    total = 0
    for p in ps:
        out, err = p.communicate(timeout=300)
        assert p.returncode == 0, err[-2000:]
        total += int(out.split("ADMITTED")[1].split()[0])
    assert total == 15
    assert ratelimit.count(f"vpc_profile:{subject}", 60)[0] == 15


def test_failed_password_slots_are_reserved_atomically(monkeypatch):
    monkeypatch.setenv("SAI_PLATFORM_RATE_LIMITS", "login_fail_ip=5/900")
    email = f"burst-{uuid.uuid4().hex[:6]}@t.test"
    auth.create_user(auth.PLATFORM_ORG, email, "B", "engineer", "right-password")
    client = f"203.0.113.{uuid.uuid4().int % 200 + 20}"
    # a right password does not use up the budget
    for _ in range(8):
        auth.verify_password(email, "right-password", client)
    assert ratelimit.count(f"login_fail_ip:{client}", 900)[0] == 0
    results = []
    barrier = threading.Barrier(12)

    def guess(i):
        barrier.wait()
        try:
            auth.verify_password(f"x{i}-{email}", "wrong", client)
        except auth.Throttled:
            results.append("throttled")
        except PermissionError:
            results.append("wrong")
    ts = [threading.Thread(target=guess, args=(i,)) for i in range(12)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(120)
    assert results.count("wrong") == 5 and results.count("throttled") == 7    # never more than 5 passwords tried


# ---- 5. single sign-on domains ------------------------------------------------------------------------------------
class FakeResolver(dnstxt.Resolver):
    def __init__(self):
        self.records: dict[str, list[str]] = {}
        self.asked: list[str] = []

    def txt(self, name):
        self.asked.append(name)
        if name.endswith("fail.example"):
            raise dnstxt.DNSError("SERVFAIL")
        return list(self.records.get(name, []))


@pytest.fixture
def dns():
    r = FakeResolver()
    dnstxt.set_resolver(r)
    yield r
    dnstxt.set_resolver(None)


@pytest.fixture
def strict(monkeypatch):
    monkeypatch.setattr(config, "SSO_UNVERIFIED_DOMAINS", "deny")


OIDC = {"issuer": "https://idp.example.com/realms/r20", "client_id": "c", "client_secret": "s"}


def test_domains_must_be_proven_by_dns_before_they_route_or_provision(dns, strict):
    with _client() as c:
        ah = _admin(c)
        org, us = _org(c, ah)
        adm = us["admin"][2]
        dom = f"acme-{uuid.uuid4().hex[:6]}.example"
        assert c.put("/api/org/sso", headers=adm, json={**OIDC, "domains": [dom]}).status_code == 200
        d = next(x for x in c.get("/api/org/security", headers=adm).json()["domains"] if x["domain"] == dom)
        assert d["status"] == "pending" and not d["usable"] and d["record_name"] == f"_sai-verify.{dom}"
        assert d["record_type"] == "TXT" and d["record_value"].startswith("sai-domain-verification=")
        # unproven: no discovery, no new accounts, no "require SSO"
        assert c.get("/api/auth/sso/discover", params={"email": f"x@{dom}"}).json() == {"sso": False}
        claims = {"email": f"new@{dom}", "sub": "s1-" + dom}
        with pytest.raises(sso.SSOError) as e:
            sso.provision(org["id"], {"domains": [dom], "default_role": "engineer"}, OIDC["issuer"], claims)
        assert e.value.status == 403 and "not a verified domain" in str(e.value)
        r = c.put("/api/org/security", headers=adm, json={"sso_required": True})
        assert r.status_code == 400 and "verify" in r.json()["detail"]
        # the record is missing, then wrong, then right
        r = c.post("/api/org/sso/domains/verify", headers=adm, json={"domain": dom})
        assert r.status_code == 400 and "no TXT record" in r.json()["detail"]
        dns.records[f"_sai-verify.{dom}"] = ["v=spf1 -all", "sai-domain-verification=wrong"]
        r = c.post("/api/org/sso/domains/verify", headers=adm, json={"domain": dom})
        assert r.status_code == 400 and "none is" in r.json()["detail"]
        dns.records[f"_sai-verify.{dom}"].append(d["record_value"])
        r = c.post("/api/org/sso/domains/verify", headers=adm, json={"domain": dom})
        assert r.status_code == 200 and r.json()["status"] == "verified" and r.json()["method"] == "dns"
        assert c.get("/api/auth/sso/discover", params={"email": f"x@{dom}"}).json()["sso"] is True
        u = sso.provision(org["id"], {"domains": [dom], "default_role": "engineer"}, OIDC["issuer"], claims)
        assert u["org_id"] == org["id"] and u["email"] == f"new@{dom}"
        assert c.put("/api/org/security", headers=adm, json={"sso_required": True}).status_code == 200
        c.put("/api/org/security", headers=adm, json={"sso_required": False})
        acts = [x["action"] for x in auth.audit_log(org["id"], 30)]
        assert "sso_domain_verified" in acts and "sso_domain_verify_failed" in acts
        # an engineer cannot; a DNS failure is a 502, not a refusal
        assert c.post("/api/org/sso/domains/verify", headers=us["engineer"][2], json={"domain": dom}).status_code == 403
        assert c.post("/api/org/sso/domains", headers=adm, json={"domain": "fail.example"}).status_code == 200
        dns.asked.clear()
        r = c.post("/api/org/sso/domains/verify", headers=adm, json={"domain": "fail.example"})
        assert r.status_code == 502 and dns.asked == ["_sai-verify.fail.example"]
        assert c.post("/api/org/sso/domains", headers=adm, json={"domain": "not a domain"}).status_code == 400


def test_existing_members_still_sign_in_on_an_unverified_domain(dns, strict):
    with _client() as c:
        ah = _admin(c)
        org, us = _org(c, ah)
        _, email, _ = us["engineer"]
        dom = email.rpartition("@")[2]
        c.put("/api/org/sso", headers=us["admin"][2], json={**OIDC, "domains": [dom]})
    u = sso.provision(org["id"], {"domains": [dom], "default_role": "engineer"}, OIDC["issuer"],
                      {"email": email, "sub": "member-" + dom})
    assert u["email"] == email                     # an existing user of this organisation is linked, not created


def test_a_verified_domain_belongs_to_one_organisation_and_platform_admins_move_it(dns, strict):
    with _client() as c:
        ah = _admin(c)
        a, ua = _org(c, ah, roles=("admin",))
        b, ub = _org(c, ah, roles=("admin",))
        dom = f"shared-{uuid.uuid4().hex[:6]}.example"
        for o, u in ((a, ua), (b, ub)):                            # both may claim: claims grant nothing
            assert c.put("/api/org/sso", headers=u["admin"][2], json={**OIDC, "domains": [dom]}).status_code == 200
        tokens = {o["id"]: next(x for x in c.get("/api/org/security", headers=u["admin"][2]).json()["domains"]
                                if x["domain"] == dom)["record_value"] for o, u in ((a, ua), (b, ub))}
        assert tokens[a["id"]] != tokens[b["id"]]                  # each organisation proves with its own token
        dns.records[f"_sai-verify.{dom}"] = [tokens[a["id"]], tokens[b["id"]]]
        assert c.post("/api/org/sso/domains/verify", headers=ua["admin"][2], json={"domain": dom}).status_code == 200
        r = c.post("/api/org/sso/domains/verify", headers=ub["admin"][2], json={"domain": dom})
        assert r.status_code == 409 and "another organisation" in r.json()["detail"]
        assert c.put("/api/org/sso", headers=ub["admin"][2], json={**OIDC, "domains": [dom]}).status_code == 409
        bd = next(x for x in c.get("/api/org/security", headers=ub["admin"][2]).json()["domains"] if x["domain"] == dom)
        assert bd["verified_by_another_org"] and not bd["usable"]
        assert c.get("/api/auth/sso/discover", params={"email": f"x@{dom}"}).json()["start"].endswith(
            f"/{a['id']}/start")
        # manual verification: platform admins only, audit logged, an explicit move
        body = {"org_id": b["id"], "domain": dom, "note": "ticket 4711: DNS admin confirmed by phone"}
        assert c.post("/api/admin/sso-domains/verify", headers=ub["admin"][2], json=body).status_code == 403
        assert c.post("/api/admin/sso-domains/verify", headers=ah, json=body).status_code == 409
        assert c.post("/api/admin/sso-domains/verify", headers=ah,
                      json={**body, "org_id": "org_nope"}).status_code == 404
        r = c.post("/api/admin/sso-domains/verify", headers=ah, json={**body, "move": True})
        assert r.status_code == 200 and r.json()["method"] == "manual" and r.json()["moved_from"] == a["id"]
        assert ssodomains.verified_owner(dom) == b["id"] and ssodomains.get(a["id"], dom)["status"] == "pending"
        log = [x for x in auth.audit_log(b["id"], 20) if x["action"] == "sso_domain_verified"]
        assert log and log[0]["detail"]["method"] == "manual" and "4711" in log[0]["detail"]["note"]
        assert c.put("/api/org/sso", headers=ub["admin"][2], json={**OIDC, "domains": [dom]}).status_code == 200
        assert c.get("/api/auth/sso/discover", params={"email": f"x@{dom}"}).json()["start"].endswith(
            f"/{b['id']}/start")
        # API tokens never reach domain proof
        tok = apitokens.create(auth.user(ub["admin"][0]), "ci", ["read", "jobs:write"], 30)[1]
        assert c.post("/api/org/sso/domains/verify", headers=_h(tok), json={"domain": dom}).status_code == 403


def test_domains_configured_before_round_20_keep_working_until_their_deadline(dns, strict, monkeypatch):
    oid = auth.create_org(f"Legacy {uuid.uuid4().hex[:5]}", "professional")["id"]
    dom = f"legacy-{uuid.uuid4().hex[:6]}.example"
    with db.conn() as c:                     # an OIDC configuration written before round 20 (no domain rows)
        c.execute("INSERT INTO org_security (org_id, sso_kind, sso_enabled, sso_config, updated) VALUES (?,?,?,?,?)",
                  (oid, "oidc", 1, db.j({**OIDC, "domains": [dom], "default_role": "engineer"}), db.now()))
    monkeypatch.setattr(config, "SSO_LEGACY_DOMAIN_DAYS", 30.0)
    old = db.get_setting(ssodomains.BACKFILL_KEY)
    with db.conn() as c:
        c.execute("DELETE FROM settings WHERE key=?", (ssodomains.BACKFILL_KEY,))
    try:
        assert ssodomains.backfill_legacy() >= 1
        assert ssodomains.backfill_legacy() == 0                          # once
    finally:
        db.set_setting(ssodomains.BACKFILL_KEY, old or {"test": True})
    row = ssodomains.get(oid, dom)
    assert row["status"] == "legacy" and row["legacy_until"] == pytest.approx(time.time() + 30 * 86400, abs=60)
    assert sso.for_email(f"x@{dom}")["org_id"] == oid and ssodomains.usable(oid, dom)
    assert ssodomains.usable_domains(oid) == [dom]
    with db.conn() as c:                     # the grace period ends: the domain must be proven
        c.execute("UPDATE sso_domains SET legacy_until=? WHERE org_id=? AND domain=?", (time.time() - 1, oid, dom))
    assert sso.for_email(f"x@{dom}") is None and not ssodomains.usable(oid, dom)
    pub = next(x for x in ssodomains.list_for(oid) if x["domain"] == dom)
    assert pub["legacy_expired"] and not pub["usable"]
    monkeypatch.setattr(config, "SSO_UNVERIFIED_DOMAINS", "allow")          # the single-customer switch
    assert sso.for_email(f"x@{dom}")["org_id"] == oid
    monkeypatch.setattr(config, "SSO_UNVERIFIED_DOMAINS", "deny")
    dns.records[f"_sai-verify.{dom}"] = [pub["record_value"]]
    assert ssodomains.verify(oid, dom, "test")["status"] == "verified"
    assert sso.for_email(f"x@{dom}")["org_id"] == oid


# ---- the stdlib DNS resolver against a fake DNS server ------------------------------------------------------------
def _dns_reply(query: bytes, zone: dict, truncate: bool = False) -> bytes:
    i, labels = 12, []
    while query[i]:
        labels.append(query[i + 1:i + 1 + query[i]].decode())
        i += 1 + query[i]
    name, qend = ".".join(labels).lower(), i + 5
    question = query[12:qend]
    recs = zone.get(name)
    if recs is None:
        return query[:2] + struct.pack(">HHHHH", 0x8183, 1, 0, 0, 0) + question
    if truncate:
        return query[:2] + struct.pack(">HHHHH", 0x8380, 1, 0, 0, 0) + question
    ans = b""
    for _, val in recs:                                           # TXT records (CNAMEs: the parser test below)
        data = val.encode()
        rdata = b"".join(bytes([len(data[j:j + 255])]) + data[j:j + 255] for j in range(0, len(data), 255))
        ans += b"\xc0\x0c" + struct.pack(">HHIH", 16, 1, 60, len(rdata)) + rdata
    return query[:2] + struct.pack(">HHHHH", 0x8180, 1, len(recs), 0, 0) + question + ans


class FakeDNSServer:
    """UDP (answers truncated for names in `tcp_only`, after a stray datagram with a wrong id) and TCP on one port."""

    def __init__(self, zone: dict, tcp_only: set):
        self.zone, self.tcp_only, self.stop = zone, tcp_only, False
        self.udp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.udp.bind(("127.0.0.1", 0))
        self.port = self.udp.getsockname()[1]
        self.tcp = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.tcp.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.tcp.bind(("127.0.0.1", self.port))
        self.tcp.listen(5)
        self.udp.settimeout(0.2)
        self.tcp.settimeout(0.2)
        self.tcp_queries = 0
        threading.Thread(target=self._udp, daemon=True).start()
        threading.Thread(target=self._tcp, daemon=True).start()

    def _name(self, q):
        i, labels = 12, []
        while q[i]:
            labels.append(q[i + 1:i + 1 + q[i]].decode())
            i += 1 + q[i]
        return ".".join(labels).lower()

    def _udp(self):
        while not self.stop:
            try:
                q, addr = self.udp.recvfrom(4096)
            except OSError:
                continue
            stray = bytes([q[0] ^ 0xFF, q[1]]) + _dns_reply(q, self.zone)[2:]
            self.udp.sendto(stray, addr)                           # a forged answer: wrong id, must be ignored
            self.udp.sendto(_dns_reply(q, self.zone, self._name(q) in self.tcp_only), addr)

    def _tcp(self):
        while not self.stop:
            try:
                conn, _ = self.tcp.accept()
            except OSError:
                continue
            with conn:
                ln = struct.unpack(">H", conn.recv(2))[0]
                q = conn.recv(ln)
                self.tcp_queries += 1
                a = _dns_reply(q, self.zone)
                conn.sendall(struct.pack(">H", len(a)) + a)

    def close(self):
        self.stop = True
        time.sleep(0.3)
        self.udp.close()
        self.tcp.close()


def test_stdlib_resolver_reads_txt_records_over_udp_and_tcp(monkeypatch):
    long_value = "sai-domain-verification=" + "x" * 300                   # longer than one TXT string (255)
    zone = {"_sai-verify.acme.example": [("TXT", "v=spf1 -all"), ("TXT", "sai-domain-verification=abc")],
            "_sai-verify.big.example": [("TXT", long_value)]}
    srv = FakeDNSServer(zone, tcp_only={"_sai-verify.big.example"})
    monkeypatch.setattr(config, "DNS_SERVERS", f"127.0.0.1:{srv.port}")
    try:
        r = dnstxt.resolver()
        assert isinstance(r, dnstxt.StdlibResolver)                       # explicit servers: the stub resolver
        assert r.txt("_sai-verify.acme.example") == ["v=spf1 -all", "sai-domain-verification=abc"]
        assert r.txt("_sai-verify.ACME.example.") == ["v=spf1 -all", "sai-domain-verification=abc"]
        assert r.txt("_sai-verify.nothing.example") == []                 # NXDOMAIN
        assert r.txt("_sai-verify.big.example") == [long_value] and srv.tcp_queries == 1    # truncated: TCP
    finally:
        srv.close()
    monkeypatch.setattr(config, "DNS_SERVERS", "127.0.0.1:9")             # nobody answers: an error, not "no record"
    monkeypatch.setattr(dnstxt, "TIMEOUT_S", 0.3)
    with pytest.raises(dnstxt.DNSError):
        dnstxt.StdlibResolver().txt("_sai-verify.acme.example")


def test_dns_answer_parser_follows_cnames_and_rejects_mismatches():
    q = dnstxt._query("_sai-verify.a.example", 0x1234)
    name = dnstxt._qname("_sai-verify.a.example")
    question = name + struct.pack(">HH", 16, 1)
    target = dnstxt._qname("v.dns-host.example")
    hdr = struct.pack(">HHHHHH", 0x1234, 0x8180, 1, 2, 0, 0)
    cname = b"\xc0\x0c" + struct.pack(">HHIH", 5, 1, 60, len(target)) + target
    txt_rdata = b"\x05hello"
    txt = target + struct.pack(">HHIH", 16, 1, 60, len(txt_rdata)) + txt_rdata
    msg = hdr + question + cname + txt
    assert dnstxt.parse(msg, 0x1234, "_sai-verify.a.example") == ["hello"]
    # a TXT record of an unrelated name in the answer is ignored
    other = dnstxt._qname("evil.example") + struct.pack(">HHIH", 16, 1, 60, len(txt_rdata)) + txt_rdata
    msg2 = struct.pack(">HHHHHH", 0x1234, 0x8180, 1, 1, 0, 0) + question + other
    assert dnstxt.parse(msg2, 0x1234, "_sai-verify.a.example") == []
    with pytest.raises(dnstxt.DNSError):
        dnstxt.parse(msg, 0x9999, "_sai-verify.a.example")                # another query's id
    with pytest.raises(dnstxt.DNSError):
        dnstxt.parse(msg, 0x1234, "_sai-verify.b.example")                # another question
    assert q[:2] == b"\x12\x34"
