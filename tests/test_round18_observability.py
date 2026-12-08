"""Round 18: observability - Prometheus metrics (/metrics behind a bearer token, route templates as labels, job,
database and cluster gauges), request IDs (X-Request-ID in and out, carried into the job a request creates and the
worker's log lines for it), JSON logs with secret redaction, and /healthz + /readyz."""

from __future__ import annotations

import io
import json
import logging
import os
import socket
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))
os.environ.setdefault("SAI_PLATFORM_ADMIN_EMAIL", "admin@test.local")
os.environ.setdefault("SAI_PLATFORM_ADMIN_PASSWORD", "admin-pass-123")

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from backend import archlib, auth, blobstore, config, db, jobqueue, observability  # noqa: E402
from backend.app import app  # noqa: E402

pytestmark = pytest.mark.skipif(observability._prom is None, reason="prometheus_client not installed")

db.init()
with db.exclusive("bootstrap"):
    auth.bootstrap()

TOKEN = "metrics-" + uuid.uuid4().hex


def _admin() -> tuple[dict, str]:
    with db.conn() as c:
        uid = c.execute("SELECT id FROM users WHERE email=?",
                        (os.environ["SAI_PLATFORM_ADMIN_EMAIL"].lower(),)).fetchone()[0]
    return auth.user(uid), auth.new_session(uid)


@pytest.fixture()
def client(monkeypatch):
    monkeypatch.setattr(config, "METRICS_TOKEN", TOKEN)
    c = TestClient(app, raise_server_exceptions=False)      # no startup: no extra in-process workers
    u, tok = _admin()
    c.headers["Authorization"] = "Bearer " + tok
    c.user = u
    return c


def _scrape(c) -> str:
    r = c.get("/metrics", headers={"Authorization": "Bearer " + TOKEN})
    assert r.status_code == 200, r.text
    assert r.headers["content-type"].startswith("text/plain")
    return r.text


def _sample(name: str, **labels) -> float:
    return observability.REGISTRY.get_sample_value(name, labels) or 0.0


# ---- /metrics access ----------------------------------------------------------------------------------------------
def test_metrics_off_without_token(client, monkeypatch):
    monkeypatch.setattr(config, "METRICS_TOKEN", "")
    r = client.get("/metrics", headers={"Authorization": "Bearer anything"})
    assert r.status_code == 404
    assert "sai_platform" not in r.text


def test_metrics_need_the_bearer_token(client):
    anon = TestClient(app, raise_server_exceptions=False)
    assert anon.get("/metrics").status_code == 401
    assert anon.get("/metrics", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert anon.get("/metrics", headers={"Authorization": "Basic " + TOKEN}).status_code == 401
    # a user session is not the metrics token
    assert client.get("/metrics").status_code == 401
    r = anon.get("/metrics", headers={"Authorization": "Bearer " + TOKEN})
    assert r.status_code == 200 and "sai_platform_http_requests_total" in r.text
    assert r.headers.get("www-authenticate") is None


# ---- HTTP metrics ---------------------------------------------------------------------------------------------------
def test_request_counters_and_latency_increment(client):
    before = _sample("sai_platform_http_requests_total", method="GET", route="/api/me", status_class="2xx")
    hist = _sample("sai_platform_http_request_duration_seconds_count", method="GET", route="/api/me")
    for _ in range(3):
        assert client.get("/api/me").status_code == 200
    assert _sample("sai_platform_http_requests_total", method="GET", route="/api/me",
                   status_class="2xx") == before + 3
    assert _sample("sai_platform_http_request_duration_seconds_count", method="GET", route="/api/me") == hist + 3
    e401 = _sample("sai_platform_http_requests_total", method="GET", route="/api/me", status_class="4xx")
    assert TestClient(app).get("/api/me").status_code == 401
    assert _sample("sai_platform_http_requests_total", method="GET", route="/api/me", status_class="4xx") == e401 + 1


def test_labels_are_route_templates_without_ids(client):
    ids = [f"job_{uuid.uuid4().hex[:10]}" for _ in range(3)]
    for jid in ids:
        assert client.get(f"/api/jobs/{jid}").status_code == 404
    client.get(f"/api/nothing-here/{uuid.uuid4().hex}")
    client.get(f"/static-{uuid.uuid4().hex}.js")
    client.get("/api/me?x=" + uuid.uuid4().hex)
    text = _scrape(client)
    assert 'route="/api/jobs/{jid}",status_class="4xx"' in text
    assert 'route="unmatched"' in text and 'route="static"' in text
    for jid in ids:
        assert jid not in text
    u = client.user
    for private in (u["id"], u["org_id"], u["email"], "nothing-here", "static-"):
        assert private not in text
    routes = {line.split('route="')[1].split('"')[0] for line in text.splitlines()
              if line.startswith("sai_platform_http_requests_total{")}
    templates = {getattr(r, "path", None) for r in app.routes} | {"static", "unmatched"}
    assert routes <= templates, routes - templates
    # only bounded label names anywhere in the exposition
    allowed = {"method", "route", "status_class", "kind", "status", "outcome", "state", "backend", "error",
               "version", "le", "agent"}
    for line in text.splitlines():
        if line.startswith("sai_platform") and "{" in line:
            names = {kv.split("=")[0] for kv in line.split("{", 1)[1].rsplit("}", 1)[0].split('",') if kv}
            assert names <= allowed, line


def test_job_and_db_metrics(client):
    n = _sample("sai_platform_jobs_finished_total", kind="ingest", outcome="failed")
    observability.job_finished("ingest", "failed", 12.5)
    assert _sample("sai_platform_jobs_finished_total", kind="ingest", outcome="failed") == n + 1
    errs = _sample("sai_platform_db_errors_total", backend="postgresql" if db.postgres() else "sqlite",
                   error="operational")
    with pytest.raises(db.OperationalError):
        with db.conn() as c:
            c.execute("SELECT * FROM no_such_table_r18")
    assert _sample("sai_platform_db_errors_total", backend="postgresql" if db.postgres() else "sqlite",
                   error="operational") == errs + 1
    text = _scrape(client)
    assert "sai_platform_db_pool_in_use" in text and "sai_platform_data_dir_free_bytes" in text
    if db.postgres():
        assert db.pool_stats()["max"] == config.DB_POOL


def test_cluster_gauges(client):
    now = db.now()
    jid, rid = f"job_r18{uuid.uuid4().hex[:8]}", f"hil_r18{uuid.uuid4().hex[:8]}"
    with db.conn() as c:       # a running study (fresh heartbeat: never requeued) and a run preparing for 60 s
        c.execute("INSERT INTO jobs (id, kind, status, stages, params, created, updated, attempts, cancel_requested,"
                  " priority, progress, worker) VALUES (?,?,?,?,?,?,?,1,0,0,0,?)",
                  (jid, "automl", "running", "[]", "{}", now, now, "elsewhere:1:t0"))
        c.execute("INSERT INTO hil_runs (id, job_id, board_id, target, status, created, updated, request)"
                  " VALUES (?,?,?,?,?,?,?,?)", (rid, None, None, "md6605", "preparing", now - 60, now - 60,
                                                json.dumps({"prep_job": jid})))
    stop = threading.Event()
    name = f"r18-{uuid.uuid4().hex[:6]}"
    t = threading.Thread(target=jobqueue.work_forever, args=(name, ["calibration"], stop), daemon=True)
    try:
        jobqueue.pause_workers(False)
        t.start()
        deadline = time.time() + 10
        while time.time() < deadline and not any(w["id"] == name for w in jobqueue.worker_rows()):
            time.sleep(0.05)
        st = observability.cluster_state(max_age=0)
        assert st["ok"]
        assert st["jobs"]["automl"]["running"] >= 1
        assert st["preparing_oldest_s"] >= 59
        assert st["workers"]["alive"] >= 1 and st["worker_capacity"]["calibration"] >= 1
        assert st["worker_last_heartbeat"] > now - 5
        observability._cache["at"] = 0
        text = _scrape(client)
        assert 'sai_platform_automl_studies{status="running"}' in text
        assert "sai_platform_farm_preparing_oldest_age_seconds" in text
        assert 'sai_platform_workers{state="alive"}' in text
        assert 'sai_platform_worker_capacity{kind="calibration"}' in text
        assert "sai_platform_cluster_state_ok 1.0" in text
        assert name not in text and jid not in text and rid not in text          # no worker / job / run ids
    finally:
        stop.set()
        t.join(10)
        with db.conn() as c:
            c.execute("DELETE FROM jobs WHERE id=?", (jid,))
            c.execute("DELETE FROM hil_runs WHERE id=?", (rid,))
    assert not any(w["id"] == name for w in jobqueue.worker_rows())        # a stopped worker removes its row


# ---- request ids ----------------------------------------------------------------------------------------------------
def test_request_id_echoed_or_generated(client):
    r = client.get("/api/me", headers={"X-Request-ID": "trace-abc.123"})
    assert r.headers["x-request-id"] == "trace-abc.123"
    gen = client.get("/api/me").headers["x-request-id"]
    assert len(gen) == 32 and int(gen, 16) >= 0
    for bad in ("has space", "x" * 200, "semi;colon", "<script>"):
        got = client.get("/api/me", headers={"X-Request-ID": bad}).headers["x-request-id"]
        assert got != bad and len(got) == 32
    assert TestClient(app).get("/healthz").headers["x-request-id"]


def test_request_id_reaches_the_job_and_its_worker_logs(client):
    buf = io.StringIO()
    h = logging.StreamHandler(buf)
    h.addFilter(observability._Context())
    h.setFormatter(observability.JsonFormatter())
    lg = logging.getLogger("backend.jobqueue")
    old_level = lg.level
    lg.addHandler(h)
    lg.setLevel(logging.INFO)
    rid = "r18-" + uuid.uuid4().hex
    try:
        jobqueue.pause_workers(False)
        aid = archlib.BUILTIN[0]["id"]
        r = client.post("/api/architectures/verify", json={"ids": [aid], "targets": ["cortex-m7"]},
                        headers={"X-Request-ID": rid})
        assert r.status_code == 200, r.text
        jid = r.json()["id"]
        assert r.headers["x-request-id"] == rid
        deadline = time.time() + 120
        while time.time() < deadline:
            j = jobqueue.get(jid)
            if j["status"] not in ("queued", "running"):
                break
            job = jobqueue.claim("test-r18")            # no in-process worker took it yet: run it here
            if job:
                jobqueue._run(job["id"], job["kind"], job["params"] or {}, worker="test-r18")
            else:
                time.sleep(0.1)
        j = jobqueue.get(jid)
        assert j["status"] in ("succeeded", "failed"), j["status"]
        assert j["request_id"] == rid
        assert any(rid in x["line"] for x in j["logs"]), [x["line"] for x in j["logs"]]
    finally:
        lg.removeHandler(h)
        lg.setLevel(old_level)
    lines = [json.loads(x) for x in buf.getvalue().splitlines() if x.strip()]
    mine = [x for x in lines if x.get("job_id") == jid]
    assert any(x["msg"].startswith("job queued") and x.get("request_id") == rid for x in mine), lines
    assert any(x["msg"].startswith("job started") and x.get("request_id") == rid for x in mine), mine
    ended = [x for x in mine if x["msg"].startswith("job ended")]
    assert ended and ended[0]["request_id"] == rid and ended[0]["outcome"] in ("succeeded", "failed")


def test_unhandled_error_reference_is_the_request_id(client, monkeypatch):
    from backend.api import accounts

    def boom(u):
        raise RuntimeError("password=hunter2-should-not-leak")
    monkeypatch.setattr(accounts.auth, "perms", boom)
    r = client.get("/api/me", headers={"X-Request-ID": "r18-boom"})
    assert r.status_code == 500
    assert "r18-boom" in r.json()["detail"] and "hunter2" not in r.text
    assert r.headers.get("x-request-id") == "r18-boom"


# ---- logs -----------------------------------------------------------------------------------------------------------
def _json_logger(name: str):
    buf = io.StringIO()
    h = logging.StreamHandler(buf)
    h.addFilter(observability._Context())
    h.setFormatter(observability.JsonFormatter())
    lg = logging.getLogger(name)
    lg.addHandler(h)
    lg.setLevel(logging.INFO)
    lg.propagate = False
    return lg, h, buf


def test_json_log_lines(client):
    lg, h, buf = _json_logger("sai-platform.r18-json")
    tok = observability.REQUEST_ID.set("req-r18")
    try:
        lg.info("hello %s", "world", extra={"kind": "train", "count": 3})
        try:
            raise ValueError("bad thing")
        except ValueError:
            lg.exception("failed")
    finally:
        observability.REQUEST_ID.reset(tok)
        lg.removeHandler(h)
    a, b = (json.loads(x) for x in buf.getvalue().splitlines())
    assert a["msg"] == "hello world" and a["level"] == "INFO" and a["logger"] == "sai-platform.r18-json"
    assert a["request_id"] == "req-r18" and a["kind"] == "train" and a["count"] == 3 and a["ts"].endswith("Z")
    assert b["level"] == "ERROR" and "ValueError: bad thing" in b["exc"]


def test_configure_logging_json_and_back():
    root = logging.getLogger()
    try:
        h = observability.configure_logging("json")
        assert isinstance(h.formatter, observability.JsonFormatter) and h in root.handlers
        assert observability._ACCESS_LOG[0] is True
        assert logging.getLogger("uvicorn.access").level == logging.WARNING
    finally:
        h = observability.configure_logging("text")
        logging.getLogger("uvicorn.access").setLevel(logging.NOTSET)
        logging.getLogger("uvicorn").propagate = True
        root.removeHandler(h)
    assert isinstance(h.formatter, observability.TextFormatter)
    assert observability._ACCESS_LOG[0] is False


def test_secrets_are_redacted(monkeypatch):
    monkeypatch.setenv("SAI_PLATFORM_SECRET_KEY", "FernetKeyValue-0123456789abcdef=")
    monkeypatch.setenv("SAI_PLATFORM_SIGNING_KEY", __file__)          # a path, not a secret: left alone
    observability._known[:] = observability._known_secrets()
    secrets_ = ["hunter2pass", "pg-secret-pw", "sai_pat_AbCdEf0123456789", "eyJhbGciOiJIUzI1NiJ9.payload.sig",
                "oauth-code-xyz", "client-secret-value", "FernetKeyValue-0123456789abcdef=", "MIIEvQIBADANBgkqhkiG9w0",
                "sessiontokenvalue123", "aws-secret-abc123", "agentsecret99"]
    msgs = [
        "login failed for bob password=hunter2pass",
        "connecting to postgresql://sai:pg-secret-pw@db.internal:5432/sai",
        "token sai_pat_AbCdEf0123456789 used",
        "header Authorization: Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig",
        "callback /api/auth/sso/callback?code=oauth-code-xyz&state=abc",
        '{"client_secret": "client-secret-value", "name": "ok"}',
        "key loaded: FernetKeyValue-0123456789abcdef=",
        "-----BEGIN PRIVATE KEY-----\nMIIEvQIBADANBgkqhkiG9w0\n-----END PRIVATE KEY-----",
        "cookie sai_session=sessiontokenvalue123",
        "AWS_SECRET_ACCESS_KEY=aws-secret-abc123",
        "agent token: sai_agent_agentsecret99",
    ]
    lg, h, buf = _json_logger("sai-platform.r18-redact")
    try:
        for m in msgs:
            lg.warning(m)
        lg.warning("as args %s %s", "password:", "hunter2pass")
        lg.info("extra field", extra={"dsn": "postgresql://u:pg-secret-pw@h/db"})
        try:
            raise RuntimeError("connect failed: postgresql://sai:pg-secret-pw@db/sai")
        except RuntimeError:
            lg.exception("db error")
    finally:
        lg.removeHandler(h)
    out = buf.getvalue()
    for line in out.splitlines():
        json.loads(line)                               # redaction keeps every line valid JSON
    for s in secrets_:
        assert s not in out, (s, out)
    assert "[REDACTED]" in out and "db.internal:5432" in out and '"name": "ok"' in out.replace('\\"', '"')
    assert __file__ in observability.redact(f"signing key at {__file__}")
    # the text format redacts too
    th = logging.StreamHandler(io.StringIO())
    th.setFormatter(observability.TextFormatter())
    th.addFilter(observability._Context())
    rec = logging.LogRecord("x", logging.INFO, __file__, 1, "password=%s", ("hunter2pass",), None)
    assert "hunter2pass" not in th.format(rec)
    # uvicorn's text access log: the query string is redacted
    rec = logging.LogRecord("uvicorn.access", logging.INFO, __file__, 1, '%s - "%s %s HTTP/%s" %d',
                            ("1.2.3.4", "GET", "/api/x?token=abc123secret&code=oauth-code-xyz", "1.1", 200), None)
    observability._QueryRedact().filter(rec)
    assert "abc123secret" not in rec.getMessage() and "oauth-code-xyz" not in rec.getMessage()


def test_access_log_has_no_query_or_headers(client):
    lg, h, buf = _json_logger("sai-platform.access")
    was = observability._ACCESS_LOG[0]
    observability._ACCESS_LOG[0] = True
    try:
        client.get("/api/me?token=querysecret123", headers={"X-Request-ID": "r18-access",
                                                            "Cookie": "sai_session=cookiesecret123"})
        client.get("/healthz")                          # probes are not logged
    finally:
        observability._ACCESS_LOG[0] = was
        lg.removeHandler(h)
        lg.propagate = True
    lines = [json.loads(x) for x in buf.getvalue().splitlines()]
    me = [x for x in lines if x.get("request_id") == "r18-access"]
    assert me and me[0]["path"] == "/api/me" and me[0]["route"] == "/api/me" and me[0]["status"] == 200
    assert "duration_ms" in me[0]
    assert "querysecret123" not in buf.getvalue() and "cookiesecret123" not in buf.getvalue()
    assert client.headers["Authorization"][7:] not in buf.getvalue()
    assert not [x for x in lines if x.get("path") == "/healthz"]


# ---- health ---------------------------------------------------------------------------------------------------------
def test_healthz_and_readyz_ok():
    c = TestClient(app)
    assert c.get("/healthz").json() == {"ok": True}
    r = c.get("/readyz")
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ready"] is True
    assert set(body["checks"]) == {"database", "migrations", "data_dir", "object_store"}
    assert body["checks"]["migrations"]["schema"] == len(db.MIGRATIONS)
    assert body["checks"]["object_store"].get("skipped") is (not blobstore.enabled())
    assert c.get("/api/health").json()["ok"] is True          # the existing probe is unchanged


def test_readyz_database_down(monkeypatch):
    def down():
        raise db.OperationalError[0]("connection refused: postgresql://sai:pg-secret-pw@db/sai")
    monkeypatch.setattr(db, "conn", down)
    r = TestClient(app).get("/readyz")
    assert r.status_code == 503
    ch = r.json()["checks"]
    assert ch["database"]["ok"] is False and ch["migrations"]["ok"] is False
    assert "pg-secret-pw" not in r.text and "postgresql://" not in r.text


def test_readyz_migrations_behind(monkeypatch):
    monkeypatch.setattr(db, "version", lambda: len(db.MIGRATIONS) - 1)
    r = TestClient(app).get("/readyz")
    assert r.status_code == 503
    m = r.json()["checks"]["migrations"]
    assert m["ok"] is False and m["schema"] == len(db.MIGRATIONS) - 1 and m["head"] == len(db.MIGRATIONS)


def test_readyz_data_dir_not_writable(monkeypatch, tmp_path):
    blocker = tmp_path / "a-file"
    blocker.write_text("x")
    monkeypatch.setattr(config, "DATA_DIR", blocker / "data")        # under a file: nothing can be created
    r = TestClient(app).get("/readyz")
    assert r.status_code == 503 and r.json()["checks"]["data_dir"]["ok"] is False


def test_readyz_low_disk(monkeypatch):
    monkeypatch.setattr(config, "READY_MIN_FREE_MB", 10 ** 12)
    r = TestClient(app).get("/readyz")
    assert r.status_code == 503 and "MB free" in r.json()["checks"]["data_dir"]["error"]


def test_readyz_object_store(monkeypatch):
    monkeypatch.setenv("SAI_PLATFORM_S3_BUCKET", "r18-bucket")

    def unreachable():
        raise ConnectionError("endpoint http://minio:9000 unreachable")
    monkeypatch.setattr(blobstore, "ping", unreachable)
    r = TestClient(app).get("/readyz")
    assert r.status_code == 503
    assert r.json()["checks"]["object_store"] == {"ok": False, "error": "ConnectionError",
                                                   "ms": r.json()["checks"]["object_store"]["ms"]}
    monkeypatch.setattr(config, "READY_TIMEOUT_S", 0.2)
    monkeypatch.setattr(blobstore, "ping", lambda: time.sleep(2))
    t0 = time.time()
    r = TestClient(app).get("/readyz")
    assert r.status_code == 503 and "timed out" in r.json()["checks"]["object_store"]["error"]
    assert time.time() - t0 < 1.5
    monkeypatch.setattr(blobstore, "ping", lambda: None)
    assert TestClient(app).get("/readyz").status_code == 200


# ---- worker exporter and admin summary -------------------------------------------------------------------------------
def _free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def test_worker_metrics_server(monkeypatch):
    monkeypatch.setattr(config, "METRICS_TOKEN", "")
    with pytest.raises(RuntimeError, match="METRICS_TOKEN"):
        observability.serve_worker_metrics(_free_port(), "127.0.0.1")
    monkeypatch.setattr(config, "METRICS_TOKEN", TOKEN)
    alive = {"v": True}
    port = _free_port()
    srv = observability.serve_worker_metrics(port, "127.0.0.1", alive=lambda: alive["v"])
    try:
        base = f"http://127.0.0.1:{port}"
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + "/metrics", timeout=5)
        assert e.value.code == 401
        req = urllib.request.Request(base + "/metrics", headers={"Authorization": "Bearer " + TOKEN})
        body = urllib.request.urlopen(req, timeout=5).read().decode()
        assert "sai_platform_jobs_finished_total" in body or "sai_platform_job_duration_seconds" in body
        assert "sai_platform_farm_boards" not in body                  # cluster gauges come from the API only
        assert urllib.request.urlopen(base + "/healthz", timeout=5).status == 200
        alive["v"] = False
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(base + "/healthz", timeout=5)
        assert e.value.code == 503
    finally:
        srv.shutdown()
        srv.server_close()


def test_admin_health_summary(client):
    r = client.get("/api/admin/health")
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["readiness"]["ready"] is True and b["cluster"]["ok"] is True and b["metrics_enabled"] is True
    assert "requests" in b["process"]["http"] and b["process"]["db_backend"] in ("sqlite", "postgresql")
    email = f"r18-{uuid.uuid4().hex[:6]}@test.local"
    nu = auth.create_user(client.user["org_id"], email, "Eng", "engineer", "eng-pass-1234")
    eng = TestClient(app)
    eng.headers["Authorization"] = "Bearer " + auth.new_session(nu["id"])
    assert eng.get("/api/admin/health").status_code == 403


def test_docs_and_rules_exist():
    root = Path(__file__).resolve().parents[1]
    doc = (root / "docs" / "OBSERVABILITY.md").read_text()
    assert "SAI_PLATFORM_METRICS_TOKEN" in doc and "/readyz" in doc
    rules = (root / "deploy" / "prometheus" / "sai-platform-rules.yml").read_text()
    import yaml
    groups = yaml.safe_load(rules)["groups"]
    alerts = {r["alert"] for g in groups for r in g["rules"]}
    assert {"SaiPlatformApi5xxRate", "SaiPlatformApiLatencyP95", "SaiPlatformQueueBacklogAge",
            "SaiPlatformNoWorkerHeartbeat", "SaiPlatformFarmAgentsOffline", "SaiPlatformBoardRunsStuckPreparing",
            "SaiPlatformDbPoolSaturated", "SaiPlatformDiskSpaceLow"} <= alerts
    json.loads((root / "deploy" / "grafana" / "sai-platform-dashboard.json").read_text())
    assert "OBSERVABILITY.md" in (root / "docs" / "OPERATIONS.md").read_text()
