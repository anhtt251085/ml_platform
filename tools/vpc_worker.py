#!/usr/bin/env python3
# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Customer-VPC worker: reach data sources inside your own network for the SAI Platform.

Runs next to your data (any machine or container that can reach your MinIO, InfluxDB or PostgreSQL). It only makes
outbound HTTPS requests to the platform: it asks for work, does it against your private endpoint and sends back
the listing or the imported file. Credentials for your data sources stay in a local secrets file and are never
sent to the platform.

    1. Admin > VPC workers: create a worker, copy its token.
    2. Data > Cloud & database: create the connection with "through a VPC worker" ticked (no secrets there).
    3. On the worker machine (with this repository's backend/ next to it, or inside the platform image):

         export SAI_VPC_TOKEN=sai_vpc_...
         python tools/vpc_worker.py --server https://platform.example.com --secrets vpc-secrets.json

       or keep the token in a file the worker may write (--token-file, SAI_VPC_TOKEN_FILE): worker tokens expire
       (90 days by default) and a worker with a token file rotates its own before that (backend/tokenkeeper.py);
       without one it warns, and an admin rotates the token under Admin > VPC workers.

       vpc-secrets.json maps a connection *name* to its secrets, pinned to the endpoint they belong to, e.g.
         {"plant MinIO": {"endpoint": "http://minio.plant:9000", "bucket": "sensors", "secret_key": "..."},
          "historian": {"host": "db.plant", "port": 5432, "password": "..."},
          "line influx": {"url": "http://influx.plant:8086", "token": "..."},
          "blob": {"account": "plantstore", "sas": "..."}}
       (or set SAI_VPC_SECRET_<NAME> to such a JSON object, NAME upper-cased with non-alphanumerics as _).
       The pin fields (PIN_FIELDS below: S3 endpoint + bucket, Azure account, InfluxDB url, PostgreSQL host + port)
       are required: the worker refuses a task whose connection does not point at the pinned endpoint, so someone
       who edits the connection on the platform cannot redirect your local credentials to another host. Entries
       written before pins existed are refused with a message naming the fields to add.

    On-site AutoML (Research > AutoML > "on your site"): the worker also runs whole studies here, with the AutoML
    engine from this repository (automl/). The data, predictions and models never leave this machine; only the
    allow-listed report of sai_automl.site.share() is sent back. SAI resource numbers come from the platform, which
    receives only the architecture description. Set SAI_VPC_KEEP_DIR to keep the study folders here.

Private and plain-http endpoints are allowed here (this process runs inside your network)."""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

os.environ.setdefault("SAI_PLATFORM_ALLOW_PRIVATE_CONNECTORS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _toolenv  # noqa: E402

# Inside the platform image SAI_PLATFORM_DATA (/data) and SAI_PLATFORM_DB_URL point at the platform's own storage:
# the worker only needs a scratch directory (connectors' private helpers), never the platform's database.
_toolenv.isolate("sai-vpc-")

from backend import connectors  # noqa: E402

VERSION = "1"
MAX_ANSWER_BYTES = 16 << 20
TASK_ID = re.compile(r"vpct_[0-9a-f]{1,32}")        # a task id names a URL path and (SAI_VPC_KEEP_DIR) a folder


def valid_task(task) -> str | None:
    """Why a claimed task cannot be handled (malformed answer), or None."""
    if not isinstance(task, dict) or not isinstance(task.get("id"), str) or not TASK_ID.fullmatch(task["id"]):
        return "malformed task (bad id)"
    if not isinstance(task.get("connection"), dict) or not isinstance(task.get("payload"), dict):
        return "malformed task (no connection or payload)"
    return None


class Platform:
    def __init__(self, server: str, token: str, token_file: str | None = None):
        from backend.tokenkeeper import TokenKeeper
        self.server = server.rstrip("/")
        self.keeper = TokenKeeper(token, token_file, "VPC worker token")

    @property
    def token(self) -> str:
        return self.keeper.token

    def call(self, path: str, body: bytes | None = None, ctype: str = "application/json", headers: dict | None = None,
             rotate: bool = True):
        req = urllib.request.Request(self.server + path, data=body if body is not None else b"{}", method="POST",
                                     headers={"Authorization": f"Bearer {self.token}", "Content-Type": ctype,
                                              **(headers or {})})
        with urllib.request.urlopen(req, timeout=120) as r:
            raw = r.read(MAX_ANSWER_BYTES + 1)      # a server answering without end cannot exhaust memory here
            if len(raw) > MAX_ANSWER_BYTES:
                raise ValueError(f"the platform's answer to {path} is larger than {MAX_ANSWER_BYTES} bytes")
            out = r.status, (json.loads(raw) if raw else None)
            hdr = r.headers
        if rotate:                      # expiry headers: rotate before the token expires (token file), or warn
            self.keeper.seen(hdr, lambda: self.call("/api/vpc/token/rotate", rotate=False)[1])
        return out


PIN_FIELDS = {"s3": ("endpoint", "bucket"), "azure": ("account",), "influxdb": ("url",), "postgres": ("host", "port")}


class PinError(Exception):
    pass


def _norm(field: str, v) -> str:
    v = str(v if v is not None else "").strip()
    if field in ("endpoint", "url"):
        v = v.rstrip("/").lower()
    if field in ("host", "account"):
        v = v.lower()
    return v


def secrets_for(name: str, table: dict, kind: str | None = None, cfg: dict | None = None) -> dict:
    """The local secrets of a connection, only if the connection still points at the endpoint they are pinned to."""
    env = os.environ.get("SAI_VPC_SECRET_" + re.sub(r"[^A-Za-z0-9]", "_", name).upper())
    entry = json.loads(env) if env else table.get(name, {})
    if kind is None:
        return entry
    pins = PIN_FIELDS.get(kind, ())
    sec = {k: v for k, v in entry.items() if k not in pins}
    if not any(v for v in sec.values()):
        return {}                                   # nothing secret to protect
    missing = [f for f in pins if f not in entry]
    if missing:
        raise PinError(f"the local secrets of '{name}' are not pinned to an endpoint: add "
                       + ", ".join(f'"{f}": {json.dumps((cfg or {}).get(f))}' for f in missing)
                       + " to its entry in the secrets file (after checking that this is your endpoint)")
    bad = [f for f in pins if _norm(f, entry[f]) != _norm(f, (cfg or {}).get(f))]
    if bad:
        raise PinError(f"connection '{name}' now points to "
                       + ", ".join(f"{f}={(cfg or {}).get(f)!r}" for f in bad)
                       + "; its local secrets are pinned to "
                       + ", ".join(f"{f}={entry[f]!r}" for f in bad) + ": refused (the credentials stay here)")
    return sec


def run_site_study(task: dict, raw: bytes, name: str, pf) -> dict:
    """A whole AutoML study on this machine (roadmap L2). Only sai_automl.site.share()'s report goes back; the data,
    predictions and models stay here (in --keep-dir if given, else a temporary directory that is removed)."""
    import shutil
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "automl"))
    os.environ["PYTHONPATH"] = str(root / "automl") + os.pathsep + os.environ.get("PYTHONPATH", "")
    from sai_automl import profiler, site
    from sai_automl.study import Study
    p = task["payload"]
    if not TASK_ID.fullmatch(str(task.get("id"))):         # it names the study folder under SAI_VPC_KEEP_DIR
        raise ValueError("malformed task id")
    keep = os.environ.get("SAI_VPC_KEEP_DIR")
    work = Path(keep) / task["id"] if keep else Path(tempfile.mkdtemp(prefix="sai-site-"))
    work.mkdir(parents=True, exist_ok=True)
    try:
        src = work / (Path(name).name or "data.csv")
        src.write_bytes(raw)
        cfg = json.loads(json.dumps(p["config"]))
        cfg["data"]["path"] = str(src)
        if cfg["deployment"].get("profiler") == "sai":      # SAI stays on the platform: profile remotely
            profiler.register("sai", profiler.HTTPProfiler(pf.server + "/api/vpc/profile", pf.token, "sai"))
        st = Study.create(cfg, work / "runs")
        n = [0]

        def on_trial(t):
            n[0] += 1
            try:
                pf.call(f"/api/vpc/tasks/{task['id']}/progress", json.dumps(
                    {"completed": n[0], "last_candidate": t["candidate"], "last_status": t["status"],
                     "stage": t["stage"]}).encode())
            except Exception:                              # noqa: BLE001 - progress is best effort
                pass
        st.run(on_trial=on_trial)
        st.freeze()
        if p.get("run_test", True):
            st.evaluate_sealed()
        return {"ok": True, "result": site.share(st)}
    finally:
        if not keep:
            shutil.rmtree(work, ignore_errors=True)


def handle(task: dict, table: dict, pf=None) -> tuple[str, object]:
    """Returns ("json", {ok, result | error}) or ("file", (bytes, filename))."""
    c = task["connection"]
    kind, cfg = c["kind"], c["config"]
    sec = secrets_for(c["name"], table, kind, cfg)
    if task["kind"] == "automl":
        o = task["payload"]
        if o.get("key"):
            raw, name = connectors.fetch_with(kind, cfg, sec, o["key"])
        else:
            raw, name = connectors.time_to_seconds(connectors.query_with(kind, cfg, sec, o["query"])), "query.csv"
        return "json", run_site_study(task, raw, name, pf)
    if task["kind"] == "browse":
        return "json", {"ok": True, "result": {"items": connectors.browse_with(kind, cfg, sec, task["payload"].get("prefix", ""))}}
    if task["kind"] == "test":
        return "json", {"ok": True, "result": connectors.test_with(kind, cfg, sec)}
    if task["kind"] == "import":
        o = task["payload"]["options"]
        if o.get("key"):
            raw, name = connectors.fetch_with(kind, cfg, sec, o["key"])
        else:
            raw, name = connectors.time_to_seconds(connectors.query_with(kind, cfg, sec, o["query"])), "query.csv"
        return "file", (raw, name)
    return "json", {"ok": False, "error": f"unknown task kind {task['kind']}"}


def _backoff(delay: float) -> float:
    """Sleep delay (+ up to 25 % jitter); the next delay doubles up to 60 s: never a hot loop."""
    import random
    time.sleep(delay * (1 + random.random() / 4))
    return min(delay * 2, 60.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--server", required=True)
    ap.add_argument("--token", default=os.environ.get("SAI_VPC_TOKEN"))
    ap.add_argument("--token-file", default=os.environ.get("SAI_VPC_TOKEN_FILE"),
                    help="file holding the worker token; rewritten when the worker rotates its token")
    ap.add_argument("--secrets", help="JSON file: connection name -> secrets pinned to their endpoint")
    ap.add_argument("--once", action="store_true", help="handle the queued tasks, then exit")
    ap.add_argument(_toolenv.USE_PLATFORM_DATA, action="store_true", help=_toolenv.HELP)
    a = ap.parse_args()
    from backend.tokenkeeper import read_token
    a.token = read_token(a.token, a.token_file)
    if not a.token:
        sys.exit("give --token / --token-file or set SAI_VPC_TOKEN / SAI_VPC_TOKEN_FILE")
    table = json.loads(Path(a.secrets).read_text()) if a.secrets else {}
    pf = Platform(a.server, a.token, a.token_file)
    info = {"host": platform.node(), "worker": VERSION, "python": platform.python_version(),
            "connections_with_secrets": sorted(table)}
    idle, delay = 0, 2.0
    while True:
        try:
            st, task = pf.call("/api/vpc/claim", json.dumps({"info": info}).encode())
            delay = 2.0
        except urllib.error.HTTPError as e:
            if e.code == 401:
                sys.exit("the platform refused the token (disabled, expired or wrong)")
            delay = _backoff(delay)
            continue
        except Exception as e:                       # noqa: BLE001 - unreachable, timeout, garbled answer: back off
            print(f"platform unreachable or answered badly: {type(e).__name__}: {e}", file=sys.stderr)
            delay = _backoff(delay)
            continue
        if st == 204 or not task:
            if a.once:
                return
            idle = min(idle + 1, 5)
            time.sleep(0.5 * idle)
            continue
        idle = 0
        why = valid_task(task)
        if why:
            print(f"ignored a task: {why}", file=sys.stderr)
            delay = _backoff(delay)
            continue
        tid = task["id"]
        try:
            kind, out = handle(task, table, pf)
            if kind == "file":
                raw, name = out
                pf.call(f"/api/vpc/tasks/{tid}/file", raw, "application/octet-stream", {"X-Filename": name})
                print(f"{tid}: imported {name} ({len(raw)} bytes)")
            else:
                pf.call(f"/api/vpc/tasks/{tid}/complete", json.dumps(out).encode())
                print(f"{tid}: {task['kind']} done")
        except urllib.error.HTTPError as e:
            print(f"{tid}: platform answered {e.code}: {e.read()[:300].decode(errors='replace')}", file=sys.stderr)
        except Exception as e:                       # noqa: BLE001 - report every failure to the platform
            try:
                pf.call(f"/api/vpc/tasks/{tid}/complete", json.dumps({"ok": False, "error": f"{type(e).__name__}: {e}"[:900]}).encode())
            except Exception:                        # noqa: BLE001
                pass
            print(f"{tid}: failed: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
