# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Request rate limits for the abuse-prone endpoints (docs/THREAT_MODEL.md, docs/OPERATIONS.md).

Sliding window per key, counted in the database (table `rate_hits`), so the limits hold across every API process
and machine behind the load balancer. A request over its limit gets 429 with a Retry-After header (seconds) and is
not counted. Keys are the client address (backend/ipallow.py: the TCP peer, or X-Forwarded-For read through
SAI_PLATFORM_TRUSTED_PROXIES; IPv6 clients by their /64, since one host usually owns a whole /64), the signed-in
user, or the SCIM / VPC-worker credential, per rule below.

  rule              default              key            routes
  login             20 per minute        client         POST /api/auth/login
  login_fail_ip     50 per 15 minutes    client         failed passwords from one client, across accounts
                                                        (next to the per account+client throttle in backend/auth.py)
  mfa               30 per minute        client         POST /api/auth/2fa, /api/auth/2fa/enrol[/confirm]
  sso               60 per minute        client         SSO discovery, OIDC start/callback, SAML metadata/start/ACS
  password          10 per 15 minutes    user           POST /api/me/password
  credential        20 per hour          user           new API tokens, SCIM tokens, VPC-worker and lab-agent tokens
  user_create       100 per hour         user           POST /api/admin/users
  scim              600 per minute       client         every /scim/v2 request (before the token is checked)
  agent_register    30 per minute        client         POST /api/agent/register
  vpc_profile       120 per minute       VPC worker     POST /api/vpc/profile (runs the SAI compiler)
  fetch             30 per minute        user           URL imports, connector test/browse/import, SSO test
  upload            60 per minute        user           dataset / recording / model uploads
  export            10 per minute        user           audit-log and onboarding-analytics exports
  client_event      60 per minute        user           browser-reported onboarding events, tour state

Configuration: SAI_PLATFORM_RATE_LIMITS=0 switches every limit off (tests, or a deployment that limits at its
gateway); "login=40/60,scim=1200/60" overrides rules (count/window in seconds). The count and the insert are two
statements, so requests racing on several processes can overshoot a limit by the number of concurrent requests.
"""

from __future__ import annotations

import ipaddress
import math
import os
import threading
import time

from fastapi import HTTPException, Request

from . import db

RULES: dict[str, tuple[int, float]] = {
    "login": (20, 60), "login_fail_ip": (50, 900), "mfa": (30, 60), "sso": (60, 60), "password": (10, 900),
    "credential": (20, 3600), "user_create": (100, 3600), "scim": (600, 60), "agent_register": (30, 60),
    "vpc_profile": (120, 60), "fetch": (30, 60), "upload": (60, 60), "export": (10, 60),
    "client_event": (60, 60),
}
MAX_WINDOW = 3600
_SWEEP_EVERY = 200
_sweep = {"n": 0}
_lock = threading.Lock()


def _parse(spec: str) -> tuple[bool, dict[str, tuple[int, float]]]:
    spec = (spec or "").strip().lower()
    if spec in ("0", "off", "false", "no"):
        return False, {}
    out = {}
    for item in spec.split(","):
        name, _, val = item.partition("=")
        n, _, w = val.partition("/")
        try:
            out[name.strip()] = (max(1, int(n)), max(1.0, min(float(w or 60), MAX_WINDOW)))
        except ValueError:
            continue                        # a malformed override keeps the default
    return True, out


def enabled() -> bool:
    return _parse(os.environ.get("SAI_PLATFORM_RATE_LIMITS", ""))[0]


def rule(name: str) -> tuple[int, float]:
    return _parse(os.environ.get("SAI_PLATFORM_RATE_LIMITS", ""))[1].get(name) or RULES[name]


def client_key(request: Request) -> str:
    """The client as the limits see it: its address (trusted-proxy aware), IPv6 by /64, 'unknown' when unparseable."""
    from . import ipallow
    ip = ipallow.client_ip(request)
    if ip is None:
        return "unknown"
    if ip.version == 6:
        return str(ipaddress.ip_network(f"{ip}/64", strict=False))
    return str(ip)


def count(key: str, window: float) -> tuple[int, float | None]:
    with db.conn() as c:
        r = c.execute("SELECT COUNT(*), MIN(ts) FROM rate_hits WHERE key=? AND ts>?",
                      (key, time.time() - window)).fetchone()
    return int(r[0]), r[1]


def record(key: str):
    now = time.time()
    with db.conn() as c:
        c.execute("INSERT INTO rate_hits (key, ts) VALUES (?,?)", (key, now))
    with _lock:
        _sweep["n"] += 1
        due = _sweep["n"] % _SWEEP_EVERY == 1
    if due:                                 # old rows go now and then (indexed on ts)
        with db.conn() as c:
            c.execute("DELETE FROM rate_hits WHERE ts<?", (now - MAX_WINDOW,))


def retry_after(name: str, subject: str) -> int | None:
    """Seconds until `subject` may make another `name` request, or None while it is under the limit."""
    if not enabled():
        return None
    n, window = rule(name)
    used, oldest = count(f"{name}:{subject}", window)
    if used < n:
        return None
    return max(1, math.ceil((oldest or time.time()) + window - time.time()))


def hit(name: str, subject: str) -> int | None:
    """Count one request; returns the Retry-After seconds (and counts nothing) when over the limit."""
    wait = retry_after(name, subject)
    if wait is None and enabled():
        record(f"{name}:{subject}")
    return wait


def too_many(wait: int, what: str = "requests") -> HTTPException:
    return HTTPException(429, f"too many {what}; try again in {wait} s", headers={"Retry-After": str(wait)})


def enforce(name: str, subject: str, what: str = "requests"):
    wait = hit(name, subject)
    if wait is not None:
        raise too_many(wait, what)


def per_client(name: str, what: str = "requests"):
    """A route dependency: `name`'s limit per client address."""
    def dep(request: Request):
        enforce(name, client_key(request), what)
    dep.__name__ = f"ratelimit_{name}"
    return dep


def per_user(name: str, what: str = "requests"):
    """A route dependency: `name`'s limit per signed-in user (session or API token)."""
    from fastapi import Depends

    from . import auth

    def dep(u: dict = Depends(auth.current)):
        enforce(name, u["id"], what)
    dep.__name__ = f"ratelimit_{name}_user"
    return dep
