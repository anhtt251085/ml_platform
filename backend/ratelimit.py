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
gateway); "login=40/60,scim=1200/60" overrides rules (count/window in seconds).

Atomic (round 20): the count and the insert of a request run in one transaction that first takes a lock on the key -
a PostgreSQL transaction-scoped advisory lock on (namespace, hashtext(key)), or SQLite's write lock (BEGIN
IMMEDIATE) - so requests racing on several threads, processes or machines can no longer overshoot a limit. Each
check holds the lock for two indexed statements only. Failed-password counting (`login_fail_ip`) reserves its slot
before the password is checked (`acquire`) and gives it back when the password was right (`release`), so a burst of
parallel guesses cannot pass the limit either.
"""

from __future__ import annotations

import ipaddress
import math
import os
import threading
import time
import weakref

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


LOCK_NS = 7261                           # PostgreSQL advisory-lock namespace of the rate limits (two-key form)


def _lock_key(c, key: str):
    """Serialise check-and-count of one key for the rest of this transaction (every process and machine)."""
    if db.postgres():
        c.execute("SELECT pg_advisory_xact_lock(CAST(? AS INTEGER), hashtext(CAST(? AS TEXT)))", (LOCK_NS, key))
    else:
        c.execute("BEGIN IMMEDIATE")        # the database's write lock (a fresh block is never inside a transaction)


class _KeyLock:
    __slots__ = ("lock", "__weakref__")

    def __init__(self):
        self.lock = threading.Lock()


_key_locks: "weakref.WeakValueDictionary[str, _KeyLock]" = weakref.WeakValueDictionary()
_key_locks_guard = threading.Lock()


def _local(key: str) -> _KeyLock:
    """This process's lock for one key (dropped when no request holds it)."""
    with _key_locks_guard:
        k = _key_locks.get(key)
        if k is None:
            k = _key_locks[key] = _KeyLock()
        return k


def count(key: str, window: float, c=None) -> tuple[int, float | None]:
    if c is None:
        with db.conn() as c2:
            return count(key, window, c2)
    r = c.execute("SELECT COUNT(*), MIN(ts) FROM rate_hits WHERE key=? AND ts>?", (key, time.time() - window)).fetchone()
    return int(r[0]), r[1]


def _wait(oldest: float | None, window: float) -> int:
    return max(1, math.ceil((oldest or time.time()) + window - time.time()))


def _sweep_due(now: float):
    with _lock:
        _sweep["n"] += 1
        due = _sweep["n"] % _SWEEP_EVERY == 1
    if due:                                 # old rows go now and then (indexed on ts)
        with db.conn() as c:
            c.execute("DELETE FROM rate_hits WHERE ts<?", (now - MAX_WINDOW,))


def record(key: str):
    """Count one request without a limit check (tests, imports of old data)."""
    now = time.time()
    with db.conn() as c:
        c.execute("INSERT INTO rate_hits (key, ts) VALUES (?,?)", (key, now))
    _sweep_due(now)


def retry_after(name: str, subject: str) -> int | None:
    """Seconds until `subject` may make another `name` request, or None while it is under the limit (a read: use
    `hit` / `acquire` to count)."""
    if not enabled():
        return None
    n, window = rule(name)
    used, oldest = count(f"{name}:{subject}", window)
    return None if used < n else _wait(oldest, window)


def acquire(name: str, subject: str) -> tuple[int | None, float | None]:
    """Atomically check `name`'s limit for `subject` and count one request: (None, ticket) when admitted, (Retry-After
    seconds, None) when over the limit (nothing counted). The ticket gives the slot back with `release`."""
    if not enabled():
        return None, None
    n, window = rule(name)
    key = f"{name}:{subject}"
    # requests of one key in this process queue here, without a database connection (round 22): a burst from one
    # client (a password-guessing script, a CI loop) used to park one pooled connection per waiting request on the
    # key's database lock, exhausting the pool for every other tenant of the process
    kl = _local(key)
    with kl.lock, db.conn() as c:
        _lock_key(c, key)
        now = time.time()
        # count and insert in one statement (round 22): the key's lock is held for one round trip, not two - under
        # load every request of one client queues on that lock (measured: 60 ms mean wait at 100 parallel sign-ins)
        if c.execute("INSERT INTO rate_hits (key, ts) SELECT ?, ? WHERE (SELECT COUNT(*) FROM rate_hits"
                     " WHERE key=? AND ts>?) < ?", (key, now, key, now - window, n)).rowcount != 1:
            oldest = c.execute("SELECT MIN(ts) FROM rate_hits WHERE key=? AND ts>?", (key, now - window)).fetchone()[0]
            return _wait(oldest, window), None
    _sweep_due(now)
    return None, now


def release(name: str, subject: str, ticket: float | None):
    """Un-count a request admitted by `acquire` (e.g. the password turned out right)."""
    if ticket is None:
        return
    with db.conn() as c:
        c.execute("DELETE FROM rate_hits WHERE key=? AND ts=?", (f"{name}:{subject}", ticket))


def hit(name: str, subject: str) -> int | None:
    """Count one request; returns the Retry-After seconds (and counts nothing) when over the limit. Atomic."""
    return acquire(name, subject)[0]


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
