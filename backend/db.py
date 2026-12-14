# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Persistence: SQLite (WAL, one machine) or PostgreSQL (SAI_PLATFORM_DB_URL=postgresql://...: API and workers on
several machines) with the same numbered migrations.

Tables are owned by the modules that use them; this module owns the connection and the schema history. Modules write
SQLite-flavoured SQL (`?` placeholders, `INSERT OR REPLACE`); on PostgreSQL the connection wrapper translates it
(placeholders, upserts on the table's key, booleans as integers) and the migrations run with PostgreSQL types
(REAL -> DOUBLE PRECISION, INTEGER -> BIGINT, AUTOINCREMENT -> BIGSERIAL) under an advisory lock."""

from __future__ import annotations

import atexit
import json
import os
import re
import sqlite3
import threading
import time
import weakref
from contextlib import contextmanager

from . import config

_lock = threading.RLock()                  # migrations of this process run one at a time

MIGRATIONS: list[str] = [
    # 1: prototype v0.1
    """
    CREATE TABLE IF NOT EXISTS templates (id TEXT PRIMARY KEY, body TEXT, status TEXT, author TEXT, updated REAL);
    CREATE TABLE IF NOT EXISTS datasets (id TEXT PRIMARY KEY, body TEXT, created REAL);
    CREATE TABLE IF NOT EXISTS projects (id TEXT PRIMARY KEY, name TEXT, template_id TEXT, dataset_id TEXT,
                                         config TEXT, job_id TEXT, created REAL);
    CREATE TABLE IF NOT EXISTS jobs (id TEXT PRIMARY KEY, kind TEXT, project_id TEXT, status TEXT, stage TEXT,
                                     progress REAL, stages TEXT, result TEXT, error TEXT, params TEXT,
                                     created REAL, updated REAL);
    CREATE TABLE IF NOT EXISTS job_logs (job_id TEXT, seq INTEGER, ts REAL, line TEXT);
    CREATE INDEX IF NOT EXISTS job_logs_i ON job_logs(job_id, seq);
    CREATE TABLE IF NOT EXISTS boards (id TEXT PRIMARY KEY, name TEXT, target TEXT, agent_id TEXT, status TEXT,
                                       last_seen REAL, simulated INTEGER, info TEXT);
    CREATE TABLE IF NOT EXISTS hil_runs (id TEXT PRIMARY KEY, job_id TEXT, board_id TEXT, target TEXT, status TEXT,
                                         created REAL, updated REAL, request TEXT, result TEXT);
    CREATE TABLE IF NOT EXISTS calibration (target TEXT, objective TEXT, macs INTEGER, cycles INTEGER, run_id TEXT,
                                            created REAL);
    """,
    # 2: M1 - organisations, users, sessions, agents, audit, usage; org ownership; DB-backed job queue
    """
    CREATE TABLE orgs (id TEXT PRIMARY KEY, name TEXT, tier TEXT, created REAL, branding TEXT);
    CREATE TABLE users (id TEXT PRIMARY KEY, org_id TEXT, email TEXT UNIQUE, name TEXT, role TEXT, pw_hash TEXT,
                        created REAL, disabled INTEGER DEFAULT 0);
    CREATE TABLE sessions (token_hash TEXT PRIMARY KEY, user_id TEXT, created REAL, expires REAL);
    CREATE TABLE agents (id TEXT PRIMARY KEY, name TEXT, token_hash TEXT, created REAL, last_seen REAL,
                         disabled INTEGER DEFAULT 0);
    CREATE TABLE audit (ts REAL, org_id TEXT, user_id TEXT, action TEXT, target TEXT, detail TEXT);
    CREATE INDEX audit_i ON audit(org_id, ts);
    CREATE TABLE usage (ts REAL, org_id TEXT, kind TEXT, qty REAL, ref TEXT);
    CREATE INDEX usage_i ON usage(org_id, ts);
    ALTER TABLE templates ADD COLUMN org_id TEXT;
    ALTER TABLE datasets ADD COLUMN org_id TEXT;
    ALTER TABLE projects ADD COLUMN org_id TEXT;
    ALTER TABLE jobs ADD COLUMN org_id TEXT;
    ALTER TABLE jobs ADD COLUMN user_id TEXT;
    ALTER TABLE jobs ADD COLUMN priority INTEGER DEFAULT 0;
    ALTER TABLE jobs ADD COLUMN worker TEXT;
    ALTER TABLE jobs ADD COLUMN attempts INTEGER DEFAULT 0;
    ALTER TABLE jobs ADD COLUMN cancel_requested INTEGER DEFAULT 0;
    ALTER TABLE hil_runs ADD COLUMN org_id TEXT;
    CREATE INDEX jobs_queue_i ON jobs(status, priority, created);
    """,
    # 3: M3 - board-farm measurements of exact programs (plan digest), the platform's `measured` evidence
    """
    CREATE TABLE measurements (target TEXT, plan_digest TEXT, cycles INTEGER, stack_painted INTEGER, board TEXT,
                               run_id TEXT, created REAL);
    CREATE INDEX measurements_i ON measurements(target, plan_digest);
    """,
    # 4: M4 - board health, nightly regression results
    """
    ALTER TABLE boards ADD COLUMN fail_count INTEGER DEFAULT 0;
    ALTER TABLE boards ADD COLUMN health TEXT;
    CREATE TABLE regressions (run_id TEXT, template TEXT, size TEXT, target TEXT, ram INTEGER, flash INTEGER,
                              cycles INTEGER, feasible INTEGER, hil_match INTEGER, sai_version TEXT, created REAL);
    CREATE INDEX regressions_i ON regressions(template, size, target, created);
    """,
    # 5: review fixes - platform settings (queue pause shared by every worker process)
    """
    CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT);
    """,
    # 6: training monitoring - per-epoch metrics of every training run (live curves)
    """
    CREATE TABLE job_metrics (job_id TEXT, seq INTEGER, ts REAL, series TEXT, data TEXT);
    CREATE INDEX job_metrics_i ON job_metrics(job_id, seq);
    """,
    # 7: four roles (engineer, researcher, manager, admin) and manager approval of compiled-package downloads
    """
    UPDATE users SET role='admin' WHERE role IN ('platform_admin', 'org_admin');
    UPDATE users SET role='engineer' WHERE role IN ('member', 'lab');
    CREATE TABLE package_approvals (job_id TEXT PRIMARY KEY, org_id TEXT, status TEXT, requested_by TEXT,
                                    requested_at REAL, request_note TEXT, decided_by TEXT, decided_at REAL,
                                    decision_note TEXT, downloads INTEGER DEFAULT 0, last_download REAL);
    CREATE INDEX package_approvals_i ON package_approvals(org_id, status);
    """,
    # 8: architecture library (custom entries; built-ins live in backend/archlib.py) and SAI verification results
    """
    CREATE TABLE architectures (id TEXT PRIMARY KEY, org_id TEXT, status TEXT, data TEXT, created_by TEXT,
                                created REAL, updated REAL);
    CREATE TABLE architecture_checks (arch_id TEXT, target TEXT, sai_version TEXT, ok INTEGER, fits INTEGER,
                                      ram INTEGER, flash INTEGER, latency_ms REAL, plan TEXT, detail TEXT,
                                      checked REAL);
    CREATE INDEX architecture_checks_i ON architecture_checks(arch_id, target, checked);
    """,
    # 9: recordings (continuous signals to label, captured live or imported) and data connections (cloud / DB)
    """
    CREATE TABLE recordings (id TEXT PRIMARY KEY, org_id TEXT, meta TEXT, status TEXT, token_hash TEXT,
                             created REAL, updated REAL);
    CREATE INDEX recordings_i ON recordings(org_id, created);
    CREATE TABLE connections (id TEXT PRIMARY KEY, org_id TEXT, kind TEXT, name TEXT, config TEXT, secret TEXT,
                              created_by TEXT, created REAL);
    CREATE INDEX connections_i ON connections(org_id);
    """,
    # 10: models SAI refused for a missing operator (compiler roadmap signal) and drift checks of projects
    """
    CREATE TABLE operator_gaps (id INTEGER PRIMARY KEY AUTOINCREMENT, created REAL, org_id TEXT, job_id TEXT,
                                kind TEXT, source TEXT, op TEXT, target TEXT, capability TEXT, reason TEXT,
                                model_ops TEXT);
    CREATE INDEX operator_gaps_i ON operator_gaps(op, created);
    CREATE TABLE drift_checks (id TEXT PRIMARY KEY, job_id TEXT, org_id TEXT, created REAL, source TEXT,
                               status TEXT, result TEXT);
    CREATE INDEX drift_checks_i ON drift_checks(job_id, created);
    """,
    # 11: customer-VPC workers (data access inside the customer's network) and partner-hosted boards
    """
    CREATE TABLE vpc_workers (id TEXT PRIMARY KEY, org_id TEXT, name TEXT, token_hash TEXT, created REAL,
                              last_seen REAL, disabled INTEGER DEFAULT 0, info TEXT);
    CREATE TABLE vpc_tasks (id TEXT PRIMARY KEY, org_id TEXT, connection_id TEXT, kind TEXT, payload TEXT,
                            status TEXT, worker_id TEXT, result TEXT, error TEXT, created REAL, updated REAL);
    CREATE INDEX vpc_tasks_i ON vpc_tasks(org_id, status, created);
    ALTER TABLE agents ADD COLUMN partner TEXT;
    CREATE TABLE partner_boards (id TEXT PRIMARY KEY, partner TEXT, board TEXT, vendor TEXT, mcu TEXT, core TEXT,
                                 target TEXT, status TEXT, url TEXT, notes TEXT, created REAL);
    """,
    # 12: front-end timing from board runs (cycles per counted operation, per target and front-end kind)
    """
    CREATE TABLE frontend_calibration (target TEXT, kind TEXT, ops INTEGER, cycles INTEGER, evidence TEXT,
                                       run_id TEXT, created REAL);
    """,
    # 13: one log line per (job_id, seq): two workers on one job can no longer write interleaved duplicates.
    # Existing duplicates are collapsed first (one line kept per key) with portable SQL (SQLite and PostgreSQL).
    """
    CREATE TABLE job_logs_dedup AS SELECT job_id, seq, MIN(ts) AS ts, MIN(line) AS line FROM job_logs
        GROUP BY job_id, seq HAVING COUNT(*) > 1;
    DELETE FROM job_logs WHERE (SELECT COUNT(*) FROM job_logs x WHERE x.job_id = job_logs.job_id
        AND x.seq = job_logs.seq) > 1;
    INSERT INTO job_logs (job_id, seq, ts, line) SELECT job_id, seq, ts, line FROM job_logs_dedup;
    DROP TABLE job_logs_dedup;
    CREATE UNIQUE INDEX IF NOT EXISTS job_logs_u ON job_logs(job_id, seq);
    """,
]

# security / data review (2026-12-01): sign-in throttle shared by every process and machine (failures per account
# and per client address), and the audit index the package history reads
MIGRATIONS.append("""
    CREATE TABLE login_failures (key TEXT, ts REAL);
    CREATE INDEX login_failures_i ON login_failures(key, ts);
    CREATE INDEX audit_target_i ON audit(target, ts);
    """)

# enterprise access (round 17): per-organisation security policy and single sign-on (OIDC / SAML), the SSO login
# states (state, nonce, PKCE verifier; single use), linked IdP identities, TOTP two-factor login with hashed recovery
# codes and short-lived second-step challenges, and scoped personal API tokens for CI
MIGRATIONS.append("""
    CREATE TABLE org_security (org_id TEXT PRIMARY KEY, require_2fa INTEGER DEFAULT 0, sso_required INTEGER DEFAULT 0,
                               sso_kind TEXT, sso_enabled INTEGER DEFAULT 0, sso_config TEXT, sso_secret TEXT,
                               updated REAL, updated_by TEXT);
    CREATE TABLE sso_states (state_hash TEXT PRIMARY KEY, org_id TEXT, nonce TEXT, verifier TEXT, next TEXT,
                             created REAL, expires REAL);
    CREATE TABLE sso_identities (issuer TEXT, subject TEXT, user_id TEXT, org_id TEXT, created REAL, last_login REAL,
                                 PRIMARY KEY (issuer, subject));
    CREATE TABLE user_mfa (user_id TEXT PRIMARY KEY, secret TEXT, enabled INTEGER DEFAULT 0, last_step INTEGER DEFAULT 0,
                           created REAL, enabled_at REAL);
    CREATE TABLE mfa_recovery (user_id TEXT, code_hash TEXT, used REAL);
    CREATE INDEX mfa_recovery_i ON mfa_recovery(user_id);
    CREATE TABLE mfa_challenges (token_hash TEXT PRIMARY KEY, user_id TEXT, purpose TEXT, created REAL, expires REAL,
                                 attempts INTEGER DEFAULT 0);
    CREATE TABLE api_tokens (id TEXT PRIMARY KEY, user_id TEXT, org_id TEXT, name TEXT, token_hash TEXT UNIQUE,
                             prefix TEXT, scopes TEXT, created REAL, expires REAL, last_used REAL, last_ip TEXT,
                             revoked REAL);
    CREATE INDEX api_tokens_user_i ON api_tokens(user_id);
    """)


# real-hardware readiness (round 17): calibration runs of the reference set on one board. Every point keeps the
# board it ran on and its evidence (from the boards row: measured / emulated_instructions / emulated_icount); fits
# are per target and plan objective (cycles per MAC) or front-end kind (cycles per operation), never mixing evidence.
MIGRATIONS.append("""
    CREATE TABLE calibration_points (job_id TEXT, run_id TEXT, board_id TEXT, target TEXT, item TEXT, scope TEXT,
                                     key TEXT, macs INTEGER, ops INTEGER, counted INTEGER, evidence TEXT,
                                     plan_digest TEXT, created REAL);
    CREATE INDEX calibration_points_i ON calibration_points(target, scope, key, created);
    CREATE TABLE calibration_fits (job_id TEXT, board_id TEXT, target TEXT, scope TEXT, key TEXT, slope REAL,
                                   overhead REAL, samples INTEGER, evidence TEXT, residual REAL, created REAL);
    CREATE INDEX calibration_fits_i ON calibration_fits(target, scope, key, created);
    """)


# enterprise v2 (round 18): SAML 2.0 single sign-on per organisation (its configuration next to OIDC's, the AuthnRequest
# IDs it waits for - single use, bound to the browser - and the IDs of accepted assertions until they expire: no
# replay), the organisation IP allowlist, and SCIM 2.0 provisioning (hashed bearer tokens, the SCIM view of users,
# groups and their members; group -> role mapping in org_security.scim_config)
MIGRATIONS.append("""
    ALTER TABLE org_security ADD COLUMN saml_enabled INTEGER DEFAULT 0;
    ALTER TABLE org_security ADD COLUMN saml_config TEXT;
    ALTER TABLE org_security ADD COLUMN ip_allowlist TEXT;
    ALTER TABLE org_security ADD COLUMN scim_config TEXT;
    CREATE TABLE saml_requests (request_id TEXT PRIMARY KEY, org_id TEXT, relay_hash TEXT, next TEXT, created REAL,
                                expires REAL);
    CREATE TABLE saml_assertions (assertion_hash TEXT PRIMARY KEY, org_id TEXT, created REAL, expires REAL);
    CREATE TABLE scim_tokens (id TEXT PRIMARY KEY, org_id TEXT, name TEXT, token_hash TEXT UNIQUE, prefix TEXT,
                              created REAL, created_by TEXT, last_used REAL, last_ip TEXT, revoked REAL);
    CREATE INDEX scim_tokens_org_i ON scim_tokens(org_id);
    CREATE TABLE scim_users (user_id TEXT PRIMARY KEY, org_id TEXT, external_id TEXT, data TEXT,
                             deleted INTEGER DEFAULT 0, created REAL, updated REAL);
    CREATE INDEX scim_users_org_i ON scim_users(org_id);
    CREATE TABLE scim_groups (id TEXT PRIMARY KEY, org_id TEXT, display_name TEXT, external_id TEXT, created REAL,
                              updated REAL);
    CREATE INDEX scim_groups_org_i ON scim_groups(org_id);
    CREATE TABLE scim_members (group_id TEXT, user_id TEXT, PRIMARY KEY (group_id, user_id));
    CREATE INDEX scim_members_user_i ON scim_members(user_id);
""")


# observability (round 18): job worker heartbeats (one row per worker thread, refreshed every ~30 s by its process;
# what /metrics and the admin page report as live workers) and the request that created a job (X-Request-ID)
MIGRATIONS.append("""
    CREATE TABLE workers (id TEXT PRIMARY KEY, host TEXT, pid INTEGER, kinds TEXT, started REAL, last_seen REAL,
                          job_id TEXT, loop_ts REAL);
    CREATE INDEX workers_seen_i ON workers(last_seen);
    ALTER TABLE jobs ADD COLUMN request_id TEXT;
    """)

# security review (round 19): request rate limits shared by every API process and machine (backend/ratelimit.py):
# one row per counted request, sliding window per key
MIGRATIONS.append("""
    CREATE TABLE rate_hits (key TEXT, ts REAL);
    CREATE INDEX rate_hits_i ON rate_hits(key, ts);
    CREATE INDEX rate_hits_ts_i ON rate_hits(ts);
    """)


# usage metering and billing (round 19, docs/BILLING.md): append-only usage events, one per (meter, source event) -
# a retry, a second worker or a second machine recording the same thing inserts nothing; the billing period (UTC
# month) is stored with the event (an event for a period already closed is booked into the next open one); closed
# periods keep their frozen statement; board runs keep the time a board claimed them (board minutes)
MIGRATIONS.append("""
    CREATE TABLE usage_events (id INTEGER PRIMARY KEY AUTOINCREMENT, org_id TEXT, meter TEXT, dim TEXT, value REAL,
                               ts REAL, day TEXT, period TEXT, source_id TEXT, project_id TEXT, job_id TEXT,
                               detail TEXT, created REAL);
    CREATE UNIQUE INDEX usage_events_u ON usage_events(meter, source_id);
    CREATE INDEX usage_events_org_i ON usage_events(org_id, period, meter);
    CREATE TABLE billing_periods (org_id TEXT, period TEXT, closed REAL, closed_by TEXT, statement TEXT,
                                  PRIMARY KEY (org_id, period));
    ALTER TABLE hil_runs ADD COLUMN started REAL;
    """)


# customer onboarding (round 19): the guided first-run flow's state, one row per user (board, data, first project,
# dismissed / completed); JSON in `state` so later steps need no migration
MIGRATIONS.append("""
    CREATE TABLE onboarding (user_id TEXT PRIMARY KEY, org_id TEXT, state TEXT, created REAL, updated REAL);
    CREATE INDEX onboarding_org_i ON onboarding(org_id);
    """)

# onboarding analytics, tours and welcome email (round 20): first-party funnel events (the first time each user reached
# each step: one row per (user, event), detail JSON with the board / data kind / sample; swept after
# SAI_PLATFORM_ONBOARDING_EVENTS_DAYS), per-user in-app tour state (seen / completed / dismissed), the mail outbox
# (sent by the maintenance loop with retries; `dedupe` makes a second welcome for the same user insert nothing) and
# per-user mail preferences (opt-out)
MIGRATIONS.append("""
    CREATE TABLE onboarding_events (user_id TEXT, org_id TEXT, event TEXT, detail TEXT, ref TEXT, ts REAL);
    CREATE UNIQUE INDEX onboarding_events_u ON onboarding_events(user_id, event);
    CREATE INDEX onboarding_events_org_i ON onboarding_events(org_id, ts);
    CREATE INDEX onboarding_events_ts_i ON onboarding_events(ts);
    CREATE TABLE ui_tours (user_id TEXT, tour TEXT, status TEXT, updated REAL, PRIMARY KEY (user_id, tour));
    CREATE TABLE mail_outbox (id TEXT PRIMARY KEY, dedupe TEXT, user_id TEXT, org_id TEXT, kind TEXT, subject TEXT,
                              body_text TEXT, body_html TEXT, status TEXT, attempts INTEGER DEFAULT 0, next_try REAL,
                              last_error TEXT, created REAL, sent REAL);
    CREATE UNIQUE INDEX mail_outbox_dedupe_u ON mail_outbox(dedupe);
    CREATE INDEX mail_outbox_due_i ON mail_outbox(status, next_try);
    CREATE TABLE user_prefs (user_id TEXT PRIMARY KEY, mail_opt_out INTEGER DEFAULT 0, updated REAL);
    """)


# security review 2 (round 20, docs/THREAT_MODEL.md): idle timeout of browser sessions (last activity, refreshed at
# most every few minutes; a stricter per-organisation limit), expiring and rotating lab-agent / VPC-worker tokens
# (the previous token keeps working until prev_expires: running agents switch over), and single sign-on email domains
# proven by a DNS TXT record (one organisation per verified domain)
MIGRATIONS.append("""
    ALTER TABLE sessions ADD COLUMN last_seen REAL;
    CREATE INDEX sessions_user_i ON sessions(user_id);
    ALTER TABLE org_security ADD COLUMN session_idle_minutes INTEGER;
    ALTER TABLE agents ADD COLUMN expires REAL;
    ALTER TABLE agents ADD COLUMN prev_token_hash TEXT;
    ALTER TABLE agents ADD COLUMN prev_expires REAL;
    ALTER TABLE agents ADD COLUMN rotated REAL;
    CREATE INDEX agents_token_i ON agents(token_hash);
    CREATE INDEX agents_prev_token_i ON agents(prev_token_hash);
    ALTER TABLE vpc_workers ADD COLUMN expires REAL;
    ALTER TABLE vpc_workers ADD COLUMN prev_token_hash TEXT;
    ALTER TABLE vpc_workers ADD COLUMN prev_expires REAL;
    ALTER TABLE vpc_workers ADD COLUMN rotated REAL;
    CREATE INDEX vpc_workers_token_i ON vpc_workers(token_hash);
    CREATE INDEX vpc_workers_prev_token_i ON vpc_workers(prev_token_hash);
    CREATE TABLE sso_domains (org_id TEXT, domain TEXT, token TEXT, status TEXT, created REAL, created_by TEXT,
                              verified REAL, verified_by TEXT, method TEXT, legacy_until REAL, checked REAL,
                              last_error TEXT, PRIMARY KEY (org_id, domain));
    CREATE INDEX sso_domains_domain_i ON sso_domains(domain);
    CREATE UNIQUE INDEX sso_domains_verified_u ON sso_domains(domain) WHERE status='verified';
    """)

# load and scale (round 22, docs/OPERATIONS.md "Scale and load testing"): indexes for the per-organisation list pages
# and the queue measured with 200 organisations / 200,000 jobs (tools/seed_scale.py), where every list query was a
# full table scan: jobs / AutoML studies / packages / datasets / board runs per organisation, newest first; the job
# claim (a partial index on the queued rows only, in claim order); lab agents polling for queued board runs; the
# expired-session sweep every sign-in runs; projects of a dataset and an organisation's users
MIGRATIONS.append("""
    CREATE INDEX IF NOT EXISTS jobs_org_created_i ON jobs(org_id, created);
    CREATE INDEX IF NOT EXISTS jobs_org_kind_created_i ON jobs(org_id, kind, created);
    CREATE INDEX IF NOT EXISTS jobs_org_status_updated_i ON jobs(org_id, status, updated);
    CREATE INDEX IF NOT EXISTS jobs_status_updated_i ON jobs(status, updated);
    CREATE INDEX IF NOT EXISTS jobs_created_i ON jobs(created);
    CREATE INDEX IF NOT EXISTS jobs_kind_created_i ON jobs(kind, created);
    CREATE INDEX IF NOT EXISTS jobs_claim_i ON jobs(priority DESC, created) WHERE status='queued';
    CREATE INDEX IF NOT EXISTS jobs_project_i ON jobs(project_id);
    CREATE INDEX IF NOT EXISTS datasets_org_created_i ON datasets(org_id, created);
    CREATE INDEX IF NOT EXISTS projects_dataset_i ON projects(dataset_id);
    CREATE INDEX IF NOT EXISTS projects_org_created_i ON projects(org_id, created);
    CREATE INDEX IF NOT EXISTS hil_runs_org_created_i ON hil_runs(org_id, created);
    CREATE INDEX IF NOT EXISTS hil_runs_job_i ON hil_runs(job_id, created);
    CREATE INDEX IF NOT EXISTS hil_runs_queue_i ON hil_runs(status, target, created);
    CREATE INDEX IF NOT EXISTS sessions_expires_i ON sessions(expires);
    CREATE INDEX IF NOT EXISTS users_org_i ON users(org_id);
    CREATE INDEX IF NOT EXISTS architectures_org_i ON architectures(org_id, created);
    """)


def postgres() -> bool:
    return bool(config.DB_URL)


# ---- PostgreSQL ----------------------------------------------------------------------------------------------------
UPSERT_KEYS = {"templates": "id", "datasets": "id", "package_approvals": "job_id", "settings": "key", "jobs": "id"}
_UPSERT = re.compile(r"^\s*INSERT\s+OR\s+REPLACE\s+INTO\s+(\w+)\s*\(([^)]*)\)", re.I | re.S)


def translate(sql: str) -> str:
    """SQLite-flavoured SQL as PostgreSQL: `?` -> `%s` (a literal % doubled), INSERT OR REPLACE -> an upsert on the
    table's key."""
    m = _UPSERT.match(sql)
    if m:
        table, cols = m.group(1), [c.strip() for c in m.group(2).split(",")]
        key = UPSERT_KEYS.get(table)
        if not key:
            raise ValueError(f"INSERT OR REPLACE on {table}: no upsert key registered in db.UPSERT_KEYS")
        sql = re.sub(r"^\s*INSERT\s+OR\s+REPLACE\s+INTO", "INSERT INTO", sql, count=1, flags=re.I)
        sql += f" ON CONFLICT ({key}) DO UPDATE SET " + ", ".join(f"{c}=EXCLUDED.{c}" for c in cols if c != key)
    return sql.replace("%", "%%").replace("?", "%s")


def ddl(stmt: str) -> str | None:
    """A migration statement with PostgreSQL types (None: SQLite-only, skipped)."""
    if stmt.lstrip().upper().startswith("PRAGMA"):
        return None
    stmt = re.sub(r"\bINTEGER\s+PRIMARY\s+KEY\s+AUTOINCREMENT\b", "BIGSERIAL PRIMARY KEY", stmt, flags=re.I)
    stmt = re.sub(r"\bREAL\b", "DOUBLE PRECISION", stmt)
    return re.sub(r"\bINTEGER\b", "BIGINT", stmt)


class Row(tuple):
    """A result row like sqlite3.Row: by position, by column name, and dict(row)."""

    def __new__(cls, values, names):
        r = super().__new__(cls, values)
        r._names = names
        return r

    def keys(self):
        return list(self._names)

    def __getitem__(self, k):
        if isinstance(k, str):
            return tuple.__getitem__(self, self._names.index(k))
        return tuple.__getitem__(self, k)


def _row_factory(cursor):
    names = [d.name for d in cursor.description or []]
    return lambda values: Row(values, names)


def _params(params):
    if params is None:
        return None
    return tuple(int(v) if isinstance(v, bool) else v for v in params)


class _PG:
    """The psycopg connection with sqlite3's `execute` surface (translated SQL, Row results)."""

    def __init__(self, raw):
        self.raw = raw

    def execute(self, sql: str, params=()):
        return self.raw.execute(translate(sql), _params(params))

    def commit(self):
        self.raw.commit()

    def rollback(self):
        self.raw.rollback()


# errors a caller may catch whichever database is configured
OperationalError: tuple = (sqlite3.OperationalError,)
IntegrityError: tuple = (sqlite3.IntegrityError,)
try:                                          # psycopg is optional (only needed with SAI_PLATFORM_DB_URL)
    import psycopg as _psycopg
    OperationalError = (sqlite3.OperationalError, _psycopg.errors.UndefinedTable, _psycopg.OperationalError)
    IntegrityError = (sqlite3.IntegrityError, _psycopg.errors.IntegrityError)
except ImportError:                           # pragma: no cover
    _psycopg = None


# ---- connections ---------------------------------------------------------------------------------------------------
# `with db.conn() as c:` is one transaction: committed when the block ends, rolled back when it raises. Connections
# are reused, not opened per block: PostgreSQL through a bounded pool per process (config.DB_POOL, psycopg_pool),
# SQLite through one connection per thread (WAL: readers never wait; writers wait on SQLite's busy timeout). A
# block opened inside another block of the same thread gets a connection of its own, as before (its own
# transaction; never a second pool slot a busy pool could deadlock on).
_local = threading.local()
_nested = {"n": 0}
_pools: dict = {}
_pools_lock = threading.Lock()
try:                                          # optional, like psycopg: without it every block opens a connection
    from psycopg_pool import ConnectionPool as _ConnectionPool
except ImportError:                           # pragma: no cover
    _ConnectionPool = None


class _SqliteConn(sqlite3.Connection):
    """A reusable SQLite connection: remembers the cursors of the current block so that releasing it closes them
    (an unfinished SELECT would otherwise keep a WAL read snapshot open into the thread's next block)."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._cursors = weakref.WeakSet()

    def _track(self, cur):
        self._cursors.add(cur)
        return cur

    def cursor(self, *a, **k):
        return self._track(super().cursor(*a, **k))

    def execute(self, *a, **k):
        return self._track(super().execute(*a, **k))

    def executemany(self, *a, **k):
        return self._track(super().executemany(*a, **k))

    def executescript(self, *a, **k):
        return self._track(super().executescript(*a, **k))

    def release(self):
        for cur in list(self._cursors):
            try:
                cur.close()
            except sqlite3.Error:
                pass
        self._cursors.clear()


def _sqlite_open(path: str) -> _SqliteConn:
    c = sqlite3.connect(path, timeout=30, factory=_SqliteConn, check_same_thread=True)
    c.row_factory = sqlite3.Row
    return c


def _held() -> set:
    h = getattr(_local, "held", None)
    if h is None:
        h = _local.held = set()
    return h


@contextmanager
def _sqlite_conn():
    path, pid = str(config.DB_PATH), os.getpid()
    held = _held()
    cache = getattr(_local, "sqlite", None)
    if cache is None or cache[0] != pid:      # first use in this thread (or a forked child: never share a handle)
        cache = _local.sqlite = (pid, {})
    nested = path in held
    c = _sqlite_open(path) if nested else cache[1].get(path)
    if c is None:
        c = cache[1][path] = _sqlite_open(path)
    if not nested:
        held.add(path)
    ok = False
    try:
        yield c
        c.commit()
        ok = True
    except sqlite3.Error as e:
        _error(e)
        raise
    finally:
        try:
            c.release()
            if not ok:
                c.rollback()
        except sqlite3.Error:                 # a broken handle is not reused
            cache[1].pop(path, None)
            nested = True
        if nested:
            c.close()
        else:
            held.discard(path)


def _pool():
    """This process's pool for config.DB_URL (None: psycopg_pool not installed)."""
    if _ConnectionPool is None:
        return None
    key = (os.getpid(), config.DB_URL)
    p = _pools.get(key)
    if p is None:
        with _pools_lock:
            p = _pools.get(key)
            if p is None:
                extra = {"check": _ConnectionPool.check_connection} if hasattr(_ConnectionPool, "check_connection") \
                    else {}                   # a connection the server dropped is replaced, not handed out
                kw = {"row_factory": _row_factory}
                if config.DB_STATEMENT_TIMEOUT_MS > 0:          # set at connect: no extra round trip per checkout
                    kw["options"] = f"-c statement_timeout={config.DB_STATEMENT_TIMEOUT_MS}"
                p = _ConnectionPool(config.DB_URL, min_size=config.DB_POOL_MIN, max_size=config.DB_POOL, kwargs=kw,
                                    timeout=config.DB_POOL_TIMEOUT_S, max_idle=config.DB_POOL_MAX_IDLE_S,
                                    max_lifetime=config.DB_POOL_MAX_LIFETIME_S, name="sai-platform", open=True,
                                    **extra)
                _pools[key] = p
    return p


def pool_stats() -> dict | None:
    """This process's PostgreSQL pool: {size, in_use, available, waiting, max} (None: SQLite or no pool yet)."""
    p = _pools.get((os.getpid(), config.DB_URL)) if postgres() else None
    if p is None:
        return None
    s = p.get_stats()
    size, avail = s.get("pool_size", 0), s.get("pool_available", 0)
    return {"size": size, "in_use": max(0, size - avail), "available": avail,
            "waiting": s.get("requests_waiting", 0), "max": s.get("pool_max", config.DB_POOL),
            "timeouts": s.get("requests_errors", 0), "wait_ms": s.get("requests_wait_ms", 0),
            "nested_connects": _nested["n"]}


class Unavailable(RuntimeError):
    """The database cannot serve this request right now (pool exhausted, locked, timed out, connection lost): the
    HTTP layer answers 503 with Retry-After (backend/observability.py) instead of 500 or a hang."""


def transient(e: BaseException) -> bool:
    """A database error that a retry a little later is expected to clear: the pool had no free connection in time
    (SAI_PLATFORM_DB_POOL_TIMEOUT), SQLite is locked or busy, statement_timeout cancelled the query, the server is
    restarting / unreachable / dropped the connection. Programming errors and constraint violations are not."""
    if isinstance(e, Unavailable):
        return True
    if isinstance(e, sqlite3.OperationalError):
        m = str(e).lower()
        return "locked" in m or "busy" in m
    if _psycopg is None:
        return False
    if type(e).__name__ == "PoolTimeout":
        return True
    errs = _psycopg.errors
    if isinstance(e, (errs.QueryCanceled, errs.AdminShutdown, errs.CannotConnectNow, errs.TooManyConnections)):
        return True
    # connection-level failures are the base OperationalError itself (no SQLSTATE subclass)
    return type(e) is _psycopg.OperationalError


# called with every database error that leaves a `db.conn()` block (backend/observability.py counts them by class)
ERROR_HOOK = None


def _error(e: BaseException):
    hook = ERROR_HOOK
    if hook is not None:
        try:
            hook(e)
        except Exception:                     # noqa: BLE001 - metrics never break a query
            pass


def close_pools():
    """Close this process's PostgreSQL pools (at exit; tests that switch databases)."""
    with _pools_lock:
        for key in list(_pools):
            try:
                _pools.pop(key).close()
            except Exception:                 # noqa: BLE001 - shutting down
                pass


atexit.register(close_pools)


@contextmanager
def _pg_conn():
    if _psycopg is None:
        raise RuntimeError("SAI_PLATFORM_DB_URL is set but psycopg is not installed (pip install psycopg[binary])")
    held = _held()
    key = ("pg", config.DB_URL)
    pool = None if key in held else _pool()
    if pool is None:
        _nested["n"] += 1                     # an unpooled connection per nested block (pool_stats: nested_connects)
    try:
        raw = pool.getconn() if pool is not None else _psycopg.connect(config.DB_URL, row_factory=_row_factory)
    except Exception as e:                    # a full pool (PoolTimeout) or an unreachable server
        _error(e)
        raise
    if pool is not None:
        held.add(key)
    try:
        yield _PG(raw)
        raw.commit()
    except BaseException as e:
        if isinstance(e, _psycopg.Error):
            _error(e)
        try:
            raw.rollback()
        except Exception:                     # noqa: BLE001 - a broken connection: the pool discards it
            pass
        raise
    finally:
        if pool is not None:
            held.discard(key)
            pool.putconn(raw)
        else:
            raw.close()


def conn():
    """One transaction on a reused connection (see above): `with db.conn() as c: c.execute(...)`."""
    return _pg_conn() if postgres() else _sqlite_conn()


def _statements(sql: str) -> list[str]:
    return [x.strip() for x in sql.split(";") if x.strip()]


def _init_postgres():
    raw = _psycopg.connect(config.DB_URL, autocommit=True)     # transaction() below is the real one
    try:
        enc = raw.execute("SHOW server_encoding").fetchone()[0]
        if str(enc).upper() not in ("UTF8", "UTF-8"):
            raise RuntimeError(f"the PostgreSQL database uses {enc}: create it with ENCODING 'UTF8' "
                               "(text would come back as bytes)")
        with raw.transaction():
            raw.execute("SELECT pg_advisory_xact_lock(461781)")          # concurrent starters wait (any machine)
            raw.execute("CREATE TABLE IF NOT EXISTS schema_version (version BIGINT)")
            r = raw.execute("SELECT version FROM schema_version").fetchone()
            have = r[0] if r else 0
            if not r:
                raw.execute("INSERT INTO schema_version VALUES (0)")
            for v, sql in enumerate(MIGRATIONS, start=1):
                if v > have:
                    for stmt in _statements(sql):
                        st = ddl(stmt)
                        if st:
                            raw.execute(st)
                    raw.execute("UPDATE schema_version SET version=%s", (v,))
    finally:
        raw.close()


def init():
    """Apply pending migrations under an exclusive lock, each migration and its version bump in one transaction
    (SQLite DDL is transactional): concurrent starters (API + workers) wait, a crash leaves no half schema."""
    if postgres():
        if _psycopg is None:
            raise RuntimeError("SAI_PLATFORM_DB_URL is set but psycopg is not installed (pip install psycopg[binary])")
        return _init_postgres()
    # the journal-mode switch below takes a lock SQLite's busy timeout does not wait for: processes starting together
    # (API + workers, several API processes) would see "database is locked", so they migrate one at a time
    with _lock, exclusive("migrate"):
        c = sqlite3.connect(config.DB_PATH, timeout=60, isolation_level=None)
        try:
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("BEGIN EXCLUSIVE")
            try:
                c.execute("CREATE TABLE IF NOT EXISTS schema_version (version INTEGER)")
                r = c.execute("SELECT version FROM schema_version").fetchone()
                have = r[0] if r else 0
                if not r:
                    c.execute("INSERT INTO schema_version VALUES (0)")
                for v, sql in enumerate(MIGRATIONS, start=1):
                    if v > have:
                        for stmt in _statements(sql):
                            c.execute(stmt)
                        c.execute("UPDATE schema_version SET version=?", (v,))
                c.execute("COMMIT")
            except Exception:
                c.execute("ROLLBACK")
                raise
        finally:
            c.close()


@contextmanager
def exclusive(name: str):
    """One holder at a time across processes and machines: a PostgreSQL advisory lock, or a file lock next to the
    SQLite database. For start-up work every API / worker process would otherwise race on (bootstrap)."""
    import zlib
    if postgres():
        raw = _psycopg.connect(config.DB_URL, autocommit=True)
        key = zlib.crc32(name.encode()) & 0x7FFFFFFF
        try:
            raw.execute("SELECT pg_advisory_lock(%s)", (key,))
            try:
                yield
            finally:
                raw.execute("SELECT pg_advisory_unlock(%s)", (key,))
        finally:
            raw.close()
        return
    import fcntl
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    with open(config.DATA_DIR / f".lock-{name}", "w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def get_setting(key: str, default=None):
    with conn() as c:
        r = c.execute("SELECT value FROM settings WHERE key=?", (key,)).fetchone()
    return uj(r[0]) if r else default


def set_setting(key: str, value):
    with conn() as c:
        c.execute("INSERT INTO settings VALUES (?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                  (key, j(value)))


def version() -> int:
    with conn() as c:
        return c.execute("SELECT version FROM schema_version").fetchone()[0]


def j(v):
    return None if v is None else json.dumps(v)


def uj(v, default=None):
    return default if v is None else json.loads(v)


def now():
    return time.time()


def row(r):
    return None if r is None else dict(r)
