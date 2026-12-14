# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Board farm: a registry of physical (or simulated) MCU boards served by lab agents, a queue of
hardware-in-the-loop (HIL) runs, and the latency calibration those runs feed.

Protocol (docs/BOARD_AGENT_PROTOCOL.md): an agent on a lab PC owns some USB-attached boards. It registers them,
polls for runs targeting their MCU, downloads the SAI package, builds and flashes the board firmware, runs the
package's test vectors, and posts outputs + cycles + painted stack. The server checks outputs against the
expected ones and, for real (non-simulated) runs, adds a calibration point (MACs, cycles) for that target/plan.
"""

from __future__ import annotations

import json
import os
import random
import threading
import time
import uuid
from pathlib import Path

import numpy as np

from . import config, db, sai_engine

STALE_S = 30


MAX_BOARDS_PER_AGENT = 64
MAX_INFO_BYTES = 4096          # a board's registration description / one health report, as JSON


class AgentInputError(ValueError):
    """An agent sent a structurally invalid body (answered 400 with this message)."""


def _small_json(v, limit: int = MAX_INFO_BYTES, what: str = "value") -> dict:
    """A JSON object an agent reports, kept only when it is a dict of at most `limit` bytes (never truncated
    mid-text: truncated JSON would break every later read of the row)."""
    if not isinstance(v, dict):
        raise AgentInputError(f"{what} must be a JSON object")
    try:
        txt = json.dumps(v, default=str)
    except (TypeError, ValueError):
        raise AgentInputError(f"{what} is not serialisable") from None
    if len(txt) > limit:
        raise AgentInputError(f"{what} is larger than {limit} bytes")
    return v


def register(agent_id: str, boards: list[dict], simulated: bool = False) -> list[dict]:
    if not isinstance(boards, list):
        raise AgentInputError("boards must be a list of board objects")
    if len(boards) > MAX_BOARDS_PER_AGENT:
        raise AgentInputError(f"at most {MAX_BOARDS_PER_AGENT} boards per agent")
    out = []
    with db.conn() as c:
        for b in boards:
            if not isinstance(b, dict):
                raise AgentInputError("each board must be a JSON object")
            if b.get("target") not in sai_engine.TARGETS:
                continue
            bid = str(b.get("id") or f"{agent_id}:{b.get('serial', uuid.uuid4().hex[:6])}")[:64]
            info = db.j(_small_json({k: v for k, v in b.items() if k not in ("id", "name", "target")},
                                    what=f"board {bid}"))
            own = c.execute("SELECT agent_id FROM boards WHERE id=?", (bid,)).fetchone()
            if own and own[0] != agent_id:
                out.append({"id": bid, "error": "board id belongs to another agent"})
                continue
            if own:        # re-register: keep status, failures and quarantine; refresh description only
                c.execute("UPDATE boards SET name=?, target=?, info=?, last_seen=?, simulated=? WHERE id=?",
                          (str(b.get("name", bid))[:120], b["target"], info, db.now(), int(simulated), bid))
            else:
                c.execute("INSERT INTO boards (id, name, target, agent_id, status, last_seen, simulated, info,"
                          " fail_count, health) VALUES (?,?,?,?,?,?,?,?,0,NULL)",
                          (bid, str(b.get("name", bid))[:120], b["target"], agent_id, "idle", db.now(), int(simulated), info))
            out.append({"id": bid, "target": b["target"]})
    return out


def board_agent(board_id: str | None) -> str | None:
    with db.conn() as c:
        r = c.execute("SELECT agent_id FROM boards WHERE id=?", (board_id,)).fetchone()
    return r[0] if r else None


def heartbeat(agent_id: str, health: dict | None = None):
    """health: {board_id: {"probe": "ok"|..., "temp_c": .., "note": ..}} reported by the agent each poll."""
    health = health or {}
    if not isinstance(health, dict) or len(health) > MAX_BOARDS_PER_AGENT:
        raise AgentInputError(f"health must be an object of at most {MAX_BOARDS_PER_AGENT} boards")
    health = {str(bid)[:64]: _small_json(h if h is not None else {}, 1024, f"health of {str(bid)[:64]}")
              for bid, h in health.items()}
    with db.conn() as c:
        c.execute("UPDATE boards SET last_seen=? WHERE agent_id=?", (db.now(), agent_id))
        for bid, h in health.items():
            c.execute("UPDATE boards SET health=? WHERE id=? AND agent_id=?", (db.j(h), bid, agent_id))


# A run whose agent restarted (or lost the claim's answer) is handed out again this many times in all, then fails.
MAX_LEASES = 2


def _requeue_or_fail(c, run: dict, why: str) -> str:
    """A running run its agent no longer holds: queued again for any (or its pinned) board while leases remain,
    else failed with `why`. Conditional on the run still running on that board. Returns the new status or ''."""
    req = db.uj(run["request"], {}) if isinstance(run.get("request"), str) else dict(run.get("request") or {})
    lease = req.get("_lease") or {}
    now = db.now()
    if int(lease.get("n", 1)) < MAX_LEASES:
        req["_lease"] = {**lease, "lost": int(lease.get("lost", 0)) + 1}
        n = c.execute("UPDATE hil_runs SET status='queued', board_id=?, request=?, updated=?, started=NULL"
                      " WHERE id=? AND status='running' AND board_id=?",
                      (None if lease.get("any_board") else run["board_id"], db.j(req), now, run["id"],
                       run["board_id"])).rowcount
        status = "queued"
    else:
        n = c.execute("UPDATE hil_runs SET status='failed', result=?, updated=? WHERE id=? AND status='running'"
                      " AND board_id=?", (db.j({"ok": False, "error": why[:1000]}), now, run["id"],
                                          run["board_id"])).rowcount
        status = "failed"
    if n:
        c.execute("UPDATE boards SET status='idle' WHERE id=? AND status='busy'", (run["board_id"],))
    return status if n else ""


def release_orphans(agent_id: str, board_ids) -> list[str]:
    """An agent polls for work only when it is idle (it runs one run at a time): a run still 'running' on one of the
    boards it reports in that poll is one it no longer holds (the agent restarted mid-run, or the answer of the
    claim was lost). Such a run is re-leased (queued again) once, then failed; its board is freed at once instead of
    after the 30 min lease. Returns the run ids released."""
    ids = [str(b)[:64] for b in board_ids][:MAX_BOARDS_PER_AGENT]
    if not ids:
        return []
    out = []
    with db.conn() as c:
        q = ("SELECT r.id, r.board_id, r.request FROM hil_runs r JOIN boards b ON b.id = r.board_id WHERE"
             " r.status='running' AND b.agent_id=? AND r.board_id IN (" + ",".join("?" * len(ids)) + ")")
        for r in [db.row(x) for x in c.execute(q, (agent_id, *ids))]:
            if _requeue_or_fail(c, r, "the agent lost the run twice (it restarted mid-run?)"):
                out.append(r["id"])
    return out


OPEN = ("preparing", "queued", "running")


def open_runs(job_id: str | None = None, board_id: str | None = None) -> list[dict]:
    """Preparing, queued or running board runs of a project and/or on a board."""
    where, args = ["status IN ('preparing', 'queued', 'running')"], []
    if job_id:
        where.append("job_id=?"); args.append(job_id)
    if board_id:
        where.append("board_id=?"); args.append(board_id)
    with db.conn() as c:
        return [db.row(r) for r in c.execute("SELECT id, job_id, board_id, status, updated FROM hil_runs WHERE "
                                             + " AND ".join(where), args)]


def reset_board(board_id: str, force: bool = False):
    """Lab action after fixing a board: fail its open run, clear the failure count, put it back in service.
    A board in the middle of a live run (lease not expired) is only reset with force."""
    live = [r for r in open_runs(board_id=board_id) if r["status"] == "running" and db.now() - r["updated"] < RUN_LEASE_S]
    b = next((x for x in list_boards() if x["id"] == board_id), None)
    if live and not force and (b or {}).get("status") != "quarantined":
        raise ValueError(f"board {board_id} is running {live[0]['id']} right now; wait for it, or reset with force "
                         "to fail that run")
    with db.conn() as c:
        c.execute("UPDATE hil_runs SET status='failed', result=?, updated=? WHERE board_id=? AND status='running'",
                  (db.j({"ok": False, "error": "board reset by the lab"}), db.now(), board_id))
        c.execute("UPDATE boards SET status='idle', fail_count=0 WHERE id=?", (board_id,))


RUN_LEASE_S = 30 * 60
# a 'preparing' run waits for its build job (pipeline.run_boardprep): it fails when that job failed or was
# cancelled, when the job never appeared (the API died between writing the run and the job), or after
# PREP_TIMEOUT_S in any case (a job queue without workers for that long, a worker lost twice)
PREP_ORPHAN_S = 120
PREP_TIMEOUT_S = float(os.environ.get("SAI_PLATFORM_BOARD_PREP_TIMEOUT_S", 3 * 3600))


def reap_runs():
    """Runs claimed longer than the lease (agent died, board hung) fail and free their board; 'preparing' runs
    whose build is lost fail with the reason (see PREP_TIMEOUT_S)."""
    cutoff = db.now() - RUN_LEASE_S
    with db.conn() as c:
        stale = [db.row(r) for r in c.execute("SELECT id, board_id FROM hil_runs WHERE status='running' AND updated<?",
                                              (cutoff,))]
        for r in stale:
            n = c.execute("UPDATE hil_runs SET status='failed', result=?, updated=? WHERE id=? AND status='running'",
                          (db.j({"ok": False, "error": f"no result within {RUN_LEASE_S // 60} min (agent lost or board"
                                 " hung)"}), db.now(), r["id"])).rowcount
            if n:   # a board that hangs counts toward quarantine like a failed run
                c.execute("UPDATE boards SET fail_count=COALESCE(fail_count,0)+1, status=CASE WHEN"
                          " COALESCE(fail_count,0)+1>=? THEN 'quarantined' ELSE 'idle' END WHERE id=? AND status='busy'",
                          (QUARANTINE_AFTER, r["board_id"]))
    _reap_preparing()


def _reap_preparing():
    now = db.now()
    with db.conn() as c:
        runs = [db.row(r) for r in c.execute("SELECT id, created, request FROM hil_runs WHERE status='preparing'")]
        if not runs:
            return
        for r in runs:
            jid = db.uj(r["request"], {}).get("prep_job")
            j = db.row(c.execute("SELECT status, error FROM jobs WHERE id=?", (jid,)).fetchone()) if jid else None
            if j is None:
                why = "its build job was never queued" if now - r["created"] > PREP_ORPHAN_S else None
            elif j["status"] in ("failed", "cancelled"):
                why = f"its build job {jid} {j['status']}: {j['error'] or ''}".rstrip(": ")
            elif j["status"] == "succeeded":       # the job queues the run before it finishes: re-read below
                why = "its build job finished without queueing the run"
            else:
                why = None
            if why is None and now - r["created"] > PREP_TIMEOUT_S:
                why = f"not built within {PREP_TIMEOUT_S / 3600:g} h (no worker took the build job?)"
                if jid:                            # the build is no longer wanted
                    c.execute("UPDATE jobs SET cancel_requested=1 WHERE id=?", (jid,))
                    c.execute("UPDATE jobs SET status='cancelled', error='board run timed out while preparing'"
                              " WHERE id=? AND status='queued'", (jid,))
            if why:                                # conditional: a run queued meanwhile is left alone
                c.execute("UPDATE hil_runs SET status='failed', result=?, updated=? WHERE id=? AND status='preparing'",
                          (db.j({"ok": False, "error": why[:1000]}), now, r["id"]))


def new_run_id() -> str:
    return "hil_" + uuid.uuid4().hex[:10]


def mark_queued(rid: str, request: dict) -> bool:
    """A 'preparing' run's build is ready: the run (with the build in its request) is handed to agents from now on.
    False when it left 'preparing' meanwhile (reaped, failed)."""
    with db.conn() as c:
        return c.execute("UPDATE hil_runs SET status='queued', request=?, updated=? WHERE id=? AND status='preparing'",
                         (db.j(request), db.now(), rid)).rowcount == 1


def fail_preparing(rid: str, error: str) -> bool:
    with db.conn() as c:
        return c.execute("UPDATE hil_runs SET status='failed', result=?, updated=? WHERE id=? AND status='preparing'",
                         (db.j({"ok": False, "error": str(error)[:2000]}), db.now(), rid)).rowcount == 1


QUARANTINE_AFTER = 3


def list_boards() -> list[dict]:
    with db.conn() as c:
        rows = [db.row(r) for r in c.execute("SELECT b.*, a.partner AS partner FROM boards b LEFT JOIN agents a"
                                             " ON a.id = b.agent_id ORDER BY b.target, b.name")]
    t = db.now()
    for r in rows:
        r["info"] = db.uj(r["info"], {})
        r["health"] = db.uj(r.get("health"), {})
        r["online"] = t - (r["last_seen"] or 0) < STALE_S
        r["simulated"] = bool(r["simulated"])
        r["kind"] = "emulated" if r["info"].get("emulated") else "simulated" if r["simulated"] else "physical"
        if not r["online"]:
            r["status"] = "offline"
    return rows


def request_run(job_id: str, target: str, board_id: str | None, request: dict, org_id: str | None = None,
                status: str = "queued", rid: str | None = None) -> dict:
    """A new run: 'queued' (agents may claim it at once) or 'preparing' (its build is still being made; only
    mark_queued hands it to agents)."""
    if status not in ("queued", "preparing"):
        raise ValueError(f"a new run is queued or preparing, not {status}")
    rid = rid or new_run_id()
    with db.conn() as c:
        c.execute("INSERT INTO hil_runs (id, job_id, board_id, target, status, created, updated, request, result, org_id)"
                  " VALUES (?,?,?,?,?,?,?,?,?,?)",
                  (rid, job_id, board_id, target, status, db.now(), db.now(), db.j(request), None, org_id))
    return get_run(rid)


def get_run(rid: str) -> dict | None:
    with db.conn() as c:
        r = db.row(c.execute("SELECT * FROM hil_runs WHERE id=?", (rid,)).fetchone())
    if r:
        r["request"], r["result"] = db.uj(r["request"], {}), db.uj(r["result"])
    return r


RUNS_MAX = 200


def list_runs(job_id: str | None = None, limit: int = 50, org_id: str | None = None) -> list[dict]:
    where, args = [], []
    if job_id:
        where.append("job_id=?"); args.append(job_id)
    if org_id:
        where.append("org_id=?"); args.append(org_id)
    with db.conn() as c:                      # one query (was one get_run per row)
        q = "SELECT * FROM hil_runs" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY created DESC LIMIT ?"
        rows = [db.row(r) for r in c.execute(q, (*args, max(1, min(int(limit), RUNS_MAX))))]
    for r in rows:
        r["request"], r["result"] = db.uj(r["request"], {}), db.uj(r["result"])
    return rows


def board_kind(b: dict | None) -> str | None:
    """physical / emulated / simulated, from the `boards` row (set by the lab at registration), never from a
    result an agent posts."""
    if not b:
        return None
    info = db.uj(b["info"], {}) if isinstance(b.get("info"), str) else (b.get("info") or {})
    return "emulated" if info.get("emulated") else "simulated" if b.get("simulated") else "physical"


# request fields only the server needs: the expected outputs (an agent must not see the answer it is checked
# against) and server paths
SERVER_ONLY = ("expected_outputs", "build_dir", "model_path", "forecaster_dir", "vectors_dir", "prep_job", "_lease")


def run_files_dir(run: dict) -> Path:
    """Where a run's vectors and example firmware live: the job's directory, or (calibration runs, several programs
    per job) the run's own `vectors_dir` inside the job's directory."""
    jd = config.DATA_DIR / "jobs" / run["job_id"]
    vd = (run.get("request") or {}).get("vectors_dir")
    if vd:
        p = Path(vd).resolve()
        if p == jd.resolve() or jd.resolve() in p.parents:
            return p
        raise ValueError("vectors_dir outside the job directory")
    return jd


def evidence_of(kind: str | None, target: str, result: dict) -> str | None:
    """The evidence label of a run's counts, from the board kind of the `boards` row (never the agent's flags):
    measured (physical board at the reference clock), measured_off_clock (physical, another clock: never
    calibrates), emulated_instructions (QEMU counting retired instructions), emulated_icount (QEMU's instruction
    clock in a timer), None (simulated or unknown board: no evidence at all)."""
    cfg = result.get("config") or {}
    if kind == "physical":
        ref = sai_engine.TARGETS.get(target, {}).get("clock_hz")
        clock = cfg.get("clock")
        return "measured" if clock is None or str(clock) == str(ref) else "measured_off_clock"
    if kind == "emulated":
        return "emulated_instructions" if cfg.get("counts") == "instructions" else "emulated_icount"
    return None


def agent_view(run: dict | None) -> dict | None:
    """The run as an (untrusted, possibly partner-hosted) HTTP agent receives it."""
    if not run:
        return run
    out = dict(run)
    out["request"] = {k: v for k, v in (run.get("request") or {}).items() if k not in SERVER_ONLY}
    return out


def _agent_partner(c, agent_id: str) -> str | None:
    r = c.execute("SELECT partner FROM agents WHERE id=?", (agent_id,)).fetchone()
    return r[0] if r else None


def claim(agent_id: str) -> dict | None:
    """Give the agent the oldest queued run for an idle board it owns whose kind the run's plan allows. A
    'preparing' run (its build for the target is still being compiled) is never handed out.

    Boards are platform-wide (no org owner), so any org's run may go to the platform's own lab; a partner-hosted
    agent (agents.partner set) only gets runs that explicitly target one of its boards (board_id set), never an
    "any board" run of a customer. The UPDATE is conditional on the run still being queued: two agents polling at
    once cannot both take it (the loser tries its next candidate).

    Fair share across tenants: among the queued runs a board can take, the organisation with the fewest runs on
    boards right now goes first, then the oldest run; one tenant's backlog cannot starve the others."""
    reap_runs()
    with db.conn() as c:
        partner = _agent_partner(c, agent_id)
        boards = [db.row(b) for b in c.execute("SELECT * FROM boards WHERE agent_id=? AND status='idle'", (agent_id,))]
        fair = (" ORDER BY (SELECT COUNT(*) FROM hil_runs o WHERE o.status='running' AND o.org_id = hil_runs.org_id),"
                " created LIMIT 200")
        for b in boards:
            kind = board_kind(b)
            q = ("SELECT * FROM hil_runs WHERE status='queued' AND target=? AND board_id=?" + fair
                 if partner else
                 "SELECT * FROM hil_runs WHERE status='queued' AND target=? AND (board_id IS NULL OR"
                 " board_id=?)" + fair)
            for cand in c.execute(q, (b["target"], b["id"])).fetchall():
                creq = db.uj(cand["request"], {})
                allowed = creq.get("allowed_kinds")
                if allowed and kind not in allowed:
                    continue
                now = db.now()
                lease = creq.get("_lease") or {}
                creq["_lease"] = {"n": int(lease.get("n", 0)) + 1, "lost": int(lease.get("lost", 0)),
                                  "any_board": bool(lease["any_board"]) if "any_board" in lease
                                  else cand["board_id"] is None}
                cur = c.execute("UPDATE hil_runs SET status='running', board_id=?, updated=?, started=?, request=?"
                                " WHERE id=? AND status='queued'", (b["id"], now, now, db.j(creq), cand["id"]))
                if cur.rowcount != 1:            # taken by another agent meanwhile
                    continue
                bc = c.execute("UPDATE boards SET status='busy' WHERE id=? AND status='idle'", (b["id"],))
                if bc.rowcount != 1:             # the board left 'idle' meanwhile (reset, quarantine): give it back
                    c.execute("UPDATE hil_runs SET status='queued', board_id=?, updated=?, request=? WHERE id=?",
                              (cand["board_id"], now, cand["request"], cand["id"]))
                    break
                run = db.row(cand)
                run["board_id"], run["status"], run["updated"], run["started"] = b["id"], "running", now, now
                run["request"] = creq
                return run
    return None


RESULT_KEYS = {"ok": bool, "simulated": bool, "emulated": bool, "outputs": list, "cycles": int, "cycles_min": int,
               "frontend_cycles": int, "frontend_cycles_min": int, "frontend_cycles_max": int,
               "frontend_latency_ms": float, "frontend_ratio": float, "frontend_latency_ms_estimate": float,
               "frontend_ms_lower_bound": float,
               "cycles_max": int, "latency_ms": float, "stack_painted": int, "energy_uj": float, "active_power_mw": float,
               "sleep_power_uw": float, "board": str,
               "n_vectors": int, "firmware": str, "log": list, "error": str, "config": dict}


MAX_OUTPUT_VECTORS = 4096
MAX_OUTPUT_VALUES = 1 << 20          # all outputs of one result (int8 values)
MAX_COUNT = 1 << 53                  # cycles and the like: never negative, never beyond an exact float


def _clean_outputs(v) -> list | None:
    """[[int8, ...], ...] or None: anything else (nested deeper, not integers, out of int8 range, too many) is
    dropped, so the bit-exact check fails instead of the server."""
    if not isinstance(v, list) or len(v) > MAX_OUTPUT_VECTORS:
        return None
    out, total = [], 0
    for row in v:
        if not isinstance(row, list):
            return None
        total += len(row)
        if total > MAX_OUTPUT_VALUES:
            return None
        if not all(type(x) is int and -128 <= x <= 127 for x in row):
            return None
        out.append(row)
    return out


def _clean(result: dict) -> dict:
    """Keep known fields with the right types (agents are not trusted with free-form JSON): bounded sizes, finite
    non-negative counts (no inf/NaN, no integer too large for the database), int8 outputs, scrubbed text."""
    import math
    from .jobqueue import _scrub
    out = {}
    if not isinstance(result, dict):
        return out
    for k, typ in RESULT_KEYS.items():
        v = result.get(k)
        if v is None:
            continue
        try:
            if k == "outputs":
                o = _clean_outputs(v)
                if o is not None:
                    out[k] = o
            elif typ is list:
                if isinstance(v, list):
                    out[k] = [_scrub(str(x))[:300] for x in v[:50]]
            elif typ is dict:
                if isinstance(v, dict):
                    out[k] = {str(a)[:40]: str(b)[:80] for a, b in list(v.items())[:50]}
            elif typ is str:
                out[k] = _scrub(str(v))[:2000]
            elif typ is bool:
                if isinstance(v, bool):
                    out[k] = v
            elif typ is int:
                if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
                    continue
                if 0 <= v <= MAX_COUNT:
                    out[k] = int(v)
            elif typ is float:
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    continue
                f = float(v)
                if math.isfinite(f) and abs(f) <= 1e15:
                    out[k] = f
        except (TypeError, ValueError, OverflowError):
            continue
    return out


def complete(rid: str, result: dict, agent_id: str | None = None):
    """Record a run's result. With agent_id (an HTTP agent) the run must be running on one of its boards.
    outputs_match is always computed here, never taken from the agent."""
    run = get_run(rid)
    if not run:
        raise KeyError(rid)
    if agent_id is not None and (run["status"] != "running" or board_agent(run["board_id"]) != agent_id):
        raise PermissionError("this run is not running on one of your boards")
    if run["status"] not in ("queued", "running"):    # in-process labs: a late result after a cancel, reap or reset
        return run
    result = _clean(result)
    # what kind of board ran this comes from the lab's registration (boards row), never from the agent's result
    with db.conn() as c:
        kind = board_kind(db.row(c.execute("SELECT * FROM boards WHERE id=?", (run["board_id"],)).fetchone()))
    result["simulated"] = kind != "physical" and kind != "emulated"     # unknown board: never evidence
    result["emulated"] = kind == "emulated"
    result["board_kind"] = kind
    req = run["request"]
    expected = req.get("expected_outputs")
    got = result.get("outputs")
    if expected is not None:
        try:
            result["outputs_match"] = got is not None and bool(np.array_equal(np.array(expected), np.array(got, dtype=np.int64)))
        except (TypeError, ValueError):
            result["outputs_match"] = False
    status = "succeeded" if result.get("ok", True) and result.get("outputs_match", expected is None) else "failed"
    ended = db.now()
    with db.conn() as c:
        # conditional on the run still being where we read it: a replayed or concurrent duplicate result, or one
        # that arrives after a cancel / reap / re-lease, changes nothing (no double quarantine count, calibration
        # point or billed minutes)
        n = c.execute("UPDATE hil_runs SET status=?, result=?, updated=? WHERE id=? AND status=? AND"
                      " COALESCE(board_id, '')=?", (status, db.j(result), ended, rid, run["status"],
                                                   run["board_id"] or "")).rowcount
        if n != 1:
            if agent_id is not None:
                raise PermissionError("this run is not running on one of your boards")
            return get_run(rid)
        if status == "succeeded":
            c.execute("UPDATE boards SET status='idle', fail_count=0 WHERE id=?", (run["board_id"],))
        else:   # a board that fails QUARANTINE_AFTER runs in a row leaves service until the lab resets it
            c.execute("UPDATE boards SET fail_count=COALESCE(fail_count,0)+1, status=CASE WHEN COALESCE(fail_count,0)+1>=?"
                      " THEN 'quarantined' ELSE 'idle' END WHERE id=?", (QUARANTINE_AFTER, run["board_id"]))
        # calibration and `measured` only from physical boards at the reference clock SAI plans for
        ref_clock = sai_engine.TARGETS.get(run["target"], {}).get("clock_hz")
        clock = (result.get("config") or {}).get("clock")
        real = kind == "physical" and (clock is None or str(clock) == str(ref_clock))
        if status == "succeeded" and real and result.get("cycles") and req.get("macs"):
            c.execute("INSERT INTO calibration VALUES (?,?,?,?,?,?)",
                      (run["target"], req.get("objective"), int(req["macs"]), int(result["cycles"]), rid, db.now()))
        fe_est = req.get("frontend_estimate") or {}
        counts_instr = (result.get("config") or {}).get("counts") == "instructions"
        if status == "succeeded" and result.get("frontend_cycles") and fe_est.get("ops") and fe_est.get("kind") \
                and kind in ("physical", "emulated") and (real or counts_instr):
            # front-end time per counted operation: measured cycles (physical board at the reference clock) or
            # emulated instructions (a lower bound on cycles for a scalar core)
            c.execute("INSERT INTO frontend_calibration VALUES (?,?,?,?,?,?,?)",
                      (run["target"], fe_est["kind"], int(fe_est["ops"]), int(result["frontend_cycles"]),
                       "measured" if real else "emulated_instructions", rid, db.now()))
        if status == "succeeded" and real and result.get("cycles") and req.get("plan_digest"):
            c.execute("INSERT INTO measurements VALUES (?,?,?,?,?,?,?)",
                      (run["target"], req["plan_digest"], int(result["cycles"]), result.get("stack_painted"),
                       run["board_id"], rid, db.now()))
    if run["status"] == "running":          # usage meter: board time from the claim to this result (once per run)
        from . import metering
        metering.board_run_ended(run, kind, ended)
    return get_run(rid)


def cancel_run(rid: str, reason: str = "cancelled by the user") -> dict:
    """Cancel a board run at any point: a 'preparing' run cancels its build job; a 'running' one frees its board at
    once (the agent runs one run at a time and claims nothing before it is done) and its agent is told on its next
    heartbeat (`cancelled` in the poll answer), stops at its next step and its late result is refused.
    Board time up to the cancel is billed. A finished run is left as it is."""
    run = get_run(rid)
    if not run:
        raise KeyError(rid)
    if run["status"] not in OPEN:
        return run
    now = db.now()
    with db.conn() as c:
        n = c.execute("UPDATE hil_runs SET status='cancelled', result=?, updated=? WHERE id=? AND status=?",
                      (db.j({"ok": False, "error": reason[:300]}), now, rid, run["status"])).rowcount
        if not n:                       # it moved on meanwhile (result, reap): show where it is now
            return get_run(rid)
        if run["status"] == "running":
            c.execute("UPDATE boards SET status='idle' WHERE id=? AND status='busy'", (run["board_id"],))
        jid = (run.get("request") or {}).get("prep_job")
        if run["status"] == "preparing" and jid:
            c.execute("UPDATE jobs SET cancel_requested=1 WHERE id=?", (jid,))
            c.execute("UPDATE jobs SET status='cancelled', error='board run cancelled' WHERE id=? AND status='queued'",
                      (jid,))
    if run["status"] == "running":
        from . import metering
        with db.conn() as c:
            kind = board_kind(db.row(c.execute("SELECT * FROM boards WHERE id=?", (run["board_id"],)).fetchone()))
        metering.board_run_ended(run, kind, now)
    return get_run(rid)


def still_held(rid: str, agent_id: str) -> bool:
    """Whether the agent still holds this run (running on one of its boards): the heartbeat answer of an agent
    busy with it; False tells the agent to stop (cancelled, reaped, reset)."""
    run = get_run(str(rid)[:64])
    return bool(run and run["status"] == "running" and board_agent(run["board_id"]) == agent_id)


def measurements() -> dict:
    """`target:plan_digest` -> median cycles of real board runs of that exact program (never simulated ones)."""
    with db.conn() as c:
        rows = [db.row(r) for r in c.execute("SELECT * FROM measurements ORDER BY created")]
    out: dict[str, dict] = {}
    for r in rows:
        k = f"{r['target']}:{r['plan_digest']}"
        e = out.setdefault(k, {"samples": [], "board": r["board"], "stack": []})
        e["samples"].append(r["cycles"])
        if r["stack_painted"]:
            e["stack"].append(r["stack_painted"])
        e["board"] = r["board"]
    return {k: {"cycles": float(np.median(v["samples"])), "runs": len(v["samples"]), "board": v["board"],
                "stack_painted": max(v["stack"]) if v["stack"] else None} for k, v in out.items()}


def frontend_calibration() -> dict:
    """`target:kind` -> cycles per counted front-end operation (median over runs). Physical measurements win over
    emulated instruction counts (which are a lower bound on cycles)."""
    try:
        with db.conn() as c:
            rows = [db.row(r) for r in c.execute("SELECT * FROM frontend_calibration")]
    except db.OperationalError:               # no database yet (offline profiling): nothing calibrated
        return {}
    out = {}
    for key in {(r["target"], r["kind"]) for r in rows}:
        rs = [r for r in rows if (r["target"], r["kind"]) == key]
        real = [r for r in rs if r["evidence"] == "measured"]
        use = real or rs
        out[f"{key[0]}:{key[1]}"] = {"cycles_per_op": float(np.median([r["cycles"] / max(r["ops"], 1) for r in use])),
                                     "runs": len(use), "evidence": "measured" if real else "emulated_instructions"}
    return out


def calibration() -> dict:
    """Least-squares cycles = a * MACs + b per target:objective from real board runs (never simulated ones).

    Aggregated in the database (round 22: /api/boards read the whole table per request): one row per key with the
    centred sums of the fit (a = Sxy / Sxx, b = mean(y) - a mean(x); the same line as np.polyfit, numerically
    stable for large MAC counts). Rows without MACs or cycles are left out."""
    fl = "DOUBLE PRECISION" if db.postgres() else "REAL"        # never integer products (MACs^2 overflows)
    x, y = f"CAST(c.macs AS {fl})", f"CAST(c.cycles AS {fl})"
    with db.conn() as c:
        rows = c.execute(
            f"SELECT k.target, k.objective, k.n, k.mx, k.my, k.lo, k.hi, SUM(({x} - k.mx) * ({y} - k.my)),"
            f" SUM(({x} - k.mx) * ({x} - k.mx)) FROM calibration c JOIN (SELECT target, objective, COUNT(*) AS n,"
            f" AVG(CAST(macs AS {fl})) AS mx, AVG(CAST(cycles AS {fl})) AS my, MIN(macs) AS lo, MAX(macs) AS hi"
            " FROM calibration"
            " WHERE macs IS NOT NULL AND cycles IS NOT NULL GROUP BY target, objective) k"
            " ON k.target = c.target AND k.objective = c.objective"
            " WHERE c.macs IS NOT NULL AND c.cycles IS NOT NULL"
            " GROUP BY k.target, k.objective, k.n, k.mx, k.my, k.lo, k.hi").fetchall()
    out = {}
    for target, objective, n, mx, my, lo, hi, sxy, sxx in rows:
        mx, my, sxy, sxx = float(mx), float(my), float(sxy or 0), float(sxx or 0)
        if n >= 2 and hi > lo and sxx > 0:
            a = sxy / sxx
            b = my - a * mx
        else:
            a, b = my / max(mx, 1), 0.0
        out[f"{target}:{objective}"] = {"cycles_per_mac": float(max(a, 0.01)), "overhead": float(max(b, 0)),
                                        "samples": int(n)}
    return out


# ------------------------------------------------------------------------------------------------------------------
def _fe_ratio(res: dict, model_ms: float | None, port: str | None = None, target: str | None = None) -> dict:
    """Emulated counts are not time. Two labelled readings of them: the front end / model ratio (unit-free) times
    SAI's model estimate, and, where the port counts instructions (QEMU RV32: mcycle under -icount), a lower bound
    on the board: instructions / clock (a scalar in-order core retires at most one instruction per cycle)."""
    from . import hil
    fe, m = res.get("frontend_cycles"), res.get("cycles")
    if not fe or not m:
        return {}
    r = fe / m
    out = {"frontend_ratio": round(r, 4),
           "frontend_latency_ms_estimate": round(r * model_ms, 4) if model_ms else None}
    clock = sai_engine.TARGETS.get(target or "", {}).get("clock_hz")
    if port and hil.PORTS.get(port, {}).get("counts") == "instructions" and clock:
        out["frontend_ms_lower_bound"] = round(fe / clock * 1000, 3)
    return out


def frontend_app_dir(jobdir: Path, dst: Path) -> Path:
    """The package's example firmware as the front-end harness compiles it: main_example.c, sai_app.h and
    frontend/ (generated config + the sai_features sources)."""
    import shutil
    from . import features
    (dst / "frontend").mkdir(parents=True, exist_ok=True)
    for name in ("main_example.c", "sai_app.h"):
        shutil.copy(jobdir / name, dst / name)
    shutil.copy(jobdir / "sai_frontend_config.h", dst / "frontend" / "sai_frontend_config.h")
    for name in ("sai_features.c", "sai_features.h"):
        shutil.copy(features.SRC / name, dst / "frontend" / name)
    return dst


class EmulatedAgent(threading.Thread):
    """In-process lab of QEMU boards: the real HIL harness firmware, cross-compiled with SAI's target flags and
    linked with the job's SAI build, runs on an emulated Cortex-M7 (MPS2-AN500) and RV32IMAFC (virt). Outputs are
    checked bit-exactly server side; cycles are QEMU's instruction clock, flagged emulated (never calibration)."""

    AGENT = "emu-lab-01"
    BOARDS = [{"id": "QEMU-M7-01", "name": "QEMU MPS2-AN500 Cortex-M7 (emulated)", "target": "cortex-m7",
               "port": "qemu-mps2-an500", "probe": "qemu", "emulated": True},
              {"id": "QEMU-RV32-01", "name": "QEMU virt RV32IMAFC (emulated)", "target": "md6605",
               "port": "qemu-virt-rv32", "probe": "qemu", "emulated": True}]

    def __init__(self):
        super().__init__(daemon=True, name="emu-agent")
        self.stop = threading.Event()

    @classmethod
    def usable(cls) -> bool:
        from . import hil
        return all(hil.available(b["port"]) for b in cls.BOARDS)

    def run(self):
        register(self.AGENT, self.BOARDS, simulated=False)
        while not self.stop.is_set():
            heartbeat(self.AGENT, {b["id"]: {"probe": "ok", "kind": "qemu"} for b in self.BOARDS})
            run = None
            try:
                run = claim(self.AGENT)
                if run:
                    self.execute(run)
            except Exception as e:                        # keep the lab alive; the run is marked failed
                if run:
                    complete(run["id"], {"ok": False, "error": str(e)[-800:], "emulated": True})
            self.stop.wait(1.0)

    def execute(self, run):
        from . import blobstore, hil
        req = run["request"]
        blobstore.ensure_job(run["job_id"], finished=True)     # a build compiled by a worker on another machine
        port = next(b["port"] for b in self.BOARDS if b["id"] == run["board_id"])
        jobdir = run_files_dir(run)
        fwdir = config.DATA_DIR / "jobs" / run["job_id"] / "hil" / run["id"]
        if req.get("forecaster"):                # an exported on-device forecaster (no SAI model)
            try:
                fw = hil.build_forecaster(Path(req["forecaster_dir"]), port, fwdir)
                res = hil.run_emulated(fw["elf"], port)
            finally:
                import shutil
                shutil.rmtree(fwdir, ignore_errors=True)
            complete(run["id"], {
                "ok": True, "emulated": True, "outputs": res["outputs"], "cycles": res["cycles"],
                "cycles_min": res.get("cycles_min"), "cycles_max": res.get("cycles_max"), "latency_ms": None,
                "stack_painted": res["stack_painted"], "board": run["board_id"], "n_vectors": len(res["outputs"]),
                "config": {**(res.get("config") or {}),
                           **({"counts": hil.PORTS[port]["counts"]} if hil.PORTS[port].get("counts") else {})},
                "firmware": f"sai-fc-hil-harness 1 ({port}, text {fw['text']} B, bss {fw['bss']} B)",
                "log": [f"built {Path(fw['elf']).name}", f"qemu {port}: DONE {res['status']}",
                        "forecaster: the development series sample by sample; CYC = cycles per sample (mean min max)"]})
            return
        try:
            if req.get("frontend"):              # raw windows -> the package's front end -> model, timed apart
                fv = np.load(jobdir / "hil_fe_vectors.npz")
                app = frontend_app_dir(jobdir, fwdir / "app")
                fw = hil.build_frontend(Path(req["build_dir"]), app, port, fv["raw"], bool(fv["int16"]),
                                        bool(fv["stream"]), fwdir)
            else:
                vec = np.load(jobdir / "hil_vectors.npz")
                fw = hil.build(Path(req["build_dir"]), port, vec["x"], fwdir)
            res = hil.run_emulated(fw["elf"], port)
        finally:
            import shutil
            shutil.rmtree(fwdir, ignore_errors=True)              # firmware is rebuilt per run; keep no copies
        complete(run["id"], {
            "ok": True, "emulated": True, "outputs": res["outputs"], "cycles": res["cycles"],
            "cycles_min": res.get("cycles_min"), "cycles_max": res.get("cycles_max"), "latency_ms": None,
            "frontend_cycles": res.get("frontend_cycles"), "frontend_cycles_min": res.get("frontend_cycles_min"),
            "frontend_cycles_max": res.get("frontend_cycles_max"),
            # emulated counts are not time, but front end / model within one run is unit-free: scaled by SAI's
            # model latency estimate it gives the front end's time on this ISA (labelled an estimate)
            **(_fe_ratio(res, req.get("estimated_ms"), port, run["target"]) if req.get("frontend") else {}),
            "stack_painted": res["stack_painted"], "board": run["board_id"], "n_vectors": len(res["outputs"]),
            "config": {**(res.get("config") or {}),
                       **({"counts": hil.PORTS[port]["counts"]} if hil.PORTS[port].get("counts") else {})},
            "firmware": f"sai-{'fe-' if req.get('frontend') else ''}hil-harness 1 ({port}, text {fw['text']} B, "
                        f"bss {fw['bss']} B)",
            "log": [f"built {Path(fw['elf']).name}", f"qemu {port}: DONE {res['status']}",
                    "cycles: QEMU -icount instruction clock (emulated, not latency evidence)"]
            + (["front end + model on raw windows; CYCFE = front end, CYC = model"] if req.get("frontend") else [])})


class SimulatedAgent(threading.Thread):
    """In-process stand-in for a lab agent until real boards are connected. It runs the build's bit-exact host
    library on the run's vectors (so output checking is real), and reports cycles from the planning model with
    +-4% jitter, flagged simulated=True so they never enter calibration."""

    AGENT = "sim-lab-01"
    BOARDS = [{"id": "SIM-H753-01", "name": "NUCLEO-H753ZI (simulated)", "target": "cortex-m7", "serial": "sim1",
               "probe": "ST-LINK V3 (sim)"},
              {"id": "SIM-H753-02", "name": "NUCLEO-H753ZI #2 (simulated)", "target": "cortex-m7", "serial": "sim2",
               "probe": "ST-LINK V3 (sim)"},
              {"id": "SIM-MD6605-01", "name": "MD6605 EVB (simulated)", "target": "md6605", "serial": "sim3",
               "probe": "J-Link (sim)"}]

    def __init__(self):
        super().__init__(daemon=True, name="sim-agent")
        self.stop = threading.Event()

    def run(self):
        register(self.AGENT, self.BOARDS, simulated=True)
        while not self.stop.is_set():
            heartbeat(self.AGENT)
            run = None
            try:
                run = claim(self.AGENT)
                if run:
                    self.execute(run)
            except Exception as e:                       # keep the agent alive; the run is marked failed
                if run:
                    complete(run["id"], {"ok": False, "error": str(e), "simulated": True})
            self.stop.wait(1.0)

    def execute(self, run):
        from . import blobstore, exact_eval
        req = run["request"]
        blobstore.ensure_job(run["job_id"], finished=True)
        time.sleep(random.uniform(1.5, 3.0))             # flash + run time
        jobdir = run_files_dir(run)
        vec = np.load(jobdir / "hil_vectors.npz")
        outs = exact_eval.run_exact(Path(req["model_path"]), jobdir / "exact", vec["x"])
        est = req.get("estimated_cycles") or 0
        cycles = int(est * random.uniform(0.96, 1.04)) if est else None
        clock = sai_engine.TARGETS[run["target"]]["clock_hz"]
        complete(run["id"], {
            "ok": True, "simulated": True, "outputs": outs.tolist(), "cycles": cycles,
            "latency_ms": round(cycles / clock * 1000, 4) if cycles else None,
            "stack_painted": int((req.get("stack_bound") or 512) * random.uniform(0.6, 0.9)),
            "board": run["board_id"], "firmware": "sai-hil-harness 0.1 (sim)", "n_vectors": int(len(outs)),
            "log": ["flash: ok (sim)", f"vectors: {len(outs)}", "check: outputs compared server-side"]})
