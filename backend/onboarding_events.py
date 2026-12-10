# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Onboarding analytics and in-app tours (round 20): first-party, stored in the platform's own database.

Funnel events. One row per (user, event): the FIRST time that user reached the step, with a small detail (the board,
the kind of data, the sample id; never names, emails, file names or data). Almost every event is derived from an
action the API already sees:

  shown           GET /api/onboarding answered "show the guide" (banner or page), or the guide was opened
  started         the user's onboarding state was first saved (the guide page opened)
  board           a board was chosen (detail: board)
  data            data was chosen (detail: kind = sample / csv / recording / existing, sample, template)
  train_started   POST /api/onboarding/train started (or joined) the first model's training job
  train_finished  that job trained its model (after-job hook, or seen when its results are read): it succeeded,
                  or it stopped after training (no compiler on the server; detail: compiled false)
  train_failed    it ended (failed or cancelled) before its model was trained
  results_viewed  reported by the browser when the results step is shown (POST /api/onboarding/events: validated
                  against the caller's own finished job, rate limited)
  finished        the guide was completed (Finish)
  dismissed       the guide was dismissed

Retention: rows older than SAI_PLATFORM_ONBOARDING_EVENTS_DAYS (default 400) are deleted by the maintenance sweep
(backend/retention.py). Tour state (ui_tours) is a user preference, not analytics: it is kept.
"""

from __future__ import annotations

import csv
import io
import os
import statistics
import threading
import time
from datetime import datetime, timezone

from . import db

EVENTS = ("shown", "started", "board", "data", "train_started", "train_finished", "train_failed",
          "results_viewed", "finished", "dismissed")
FUNNEL = ("shown", "started", "board", "data", "train_started", "train_finished", "results_viewed", "finished")
FUNNEL_LABELS = {"shown": "Guide shown", "started": "Guide opened", "board": "Board chosen", "data": "Data chosen",
                 "train_started": "Training started", "train_finished": "First model trained",
                 "results_viewed": "Results viewed", "finished": "Guide finished"}
CLIENT_EVENTS = ("results_viewed",)            # the only events a browser may report
DATA_KINDS = ("sample", "csv", "recording", "existing")
DAY = 86400.0


def retention_days() -> float:
    try:
        return max(1.0, float(os.environ.get("SAI_PLATFORM_ONBOARDING_EVENTS_DAYS", "400")))
    except ValueError:
        return 400.0


# (user, event) pairs this process already recorded: GET /api/onboarding runs on every page load
_SEEN: dict[tuple[str, str], float] = {}
_SEEN_MAX = 20000
_lock = threading.Lock()


def record(user_id: str, org_id: str | None, event: str, detail: dict | None = None, ref: str | None = None,
           ts: float | None = None) -> bool:
    """Record the first time `user_id` reached `event`. Returns True when this call inserted the row."""
    if event not in EVENTS:
        raise ValueError(f"unknown onboarding event {event}")
    key = (user_id, event)
    with _lock:
        if key in _SEEN:
            return False
    with db.conn() as c:
        cur = c.execute("INSERT INTO onboarding_events (user_id, org_id, event, detail, ref, ts) VALUES (?,?,?,?,?,?)"
                        " ON CONFLICT (user_id, event) DO NOTHING",
                        (user_id, org_id, event, db.j(detail or {}), ref, ts or db.now()))
        inserted = (cur.rowcount or 0) > 0
    with _lock:
        if len(_SEEN) >= _SEEN_MAX:
            _SEEN.clear()
        _SEEN[key] = time.time()
    return inserted


def forget_cache():
    """Tests (and the retention sweep): forget which events this process has seen."""
    with _lock:
        _SEEN.clear()


def events_of(user_id: str) -> dict:
    with db.conn() as c:
        rows = c.execute("SELECT event, detail, ref, ts FROM onboarding_events WHERE user_id=?", (user_id,)).fetchall()
    return {r[0]: {"detail": db.uj(r[1], {}), "ref": r[2], "ts": r[3]} for r in rows}


def data_kind(dataset: dict, guide_started: float | None) -> str:
    """How the user got the data: a sample, an upload (CSV / NPZ / WAV), a live recording, or a dataset the
    organisation already had before the guide started."""
    if dataset.get("sample_id"):
        return "sample"
    if guide_started and (dataset.get("created") or 0) < guide_started:
        return "existing"
    src = str(dataset.get("source") or "")
    if src == "recordings":
        return "recording"
    if src in ("csv", "npz", "wav-zip") or src.startswith("upload"):
        return "csv"
    return "existing"


def job_ended(jid: str, kind: str, status: str | None):
    """After-job hook: a training job that is some user's first model ended."""
    if kind != "train" or status not in ("succeeded", "failed", "cancelled"):
        return
    with db.conn() as c:
        r = c.execute("SELECT org_id, stages FROM jobs WHERE id=?", (jid,)).fetchone()
        if not r or not r[0]:
            return
        rows = c.execute("SELECT user_id, state FROM onboarding WHERE org_id=?", (r[0],)).fetchall()
    for uid, st in rows:
        if (db.uj(st) or {}).get("job_id") == jid:
            job_outcome(uid, r[0], jid, status, db.uj(r[1]) or [])


def trained(status: str | None, stages: list | None) -> bool:
    """A model was trained: the job succeeded, or it stopped later than training (no compiler on this server, a
    compile that failed): the guide then shows the trained model with estimates."""
    if status == "succeeded":
        return True
    return any(s.get("key") == "train" and s.get("status") == "done" for s in stages or [])


def job_outcome(user_id: str, org_id: str | None, jid: str, status: str | None, stages: list | None = None):
    """train_finished when a first model was trained (detail: compiled or not), train_failed when the job ended
    before its model was trained."""
    if status not in ("succeeded", "failed", "cancelled"):
        return
    if trained(status, stages):
        record(user_id, org_id, "train_finished", {"status": status, "compiled": status == "succeeded"}, jid)
    else:
        record(user_id, org_id, "train_failed", {"status": status}, jid)


def purge(now: float | None = None) -> int:
    now = now or time.time()
    with db.conn() as c:
        cur = c.execute("DELETE FROM onboarding_events WHERE ts<?", (now - retention_days() * DAY,))
        n = cur.rowcount or 0
    if n:
        forget_cache()
    return n


# ---- the admin view ----------------------------------------------------------------------------------------------
def parse_day(s: str | None, end: bool = False) -> float | None:
    """YYYY-MM-DD (UTC) -> the start of that day, or the end of it for the upper bound."""
    if not s:
        return None
    try:
        d = datetime.strptime(s, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        raise ValueError("dates are YYYY-MM-DD") from None
    return d + DAY if end else d


def _users(org_id: str | None, since: float | None, until: float | None) -> dict[str, dict]:
    """user -> {org_id, events: {event: {ts, detail}}}, for users whose guide started in [since, until)."""
    q = "SELECT user_id, org_id, event, detail, ts FROM onboarding_events"
    args: tuple = ()
    if org_id:
        q += " WHERE org_id=?"
        args = (org_id,)
    out: dict[str, dict] = {}
    with db.conn() as c:
        for uid, oid, ev, detail, ts in c.execute(q, args):
            u = out.setdefault(uid, {"org_id": oid, "events": {}})
            u["events"][ev] = {"ts": ts, "detail": db.uj(detail, {})}
    for uid in list(out):
        start = min(e["ts"] for e in out[uid]["events"].values())
        out[uid]["start"] = start
        if (since is not None and start < since) or (until is not None and start >= until):
            del out[uid]
    return out


def _rate(n, d):
    return round(n / d, 4) if d else None


def _group(users: dict, key) -> list[dict]:
    groups: dict[str, list] = {}
    for u in users.values():
        k = key(u)
        if k:
            groups.setdefault(k, []).append(u)
    rows = []
    for k, us in sorted(groups.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        trained = sum("train_finished" in u["events"] for u in us)
        rows.append({"key": k, "users": len(us), "trained": trained, "trained_rate": _rate(trained, len(us)),
                     "failed": sum("train_failed" in u["events"] and "train_finished" not in u["events"] for u in us),
                     "finished": sum("finished" in u["events"] for u in us),
                     "median_minutes_to_model": _median_minutes(us)})
    return rows


def _median_minutes(users) -> float | None:
    xs = [(u["events"]["train_finished"]["ts"] - u["start"]) / 60.0 for u in users if "train_finished" in u["events"]]
    return round(statistics.median(xs), 1) if xs else None


def _data_key(u):
    d = (u["events"].get("data") or {}).get("detail") or {}
    if not d:
        return None
    return f"sample: {d['sample_id']}" if d.get("kind") == "sample" and d.get("sample_id") else d.get("kind")


def funnel(org_id: str | None = None, since: float | None = None, until: float | None = None) -> dict:
    """The funnel by step (users who reached each step, conversion from the first step and from the previous one,
    drop-off), median time from the guide's start to the first trained model, and breakdowns by board and data."""
    users = _users(org_id, since, until)
    top = None
    prev = None
    steps = []
    for ev in FUNNEL:
        n = sum(ev in u["events"] for u in users.values())
        if top is None:
            top = n
        steps.append({"event": ev, "label": FUNNEL_LABELS[ev], "users": n, "conversion": _rate(n, top),
                      "step_conversion": _rate(n, prev) if prev is not None else None,
                      "drop_off": (prev - n) if prev is not None else None})
        prev = n
    kinds = {k: 0 for k in DATA_KINDS}
    for u in users.values():
        k = ((u["events"].get("data") or {}).get("detail") or {}).get("kind")
        if k in kinds:
            kinds[k] += 1
    return {"users": len(users), "steps": steps,
            "failed": sum("train_failed" in u["events"] for u in users.values()),
            "dismissed": sum("dismissed" in u["events"] for u in users.values()),
            "median_minutes_to_model": _median_minutes(users.values()),
            "by_board": _group(users, lambda u: ((u["events"].get("board") or {}).get("detail") or {}).get("board")),
            "by_data": _group(users, _data_key), "data_kinds": kinds,
            "from": since, "to": until, "org_id": org_id, "retention_days": retention_days()}


def progress(org_id: str, people: list[dict]) -> list[dict]:
    """Per-user progress of one organisation (for its admins): the furthest step and when each was reached."""
    with db.conn() as c:
        rows = c.execute("SELECT user_id, event, detail, ts FROM onboarding_events WHERE org_id=?",
                         (org_id,)).fetchall()
        states = {r[0]: db.uj(r[1]) or {} for r in c.execute("SELECT user_id, state FROM onboarding WHERE org_id=?",
                                                               (org_id,))}
    ev: dict[str, dict] = {}
    for uid, e, detail, ts in rows:
        ev.setdefault(uid, {})[e] = {"ts": ts, "detail": db.uj(detail, {})}
    out = []
    for p in people:
        es = ev.get(p["id"], {})
        reached = [e for e in FUNNEL if e in es]
        st = states.get(p["id"]) or {}
        out.append({"id": p["id"], "name": p.get("name"), "email": p.get("email"), "role": p.get("role"),
                    "disabled": bool(p.get("disabled")),
                    "furthest": reached[-1] if reached else None,
                    "furthest_label": FUNNEL_LABELS[reached[-1]] if reached else "Not started",
                    "steps": {e: es[e]["ts"] for e in es},
                    "board": ((es.get("board") or {}).get("detail") or {}).get("board"),
                    "data_kind": ((es.get("data") or {}).get("detail") or {}).get("kind"),
                    "trained": "train_finished" in es, "failed": "train_failed" in es and "train_finished" not in es,
                    "finished": "finished" in es or bool(st.get("completed")),
                    "dismissed": "dismissed" in es or bool(st.get("dismissed")),
                    "last": max((x["ts"] for x in es.values()), default=None)})
    return out


def csv_export(f: dict) -> str:
    """The funnel and its breakdowns as one CSV (aggregates only: no user appears in it)."""
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["section", "key", "users", "conversion_from_start", "conversion_from_previous", "drop_off",
                "trained", "trained_rate", "finished", "median_minutes_to_first_model"])
    for s in f["steps"]:
        w.writerow(["funnel", s["event"], s["users"], s["conversion"], s["step_conversion"], s["drop_off"],
                    "", "", "", ""])
    w.writerow(["summary", "train_failed", f["failed"], "", "", "", "", "", "", ""])
    w.writerow(["summary", "dismissed", f["dismissed"], "", "", "", "", "", "", ""])
    w.writerow(["summary", "median_minutes_to_first_model", "", "", "", "", "", "", "", f["median_minutes_to_model"]])
    for sec, rows in (("board", f["by_board"]), ("data", f["by_data"])):
        for r in rows:
            w.writerow([sec, r["key"], r["users"], "", "", "", r["trained"], r["trained_rate"], r["finished"],
                        r["median_minutes_to_model"]])
    return buf.getvalue()


# ---- in-app tours ------------------------------------------------------------------------------------------------
TOURS = ("automl", "boards", "studio")
TOUR_STATUS = ("seen", "completed", "dismissed")


def tours(user_id: str) -> dict:
    with db.conn() as c:
        rows = {r[0]: {"status": r[1], "updated": r[2]}
                for r in c.execute("SELECT tour, status, updated FROM ui_tours WHERE user_id=?", (user_id,))}
    return {t: rows.get(t) or {"status": "new", "updated": None} for t in TOURS}


def set_tour(user_id: str, tour: str, status: str) -> dict:
    """Remember a tour as seen / completed / dismissed; "new" forgets it (Replay tour)."""
    if tour not in TOURS:
        raise ValueError(f"tour must be one of {', '.join(TOURS)}")
    if status != "new" and status not in TOUR_STATUS:
        raise ValueError(f"status must be one of new, {', '.join(TOUR_STATUS)}")
    with db.conn() as c:
        if status == "new":
            c.execute("DELETE FROM ui_tours WHERE user_id=? AND tour=?", (user_id, tour))
        else:
            c.execute("INSERT INTO ui_tours (user_id, tour, status, updated) VALUES (?,?,?,?)"
                      " ON CONFLICT (user_id, tour) DO UPDATE SET status=excluded.status, updated=excluded.updated",
                      (user_id, tour, status, db.now()))
    return tours(user_id)


def tour_stats(org_id: str | None = None) -> dict:
    """How many users saw, completed or dismissed each tour (scoped to an organisation through its users)."""
    q = "SELECT t.tour, t.status, COUNT(*) FROM ui_tours t"
    args: tuple = ()
    if org_id:
        q += " JOIN users u ON u.id = t.user_id WHERE u.org_id=?"
        args = (org_id,)
    q += " GROUP BY t.tour, t.status"
    out = {t: {s: 0 for s in TOUR_STATUS} for t in TOURS}
    with db.conn() as c:
        for tour, status, n in c.execute(q, args):
            if tour in out and status in out[tour]:
                out[tour][status] = int(n)
    return out
