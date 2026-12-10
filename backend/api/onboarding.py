# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform API: customer onboarding (round 19) - the guided first-run flow, sample projects and the
getting-started guide; round 20 - the onboarding funnel (events derived from these routes, the admin view and its
CSV export), in-app tour state and the user's email preference."""

from __future__ import annotations

from fastapi import Depends, HTTPException, Query
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel

from .. import auth, boards, data, mail, onboarding, pipeline, ratelimit, store
from .. import onboarding_events as obe
from ..web import _job, _one_start, _own, app
from .datasets import _ds, _tpl
from .projects import ProjectIn, project_create


def _state_out(u: dict) -> dict:
    st = onboarding.get_state(u["id"])
    has_projects = bool(store.projects(u["org_id"]))
    return {"state": st or {**onboarding.DEFAULT}, "started": st is not None,
            "show": onboarding.should_show(st, has_projects), "steps": list(onboarding.STEPS)}


@app.get("/api/onboarding")
def onboarding_get(u: dict = Depends(auth.current)):
    """The caller's first-run state, whether to show the flow, the board catalog and the sample projects."""
    out = _state_out(u)
    if out["show"]:
        obe.record(u["id"], u["org_id"], "shown")
    out["boards"] = onboarding.boards(boards.list_boards())
    out["samples"] = onboarding.samples({t["id"]: t for t in store.templates()})
    out["first_model"] = onboarding.FIRST_MODEL
    return out


class StateIn(BaseModel):
    step: str | None = None
    board: str | None = None
    template_id: str | None = None
    dataset_id: str | None = None
    job_id: str | None = None
    dismissed: bool | None = None
    completed: bool | None = None


@app.put("/api/onboarding")
def onboarding_put(body: StateIn, u: dict = Depends(auth.current)):
    """Save the caller's progress. Every reference is checked: a board from the catalog, a template the caller may
    use, a dataset and a job of the caller's organisation."""
    ch = body.model_dump(exclude_unset=True)
    ch = {k: v for k, v in ch.items() if v is not None or k in ("dataset_id", "job_id", "template_id")}
    d = None
    if ch.get("board") is not None and not onboarding.board_ok(ch["board"]):
        raise HTTPException(400, "pick a board from the catalog")
    if ch.get("template_id"):
        _tpl(ch["template_id"], u)
    if ch.get("dataset_id"):
        d = _ds(ch["dataset_id"], u)
        ch["template_id"] = d.get("template") or ch.get("template_id")
        ch["sample_id"] = d.get("sample_id")
    if ch.get("job_id"):
        j = _job(ch["job_id"], u)
        if j.get("kind") != "train":
            raise HTTPException(400, "the first model is a training job")
        ch["project_id"] = j.get("project_id")
    before = onboarding.get_state(u["id"])
    try:
        after = onboarding.save_state(u["id"], u["org_id"], ch)
    except onboarding.OnboardingError as e:
        raise HTTPException(400, str(e)) from None
    _funnel_events(u, before, after, ch, d)
    if ch.get("dismissed"):
        auth.audit(u, "onboarding_dismissed", u["id"])
    if ch.get("completed"):
        auth.audit(u, "onboarding_completed", u["id"])
    return _state_out(u)


def _funnel_events(u: dict, before: dict | None, after: dict, ch: dict, dataset: dict | None):
    """The funnel steps this save reached (each recorded once per user: the first time)."""
    uid, oid = u["id"], u["org_id"]
    if before is None:
        obe.record(uid, oid, "shown")
        obe.record(uid, oid, "started")
    if ch.get("board"):
        obe.record(uid, oid, "board", {"board": ch["board"]})
    if dataset is not None:
        kind = obe.data_kind(dataset, (before or after).get("created"))
        obe.record(uid, oid, "data", {"kind": kind, "template": dataset.get("template"),
                                      "sample_id": dataset.get("sample_id") if kind == "sample" else None})
    if ch.get("dismissed"):
        obe.record(uid, oid, "dismissed", {"step": after.get("step")})
    if ch.get("completed"):
        obe.record(uid, oid, "finished")


@app.post("/api/onboarding/reset")
def onboarding_reset(u: dict = Depends(auth.current)):
    """Start the guide again (from 'Getting started' after dismissing it)."""
    before = onboarding.get_state(u["id"])
    after = onboarding.save_state(u["id"], u["org_id"], dict(onboarding.DEFAULT))
    _funnel_events(u, before, after, {}, None)
    return _state_out(u)


@app.get("/api/samples")
def samples_list(u: dict = Depends(auth.current)):
    return onboarding.samples({t["id"]: t for t in store.templates()})


class SampleIn(BaseModel):
    train: bool = True              # also start the first project (small defaults); False: the dataset only
    board: str | None = None        # the board to train for (default: the caller's onboarding board)


def _sample_dataset(sid: str, u: dict) -> tuple[dict, bool]:
    """The organisation's dataset of this sample, made once: a second click (or a second tab) waits for the first
    and reuses its dataset."""
    s = onboarding.sample(sid)
    t = _tpl(s["template_id"], u)
    if not t.get("synth"):
        raise HTTPException(400, "this sample has no synthetic data generator")
    from .. import db
    with db.exclusive(f"sample-{u['org_id']}"):
        d = onboarding.find_sample_dataset(sid, u["org_id"])
        if d:
            return d, True
        try:
            meta = data.from_synthetic(t, onboarding.SAMPLE_WINDOWS_PER_CLASS)
        except data.DataError as e:
            raise HTTPException(400, str(e)) from None
        meta["name"] = f"Sample (synthetic demo data) - {s['title']}"
        meta["sample_id"] = sid
        store.add_dataset(meta, u["org_id"])
    auth.audit(u, "sample_dataset_created", meta["id"], {"sample": sid})
    return meta, False


def _first_project(u: dict, template: dict, dataset: dict, board: str | None, name: str) -> tuple[dict, bool]:
    """Start a first project on this dataset, or return the one already queued or running for it (double clicks,
    a second tab): the check and the new job as one step (_one_start)."""
    with _one_start():
        active = pipeline.active_jobs("train", lambda p: p.get("dataset_id") == dataset["id"], u["org_id"])
        if active:
            j = _job(active[0]["id"], u)
            p = store.project(j["project_id"]) if j.get("project_id") else None
            return {"project": p, "job": {"id": j["id"], "status": j["status"]}}, True
        body = ProjectIn(**onboarding.project_body(template, dataset["id"], board, name))
        return project_create(body, u), False


@app.post("/api/samples/{sid}")
def sample_create(sid: str, body: SampleIn | None = None, u: dict = Depends(auth.current)):
    """One click: the sample's synthetic dataset and, unless train is false, a pre-filled first project on it."""
    b = body or SampleIn()
    try:
        s = onboarding.sample(sid)
    except onboarding.OnboardingError as e:
        raise HTTPException(404, str(e)) from None
    if b.board is not None and not onboarding.board_ok(b.board):
        raise HTTPException(400, "pick a board from the catalog")
    d, reused = _sample_dataset(sid, u)
    out = {"sample": s, "dataset": {k: d.get(k) for k in ("id", "name", "template", "n", "shape", "labels",
                                                         "synthetic", "licence", "sample_id")},
           "reused_dataset": reused, "project": None, "job": None, "reused_job": False}
    if b.train:
        st = onboarding.get_state(u["id"]) or {}
        board = b.board or st.get("board")
        t = _tpl(s["template_id"], u)
        res, out["reused_job"] = _first_project(u, t, d, board, f"Sample: {s['title']} (synthetic)")
        out["project"], out["job"] = res["project"], {"id": res["job"]["id"], "status": res["job"]["status"]}
    return out


class TrainIn(BaseModel):
    name: str | None = None


@app.post("/api/onboarding/train")
def onboarding_train(body: TrainIn | None = None, u: dict = Depends(auth.current)):
    """Step 3: train the first model on the caller's chosen board and data with the small defaults. Returns the
    running job when one is already training this data (idempotent)."""
    st = onboarding.get_state(u["id"])
    if not st or not st.get("board"):
        raise HTTPException(400, "pick a board first (step 1)")
    if not st.get("dataset_id"):
        raise HTTPException(400, "choose or make a dataset first (step 2)")
    d = _ds(st["dataset_id"], u)
    t = _tpl(d.get("template") or st.get("template_id"), u)
    if d.get("kind") == "series":
        raise HTTPException(400, "a forecasting dataset trains in AutoML, not as a first model")
    name = (body.name if body and body.name else None) or f"First model: {t['name']}"
    res, reused = _first_project(u, t, d, st["board"], name)
    onboarding.save_state(u["id"], u["org_id"], {"job_id": res["job"]["id"], "project_id": (res["project"] or {}).get("id"),
                                                 "step": "train"})
    if not reused:
        auth.audit(u, "onboarding_train", res["job"]["id"], {"board": st["board"], "dataset": d["id"]})
    obe.record(u["id"], u["org_id"], "train_started", {"board": st["board"], "template": t["id"],
                                                       "sample_id": d.get("sample_id")}, res["job"]["id"])
    return {"project": res["project"], "job": {"id": res["job"]["id"], "status": res["job"]["status"]},
            "reused_job": reused}


@app.get("/api/onboarding/results")
def onboarding_results(job_id: str | None = None, board: str | None = None, u: dict = Depends(auth.current)):
    """Step 4: accuracy, and RAM / flash / latency of the model on the board against the board's budget."""
    st = onboarding.get_state(u["id"]) or {}
    jid = job_id or st.get("job_id")
    if not jid:
        raise HTTPException(404, "no first model yet")
    j = _job(jid, u, metrics_after=0)
    if j.get("kind") != "train":
        raise HTTPException(400, "results are for a training job")
    p = j.get("params") or {}
    t = _tpl(p.get("template_id"), None)
    d = store.dataset(p.get("dataset_id")) if p.get("dataset_id") else None
    if d:
        _own(u, d.get("org_id"), "dataset")
    target = board or st.get("board") or (p.get("targets") or [None])[0]
    if jid == st.get("job_id"):                  # the first model's outcome, if the after-job hook did not see it
        obe.job_outcome(u["id"], u["org_id"], jid, j.get("status"), j.get("stages"))
    try:
        return onboarding.results(j, t, d, target)
    except onboarding.OnboardingError as e:
        raise HTTPException(400, str(e)) from None


@app.get("/docs/getting-started", response_class=HTMLResponse, include_in_schema=False)
def getting_started():
    """The getting-started guide (docs/GETTING_STARTED.md) as a page; the app's help links point at its sections."""
    return HTMLResponse(onboarding.guide_html())


# ---- round 20: funnel events the browser reports, tours, email preference, the admin view ------------------------
class EventIn(BaseModel):
    event: str


@app.post("/api/onboarding/events", dependencies=[Depends(ratelimit.per_user("client_event"))])
def onboarding_event(body: EventIn, u: dict = Depends(auth.current)):
    """The one funnel step only the browser sees: the results of the caller's own first model were shown. Accepted
    only when the caller's guide has a first model that has finished; recorded once."""
    if body.event not in obe.CLIENT_EVENTS:
        raise HTTPException(400, f"event must be one of {', '.join(obe.CLIENT_EVENTS)}")
    st = onboarding.get_state(u["id"]) or {}
    if not st.get("job_id"):
        raise HTTPException(409, "no first model yet")
    j = _job(st["job_id"], u)
    if j.get("status") not in ("succeeded", "failed"):
        raise HTTPException(409, "the first model has not finished")
    obe.job_outcome(u["id"], u["org_id"], j["id"], j.get("status"), j.get("stages"))
    return {"recorded": obe.record(u["id"], u["org_id"], body.event, {"status": j.get("status")}, j["id"])}


@app.get("/api/tours")
def tours_get(u: dict = Depends(auth.current)):
    """The caller's in-app tours: new (never shown), seen, completed or dismissed."""
    return {"tours": obe.tours(u["id"])}


class TourIn(BaseModel):
    tour: str
    status: str                     # seen | completed | dismissed | new (forget it: the tour starts again)


@app.put("/api/tours", dependencies=[Depends(ratelimit.per_user("client_event"))])
def tours_put(body: TourIn, u: dict = Depends(auth.current)):
    try:
        return {"tours": obe.set_tour(u["id"], body.tour, body.status)}
    except ValueError as e:
        raise HTTPException(400, str(e)) from None


class NotifyIn(BaseModel):
    mail_opt_out: bool


@app.get("/api/me/notifications")
def notifications_get(u: dict = Depends(auth.current)):
    return {"mail_opt_out": mail.opted_out(u["id"]), "mail_enabled": mail.enabled()}


@app.put("/api/me/notifications")
def notifications_put(body: NotifyIn, u: dict = Depends(auth.current)):
    """Opt out of (or back into) the platform's emails. Mails already queued for the caller are skipped too."""
    mail.set_opt_out(u["id"], body.mail_opt_out)
    auth.audit(u, "mail_opt_out" if body.mail_opt_out else "mail_opt_in", u["id"])
    return {"mail_opt_out": body.mail_opt_out, "mail_enabled": mail.enabled()}


def _scope_org(u: dict, org_id: str | None) -> str | None:
    """Platform admins: any organisation, or all (None). Organisation admins: their own, whatever they ask for."""
    if not auth.has(u, "platform_admin"):
        return u["org_id"]
    if org_id and org_id != "*":
        if not auth.org(org_id):
            raise HTTPException(404, "unknown organisation")
        return org_id
    return None


def _range(frm: str | None, to: str | None) -> tuple[float | None, float | None]:
    try:
        return obe.parse_day(frm), obe.parse_day(to, end=True)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None


@app.get("/api/admin/onboarding")
def admin_onboarding(frm: str | None = Query(None, alias="from"), to: str | None = None,
                     org_id: str | None = None,
                     u: dict = Depends(auth.require("org_admin"))):
    """The onboarding funnel (users whose guide started between `frm` and `to`, UTC days, both included): steps with
    conversion and drop-off, the median time to a first trained model, by board and by data; tour use. Organisation
    admins see their own organisation, with each user's progress; platform admins every organisation or one."""
    oid = _scope_org(u, org_id)
    since, until = _range(frm, to)
    out = obe.funnel(oid, since, until)
    out["tours"] = obe.tour_stats(oid)
    out["users_progress"] = obe.progress(oid, auth.users(oid)) if oid else None
    out["mail"] = {**mail.public_settings(), "outbox": mail.outbox_stats(oid)}
    if not auth.has(u, "platform_admin"):
        out["mail"].pop("host", None)
    return out


@app.get("/api/admin/onboarding/export", dependencies=[Depends(ratelimit.per_user("export"))])
def admin_onboarding_export(frm: str | None = Query(None, alias="from"), to: str | None = None,
                            org_id: str | None = None,
                            u: dict = Depends(auth.require("org_admin"))):
    """The funnel and its breakdowns as CSV (aggregates; no user is named)."""
    oid = _scope_org(u, org_id)
    since, until = _range(frm, to)
    body = obe.csv_export(obe.funnel(oid, since, until))
    auth.audit(u, "onboarding_export", oid or "*", {"from": frm, "to": to})
    return Response(body, media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": 'attachment; filename="onboarding-funnel.csv"'})
