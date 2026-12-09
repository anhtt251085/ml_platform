# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform API: usage meter and billing (docs/BILLING.md)."""

from __future__ import annotations

import re

from fastapi import Depends, HTTPException, Request, Response
from .. import auth, billing, commercial, db, metering
from ..web import _bad, app


@app.middleware("http")
async def _quota_warnings(request: Request, call_next):
    """Soft quota warnings (80 % of a metered allowance) raised while handling the request go back in a header the
    web app shows as a notice; API clients may log it."""
    box: list = []
    token = commercial.WARNINGS.set(box)
    try:
        resp = await call_next(request)
    finally:
        commercial.WARNINGS.reset(token)
    if box:
        text = "; ".join(dict.fromkeys(box))
        resp.headers["X-SAI-Quota-Warning"] = text.encode("ascii", "replace").decode()[:900]
    return resp


def _period(period: str | None) -> str:
    try:
        return metering.check_period(period) if period else metering.current_period()
    except ValueError as e:
        _bad(e)


def _org_for(u: dict, org_id: str | None) -> dict:
    oid = org_id if org_id and auth.has(u, "platform_admin") else u["org_id"]
    o = auth.org(oid)
    if not o or (org_id and not auth.can_see(u, oid)):
        raise HTTPException(404, "unknown organisation")
    return o


@app.get("/api/org/usage")
def org_usage(period: str | None = None, org_id: str | None = None, u: dict = Depends(auth.require("org_admin"))):
    """Metered usage of the caller's organisation (platform admins: any organisation) in one billing period."""
    p = _period(period)
    o = _org_for(u, org_id)
    start, end = metering.bounds(p)
    tier = "professional" if o["id"] == auth.PLATFORM_ORG else o.get("tier") or "free"
    st = billing.closed(o["id"], p)
    return {"org": {"id": o["id"], "name": o["name"], "tier": tier}, "period": p, "start": start, "end": end,
            "current": p == metering.current_period(), "closed": bool(st), "closed_at": (st or {}).get("closed_at"),
            "meters": metering.METERS, "totals": metering.totals(o["id"], p),
            "daily": metering.daily_series(o["id"], p), "projects": metering.by_project(o["id"], p),
            "quotas": commercial.quota_status(o["id"], tier, p), "warn_at": commercial.WARN_AT,
            "exempt": o["id"] == auth.PLATFORM_ORG}


@app.get("/api/org/usage/statement")
def org_statement(period: str | None = None, format: str = "json", org_id: str | None = None,
                  u: dict = Depends(auth.require("org_admin"))):
    """The monthly statement (frozen once the period is closed) as JSON or CSV."""
    p = _period(period)
    o = _org_for(u, org_id)
    st = billing.get_statement(o["id"], p)
    if format == "csv":
        return Response(billing.statement_csv([st]), media_type="text/csv", headers={
            "Content-Disposition": f'attachment; filename="statement_{re.sub(r"[^A-Za-z0-9_-]", "", o["id"])}_{p}.csv"'})
    return st


@app.get("/api/admin/usage")
def admin_usage(period: str | None = None, u: dict = Depends(auth.require("platform_admin"))):
    """Every organisation's metered usage and quota state in one period (platform admins)."""
    p = _period(period)
    rows = []
    for o in auth.orgs():
        tier = "professional" if o["id"] == auth.PLATFORM_ORG else o.get("tier") or "free"
        t = metering.totals(o["id"], p)
        rows.append({"id": o["id"], "name": o["name"], "tier": tier, "internal": o["id"] == auth.PLATFORM_ORG,
                     "totals": {m: round(v["value"], 4) for m, v in t.items()},
                     "board_minutes": {k: round(v, 3) for k, v in t["board_minutes"]["by_dim"].items()},
                     "quotas": commercial.quota_status(o["id"], tier, p), "closed": bool(billing.closed(o["id"], p)),
                     "stripe_customer_id": billing.customer_id(o["id"])})
    return {"period": p, "current": metering.current_period(), "meters": metering.METERS, "orgs": rows,
            "storage_last": db.get_setting("metering_storage_last")}


@app.post("/api/admin/billing/close")
def admin_close(body: dict, u: dict = Depends(auth.require("platform_admin"))):
    p = _period(body.get("period"))
    try:
        sts = billing.close_period(p, by=u["id"])
    except billing.PeriodOpen as e:
        raise HTTPException(409, str(e)) from None
    auth.audit(u, "billing_period_closed", p, {"orgs": len(sts)})
    return {"period": p, "statements": sts}


@app.get("/api/admin/billing/export")
def admin_export(period: str | None = None, format: str = "json", unmapped: str = "skip",
                 u: dict = Depends(auth.require("platform_admin"))):
    """Stripe-shaped meter events of a period (a file to send; the platform never calls Stripe)."""
    p = _period(period)
    ex = billing.meter_events(p, unmapped="org_id" if unmapped == "org_id" else "skip")
    auth.audit(u, "billing_exported", p, {"events": len(ex["events"]), "closed": ex["closed"]})
    if format == "csv":
        return Response(billing.meter_events_csv(ex), media_type="text/csv",
                        headers={"Content-Disposition": f'attachment; filename="stripe_meter_events_{p}.csv"'})
    return ex


@app.post("/api/admin/orgs/{oid}/billing")
def admin_org_billing(oid: str, body: dict, u: dict = Depends(auth.require("platform_admin"))):
    """The organisation's Stripe customer id (used by the meter-event export)."""
    if not auth.org(oid):
        raise HTTPException(404, "unknown organisation")
    cid = str(body.get("stripe_customer_id") or "").strip()
    if cid and not re.fullmatch(r"[A-Za-z0-9_\-]{1,100}", cid):
        raise HTTPException(400, "stripe_customer_id: letters, digits, _ and - (e.g. cus_ABC123)")
    s = commercial.settings(oid)
    s["billing"] = {**(s.get("billing") or {}), "stripe_customer_id": cid or None}
    commercial.save_settings(oid, s)
    auth.audit(u, "billing_customer_set", oid, {"stripe_customer_id": cid or None})
    return s["billing"]


@app.post("/api/admin/metering/storage-snapshot")
def admin_storage_snapshot(u: dict = Depends(auth.require("platform_admin"))):
    """Take today's storage snapshot now (normally the workers do it once per UTC day); idempotent per day."""
    return metering.storage_snapshot()
