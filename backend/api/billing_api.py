# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""SAI Platform API: usage meter and billing (docs/BILLING.md)."""

from __future__ import annotations

import re

from fastapi import Depends, HTTPException, Request, Response
from .. import auth, billing, commercial, db, metering
from ..web import _bad, app


class _QuotaWarnings:
    """Soft quota warnings (80 % of a metered allowance) raised while handling the request go back in a header the
    web app shows as a notice; API clients may log it. Plain ASGI (not BaseHTTPMiddleware), so the request body
    stream and the errors raised while reading it (e.g. the body limit's 413) pass through untouched."""

    def __init__(self, app_):
        self.app = app_

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        box: list = []
        token = commercial.WARNINGS.set(box)

        async def send_w(message):
            if message["type"] == "http.response.start" and box:
                text = "; ".join(dict.fromkeys(box)).encode("ascii", "replace")[:900]
                message = {**message, "headers": [*message.get("headers", []),
                                                  (b"x-sai-quota-warning", text)]}
            await send(message)
        try:
            await self.app(scope, receive, send_w)
        finally:
            commercial.WARNINGS.reset(token)


app.add_middleware(_QuotaWarnings)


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


def _quotas(tot: dict, tier: str) -> list[dict]:
    """commercial.quota_status from already-read totals (same rows; tests/test_round22_paging.py checks they agree).
    Cross-area follow-up: let quota_status take `totals=` and call it here."""
    out = []
    for key, a in commercial.ALLOWANCES.items():
        t = tot.get(a["meter"]) or {}
        use = (t.get("by_dim", {}).get(a["dim"], 0.0) if a["dim"] else t.get("value", 0.0)) * a["scale"]
        allow = commercial.PLANS[tier]["allowances"].get(key)
        pct = None if allow is None else (1.0 if allow <= 0 else use / allow)
        out.append({"key": key, "label": a["label"], "unit": a["unit"], "used": round(use, 4), "allowance": allow,
                    "pct": None if pct is None else round(pct, 4), "gate": a["gate"],
                    "state": "ok" if pct is None or pct < commercial.WARN_AT else "warn" if pct < 1.0 else "over"})
    return out


@app.get("/api/admin/usage")
def admin_usage(period: str | None = None, u: dict = Depends(auth.require("platform_admin"))):
    """Every organisation's metered usage and quota state in one period (platform admins). Four queries whatever
    the number of organisations (round 22: about six per organisation)."""
    p = _period(period)
    with db.conn() as c:
        orgs = [db.row(r) for r in c.execute("SELECT id, name, tier, branding FROM orgs ORDER BY created")]
        closed = {r[0] for r in c.execute("SELECT org_id FROM billing_periods WHERE period=?", (p,))}
    totals = metering.totals_many([o["id"] for o in orgs], p)
    rows = []
    for o in orgs:
        tier = "professional" if o["id"] == auth.PLATFORM_ORG else o.get("tier") or "free"
        t = totals[o["id"]]
        cid = ((db.uj(o["branding"], {}) or {}).get("billing") or {}).get("stripe_customer_id") or None
        rows.append({"id": o["id"], "name": o["name"], "tier": tier, "internal": o["id"] == auth.PLATFORM_ORG,
                     "totals": {m: round(v["value"], 4) for m, v in t.items()},
                     "board_minutes": {k: round(v, 3) for k, v in t["board_minutes"]["by_dim"].items()},
                     "quotas": _quotas(t, tier), "closed": o["id"] in closed, "stripe_customer_id": cid})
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
