# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Billing from the usage meter (docs/BILLING.md): the monthly statement per organisation, closing a period (frozen,
idempotent) and the export of usage in the shape of Stripe Billing meter events. Nothing here calls Stripe or any
payment service: the platform writes files an operator (or the finance team's own job) sends.

Prices are set by SAI sales, not by the software: statements carry quantities, the plan's included allowance and the
overage; unit prices and amounts are filled only when the exporter is given a price list (tools/billing_export.py
--prices)."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import time

from . import auth, commercial, db, metering

CLOSE_GRACE_S = float(os.environ.get("SAI_PLATFORM_BILLING_CLOSE_GRACE_S", "3600"))
# Stripe meters: the payload key that names the customer (the meter's customer_mapping.event_payload_key)
CUSTOMER_KEY = os.environ.get("SAI_PLATFORM_STRIPE_CUSTOMER_KEY", "stripe_customer_id")
# exported series: event_name -> (meter, dim or None, scale). Stripe meter event values are whole numbers: CPU and
# compile time in seconds, board time in minutes, storage in MB-days (GB-days x 1000)
EVENT_NAMES = {
    "sai_cpu_seconds": ("job_cpu_seconds", None, 1),
    "sai_compiles": ("sai_compiles", None, 1),
    "sai_compile_seconds": ("sai_compile_seconds", None, 1),
    "sai_board_minutes_physical": ("board_minutes", "physical", 1),
    "sai_board_minutes_emulated": ("board_minutes", "emulated", 1),
    "sai_storage_mb_days": ("storage_gb_days", None, 1000),
}
_override = os.environ.get("SAI_PLATFORM_STRIPE_EVENT_NAMES", "").strip()   # {"sai_cpu_seconds": "cpu_s", ...}
EVENT_RENAME = json.loads(_override) if _override else {}


class PeriodOpen(ValueError):
    """The period has not ended (plus the grace period) yet."""


def _iso(ts: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


def customer_id(org_id: str, customer_map: dict | None = None) -> str | None:
    """Stripe customer of an organisation: the exporter's map first, then the org's billing settings
    (POST /api/admin/orgs/{id}/billing)."""
    if customer_map and customer_map.get(org_id):
        return str(customer_map[org_id])
    return (commercial.settings(org_id).get("billing") or {}).get("stripe_customer_id") or None


def billable_orgs() -> list[dict]:
    """Customer organisations (the SAI organisation's own use is internal: metered, never billed)."""
    return [o for o in auth.orgs() if o["id"] != auth.PLATFORM_ORG]


# ---- statements ----------------------------------------------------------------------------------------------------
def statement(org_id: str, period: str, prices: dict | None = None, now: float | None = None) -> dict:
    """The invoice-ready statement of one organisation and period, computed from the meter now (see closed())."""
    period = metering.check_period(period)
    o = auth.org(org_id) or {"id": org_id, "name": org_id, "tier": "free"}
    tier = o.get("tier") or "free"
    plan = commercial.PLANS.get(tier, commercial.PLANS["free"])
    tot = metering.totals(org_id, period)
    start, end = metering.bounds(period)
    lines = []
    for key, a in commercial.ALLOWANCES.items():
        t = tot.get(a["meter"]) or {}
        raw = t.get("by_dim", {}).get(a["dim"], 0.0) if a["dim"] else t.get("value", 0.0)
        qty = round(raw * a["scale"], 6)
        inc = plan["allowances"].get(key)
        over = 0.0 if inc is None else round(max(0.0, qty - inc), 6)
        price = (prices or {}).get(key)
        breakdown = {} if a["dim"] else {k or "-": round(v * a["scale"], 6) for k, v in t.get("by_dim", {}).items()}
        lines.append({"item": key, "description": a["label"], "unit": a["unit"], "quantity": qty,
                      "included": inc, "overage": over, "unit_price": price,
                      "amount": None if price is None else round(over * float(price), 2), "breakdown": breakdown})
    sec = tot.get("sai_compile_seconds", {}).get("value", 0.0)
    amounts = [ln["amount"] for ln in lines if ln["amount"] is not None]
    with db.conn() as c:
        n, late = c.execute("SELECT COUNT(*), SUM(CASE WHEN detail LIKE '%\"late\": true%' THEN 1 ELSE 0 END)"
                            " FROM usage_events WHERE org_id=? AND period=?", (org_id, period)).fetchone()
    return {"org_id": org_id, "org_name": o.get("name"), "tier": tier, "plan": plan["label"], "period": period,
            "period_start": _iso(start), "period_end": _iso(end), "generated": _iso(now or time.time()),
            "currency": (prices or {}).get("currency"), "lines": lines,
            "info": {"sai_compile_seconds": round(sec, 3), "events": n or 0, "late_events": late or 0},
            "total_amount": round(sum(amounts), 2) if amounts else None,
            "closed": False, "closed_at": None}


def closed(org_id: str, period: str) -> dict | None:
    with db.conn() as c:
        r = c.execute("SELECT statement, closed, closed_by FROM billing_periods WHERE org_id=? AND period=?",
                      (org_id, period)).fetchone()
    if not r:
        return None
    st = db.uj(r[0], {})
    st.update(closed=True, closed_at=_iso(r[1]), closed_by=r[2])
    return st


def get_statement(org_id: str, period: str, prices: dict | None = None) -> dict:
    """The frozen statement of a closed period, else the live one (marked closed: false)."""
    st = closed(org_id, period)
    if st and prices:                  # prices are applied at export time, never stored
        for ln in st["lines"]:
            p = prices.get(ln["item"])
            ln["unit_price"], ln["amount"] = p, None if p is None else round(ln["overage"] * float(p), 2)
        amounts = [ln["amount"] for ln in st["lines"] if ln["amount"] is not None]
        st["total_amount"], st["currency"] = (round(sum(amounts), 2) if amounts else None), prices.get("currency")
    return st or statement(org_id, period, prices)


def close_period(period: str, by: str | None = None, now: float | None = None, org_ids: list[str] | None = None,
                 grace_s: float | None = None) -> list[dict]:
    """Freeze the statements of a finished period for every customer organisation (or org_ids). Idempotent: closing
    again returns the statements stored the first time, on any machine (INSERT ... ON CONFLICT DO NOTHING on
    (org_id, period)). Usage recorded afterwards for that period is booked into the next open period."""
    period = metering.check_period(period)
    now = time.time() if now is None else now
    grace = CLOSE_GRACE_S if grace_s is None else grace_s
    end = metering.bounds(period)[1]
    if now < end + grace:
        raise PeriodOpen(f"{period} can be closed from {_iso(end + grace)} (period end + {grace:g} s grace for usage "
                         "still being recorded)")
    out = []
    for oid in org_ids or [o["id"] for o in billable_orgs()]:
        if not closed(oid, period):
            st = statement(oid, period, now=now)
            with db.conn() as c:
                c.execute("INSERT INTO billing_periods (org_id, period, closed, closed_by, statement) VALUES (?,?,?,?,?)"
                          " ON CONFLICT (org_id, period) DO NOTHING", (oid, period, now, by, db.j(st)))
        out.append(closed(oid, period))
    return out


def statement_csv(statements: list[dict]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(["org_id", "org_name", "period", "tier", "item", "description", "unit", "quantity", "included",
                "overage", "unit_price", "amount", "currency", "closed_at"])
    for st in statements:
        for ln in st["lines"]:
            w.writerow([st["org_id"], st["org_name"], st["period"], st["tier"], ln["item"], ln["description"],
                        ln["unit"], ln["quantity"], "unlimited" if ln["included"] is None else ln["included"],
                        ln["overage"], "" if ln["unit_price"] is None else ln["unit_price"],
                        "" if ln["amount"] is None else ln["amount"], st.get("currency") or "",
                        st.get("closed_at") or ""])
    return buf.getvalue()


# ---- Stripe meter events -------------------------------------------------------------------------------------------
def identifier(org_id: str, event_name: str, day: str) -> str:
    """Deterministic idempotency identifier: exporting a period twice yields the same identifiers, so Stripe (which
    ignores a repeated identifier) never counts a day twice."""
    return "sai_" + hashlib.sha256(f"{org_id}|{event_name}|{day}".encode()).hexdigest()[:40]


def meter_events(period: str, customer_map: dict | None = None, org_ids: list[str] | None = None,
                 unmapped: str = "skip") -> dict:
    """Usage of a period as Stripe Billing meter events: one event per organisation, exported series and UTC day
    with usage ({event_name, timestamp, identifier, payload: {<customer key>: customer, value}}). Values are whole
    numbers; days are rounded cumulatively (each day = round(total through the day) - round(total through the day
    before)), so the month adds up to the rounded monthly total. unmapped: "skip" (default) leaves out organisations
    without a Stripe customer (listed in `unmapped_orgs`), "org_id" uses the organisation id as the customer."""
    period = metering.check_period(period)
    start, end = metering.bounds(period)
    days = metering.days(period)
    out, missing = [], []
    for oid in org_ids or [o["id"] for o in billable_orgs()]:
        cust = customer_id(oid, customer_map)
        if not cust:
            missing.append(oid)
            if unmapped != "org_id":
                continue
            cust = oid
        per: dict = {}
        with db.conn() as c:
            for r in c.execute("SELECT meter, dim, day, SUM(value) FROM usage_events WHERE org_id=? AND period=?"
                               " GROUP BY meter, dim, day", (oid, period)):
                per[(r[0], r[1], r[2] if r[2] in days else days[0])] = \
                    per.get((r[0], r[1], r[2] if r[2] in days else days[0]), 0.0) + (r[3] or 0.0)
        for name, (meter, dim, scale) in EVENT_NAMES.items():
            ev_name = EVENT_RENAME.get(name, name)
            cum = prev = 0.0
            for d in days:
                cum += sum(v for (m, dm, dd), v in per.items() if m == meter and dd == d and (dim is None or dm == dim))
                val = round(cum * scale) - round(prev * scale)
                prev = cum
                if val <= 0:
                    continue
                ts = min(metering.bounds(period)[0] + (days.index(d) + 1) * 86400 - 1, end - 1)
                out.append({"event_name": ev_name, "timestamp": int(ts), "identifier": identifier(oid, ev_name, d),
                            "payload": {CUSTOMER_KEY: cust, "value": str(int(val))}})
    closed_all = all(closed(o, period) for o in (org_ids or [x["id"] for x in billable_orgs()]))
    return {"period": period, "period_start": _iso(start), "period_end": _iso(end), "generated": _iso(time.time()),
            "closed": closed_all, "customer_key": CUSTOMER_KEY, "events": out, "unmapped_orgs": missing}


def meter_events_csv(export: dict) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    key = export["customer_key"]
    w.writerow(["identifier", "timestamp", "event_name", key, "value"])
    for e in export["events"]:
        w.writerow([e["identifier"], e["timestamp"], e["event_name"], e["payload"][key], e["payload"]["value"]])
    return buf.getvalue()
