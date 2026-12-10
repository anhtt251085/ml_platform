#!/usr/bin/env python3
# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Export one billing period of the usage meter (docs/BILLING.md): Stripe-shaped meter events and the monthly
statement of every customer organisation, as JSON and CSV files. Runs against the install configured in the
environment (SAI_PLATFORM_DATA / SAI_PLATFORM_DB_URL), like the platform itself. Never calls Stripe.

    python tools/billing_export.py --period 2026-11 --out exports/2026-11 --close
    python tools/billing_export.py --period 2026-11 --out x --customer-map customers.json --prices prices.json

--close      freeze the period first (idempotent: a second run exports the statements stored the first time)
--customer-map  JSON {org_id: "cus_..."}; overrides the Stripe customer saved on the organisation
--prices     JSON {"currency": "EUR", "cpu_hours": 0.4, ...}: unit prices of the overage (statements only)
--unmapped   skip (default: organisations without a Stripe customer are left out of the meter events and listed)
             or org_id (use the organisation id as the customer)
--allow-open export meter events of a period that is not closed (values may still grow: Stripe ignores a repeated
             identifier, so re-exporting an open period after more usage would under-bill)

Files: stripe_meter_events_<period>.json / .csv, statements_<period>.json / .csv, and summary on stdout."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--period", required=True, help="YYYY-MM (UTC calendar month)")
    ap.add_argument("--out", required=True, help="output directory")
    ap.add_argument("--close", action="store_true", help="close (freeze) the period first; idempotent")
    ap.add_argument("--customer-map", help="JSON file {org_id: stripe customer id}")
    ap.add_argument("--prices", help="JSON file of overage unit prices per allowance (and currency)")
    ap.add_argument("--unmapped", choices=("skip", "org_id"), default="skip")
    ap.add_argument("--allow-open", action="store_true", help="export meter events of a period not closed yet")
    ap.add_argument("--org", action="append", help="only these organisation ids (repeatable)")
    a = ap.parse_args(argv)

    from backend import billing, db, metering
    db.init()
    period = metering.check_period(a.period)
    cmap = json.loads(Path(a.customer_map).read_text()) if a.customer_map else None
    prices = json.loads(Path(a.prices).read_text()) if a.prices else None
    if a.close:
        try:
            billing.close_period(period, by="tools/billing_export.py", org_ids=a.org)
        except billing.PeriodOpen as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
    orgs = a.org or [o["id"] for o in billing.billable_orgs()]
    statements = [billing.get_statement(o, period, prices) for o in orgs]
    ev = billing.meter_events(period, cmap, org_ids=orgs, unmapped=a.unmapped)
    if not ev["closed"] and not a.allow_open:
        print(f"error: {period} is not closed for every organisation: run with --close (after the period ended) or "
              "--allow-open", file=sys.stderr)
        return 2
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"stripe_meter_events_{period}.json").write_text(json.dumps(ev, indent=1))
    (out / f"stripe_meter_events_{period}.csv").write_text(billing.meter_events_csv(ev))
    (out / f"statements_{period}.json").write_text(json.dumps({"period": period, "statements": statements}, indent=1))
    (out / f"statements_{period}.csv").write_text(billing.statement_csv(statements))
    print(json.dumps({"period": period, "closed": ev["closed"], "organisations": len(statements),
                      "meter_events": len(ev["events"]), "unmapped_orgs": ev["unmapped_orgs"], "out": str(out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
