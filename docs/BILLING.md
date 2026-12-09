# Usage metering and billing

The platform meters what costs money per organisation, enforces the plans' monthly allowances from that meter, and
exports usage for invoicing: Stripe-shaped meter events and a monthly statement per organisation. It never calls
Stripe or any payment service; it writes files that finance sends.

Code: `backend/metering.py` (events, measuring, reading), `backend/billing.py` (statements, closing a month,
export), `backend/commercial.py` (plans, allowances, quota checks), `backend/api/billing_api.py` (API),
`tools/billing_export.py` (export a period). Tests: `tests/test_round19_metering.py`.

## Meters

| Meter | Dimension | Unit | Measured | Recorded by |
|---|---|---|---|---|
| `job_cpu_seconds` | job kind (`train`, `automl`, `rebuild`, ...) | CPU-seconds | wall time of the job's run x `SAI_PLATFORM_METER_JOB_THREADS` (default 1) | `jobqueue._run`, when the job ends |
| `sai_compiles` | job kind | compiles | each SAI `compile`, SAI front-end compile and multi-model `eval-bundle` / `compile` a job runs (failed and timed-out ones too) | `sai_engine.run`, `seqfront.compile`, `multimodel.run` count; written once at job end |
| `sai_compile_seconds` | job kind | seconds | wall time of those invocations | as above |
| `board_minutes` | `physical` or `emulated` (QEMU and simulated boards) | board-minutes | from the moment a board claims the run (`hil_runs.started`) to its result | `boards.complete` |
| `storage_gb_days` | `datasets`, `jobs`, `packages` | GB-days | one snapshot per UTC day of the bytes the organisation holds; each day's snapshot is worth GB x 1 day | `metering.storage_snapshot`, run by the workers once a day |

API calls are not metered (they are cheap next to compute and board time; the request metrics in
docs/OBSERVABILITY.md cover capacity planning).

**Why wall time x threads, not process CPU time.** Several jobs run as threads of one worker process and SAI compiles
run as subprocesses, so the process CPU clock can't be split per job, and per-thread CPU time misses the torch
intra-op threads and the compiler subprocesses. Wall time of the job's run is exact per job, reproducible and easy to
explain to a customer; multiplying by the threads a worker gives one job (`SAI_PLATFORM_METER_JOB_THREADS`: set it to
the torch thread count of your worker image, e.g. 4) turns it into the CPU capacity reserved. The raw wall time and the
factor are kept in each event's `detail`.

**Storage.** Datasets are the `datasets/<id>` folders, jobs are `jobs/<id>` and `automl/<id>`, packages are the `.zip`
files inside job folders (counted under `packages`, not twice under `jobs`). With object storage
(`SAI_PLATFORM_S3_BUCKET`) the sizes come from listing the bucket, which holds the authoritative copy; a machine's data
directory is only a cache and would differ per machine. Without it, the local data directory is walked. Recordings,
the model pool and scratch folders are not billed. A day on which no worker ran is not billed (never back-filled).

## Events: append-only, once per source

`usage_events` (migration 19) holds one row per meter and source event:

    id, org_id, meter, dim, value, ts, day (UTC YYYY-MM-DD), period (YYYY-MM), source_id, project_id, job_id, detail, created
    UNIQUE (meter, source_id)

Source ids: `job:<job id>` (job CPU time, compiles), `run:<run id>` (board minutes),
`storage:<org>:<day>:<category>` (storage). Every write is `INSERT ... ON CONFLICT (meter, source_id) DO NOTHING`,
so the same fact written twice - a retried request, the end hook running again, two workers or two machines - is one
row. Rows are never updated or deleted by the platform.

Per-project breakdown: `project_id` is the job's project, or the project of the job a rebuild / device run / board
run refers to. Storage and jobs without a project (studies, checks) are listed as "not tied to a project".

## Multi-machine correctness, retries and failures

- **One job = one bill.** A job's usage is written only by the attempt that writes the job's final status
  (`succeeded`, `failed` or `cancelled`; `Ctx.finish` is conditional on the worker still owning the job). An attempt
  taken over by another worker after a missed heartbeat finishes without billing; an attempt lost with its worker
  (crash, `requeue_stale` / `requeue_own_host`) never reaches its end. Lost and duplicated attempts are the platform's
  cost, never the customer's. Only the attempt that finished is billed (its own wall time).
- **Failed and cancelled jobs are billed** for the time they ran: the compute was spent at the customer's request.
  Jobs that fail as "worker lost twice" are not (no attempt ended them).
- **Compiles** are tallied in the process running the job, keyed by job id, and written with the job's CPU time;
  compiles of an attempt that was taken over or lost are dropped with it. Compiles outside a job (API-side previews)
  are not metered.
- **Board runs** are billed when the board reports a result, succeeded or failed (the board was busy). Runs failed by
  the lease reaper (agent lost) or by a lab reset are not billed. A repeated result writes nothing (`run:<id>`).
- **Storage** runs in every worker's maintenance loop; a setting plus `db.exclusive("metering-daily")` (a PostgreSQL
  advisory lock across machines) keeps it to one run per day, and the per-day source id makes a second run harmless.
- **Clocks.** Event time is the recording machine's clock (UTC); keep machines on NTP. Periods are derived in UTC on
  every machine, never in local time.

## Billing periods

A billing period is a calendar month in UTC (`2026-11` = 2026-11-01T00:00:00Z to 2026-12-01T00:00:00Z). The period is
stored on each event when it is written. Allowances and statements sum events by that column.

**Closing a month** freezes every customer organisation's statement for the period in `billing_periods`
(`org_id, period, closed, closed_by, statement`). It is allowed from the period's end plus a grace period
(`SAI_PLATFORM_BILLING_CLOSE_GRACE_S`, default 3600 s: jobs and board runs that ended just before midnight are
recorded within seconds). Closing is idempotent: closing again, from any machine, returns the statements stored the
first time (`INSERT ... ON CONFLICT DO NOTHING`). Usage written for a closed period afterwards (a job that ended at
23:59 but was recorded after the close) is booked into the next open period, marked `detail.late = true`, and counted
on the statement's `info.late_events`: a closed statement never changes.

How to close: Admin → Usage & billing → *Close YYYY-MM* (platform admins), `POST /api/admin/billing/close
{"period": "2026-11"}`, or `python tools/billing_export.py --period 2026-11 --out DIR --close`.

## Allowances and quotas

Plans (`commercial.PLANS[tier]["allowances"]`, monthly, `None` = unlimited):

| Allowance | Meter | Free | Standard | Professional | Gate at 100 % |
|---|---|---|---|---|---|
| `cpu_hours` | `job_cpu_seconds` / 3600 | 5 | 200 | 2000 | compute |
| `sai_compiles` | `sai_compiles` | 50 | 2000 | unlimited | compute |
| `emulated_board_minutes` | `board_minutes` (emulated) | 0 | 1000 | unlimited | board runs on emulated boards |
| `physical_board_minutes` | `board_minutes` (physical) | 0 | 0 | 3000 | board runs on physical boards |
| `storage_gb_days` | `storage_gb_days` | 30 | 1500 | 15000 | none (warning only; data is never deleted) |

The numbers are placeholders for SAI sales to set; change them in `backend/commercial.py`.

- **Compute gate**: new training projects (`check_project`), AutoML studies (`check_automl`), rebuilds and multi-model
  builds (`check_compute`). Fit checks, analyses and data ingestion are not gated (the Free plan's explorer stays
  usable).
- **Board gates**: `check_board_run` checks the allowance of the board kind requested (an "any board" run counts as
  emulated, as before).
- **80 %**: the request goes through and the response carries `X-SAI-Quota-Warning` (the web app shows it as a
  notice; the Usage & billing page and the Plan page show the bars in amber).
- **100 %**: `402` with the plan, the allowance, the usage, the period and when it renews, e.g. *monthly allowance
  reached: the Standard plan includes 200 CPU-hours of compute per month and your organisation has used 210.0 in
  2026-12 (UTC). The allowance renews on 2027-01-01 00:00 UTC; ask your SAI contact to upgrade*.
- **Platform staff** (the SAI organisation) are exempt, as for every other plan limit; their usage is still metered
  (internal cost) and never exported.
- The count-based plan limits stay as they were (projects per month, AutoML studies per month, board-farm runs per
  month, the study budget clamps): they are product limits, the metered allowances bound cost. A job already running
  when an allowance fills up is not stopped.

## API

| Route | Who | |
|---|---|---|
| `GET /api/org/usage?period=YYYY-MM` | org admins (platform admins: `&org_id=`) | totals by meter (and dimension), daily series, per-project breakdown, allowance bars, closed state |
| `GET /api/org/usage/statement?period=&format=json\|csv` | org admins | the statement (frozen when the period is closed) |
| `GET /api/admin/usage?period=` | platform admins | every organisation's totals and allowance use |
| `POST /api/admin/billing/close` `{"period"}` | platform admins | close a period (409 before end + grace) |
| `GET /api/admin/billing/export?period=&format=json\|csv&unmapped=skip\|org_id` | platform admins | Stripe meter events |
| `POST /api/admin/orgs/{id}/billing` `{"stripe_customer_id"}` | platform admins | map an organisation to its Stripe customer |
| `POST /api/admin/metering/storage-snapshot` | platform admins | take today's storage snapshot now (idempotent per day) |
| `GET /api/plan` | everyone | now also `quotas` (this month) and `allowances` |

UI: *Usage & billing* in the side bar (org admins): period picker, totals, allowance bars, a per-day chart of any
meter, the per-project table and statement downloads; platform admins also get the table of all organisations with
the Stripe customer field, *Storage snapshot now*, *Close* and the exports.

## Export

### Stripe meter events

Shape of Stripe Billing meter events (`POST /v1/billing/meter_events`), one per organisation, series and UTC day
with usage:

```json
{"event_name": "sai_cpu_seconds", "timestamp": 1762127999,
 "identifier": "sai_3f1c...", "payload": {"stripe_customer_id": "cus_ABC", "value": "1001"}}
```

| event_name | from | value |
|---|---|---|
| `sai_cpu_seconds` | `job_cpu_seconds` | CPU-seconds |
| `sai_compiles` | `sai_compiles` | compiles |
| `sai_compile_seconds` | `sai_compile_seconds` | seconds |
| `sai_board_minutes_physical` / `sai_board_minutes_emulated` | `board_minutes` | minutes |
| `sai_storage_mb_days` | `storage_gb_days` x 1000 | MB-days |

- Values are whole numbers (Stripe meters sum integers). Days are rounded cumulatively - each day is
  round(total through the day) - round(total through the previous day) - so the days add up to the rounded monthly
  total without drift.
- `timestamp` is the last second of the UTC day (inside the period). Stripe accepts meter events up to 35 days old:
  close and export within a few days of the month's end.
- `identifier` = `sai_` + SHA-256(org, event name, day)[:40]: the same on every export, so sending a file twice
  counts once (Stripe deduplicates identifiers). For that reason export meter events only for **closed** periods
  (the tool refuses an open period without `--allow-open`).
- Customer mapping: `POST /api/admin/orgs/{id}/billing` (or the field on the admin page), overridden by the tool's
  `--customer-map {"org_id": "cus_..."}`. Organisations without a customer are left out and listed in
  `unmapped_orgs` (`--unmapped org_id` sends the organisation id instead). The payload key is the meter's customer
  mapping key: `SAI_PLATFORM_STRIPE_CUSTOMER_KEY` (default `stripe_customer_id`). Event names can be renamed with
  `SAI_PLATFORM_STRIPE_EVENT_NAMES='{"sai_cpu_seconds": "cpu_seconds"}'` to match the meters set up in Stripe.
- CSV: `identifier,timestamp,event_name,stripe_customer_id,value`.

For subscriptions still on legacy usage records, the same per-day values map one to one onto
`{"quantity": value, "timestamp": timestamp, "action": "increment"}` with `identifier` as the `Idempotency-Key`.

### Monthly statement

Per organisation and period: plan, period bounds, one line per allowance with `quantity`, `included`, `overage`,
`unit_price`, `amount` and a breakdown by dimension, plus `info` (compile seconds, event count, late events). Prices
are not part of the software (roadmap decision #8): `unit_price` / `amount` are filled only when the exporter is given
`--prices prices.json` (`{"currency": "EUR", "cpu_hours": 0.40, "sai_compiles": 0.05, ...}` per overage unit) and are
never stored. CSV: one row per line item (`org_id, org_name, period, tier, item, description, unit, quantity,
included, overage, unit_price, amount, currency, closed_at`).

### Exporting a period

    python tools/billing_export.py --period 2026-11 --out exports/2026-11 --close \
        [--customer-map customers.json] [--prices prices.json] [--unmapped skip|org_id] [--org ORG_ID ...]

Runs against the install in the environment (`SAI_PLATFORM_DATA` / `SAI_PLATFORM_DB_URL`). Writes
`stripe_meter_events_<period>.json|.csv` and `statements_<period>.json|.csv` and prints a summary. Re-running is safe:
the close is idempotent, statements of a closed period are the frozen ones, and meter event identifiers are stable.

## Operations checklist

1. Set `SAI_PLATFORM_METER_JOB_THREADS` on the workers to the threads one job uses.
2. Map each customer organisation to its Stripe customer (admin page or `/api/admin/orgs/{id}/billing`).
3. In the first days of each month: close the previous month and export it (tool or admin page), send the meter
   events to Stripe with your own job, attach the statement to the invoice.
4. Watch the admin page's *Last storage snapshot*: it should be today (it is taken by any running worker).
5. Backups include `usage_events` and `billing_periods` (ordinary tables; tools/backup.py).
