# Observability: metrics, logs, health

The platform exposes Prometheus metrics, writes structured logs with a request id that follows a request into the
jobs it creates, and answers liveness and readiness probes. Code: `backend/observability.py`,
`backend/api/health.py`; alert rules and an example scrape configuration in `deploy/prometheus/`, a Grafana
dashboard in `deploy/grafana/sai-platform-dashboard.json`.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `SAI_PLATFORM_METRICS_TOKEN` | unset | Bearer token for `/metrics`. **Unset: `/metrics` answers 404** (metrics are never public). Use a long random value (`openssl rand -hex 32`) and keep it in your secret manager. |
| `SAI_PLATFORM_METRICS_PORT` | `0` (off) | Worker processes (`python -m backend.worker`): serve that process's `/metrics` and `/healthz` on this port. Needs the token; the worker refuses to start without it. |
| `SAI_PLATFORM_METRICS_ADDR` | `0.0.0.0` | Address the worker metrics server binds. |
| `SAI_PLATFORM_METRICS_CACHE_S` | `10` | How long the database-derived gauges are cached between scrapes. |
| `SAI_PLATFORM_METRICS_PER_AGENT` | `0` | `1`: also one `sai_platform_farm_agent_last_seen_timestamp_seconds{agent}` series per lab agent (agent id). |
| `PROMETHEUS_MULTIPROC_DIR` | unset | Several API processes in one container (`uvicorn --workers N`): an empty directory, writable, **emptied at container start**; one scrape then aggregates every process. |
| `SAI_PLATFORM_LOG_FORMAT` | `text` | `json`: one JSON object per line (API and workers), with the platform's own access log. |
| `SAI_PLATFORM_LOG_LEVEL` | `INFO` | Level of the platform's loggers (`backend.*`, `sai-platform.*`). |
| `SAI_PLATFORM_READY_MIN_FREE_MB` | `0` (off) | `/readyz` fails when the data directory has less free space. |
| `SAI_PLATFORM_READY_TIMEOUT_S` | `3` | Time limit of each `/readyz` check. |

`prometheus_client` is in `requirements.txt`; without it everything works except `/metrics` (503).

## Health endpoints

| Endpoint | Auth | Answers |
|---|---|---|
| `GET /healthz` | none | Liveness: `{"ok": true}` while the process serves HTTP. No database access, so a database outage does not restart every API process. |
| `GET /readyz` | none | Readiness: 200 `{"ready": true, "checks": {...}}`, or 503 with the failing checks. Checks: `database` (`SELECT 1`), `migrations` (schema version = migrations this build knows), `data_dir` (a file can be written and removed; free space above `SAI_PLATFORM_READY_MIN_FREE_MB`), `object_store` (a `HEAD` on the bucket when `SAI_PLATFORM_S3_BUCKET` is set, else `skipped`). Each check is limited to `SAI_PLATFORM_READY_TIMEOUT_S`; a failure reports only the error class, the details go to the server log. |
| `GET /api/health` | none | Unchanged (version, schema, mode); the Docker `HEALTHCHECK` uses it. |
| worker `GET /healthz` | none | On `SAI_PLATFORM_METRICS_PORT`: 200 while every worker thread is alive and its loop ran in the last 5 minutes (or it is running a job), else 503. |

Kubernetes: `livenessProbe` on `/healthz`, `readinessProbe` on `/readyz` (period 10 s, failure threshold 3).

## Metrics reference

All names start with `sai_platform_`. Labels are bounded: route **templates** (`/api/jobs/{jid}`, never the raw
path), HTTP method, status class (`2xx`...), job kind (the fixed list in `backend/jobqueue.py`), status / outcome /
state enums. No organisation, user, job, dataset or run id appears in any label; no compiler internals either.
Requests outside `/api` are `route="static"` (the front end), unknown `/api` paths `route="unmatched"`.

### Per process (API processes, and workers on their metrics port)

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `http_requests_total` | counter | method, route, status_class | Requests served |
| `http_request_duration_seconds` | histogram | method, route | Latency (5 ms ... 30 s buckets) |
| `http_requests_in_progress` | gauge | | Requests being served |
| `jobs_finished_total` | counter | kind, outcome | Jobs run by this process's workers: `succeeded`, `failed`, `cancelled`, `taken_over` (another worker owns it now) |
| `job_duration_seconds` | histogram | kind | Claim-to-end run time (1 s ... 12 h buckets) |
| `job_queue_wait_seconds` | histogram | kind | Enqueue-to-claim wait |
| `worker_loop_timestamp_seconds` | gauge | | Last job-worker loop iteration in this process |
| `worker_threads` | gauge | | Job-worker threads alive in this process |
| `db_errors_total` | counter | backend, error | Database errors that ended a transaction: `operational`, `integrity`, `pool_timeout`, `other` |
| `db_pool_size`, `db_pool_in_use`, `db_pool_waiting`, `db_pool_max` | gauge | | This process's PostgreSQL pool (0 on SQLite) |
| `data_dir_free_bytes`, `data_dir_size_bytes` | gauge | | Filesystem of the data directory |
| `build_info` | gauge | version | Platform version (always 1) |
| `process_*` | | | CPU, memory, file descriptors (not in multi-process mode) |

### Cluster state (API `/metrics` only, read from the database at scrape time)

Every API process reports the same values: **aggregate them with `max()`**, never `sum()`.

| Metric | Labels | Meaning |
|---|---|---|
| `cluster_state_ok` | | 1 when the gauges below could be read (0: database unreachable; they are then absent) |
| `jobs` | kind, status | Jobs `queued` / `running` |
| `jobs_oldest_queued_age_seconds` | kind | Age of the oldest queued job (0: none) |
| `jobs_running_heartbeat_age_seconds` | kind | Longest time since a running job's heartbeat (a live job beats every 60 s) |
| `automl_studies` | status | AutoML studies queued / running |
| `job_queue_paused` | | 1 while the queue is paused for maintenance |
| `workers` | state | Worker threads by heartbeat: `alive` (beat within 120 s), `stale`, `busy` (alive and running a job) |
| `worker_last_heartbeat_timestamp_seconds` | | Newest worker heartbeat (workers beat every 30 s; rows in the `workers` table) |
| `worker_capacity` | kind | Live worker threads that take each kind (`SAI_PLATFORM_WORKER_KINDS`) |
| `farm_boards` | status, kind | Boards: `idle` / `busy` / `quarantined` / `offline` x `physical` / `emulated` / `simulated` |
| `farm_runs` | status | Board runs: `preparing`, `queued`, `running`, `succeeded`, `failed` |
| `farm_preparing_oldest_age_seconds` | | Oldest run waiting for its `boardprep` build |
| `farm_agents` | state | Lab agents that serve boards (not disabled): `online` / `offline` (no sign of life for 30 s) |
| `farm_agent_oldest_seen_age_seconds` | | Longest time since such an agent was seen |
| `schema_version`, `schema_head` | | Applied migrations / migrations this build knows |

## Scrape setup

API and worker processes are separate scrape targets (`deploy/prometheus/prometheus.yml`):

- **One API process per container** (scale with replicas): scrape each replica's `:8000/metrics`. With
  `docker compose ... --scale api=3`, `dns_sd_configs` on the service name finds every replica.
- **Several API processes per container** (`uvicorn --workers 4`): set `PROMETHEUS_MULTIPROC_DIR=/tmp/sai-prom`
  (an empty directory, cleared when the container starts: `rm -rf /tmp/sai-prom && mkdir /tmp/sai-prom`) on the API
  container. Counters and histograms are then summed over the processes, pool gauges summed over live processes,
  whichever process answers the scrape. `process_*` metrics are not reported in this mode.
- **Workers** (`python -m backend.worker`) serve nothing over HTTP by default. Set `SAI_PLATFORM_METRICS_PORT=9464`
  (and the token) to get their job metrics and a `/healthz`. In-process workers (`SAI_PLATFORM_INPROC_WORKERS > 0`)
  report through the API's `/metrics`.

The token is sent as `Authorization: Bearer <token>` (`authorization.credentials_file` in Prometheus). Put
Prometheus on the internal network; the token is the second line of defence, not the first.

## Alerts

`deploy/prometheus/sai-platform-rules.yml` (load it with `rule_files`):

| Alert | Fires when |
|---|---|
| `SaiPlatformTargetDown` | a scrape target is down 5 min |
| `SaiPlatformApi5xxRate` | more than 2 % of API requests answer 5xx for 10 min |
| `SaiPlatformApiLatencyP95` | API p95 above 1 s for 15 min (probes and static files excluded) |
| `SaiPlatformNotReady` | the API cannot read the database for 5 min |
| `SaiPlatformSchemaBehind` | migrations behind the running build |
| `SaiPlatformQueueBacklogAge` | the oldest queued job of a kind waits more than 30 min |
| `SaiPlatformNoWorkerHeartbeat` | no worker heartbeat for 5 min (nothing runs jobs) |
| `SaiPlatformNoWorkerForKind` | a kind has queued jobs but no live worker takes it for 15 min |
| `SaiPlatformJobHeartbeatStale` | a running job has not beaten for 10 min |
| `SaiPlatformJobFailureRate` | more than half of a kind's jobs fail (30 min, at least 4 jobs) |
| `SaiPlatformFarmAgentsOffline` | a board-serving lab agent is offline for 15 min |
| `SaiPlatformBoardRunsStuckPreparing` | a board run is preparing for more than 1 h (they fail at 3 h) |
| `SaiPlatformDbPoolSaturated` | a process's PostgreSQL pool is over 90 % in use, or requests wait, for 10 min |
| `SaiPlatformDbErrors` | more than 0.1 database errors per second (integrity errors excluded) for 10 min |
| `SaiPlatformDiskSpaceLow` | the data directory has less than 10 % free for 15 min |

The thresholds are starting points: long AutoML studies or a large lab may need other values.

## Grafana

Import `deploy/grafana/sai-platform-dashboard.json` (Dashboards > New > Import) and choose the Prometheus data
source. Rows: overview (ready, workers, queue, studies, agents offline, 5xx ratio), API (rate by status class,
p50/p95/p99, slowest and busiest routes), job queue and workers (depth, oldest job, outcomes, durations, queue wait,
heartbeats), board farm (boards, open runs, preparing age, agent last seen), database and host (pool, errors, disk).

## Logs

- **Text** (default): `2026-12-08 10:00:00,123 INFO backend.jobqueue [req=4f... job=job_ab12]: job ended kind=train
  outcome=succeeded duration_s=812.4`. uvicorn's own access log stays as it was (its query strings are redacted).
- **JSON** (`SAI_PLATFORM_LOG_FORMAT=json`): one object per line with `ts` (UTC), `level`, `logger`, `msg`,
  `request_id`, `job_id` and the event's fields; uvicorn's loggers go through the same handler and the access log is
  the platform's (`sai-platform.access`: method, route, path **without the query string**, status, duration_ms,
  request_id; `/healthz`, `/readyz`, `/metrics` only when they fail).
- **Request ids:** every response carries `X-Request-ID`: the caller's value when it is 1-128 characters of
  `A-Z a-z 0-9 . _ : -` (a load balancer's or tracing id), else a new random id. A job created by a request records
  it (`jobs.request_id`, shown in the job's API answer); the worker that runs it logs `job started` / `job ended`
  with both ids and writes `request id <id>` into the job's log (under its first stage heading). A 500 answer quotes the request id as its
  `reference`.
- **Redaction:** every line (both formats, messages, fields and tracebacks) is scrubbed of passwords and secrets in
  `key=value` / `"key": "value"` form (password, secret, token, api key, access key, authorization, cookie, session,
  credential, private key), `Bearer` / `Basic` credentials, platform tokens (`sai_pat_`, `sai_agent_`), passwords in
  connection strings (`postgresql://user:***@host`), PEM private keys, one-time query parameters (`code`, `state`,
  signatures) and the values of secret environment variables (`*PASSWORD*`, `*SECRET*`, `*TOKEN*`, `*_KEY` that are
  not file paths). The platform never logs request or response bodies, headers or dataset contents.
- Logs stay on the machine (stdout / stderr of the container); shipping them elsewhere is the operator's choice.

## Admin page

Platform admins see a compact health summary in **Admin > Health & queue** (`GET /api/admin/health`): readiness
checks, live workers and their kinds, queue depth and oldest queued job, board farm, this API process's request
counts and approximate p95, and its PostgreSQL pool.

## Overhead

The request middleware is pure ASGI (no extra task per request): about 5 us per request measured in isolation.
`/api/me` p50 with SQLite, one API process, 5 x 1000 sequential requests on this repository's 4-core container,
before vs after, alternating runs: 1.28 / 1.40 ms vs 1.27 / 1.24 ms, i.e. within run-to-run noise. A scrape costs
a handful of small queries at most once every `SAI_PLATFORM_METRICS_CACHE_S` seconds.
