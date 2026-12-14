# Operations: running the platform in production

## Layouts

| Layout | Database | Files | When |
|---|---|---|---|
| One machine (default) | SQLite (WAL) in the data directory | the data directory | evaluation, on-prem single team |
| One host, several containers | SQLite on the shared `platform-data` volume | the shared volume | `docker compose up` (API + worker) |
| Several machines | PostgreSQL (`SAI_PLATFORM_DB_URL`) | S3-compatible object storage (`SAI_PLATFORM_S3_*`); each machine's data directory is a cache | SaaS: API replicas behind a load balancer, worker pools that scale with the queue |

`docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --scale worker=3` runs the third layout on one
host with PostgreSQL 16 and MinIO; in the cloud, point the same variables at the managed services (RDS / Cloud SQL,
S3 / GCS) and run the `api` and `worker` containers anywhere.

### Keys shared by every host (required by `docker-compose.prod.yml`)

Each install has two keys: the connector-secret key (Fernet; encrypts connection credentials at rest) and the package
signing key (Ed25519; signs every package). On one machine they are generated into the data directory on first use
(`secret.key`, `signing/platform_ed25519.pem`). With several hosts each would generate its own - a connection saved
through one API replica would not decrypt on another, and packages would be signed with different keys - so the
production overlay refuses to start (`${VAR:?}`) unless both are given:

    export SAI_PLATFORM_SECRET_KEY=$(python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())")
    openssl genpkey -algorithm ed25519 -out /etc/sai/signing_ed25519.pem && chown 1000 /etc/sai/signing_ed25519.pem && chmod 600 /etc/sai/signing_ed25519.pem
    export SAI_PLATFORM_SIGNING_KEY=/etc/sai/signing_ed25519.pem      # host path; mounted read-only into api and worker

Keep both in your secret manager: they are not in the data directory, so backups do not contain them (the backup
manifest lists them under `restore_needs_env`) and a restore needs the same values. Never rotate the Fernet key
without re-encrypting the `connections` table, the SSO client secrets (`org_security.sso_secret`) and the TOTP
secrets (`user_mfa.secret`, see docs/ENTERPRISE.md); a new signing key means customers must fetch the new public key
(`/api/signing/public-key`).

The `worker` service overrides the image's HTTP health check (workers serve no HTTP): it is healthy while the worker
is the container's main process and the database (the job queue) answers `SELECT 1`.

Board runs on a target other than the project's need a compile for that target: it runs as a `boardprep` job on
the workers (priority above training), never in the API request; the run stays `preparing` until then (see
`docs/BOARD_AGENT_PROTOCOL.md`, Run states). A worker pool restricted with `SAI_PLATFORM_WORKER_KINDS` must include
`boardprep` somewhere; a run still preparing after `SAI_PLATFORM_BOARD_PREP_TIMEOUT_S` (default 3 h) fails.

## PostgreSQL (`backend/db.py`)

- `SAI_PLATFORM_DB_URL=postgresql://user:password@host:5432/db`. The database must use UTF8 (the platform refuses
  others); migrations run at start under an advisory lock, so several machines can start at once.
- Modules keep writing SQLite-flavoured SQL; the connection wrapper translates placeholders, `INSERT OR REPLACE`
  (upsert on the key in `db.UPSERT_KEYS`; a test fails when a new table uses it without one) and booleans; the
  migrations run with PostgreSQL types (`DOUBLE PRECISION` timestamps, `BIGINT` counters, `BIGSERIAL` ids).
- Connections are pooled per process (`psycopg_pool`): `SAI_PLATFORM_DB_POOL` connections at most (default 10),
  2 kept open; a request waits up to 30 s for a free one. Budget `max_connections` for every API process and worker,
  plus one per API process for the job-start lock below.
- Requests guarded "one at a time" (a second recommendation for the same question, a second board run of a project,
  a second rebuild, ...: 409 naming the running job) check and create as one step under `db.exclusive("job-start")`
  (a PostgreSQL advisory lock on its own short-lived connection; on SQLite a file lock next to the database), taken
  by one thread per process at a time. Before, two requests at once (a double click, two API replicas) could both
  pass the check.
- The whole test suite runs on PostgreSQL as well as on SQLite (see Verification below).

## Object storage (`backend/blobstore.py`)

- `SAI_PLATFORM_S3_BUCKET` (and `SAI_PLATFORM_S3_ENDPOINT` for MinIO / GCS interoperability,
  `SAI_PLATFORM_S3_PREFIX`, the standard `AWS_*` credentials or an instance role). The bucket is created on first use
  if it is missing.
- Datasets are uploaded when they are written and fetched by any machine that reads one it does not have; a job's
  folders (`jobs/<id>`, `automl/<id>`: packages, reports, builds, studies) are uploaded when the job ends (and when a
  forecaster package is built) and fetched by the API the first time a finished job is opened there.
- Deleting a dataset deletes its objects. Turn on the bucket's versioning and replication: it is the durable copy.
- Files written to a finished job later (a forecaster package) reach every machine: each upload rewrites a small
  version object (`_versions/<folder>`), which an API machine compares with its local `.synced` marker.

## AutoML limits on a multi-tenant host (round 21)

- The image sets `SAI_AUTOML_ALLOWED_IMPORTS=backend,sai_automl` (a study config may only import adapters and
  perturbations from these modules; `os`, `subprocess`, `builtins`, ... are always refused) and
  `SAI_AUTOML_DATA_ROOT=/data` (data, split-manifest and portfolio paths of a config stay inside it).
- Each trial runs in its own process group with `SAI_AUTOML_TRIAL_MEMORY_MB` (16384 in the image; address-space
  cap, not applied on CUDA) and `SAI_AUTOML_TRIAL_FILE_MB` (8192), a private `TMPDIR` removed afterwards, and the
  thread variables capped at the machine's CPU count. A runaway trial fails with the limit named; the study goes on.
- Study bounds: `SAI_AUTOML_MAX_TRIALS`, `SAI_AUTOML_MAX_WALL_SECONDS`, `SAI_AUTOML_MAX_TRIAL_SECONDS`,
  `SAI_AUTOML_MAX_THREADS`, `SAI_AUTOML_MAX_PARALLEL` lower the engine caps; data size: `SAI_AUTOML_MAX_FILE_BYTES`,
  `SAI_AUTOML_MAX_CSV_BYTES`, `SAI_AUTOML_MAX_ROWS`, `SAI_AUTOML_MAX_COLUMNS`, `SAI_AUTOML_MAX_VALUES`.
  The API also bounds every request on every plan (`automl_bridge.LIMITS`) and allows
  `SAI_AUTOML_MAX_ACTIVE_PER_ORG` (default 3) queued or running studies per organisation (429 beyond).
- Cancel takes effect within seconds even mid-trial (the trial's process group is killed; the study ends CANCELLED
  with the reason). After a worker crash the resumed job first kills the trial processes the dead coordinator left.
- Customers see failure reasons without server paths (job error, `log.txt`, study page); the traceback of a failed
  job is in the server log (`backend.jobqueue`, WARNING).
- Pretrained / foundation candidates (patchcore, padim, chronos_bolt) are skipped with a reason when the host is
  offline (`SAI_AUTOML_OFFLINE` / `HF_HUB_OFFLINE`) and the weights are not cached.

## SAI compiler processes on a shared worker (round 22)

- Every SAI compiler / front-end run and the host build + run of XModels libraries go through
  `sai_engine.run_bounded`: own process group (the whole group is killed on timeout, on job cancel within ~1 s, and
  on exit), `SAI_COMPILE_MEMORY_MB` (8192, 0 = none; for the SAI tools themselves (`sai`, `sai_front`,
  `sai-multimodel`) the resident memory of the whole process group, sampled every 0.5 s and killed above the cap,
  because they run AddressSanitizer harnesses that cannot start under an address-space limit; for plain host
  programs an address-space cap), `SAI_COMPILE_FILE_MB` (1024; largest file
  a run may write), no core dumps, a CPU-time backstop, output in files (stdout above 64 MB is refused), and a
  private working directory and `TMPDIR` under `$SAI_PLATFORM_DATA/tmp/proc-*` removed afterwards.
- `SAI_MAX_PARALLEL` (default min(4, CPUs)) compile / explore / estimate / verify / certify processes run at once per
  machine, across all worker processes (flock slots in `SAI_SLOT_DIR`, default `<tmp>/sai-platform-slots-<uid>`;
  keep it on local disk). Others wait up to `SAI_SLOT_WAIT_SECONDS` (3600) and honour cancel while waiting. A slot
  held by a worker that died names its compiler's process group; the next holder kills that orphan.
- Models are checked before the compiler sees them: `.onnx` / `.tflite` only, non-empty, at most `SAI_MAX_MODEL_MB`
  (256), ONNX protobuf / TFL3 header (`ModelRejected`). Targets, objectives, tiers, plan names and candidate ids are
  checked against fixed sets / a plain-token pattern; paths go to the command line absolute.
- The compiler gets no platform secrets (`*SECRET*`, `*TOKEN*`, `*PASSWORD*`, `*_DB_URL`, `AWS_*` are dropped from its
  environment) and runs with `PYTHONSAFEPATH=1`. Its output is scrubbed before a customer sees it: no Python
  traceback frames or source lines, no gcc source excerpts, `SAI_REPO` paths shown as `<sai>`; the raw tail goes to
  the server log (`backend.sai_engine`, WARNING).
- SAI not installed: `SaiUnavailable` ("the SAI compiler is not installed on this server ..."); `/api/system` still
  answers (`sai: unknown`).
- The same bounds apply to the HIL toolchain and QEMU (`backend/hil.py`: harness gcc builds, `size`, the host
  forecaster build and run), the bit-exact host runner (`exact_eval`), the C front-end / preprocessing library
  builds and `code_bytes` (`features`, `preprocess`) and the multi-model plugin (`multimodel.run`, in its workload
  directory). QEMU runs and multi-model `eval-bundle` / `compile` hold a compile slot, so they count against
  `SAI_MAX_PARALLEL`; QEMU's UART output is capped at `SAI_QEMU_MAX_OUTPUT_MB` (16): firmware that prints forever
  is stopped there ("printed more than N MB"), not at the timeout. HIL errors shown to customers are scrubbed.
- Uploaded models (`/api/explorer/analyze`) get the model check at upload (400 "the uploaded model is not a valid
  ONNX file", nothing kept); the operator-gap log checks a model the same way before `onnx.load`.
- A job cancel during any of these runs is a `sai_engine.Cancelled` (an `InterruptedError`): the package job's
  device check and front-end vectors and the archverify loop re-raise it instead of reporting it as an error.

## Keys with several machines

- With `SAI_PLATFORM_DB_URL` or `SAI_PLATFORM_S3_BUCKET` set, keys are not generated per machine:
  `SAI_PLATFORM_SECRET_KEY` (a Fernet key: `python -c "from cryptography.fernet import Fernet;
  print(Fernet.generate_key().decode())"`) encrypts connector secrets, and `SAI_PLATFORM_SIGNING_KEY` is the path of
  one Ed25519 PEM key mounted on every machine. Without them, using a connection or signing a package fails with a
  message naming the variable. Back both up with the database.

## Backups (`tools/backup.py`)

    python tools/backup.py backup --out /backups/sai-$(date +%F).tar.gz
    python tools/backup.py restore --from backup.tar.gz --data /new/data [--db-url postgresql://.../new_db]
    python tools/backup.py drill

- A backup is a consistent database copy (SQLite online backup while the platform runs, or `pg_dump`), the data
  folders customers and reproducibility need (datasets, jobs and their packages, AutoML studies, the model pool,
  recordings, Studio files) and a manifest with row counts and a SHA-256 for every file. Caches rebuilt on demand
  are left out.
- **Keys:** when the connector-secret key and the signing key live in the data directory (single-machine installs)
  they are in the archive, marked `sensitive` in the manifest, and `backup` warns on the console: store backups
  encrypted and access-controlled, like a password. Keys given through `SAI_PLATFORM_SECRET_KEY` /
  `SAI_PLATFORM_SIGNING_KEY` are not archived; the manifest records them under `restore_needs_env` and `restore`
  warns when they are not set.
- **Live installs:** each file is read once and the archive holds exactly the bytes that were hashed, so a file
  rewritten during the backup can't break the checksums; a file deleted meanwhile is skipped and listed under
  `vanished`. Row counts come from the dumped copy: the SQLite backup file, or for PostgreSQL the counts are taken in
  a REPEATABLE READ transaction whose snapshot is exported to `pg_dump --snapshot`, so they match the dump exactly.
- `restore` verifies every checksum before writing anything and refuses a non-empty target (data directory, and for
  PostgreSQL a database that already has tables); `pg_restore` runs with `--single-transaction --exit-on-error`, and
  its error output is shown on failure.
- `drill` proves a backup restores: backup -> restore into a scratch install (a new PostgreSQL database when one is
  configured) -> boot the platform on it -> log in -> compare row counts, datasets (each one loaded) and packages with
  the source, check every connection secret decrypts and the signing public key is unchanged. The scratch directory
  and drill database are removed even when it fails (unless `--keep`). Run it after every schema change and on a
  schedule (monthly); keep its output.
- Suggested schedule: nightly backup kept 14 days, weekly kept 3 months; PostgreSQL point-in-time recovery from the
  managed service in addition; object-store versioning on.

## Monitoring (`docs/OBSERVABILITY.md`)

- **Probes:** `/healthz` (liveness, no database) and `/readyz` (database, migrations at head, data directory
  writable, object store when configured; 503 with the failing checks). `/api/health` is unchanged.
- **Metrics:** set `SAI_PLATFORM_METRICS_TOKEN` and scrape `/metrics` with `Authorization: Bearer <token>` (without
  the token `/metrics` is 404). Workers serve their own on `SAI_PLATFORM_METRICS_PORT`; several uvicorn processes in
  one container need `PROMETHEUS_MULTIPROC_DIR`. Scrape config, alert rules (`deploy/prometheus/`) and a Grafana
  dashboard (`deploy/grafana/`) are in the repository.
- **Logs:** `SAI_PLATFORM_LOG_FORMAT=json` for one JSON object per line; every response has an `X-Request-ID` that
  the jobs it creates and the worker log lines for them carry. Secrets are redacted in both formats.
- **Worker heartbeats:** every worker thread refreshes its row in the `workers` table every 30 s (Admin > Health &
  queue lists them); `sai_platform_worker_capacity{kind}` shows a kind no live worker takes (e.g. `boardprep`).

## Security settings (`docs/THREAT_MODEL.md`)

- **Client address:** set `SAI_PLATFORM_TRUSTED_PROXIES` to the load balancer / reverse proxy addresses. The IP
  allowlist, the rate limits and the audit log read the client from `X-Forwarded-For` only through these proxies;
  without it every client behind the proxy shares the proxy's address (and its rate-limit budget).
- **Rate limits** (`backend/ratelimit.py`), counted in the database (`rate_hits`), so they hold across every API
  process and machine; 429 with `Retry-After`. Defaults (count per window): `login` 20/min per client,
  `login_fail_ip` 50 failed passwords/15 min per client (next to 10 per account+client), `mfa` 30/min per client,
  `sso` 60/min per client (discovery, OIDC start/callback, SAML metadata/start/ACS), `password` 10/15 min per user,
  `credential` 20/h per user (API, SCIM, VPC-worker and lab-agent tokens), `user_create` 100/h per user, `scim`
  600/min per client, `agent_register` 30/min per client, `vpc_profile` 120/min per VPC worker, `fetch` 30/min per
  user (URL imports, connector test/browse/import, SSO test, SAML metadata URL), `upload` 60/min per user, `export`
  10/min per user (audit log and onboarding funnel exports), `client_event` 60/min per user (the browser-reported
  onboarding step and in-app tour state). Override with `SAI_PLATFORM_RATE_LIMITS="login=40/60,scim=1200/60"` (count/seconds, up to an
  hour); `SAI_PLATFORM_RATE_LIMITS=0` switches them off (when the gateway limits instead). Check and count are atomic
  (one transaction under a per-key lock: PostgreSQL advisory lock, SQLite write lock), so concurrent processes and
  machines never overshoot a limit.
- **Sessions:** a browser session ends 7 days after sign-in and after `SAI_PLATFORM_SESSION_IDLE_MINUTES` (default
  720 = 12 h; `0` turns the idle timeout off) without user activity. An organisation admin can set a shorter idle
  timeout (Admin > Security & SSO > Policy; never longer than the platform's). Activity is written at most every
  5 minutes per session. A password change signs the user out elsewhere and revokes their API tokens (unless they
  untick it); an admin's password reset (Admin > Users > Reset password) and disabling a user end every session and
  revoke every API token of that user.
- **Lab-agent and VPC-worker tokens** expire after `SAI_PLATFORM_MACHINE_TOKEN_DAYS` (90). Rotate one under Admin >
  Lab agents / VPC workers: the new token is shown once and the old one keeps working for
  `SAI_PLATFORM_MACHINE_TOKEN_OVERLAP_HOURS` (168) so the machine can be switched. From
  `SAI_PLATFORM_MACHINE_TOKEN_WARN_DAYS` (14) before expiry the admin console flags the token and the platform tells
  the client (`X-SAI-Token-Rotate: due`); an agent or worker that keeps its token in a writable file
  (`--token-file`, `SAI_AGENT_TOKEN_FILE` / `SAI_VPC_TOKEN_FILE`; `agent/install.sh` sets this up in
  `/etc/sai-agent/token/agent.token`) rotates it by itself, one whose token comes from the environment logs a warning
  every hour. Upgrade: tokens created before round 20 get their 90 days from the first start-up of the new version
  (nothing breaks at once); move existing lab PCs to a token file (re-run `agent/install.sh`, or put the token in a
  file owned by the service user and set `SAI_AGENT_TOKEN_FILE`) before the 90 days are over.
- **Single sign-on domains** (`backend/ssodomains.py`, docs/ENTERPRISE.md "Verified domains"):
  `SAI_PLATFORM_SSO_UNVERIFIED_DOMAINS=deny` (default) uses a domain for sign-in discovery, new accounts at first
  sign-in and "require SSO" only once its organisation has proven it with a DNS TXT record; `allow` restores the
  round-19 behaviour (a single-customer install). Domains of SSO configurations enabled before the upgrade keep
  working for `SAI_PLATFORM_SSO_LEGACY_DOMAIN_DAYS` (30) after the first start-up of the new version: tell those
  customers to publish their records. The API machines need outbound DNS (UDP and TCP port 53) to their resolvers
  (`/etc/resolv.conf`), or `SAI_PLATFORM_DNS_SERVERS="1.1.1.1,9.9.9.9"`; dnspython is used when installed (not
  required). Platform admins can mark a domain verified for an organisation (Admin > Security & SSO), audit-logged
  in that organisation's log.
- **HTTP headers** (`backend/httpsec.py`): CSP (`script-src 'self'`, no framing), `X-Frame-Options`,
  `X-Content-Type-Options`, `Referrer-Policy`, `Permissions-Policy`, COOP/CORP on every response;
  `Strict-Transport-Security` on HTTPS (`SAI_PLATFORM_HSTS`, default `max-age=31536000; includeSubDomains`; `0`
  to leave it to the proxy). Behind a TLS-terminating proxy run uvicorn with `--proxy-headers` or set
  `SAI_PLATFORM_PUBLIC_URL=https://…` so the API knows it is served over HTTPS (Secure cookies, HSTS).
- **Cross-site requests:** state-changing requests without an `Authorization` header are refused when the browser
  reports another origin (`Sec-Fetch-Site`, `Origin`). If the platform is reached under several host names, they all
  work as long as the proxy forwards the original `Host` (or `X-Forwarded-Host` from a trusted proxy).
- **Request bodies:** JSON / forms / capture pushes up to `SAI_PLATFORM_MAX_BODY` (32 MB); multipart uploads up to
  `SAI_PLATFORM_MAX_UPLOAD`. Set the proxy's own limit (e.g. nginx `client_max_body_size`) to the upload limit.
- **API schema pages** (`/openapi.json`, `/docs`, `/redoc`) are off; `SAI_PLATFORM_API_DOCS=1` turns them on.
- **Dependency audit:** `pip-audit -r requirements.txt` (and `-r requirements-sai-plugins.txt`) before a release.

## Usage metering and billing (`docs/BILLING.md`)

- Every organisation's job CPU time, SAI compiles, board-farm minutes (physical / emulated) and daily storage are
  recorded as append-only usage events, once per source event, safe across workers, machines and retries.
- Plans' monthly allowances are enforced from the meter (warning header at 80 %, 402 at 100 %; staff exempt).
- Set `SAI_PLATFORM_METER_JOB_THREADS` on workers to the threads one job uses (CPU-seconds = wall time x threads).
- Monthly: close the previous month and export it - `python tools/billing_export.py --period YYYY-MM --out DIR
  --close` (Stripe-shaped meter events + statements, JSON and CSV; idempotent; never calls Stripe).
- The storage snapshot runs once per UTC day in any running worker; Admin > Usage & billing shows the last one.

## Email (`backend/mail.py`)

The platform sends one kind of email today: a **welcome email** with next steps (Getting started, sample projects,
the tours, the guide) to users an admin creates, to just-in-time single sign-on users when they are created, and to
SCIM-provisioned users at their first single sign-on (not when the identity provider syncs them). It never contains
a password, a token or a sign-in link; links point at `SAI_PLATFORM_PUBLIC_URL` (no links when it is unset).

Email is **off by default**. To turn it on, set on every API and worker host:

| Variable | Default | |
|---|---|---|
| `SAI_PLATFORM_SMTP_HOST` | (unset: off) | SMTP server |
| `SAI_PLATFORM_SMTP_FROM` | (required) | sender, e.g. `SAI Platform <noreply@example.com>` |
| `SAI_PLATFORM_SMTP_PORT` | 587 (465 with `ssl`) | |
| `SAI_PLATFORM_SMTP_SECURITY` | `starttls` | `starttls`, `ssl` (implicit TLS) or `none` (a local relay only) |
| `SAI_PLATFORM_SMTP_USER` / `_PASSWORD` | (none) | login; the password is never logged or stored |
| `SAI_PLATFORM_SMTP_TIMEOUT` | 20 | seconds per connection |
| `SAI_PLATFORM_MAIL_KEEP_DAYS` | 30 | sent / failed / skipped outbox rows are deleted after this |

A request never talks to the SMTP server: it adds a row to the `mail_outbox` table (at most one welcome per user).
The maintenance loop of every job worker sends what is due about once a minute; a failed send is retried after 1 min,
5 min, 15 min, 1 h, 3 h, 6 h and 12 h, then marked failed (last error kept, password masked). A row being sent is
leased for 5 minutes, so several workers and machines never send it twice. Users who turned email off (Security ›
Email) or were disabled are skipped. Admin › Onboarding shows whether email is on and the outbox counts; with no
job worker running (an API-only host) nothing is sent.

## Onboarding analytics (`backend/onboarding_events.py`)

The getting-started funnel is first-party: events are stored in the platform's own database (`onboarding_events`),
no third-party tracker. Each user's first time at each step is one row (guide shown, opened, board chosen, data chosen
with its kind, training started, first model trained or training failed, results viewed, finished, dismissed), with
the board, data kind and sample id as detail. All steps but "results viewed" are derived from API actions; that one
is reported by the browser, accepted only for the user's own finished first model and rate limited.

- **Retention:** `SAI_PLATFORM_ONBOARDING_EVENTS_DAYS` (default 400); older rows are deleted by the hourly
  retention sweep (also Admin › Health & queue › Clean up now).
- **Admin › Onboarding:** platform admins see every organisation or one (funnel with conversion and drop-off,
  median time to the first trained model, by board and by data, date range, CSV export of aggregates); organisation
  admins see their own organisation and each of its users' progress (name and email, as on the Users tab).
- **In-app tour state** (`ui_tours`: seen / completed / dismissed per user and tour) is a preference, not analytics,
  and is kept.

## Load test (`tools/load_test.py`)

    python tools/load_test.py --url https://staging.example --users 50 --seconds 300 --email ... --password ...

Virtual users log in and cycle through the pages a team keeps open (datasets, jobs, packages, AutoML studies,
architecture library, model pool, board farm) with occasional dataset writes; the report gives requests per second,
p50 / p95 / p99 and errors per endpoint and fails above a p95 or error-rate limit. Long work (training, SAI builds,
board runs) runs on the workers and is sized by the job queue, not by this test.

## Job queue bounds and fairness (round 22, `backend/jobqueue.py`, `backend/archspec.py`, `backend/trainer.py`)

- `SAI_PLATFORM_JOB_MAX_S` (default 43200 = 12 h): wall-clock limit of one job attempt. Past it the job fails with
  `JobTimeout: ...` at its next cancellation check (stage start, every training epoch and every ~2 s inside one).
  A step that never checks (a hung library call) is ended by the job's heartbeat `JOB_GRACE_S` (300 s) later: the
  job is marked failed and stops being kept alive; the stuck thread itself cannot be killed in-process, so restart
  that worker process when its `workers` row keeps showing the failed job's id.
- `SAI_PLATFORM_ORG_MAX_RUNNING` (default 4, 0 = off): running jobs per organisation. Independently of the cap, a
  free worker takes the queued job of the organisation with the fewest running jobs first (after priority), so one
  tenant's backlog never starves another. Platform jobs (no organisation) are not capped.
- `SAI_PLATFORM_ORG_MAX_QUEUED` (default 500, 0 = off): queued jobs per organisation; more are refused with 429.
- `SAI_PLATFORM_TRAIN_MEM_MB` (default 2048): activation memory of one training run; a larger batch is reduced
  (logged). Validation and test outputs are computed in batches.
- A job lost with its worker (crash, SIGKILL, OOM kill) is requeued once and fails as `worker lost twice` the
  second time; a lost job whose cancel was requested ends `cancelled`, and a queued job with a cancel request is
  never started.
- Architecture specs (Studio templates, custom variants, What-if, fit checks) are refused up front past 128 layers,
  16 M parameters, 4 G MACs or 8 M activation values per input (`archspec.MAX_*`), with stride 1..16, dilation
  1..64 and dropout p in [0, 1).
- Job ids are `[A-Za-z0-9][A-Za-z0-9_-]{0,63}` (they name the job directory); job log lines and job errors are
  stored with server paths reduced to file names.

## Board farm robustness (round 22)

- **Leases.** A `running` board run without a result for 30 min fails and its board's failure count rises (three in
  a row quarantine it). An agent polls for work only when idle, so a run still `running` on a board it reports in
  such a poll was lost (agent restarted, claim answer lost): it is re-leased once (queued again, for any board if it
  was an "any board" run), then failed with the reason. The board is freed at once.
- **Results** are accepted once: the update is conditional on the run still running on that board, so replayed,
  concurrent or late results (after a cancel, reap or reset) change nothing and answer 409. Counts must be finite and
  non-negative (else dropped), outputs must be int8 rows (else dropped: the bit-exact check fails), text is scrubbed of
  absolute paths. Registration (at most 64 boards, 4 KB per board) and health reports (1 KB per board) are checked:
  400 instead of 500.
- **Cancel:** `POST /api/boards/runs/{id}/cancel` (any member of the run's organisation) cancels a preparing (its build
  job too), queued or running run (status `cancelled`, board freed, board time so far billed). A busy agent's heartbeat
  (`heartbeat_only` + `run_id`) answers `cancelled: true`; the agent stops at its next step and posts nothing.
- **Fair share:** among queued runs a board can take, the organisation with the fewest runs on boards goes first.
- **Packages** are served only for the run the agent holds now, with `X-SAI-Package-SHA256`; the agent refuses a
  package without it or with a mismatch, archives with absolute / `..` / link entries, more than 4096 files or 512 MB
  unpacked, and package sources with absolute, `..`, computed (macro) includes, `#embed` or `.incbin`. Run ids from
  the server must match `[A-Za-z0-9][A-Za-z0-9_.:-]{0,63}` (they name the work folder). Server answers are read up to
  8 MB (JSON) / 256 MB (package). Every loop error backs off 2..60 s with jitter; a 4xx on a result is not retried.
  The systemd unit (install.sh) adds NoNewPrivileges, PrivateTmp and ProtectSystem=full.
- **VPC workers:** progress values and worker info are reduced to small scalars before storage (a cut JSON prefix
  used to make the task and the org's listings unreadable); malformed results and unexpected import errors end the
  task `failed` instead of leaving it running. The worker validates task ids (`vpct_<hex>`), bounds answers to 16 MB
  and backs off on any error.
- **Recordings:** a CSV upload over 200 MB is 413 (it used to be cut silently); CSV parser errors are 400; a CSV that
  fails validation leaves no recording row; at most 5000 spans per request, 20000 per recording, 1000 labels;
  a dataset cut from recordings is bounded to 100 M values before anything is allocated; a push racing a stop is
  refused under the capture's file lock.

## Verification (this repository's checks)

Measured in this repository's 4-core container (API, PostgreSQL 16 and the load generator on the same machine):

- **Test suite on PostgreSQL:** 359 passed, 36 skipped (SQLite-only: the v0.1 migration test), 0 failed, against a
  fresh UTF8 database; the same suite on SQLite as before.
- **Backup / restore drill:** passes on SQLite and on PostgreSQL (pg_dump -> new database -> pg_restore -> the
  platform boots on it, logs in, every dataset loads, row counts equal); a tampered file in the backup is refused
  before anything is written (`tests/test_production.py`).
- **Object storage:** a dataset written on one machine loads on another (local copy removed), a finished job's
  package and build come back on the API machine once (`tests/test_production.py`, S3 API via moto).
- **Load test, 20 users for 30 s, reads + 1 write per 50 requests:**

  | Layout | Requests | Throughput | Errors | p95 | p99 |
  |---|---|---|---|---|---|
  | SQLite, 1 API process | 4,524 | 150 req/s | 0 | 294 ms | 413 ms |
  | PostgreSQL, 4 API processes | 4,599 | 152 req/s | 0 | 220 ms | 300 ms |

  The machine (shared by server, database and load generator) is the limit at this size; a production API with its
  own cores and a managed database scales with API replicas. Per-request database connections were the next thing
  to profile: see *Connection pooling* below.
- **Connection pooling (December 2026).** Before, every `db.conn()` block opened a connection (PostgreSQL: a TCP
  connection and authentication, ~5 ms locally) and SQLite blocks ran one at a time per process under a lock;
  `auth.current` alone used three blocks per request. Now PostgreSQL connections come from a bounded pool per process
  (`psycopg_pool`, `SAI_PLATFORM_DB_POOL`, default 10; a dropped connection is replaced on checkout), SQLite uses one
  reusable connection per thread in WAL mode without the process lock (readers never wait; writers wait on SQLite's
  30 s busy timeout), and `auth.current` is one joined query (session + user + organisation). A block keeps its
  semantics: one transaction, committed at the end, rolled back on an exception; a block nested in another one of
  the same thread gets its own connection, as before. Same machine and settings as above, base `e2e8460` vs this
  change run back to back (the 4-core container was shared with other work, load average 2-8, so absolute numbers
  move between runs; the pairs are comparable):

  | Layout | Users | Throughput before → after | p50 `/api/me` | p50 `/api/jobs` | p95 all | p50 demo-dataset write |
  |---|---|---|---|---|---|---|
  | SQLite, 1 API process | 1 | 159 → 185 req/s | 2.8 → 1.5 ms | 2.9 → 1.6 ms | 22.6 → 24.1 ms | 26 → 24 ms |
  | PostgreSQL, 1 API process | 1 | 75 → 166 req/s | 10.1 → 1.9 ms | 10.9 → 1.9 ms | 21.4 → 25.7 ms | 34 → 25 ms |
  | SQLite, 1 API process | 20 | 148 → 153 req/s | 98 → 72 ms | 100 → 68 ms | 312 → 438 ms | 224 → 913 ms |
  | PostgreSQL, 1 API process | 20 | 117 → 142 req/s | 144 → 98 ms | 145 → 96 ms | 291 → 299 ms | 432 → 679 ms |
  | SQLite, 4 API processes | 20 | 246 → 272 req/s | 52 → 48 ms | 53 → 49 ms | 191 → 178 ms | 106 → 112 ms |

  (p95 "all" is dominated by `/api/datasets`, which reads every dataset's metadata file and grows with the demo
  writes, ~14 ms per request alone.) Light requests lose their database cost (PostgreSQL: 4 connections per
  `/api/me` before, one pooled checkout now). With 20 users on **one** API process the process is CPU (GIL) bound:
  requests that used to sleep on a connection or the SQLite lock now compete for the interpreter, so the CPU-heavy
  ones (synthetic dataset generation, the datasets listing) get a smaller share and wait longer while the light
  ones get faster; with 4 API processes (`uvicorn --workers 4`, the production layout) that effect disappears and
  everything is as fast or faster. Run several API processes per machine; size `SAI_PLATFORM_DB_POOL` so that
  processes x pool size (API and workers) stays under PostgreSQL's `max_connections`.
- **Concurrency stress (`tests/test_concurrency_stress.py`, every CI run, ~12 s):** 16 clients against a real
  uvicorn server for 8 s (sign-ins, reads, job creation with immediate read-back and cancel, the same
  recommendation question and board runs of one project from everyone at once). No 5xx, no "database is locked",
  no stale read of a just-committed row, and the PostgreSQL pool stays within `SAI_PLATFORM_DB_POOL` (run with a
  pool of 4 when `SAI_TEST_PG_URL` is set). Measured here: ~1,000 requests per run on SQLite, ~800 on PostgreSQL
  (pool 4/4 in use). **Found and fixed by it:** the one-at-a-time guards were check-then-create in two steps, so
  concurrent duplicates all passed (up to 6 open board runs of one project at once, several active jobs for one
  recommendation question, on both databases); they now run under the job-start lock (above).
- **Found and fixed by the load test:** several API processes starting at once on an empty install raced to create
  the default organisation and one crashed (stopping the whole server); start-up work now runs under
  `db.exclusive()` (a PostgreSQL advisory lock or a file lock), tested with four processes starting together.
- **Found and fixed by the PostgreSQL run:** text came back as bytes on a non-UTF8 database (now refused with a clear
  message); migrations were rolled back by an implicit transaction (now an explicit one on an autocommit connection).

## Scale and load testing (round 22)

Knobs (environment, per API or worker process):

| Variable | Default | What it does |
|---|---|---|
| `SAI_PLATFORM_DB_POOL` | 10 | PostgreSQL connections per process (max). Keep `processes x pool` below the server's `max_connections` (or use PgBouncer). |
| `SAI_PLATFORM_DB_POOL_MIN` | 2 | Connections opened at start (capped at the pool size). |
| `SAI_PLATFORM_DB_POOL_TIMEOUT` | 10 s | How long a request waits for a free connection. Then it gets **503 with `Retry-After`** (was a fixed 30 s, then a 500). |
| `SAI_PLATFORM_DB_POOL_MAX_IDLE` / `_MAX_LIFETIME` | 600 s / 3600 s | Idle connections above the minimum are closed; every connection is replaced after its lifetime (min 60 s). |
| `SAI_PLATFORM_DB_STATEMENT_TIMEOUT_MS` | 0 (off) | `statement_timeout` of pooled connections; a cancelled query answers 503. 30000 is a sensible value for API processes. |
| `SAI_PLATFORM_DB_RETRY_AFTER` | 2 s | `Retry-After` of every 503 caused by the database (pool exhausted, SQLite locked, statement timeout, connection lost). |
| `SAI_PLATFORM_API_THREADS` | 40 | Threads per API process for synchronous routes. More than the pool only queue on it. |

The `db_pool` block of `/api/admin/health` (and `db.pool_stats()`) now also reports `timeouts`, `wait_ms` and
`nested_connects` (unpooled connections opened by a `db.conn()` block inside another one).

Several uvicorn processes in one container (`uvicorn --workers N`) are fine: the app now sets TCP_NODELAY itself.
Before, each response on a kept-alive connection waited ~40 ms for the client's delayed ACK in that mode.

### Running the scale test

1. A scratch PostgreSQL 16 database (`CREATE DATABASE scale ENCODING 'UTF8' TEMPLATE template0`), then
   `SAI_PLATFORM_DB_URL=... SAI_PLATFORM_SECRET_KEY=<fernet key> SAI_PLATFORM_DATA=<scratch dir>`.
2. Seed it: `python tools/seed_scale.py seed --accounts accounts.csv` (defaults: 200 orgs, 2,000 users, 20,000
   datasets, 200,000 finished jobs with 1M log lines, 1,000 packages, 20,000 board runs, 200,000 usage events;
   about 10 s with COPY). Jobs are seeded finished, so no worker picks anything up.
3. Start the API with no in-process workers: `SAI_PLATFORM_INPROC_WORKERS=0 SAI_PLATFORM_SIM_BOARDS=0
   SAI_BIN=/nonexistent SAI_PLATFORM_RATE_LIMITS="login=100000/60,login_fail_ip=100000/900" uvicorn backend.app:app
   --workers 4` (every load-test user signs in from one address, so the sign-in limits are raised).
4. `python tools/load_test.py --url http://127.0.0.1:8000 --accounts accounts.csv --users 100 --seconds 60`
   (reports RPS, p50/p95/p99 and status codes per endpoint; 429 = rate limited, 503 = database busy).
5. Queue contention: `python tools/seed_scale.py claim-bench --workers 32 --jobs 2000` (add `--skip-locked` to
   measure the proposed `FOR UPDATE SKIP LOCKED` claim).

Measured on a shared 4-core machine (4 uvicorn workers, 100 users, 60 s, reads only, same seed):

| | RPS | p50 | p95 | p99 | errors |
|---|---|---|---|---|---|
| before round 22 | 129 | 690 ms | 1339 ms | 1741 ms | 0 |
| after | 400 | 206 ms | 484 ms | 701 ms | 0 |

Job claim, 32 workers / 2,000 queued jobs: current claim 149 claims/s, 3,145 lost races, p50 60 ms; with
`FOR UPDATE SKIP LOCKED` 1,506 claims/s, no lost races, p50 20 ms.

## List paging and the PostgreSQL job claim (round 22 follow-ups)

Job claim on PostgreSQL: one `UPDATE ... FOR UPDATE SKIP LOCKED` statement (SQLite keeps its select-then-update).
Fairness and `SAI_PLATFORM_ORG_MAX_RUNNING` are unchanged (priority, then the organisation with the fewest running
jobs, then age, over the 500 oldest claimable jobs); the cap stays exact under concurrent workers (claims of one
organisation are re-counted under an advisory lock and undone when over). `seed_scale.py claim-bench --workers 32
--jobs 2000` (PostgreSQL 16, 200,000 seeded jobs, same 4-core machine): 170 claims/s, 730 lost races, p50 128 ms
before; 440-470 claims/s, no lost races, p50 66-71 ms after. With tenants (50 organisations, cap 4, jobs finished as
claimed): 161 -> 286 jobs/s, the cap never exceeded.

List endpoints (new query parameters; the response shapes are unchanged, a missing parameter returns the first page):

| Endpoint | Paging | Cap |
|---|---|---|
| `GET /api/jobs` | `limit` (default 50), `before` + `before_id` (the last row's `created` / `id`), `status`, `kind` | 200 |
| `GET /api/packages` | `limit` (default 100), `offset` or `cursor` (= `next_cursor`); adds `next_offset`, `next_cursor`, `partial`, `counts` (per approval status, whole scope) | 100 |
| `GET /api/datasets` | `limit` (default 200), `offset`, `template_id` (filtered in the database) | 200 |
| `GET /api/admin/users` | `limit` (default 500), `offset`, `org_id` (platform admins); total in `X-Total-Count` | 1000 |

A package is a succeeded project with a `package.zip`: `/api/packages` examines at most 20,000 candidate projects
per request (`approvals.SCAN_MAX`); `partial: true` with a `next_cursor` means the page was cut there (keep
following `next_cursor`). Before, it read the 500 newest succeeded projects platform-wide and dropped those without
a package, so a platform admin saw 6 of 1,000 packages in the load test.

No query per row any more behind `/api/packages` (approval and names joined; the result JSON read for the page only),
`/api/boards/runs` and `/api/boards` (one SELECT), `/api/admin/orgs` (3 grouped queries) and `/api/admin/usage`
(4 queries with `metering.totals_many`). `boards.calibration()` is aggregated in the database (one row per
target:objective, same line as `np.polyfit`), `archlib.checks()` reads only the latest check per architecture and
board, and `/api/catalog` caches MACs / parameters per template body (keyed by its hash, so an edit is never stale).

Median latency, in-process, 200 organisations / 200,000 jobs / 20,000 datasets / 20,000 calibration and check rows
(`tools/seed_scale.py seed` plus those rows), before -> after:

| Endpoint | PostgreSQL 16 | SQLite |
|---|---|---|
| `/api/datasets` (platform admin) | 182 -> 8 ms (20,000 -> 200 rows) | 153 -> 9 ms |
| `/api/boards` | 91 -> 18 ms | 56 -> 35 ms |
| `/api/boards/runs` | 19 -> 4.5 ms | 6.3 -> 4.6 ms |
| `/api/architectures` | 109 -> 13 ms | 86 -> 8 ms |
| `/api/catalog` (71 templates) | 15 -> 10 ms | 16 -> 9 ms |
| `/api/admin/orgs` | 178 -> 6 ms | 14 -> 5 ms |
| `/api/admin/usage` | 260 -> 20 ms | 38 -> 21 ms |
| `/api/admin/users` | 15 -> 8 ms (2,001 -> 500 rows) | 12 -> 6 ms |
| `/api/packages` (organisation) | 16 -> 9 ms | 11 -> 12 ms |
| `/api/packages` (platform admin) | 45 ms (6 packages, wrong) -> 72 ms (100) | 419 ms (6) -> 344 ms (100) |

The platform-wide package scan sorts every succeeded project by `updated` (the seed has a package for 1 % of them,
the worst case). Migration 24 also carries `jobs_status_updated_i` on `jobs(status, updated)`, which serves this scan
and the stale-running-job reaper every worker runs; the timings above were measured before it was added.

## Dataset ingest and connectors (round 22)

- Datasets are written to `DATA_DIR/tmp/dsstage_<id>` and renamed into `datasets/` only when complete, then uploaded
  to object storage (meta.json last). A crash mid-write leaves only the staging folder (cleared by the retention
  sweep after a day); an object-storage outage while saving fails the import with a clear error and keeps nothing.
- Limits on uploaded files (`backend/data.py`): `MAX_CLASSES` 1000, `MAX_COLUMNS` 4096, CSV lines of at most 1 MB,
  zip/npz archives of at most `MAX_ZIP_MEMBERS` (200k) members, every `.npy` member header checked (count, bytes, no
  object dtype) whatever its name. CSV files are parsed incrementally into compact arrays (a staged file path can be
  passed instead of bytes). Long-format series uploads are capped at 256 MB (`MAX_SERIES_BYTES`).
- Downloads (URL import, connector objects) have a wall-clock deadline `SAI_PLATFORM_FETCH_DEADLINE` (default
  1800 s); connector listings and queries `SAI_PLATFORM_CONNECTOR_DEADLINE` (default 300 s). Listings are read up to
  16 MB. Addresses embedding a private IPv4 address (IPv4-mapped, 6to4, Teredo, NAT64) count as private.
- Connector errors never contain a stored secret (raw or URL-encoded). If `SAI_PLATFORM_SECRET_KEY` changes, the
  connection list still loads (`secrets_error`) and secrets can be re-entered.
- PostgreSQL imports use a server-side cursor (rows fetched in batches of 5000, stopped at the row limit or 256 MB);
  query results larger than `SAI_PLATFORM_INLINE_INGEST` are parsed by an `ingest` job.
- Synthetic demo data is capped at 32M raw values (`synth.MAX_VALUES`), physics data at 64M (`physics.MAX_VALUES`).
