# SAI Platform (v1.2)

[![tests](https://github.com/anhtt251085/ml_platform/actions/workflows/tests.yml/badge.svg)](https://github.com/anhtt251085/ml_platform/actions/workflows/tests.yml)

A web platform on top of the SAI compiler. A customer picks a **model type** from the model pool, brings
**data**, picks **boards and a goal**, and the platform does the rest:

```
data → train 3 sizes → INT8 (PTQ, QAT when needed) → SAI plan search on every board → pick model+plan
     → sai compile + sai verify → bit-exact accuracy of the deployed C → package.zip → (board farm run)
```

Researchers design new model types in **Model Studio** (layer builder restricted to SAI's operators, live
shapes/MACs, a one-click **SAI fit check** on every board) and publish them to the pool. **Plan Explorer**
analyses any INT8 `.onnx` / `.tflite`. **Board Farm** queues hardware-in-the-loop runs on lab agents (simulated
boards today) and calibrates latency from real measurements.

## Run with Docker (SaaS or on-prem)

```bash
export SAI_PLATFORM_ADMIN_PASSWORD='choose-a-strong-one'
SAI_REPO=/path/to/sai-compiler-checkout docker compose up -d --build     # http://localhost:8000
```

* The image contains no SAI compiler code: the checkout is mounted read-only at run time and the compiler runs in
  place from it (`bin/sai`).
* Roles (every organisation): **engineer** (projects, datasets, jobs, board runs; no research pages),
  **researcher** (+ Model Studio, Plan Explorer), **manager** (+ approves compiled-package downloads, never their
  own request), **admin** (everything in the organisation, Admin console). Admins of the SAI organisation are the
  platform admins. The compiled package (`package.zip`), the model (`model.onnx`) and the report (`report.json`) download
  only after a manager's approval (Compiled packages page); the model card stays freely downloadable.
* `SAI_PLATFORM_MODE=multi` (default): multi-tenant SaaS. SAI admins create customer organisations and invite users
  (no public sign-up).
* `SAI_PLATFORM_MODE=single SAI_PLATFORM_ORG_NAME="Acme"`: one customer per install (on-prem / customer VPC).
* Put it behind a TLS-terminating proxy: with `SAI_PLATFORM_COOKIE_SECURE=auto` (default) session cookies are
  Secure and HSTS is sent whenever the request arrives over HTTPS (uvicorn runs with `--proxy-headers`; set
  `FORWARDED_ALLOW_IPS` to the proxy's address), while plain-http localhost keeps working.
* Large dataset uploads (over `SAI_PLATFORM_INLINE_INGEST`, 16 MB) are streamed to disk and imported by a worker
  in the background; the cap is `SAI_PLATFORM_MAX_UPLOAD` (2 GB).
* Storage retention: finished projects keep their package, model, report and build; intermediates go when a job
  ends; an hourly sweep removes uploads after `SAI_PLATFORM_UPLOAD_TTL_DAYS` (7) and board builds / failed job
  folders after `SAI_PLATFORM_RETENTION_DAYS` (30). Admin → Job queue → Clean up now.
* The image pins the toolchains: Arm GNU (Debian) and **xPack `riscv-none-elf-gcc` 13.2.0-2** (checksummed), the
  toolchain SAI's MD6605 measurements use. Behind a TLS-inspecting proxy add
  `--secret id=extra_ca,src=proxy-ca.crt` to `docker build`.
* Jobs run in the `worker` service (`python -m backend.worker`); scale it with `docker compose up --scale worker=N`.

## SAI compiler branches and plugins

The platform runs SAI in place from `SAI_REPO` (never installed or copied): `bin/sai` (Core), `bin/sai-front` (the
unified front end; Core for CNNs, the XModels backend for LSTM / GRU / RNN / attention / LayerNorm) and
`bin/sai-multimodel` (several models on one board, one shared workspace). Sequence models and multi-model builds
need `SAI_REPO` on the SAI repository's **`product/sai-unified`** branch and `pip install -r
requirements-sai-plugins.txt` (TensorFlow, Keras, PyYAML). Without them the platform keeps working with SAI Core and
says what is missing. Both plugins describe their own output as EVALUATION_ONLY (not qualified, no board run yet),
so those packages are marked evaluation-only.

## Quick start (development)

```bash
python -m venv venv && . venv/bin/activate
pip install -r requirements.txt
export SAI_REPO=/path/to/sai-compiler-checkout  # the SAI compiler runs in place from its own checkout (bin/sai);
                                                 # nothing is installed or copied from it
# optional MCU toolchains (exact flash + proven stack):
#   Arm:   apt install gcc-arm-none-eabi libnewlib-arm-none-eabi
#   RV32:  export SAI_MD6605_GCC=/opt/xpack/.../bin/riscv-none-elf-gcc   (xPack 13.2.0-2; the Ubuntu-picolibc
#          shim in toolchains/ is dev-only: it links, but gives no proven stack bound)
export SAI_PLATFORM_ADMIN_PASSWORD='dev-password-1'   # first start creates admin@sai.local
./run.sh                                         # http://localhost:8000
```

Tests: `SAI_PLATFORM_DATA=$(mktemp -d) pytest -q tests` (21 tests, about 25 s, the end-to-end one included;
without the `sai` CLI the 3 compiler tests skip).

CI (`.github/workflows/tests.yml`, public) runs on pull requests (not drafts, not documentation-only changes) and
by hand (*Actions → tests → Run workflow*), not on every push, and **never checks out, installs
or downloads the SAI compiler**:
* **unit**: Python tests; SAI-dependent tests skip.
* **toolchains**: the same with the Arm and RISC-V toolchains and QEMU (firmware ports, C front ends).
* **docker**: builds the image, checks it starts, and checks it contains no SAI code.

The SAI-dependent tests and the pool x board regression run on a machine with the SAI checkout:
`SAI_REPO=/path/to/sai-compiler-checkout tools/full_check.sh` (it also confirms the checkout was left untouched).
In CI, `.github/workflows/sai-selfhosted.yml` runs the whole suite with SAI + QEMU on a private self-hosted runner
that holds the SAI checkout (trusted branches only, never fork pull requests; a redacted JUnit report is the only
upload): see [docs/CI_SAI_RUNNER.md](docs/CI_SAI_RUNNER.md).

## Layout

| Path | What |
|---|---|
| `backend/app.py` | FastAPI: auth, admin, catalog, datasets, projects, jobs, studio, explorer, boards, agent API, UI |
| `backend/auth.py` | Orgs, users, roles, sessions, agent tokens, audit log, usage metering |
| `backend/worker.py` | Standalone job worker (DB-backed queue) |
| `frontends/` + `backend/features.py` | C feature front ends (MFCC, band energy) and their Python binding |
| `harness/` + `backend/hil.py` | HIL harness firmware, board ports, QEMU runner |
| `backend/trainer.py` | Training (settings in `TRAIN_DEFAULTS`: optimizer, LR and schedule, batch, early stopping, clip, label smoothing, seed, QAT), per-epoch metrics for the live monitor |
| Model editor (wizard) | Any size, library architecture or recommendation as a baseline: add / remove / reorder layers, edit parameters, live check on your data (`/api/models/preview`), SAI fit check (`/api/models/fitcheck`), trained as a custom variant |
| `backend/archlib.py` | Architecture library: 32 built-in SAI-verified architectures (see docs/ARCHITECTURE_RESEARCH.md) (1-D, 2-D, dense, autoencoder) plus custom ones; compatibility with real data; SAI verification per board |
| `backend/seqfront.py` | Sequence models (LSTM / GRU / RNN / attention): float ONNX -> SAI's front end (`bin/sai-front`, XModels backend) per board, plan rows, host bit-exact run of the generated C |
| `backend/multimodel.py` | Several projects on one board: workload manifest -> `bin/sai-multimodel eval-bundle`, shared vs side-by-side RAM |
| `backend/approvals.py` | Compiled packages and their release approval (request → manager approves/rejects → download; revoke; audited) |
| `backend/recommend.py` | Architecture recommender: data profile → rules → candidates → exact SAI cost per board → pick for the goal |
| `backend/regression.py` | Nightly pool x boards regression |
| `Dockerfile`, `docker-compose.yml` | Image with SAI + pinned toolchains; API + worker services |
| `backend/pipeline.py` | Job orchestration: train / fitcheck / analyze, packaging, model card, `sai_app.h` |
| `backend/sai_engine.py` | The only door into SAI: `sai estimate/explore/compile/verify/inspect`; budgets, goals, latency labels |
| `backend/archspec.py` | JSON architecture specs restricted to SAI ops; torch model; BN folding; fake-quant for QAT |
| `backend/qexport.py` | Calibration and QDQ ONNX export in the exact form SAI's ONNX front end imports |
| `backend/exact_eval.py` + `runner_c/` | Host build + C batch runner: accuracy of the deployed program, bit-exact |
| `backend/trainer.py` | Training (classification / regression / anomaly autoencoder), metrics, QAT fine-tune |
| `backend/qat_rule.py` | When a project size gets the QAT fine-tune and whether it is kept: the AutoML engine's hold-out-aware rule (`sai_automl.trial`), decided on the validation split, recorded per size in the job result |
| `backend/catalog.py`, `synth.py` | 11 built-in model types and their synthetic demo data generators |
| `backend/data.py` | CSV (windowed per segment) / NPZ / HTTPS ingestion |
| `backend/boards.py` | Board registry, HIL queue, calibration fit, simulated lab agent |
| `agent/board_agent.py` | Reference lab agent for real boards (driver interface; pyOCD/J-Link stubs) |
| `frontend/` | Dependency-free SPA |
| `docs/` | Brainstorm, implementation plan, board agent protocol |

## AutoML engine (`automl/`, package `sai-automl`)

A separate, installable engine implementing the P0 core of [`docs/AUTOML_SPEC_v1.0.md`](docs/AUTOML_SPEC_v1.0.md):
validated study configs, leakage-checked grouped / time splits (windows cut after the split), fold-local
preprocessing, a candidate registry with contract-tested adapters (scikit-learn, boosting when installed, PyTorch
1D CNN / TCN / GRU / LSTM / Transformer), defaults → random → Optuna TPE → shortlist across seeds, a resumable
SQLite trial store with subprocess workers, a frozen selection and a sealed test opened once, ONNX export with
parity checks, replay, and a CLI (`automl run | resume | freeze | evaluate --sealed-test | export | replay`).
The SaaS runs it as the `automl` job (*Research › AutoML*), profiles the shortlist with SAI through the
`DeploymentProfiler` plugin, and turns a SAI-deployable winner into a normal project. Families SAI cannot lower
run as research baselines or are tracked as ongoing: see [`docs/AUTOML_COMPATIBILITY.md`](docs/AUTOML_COMPATIBILITY.md).

## Honesty rules the platform follows

* Every number carries an evidence label. SAI's labels (`static_exact`, `linked_exact`, `proven_upper_bound`,
  `measured`, `estimate`) pass through unchanged. The platform adds `sai_cost_model`, `heuristic`, `calibrated`.
* Latency is a planning number until a real board measures the build. Simulated board runs are flagged and never
  enter calibration.
* Synthetic demo data is labelled as synthetic in the dataset, the job page and the model card.

## Preprocessing & datasets (v1.1)

* **Preprocess step** in the wizard (between Data and Board & goal), with a live before/after preview:
  channel selection, decimation (block average), per-window mean removal — run by the same C
  (`frontends/sai_prep.c`) in training and on the MCU — then per-channel normalization (z-score, robust,
  min-max, none) fit on the train split, optional clipping, training-only augmentation (gain, noise, time shift),
  class weights and split ratios / unit (recording or window).
* Packages ship `sai_app_prepare.h` + `sai_prep.[ch]`: raw window in, the model's exact int8 input out — tested
  bit-for-bit against the training path.
* **Datasets** pages: every dataset of the organisation with licence, shape, recordings and quality; a detail page
  with class and channel statistics, a sample browser per class, usage, delete, and "Use in a new project".

## Commercial (M6)

* **Plans**: Free (pool, fit check, estimates; 3 projects/month, no packages, no board farm), Standard (packages,
  emulated board farm), Professional (physical boards with measured latency, priority queue). Quotas are enforced
  (HTTP 402 with the reason); Plan & usage page per organisation. Prices are quoted by SAI, not in the software.
* **Deployment rights** per organisation (none / royalty / buyout, set by SAI admins): without them — or with
  data not licensed for commercial use — packages are evaluation-only.
* **Signed packages**: every `package.zip` carries `SIGNATURE.json` (SHA-256 of every file + Ed25519 signature);
  `tools/verify_package.py` + `/api/signing/public-key` detect any modification. Key: `SAI_PLATFORM_SIGNING_KEY`
  (PEM) or generated on first start.
* **White-label**: org admins set product name, accent colour and logo letters; installs set `SAI_PLATFORM_BRAND`.

## Model pool program (M5)

* **First real-data model**: activity recognition on UCI HAR (CC BY 4.0), split by subject — 95.4 % bit-exact on
  held-out people with a 746-parameter model in 1.7 KB RAM / 5.4 KB flash on Cortex-M7
  ([model card](docs/model_cards/har-imu_uci-har.md), importer `tools/import_uci_har.py`).
* **Leaderboard** on the Model pool page: pool-benchmark projects (SAI research only) per model type, real data
  ranked before synthetic, linked to full reports.
* **Template versioning**: published versions, history, deprecation; every report records the template version.
* Status of the six production model types and their data/licences: `docs/POOL_PROGRAM.md`.

## Board farm (M4)

* **HIL harness firmware** (`harness/`): bare-metal C + startup + linker scripts per board, linked with the SAI
  package library using SAI's own target flags; prints outputs, cycles (median of 31) and painted stack.
* **Emulated lab out of the box**: with QEMU installed the platform runs two in-process boards — Cortex-M7
  (MPS2-AN500) and RV32IMAFC (virt) — executing the real firmware; outputs are checked bit-exactly, cycles are
  labelled emulated. A board run for another target compiles the model for that target on demand.
* **Physical boards**: NUCLEO-H753ZI (PLL1 at 480 MHz on rev V / 400 MHz on rev Y, caches on, USART3 + DWT) and
  MD6605 EVB ports link in CI; the harness reports the clock it ran at and only reference-clock runs calibrate; lab agent drivers for pyOCD
  and J-Link, uhubctl power cycling, health reporting, quarantine after 3 failures.
* **Nightly regression** of the whole pool on every board (`python -m backend.regression`, or `tools/full_check.sh` on a machine with the SAI checkout).
* Protocol and ports: `docs/BOARD_AGENT_PROTOCOL.md`.

## Compiler integration (M3)

* **Explored plans become candidates**: the Pareto frontier (workspace vs SAI rank) of `sai explore` is built
  with `sai compile --plan NAME --candidate-id ID`, so intermediate RAM/latency trade-offs get exact flash and a
  proven stack bound and can be selected; rebuilds replay the same plan.
* **Certificate re-check**: every package's memory certificate is re-derived by `sai certify --check`.
* **`measured` evidence**: a real board-farm run stores cycles per `target:plan_digest`; every later plan search
  that produces the same program shows that measurement instead of an estimate.
* **SAI contract tests** (`tests/test_sai_contract.py`) pin the JSON fields and schema versions the platform reads;
  newer schemas surface as compatibility warnings on the Compiler & targets page.

## Data & training (M2)

* **C feature front ends** (`frontends/sai_features.[ch]`): MFCC and log band energies in portable C (no heap,
  ~1.6 KB on Cortex-M7). Training calls the same C through ctypes, so train and deploy features are identical;
  packages ship the sources plus `sai_frontend_config.h` with the exact parameters. Keyword spotting takes raw
  16 kHz WAV, vibration anomaly takes raw accelerometer windows.
* **Uploads**: CSV with a column-mapping step (label / recording / time / channels), NPZ, ZIP of `<label>/*.wav`.
* **Recording-level splits**: windows of one recording never straddle train and test (CSV segment, WAV speaker,
  NPZ `groups`); the job page states the split used.
* **Data quality report**: duplicates (and duplicates across recordings), clipping, recordings per class,
  sample-period jitter from the time column.
* **Licences**: every dataset records one; non-commercial, research-only, unknown and synthetic data produce
  *evaluation-only* packages (marker file, `#warning`, model card).
* **Pool base weights**: researchers train base weights per model type; customers fine-tune from them.
* **Learning-rate search** (optional) and CUDA training when a GPU worker has one.

## Security model

* Sign-in with email + password (scrypt); sessions are random tokens stored as SHA-256; HttpOnly cookie or bearer.
* Roles: `platform_admin`, `researcher`, `lab` (SAI staff), `org_admin`, `member` (customers).
* Every dataset, project, job, download and board run is scoped to the caller's organisation (other orgs get 404).
* Lab agents use per-agent tokens created in Admin → Lab agents (shown once, stored hashed, revocable).
* Audit log of sign-ins, uploads, projects, downloads, admin actions; usage metering per org.
* Reproducibility: every package records SAI version, toolchain and digests, dataset SHA-256, seeds;
  "Rebuild & compare" proves the package rebuilds byte for byte.
* URL ingest only reaches public HTTPS addresses (resolved and pinned, no redirects); uploads are streamed with a
  cap and NPZ sizes are checked before decompression; non-finite values are refused.
* Lab agents can only act on runs claimed on their own boards; outputs are always compared server side; runs
  have a lease; only physical boards at SAI's reference clock produce `measured` evidence and calibration.
* CSP and security headers; login throttling; password change signs out other sessions; 500s return a reference
  id, not internals; failed `sai verify` / `sai certify --check` fail the job.

## Known limitations

SQLite (one host; Postgres is a later swap of `db.conn`), local file storage, CPU training, one input/one output
models; physical boards need a lab agent (the emulated lab runs without one). See `docs/IMPLEMENTATION_PLAN.md`.

## License

Copyright (c) 2026 TLA Lab. All rights reserved. This is proprietary software, not open source: see
[LICENSE](LICENSE). No use, copying, modification or distribution is permitted without a written agreement
with TLA Lab.
