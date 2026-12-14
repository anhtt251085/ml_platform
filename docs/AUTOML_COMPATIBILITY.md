# AutoML spec v1.0: compatibility with the SAI Platform and implementation status

Spec: [`AUTOML_SPEC_v1.0.md`](AUTOML_SPEC_v1.0.md) (stored as received). Engine: [`automl/`](../automl) — the
`sai-automl` package (`sai_automl`), installable on its own (`pip install ./automl[all]`, CLI `automl`), used
by the SaaS through [`backend/automl_bridge.py`](../backend/automl_bridge.py).

**How the spec maps to what existed before the engine.** The platform already had an *SAI-centred* training
pipeline: model types with three fixed sizes, a recommender that ranks architectures by SAI cost, preprocessing
fitted on the training split, recording-level splits, bit-exact INT8 evaluation and packaging. It was not an
AutoML research platform: no family / hyperparameter search, no nested development protocol, no sealed test
evaluator, no resumable trial store, no adapter contracts. Rather than bend the product pipeline, the AutoML
machinery is a separate engine; the platform consumes it (as the spec asks: "generalize the experiment machinery,
not the trained predictor"; "generic AutoML remains fully usable without SAI").

**Compiler-unsupported features.** Families the SAI compiler cannot lower are not forced into the MCU path. They
either run in the engine as research baselines (marked *not deployable yet*; the SaaS hides them unless the user
unticks "only families SAI can deploy") or are listed as *ongoing*. A hard resource constraint on a family SAI
cannot compile is never assumed to pass.

Legend: ★ built and tested · ◐ partly · ○ ongoing (not built) · — not applicable / deliberately excluded

## By spec section

| § | Requirement | Before (platform) | Now (engine) |
|---|---|---|---|
| 1 | CPU-only execution, single-GPU execution | CPU training | ★ CPU; ◐ CUDA device selection + recording (`execution.device`), not tested on a GPU here |
| 1 | Deterministic split manifests | seeded split, no manifest | ★ `splits.json` with per-partition / per-fold row hashes; same seed → same hash |
| 1 | Fold-local preprocessing | normalization fit on train split | ★ every learned transform per fold (impute, scale, category vocabulary, window scaling), state saved and tested |
| 1 | Classical, deep and pretrained adapters | deep (PyTorch spec nets) only | ★ classical + deep + custom (plugins, `adapter: "pkg.mod:Class"` in the study file); ◐ foundation: TabPFN (blocked until its licence is accepted, `TABPFN_TOKEN`), TabICL (blocked until installed), Chronos-Bolt zero-shot forecasting; never in `models: auto`, pretraining overlap marked unknown |
| 1 | Budgeted HPO | 3 sizes, optional 2-LR search | ★ defaults → random → Optuna TPE (conditional per family) → shortlist; trial / wall budgets, presets |
| 1 | Recovery after interruption | jobs re-queued from scratch | ★ trials persisted QUEUED, resumed under the same id, completed ones never re-run, TPE history replayed |
| 1 | Model comparison and failure reporting | per-size table | ★ leaderboard (feasible first, declared tie-breakers), SKIPPED / FAILED / PRUNED with reasons |
| 2 | NumPy / pandas / Arrow, scikit-learn, XGBoost / LightGBM / CatBoost, PyTorch, Optuna | NumPy, PyTorch | ★ NumPy core; scikit-learn, PyTorch, Optuna; ◐ XGBoost / LightGBM / CatBoost adapters exist, *blocked* until installed (`[boosting]` extra); ◐ Parquet / HDF5 loaders (optional `[io]`) |
| 2 | Ray Tune, SMAC3, CMA-ES, BoTorch, AutoGluon / FLAML / H2O, MLflow | — | ★ FLAML / AutoGluon (tabular), aeon ROCKET (sequences) and statsforecast (forecasting) as *benchmark baselines* (`automl bench`, blocked until installed); ○ Ray Tune, SMAC3, CMA-ES, BoTorch, H2O, MLflow |
| 3 | Orchestrator, immutable manifest, registry, search controller, scheduler, isolated workers, sealed evaluator | job queue | ★ all, single machine; heavy libraries imported only inside adapters |
| 3 | Registry fields (task, input_kind, supports_missing, …, search_space_version) | — | ★ plus `deploy.sai` (core / xmodels / none) |
| 3 | Adapter contract tests (shape, dtype, label order, save/load parity, unsupported rejection) | — | ★ for every registered candidate, or the candidate is reported *blocked* |
| 4 | Tabular classification / regression P0 families | — | ★ dummy, linear / logistic, elastic net, RF, ExtraTrees, HistGB, MLP; ◐ XGBoost / LightGBM / CatBoost (blocked until installed) |
| 4 | Sequence classification / regression / RUL P0 | TCN-family CNNs, LSTM/GRU via SAI front end | ★ window-feature trees / ridge, 1D CNN, TCN, GRU, LSTM, small Transformer |
| 4 | Forecasting, anomaly detection P0 | anomaly via autoencoder model types | ★ anomaly detection (robust z / MAD, PCA, Isolation Forest, one-class SVM, reconstruction AE; normal-only fit; event metrics); ★ forecasting (naive, seasonal naive, ETS / ARIMA, direct linear / tree models on scaled lags, MQ-RNN quantile GRU, Chronos-Bolt zero-shot) |
| 4 | Image, multimodal, NLP / detection / segmentation (P1 / P2) | thermal 2-D model type | ★ image classification, regression and anomaly detection on frames / spectrograms (`cnn2d` and the 2-D autoencoder -> SAI Core; classical models on frame features; PaDiM-style patch Gaussian); ★ spectrogram front end for 2-D models on 1-D signals (C front end on the MCU); ★ PatchCore / PaDiM on pretrained ResNet-18 features (research); ○ multimodal, NLP / detection / segmentation |
| 5 | CSV / Parquet / NumPy / HDF5 / plugins; schemas; manifests; quality checks | CSV, NPZ, WAV zip; quality report | ★ CSV, NPZ, host handle; ◐ Parquet / HDF5 (optional deps); ★ content hash, schema, duplicates, invalid targets, constant channels, time order, imbalance, identifier and target-proxy columns (errors block the study) |
| 5 | Forecast past / known-future covariates, static covariates, validity masks | — | ★ past and known-future covariates; ○ static covariates, validity masks |
| 5 | Feature engineering (lags, rolling, FFT, wavelets, …) | C front ends (MFCC, band energy) | ◐ window statistics + FFT band energies; ○ wavelets, cross-channel correlation, lags |
| 6 | IID / new machines / future / new domain / RUL / anomaly split scenarios | recording-level split | ★ stratified K-fold, GroupKFold, leave-group-out, rolling-origin with embargo, frozen holdout / group holdout / later interval / manifest; ○ leave-domain-out by declared condition |
| 6 | Split raw entities before windows; purge / embargo; fail closed | windows split by recording | ★ windows built after the split inside each entity; embargo for time splits; unsafe plans refused (tested with injected leakage) |
| 6 | Nested validation default | — | ◐ fixed inner folds + sealed holdout (declared); ○ full nested CV |
| 6 | Frozen selection manifest before the test; test opened once | — | ★ `selection_manifest.json` (config / split / data / model hashes, refit recipe, threshold policy); second evaluation refused |
| 6 | N-CMAPSS protocol | — | ◐ grouped RUL protocol, per-engine errors and the PHM08 score are in; ○ official N-CMAPSS manifests and condition-shift suites |
| 7 | Typed conditional spaces, forbidden combinations, versioning | — | ★ categorical / int / float / log / ordinal, `when` conditions (incl. task family), forbidden sets, digest per space |
| 7 | Stages: defaults → random → TPE → shortlist → refit; random as comparator | — | ★ |
| 7 | One pruning owner; pruned ≠ leaderboard | — | ★ ASHA (rungs on fold 0, same fidelity and cohort) or median pruning, engine-owned; pruned trials excluded |
| 7 | SMAC / GP BO / CMA-ES / BOHB / PBT / evolution / NAS / multi-objective | — | ★ multi-objective (Optuna MO-TPE / NSGA-II, Pareto front, declared knee pick); ★ freeze-thaw for deep candidates (probe, power-law curve extrapolation, resume from saved state); ★ warm start from a per-tenant portfolio of past winners; ★ NAS by regularized evolution over SAI Core operators (`nas1d`); ○ SMAC / GP BO / CMA-ES / BOHB / PBT / differentiable NAS |
| 7 | Constraints; feasible first; unknown never passes; declared tie-breakers | budgets on the selected plan | ★ |
| 8 | Isolated workers, thread quotas, timeouts kill the process tree, OOM classified | in-process workers | ★ subprocess per trial, `OMP/MKL/OPENBLAS` quotas, process-group kill, failure kinds recorded |
| 8 | Heartbeats, leases, atomic checkpoints, idempotent retry | job leases | ★ heartbeat file, atomic result write, coordinator lock; ○ multi-node (PostgreSQL) |
| 8 | GPU admission / VRAM checks, mixed precision | — | ○ ongoing |
| 9 | Classification / regression metrics, undefined = reason | accuracy, F1, R², AUC | ★ accuracy, balanced accuracy, macro F1, AUROC, log loss, Brier, confusion; MAE, RMSE, R², median AE, RUL score |
| 9 | Forecasting / anomaly metrics | — | ★ anomaly: event precision / recall / F1, false alarms per hour, detection delay, debounce, tolerance, point AUROC / AUPRC (no point-adjust); ★ forecasting: MASE, sMAPE, MAE / RMSE, pinball loss, interval coverage, error by horizon, rolling-origin backtests |
| 9 | Per-group, worst-group, bootstrap by group | per-class recall | ★ |
| 9 | Shift / robustness tests | physics augmentation (training) | ★ robustness suite on the sealed test; training with field variation (`augment`); declared robust selection basis (`robustness.select_on`) |
| 9 | Calibration, conformal, ensembles (OOF) | — | ★ temperature scaling, split-conformal + adaptive (ACI) intervals, conformal anomaly thresholds; ★ resource-aware ensembles (greedy forward selection on OOF predictions under the *combined* resources); ★ teacher → student distillation (teacher refitted per fold) |
| 10 | `runs/<study_id>/…` artefact layout, trial provenance, environment, git commit / dirty | job folder | ★ (JSON instead of Parquet for leaderboard / predictions: no pyarrow dependency in the core) |
| 10 | Replay within tolerance | rebuild is byte-identical (compiler) | ★ `automl replay` |
| 10 | Export after parity on held-out development inputs | ONNX QDQ + SAI package | ★ PyTorch → ONNX with onnxruntime parity check; ◐ classical → ONNX needs skl2onnx (not installed: native export) |
| 11 | YAML config, CLI, Python API | — | ★ `validate run status resume leaderboard freeze evaluate --sealed-test export replay report capabilities bench`; ★ Python estimator API (`from sai_automl import AutoML`) on arrays or data frames |
| 11 | Dashboard | — | ★ SaaS page *Research › AutoML* (studies, trials, leaderboard with SAI resources, freeze, sealed test, report) |
| 12 | Optional SAI profiler, evidence classes, unknown fails hard limits | SAI is the core of the platform | ★ `DeploymentProfiler` plugin; the SaaS registers `sai` (random-weight INT8 graph → SAI plan per board); evidence labels kept |
| 12 | Early cheap screening → compile shortlist → boards | plan search on every size | ★ every configuration pre-screened with SAI before training; ○ board runs of AutoML selections (they go through the project pipeline instead) |
| 13 | AMLB / TabArena / GIFT-Eval / UEA-UCR / N-CMAPSS / TSB-AD / NAS-Bench suites | MLPerf Tiny resource corpus | ★ `automl bench` (suite YAML, the offline builtin suite, or public suites: UCR / UEA with official splits, OpenML; same split and wall budget for every system; FLAML / AutoGluon adapters); ★ C-MAPSS (official split, last-cycle RMSE / PHM08), NAB anomaly, M4 (official horizon); ○ TSB-AD, N-CMAPSS, GIFT-Eval |
| 14 | Separate core / adapters / plugins / tests | — | ★ `automl/sai_automl/{config,data,protocol,preprocess,space,registry,trial,study,profiler,metrics,report,cli,adapters/}` |

## Acceptance gates

| Gate | Status | Evidence |
|---|---|---|
| A0 schema, invalid config rejection, deterministic manifests, injected leakage fails, fold-local verified | ★ | `tests/test_automl_engine.py` (config, manifest, 5 leakage injections, time split, fold-local, windows after split) |
| A1 every P0 adapter passes fit / predict / save / load or is explicitly blocked; failures in the report | ★ tabular + sequence + anomaly + forecasting | parametrized contract test over the registry |
| A2 three benchmark datasets per task vs external baselines | ◐ public suites for every task (UCR / UEA, OpenML, C-MAPSS, NAB, M4); external baselines only on tabular tasks; one or a few datasets per task so far | `tests/test_automl_next.py`, `tests/test_automl_round5.py`, `tests/test_automl_round6.py` |
| A3 interrupt / resume, no lost or duplicate trials, no test access by workers, timeouts | ★ (OOM classification untested without a GPU) | lifecycle + executor tests |
| A4 repeated seeds, replay, frozen selection before the test, test once | ★ (ensembles and calibration from OOF predictions included) | lifecycle test, `tests/test_automl_next.py` |
| A5 N-CMAPSS grouped protocol | ◐ protocol and metrics ready, dataset suite not added | — |
| A6 advanced optimizers, NAS, foundation models, SAI profiling parity | ◐ SAI and host profiling, freeze-thaw, foundation adapters (gated), evolutionary NAS; ○ differentiable NAS | `tests/test_automl_saas.py` (SAI-gated), `tests/test_automl_next.py`, `tests/test_automl_later.py` |

## SAI deployability of the engine's families

| Family | SAI path | Notes |
|---|---|---|
| cnn1d, tcn | SAI Core | TCN profiled as dilated convolutions (residual adds not modelled) |
| gru, lstm, transformer_small | SAI front end (XModels) | causal deployment keeps them unidirectional / masked |
| mlp, linear, elastic_net on tabular inputs | SAI Core (fully connected) | profiled; a project from them needs a tabular model type (ongoing) |
| any family on *window features* | none yet | the features are computed in Python; an MCU feature extractor is ongoing |
| random forest, extra trees, HistGB, XGBoost, LightGBM, CatBoost | none yet | tree ensembles have no SAI lowering (ongoing) |
| everything in the *ongoing* registry list | as listed in `automl capabilities` | — |

A frozen selection with a SAI path becomes a normal platform project (*Build it with SAI*): the architecture is
trained again by the product pipeline, compiled, verified bit-exactly and packaged.

## Input and configuration limits (round 21, multi-tenant hosts)

Bad data and bad configs are rejected before any split or trial, with a typed error (`config.ConfigError` listing
every problem, `data.DataError`, or `StudyError` naming the failed data checks):

- Config: unknown keys at the top level and in `data`, `protocol`, `search`, `execution`, `selection` are errors
  (with a "did you mean" hint); every numeric field is type- and range-checked (booleans are not integers, NaN / inf
  are refused). Upper bounds: `search.max_trials` 10,000, `max_wall_seconds` / `total_seconds` 30 days,
  `trial_timeout_seconds` 7 days, `execution.cpu_threads_per_trial` / `parallel_trials` 64; a host lowers them
  with `SAI_AUTOML_MAX_TRIALS`, `SAI_AUTOML_MAX_WALL_SECONDS`, `SAI_AUTOML_MAX_TRIAL_SECONDS`,
  `SAI_AUTOML_MAX_THREADS`, `SAI_AUTOML_MAX_PARALLEL`. `search.pin` values must lie inside the candidate's space.
- Paths: `config.validate(cfg, data_root=...)`, `config.load(path, data_root=...)` and `data.load(cfg, root=...)`
  (or `SAI_AUTOML_DATA_ROOT`) keep `data.path` / `protocol.split_manifest` inside the tenant's data directory
  (`..` and symlinks resolved); only regular files are opened.
- Imports from configs (`robustness.extra`): never from `os`, `sys`, `subprocess`, `builtins`, ... and only plain
  Python functions; `SAI_AUTOML_ALLOWED_IMPORTS` (comma-separated module prefixes) restricts them further.
- Data size: `SAI_AUTOML_MAX_FILE_BYTES` (2 GiB, also the uncompressed size of an `.npz`), `SAI_AUTOML_MAX_CSV_BYTES`
  (512 MiB), `SAI_AUTOML_MAX_ROWS` (5M), `SAI_AUTOML_MAX_COLUMNS` (10k), `SAI_AUTOML_MAX_VALUES` (500M), checked from
  file metadata before a full read where the format allows it.
- Data checks that block a study: fewer than 10 examples, a constant regression target, more classes than half the
  examples (an identifier or a continuous target), mismatched lengths of X / y / groups / feature names / columns,
  ragged windows, label indices outside the declared classes, an entity shorter than the window, non-finite time
  values, negative or non-finite weights. +-inf feature values are treated as missing (imputed). A class with one
  example is a warning (`rare_classes`).
- Metrics never return NaN / inf: NaN probability rows score as uniform (`non_finite_predictions` counts them),
  regression metrics with non-finite predictions are `{"value": None, "reason": ...}` (the trial fails with that
  reason instead of ranking NaN).

## Round 21: model adapters under degenerate data and library drift

- Classical families: a fold whose training part holds one class uses the constant prior predictor (noted in the
  trial's `fit.notes`); labels with a class absent from the fold are re-encoded for libraries that need 0..k-1
  (XGBoost); MLP early stopping is switched off when no stratified validation split exists. Estimators are built
  with only the keyword arguments the installed library accepts; any dropped argument is listed in `fit.notes`
  (sklearn 1.10 removed `LogisticRegression(penalty=...)`; tested on sklearn 1.9, numpy 2.3, torch 2.15).
- Deep, autoencoder and MQ-RNN training stops with `FloatingPointError` on a non-finite training loss (the trial
  fails with that reason; no NaN model is kept); a QAT fine-tune that diverges restores the pre-QAT weights.
  Epochs stop at the wall-clock budget between batches. `cnn1d` refuses windows shorter than its pools need.
- Checkpoints and the freeze-thaw resume state load with `torch.load(weights_only=True, map_location="cpu")`.
- Pretrained / foundation weights: offline (`SAI_AUTOML_OFFLINE` / `HF_HUB_OFFLINE`) or a failed download is an
  `Unsupported("blocked: ...")` reason; the ResNet-18 cache is written atomically and a corrupt copy is refetched.
- Forecasting: `forecast.season` is bounded (2..10000); `seasonal_naive` with less than a season of history falls
  back to naive (counted). The C export escapes the model name into a C string literal, bounds the season and
  bounds the host compile and test with timeouts.
