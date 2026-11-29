# AutoML Research Platform — Technical Specification v1.0

**Status:** proposed implementation contract; not an implemented or benchmarked system.  
**Research snapshot:** November 2026.  
**Primary use:** local-first internal research, reproducible baselines and experimental automation.  
**Design principle:** generalize the experiment machinery, not the trained predictor.

## 1. Goals and non-goals

The platform accepts a dataset, a prediction task, an evaluation protocol, a search space and a resource budget. It trains or evaluates compatible candidates, selects models using development evidence, and produces reproducible artifacts and an independently evaluated final report. It must accommodate custom research models without changing the core.

MUST: CPU-only execution; single NVIDIA GPU execution; deterministic split manifests; fold-local preprocessing; classical, deep and pretrained model adapters; budgeted HPO; recovery after interruption; model comparison and failure reporting. No mandatory cloud service. No assumption of cross-domain transfer. No automatic test-set optimization. No claim that every model supports every task.

P0 is a useful internal baseline, P1 expands leading methods, P2 adds specialized modalities. All are part of the target design; only tested capabilities may be marked supported. Do not build a generic SaaS, autonomous experiment-generating agent, or proprietary foundation model in P0.

## 2. Technology decisions and comparative research

| Layer | Default | Additional adapters / alternatives | Rationale |
|---|---|---|---|
| Numerical data | NumPy, pandas or Polars, Arrow/Parquet | DuckDB | Efficient local IO, explicit schemas |
| ML | scikit-learn, XGBoost, LightGBM, CatBoost | H2O via isolated worker | Strong cheap baselines |
| Deep learning | PyTorch | Lightning optional; external frameworks isolated | Custom architecture support |
| HPO | Optuna TPE + random | SMAC3, CMA-ES, GP BO, NSGA-II/III, qNEHVI via BoTorch | Conditional and multi-objective search |
| Execution | local subprocess executor | Ray Tune, optional multi-node workers | Start simple, scale without changing trial contract |
| Multi-fidelity | ASHA in Ray or one Optuna pruner | Hyperband, BOHB, median, successive halving | Avoid wasted trials |
| External AutoML | AutoGluon, FLAML | H2O AutoML, auto-sklearn if compatible | Independent comparative baselines |
| NAS | discrete configurable graph search | regularized evolution, NASLib, NATS-Bench; differentiable/one-shot optional | Avoid expensive unvalidated architecture search |
| Tracking | SQLite metadata + filesystem artifacts | MLflow adapter | Local-first; optional shared tracking |
| Deployment | native checkpoints, ONNX when supported | TorchScript/export, SAI optional | Export verified, not assumed |

AutoGluon offers statistical, tabular, deep and pretrained forecasting plus ensembles [R1]. Optuna provides samplers and pruning [R2]; Ray Tune adds distributed scheduling, ASHA, BOHB and PBT [R3]. FLAML emphasizes cost efficiency [R4]; H2O offers classical models and stacking [R5]. SMAC supports Bayesian configuration [R6]. Do not bundle every dependency in one environment. Verify current upstream compatibility and licenses at adapter registration, pin versions and model weight hashes. A research-only license is not necessarily suitable for internal business use.

## 3. Architecture and interfaces

```
CLI / Python API / optional dashboard
  -> Experiment orchestrator + immutable study manifest
  -> Dataset registry -> Split planner -> Fold-local pipeline
  -> Candidate registry -> Search controller -> Trial scheduler
  -> Isolated training/evaluation workers -> Artifact store
  -> Selection / calibration / ensemble -> Sealed test evaluator
  -> Report / export / optional deployment profiler
```

Core never imports heavyweight model libraries at module import. Registry contains `task`, `input_kind`, `supports_missing`, `supports_multivariate`, `fit_mode`, `prediction_type`, `resource_capabilities`, `license_status`, `version`, `adapter_entrypoint`, `search_space_version`. Incompatible candidates produce a SKIPPED reason rather than a hidden fallback.

Proposed protocols:

```python
class ModelAdapter(Protocol):
    def fit(self, train, valid, config, budget, callbacks): ...
    def predict(self, data, *, output_kind): ...
    def save(self, path): ...
    def load(self, path): ...

class TaskAdapter(Protocol):
    def validate_schema(self, dataset): ...
    def build_examples(self, partition, config): ...
    def metrics(self, truth, prediction, context): ...

class SearchBackend(Protocol):
    def ask(self, study_state): ...
    def tell(self, trial_id, result): ...

class Executor(Protocol):
    def submit(self, trial_spec): ...
    def cancel(self, trial_id): ...
    def recover(self, study_id): ...
```

`valid` means inner development validation only. Workers never receive test targets. Fit/predict use immutable data handles, explicit seeds, and typed predictions (scores, probabilities, point forecasts, quantiles or embeddings). Trial callbacks report step, budget consumed, fold, metric, checkpoint and resource data. Adapter contract tests must check shape, dtype, alignment, label ordering, save/load parity and unsupported capability rejection.

## 4. Task and model coverage

| Task | P0 mandatory families | P1/P2 extension candidates |
|---|---|---|
| Tabular classification/regression | dummy, linear/logistic, elastic net, RF, ExtraTrees, HistGB, XGBoost, LightGBM, CatBoost, MLP | SVM, kNN, GAM/EBM, FT-Transformer, RealMLP, TabM, TabPFN, TabICL, TabDPT |
| Sequence classification/regression/RUL | feature-based trees, ridge, 1D CNN, TCN, GRU, LSTM, small Transformer | ROCKET/MiniROCKET, InceptionTime, ResNet1D, CNN-RNN hybrid, state-space models, pretrained encoders |
| Forecasting | last/seasonal naive, ETS, ARIMA, lagged tree regression, direct/recursive forecasting, DeepAR or equivalent | TFT, N-BEATS/N-HiTS, DLinear, PatchTST, iTransformer, Chronos-2, TimesFM, Moirai, Granite TTM, Toto, TiRex |
| Anomaly detection | robust z/MAD, PCA, Isolation Forest, one-class SVM, reconstruction AE | LOF, matrix profile, USAD, TranAD, TSPulse, MOMENT, deep SVDD |
| Image classification (P1) | linear probe, small CNN, ResNet, MobileNet, EfficientNet | ConvNeXt, ViT, pretrained DINO-style embeddings |
| Image anomaly (P1) | feature distance / reconstruction | PatchCore, PaDiM, EfficientAD |
| Multimodal (P1/P2) | late fusion, feature concatenation | learned cross-attention and joint encoders |
| NLP / detection / segmentation (P2) | task-specific adapter contract | pretrained transformers, detector and segmenter families |

Foundation models are optional, versioned candidates; verify model card, checkpoint license, context limits, covariate support, pretraining overlap and hardware requirements. Evaluate zero-shot, frozen-feature and fine-tuned methods separately. Forecasting weights are not assumed to support RUL or anomaly detection. TabArena and TALENT provide modern tabular candidate inventories [R7,R8]; Chronos and AutoGluon document current forecasting options [R1,R9].

## 5. Data and preprocessing contract

Support CSV, Parquet, NumPy, HDF5 and custom loader plugins. Tabular schema: target, feature types, categories, missing policy, group IDs, timestamps and optional sample weights. Sequence schema: `entity_id`, `run_id`, timestamp or cycle, channels, validity mask, labels, operating-condition metadata, optional static covariates, units, sampling rates. Forecast schema separates past-only and known-future covariates. Image schema records path, label, entity/group and augmentation policy.

Every dataset gets a content manifest, schema version, provenance, checksum, permissions and immutable split IDs. Detect duplicate/near-duplicate records, invalid targets, constant channels, time ordering, missingness, class imbalance and identifiers that proxy targets. Explicitly reject unsafe split plans. Fit imputation, scaling, feature selection, categorical encoding, oversampling, augmentation and target transforms on training partitions only. Feature engineering may include lags, rolling statistics, FFT/STFT, wavelets, spectral energy, time-domain statistics, cross-channel correlations; causal windows only where deployment is causal. Cache by dataset hash + fold + pipeline config + code version. Never share learned transformations across folds.

## 6. Evaluation and leakage policy (mandatory)

| Deployment scenario | Development split | Final test |
|---|---|---|
| IID tabular | stratified K-fold / K-fold | frozen holdout |
| New machines | GroupKFold or leave-one-group-out | disjoint machine IDs |
| Future on known machines | rolling-origin / blocked chronological | later interval |
| New domain/operating condition | leave-domain-out | held-out domain |
| RUL | grouped by engine and run; windows built after split | unseen engines and/or declared condition shift |
| Anomaly | time/group splits; normal-only fit where appropriate | frozen normal + fault periods |

Default nested validation when estimating model-selection performance; cheaper fixed inner development and final holdout permissible if explicitly declared. Split raw entities before overlapping windows; purge/embargo according to lookback, horizon and shared raw observation dependencies. No future values, lifetime summaries, full-run normalization or future fault onset information as features unless available at deployment. Group weighting explicit (macro machine or sample weighted). For few machines report per-entity results rather than claiming robust population estimates. If no meaningful split is possible, fail closed.

N-CMAPSS benchmark: use official dataset partitions if appropriate to the claimed scenario, otherwise publish explicit engine/run manifests. Distinguish within-domain, unseen-engine and shifted-condition experiments. No assumption that the same engine IDs or degradation regimes are comparable across subsets. Report RUL RMSE, MAE, asymmetric score with exact formula, per-engine error, early/late life error; fit clipping/scaling rules only on development data. Evaluate chronological availability and censoring. Do not silently mix window-based and engine-based scores.

Final test evaluator requires frozen selection manifest (config hashes, seeds, checkpoints or predetermined refit recipe, ensemble weights, threshold/calibration policy). Test set is opened only by evaluator; later changes create a new exploratory study and cannot reuse the old test as independent confirmation. Report possible foundation pretraining contamination as unknown if not auditable. Independent calibration split or cross-fitted predictions required for calibration, threshold choice and stacking.

## 7. Search-space and optimization

Typed conditional parameters: categorical, integer, float, log-scale, ordinal, derived and forbidden combinations. Every candidate family has default configuration, allowable ranges, resource estimator and fidelity definition. Search preprocessing jointly with model parameters where valid. Reject impossible shapes before GPU allocation. Version the spaces.

Suggested starting deep spaces (adjust by task, not universal defaults): window 32/64/128/256; width 16–256; layers 1–6; dropout 0–0.5; LR 1e-5–3e-3 log; weight decay 1e-7–1e-2 log; batch 16–256; CNN kernel 3/5/7; attention heads divide hidden size; GRU/LSTM direction must respect causal deployment. Search window/horizon must not change target evaluation cohort without explicitly common comparable IDs.

P0 search stages: fixed default baselines -> seeded random exploration -> TPE with conditional branches -> shortlist full-budget re-evaluation across folds/seeds -> selection/refit. Use random as mandatory comparator. P1 adds SMAC/GP BO, CMA-ES for suitable continuous spaces, BOHB, PBT for mutable schedules, regularized evolution and multi-objective optimization. For PBT record ancestry and checkpoint mutations. DARTS/weight sharing and zero-cost proxies experimental only; retrain architectures from scratch for comparison. NAS benchmarks evaluate search methods without repeated GPU training before custom NAS experiments.

One owner for pruning per study: Optuna pruner OR Ray scheduler. No double pruning. ASHA rung metric must compare same fidelity, folds and target cohort. Do not compare arbitrary epoch counts across fundamentally different models as equal compute. Classical non-iterative models use separate budget policy. Record actual wall time, CPU/GPU hours and peak memory. Pruned trials are not full-budget leaderboard entries. Multi-objective pruning only if supported and explicitly specified; default disable until tested.

Objective: primary loss + optional constraints, e.g. `RMSE <= limit`, `latency_ms <= limit`. Pareto frontier for multiple objectives (accuracy, worst-group error, compute, memory). A feasible model is ranked ahead of infeasible models; unknown resource measurements never treated as passing a hard limit. Select using declared tie-breaker (primary, worst-group, cost, model ID). No arbitrary composite weights hidden from researcher.

## 8. Training execution and budgets

Local first: Linux/WSL2, Python version selected from supported dependency intersection, PyTorch CUDA compatible with installed drivers. Separate CPU, GPU and optional adapter environments, lockfiles and containers. Default offline after dependency and weight installation. Suggested hardware: RTX 3090/4090 24 GB each as separate workers if available; GTX 1070 Ti optional isolated compatibility worker, never assume modern kernels or BF16 support. No distributed training requirement for P0.

Default one deep trial per GPU; CPU thread quotas, RAM quotas, VRAM admission check; no unbounded nested parallelism. CPU workers may run alongside GPU trials within host limits. Reserve measured headroom. Track device UUID, GPU model, driver, CUDA/PyTorch versions, precision, peak allocated and reserved GPU memory. GPU OOM classified; optional retry with explicitly recorded config change as new trial. Timeout terminates worker process tree; fail safely on non-finite metrics, corrupted checkpoint, interrupted IO. Use mixed precision only where supported, record exact precision and numerical deviations. Single GPU and heterogeneous multi-GPU results report actual costs; do not assume comparable raw wall time.

Presets (proposed defaults, configurable): smoke 10 trials/15 min, standard 50 trials/4 h, thorough 200 trials/24 h, research custom budget. Limits are upper targets, not completion promises. Budget checks before scheduling, cooperative cancellation and hard termination grace. Final refit/test budget reserved separately. Study states CREATED/RUNNING/PAUSED/COMPLETED/FAILED/CANCELLED; trial states QUEUED/RUNNING/PRUNED/COMPLETED/FAILED/SKIPPED/CANCELLED. Heartbeats and lease expiration, atomic checkpoints, idempotent retry and resume. SQLite single coordinator writer; multi-node backend may use PostgreSQL. Recovery must not duplicate completed trial IDs.

## 9. Metrics, uncertainty and ensembles

Classification: accuracy, balanced accuracy, macro F1, AUROC/AUPRC when defined, log loss, Brier, confusion matrix, per-group counts. Regression: MAE, RMSE, R2 when defined, median absolute error, worst-group and per-unit errors. Forecasting: MAE/RMSE, MASE (valid denominator), sMAPE with stated zero policy, pinball loss, interval coverage, horizon-specific results. Anomaly: event precision/recall, false alarms per hour, detection delay, point AUPRC and VUS-PR where supported; no point-adjustment inflation. Define event matching, alert debounce and time tolerance before evaluation. Undefined metrics carry reason, not zero.

Calibrate probabilities via temperature scaling, Platt or isotonic on calibration/OOF predictions. Regression uncertainty via quantile regression, deep ensembles or conformal intervals; explicitly disclose exchangeability assumptions and coverage breakdown under shift. Test missing sensors, noise, drift, unseen groups and operating conditions separately; no promise of shift immunity. Bootstrap by independent machine/run, not overlapping windows; report mean, dispersion, sample counts and seeds. Optional SHAP/permutation importance, with no causal attribution claims.

Ensemble candidates: mean, weighted average, bagging and stacking. Learn weights/meta-model on out-of-fold development predictions only; maintain a single-model baseline. Record latency and memory of entire ensemble. Disable ensemble when deployability or resource constraint fails.

## 10. Reproducibility and artifacts

```
runs/<study_id>/
  study.yaml
  dataset_manifest.json
  splits.parquet
  environment.json
  search_space.json
  trials/<trial_id>/config.json
  trials/<trial_id>/metrics.jsonl
  trials/<trial_id>/checkpoint/
  trials/<trial_id>/predictions_dev.parquet
  leaderboard.parquet
  selection_manifest.json
  final_test_metrics.json
  model_card.md
  report.html
  export/
```

Every trial records git commit, dirty flag, seed(s), dataset and split hashes, package versions, model checkpoint identity, effective hyperparameters, status/reason, start/end time, fidelity, metrics, cost and provenance. Log failures and denominator counts. Reproducible replay means same split/config and results within declared tolerance; deterministic mode where feasible, no bitwise guarantee across hardware. Store predictions keyed by entity, time and target; no hidden row-order joins. Export models only after reference parity on held-out development inputs, including quantized variant if requested. Avoid loading untrusted pickle/checkpoints; local artifacts access control and no telemetry by default.

## 11. API and CLI example

```yaml
schema_version: 1
study: ncmapss_rul_baseline
task: sequence_regression
data:
  path: ./datasets/ncmapss.parquet
  entity: engine_id
  time: cycle
  target: rul
  features: [s1, s2, s3]
protocol:
  split_manifest: ./splits/ncmapss_v1.parquet
  group: engine_id
  inner_folds: 3
  seeds: [17, 29, 43]
  causal: true
  primary_metric: rmse
models: [ridge_features, lightgbm, cnn1d, tcn, gru, lstm, transformer_small]
search:
  sampler: tpe
  startup_random_trials: 12
  max_trials: 60
  max_wall_seconds: 14400
  scheduler: asha
execution:
  backend: ray_local
  gpu_per_deep_trial: 1
  cpu_threads_per_trial: 4
selection:
  shortlist: 5
  refit: true
  ensemble: false
  final_test: sealed
```

Example only: feature names and split manifest must match actual data. `automl validate config.yaml`, `automl run config.yaml`, `automl status STUDY`, `automl resume STUDY`, `automl leaderboard STUDY`, `automl freeze STUDY`, `automl evaluate STUDY --sealed-test`, `automl export STUDY --format onnx`, `automl replay STUDY TRIAL`. Python API mirrors commands. Dashboard read-only initially: live trials, resource use, parallel coordinates, Pareto frontier, per-group metrics, failures and reproducibility links.

## 12. Optional SAI / hardware-aware path (P1)

Keep SAI optional and decoupled: `DeploymentProfiler.evaluate(model, target, build_config) -> resource_report`. Compile supported models and measure ROM, workspace, persistent state, stack bound, latency and energy where validated. Distinguish static estimate, compiled artifact evidence and board measurement. Include toolchain, firmware integration overhead and target profile. Missing measurements = unknown; fail hard constraints if required. Do not change SAI production ABI or expose compiler internals. Prefer early cheap screening, then compile shortlist, then run boards. Compare equal accuracy/latency requirements and model variants. Generic AutoML remains fully usable without SAI.

## 13. Benchmark and acceptance plan

| Suite | Purpose |
|---|---|
| AMLB/OpenML | tabular AutoML comparative accuracy, runtime, failures |
| TabArena/TALENT | modern tabular models and tuned baselines |
| GIFT-Eval | forecasting benchmarks, explicit pretraining overlap caveat |
| UEA/UCR | sequence classification |
| N-CMAPSS / C-MAPSS | grouped RUL, shift and temporal leakage |
| TSB-AD | anomaly detection with robust metrics |
| Synthetic controlled fixtures | leakage, drift, budget and recovery tests |
| NAS-Bench/NATS-Bench | search algorithm sanity before expensive NAS |

Acceptance gates (proposed engineering thresholds, not established results):
- A0: schema validation, invalid configuration rejection; deterministic manifests; tests deliberately injecting target/future/group leakage fail; fold-local transformations verified.
- A1: all P0 task smoke datasets execute dummy and at least one learned candidate; all P0 adapter families pass fit/predict/save/load tests or are explicitly blocked; failures appear in report.
- A2: 3 benchmark datasets per P0 task, identical splits and matched resource budgets for external baselines; report accuracy/time/failure rates. No requirement to beat every baseline; investigate unexplained regressions. For simple baseline tests, expected exact metric parity within numerical tolerance.
- A3: interrupt/resume smoke study; no lost completed trials, no duplicate IDs, no test access by worker; OOM and timeout recover; CPU quota respected; GPU assignment verified on available hardware.
- A4: repeated seeds, replay within declared tolerance; selection frozen before final evaluation; no test metrics used in tuning; ensemble/calibration OOF tests.
- A5: N-CMAPSS grouped protocol with naive, classical and deep candidates; per-engine error, generalization gap and resource costs reported, no universal transfer claim.
- A6 (P1): each advanced optimizer tested on deterministic synthetic objectives and matched-budget real tasks; NAS selected graphs retrained independently; foundation model modes and license checks recorded; optional SAI profiling parity.

## 14. Repository and implementation order

```
automl_core/{config,data,protocol,registry,search,execution,selection,evidence}/
adapters/{sklearn,boosting,torch,forecasting,anomaly,external,foundation}/
benchmarks/{fixtures,tabular,sequence,forecasting,anomaly,rul}/
plugins/{ray_backend,mlflow,deploy_sai,nas}/
configs/ tests/{unit,integration,leakage,recovery,benchmark}/ docs/
```

M0: freeze schemas, CLI, split planner, fixtures, metrics, storage; gate A0. M1: classical + basic sequence models, local executor, fixed/random search; gates A1/A3. M2: Optuna TPE, full-budget shortlist, reports, external AutoGluon/FLAML adapters; gates A2/A4. M3: full forecasting/anomaly suite, N-CMAPSS protocol, Ray workers; gate A5. M4: advanced HPO, multi-objective, modern deep models, foundation adapters, calibration/ensembles; gate A6. M5: NAS, image and multimodal, hardware profiling, dashboard. M6: detection/segmentation/NLP and continual adaptation when separately justified.

Each milestone must deliver runnable commands, test results, model/algorithm capability matrix and known limitations; do not mark a family supported based on dependency import alone. First build the validation infrastructure, not the full model zoo.

## 15. Reference register

R1 AutoGluon time-series model zoo: https://auto.gluon.ai/stable/tutorials/timeseries/forecasting-model-zoo.html

R2 Optuna optimization algorithms: https://optuna.readthedocs.io/en/stable/tutorial/10_key_features/003_efficient_optimization_algorithms.html

R3 Ray Tune: https://docs.ray.io/en/latest/tune/index.html

R4 FLAML: https://microsoft.github.io/FLAML/docs/Use-Cases/Task-Oriented-AutoML/

R5 H2O AutoML: https://docs.h2o.ai/h2o/latest-stable/h2o-docs/automl.html

R6 SMAC3: https://github.com/automl/SMAC3

R7 TabArena: https://github.com/autogluon/tabarena

R8 TALENT: https://github.com/LAMDA-Tabular/TALENT

R9 Chronos: https://github.com/amazon-science/chronos-forecasting

R10 AMLB: https://openml.github.io/automlbenchmark/ ; https://jmlr.org/papers/v25/22-0493.html

R11 TSB-AD: https://github.com/thedatumorg/TSB-AD

R12 NAS research ecosystem: https://github.com/automl

References R1–R12 checked via public search for this specification. Other candidate technologies are proposed inventory items, not individually audited for current version, license, API compatibility or benchmark ranking. Implementation must conduct adapter-level verification before adoption.
