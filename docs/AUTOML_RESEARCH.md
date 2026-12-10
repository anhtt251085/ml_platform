# AutoML engine: research on enhancements and new features (November 2026)

Scope: what to add to `sai_automl` (see [`AUTOML_SPEC_v1.0.md`](AUTOML_SPEC_v1.0.md) and
[`AUTOML_COMPATIBILITY.md`](AUTOML_COMPATIBILITY.md)) given the current research and tooling landscape, and
given what makes *this* engine different: its winners must compile with SAI onto MCUs with kilobytes of RAM.
Claims below come from the cited papers and release notes; most benchmark numbers are self-reported by their
authors and are marked as such. Effort: S (days), M (1-3 weeks), L (a month or more).

## 1. What the landscape says

**Hardware-aware NAS for microcontrollers is active and moving to cheaper, hardware-in-the-loop searches.**
Recent work targets ultra-low-power MCUs rather than high-end ones, runs the search in hours without a GPU
[1], even on a 512 MB gateway so data never leaves the site [2], uses a static feasibility check before any
training [3], separates peak SRAM from latency so subnets share one memory figure [4], and puts the front end
(STFT / Mel parameters) into the search space with hardware in the loop [5]. MCUNet / TinyNAS remain the
reference baselines [6]. *For us:* SAI already gives exact static RAM and linked flash in seconds, i.e. the
"static feasibility check" others approximate. We use it only after the search (shortlist profiling).

**Zero-cost proxies are unreliable on tiny models; INT8 is what toolchains deploy.** An MCU NAS paper reports
that the rank correlation of zero-cost proxies with final accuracy degrades below ~100 KB architectures [3].
A NeurIPS 2025 study finds INT4 / mixed precision attractive in simulation but INT8 the only practical
deployment format today [7], consistent with a 2025 review [8]. *For us:* do not invest in zero-cost proxies or
mixed precision; invest in short-training fidelities and INT8-aware evaluation (SAI is INT8).

**Multi-fidelity HPO: freeze-thaw with learned curve extrapolation beats ASHA / Hyperband under tight budgets.**
ifBO's FT-PFN extrapolates learning curves in one forward pass and is reported 10-100x faster than DPL / DyHPO
with better predictions [9]; a NeurIPS 2025 cost-sensitive freeze-thaw method reports a better cost /
performance trade-off than prior freeze-thaw and transfer-BO baselines [10]; a 2025 review catalogues the field
[11]. *For us:* the engine has median pruning only; deep trials dominate wall time (the live study: one GRU trial
took 340 s of a 15-minute budget).

**Tabular foundation models now match tuned ensembles in one forward pass (self-reported).** TabPFN-2.5 reports
beating tuned methods on TabArena-Lite (<=10k rows, <=500 features) and matching 4-hour tuned ensembles [12];
TabICLv2 reports rank 2 behind AutoGluon 1.5 extreme on binary tasks [13]; TabPFN-3.5 reports first place on
TabArena views [14]. AutoGluon 1.5 / 1.6 ship RealTabPFN-2.5, TabPFN-3, TabICLv2, TabDPT and Chronos-2 as
regular candidates [15]. *For us:* none of these run on an MCU, but they are excellent baselines, label
smoothers and *teachers* for small students.

**Time-series foundation models lead forecasting benchmarks, rankings depend on the benchmark.** Chronos-2
reports the top GIFT-Eval win rate (79.8%) ahead of TiRex, TimesFM-2.5 and Moirai 2.0 [16]; Moirai 2.0 reports
rank 5 of 37 [17]; an independent 2026 benchmark puts Chronos-2 first overall, narrowly ahead of TiRex, with
TimesFM-2.5 best on point MSE [18]; calibration of these models is studied separately [19]. *For us:* forecasting
and anomaly are P0 gaps; foundation models are the strongest baselines and teachers, not deployables.

**Conformal prediction for time series has matured into adaptive methods for non-exchangeable data** (residual
reweighting, online coverage targeting), with a 2025 tutorial and a 2026 benchmark [20, 21]. *For us:* the
platform already monitors drift; adaptive conformal intervals give a deployable, cheap uncertainty signal and
principled anomaly thresholds.

**Post-hoc ensembling has better options than greedy selection, including hardware-aware ones.** PSEO selects
base models by quadratic programming (diversity vs performance) and tunes multi-layer stacking, best average
rank of 16 methods on 80 datasets (self-reported) [22]; population-based and CMA-ES ensembling beat Caruana's
greedy selection on AMLB datasets [23, 24]; a 2026 method adds hardware cost to ensemble selection [25].
*For us:* SAI's multi-model plugin already runs several small models with one shared workspace, so a
**hardware-aware ensemble of small SAI models is deployable**, which most AutoML systems cannot offer.

**LLM agents for ML engineering are improving but are research-grade.** AIDE, AutoKaggle, MLE-STAR, ML-Agent,
R&D-Agent are evaluated on MLE-bench and successors; reported scores are modest (e.g. 22.4% vs 16.9% overall on
MLE-Live) and benchmarks raise contamination concerns [26-30]. *For us:* the spec rules out an autonomous agent
in P0; an *assistive* agent that proposes search spaces and explains results, sandboxed from the test set, is
reasonable later.

## 2. Recommended roadmap

Ranked by value for SAI customers per unit of effort. Each item lists the acceptance check that would let us
mark it supported (spec rule: no "supported" without tests).

### Now (next 1-2 releases)

**Status: N1-N7 built** (`sai_automl` 0.2.0, tests in `tests/test_automl_now.py`). Notes on what each became:
N1 pre-screen with the deployment profiler, cached per architecture, infeasible configurations recorded as SKIPPED
and never trained (also told to Optuna as constraint violations); N2 Optuna multi-objective TPE or NSGA-II, Pareto
flags on the leaderboard, `selection.pick: pareto_knee` (closest to the normalized ideal point) as a declared
rule; N3 simulated INT8 (per-channel weights, calibrated per-tensor activations) for deep candidates, optional QAT
fine-tuning, selection on INT8 by default, SAI bit-exact numbers still decided at build; N4 ASHA owned by the
engine (fold 0 of the first seed, validation loss, eta / min_epochs), pruned trials kept off the leaderboard;
N5 window length, decimation and band count searched, windows aligned on common ends so every choice predicts the
same target cohort; N6 `anomaly_detection` task (robust z, PCA, Isolation Forest, one-class SVM, SAI-deployable
reconstruction autoencoder) fitted on normal data with event metrics; N7 temperature scaling, split-conformal and
adaptive (ACI) intervals, conformal anomaly thresholds with an honest false-alarm bound, shipped as
`calibration.json` in exports and SAI packages.

| # | Feature | Why (evidence) | Fit | Effort | Acceptance |
|---|---|---|---|---|---|
| N1 | **SAI-in-the-loop search**: run the SAI static estimate (seconds, random weights) for every sampled configuration *before* training; reject infeasible ones (SKIPPED: "over budget on md6605") and feed RAM / flash / latency to the search as constraints | static feasibility first [3], memory decoupled from latency [4]; our live study trained a 39 KB TCN for 5 minutes before finding it 10x over budget | uses the existing `DeploymentProfiler`; cache by architecture hash | M | a constrained study never trains an infeasible config; trials saved vs unconstrained run reported |
| N2 | **Multi-objective Pareto selection** (accuracy x RAM x latency x energy) with NSGA-II / Optuna multi-objective, frontier in the UI; the leaderboard picks the declared point, never a hidden weighted sum | spec section 7; EdgeVolution [5] | Optuna already in; energy from the battery model / board measurements | M | frontier plot; feasible-first ordering kept; deterministic on a synthetic bi-objective |
| N3 | **INT8-aware evaluation in trials**: score shortlist candidates on their quantized (QDQ, the platform's exporter) model, optionally QAT; selection on INT8 metrics for SAI-deployable families | INT8 is the deployable format [7, 8]; the platform already reports float / INT8 / bit-exact gaps | reuse `qexport`; bit-exact SAI host run for the frozen model only | M | INT8 metric per shortlist trial; frozen model's INT8 = bit-exact within tolerance |
| N4 | **Asynchronous successive halving** (one pruning owner) for deep candidates, epochs as fidelity, rung comparisons on equal folds | spec section 7; base for freeze-thaw later [9-11] | replaces median pruning; works with the subprocess executor | S-M | pruned trials never on the leaderboard; synthetic curves prune the right ones |
| N5 | **Front end / window in the search space**: window length, hop, decimation, band-energy / MFCC parameters searched jointly, with windows still cut after the split | front-end parameters in HW-NAS [5]; our what-if sliders already estimate the cost | conditional space; cohort-comparable evaluation by entity | M | same target cohort across window choices (spec section 7), leakage tests still green |
| N6 | **Anomaly detection task (P0 gap)**: robust z / MAD, PCA, Isolation Forest (baselines) and the reconstruction autoencoder (SAI-deployable), event metrics (precision / recall, false alarms per hour, detection delay), normal-only fitting | spec sections 4 and 9; TSB-AD [spec R11]; the platform's anomaly model types | AE maps to existing archspec autoencoders | M | event-metric tests with a synthetic fault fixture; no point-adjust inflation |
| N7 | **Calibration + adaptive conformal intervals / thresholds** on out-of-fold predictions; exported as constants into the package (threshold, interval width) | [19-21]; spec section 9 | cheap on the MCU (one comparison); ties into drift monitoring | S-M | coverage tests on exchangeable and drifting synthetic data |

### Next (quarter)

Status (engine 0.3.0): X1-X7 are built, and the engine is target-agnostic: plugins (entry points or `adapter: "pkg.mod:Class"` in a study file), a host profiler for non-MCU targets, a Python estimator API, and per-tenant warm-start portfolios. Limits kept honest: distillation uses the best single model as teacher (not foundation models or ensembles yet), TabPFN needs its licence accepted, ensembles hand off to SAI one member per project (the multi-model page packages them), and the benchmark runner ships with synthetic suites only; public suite manifests are still to add. First run of the builtin suite (15 s budget, smoke preset): FLAML beat the engine on both synthetic tabular sets, so tabular presets are the next thing to tune.

| # | Feature | Why | Fit | Effort |
|---|---|---|---|---|
| X1 | **Teacher -> student distillation**: train a large teacher (TabPFN-2.5 / TabICLv2 for tabular, Chronos-2 / TiRex for series, or the best ensemble) and distil into SAI-deployable students (CNN / TCN / GRU) inside the search | foundation models beat tuned ensembles but cannot run on an MCU [12-18] | the student is the deployable; teacher licence and weight hashes recorded (spec section 2) | M-L |
| X2 | **Hardware-aware ensembles deployable with sai-multimodel**: post-hoc ensemble selection (PSEO-style or population-based) constrained by the *combined* SAI workspace / flash of the multi-model build | [22-25]; the platform's multi-model page already builds shared-workspace bundles | turns the spec's "disable ensemble when not deployable" into "ensemble when it fits" | M |
| X3 | **Freeze-thaw multi-fidelity (ifBO / cost-aware)** for deep candidates | [9, 10] | pause / resume needs per-epoch checkpoints in trials | M |
| X4 | **Foundation-model baselines** as candidates (research only, not deployable): TabPFN / TabICL / TabDPT, Chronos-2 / TimesFM / TiRex / Moirai, zero-shot and fine-tuned evaluated separately, pretraining-overlap marked unknown | [12-18]; spec section 4 rules | isolated environment, licence check at registration | M |
| X5 | **Forecasting task (P0 gap)**: naive / seasonal naive, ETS / ARIMA, lagged trees, direct / recursive deep models, rolling-origin backtests, MASE / sMAPE / pinball / coverage | spec sections 4 and 9 | SAI-deployable when the forecaster is a small CNN / GRU | L |
| X6 | **Meta-learned warm start**: a portfolio of configurations that won on past studies (per task, size, channels, board), tried first; the platform accumulates this metadata from every project and study | zero-shot AutoML / portfolio work; AutoGluon presets [15] | per-organisation privacy: portfolios learned from configs and scores only, never data | M |
| X7 | **Public benchmark suites (gate A2)**: TabArena-lite, UCR / UEA subsets, TSB-AD, N-CMAPSS with explicit manifests, run against AutoGluon / FLAML adapters at matched budgets | spec section 13 | extends the existing MLPerf Tiny corpus job | M |

### Later / watch

Status (engine 0.4.0): built as follows.

- **L1 NAS:** `nas1d` (1-5 conv blocks with per-block width, kernel, dilation and pooling) uses SAI Core operators only and is mapped to the platform's architecture spec. It is searched by regularized evolution (aging population, tournament, one mutation per child) with train-short fidelity; each sample is pre-screened with SAI before training. It is opt-in and never part of `models: auto`.
- **L2 on-site search:** the VPC worker runs whole studies next to the data. Only the allow-listed `sai_automl.site.share()` report comes back; SAI profiles architectures on the platform from their description alone.
- **L3 advisor:** rule-based by default; any LLM can plug in through `LLMAdvisor(complete)`, with an optional Claude completer. Its proposals are scoped (models / search / selection only), validated and recorded. It sees meta-features only, never data or the test set. The platform registers no LLM advisor (customer metadata stays in-house unless a host opts in).
- **L4 data-centric loop:** confident learning on out-of-fold predictions, uncertainty ranking for labelling, and a corrected dataset copy on the platform (the original stays, so study hashes hold).
- **L5 robustness suite:** noise, gain / offset drift, a dead channel, speed change, the platform's physics model and host-registered perturbations, all run in the single opening of the sealed test.
- **L6 INT4:** simulated INT4-weight metrics reported next to INT8 and never selected on, since SAI deploys INT8.

| # | Feature | Notes |
|---|---|---|
| L1 | **Discrete NAS over SAI-compatible operators** (regularized evolution with SAI static cost; train-short fidelity rather than zero-cost proxies) | [1-5]; zero-cost proxies degrade on <100 KB models [3] |
| L2 | **Search on the customer's site**: the VPC worker runs trials (not just data access), so data never leaves; small-RAM search as in [2] | extends the existing VPC worker protocol |
| L3 | **Assistive LLM agent**: proposes search spaces, feature ideas and explanations; never sees the sealed test, every suggestion becomes an ordinary validated config | [26-30]; spec forbids an autonomous agent in P0 |
| L4 | **Data-centric loop**: label-error detection on out-of-fold predictions feeding the labelling tool; active learning to pick which recordings to label next | ties to recordings and live capture |
| L5 | **Robustness suite**: missing sensor, noise, gain drift, unseen machine / operating condition, physics-based perturbations (the platform's physics module) | spec section 9 shift tests |
| L6 | **Mixed precision / INT4** | not worth it until SAI supports it; INT8 is the practical format today [7, 8] |

### Follow-ups after the roadmap (engine 0.5.0)

- **Training with field variation** (`augment`): extra copies of the training windows with the robustness suite's perturbations, including the platform's physics model. **Robust selection** (`robustness.select_on: mean_perturbed`) ranks configurations by the mean of clean and perturbed validation scores; it is a declared basis, shown as the metric basis.
  - Bearing dataset, same CNN study, sealed test:

    | Variant | Clean | Speed ±5% | Physics field variation | Noise SNR 10 dB |
    |---|---|---|---|---|
    | Baseline | 1.000 | 0.721 | 0.766 | 0.788 |
    | + augmentation | 1.000 | 0.950 | 0.958 | 1.000 |
    | + augmentation and robust selection | 1.000 | 1.000 | 1.000 | 1.000 |

  - Caveat: the test perturbations come from the same families as the training ones (different draws).
- **Search focus** (`search.focus`, default 3): after the defaults, the search samples only the best few families. The boosting spaces gained regularization and sampling parameters.
  - Against FLAML at a 15 s budget (2 repeats): regression RMSE went from 0.61 to 0.45-0.52, against FLAML's 0.42-0.46.
  - Classification macro-F1 went from 0.68 to 0.73, against FLAML's 0.77. With about 120 test rows the remaining gap is within noise (one repeat's standard error is about 0.04).
  - Part of the gap is the protocol: the engine spends about 40% of the budget on multi-seed confirmation, refit and the sealed test.
- **Ensemble to one multi-model package:** one action builds a project per member, and an after-job hook starts the SAI multi-model build when they have all finished.
  - Live run (CNN + TCN, MD6605): shared RAM 2,856 B against 5,232 B separate; flash 25.2 KB.
  - This measurement corrected the ensemble RAM estimate. The larger member's RAM (1,996 B) underestimates the shared workspace, which also holds each model's static and I/O buffers. Hard limits now use the sum of members as an upper bound, and the build reports the exact figure.

### Round 5 (engine 0.6.0)

- **Distillation carried into projects:**
  - A distilled AutoML selection hands its teacher's description to the platform project. The project pipeline refits the teacher on the project's training split only, so none of its validation or test windows reach it. The platform trainer then adds a distillation loss: KL divergence at temperature T for classification, blended targets for regression.
  - Live (bearing, MD6605): a 44-wide CNN taught a 23-wide CNN, which built at 2,936 B RAM and 16.7 KB flash with bit-exact macro-F1 1.0 on the project's test split.
  - In the AutoML comparison, distillation slightly lowered that student's development score (0.939 to 0.931). Distillation is an option to measure, not a default.
- **Public benchmark datasets** (`automl bench ucr-lite | uea-lite | openml-lite`, or `ucr:` / `openml:` entries):
  - UCR / UEA `.ts` files with the archive's official TRAIN / TEST split as the sealed test, and OpenML dense ARFF checked against OpenML's MD5. Downloads are cached and hashed, and parsed as text only.
  - First run at a 30 s budget: GunPoint 0.847 and ItalyPowerDemand 0.939 macro-F1 (official splits). credit-g 0.640 against FLAML's 0.652, diabetes 0.786 against FLAML's 0.779.
- **2-D inputs (frames, spectrograms):**
  - `image_classification` and anomaly detection on `[N, C, H, W]` inputs.
  - `cnn2d` (k x k SAME convolutions, max-pooling, global average pooling, dense head) maps one-to-one to SAI Core. Classical models and anomaly baselines read per-channel statistics plus a block-average map. The 1-D autoencoder is skipped on frames with a stated reason.
  - Live (thermal presence, 24x32 frames, MD6605): AutoML 0.910 macro-F1; the project built at 3,472 B RAM and 64.5 KB flash, exactly the AutoML profile, with bit-exact accuracy 0.90.
- **Board fit is a hard limit** (`deployment.require_board_fit`, on by default):
  - A profile that says the plan does not fit the board (SAI: AI arena / AI ROM) makes the configuration infeasible, and the pre-screen skips it before training.
  - Before this, a study without explicit limits could select a model no board could run. The first live image study picked a 297 KB-flash network, and its project failed.

### Round 6 (engine 0.7.0)

- **Benchmark suites for every task:**

  | Suite | Data and split | Result (60 s budget) |
  |---|---|---|
  | `rul-lite` | NASA C-MAPSS FD001, official 100 train / 100 test engines, RUL capped at 125 | last-cycle RMSE 11.96, PHM08 score 222 (window-feature gradient boosting) |
  | `anomaly-lite` | Numenta Anomaly Benchmark, labelled windows; later 40% of each series | event-F1 0.557 (not the NAB score) |
  | `forecast-lite` | M4 Monthly; official 18-month test horizon appended as the sealed test | MASE 0.940 on 30 series |

  The last-cycle RMSE and PHM08 score are the official C-MAPSS figures, also reported by the bench. Studies on these sizes overran the bench budget (166 s and 213 s for 60 s): the budget caps the search, while refit and scoring of large test sets come on top.
- **Image anomaly detection:**
  - The reconstruction autoencoder now runs on frames: 2-D stride-2 convolutions, a dense bottleneck and a dense decoder. SAI compiled one for 24x32 frames at 768 B RAM and 21.5 KB flash on the MD6605.
  - `patch_gaussian` is a PaDiM-style baseline: a Gaussian per frame patch on raw patch statistics, not pretrained CNN features.
  - On synthetic local defects at default settings, PCA on frame features led; the autoencoder reached 0.80 event-F1 in search.
- **Image regression** (`image_regression`).
- **Spectrogram front end** (`search.front_end.stft_nfft` / `stft_bands`):
  - 2-D models now run on 1-D signals through a log-band STFT computed in the pipeline. Raw-signal 1-D models and spectrogram 2-D models compete in the same study.
  - Resources are profiled on the spectrogram shape; the STFT itself is not profiled.
  - Such a selection cannot become a SAI project yet, because the package has no on-device STFT front end. The hand-off says so.

### Round 7 (engine 0.8.0)

- **On-device spectrogram front end:**
  - `sai_logband_stft` in `frontends/sai_features.c` is the engine's log-band STFT in C. The band edges are shipped as a generated table, so host and MCU use the same integers. On host it matches the engine's NumPy spectrogram to within 1.3e-6.
  - A spectrogram selection now becomes a SAI project through a derived dataset whose features the C front end computes. The package ships the front end and an example `main` that runs it per channel.
  - Live (bearing, MD6605): 1,684 B RAM, 53.3 KB flash, bit-exact macro-F1 1.0, matching the AutoML profile. The front end and example `main` compile for RV32.
  - The front end's work buffer (about 8.4 KB of floats) is application RAM, outside the AI arena, and is not yet in the profile.
- **Pretrained-feature image anomaly:** PatchCore and PaDiM on ImageNet ResNet-18 features. The backbone is rebuilt in plain PyTorch, and the weights are downloaded once and checked. These are research baselines: never `auto`, not deployable, licence recorded. On synthetic local defects both reached AUROC 1.0.
- **External baselines:** aeon ROCKET (sequences) and statsforecast AutoETS (forecasting), plus suites `ucr-standard` (10 UCR datasets) and `rul-full` (C-MAPSS FD001-FD004), and `automl bench --repeats/--systems`.
  - The benchmark showed ROCKET far ahead on small UCR sets: ECGFiveDays (23 training series) 1.000 against the engine's 0.403. So the engine gained a native NumPy ROCKET candidate (`rocket`). It now scores GunPoint 1.000 (was 0.840), ECGFiveDays 1.000 (was 0.403) and ItalyPowerDemand 0.974 (aeon 0.969).
  - statsforecast AutoETS beat the engine on M4 Monthly: MASE 0.799 against 0.940.
- **Whole-study budget** (`search.total_seconds`; the bench sets it):
  - The shortlist adapts to the remaining time using per-fit costs measured during the search: fewer seeds first, then fewer entries in rank order. The best configuration is never skipped, and a 3x per-fit reserve covers refit and the sealed test.
  - The UCR and C-MAPSS studies now stay within budget. A single long forecasting trial (M4) can still overrun, because the in-process executor cannot interrupt it; the bench row says so.

### Round 8 (engine 0.9.0)

- **Deployable ROCKET:**
  - The ROCKET kernels run in the C front end (`sai_rocket`, tables generated from the frozen seed; it matches the engine to 2.7e-6), and SAI Core compiles the dense head.
  - Live (bearing, Cortex-M7): head 2,520 B RAM / 8.2 KB flash; front end 8,096 B RAM / 29.5 KB flash, about 2.8 ms (estimate); bit-exact macro-F1 1.0. The package compiles with arm-none-eabi-gcc: 27.6 KB text, 8.3 KB bss.
- **Front-end cost in the profile and board fit:**
  - Every C front end now reports its RAM (raw window, work and feature buffers), flash (tables, plus code measured with the MCU compiler) and an operation-count time estimate.
  - Board fit checks the RAM and flash left after the AI arena, AI ROM and stack (MD6605: 2,048 B application RAM). Projects record the front-end resources and are not deployable when they exceed the board.
  - The STFT work buffer shrank from 8.4 KB to 2 x n_fft floats.
  - Corollary: the round-7 spectrogram model needs 4,768 B of front-end RAM (mostly the 3 KB float raw window), so it does not fit the MD6605. It fits the Cortex-M7.
- **Better forecasting:**
  - Local models now fit each series' whole history, not only the model context.
  - New `theta`, `comb` (M4 Comb benchmark) and `auto_ets` (AIC over ETS forms).
  - M4 Monthly, 30 series: MASE 0.691 against statsforecast AutoETS 0.799 (engine before: 0.940).
  - A silent fallback was found: SES / Holt calls failed and quietly became naive forecasts. Fallbacks are now counted, and a model whose every fit falls back fails with a reason.
- **Trials bounded by the budget:**
  - The bench runs trials in subprocesses, and search trials are terminated at `search.total_seconds`.
  - The shortlist keeps its budget-adapted plan, so the best configuration is always re-evaluated.
  - M4 now stays within budget: 125 s for 120 s, within the 10% tolerance.

### Round 9 (engine 0.10.0)

- **int16 front-end inputs:**
  - Front ends can read int16 sensor samples (`input: int16`, `input_scale` = sensor units per count). A per-channel affine (scale and training normalisation) turns each count into the float the model was trained on.
  - Features are quantized straight into the model's int8 input (the `sai_app_quantize_f` formula), so there is no float feature buffer.
  - The spectrogram streams. `sai_logband_stream_push` takes one sample per channel and keeps only n_fft samples per channel, never the window. It is bit-identical to the batch front end the model was trained with (tested).
  - Live, bearing spectrogram model on MD6605: the front end needs 808 B of RAM (4,768 B in round 7, which did not fit), 4.3 KB of flash and about 1.9 ms. Exact on-board accuracy is 0.975.
  - The generated firmware (SAI model C + streaming front end), fed raw int16 samples one at a time on the host, classifies 236 of 240 windows correctly. It cross-compiles for the MD6605 with 1,957 B of bss in total.
  - The engine trains on the int16-rounded signal (`data.input_format`, `data.input_scale`, or searched with `search.front_end.input_format`). The frozen scale ships with the model.
  - The example firmware used channel 0's quantizer for every feature. Multi-channel spectrograms now use each channel's own.
- **Front-end cost inside the search:**
  - Resource constraints and objectives (`max_ram_bytes`, `max_flash_bytes`, `ram_bytes`, ...) now apply to the whole deployment, model plus front end (`ram_total_bytes`, `flash_total_bytes`). Configurations whose front end does not fit are rejected before training.
  - Any profiler gets the engine's static front-end estimate (`sai_automl.frontend`) when it does not cost the front end itself; the SAI profiler measures it.
  - With `deployable_only`, a configuration the deployment path refuses (for example more inputs than the compiler takes) is infeasible. Before, it could win the selection.
- **Deployable MiniRocket:**
  - The 84 fixed kernels, dilations, channel subsets and fitted biases run in the C front end (`sai_minirocket`). On the same input it matches the engine bit for bit (tested).
  - The front end also applies the head's per-feature standardisation before the int8 input. Without it, PPVs that move by a fraction of a percent vanish in one int8 scale.
  - Live, bearing on Cortex-M7, 6,720 features: exact accuracy 0.95. Front end: 10.3 KB RAM, 111 KB flash (tables), about 13 ms. Generated firmware on the host: 236 of 240 windows correct. Cortex-M7 build: 107 KB text, 8.8 KB bss.
  - **Bug found (since round 8):** a front-end hand-off whose head has no hidden layers (`custom_variants: {"small": []}`) silently trained the template's architecture instead, because an empty list is falsy. The round-8 ROCKET result (macro-F1 1.0) came from that template CNN, not the dense head. Fixed, and tested through the project log.
- **On-device forecasting:**
  - `ets_online` (additive Holt-Winters, trend none / additive / damped) and `theta_online` (SES plus half the running drift) update an O(1) state on every sample: 48 B + 4 B per season step per series.
  - Global parameters are fitted on the training histories (scaled one-step error, Nelder-Mead) from the trial's configuration.
  - `automl export --format c` writes the C runtime (no heap, no libm), the model header with conformal interval half-widths, an example, and test vectors. It compiles and runs the test on the host: the C matches the engine to within 2.3e-5 on values of about 60.
  - The runtime builds for Cortex-M4 and RV32IMFC.
  - Development backtests (MASE), M4 Monthly, 30 series: `ets_online` 1.025, `theta_online` 1.041. Desktop comparisons: statsmodels Theta 1.003, Comb 0.975, AutoETS 0.866 (per-series fits, not deployable as is), seasonal naive 1.319. One parameter set for every series costs accuracy against per-series fitting.

### Round 10 (engine 0.11.0)

- **Front end + model measured on boards:**
  - A board run of a project with a C feature front end now feeds raw windows (int16 counts, or float) through the package's own example firmware: front end, then the model, timed apart (`CYCFE` / `CYC`).
  - The outputs are checked bit-exactly against the host front end and SAI's exact evaluation. The same harness runs on the emulated boards and on lab agents.
  - Emulated counts are not time. Each run reports the front-end / model ratio, an estimate (ratio x SAI's model estimate), and, where the port counts instructions (RV32), a lower bound of instructions / clock. Physical boards report milliseconds.
  - The example firmware has `sai_frontend` / `sai_frontend_push` and `sai_model_run` entry points.
  - Live, bearing spectrogram on MD6605: the board run matches on 8 of 8 raw windows; the front end is 9.95 % of the model's instructions, about 1.5 ms.
- **What the measurements found:**
  - The spectrogram front end spent most of its time in libm: `cosf` per window sample and per FFT stage, under the RV32 soft-float libm. The window and twiddles are now tables generated with the model, and the log is computed in the front end.
  - RV32 front end: 9.76 M to 0.29 M instructions (34x), still bit-exact. Host and MCU are now bit-identical on every toolchain for the AutoML front ends (no libm call left except the correctly rounded `sqrtf`).
  - The MiniRocket / ROCKET convolutions checked bounds and tap indices on every tap. Interior positions are now branch-free, with the same summation order (bit-identical to before).
  - Cortex-M7: 2.6x faster.
  - The operation-count estimate under-counts this code by about 4-10x. The measured numbers are reported next to it.
- **Pruned kernel front ends:**
  - ROCKET / MiniRocket keep only the features (kernels) the head weighs most (`keep`, searched: 1, 0.5, 0.25, 0.1, 0.05), then refit the head.
  - On the official UCR test splits, MiniRocket keeps its accuracy at 5 % of 6,720 features (ECGFiveDays 1.0, GunPoint 1.0, TwoLeadECG 0.998), and ROCKET at 10 % of 2,000 kernels.
  - ROCKET now also ships the head's per-feature standardisation (as MiniRocket in round 9).
  - Live (bearing, Cortex-M7, `max_flash_bytes` 40,000): the search chose a pruned MiniRocket of 672 features. Exact accuracy 1.0; front end 17.9 KB flash. Round 9's 6,720-feature model needed 111 KB and scored 0.95. Its board runs (M7 and RV32) are bit-exact.
- **Better on-device forecasts:**
  - New `ets_bank`: every series runs a bank of 5-7 ETS / Theta forms (with and without season), each with global parameters, and the device keeps an exponentially weighted one-step error per member. It forecasts with the best member: online per-series model choice with constant memory (596 B per series at season 12).
  - The C runtime and the C export support it; the C matches the engine and picks the same member (tested).
  - Sealed test, M4 Monthly, 30 series (official horizon), MASE: `ets_bank` **0.734**, `ets_online` 0.801. statsforecast AutoETS on the same series was 0.799 in round 8.
- **Forecasting in the platform:**
  - Time-series datasets: upload a long-format CSV (series, time as a number or ISO date, value; columns guessed or named) or generate demo series.
  - Forecasting AutoML studies take a horizon and a season. "Only forecasters that run on the MCU" restricts the search to the C-runtime families.
  - The frozen forecaster becomes a C package from the study page (`POST /api/automl/studies/{id}/c-package`, verified on the server, downloadable as a zip). The SAI project hand-off refuses forecasters with that pointer.

### Round 11 (engine 0.12.0)

- **Integer MiniRocket (`arith: int`):**
  - On int16 input, each sample is normalised per channel with a Q15 multiply. Channel sums and the -1/2-weight kernels run in int32, and features count positions above integer thresholds that the engine fits on the same integers. The only float operation left is the head's per-feature scaling.
  - The C is exact against an integer NumPy reference (tested). Accuracy equals the float version on UCR at 672 features: ECGFiveDays 1.0 / 1.0, GunPoint 1.0 / 1.0, TwoLeadECG 0.998 / 0.998, MoteStrain 0.929 / 0.930, SonyAIBO 0.907 / 0.905.
  - Measured on emulated cores, bit-exact against SAI's exact evaluation:
    - RV32 without FPU (new `qemu-virt-rv32-nofpu` port, RV32IMAC application code): float 94.0 M instructions, integer **7.17 M (13x faster)**.
    - With an FPU (RV32IMAFC, Cortex-M7) the two are equal: the gain is for FPU-less MCUs.
- **Unit-level pruning (`prune: unit`):**
  - The time is per (kernel, dilation) unit, and feature-level pruning kept features spread over most units. Unit pruning keeps the units the head weighs most, with all their features: 2-4x fewer units at the same feature count (RV32 9.7 M to 6.7 M instructions).
  - Accuracy: unchanged on 4 of 6 UCR sets, -0.02 on SonyAIBO and MoteStrain at 10 %. Searched together with feature pruning.
- **Calibrated front-end time:**
  - Board runs of a front end record cycles per counted operation per target and front-end kind (`frontend_calibration`): measured cycles on physical boards, emulated instruction counts (a lower bound) on instruction-counting ports.
  - The search's profile (`add_frontend`) uses them instead of the cycles/MAC heuristic and says which evidence it used.
- **Anomaly alarms from forecasts (`ets_bank`):**
  - score = |y - one-step forecast of the best member| / that member's running mean absolute error. The threshold is a conformal quantile of development scores at the target false-alarm rate, frozen with the model.
  - The C runtime has `sai_fc_bank_anomaly`, and the C package ships the threshold; the C score matches the engine (tested).
  - Synthetic check, one spike in each series' test horizon: every spike alarms, 1 false alarm in 88 normal samples (target 1 %).
  - Platform demo with labelled spikes: precision 1.0, recall 1.0 (6 caught, 0 missed, 0 false). Labels (an optional `anomaly` CSV column) only score the alarms, never train or calibrate.
- **Forecast views:**
  - The study page draws, per series, the history, the forecast from the end of the development data with its conformal band, and the bank member in use.
  - Once the sealed test is open, it adds the test values, alarms, MAE by horizon and the worst series. Before that, the endpoint never reads the sealed data.

### Round 12 (engine 0.13.0)

- **Shared-sum MiniRocket:**
  - Units with the same dilation and channels (stored consecutively) share the channel sum and the nine-tap sum. Each kernel then adds only its three weight-2 taps. The summation order is unchanged, so the result is bit-identical to the engine (tested for float and integer).
  - Univariate data shares automatically: RV32 float 6.22 M to 2.36 M instructions, integer 6.46 M to 2.28 M, Cortex-M7 integer 150 k to 55 k SysTick ticks, about 2.5-2.9x. The cost is one window of work memory (3n floats).
  - Multivariate: `mix: dilation` (one channel subset per dilation) gives the same ~2.9x, but costs accuracy as the channel count grows (UEA, 3 seeds, per-unit vs per-dilation channels): BasicMotions 1.000 / 1.000, Epilepsy 1.000 / 0.998, ERing 0.977 / 0.963, RacketSports 0.899 / 0.855, NATOPS (24 channels) 0.933 / 0.854. It is a searched option, `unit` by default.
- **The firmware over the whole test split:**
  - After packaging, every project runs its own firmware on the emulated MCU over the test split (up to 1,000 windows): raw windows through the C front end when there is one, else the int8 inputs.
  - Each output is compared with SAI's bit-exact evaluation, and the metric is computed from the device's own outputs. The result is shown on the project page.
  - In every re-measured scenario, 100 % of outputs were identical.
- **Re-measured claims** (`tools/remeasure.py`, pinned configurations, docs/REMEASURE.md):
  - Round 7: the float-input spectrogram model does not fit the MD6605 (confirmed by the pre-screen).
  - Round 9: the int16 streaming spectrogram fits (808 B front end). The pinned small CNN (width 16, 2 layers) scores 0.925. Round 9's 0.975 came from the search's larger configuration.
  - **Round 8 corrected:** ROCKET with its dense head scores 0.900, not 1.0 (that was the template CNN).
  - Round 9: MiniRocket with 6,720 features scores 0.950 (confirmed).
  - Round 10: MiniRocket pruned to 672 scores 1.000 (confirmed); its front-end flash is now 19.8 KB, up from 17.9 KB, because the C library grew.
  - Round 12: integer, unit-pruned, per-dilation MiniRocket on Cortex-M7 scores 1.000. Its front end costs 105x the model's count, against 458x for round 10's pruned float version: about 4.4x faster.
  - Its front end needs ~7 KB of RAM, so no MiniRocket fits the MD6605's 2 KB of application RAM.
- **Closer to AutoETS:**
  - `ets_bank` members now come with alpha halved and doubled (default), so the online selection also picks per-series smoothing.
  - M4 Monthly sealed test, 30 series, MASE: **0.694** (0.734 before; AutoETS with per-series fits 0.691). State is 1.8 KB per series.
  - Multiplicative-season members (C runtime too) made it worse on M4 (0.755) and are opt-in (`mul`).
- **`search.pin`:** fixed values per candidate, for reproducible re-measurements and user-chosen settings.

### Round 13 (engine 0.14.0)

- **Streaming integer MiniRocket fits the MD6605:**
  - The C front end now consumes one sample at a time into a ring of `8 x max dilation + 1` int16 samples per channel, updates the per-unit counts as soon as a kernel's taps are available, and flushes the padded positions at the window end. It is bit-identical to the batch front end (tested for 1-3 channels, with and without a dilation cap).
  - `max_dilation` is a searched option (0 = no cap, 16, 8, 4); capping the reach is what makes the ring small.
  - The pre-screen and the engine's cost model both count the ring and the counts, so a streaming MiniRocket is known to fit before any training.
  - Bearing data, 3 channels, 336 features (5 % of 6,720), max dilation 8: accuracy **1.000**; the firmware on the emulated MD6605 gives 100 % identical outputs on 40 test windows; front end **1,398 B RAM**, 12.3 KB flash; it costs 275x the model's instruction count (>= 45.7 ms per window at the board clock).
- **Change detection (CUSUM)** on the forecaster bank's one-step residuals:
  - The threshold `h` is calibrated on the development series for a target false-alarm rate (`calibration.change_per_1000`, default 1 per 1,000 samples); the C runtime (`sai_fc_cusum_*`) gives the engine's alarms exactly and restarts after each alarm.
  - Synthetic seasonal series: 5 of 5 level shifts and drifts caught within 0-1 samples, no false alarm on unchanged series.
  - The forecast view marks change points; the exported step function reports spike (bit 0) and change (bit 1).
- **Forecasters on boards, behind approvals:**
  - The exported C forecaster is now a package of record (`jobs/<id>/package.zip`): its download needs a manager's approval like every compiled package.
  - It runs on the (emulated) board farm: MD6605 bit-exact, ~3.6 k instructions per sample, 87 B stack; Cortex-M7 bit-exact, 100 SysTick ticks per sample.
- **Codebase split** (no behaviour change): `backend/app.py` into `backend/web.py` + `backend/api/<domain>.py` (route table verified identical), firmware generation into `backend/firmware.py`, the job queue into `backend/jobqueue.py`, the release half of a study into `sai_automl/study_release.py`.
- **Follow-ups (after the round-13 merge):**
  - Faster streaming MiniRocket. The engine now emits each unit's integer thresholds sorted (the same features, permuted within the unit), so the C counts one kernel output with a binary search and one histogram increment instead of a compare per feature; suffix sums at the window end give the counts (equal thresholds share one). Taps that lie inside the window are read without a modulo or bounds checks, and the 2- and 3-channel sums are unrolled. Older models with unsorted thresholds take the per-feature path; all three cases are tested equal to the batch front end.
  - On the MD6605 scenario: 275x -> **141x** the model's count (>= 45.7 ms -> **>= 23.4 ms** per window), accuracy 1.000, outputs still 100 % identical.
  - RAM measured in the generated firmware (`.bss` of main.c, RV32): ring 390 B + counts 672 B + model input 336 B + stream state 64 B + output quantiser 8 B = **1,470 B**. The estimate (1,398 B) missed the last two; both the platform's and the engine's estimates now include them and match the measurement.

### Round 14 (engine 0.15.0): optimisation

Where the device time goes (board runs, docs/REMEASURE.md): for every kernel front end the front end costs 60-560x the
model's own instructions, so the front end is what to optimise; for the int16 spectrogram CNN on the MD6605 it is the
other way round (model 2.36 M instructions, front end 0.29 M), and the streaming MiniRocket (1.6 M in total) is now
cheaper per inference than that CNN.

- **Cost model fitted to instruction counts** (`tools/fit_frontend_cost.py`): the streaming C front end built for RV32
  with 56 generated configurations (1-6 channels, 64-256 samples, stride 1 / 2 / 4, spread or unit-pruned features,
  sorted or unsorted thresholds), counted on QEMU, the terms of `STREAM_COST` fitted by non-negative least squares
  (per group tap evaluation and channel, per unit output and binary-search step, per sample and unit visited, per
  feature). Median error 2.1 %, max 10.7 %; on held-out Epilepsy front ends -0.4 % and +2.9 %; on the MD6605 board
  runs below -0.1 % to +8.3 %. The search's latency estimate and the pre-screen use it.
- **Cost-aware unit pruning** (`prune: cost`, searched): keep the units with the most head weight per instruction of
  that model (fewer channels, larger dilations). Engine adapter, 336 features from 6,720, 3 seeds, MD6605 instructions
  per window from the fitted model:

  | Dataset | unit (before) | cost | unit + stride 2 | cost + stride 2 |
  |---|---|---|---|---|
  | BasicMotions (6 ch, 100) | 1.000, 1.08 M | 1.000, 0.30 M | 1.000, 0.60 M | 1.000, 0.18 M |
  | Epilepsy (3 ch, 206) | 0.993, 2.29 M | 0.998, 0.51 M | 0.988, 1.30 M | 0.983, 0.31 M |
  | ERing (4 ch, 65) | 0.962, 0.77 M | 0.967, 0.20 M | 0.956, 0.46 M | 0.928, 0.13 M |
  | RacketSports (6 ch, 30) | 0.862, 0.15 M | 0.829, 0.09 M | 0.803, 0.10 M | 0.743, 0.07 M |
  | NATOPS (24 ch, 51) | 0.891, 0.57 M | 0.844, 0.19 M | 0.883, 0.34 M | 0.819, 0.14 M |

  3.6-4.5x less work at equal or better accuracy on three datasets; on very short series and on many channels it
  costs accuracy, so it is an option the search weighs against validation, not the default.
- **Position stride** (`stride: 1 / 2`, integer kernels): each feature counts every stride-th kernel output position.
  The engine, the batch C and the streaming C agree exactly (tested for stride 1, 2, 4); the streaming C skips a
  group's taps when none of its units needs the position. About 40-45 % less work; small accuracy loss except on
  very short series (RacketSports, 30 samples: -6 pt). Shared taps per dilation (`mix: dilation`) were worse than
  stride at the same cost on all five datasets.
- **Flash of the code a firmware links**: the estimate was the whole compiled `sai_features.c` (8.5 KB). It is now the
  code the chosen front end links (a stub keeping only its API, RV32 -O2, `--gc-sections`, the libgcc / libm helpers
  it pulls in): streaming MiniRocket 2.4 KB, batch integer 1.7 KB, ROCKET 1.5 KB, but spectrogram / band energy /
  MFCC 11-15 KB (libm's trigonometry, previously not counted). The MD6605 MiniRocket's front-end flash goes from
  12.9 KB to 6.9 KB.
- **On the MD6605** (bearing data, board runs, all outputs identical to SAI's bit-exact ones):

  | Configuration | Accuracy (40 test windows) | Front end vs model | Time per window (lower bound) | RAM |
  |---|---|---|---|---|
  | unit pruning (round 13) | 1.000 | 144x | 23.8 ms | 1,470 B |
  | cost-aware pruning | 0.975 | 60x | 10.0 ms | 1,134 B |
  | stride 2 | 0.950 | 70x | 11.7 ms | 1,470 B |

  On this small test split the faster configurations lose one or two windows; the search picks between them on
  validation accuracy and the latency budget.

### Round 15 (engine 0.16.0): your architectures as AutoML candidates

- **Sources:** architecture-library entries (built-in, or your organisation's), model-pool template sizes (including
  the ones SAI researchers publish from Studio) and any inline spec (a JSON list of layers) are searched next to the
  built-in families in the same study (`architectures`, `templates`, `custom_specs` on `POST /api/automl/studies`;
  a "Your architectures" picker on the AutoML page, with each library entry's fit checked on the chosen dataset).
- **What is searched:** each architecture's width (x0.5, x0.75, x1, x1.5, x2 on every conv / pwconv / fc width and
  recurrent size; the head follows the task; attention widths stay multiples of the heads) and its training settings
  (learning rate, weight decay, batch). Same split plan, sealed test, early stopping, distillation and seeds as the
  built-in families; convolutional specs are ranked on the simulated INT8 twin like the built-in networks.
- **Costed with SAI's plans:** every configuration goes through the SAI profiler (random-weight INT8 graph -> SAI's
  plan search on the target boards) before it trains, exactly as the built-in networks do, so the RAM / flash /
  latency limits and objectives, the pre-screen and the Pareto front apply to custom architectures too. The
  optimisation relies on SAI's plans: AutoML chooses the architecture and its width, SAI decides the memory layout
  and schedule of each one.
- **Deployable by construction:** a spec can only use the operators SAI compiles (archspec); one that does not build
  on the dataset's input (or a library entry made for another input kind or task) is skipped with the reason, and a
  study whose chosen architectures all fail is refused before it starts. A frozen winner becomes a platform project
  with that architecture: the normal pipeline retrains it, SAI compiles it, the firmware runs on the emulated MCU
  over the test split. Checked end to end: the library's CNN-1D S won a bearing study against `cnn1d`, became a
  project (1,744 B RAM, 5.8 KB flash on MD6605), bit-exact accuracy 0.925, device outputs 100 % identical.
- **Engine changes (no behaviour change for existing candidates):** custom candidates carry `options` (passed to
  their adapter) and may opt into the INT8 twin (`deploy.int8_twin`); `models` may list `"auto"` next to custom
  models; a study re-registers its custom models whenever it is opened (freeze, evaluate, export in another
  process); `DeepAdapter` builds its network through an overridable `_build`, which the platform's `SpecAdapter`
  uses to train `archspec.SpecNet` with the engine's training loop. Scope: classification and regression
  (anomaly autoencoders from the library are not candidates yet).

### Round 16 (engine 0.17.0): structure search, INT8 and anomaly for your architectures, a broader benchmark

- **Structure search over your architectures:** besides width, each library / pool / custom architecture searches
  its depth (x0.5, x0.75, x1, x1.5 feature layers: truncate, or repeat the last one at stride 1), kernel sizes (-2, 0,
  +2) and dilation (x1, x2). All 888 variants of the 37 library classification / regression entries build with SAI
  operators; every variant is costed with SAI's plans before it trains; the evolution sampler explores them by
  mutation (`arch_structure`, on by default; a checkbox on the AutoML page).
- **INT8 twin for recurrent / attention specs:** LSTM, GRU, RNN and attention specs are ranked on the simulated INT8
  model like the convolutional ones.
- **Autoencoders for anomaly detection:** the library's autoencoders (ae-s / m / l) and any spec become anomaly
  candidates (the head reconstructs the window, up to 4,096 values; the engine calibrates the alarm threshold as for
  its own autoencoder; INT8 twin; SAI-costed; promotable).
- **Broader benchmark** (`tools/benchmark_suite.py`, `docs/BENCHMARK.md`): 30 datasets (18 UCR, 8 UEA, 4 platform
  demos) x 5 MCU-deployable methods x 3 seeds, official test splits, fixed default configurations, SAI-costed MD6605
  resources:

  | Method | Mean accuracy | Mean rank (95 % CI) | vs cnn1d (W / T / L, p) | Fits MD6605 | Median RAM |
  |---|---|---|---|---|---|
  | MiniRocket (integer, 336 features) | 0.947 | 1.72 (1.43-2.02) | 20 / 4 / 6, p = 0.0004 | 28 / 30 | 1,226 B |
  | MiniRocket, cost-aware | 0.898 | 2.47 (2.02-2.93) | 19 / 3 / 8, p = 0.034 | 29 / 30 | 1,150 B |
  | cnn1d (built-in) | 0.842 | 3.22 (2.78-3.67) | reference | 30 / 30 | 1,496 B |
  | CNN-1D S (library) | 0.856 | 3.38 (2.98-3.77) | 13 / 4 / 13, p = 0.60 | 30 / 30 | 756 B |
  | DS-TCN S (library) | 0.801 | 4.22 (3.90-4.52) | 8 / 3 / 19, p = 0.011 | 30 / 30 | 680 B |

  MiniRocket is the strongest deployable default; it does not fit the MD6605 on the 24-channel / long-window sets
  (its ring buffer grows with channels x reach). Cost-aware pruning costs 4.9 points on average over 30 datasets
  (more than the 5-dataset study of round 14 showed): it stays an option the search weighs, not the default. The
  library's CNN-1D S equals the built-in CNN at half the RAM. Fixed configurations without search; small test sets
  (Beef, Coffee: 28-30 windows) make some per-dataset numbers coarse.
- **Production readiness:** PostgreSQL, object storage, backup / restore drill and load test: see docs/OPERATIONS.md.

### Round 17 (engine 0.18.0): smarter defaults

- **Benchmark winner first:** on sequence classification / regression studies the defaults stage tries integer
  MiniRocket with the benchmark configuration (6,720 features, 5 % kept by unit pruning, max dilation 8) before the
  other families (`study.SEQUENCE_FIRST`); the others keep their defaults and order. When it does not fit the board,
  the defaults stage tries smaller streaming rings of the same configuration, largest first
  (`study.ring_fallbacks`: fewer channels, shorter dilation).
- **Many-channel streaming MiniRocket:** the streaming C front end keeps ring buffers only for the channels the
  units read (`sai_minirocket_stream_init_remap`: ring row -> input channel table `sai_frontend_ring_src`, units'
  channels as ring rows; the header and firmware emit them), and the search gains `max_channels` (12 / 8 / 4 / 2:
  a first MiniRocket ranks the channels by head weight, the units then read only the best ones) and max dilation 2.
  Engine, batch C and streaming C stay bit-exact (tests under ASan / UBSan); RAM estimates (engine and platform)
  count ring rows x ring length; STREAM_COST re-fitted on QEMU with 61 configurations incl. 12 / 24 channels
  (median error 2.1 %, max 10.6 %). Fixed configuration, 3 seeds, front-end RAM:

  | Dataset | Configuration | Accuracy | Front-end RAM |
  |---|---|---|---|
  | NATOPS (24 x 51) | benchmark (all channels) | 0.896 | 3,444 B (does not fit 2 KB) |
  | | max dilation 2 (the defaults stage's fallback) | 0.870 | 1,908 B |
  | | max_channels 12 / 8 / 4 | 0.902 / 0.839 / 0.815 | 2,268 / 1,876 / 1,484 B |
  | ArticularyWordRecognition (9 x 144) | benchmark | 0.990 | 2,262 B (does not fit) |
  | | max dilation 4 / max_channels 4 | 0.980 / 0.980 | 1,686 / 1,612 B |

- **Benchmark with search** (`tools/benchmark_suite.py --search`, second section of docs/BENCHMARK.md): a smoke
  study per (dataset, family), 8 configurations, MD6605 pre-screen. MiniRocket: 0.951 mean over 8 datasets (fixed
  0.950), and on NATOPS 0.872 within 1,908 B where the fixed configuration (0.896) does not fit. The smoke CNN
  (12 epochs) falls well below the fixed one trained 40-400 epochs (0.779 vs 0.888): the smoke preset is too short
  for deep models on small sets.
- **Preview** (`POST /api/automl/preview`, AutoML page): before a study starts, every family that would run with
  its first configuration, its pre-screen fit per board (SAI + front end, or the front end's estimate alone,
  flagged, without SAI) and an accuracy prior from the 5 nearest benchmark datasets (channels, length, classes,
  training windows); a prior, not a prediction.

### Round 18 (engine 0.19.0): quantization-aware fine-tuning and the Pareto view

- **QAT kept only when it helps** (`quantization.qat`: `auto` (default) | `always` | `off`; `qat_min_drop` 0.01,
  `qat_epochs` 3, `qat_min_steps` 200; the legacy `mode: qat` means `always`). Per fold, after the fit: the INT8
  twin is scored on the fold's early-stopping part (held out of the fit, never the scored validation fold); `auto`
  fine-tunes when INT8 loses more than `qat_min_drop` against float there (relative loss for error metrics). The
  fine-tune runs on a copy: activation ranges calibrated once and fixed, weights fake-quantized per output channel
  (per tensor for recurrent matrices), straight-through gradients, a tenth of the learning rate, within what is left
  of the fold's time share (the study deadline included), so it counts against the study budget and never exceeds
  it. The copy replaces the model only when its INT8 twin is strictly better on that part; otherwise PTQ stays.
  Every fold records PTQ and QAT INT8 on the validation fold (both measured, whichever is kept), every trial
  `primary_float`, `primary_int8_ptq`, `primary_int8_qat` and a `qat` summary (folds ran / kept, seconds, reasons);
  the refit repeats QAT when it was kept on most folds, and a project built from the selection inherits it
  (`training.qat`: always / auto / off).
- **INT8 of your architectures exactly as deployed:** for SAI Core architectures (library, pool / Studio and inline
  specs) the twin and QAT now use the platform exporter's scheme (BatchNorm folded, the exporter's calibration with
  its percentile clipping, per-channel weights, pools keeping their input's scale). Checked against SAI's bit-exact
  host program on the TEST sets (training seed 17; PTQ and QAT models):

  | Dataset | Architecture | Model | Twin accuracy | SAI bit-exact accuracy | Argmax agreement |
  |---|---|---|---|---|---|
  | GunPoint (150) | CNN-1D S | PTQ / QAT | 0.900 / 0.987 | 0.900 / 0.987 | 100 % / 100 % |
  | Meat (60) | CNN-1D S | PTQ / QAT | 0.533 / 0.750 | 0.517 / 0.733 | 98.3 % / 98.3 % |
  | Meat (60) | Res-TCN S | PTQ / QAT | 0.617 / 0.667 | 0.617 / 0.633 | 96.7 % / 91.7 % |
  | Beef (30) | Res-TCN S | PTQ / QAT | 0.567 / 0.767 | 0.567 / 0.767 | 100 % / 100 % |
  | Coffee (28) | DS-TCN S | PTQ / QAT | 0.929 / 0.893 | 0.929 / 0.893 | 100 % / 100 % |
  | FaceFour (88) | Res-TCN S | PTQ / QAT | 0.625 / 0.682 | 0.659 / 0.693 | 96.6 % / 98.9 % |

  The built-in cnn1d and recurrent networks keep the engine's generic simulation (min / max ranges, BatchNorm not
  folded); SAI's front end quantizes recurrent / attention networks itself.
- **Measured** (`tools/qat_benchmark.py`: the 30 benchmark datasets, 5 networks, seeds 17 / 18 / 19 = 450 runs,
  benchmark_suite's training recipe, accuracy on the official TEST sets; QAT 3 epochs / at least 200 steps, always
  run so its effect is visible, and the engine's `auto` rule applied on the 20 % early-stopping part):

  | Network (INT8 twin) | Float | PTQ | QAT (always kept) | Auto (engine rule) | Auto fine-tuned / kept (runs) | QAT s |
  |---|---|---|---|---|---|---|
  | cnn1d (generic) | 0.842 | 0.825 | 0.850 | 0.840 | 16 / 13 of 90 | 3.8 |
  | CNN-1D S (exporter) | 0.856 | 0.849 | 0.853 | 0.852 | 8 / 5 of 90 | 1.5 |
  | DS-TCN S (exporter) | 0.801 | 0.790 | 0.805 | 0.795 | 7 / 5 of 90 | 2.0 |
  | Res-TCN S (exporter) | 0.863 | 0.854 | 0.864 | 0.861 | 7 / 6 of 90 | 2.6 |
  | GRU S (generic) | 0.595 | 0.597 | 0.602 | 0.597 | 4 / 2 of 90 | 14.7 |
  | **all 450 runs** | 0.792 | 0.783 | 0.795 | 0.789 | 42 / 31 | 4.9 (fit 10.7) |

  Where PTQ loses more than 1 point on TEST (mean of 3 seeds; cost: SAI's MD6605 plan from docs/BENCHMARK.json,
  unchanged by QAT, which only moves weights):

  | Dataset | Network | Float | PTQ | QAT | Δ QAT - PTQ | Auto | Auto kept | QAT s | MD6605 RAM / flash / latency |
  |---|---|---|---|---|---|---|---|---|---|
  | Meat | cnn1d | 0.611 | 0.333 | 0.611 | +0.278 | 0.611 | 3/3 | 8.6 | 2,072 B / 9,190 B / 74.4 ms |
  | Meat | DS-TCN S | 0.733 | 0.494 | 0.628 | +0.133 | 0.628 | 3/3 | 3.9 | 920 B / 5,552 B / 4.0 ms |
  | Meat | Res-TCN S | 0.667 | 0.461 | 0.578 | +0.117 | 0.578 | 2/3 | 6.1 | – |
  | GunPoint | cnn1d | 0.858 | 0.682 | 0.796 | +0.113 | 0.809 | 2/3 | 0.9 | 1,232 B / 9,100 B / 24.9 ms |
  | Meat | CNN-1D S | 0.794 | 0.606 | 0.706 | +0.100 | 0.678 | 1/3 | 3.1 | 1,016 B / 5,778 B / 7.3 ms |
  | Beef | DS-TCN S | 0.289 | 0.278 | 0.367 | +0.089 | 0.278 | 0/3 | 2.0 | 960 B / 5,544 B / 4.2 ms |
  | Beef | Res-TCN S | 0.444 | 0.411 | 0.489 | +0.078 | 0.478 | 1/3 | 2.7 | – |
  | ECGFiveDays | DS-TCN S | 0.710 | 0.642 | 0.715 | +0.073 | 0.642 | 0/3 | 0.9 | 648 B / 5,216 B / 1.2 ms |
  | ECGFiveDays | cnn1d | 0.648 | 0.612 | 0.677 | +0.065 | 0.612 | 0/3 | 1.5 | 1,232 B / 9,064 B / 22.6 ms |
  | FaceFour | Res-TCN S | 0.636 | 0.614 | 0.678 | +0.064 | 0.625 | 1/3 | 2.0 | – |
  | Plane | cnn1d | 1.000 | 0.965 | 1.000 | +0.035 | 1.000 | 1/3 | 3.4 | 1,208 B / 9,322 B / 24.0 ms |
  | GunPoint | DS-TCN S | 0.900 | 0.887 | 0.913 | +0.027 | 0.887 | 0/3 | 0.8 | 664 B / 5,276 B / 1.3 ms |
  | TwoLeadECG | cnn1d | 0.958 | 0.927 | 0.950 | +0.024 | 0.927 | 0/3 | 0.6 | 1,040 B / 9,064 B / 13.6 ms |
  | Trace | cnn1d | 0.943 | 0.907 | 0.930 | +0.023 | 0.957 | 1/3 | 7.5 | 1,592 B / 9,234 B / 45.5 ms |
  | GunPoint | CNN-1D S | 0.964 | 0.938 | 0.958 | +0.020 | 0.967 | 1/3 | 0.5 | 696 B / 5,474 B / 2.4 ms |
  | ToeSegmentation1 | DS-TCN S | 0.817 | 0.807 | 0.825 | +0.018 | 0.807 | 0/3 | 1.7 | 744 B / 5,394 B / 2.5 ms |
  | Coffee | cnn1d | 0.857 | 0.845 | 0.857 | +0.012 | 0.869 | 1/3 | 1.3 | 1,616 B / 9,136 B / 47.5 ms |
  | Coffee | Res-TCN S | 0.988 | 0.964 | 0.976 | +0.012 | 0.964 | 0/3 | 0.9 | – |
  | FaceFour | cnn1d | 0.549 | 0.534 | 0.538 | +0.004 | 0.534 | 0/3 | 2.8 | 1,784 B / 9,234 B / 58.2 ms |
  | Coffee | DS-TCN S | 0.964 | 0.952 | 0.952 | +0.000 | 0.952 | 0/3 | 1.0 | 752 B / 5,396 B / 2.5 ms |

  Findings: PTQ loses more than 1 point on 20 of 150 (dataset, network) pairs; there QAT never did worse than PTQ
  (19 better, 1 equal), by +0.064 on average. Over all runs QAT is not free of risk (worse than PTQ on 136 of 450
  runs, better on 185): hence the keep rule. The `auto` rule recovers part of it (+0.6 points over PTQ on average)
  but misses many cases: on these small UCR training sets the 20 % early-stopping part holds from 6 to a few dozen windows, too few
  to see a 1-point loss, and 8 of 31 kept fine-tunes were worse than PTQ on TEST (21 better). `always` with the same
  keep rule would have averaged 0.7915 (equal to float); `auto` stays the default because it spends no time where
  INT8 already matches float. A fine-tune costs about half a fit here (4.9 s vs 10.7 s, single thread).
- **Pareto view** (`sai_automl.pareto`, `GET /api/automl/studies/{id}/pareto`, study page): every evaluated
  configuration (leaderboard rows and search trials not re-evaluated on the shortlist) as its INT8 metric against
  SAI's planned RAM, flash and latency per board; the front over every known cost axis and one front per axis;
  ties never dominate each other, a configuration with an unknown cost is on no front for that axis (listed, not
  guessed). The response carries the board budget lines (AI arena + stack, AI ROM), the study's limits, and the
  pick with why (pick rule, on the front or dominated by which trial). The page draws an SVG scatter with an axis
  selector (RAM / flash / latency), the front as a staircase, budget lines, hover details (float / PTQ / QAT, costs,
  feasibility) and "Use this model", which freezes that trial exactly as "Freeze the best feasible" does (any
  completed trial can now be frozen), after which "Build it with SAI" makes the project.

### Round 19 (engine 0.20.0): QAT's `auto` rule sized to its decision data

Round 18's `auto` decided on the fold's early-stopping part: fine-tune when INT8 loses more than `qat_min_drop`
(1 point) there, keep the copy when its INT8 is strictly better there. On small data that part holds 4 to 72
windows in the benchmark (median 13; in a study it is 15 % of a fold's training part, smaller still), so a 1-point
loss is invisible (one window is 1.4 to 25 points) and most ties threw a useful fine-tune away.

- **Trigger: fine-tune unless the hold-out can show INT8 is fine.** With n held-out windows and no INT8 loss seen,
  the true loss can still be up to 1 - 0.05^(1/n) at 95 % (the "rule of three", ~3/n). So `auto` now also
  fine-tunes when the decision part has fewer than `qat_min_windows(qat_min_drop)` windows (299 for 1 point, 59
  for 5 points), and skips only when a part at least that large shows a loss within the threshold. A loss above
  the threshold still triggers at any size. Data-size aware by construction: QAT costs nothing extra on large data
  where the hold-out can see the loss, and the fine-tune is cheap on small data (at least `qat_min_steps` 200
  optimiser steps). Rejected: using INT8-vs-float argmax agreement on the fit part as extra evidence: the network
  fits those windows confidently, so it overstates agreement (the fit part showed 100 % agreement in 142 of the
  first 164 runs, 11 of which then lost more than 1 point on TEST).
- **Keep: better, or tied with a lower cross-entropy.** The copy is kept when its INT8 is better than PTQ on the
  decision part, or equal there and its cross-entropy of the true class there is lower (classification; for other
  metrics a tie keeps PTQ). A kept copy is never worse than PTQ on the decision part. Implemented as
  `sai_automl.trial.qat_trigger` / `qat_keep`; every fold's `qat` record carries `decide_windows`, the trigger
  reason and, on a tie, both cross-entropies.
- **Chosen on one half, reported on the other.** `tools/qat_benchmark.py` (extended, not replaced) now records what
  any rule can see per run (the early-stopping windows each model gets right, the cross-entropies there, argmax
  agreement with float) and compares rules offline on the same 450 fits (30 datasets x 5 networks x 3 seeds, the
  same fits as round 18: its numbers reproduce exactly). The rule was chosen on the selection half (GunPoint,
  Coffee, TwoLeadECG, SonyAIBORobotSurface1, ECGFiveDays, Trace, SyntheticControl, Beef, ToeSegmentation1,
  BasicMotions, ERing, NATOPS, Libras, demo bearing, demo har; seed 17) among the keep variants with the size
  trigger, by mean TEST INT8 accuracy; then measured on the other 15 datasets with seeds 18 / 19.

  | Part (runs) | Float | PTQ | Old auto | **New auto** | Always + strict keep | QAT always kept | Keep unless worse* |
  |---|---|---|---|---|---|---|---|
  | selection: half the datasets, seed 17 (75) | 0.8298 | 0.8203 | 0.8281 | **0.8315** | 0.8288 | 0.8288 | 0.8295 |
  | **held out: other datasets, seeds 18/19 (150)** | 0.7603 | 0.7512 | 0.7593 | **0.7636** | 0.7634 | 0.7666 | 0.7689 |
  | held-out datasets, seed 17 (75) | 0.7745 | 0.7585 | 0.7669 | **0.7661** | 0.7674 | 0.7712 | 0.7718 |
  | selection datasets, seeds 18/19 (150) | 0.8122 | 0.8081 | 0.8099 | **0.8165** | 0.8130 | 0.8177 | 0.8173 |
  | all (450) | 0.7915 | 0.7829 | 0.7889 | **0.7930** | 0.7915 | 0.7947 | 0.7956 |

  \* size trigger, keep when INT8 is not worse on the decision part (ties go to QAT); not chosen: it was behind
  the cross-entropy tie-break on the selection half (0.8295 vs 0.8315), though ahead on the held-out half.

  | All 450 runs | Fine-tuned | Kept | Final INT8 worse than PTQ on TEST | Better | QAT s per run |
  |---|---|---|---|---|---|
  | old auto (round 18) | 42 | 31 | 8 | 21 | 0.16 |
  | **new auto** | 450 | 270 | 61 | 112 | 1.65 |
  | always + strict keep | 450 | 77 | 17 | 55 | 1.65 |
  | QAT always kept | 450 | 450 | 136 | 185 | 1.65 |

  | Network (all 450 runs) | Float | PTQ | Old auto | New auto | New auto worse than PTQ (runs) | QAT s / fit s |
  |---|---|---|---|---|---|---|
  | cnn1d (generic) | 0.842 | 0.825 | 0.840 | 0.842 | 12 of 90 | 1.2 / 2.2 |
  | CNN-1D S (exporter) | 0.856 | 0.849 | 0.852 | 0.856 | 17 of 90 | 0.6 / 1.5 |
  | DS-TCN S (exporter) | 0.801 | 0.790 | 0.795 | 0.804 | 14 of 90 | 0.7 / 2.2 |
  | Res-TCN S (exporter) | 0.863 | 0.854 | 0.861 | 0.865 | 10 of 90 | 1.0 / 2.3 |
  | GRU S (generic) | 0.595 | 0.597 | 0.597 | 0.599 | 8 of 90 | 4.8 / 10.1 |

  Findings: on the fully held-out half new auto gains +1.25 points over PTQ against old auto's +0.82 (0.7636 vs
  0.7593); on the held-out datasets with the selection seed it is slightly behind old auto (0.7661 vs 0.7669,
  -0.08 points), and ahead on the other two parts; over all runs it reaches float (0.7930 vs 0.7915) where old auto recovered 0.6
  of 0.9 points. On the 21 (dataset, network) pairs where PTQ loses more than 1 point on TEST it averages 0.747
  (old auto 0.735, QAT 0.751, float 0.762, PTQ 0.691). The cost is honest too: the final INT8 model is worse
  than PTQ on TEST in 61 of 450 runs (old auto 8, because it rarely acted), better in 112; of the 270 kept
  fine-tunes 61 were worse on TEST (23 %, old auto 8 of 31 = 26 %): a few dozen held-out windows cannot do much
  better. Time: on these small sets auto now fine-tunes every fold, adding about 45 % to the training time (QAT
  1.65 s against a 3.6 s fit per run here; round 18's machine measured 4.9 s / 10.7 s), which a time-budgeted
  study pays in fewer trials. The fine-tune still runs only within what is left of the fold's time share and the
  study deadline (it is skipped when nothing is left); `qat: off` or a larger `qat_min_drop` (fewer windows
  needed: 59 at 5 points) trade it back. Large data is unaffected: with 299 or more held-out windows the rule is
  round 18's.

### Round 20: projects use the same QAT rule

Project training (`backend/pipeline.py`, `training.qat`) had its own fixed rule: fine-tune a size when its PTQ
INT8 lost more than 0.01 on the validation split, keep the fine-tune when strictly better there. The validation
split is the trainer's early-stopping hold-out, i.e. exactly the decision data round 19 sized the rule for, and on
project-sized data it is small (median 60 windows in the benchmark below), so the old rule almost never acted.

- **Same rule, imported, not copied.** `backend/qat_rule.py` calls the engine's `qat_trigger`, `qat_min_windows`,
  `qat_keep` and `class_nll` (`sai_automl.trial`, loaded the way `automl_bridge.engine()` loads the engine) on the
  validation split; the test split the job reports is never used. `auto` fine-tunes when PTQ loses more than
  `training.qat_min_drop` (new setting, default 0.01) there or when the split has fewer than
  `qat_min_windows(qat_min_drop)` windows (299 for 0.01); the fine-tune is kept when its INT8 is better there, or
  equal with a lower true-class cross-entropy (classification; ties keep PTQ for regression / anomaly). `always`
  fine-tunes every size and now uses the same keep rule (before: strictly better only); `off` never fine-tunes.
  `qat_epochs` and cancellation behave as before. Classification decides on the exact fraction of windows right
  (the reported accuracy is rounded to 4 decimals); anomaly keeps the pipeline's drop scale (a tenth of the
  relative change of the reconstruction error / AUC).
- **Recorded and shown.** Every size's result carries `qat`: mode, threshold, `hold_out_windows`, `min_windows`,
  float / PTQ / QAT scores on the hold-out, the drop, the trigger reason, whether it ran and was kept, the keep
  reason, both cross-entropies on a tie, epochs and seconds. The job log has one line per size; the job page shows
  it under the "Model sizes" table (and "fine-tune kept / not kept" in the Quant column).
- **Evidence.** `tools/project_qat_benchmark.py`: project-default training (the template architecture per size,
  the platform's 70 / 15 / 15 split, default preprocessing and trainer settings, the pipeline's PTQ export and
  QAT fine-tune) on the built-in templates' synthetic data (9 templates, 80-120 per class), 16 UCR / UEA sets
  (official TRAIN + TEST pooled, then split like a project, `har-imu` architecture) and larger projects (three
  templates at 500 per class, 300-450 validation windows, plus UWaveGestureLibrary, 64); sizes tiny / small / base, seeds 0-4; 435 runs. QAT is always
  measured and both rules are applied offline to the same fits; everything is scored on the TEST split.

  | Part (runs) | Float | PTQ | Old rule | **New rule** | QAT always kept |
  |---|---|---|---|---|---|
  | classification, demo templates (105) | 0.9844 | 0.9841 | 0.9841 | **0.9855** | 0.9853 |
  | classification, UCR / UEA (240) | 0.9423 | 0.9375 | 0.9402 | **0.9415** | 0.9412 |
  | classification, larger projects (60) | 0.9481 | 0.9461 | 0.9461 | **0.9487** | 0.9503 |
  | classification, hold-out < 299 windows (360) | 0.9522 | 0.9486 | 0.9504 | **0.9521** | 0.9521 |
  | classification, hold-out >= 299 windows (45) | 0.9688 | 0.9689 | 0.9689 | **0.9689** | 0.9696 |
  | classification, all (405) | 0.9541 | 0.9509 | 0.9525 | **0.9540** | 0.9540 |
  | regression, battery-soh R² (15) | 0.9912 | 0.9897 | 0.9907 | **0.9943** | 0.9943 |
  | anomaly, vibration-anomaly AUC (15) | 0.9245 | 0.9709 | 0.9709 | **0.9734** | 0.9734 |

  | Rule (435 runs) | Fine-tuned | Kept | Kept but worse than PTQ on TEST | Kept and better | QAT s per run |
  |---|---|---|---|---|---|
  | old | 28 | 21 | 2 | 11 | 0.14 |
  | **new** | 390 | 315 | 22 | 62 | 1.54 |

  Findings: the new rule recovers the INT8 loss on classification (0.9540 against float 0.9541; PTQ 0.9509, old
  rule 0.9525) and is ahead of the old rule on regression and anomaly too. Per run it beats the old rule's final
  INT8 on TEST in 51 runs and is behind in 20. On the 28 runs where PTQ loses more than 1 point on TEST it averages
  0.800 (old 0.783, PTQ 0.767, float 0.838). Where the hold-out has 299+ windows the rule is the old one (no
  fine-tune in those 45 runs: PTQ lost nothing there), so larger projects are unaffected. The honest cost: of the
  315 kept fine-tunes 22 are worse than PTQ on TEST (7 %; old 2 of 21), most of them kept on a tie (249 kept on a
  tie: 12 worse, 23 better on TEST, the rest equal; 37 kept as strictly better: 8 worse, 17 better). Demo data is
  easy (most runs at 1.0), so its numbers move little. Time: on project-sized data every size is now fine-tuned:
  1.7 s of QAT against a 6.7 s float fit per size (about +25 % training time; the old rule spent 0.14 s per run on
  average). On the 299+ window projects the rule skipped it; had they fine-tuned it would have cost about 20 s against a 47 s fit
  (measured).
  `training.qat: off`, or a larger `training.qat_min_drop` (59 windows suffice at 0.05), trades it back.

## 3. What this means for the product

The differentiator is not "another AutoML": AutoGluon with foundation models already sets accuracy baselines
[15]. It is **AutoML whose search space, objectives and winners are defined by what SAI can compile, with exact
memory numbers during the search instead of after it**, plus things only we can deploy: INT8 bit-exact selection,
shared-workspace ensembles on one MCU, and foundation-model knowledge distilled into kilobyte students.
Suggested order: N1 -> N3 -> N2 -> N4 (search efficiency and correctness against SAI), then N6 / N7 (closing the
anomaly gap with deployable thresholds), then X1 / X2 (the two features competitors cannot match).

## Sources

1. [Affordable HW-NAS for ultra-low-power platforms (arXiv 2606.16290)](https://arxiv.org/abs/2606.16290)
2. [HW-NAS on embedded devices under 512 MB RAM (arXiv 2606.14824)](https://arxiv.org/abs/2606.14824)
3. [ENAS: efficient HW-NAS for TinyML on MCUs (arXiv 2609.30272)](https://arxiv.org/abs/2609.30272)
4. [MCUFlowNet: HW-NAS for optical flow on MCUs (arXiv 2611.08147)](https://arxiv.org/abs/2611.08147v1)
5. [EdgeVolution: multi-objective NAS and deployment on MCUs (Communications Engineering, 2026)](https://www.nature.com/articles/s44172-026-00708-2)
6. [MCUNet: Tiny Deep Learning on IoT Devices (arXiv 2007.10319)](https://arxiv.org/pdf/2007.10319)
7. [Bridging AI quantization and edge deployment: INT4 and INT8 (NeurIPS 2025)](https://neurips.cc/virtual/2025/132986)
8. [Quantized neural networks for microcontrollers: a review (arXiv 2508.15008)](https://arxiv.org/html/2508.15008v1)
9. [In-context freeze-thaw BO (ifBO, arXiv 2404.16795)](https://arxiv.org/pdf/2404.16795)
10. [Cost-sensitive freeze-thaw BO (NeurIPS 2025)](https://papers.nips.cc/paper_files/paper/2025/file/f7b75ff5fa544897ed71217de2aad865-Paper-Conference.pdf)
11. [Review of multi-fidelity HPO (ScienceDirect, 2025)](https://www.sciencedirect.com/science/article/pii/S2405959525000244)
12. [TabPFN-2.5 (arXiv 2511.08667)](https://arxiv.org/html/2511.08667v2)
13. [TabICLv2 (arXiv 2602.11139)](https://arxiv.org/pdf/2602.11139)
14. [TabPFN-3.5 technical report (arXiv 2609.17895)](https://arxiv.org/pdf/2609.17895)
15. [AutoGluon 1.5.0 release notes](https://auto.gluon.ai/stable/whats_new/v1.5.0.html) and [1.6.0](https://auto.gluon.ai/dev/whats_new/v1.6.0.html)
16. [Chronos-2 (arXiv 2510.15821)](https://arxiv.org/pdf/2510.15821)
17. [Moirai 2.0 (arXiv 2511.11698)](https://arxiv.org/pdf/2511.11698)
18. [LiveHouse-TS living benchmark (arXiv 2608.17299)](https://arxiv.org/pdf/2608.17299)
19. [Are time-series foundation models well calibrated? (arXiv 2510.16060)](https://arxiv.org/pdf/2510.16060)
20. [A gentle introduction to conformal time-series forecasting (arXiv 2511.13608)](https://arxiv.org/html/2511.13608v1)
21. [Conformal prediction for time-series forecasting: methods and benchmark (arXiv 2601.18509)](https://arxiv.org/html/2601.18509v1)
22. [PSEO: post-hoc stacking ensemble optimisation (AAAI)](https://ojs.aaai.org/index.php/AAAI/article/view/39934)
23. [Q(D)O-ES: population-based post-hoc ensemble selection](https://ar5iv.labs.arxiv.org/html/2307.08364)
24. [CMA-ES for post-hoc ensembling in AutoML](https://arxiv.org/html/2307.00286v1)
25. [Hardware-aware post-hoc ensembling (arXiv 2603.10582)](https://arxiv.org/pdf/2603.10582)
26. [MLE-STAR (arXiv 2506.15692)](https://arxiv.org/pdf/2506.15692)
27. [AutoKaggle (arXiv 2410.20424)](https://arxiv.org/pdf/2410.20424)
28. [MLE-Dojo (arXiv 2505.07782)](https://arxiv.org/pdf/2505.07782)
29. [MLE-Live, ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/file/61089463148cdbfe3f10d113af939285-Paper-Conference.pdf)
30. [Open-source AutoML projects in 2026 (MLJAR)](https://mljar.com/blog/open-source-automl-projects-in-2026/)
