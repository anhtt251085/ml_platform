# sai-automl — AutoML research engine

Proprietary — TLA Lab. Implements `docs/AUTOML_SPEC_v1.0.md` as a library + CLI. It is target-agnostic: the
SAI Platform (SaaS) is one host that plugs in an MCU profiler; the engine also runs standalone, local-first,
for servers, gateways or any Python application.

```bash
pip install -e "automl[all]"          # numpy + PyYAML core; scikit-learn, torch, optuna optional
automl capabilities                    # what is supported, blocked (missing dependency) or ongoing
automl validate study.yaml
automl run study.yaml                  # resumable: re-run or `automl resume STUDY` after an interruption
automl leaderboard STUDY
automl freeze STUDY                    # selection manifest; the test set is still sealed
automl evaluate STUDY --sealed-test    # opens the test set once
automl export STUDY --format onnx      # verified against the native model on development inputs
automl replay STUDY TRIAL
automl bench builtin --out bench_out  # or a suite.yaml; same split and budget for every system
```

Python:

```python
from sai_automl import AutoML
aml = AutoML("tabular_classification", study="churn", preset="standard",
             selection={"ensemble": True}, deployment={"profiler": "host"})
aml.fit(data=df, target="churned", entity="customer_id")   # or aml.fit(X, y, groups=...)
aml.freeze(); aml.evaluate(); aml.predict(new_df)
```

Tasks: tabular / sequence classification and regression, anomaly detection, forecasting. After the search:
resource-aware ensembles (`selection.ensemble`), teacher → student distillation (`selection.distill`),
freeze-thaw for deep models (`search.scheduler: freeze_thaw`), warm start from past studies
(`search.warm_start`, portfolio per tenant via `search.portfolio`).

Also: architecture search (`models: [nas1d]`, `search.sampler: evolution`), an assistive advisor
(`search.advisor`; `Study.explain()`), label-issue detection and active learning (`sai_automl.datacentric`),
a robustness suite in the sealed-test report (`robustness`), simulated INT4 next to INT8
(`quantization.research_bits: [4]`), and on-site studies whose shareable report is `sai_automl.site.share()`.

Extending: register a model or a deployment profiler from Python (`sai_automl.plugins`), from an installed
package (entry point group `sai_automl.plugins`), or name a custom adapter class in the study file:
`models: [{id: my_net, adapter: "my_pkg.models:MyAdapter", tasks: [tabular_regression]}]`.

Design rules taken from the spec: generalize the experiment machinery, not the predictor; workers never see
test rows; preprocessing is fitted per fold; unsafe split plans are refused; a candidate that cannot run is
SKIPPED with a reason; a capability is "supported" only when its contract tests pass. Hardware-aware
selection is a plugin (`DeploymentProfiler`): the SAI Platform registers one backed by the SAI compiler;
without it, resource numbers are "unknown" and never pass a hard limit.

See `docs/AUTOML_COMPATIBILITY.md` for the capability matrix and the ongoing (not yet built) features.
