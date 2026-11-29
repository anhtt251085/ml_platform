# sai-automl — AutoML research engine

Proprietary — TLA Lab. Implements the P0 core of `docs/AUTOML_SPEC_v1.0.md` as a library + CLI that the
SAI Platform (SaaS) calls; it also runs standalone, local-first, with no cloud service.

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
```

Design rules taken from the spec: generalize the experiment machinery, not the predictor; workers never see
test rows; preprocessing is fitted per fold; unsafe split plans are refused; a candidate that cannot run is
SKIPPED with a reason; a capability is "supported" only when its contract tests pass. Hardware-aware
selection is a plugin (`DeploymentProfiler`): the SAI Platform registers one backed by the SAI compiler;
without it, resource numbers are "unknown" and never pass a hard limit.

See `docs/AUTOML_COMPATIBILITY.md` for the capability matrix and the ongoing (not yet built) features.
