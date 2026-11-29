# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""sai_automl: AutoML research engine (docs/AUTOML_SPEC_v1.0.md, P0 core).

Python API (mirrors the CLI):
    from sai_automl import validate, create, open_study, capabilities
    st = create(cfg_dict, root="runs")          # or create(cfg, handle={"X": ..., "y": ..., "groups": ...})
    st.run(); st.leaderboard(); st.freeze(); st.evaluate_sealed(); st.export("onnx"); st.replay(trial_id)

Heavy libraries (scikit-learn, PyTorch, Optuna, boosting) are imported only inside adapters and trials."""

__version__ = "0.10.0"


def validate(cfg: dict) -> dict:
    from .config import validate as v
    return v(cfg)


def create(cfg: dict, root="runs", handle: dict | None = None):
    from .study import Study
    return Study.create(cfg, root, handle)


def open_study(root, study_id: str):
    from .study import open_study as o
    return o(root, study_id)


def __getattr__(name):
    if name == "AutoML":
        from .api import AutoML
        return AutoML
    raise AttributeError(name)


def capabilities() -> dict:
    from .registry import capabilities as c
    return c()
