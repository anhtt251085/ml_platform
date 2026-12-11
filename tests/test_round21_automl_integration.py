# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Round 21 integration: the fixes that span the engine areas (adapter imports, offline foundation models, per-trial
limits in the config, data root for the CLI and Study.create, metrics on broken models, job errors without paths)."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "automl"))

from sai_automl import config as C          # noqa: E402
from sai_automl import plugins, registry    # noqa: E402


def _cfg(**kw):
    c = {"schema_version": 1, "study": "s1", "task": "tabular_classification",
         "data": {"path": "d.csv", "target": "y"}}
    c.update(kw)
    return c


@pytest.mark.parametrize("path", ["os:system", "subprocess:Popen", "builtins:eval", "a._private:X", "no colon"])
def test_config_adapters_from_dangerous_modules_are_refused(path):
    with pytest.raises(ValueError):
        plugins.candidate_from_config({"id": "m", "adapter": path, "tasks": ["tabular_classification"]})


def test_allowed_imports_restrict_config_adapters(monkeypatch):
    monkeypatch.setenv("SAI_AUTOML_ALLOWED_IMPORTS", "backend")
    with pytest.raises(ValueError, match="allowed imports"):
        plugins.candidate_from_config({"id": "m", "adapter": "json:JSONDecoder", "tasks": ["tabular_classification"]})
    c = plugins.candidate_from_config({"id": "m", "adapter": "backend.automl_spec:SpecAdapter",
                                       "tasks": ["tabular_classification"]})
    assert c.adapter_path == "backend.automl_spec:SpecAdapter"


def test_make_custom_needs_a_class():
    c = plugins.candidate_from_config({"id": "m", "adapter": "json:dumps", "tasks": ["tabular_classification"]})
    with pytest.raises(TypeError, match="not a class"):
        plugins.make_custom(c)


def test_offline_pretrained_and_foundation_models_are_skipped_with_a_reason(monkeypatch, tmp_path):
    monkeypatch.setenv("SAI_AUTOML_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("SAI_AUTOML_CACHE", str(tmp_path))       # an empty weights cache
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    from sai_automl.adapters import pretrained_anomaly
    monkeypatch.setattr(pretrained_anomaly, "_cached", lambda: tmp_path / "missing.pth")
    for cid in ("patchcore", "padim"):
        why = registry.get(cid).available()
        assert why and why.startswith("blocked"), (cid, why)


def test_per_trial_memory_and_file_caps_are_validated():
    ok = C.validate(_cfg(execution={"memory_mb_per_trial": 4096, "max_file_mb": 512}))
    assert ok["execution"]["memory_mb_per_trial"] == 4096
    for bad in ({"memory_mb_per_trial": "lots"}, {"memory_mb_per_trial": 1}, {"max_file_mb": float("nan")},
                {"max_file_mb": -5}, {"memory_mb_per_trial": True}):
        with pytest.raises(C.ConfigError, match="execution"):
            C.validate(_cfg(execution=bad))


def test_portfolio_path_stays_inside_the_data_root(tmp_path):
    (tmp_path / "d.csv").write_text("a,y\n1,0\n")
    with pytest.raises(C.ConfigError, match="search.portfolio"):
        C.validate(_cfg(search={"portfolio": "/etc/portfolio.json"}), data_root=tmp_path)
    ok = C.validate(_cfg(search={"portfolio": "p/portfolio.json"}), data_root=tmp_path)
    assert ok["search"]["portfolio"] == str((tmp_path / "p" / "portfolio.json").resolve())


def test_study_create_honours_the_host_data_root(monkeypatch, tmp_path):
    from sai_automl.study import Study
    root = tmp_path / "tenant"
    root.mkdir()
    (tmp_path / "other.csv").write_text("a,y\n1,0\n")
    monkeypatch.setenv("SAI_AUTOML_DATA_ROOT", str(root))
    with pytest.raises(C.ConfigError, match="outside the data directory"):
        Study.create(_cfg(data={"path": str(tmp_path / "other.csv"), "target": "y"}),
                     tmp_path / "runs")


def test_cli_data_root_flag(tmp_path, capsys):
    from sai_automl import cli
    (tmp_path / "other.csv").write_text("a,y\n1,0\n")
    cfg = tmp_path / "s.yaml"
    cfg.write_text(f"schema_version: 1\nstudy: s1\ntask: tabular_classification\n"
                   f"data: {{path: {tmp_path / 'other.csv'}, target: y}}\n")
    (tmp_path / "tenant").mkdir()
    assert cli.main(["--data-root", str(tmp_path / "tenant"), "validate", str(cfg)]) == 2
    assert "outside the data directory" in capsys.readouterr().err
    assert cli.main(["--data-root", str(tmp_path), "validate", str(cfg)]) == 0


def test_a_model_broken_on_most_rows_has_no_classification_score():
    from sai_automl import metrics as M
    y = np.arange(100) % 3
    p = np.full((100, 3), np.nan)
    m = M.compute("tabular_classification", y, p, 3, False)
    assert M.value(m, "balanced_accuracy") is None and M.value(m, "accuracy") is None


def test_job_errors_carry_no_server_paths():
    from backend import config, jobqueue
    msg = jobqueue._scrub(f"OSError: cannot read {config.DATA_DIR}/automl/j1/study.sqlite via /usr/lib/x/y.py "
                          "see https://example.com/a/b")
    assert str(config.DATA_DIR) not in msg and "/usr/lib" not in msg
    assert "study.sqlite" in msg and "https://example.com/a/b" in msg
