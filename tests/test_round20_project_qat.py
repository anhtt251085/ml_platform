# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Round 20: project training (backend/pipeline.py, training.qat) decides on QAT with the AutoML engine's
hold-out-aware rule (sai_automl.trial.qat_trigger / qat_keep / class_nll, via backend/qat_rule). The decision data
is the project's validation split (the early-stopping hold-out); every size records the hold-out size, why it
fine-tuned or not, whether the fine-tune was kept, both INT8 scores and, on a tie, both cross-entropies.
No SAI compiler needed (one end-to-end check runs only with SAI)."""

from __future__ import annotations

import os
import tempfile
import time
from types import SimpleNamespace

os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

from backend import pipeline, qat_rule, trainer  # noqa: E402


# ---- the trigger ----------------------------------------------------------------------------------------------------
def test_rule_is_the_engines():
    tr = qat_rule.engine_trial()
    from sai_automl import __version__
    assert __version__ == "0.20.0"
    rec = qat_rule.trigger("auto", "classification", 0.9, 0.9, 10)
    assert rec["min_windows"] == tr.qat_min_windows(0.01) == 299


def test_trigger_at_the_window_boundary():
    # no INT8 loss seen: fine-tune below 299 hold-out windows, skip from 299 on
    below = qat_rule.trigger("auto", "classification", 0.95, 0.95, 298, 0.01)
    at = qat_rule.trigger("auto", "classification", 0.95, 0.95, 299, 0.01)
    assert below["run"] and "too few" in below["reason"] and "298" in below["reason"]
    assert not at["run"] and "not needed" in at["reason"]
    assert below["hold_out_windows"] == 298 and at["hold_out_windows"] == 299 and at["min_windows"] == 299
    # a loss within the threshold on a large hold-out: skip; above the threshold: fine-tune at any size
    assert not qat_rule.trigger("auto", "classification", 0.95, 0.945, 5000)["run"]
    big = qat_rule.trigger("auto", "classification", 0.95, 0.93, 5000)
    assert big["run"] and "> 0.01" in big["reason"] and big["drop"] == pytest.approx(0.02)
    # qat_min_drop sizes the hold-out: 5 points needs 59 windows
    assert qat_rule.trigger("auto", "classification", 0.9, 0.9, 58, 0.05)["run"]
    assert not qat_rule.trigger("auto", "classification", 0.9, 0.9, 59, 0.05)["run"]
    # the old rule never fine-tuned without a loss above 0.01, whatever the hold-out size
    assert qat_rule.old_rule("auto", "classification", 0.95, 0.95, 1.0) == (False, False)


def test_trigger_modes_and_tasks():
    assert not qat_rule.trigger("off", "classification", 0.9, 0.5, 10)["run"]
    assert qat_rule.trigger("off", "classification", 0.9, 0.5, 10)["reason"] == "off"
    assert qat_rule.trigger("always", "classification", 0.9, 0.9, 10_000)["run"]
    und = qat_rule.trigger("auto", "anomaly", None, 0.8, 10)
    assert not und["run"] and "undefined" in und["reason"]
    # anomaly keeps the pipeline's scale: a tenth of the relative change (10 % worse reconstruction error = 0.01)
    assert qat_rule.hold_out_drop("anomaly", -0.010, -0.012) == pytest.approx(0.02)
    assert not qat_rule.trigger("auto", "anomaly", -0.010, -0.0105, 400)["run"]       # 5 % worse: 0.005
    assert qat_rule.trigger("auto", "anomaly", -0.010, -0.0125, 400)["run"]           # 25 % worse: 0.025
    assert qat_rule.trigger("auto", "regression", 0.80, 0.78, 400)["run"]


def test_score_is_exact_for_classification():
    y = np.array([0, 1] * 15000)
    out = np.zeros((len(y), 2))
    out[np.arange(len(y)), y] = 1.0
    out[0] = [0.0, 1.0]                     # one window wrong: hidden by the reported 4-decimal rounding
    assert qat_rule.score("classification", y, out, 1.0) == pytest.approx(1 - 1 / 30000)
    assert qat_rule.score("regression", y, None, 0.5) == 0.5 and qat_rule.score("anomaly", y, None, None) is None


# ---- the keep rule ----------------------------------------------------------------------------------------------
def _logits(y, conf, wrong=()):
    out = np.zeros((len(y), 3))
    out[np.arange(len(y)), y] = conf
    for i in wrong:
        out[i] = 0.0
        out[i, (y[i] + 1) % 3] = conf
    return out


def test_keep_better_worse_and_tie():
    y = np.arange(30) % 3
    assert qat_rule.keep("classification", 0.9, 0.95)["kept"]
    worse = qat_rule.keep("classification", 0.9, 0.85)
    assert not worse["kept"] and "worse" in worse["reason"]
    # tie: kept only with a lower cross-entropy of the true class, both recorded
    sure, unsure = _logits(y, 4.0, wrong=[0]), _logits(y, 1.0, wrong=[0])
    tie_k = qat_rule.keep("classification", 29 / 30, 29 / 30, y, unsure, sure, 3)
    assert tie_k["kept"] and tie_k["nll_qat"] < tie_k["nll_ptq"] and "lower cross-entropy" in tie_k["reason"]
    tie_n = qat_rule.keep("classification", 29 / 30, 29 / 30, y, sure, unsure, 3)
    assert not tie_n["kept"] and tie_n["nll_qat"] > tie_n["nll_ptq"]
    # ties keep PTQ for other tasks (no cross-entropy); an undefined QAT score never wins
    assert not qat_rule.keep("regression", 0.8, 0.8)["kept"] and "nll_qat" not in qat_rule.keep("regression", 0.8, 0.8)
    assert not qat_rule.keep("classification", 0.8, None)["kept"]
    assert qat_rule.keep("regression", 0.8, 0.81)["kept"]


def test_never_worse_than_ptq_on_the_decision_data():
    rng = np.random.default_rng(0)
    kept_ties = 0
    for _ in range(300):
        n = int(rng.integers(5, 60))
        y = rng.integers(0, 3, n)
        po, qo = rng.normal(size=(n, 3)) * 2, rng.normal(size=(n, 3)) * 2
        p, q = qat_rule.score("classification", y, po, None), qat_rule.score("classification", y, qo, None)
        rec = qat_rule.keep("classification", p, q, y, po, qo, 3)
        if rec["kept"]:
            assert q >= p
            if q == p:
                kept_ties += 1
                assert rec["nll_qat"] < rec["nll_ptq"]
    assert kept_ties > 0                     # the tie-break did act in this sample


# ---- the pipeline step ------------------------------------------------------------------------------------------
def _ctx(tmp_path):
    logs = []
    return SimpleNamespace(dir=tmp_path, log=logs.append, metric=lambda s, d: None, cancelled=lambda: False,
                           logs=logs)


def _trained(n=200, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2, 1, 32)).astype(np.float32)
    y = (X[:, 0].mean(axis=(1, 2)) > 0).astype(int)
    idx = trainer.split(y, "classification")
    spec = trainer.build_spec([{"op": "conv", "out": 4}, {"op": "gap"}], X, "classification", 2)
    net, _ = trainer.train(spec, X, y, idx, "classification", epochs=3, min_steps=20)
    return X, y, idx, {"size": "tiny", "net": net, "threshold": None}


def _m(out, xs, ys, v):
    return trainer.metrics("classification", ys, out, ["a", "b"])


def _run(tmp_path, qat, **kw):
    X, y, idx, v = _trained(**kw)
    tcfg = trainer.normalize_training({"qat": qat, "qat_epochs": 1})
    ctx = _ctx(tmp_path)
    path = pipeline.quantize_variant(ctx, v, X[idx["train"]][:64], X, y, idx, "classification", ["a", "b"], None,
                                     tcfg, 3, _m)
    return ctx, v, path, idx


def test_off_runs_no_finetune(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("qat off must not fine-tune")
    monkeypatch.setattr(trainer, "qat_finetune", boom)
    ctx, v, path, idx = _run(tmp_path, "off")
    assert v["quant_method"] == "PTQ" and path.exists() and not list(tmp_path.glob("*_qat.onnx"))
    assert v["qat"]["mode"] == "off" and not v["qat"]["ran"] and not v["qat"]["kept"] and v["qat"]["reason"] == "off"
    assert any("QAT off" in m for m in ctx.logs)


def test_auto_small_hold_out_records_the_decision(tmp_path):
    ctx, v, path, idx = _run(tmp_path, "auto")
    r = v["qat"]
    n_val = len(idx["val"])
    assert n_val < 299
    assert r["mode"] == "auto" and r["hold_out_windows"] == n_val and r["min_windows"] == 299 and r["threshold"] == 0.01
    assert r["run"] and r["ran"] and ("too few" in r["trigger"] or "> 0.01" in r["trigger"])
    for k in ("float", "ptq", "qat", "qat_value", "kept", "reason", "epochs", "seconds", "drop"):
        assert k in r, k
    assert r["epochs"] >= 1 and r["seconds"] >= 0
    if r["kept"]:
        assert r["qat"] >= r["ptq"] and v["quant_method"] == "QAT"
    else:
        assert r["qat"] is None or r["qat"] <= r["ptq"]
        assert v["quant_method"] == "PTQ"
    if r["qat"] == r["ptq"]:
        assert r["nll_qat"] is not None and r["nll_ptq"] is not None and r["kept"] == (r["nll_qat"] < r["nll_ptq"])
    assert path.exists() and not list(tmp_path.glob("*_qat.onnx"))
    assert any("hold-out" in m and "needs 299" in m for m in ctx.logs)
    assert qat_rule.summary(r) in "\n".join(ctx.logs)
    # the record is JSON-safe (it goes into the job's result)
    import json
    json.dumps(r)


def test_auto_large_clean_hold_out_skips(tmp_path, monkeypatch):
    called = []
    real = trainer.qat_finetune
    monkeypatch.setattr(trainer, "qat_finetune", lambda *a, **k: called.append(1) or real(*a, **k))
    X, y, idx, v = _trained(n=2400)
    tcfg = trainer.normalize_training({"qat": "auto", "qat_epochs": 1, "qat_min_drop": 0.5})   # 5 windows suffice
    ctx = _ctx(tmp_path)
    pipeline.quantize_variant(ctx, v, X[idx["train"]][:64], X, y, idx, "classification", ["a", "b"], None,
                              tcfg, 3, _m)
    r = v["qat"]
    assert r["hold_out_windows"] == len(idx["val"]) >= r["min_windows"] == 5
    assert not r["run"] and not r["ran"] and not called and "not needed" in r["reason"]
    assert v["quant_method"] == "PTQ"


def test_training_setting_validated():
    assert trainer.normalize_training({})["qat_min_drop"] == 0.01
    assert trainer.normalize_training({"qat_min_drop": 0.05})["qat_min_drop"] == 0.05
    for bad in (0, 2, "x"):
        with pytest.raises(trainer.TrainCfgError):
            trainer.normalize_training({"qat_min_drop": bad})


# ---- end to end (SAI) --------------------------------------------------------------------------------------------
from backend import sai_engine as _sai_engine  # noqa: E402

need_sai = pytest.mark.skipif(not _sai_engine.available(), reason="sai CLI not installed")


@need_sai
def test_project_result_records_qat():
    from fastapi.testclient import TestClient
    from backend.app import app
    from tests.test_platform import login
    with TestClient(app) as c:
        c.headers.update(login(c))
        ds = c.post("/api/datasets/demo", json={"template_id": "gas-sense", "per_class": 40}).json()
        r = c.post("/api/projects", json={"name": "r20", "template_id": "gas-sense", "dataset_id": ds["id"],
                                          "sizes": ["tiny"], "epochs": 3, "goal": "min-ram",
                                          "training": {"qat_epochs": 1}}).json()
        jid = r["job"]["id"]
        for _ in range(600):
            j = c.get(f"/api/jobs/{jid}").json()
            if j["status"] in ("succeeded", "failed", "cancelled"):
                break
            time.sleep(1)
        assert j["status"] == "succeeded", j.get("error")
        q = j["result"]["variants"][0]["qat"]
        assert q["mode"] == "auto" and q["hold_out_windows"] < 299 and q["ran"]
        assert j["result"]["variants"][0]["quant_method"] == ("QAT" if q["kept"] else "PTQ")
        log = c.get(f"/api/jobs/{jid}/log.txt").text
        assert "hold-out" in log and "needs 299" in log
