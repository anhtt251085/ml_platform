# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Round 18 (engine 0.19.0): quantization-aware fine-tuning kept only when it improves INT8, within the study's
budget; INT8 of platform architectures exactly as the platform exports them; Pareto fronts (INT8 metric vs SAI
RAM / flash / latency per target) with the API, the promote flow and the project hand-off. No SAI compiler needed
(fake profilers stand in for it)."""

from __future__ import annotations

import copy
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))
os.environ.setdefault("SAI_PLATFORM_ADMIN_EMAIL", "admin@test.local")
os.environ.setdefault("SAI_PLATFORM_ADMIN_PASSWORD", "admin-pass-123")

import numpy as np  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "automl"))

pytest.importorskip("torch")
pytest.importorskip("sklearn")

from sai_automl import __version__  # noqa: E402
from sai_automl import config as C  # noqa: E402
from sai_automl import pareto as P  # noqa: E402
from sai_automl import trial as TR  # noqa: E402
from sai_automl.study import InlineExecutor, Study  # noqa: E402

from .test_automl_now import _rul_csv, _seq_cfg  # noqa: E402  (also registers the "fake" profiler)


def test_engine_version():
    assert tuple(int(x) for x in __version__.split(".")) >= (0, 19, 0)


# ---- the QAT keep rule ---------------------------------------------------------------------------------------------
def _onehot(labels, k=2):
    p = np.full((len(labels), k), 0.05)
    p[np.arange(len(labels)), labels] = 0.95
    return p / p.sum(1, keepdims=True)


class _Twin:
    def __init__(self, out):
        self.out = out

    def predict(self, X, output_kind="auto"):
        return self.out[: len(X)]


class _FakeAd:
    """predict -> float outputs; int8_twin -> the PTQ outputs, or the QAT outputs after qat_finetune."""

    def __init__(self, float_out, ptq_out, qat_out, epochs=2):
        self.float_out, self.ptq_out, self.qat_out, self.epochs = float_out, ptq_out, qat_out, epochs
        self.tuned, self._calls = False, [0]

    @property
    def calls(self):
        return self._calls[0]

    def __deepcopy__(self, memo):                     # QAT runs on a copy; the call count is shared
        return copy.copy(self)

    def predict(self, X, output_kind="auto"):
        return self.float_out[: len(X)]

    def int8_twin(self, X, n=256):
        return _Twin(self.qat_out if self.tuned else self.ptq_out), None

    def qat_finetune(self, train, config, budget):
        self._calls[0] += 1
        assert budget["deadline"] > time.time()             # QAT is always handed what is left of the budget
        self.tuned = self.epochs > 0
        return {"epochs": self.epochs, "seconds": 0.01, "stopped": None}


def _step(ad, y, q=None, fold_t0=None, max_seconds=1e9, task="sequence_classification", primary="accuracy",
          lower=False, deadline=None, k=2):
    qa, _ = ad.int8_twin(None)
    X = np.zeros((len(y), 1, 4))
    return TR.qat_step(ad, qa, (X, y), (X, y), X, {"lr": 1e-3}, {"max_seconds": max_seconds, "deadline": deadline,
                                                                  "seed": 0},
                       q or {"qat": "auto", "qat_min_drop": 0.01, "qat_epochs": 2}, task, k, False, primary, lower,
                       fold_t0 if fold_t0 is not None else time.time())


def test_qat_kept_only_when_its_int8_is_better():
    y = np.array([0, 1] * 10)
    good, bad = _onehot(y), _onehot(1 - y)
    half = _onehot(np.array([0, 0] * 10))                   # 50 %
    # PTQ loses 50 points, QAT recovers: kept
    rec, kept = _step(_FakeAd(good, half, good), y)
    assert rec["ran"] and rec["kept"] and kept is not None and rec["decide_qat"] == 1.0 > rec["decide_ptq"]
    assert "pred_qat" in rec and rec["epochs"] == 2
    # PTQ loses, QAT is worse still: discarded, the PTQ model stays
    rec, kept = _step(_FakeAd(good, half, bad), y)
    assert rec["ran"] and not rec["kept"] and kept is None and "PTQ model kept" in rec["reason"]
    # PTQ loses, QAT only ties: not kept (strictly better only)
    rec, kept = _step(_FakeAd(good, half, half), y)
    assert rec["ran"] and not rec["kept"] and kept is None


def test_qat_auto_off_always():
    y = np.array([0, 1] * 10)
    good, half = _onehot(y), _onehot(np.array([0, 0] * 10))
    y4 = np.array([0, 1] * 200)                             # INT8 loses nothing on a hold-out large enough to tell
    ad = _FakeAd(_onehot(y4), _onehot(y4), _onehot(y4))     # (round 19: smaller hold-outs fine-tune and compare)
    rec, kept = _step(ad, y4)
    assert not rec["ran"] and kept is None and "not needed" in rec["reason"] and ad.calls == 0
    ad = _FakeAd(good, half, good)
    rec, kept = _step(ad, y, q={"qat": "off"})
    assert not rec["ran"] and rec["reason"] == "off" and ad.calls == 0
    ad = _FakeAd(good, good, good)                          # always: runs even without a loss (and ties: not kept)
    rec, kept = _step(ad, y, q={"qat": "always", "qat_epochs": 1})
    assert rec["ran"] and ad.calls == 1 and not rec["kept"]
    # a threshold above the loss: auto skips
    rec, _ = _step(_FakeAd(good, half, good), y, q={"qat": "auto", "qat_min_drop": 0.6})
    assert not rec["ran"]
    # legacy quantization.mode "qat" = always; default auto
    assert TR.qat_mode({"mode": "qat"}) == "always" and TR.qat_mode({"mode": "ptq"}) == "auto"
    # no trainer support / no decision data
    class NoQat:
        def predict(self, X, output_kind="auto"):
            return good
    rec, _ = TR.qat_step(NoQat(), _Twin(half), (None, y), (np.zeros((20, 1, 4)), y), None, {}, {}, {"qat": "auto"},
                         "sequence_classification", 2, False, "accuracy", False, time.time())
    assert not rec["ran"] and "no QAT" in rec["reason"]
    rec, _ = TR.qat_step(_FakeAd(good, half, good), _Twin(half), (None, y), None, None, {}, {}, {"qat": "auto"},
                         "sequence_classification", 2, False, "accuracy", False, time.time())
    assert not rec["ran"] and "held-out" in rec["reason"]


def test_qat_respects_the_time_budget():
    y = np.array([0, 1] * 10)
    good, half = _onehot(y), _onehot(np.array([0, 0] * 10))
    ad = _FakeAd(good, half, good)                          # the fold's time share is used up: no fine-tune
    rec, kept = _step(ad, y, fold_t0=time.time() - 100, max_seconds=50)
    assert not rec["ran"] and "budget" in rec["reason"] and ad.calls == 0 and kept is None
    ad = _FakeAd(good, half, good)                          # the study's deadline has passed
    rec, kept = _step(ad, y, deadline=time.time() - 1)
    assert not rec["ran"] and ad.calls == 0
    ad = _FakeAd(good, half, good, epochs=0)                # the trainer ran out of time before one epoch
    rec, kept = _step(ad, y)
    assert not rec["ran"] and kept is None and "budget" in rec["reason"]


def test_qat_error_metrics_use_a_relative_loss():
    y = np.linspace(10, 20, 20)
    f, ptq, qat = y + 0.1, y + 0.3, y + 0.15         # rmse 0.1 -> 0.3 (+200 %) -> 0.15
    rec, kept = _step(_FakeAd(f, ptq, qat), y, task="sequence_regression", primary="rmse", lower=True)
    assert rec["decide_drop"] == pytest.approx(2.0, rel=1e-6) and rec["kept"] and kept is not None
    rec, kept = _step(_FakeAd(f, ptq, y + 0.5), y, task="sequence_regression", primary="rmse", lower=True)
    assert rec["ran"] and not rec["kept"]


def test_qat_never_makes_the_decision_int8_worse():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 3, 40)
    for _ in range(60):
        outs = [rng.dirichlet(np.ones(3), 40) for _ in range(3)]
        rec, kept = _step(_FakeAd(*outs), y, q={"qat": "always", "qat_epochs": 1}, k=3)
        if kept is not None:                                # round 19: a tie is kept only with a lower cross-entropy
            assert rec["decide_qat"] > rec["decide_ptq"] or (rec["decide_qat"] == rec["decide_ptq"]
                                                             and rec["decide_nll_qat"] < rec["decide_nll_ptq"])
        else:
            assert not rec.get("kept")


# ---- the trainers ---------------------------------------------------------------------------------------------------
def _toy(n=160, c=2, t=32, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, c, t)).astype(np.float32)
    y = (X[:, 0, :8].mean(1) > 0).astype(int)
    X[:, 1] += 3.0 * y[:, None]
    return X, y


def test_deep_adapter_qat_deadline_and_ranges():
    from sai_automl.adapters.deep import DeepAdapter
    from sai_automl.adapters.quant import attach, int8_copy
    X, y = _toy()
    ad = DeepAdapter("cnn1d", True, 2, True)
    ad.fit((X, y), None, {"width": 8, "layers": 1, "kernel": 3, "lr": 1e-3, "batch": 32}, {"seed": 0, "epochs": 2})
    late = copy.deepcopy(ad)
    info = late.qat_finetune((X, y), {"batch": 32}, {"qat_epochs": 5, "deadline": time.time() - 1})
    assert info["epochs"] == 0 and info["stopped"] == "time budget"
    info = ad.qat_finetune((X, y), {"batch": 32}, {"qat_epochs": 2})
    assert info["epochs"] == 2 and len(ad.meta["qat_ranges"]) == len(attach(copy.deepcopy(ad.net)).acts)
    from torch.nn.utils import parametrize
    assert not any(parametrize.is_parametrized(m) for m in ad.net.modules())      # fake-quant removed again
    qa, h = int8_copy(ad, X)                         # the twin uses the ranges QAT trained against
    assert [list(r) for r in h.ranges()] == ad.meta["qat_ranges"]
    assert qa.predict(X).shape == (len(X), 2)


def test_spec_twin_is_the_platform_export_and_qat_keeps_the_checkpoint(tmp_path):
    from backend import archlib, qexport
    from backend.automl_spec import SpecAdapter
    from sai_automl.adapters.base import softmax
    from sai_automl.adapters.quant import int8_twin
    X, y = _toy(220, 3, 48)
    layers = archlib.get("cnn-1d-s")["layers"]
    ad = SpecAdapter(task="sequence_classification", n_classes=2, classification=True, options={"layers": layers})
    ad.fit((X[:160], y[:160]), (X[160:190], y[160:190]), {"width": 1.0, "lr": 1e-3, "batch": 32},
           {"seed": 0, "epochs": 4})
    qa, act = int8_twin(ad, X[:160])
    assert set(act) >= {"x", "L0"}                    # the exporter's tensor names: its calibration was used
    sn = copy.deepcopy(ad.net.net)
    sn.fold_bn()
    q = qexport.export_qdq(sn, X[:160][:, :, None, :], tmp_path / "m.onnx")
    xq = qexport.quantize_input(X[190:][:, :, None, :], q["input"])
    ort = softmax(qexport.dequantize_output(qexport.ort_int8_outputs(tmp_path / "m.onnx", xq).reshape(30, -1),
                                            q["output"]).astype(np.float64))
    tw = qa.predict(X[190:])
    assert (ort.argmax(1) == tw.argmax(1)).mean() >= 0.95 and np.abs(ort - tw).max() < 0.05
    before = ad.predict(X[190:])
    info = ad.qat_finetune((X[:160], y[:160]), {"lr": 1e-3, "batch": 32}, {"qat_epochs": 2})
    assert info["epochs"] == 2 and set(ad.meta["qat_act"]) == set(act)
    assert not np.allclose(before, ad.predict(X[190:]))
    ad.save(tmp_path / "ck")                         # the folded network keeps its layout: the checkpoint loads
    ad2 = SpecAdapter(task="sequence_classification", n_classes=2, classification=True, options={"layers": layers})
    ad2.load(tmp_path / "ck")
    assert np.allclose(ad2.predict(X[190:]), ad.predict(X[190:]), atol=1e-5)
    q2, act2 = int8_twin(ad2, X[:160])
    assert {k: tuple(v) for k, v in act2.items()} == {k: tuple(v) for k, v in ad.meta["qat_act"].items()}


# ---- QAT in a study --------------------------------------------------------------------------------------------------
def _cls_cfg(path, study, **kw):
    return _seq_cfg(path, study, task="sequence_classification", data={"target": "state"},
                    protocol={"primary_metric": "accuracy"}, **kw)


def test_config_validation():
    p = Path(tempfile.mkdtemp()) / "r.csv"
    _rul_csv(p, faults=True)
    cfg = _cls_cfg(p, "cfgq", quantization={"mode": "ptq"})
    assert cfg["quantization"]["qat"] == "auto" and cfg["quantization"]["qat_min_drop"] == 0.01
    assert _cls_cfg(p, "cfgq2", quantization={"mode": "qat"})["quantization"]["qat"] == "always"
    for bad in ({"qat": "sometimes"}, {"qat_min_drop": 5}, {"qat_epochs": 0}):
        with pytest.raises(C.ConfigError, match="quantization"):
            _cls_cfg(p, "cfgq3", quantization={"mode": "ptq", **bad})


def test_study_records_float_ptq_qat_and_refits_with_qat(tmp_path, monkeypatch):
    p = _rul_csv(tmp_path / "f.csv", faults=True)
    cfg = _cls_cfg(p, "r18q", quantization={"mode": "ptq", "select_on": "int8", "qat": "always", "qat_epochs": 1},
                   search={"max_trials": 2}, deployment={"profiler": "fake", "targets": ["md6605"]})
    st = Study.create(cfg, tmp_path / "runs")
    st.run(InlineExecutor())
    lb = st.leaderboard()
    assert lb
    r = lb[0]
    assert r["qat"]["mode"] == "always" and r["qat"]["folds"] >= 3 and r["primary_int8_ptq"] is not None
    assert r["primary_float"] is not None and r["primary_int8"] is not None
    if r["qat"]["folds_ran"]:
        assert r["primary_int8_qat"] is not None and r["qat"]["seconds"] >= 0
    t = next(x for x in st.store.trials() if x["id"] == r["trial"])
    rows = [__import__("json").loads(x) for x in (st.dir / "trials" / str(t["id"]) / "metrics.jsonl").read_text()
            .splitlines()]
    for row in rows:                                  # per fold: PTQ and (where it ran) QAT INT8, both measured
        assert "int8_ptq_accuracy" in row and "qat" in row
        if row["qat"]["ran"]:
            assert "int8_qat_accuracy" in row
            kept_val = row["int8_qat_accuracy"] if row["qat"]["kept"] else row["int8_ptq_accuracy"]
            assert row["int8_accuracy"] == pytest.approx(kept_val)
    # the refit repeats QAT when the trial kept it on most folds
    res = dict(t["result"])
    res["qat"] = {**(res.get("qat") or {}), "kept": True}
    st.store.update(t["id"], result=res)
    man = st.freeze(t["id"])
    assert "QAT" in man["refit"]["quantization"] and man["refit"]["qat_epochs"] == 1
    from sai_automl.adapters.base import read_meta
    meta = read_meta(st.dir / "final" / "model")
    assert meta.get("qat_epochs") >= 1 and meta.get("qat_ranges")
    ev = st.evaluate_sealed()
    assert ev["metric_basis"].startswith("int8")


def test_qat_off_runs_no_fine_tune(tmp_path):
    p = _rul_csv(tmp_path / "f.csv", faults=True)
    cfg = _cls_cfg(p, "r18off", quantization={"mode": "ptq", "select_on": "int8", "qat": "off"},
                   search={"max_trials": 1}, selection={"shortlist": 1})
    st = Study.create(cfg, tmp_path / "runs")
    st.run(InlineExecutor())
    for t in st.store.trials():
        if t["status"] == "COMPLETED":
            q = t["result"]["qat"]
            assert q["folds_ran"] == 0 and q["reasons"] == ["off"] and t["result"]["primary_int8_qat"] is None
            assert t["result"]["metric_basis"] == "int8 (simulated PTQ)"


def test_qat_counts_against_the_study_budget(tmp_path, monkeypatch):
    """The fine-tune gets only what is left of the trial's time share and of the study's deadline."""
    seen = []
    real = TR.qat_step

    def spy(ad, qa, train, decide, Xva, config, budget, q, *a):
        seen.append((budget.get("max_seconds"), budget.get("deadline")))
        return real(ad, qa, train, decide, Xva, config, budget, q, *a)
    monkeypatch.setattr(TR, "qat_step", spy)
    p = _rul_csv(tmp_path / "f.csv", faults=True)
    cfg = _cls_cfg(p, "r18b", quantization={"mode": "ptq", "select_on": "int8", "qat": "always", "qat_epochs": 1},
                   search={"max_trials": 1, "max_wall_seconds": 600}, selection={"shortlist": 1})
    t0 = time.time()
    st = Study.create(cfg, tmp_path / "runs")
    st.run(InlineExecutor())
    assert seen
    for ms, dl in seen:
        assert ms is not None and ms <= 600 + 1
        assert dl is None or dl <= t0 + 600 + 5


# ---- Pareto math -----------------------------------------------------------------------------------------------------
def test_pareto_dominance_ties_and_missing():
    pts = [{"metric": 0.9, "ram_bytes": 1000},                  # 0 front
           {"metric": 0.9, "ram_bytes": 1000},                  # 1 tie with 0: both stay
           {"metric": 0.8, "ram_bytes": 1500},                  # 2 dominated by 0
           {"metric": 0.95, "ram_bytes": 3000},                 # 3 front (more accurate, more RAM)
           {"metric": 0.7, "ram_bytes": 500},                   # 4 front (cheapest)
           {"metric": 0.99, "ram_bytes": None},                 # 5 missing cost: on no front
           {"metric": None, "ram_bytes": 10},                   # 6 missing metric
           {"metric": 0.9, "ram_bytes": float("nan")}]          # 7 non-finite: missing
    f = P.front(pts, ["metric", "ram_bytes"], ("metric",))
    assert sorted(f["front"]) == [0, 1, 3, 4] and f["dominated"][2] in (0, 1) and sorted(f["missing"]) == [5, 6, 7]
    assert not P.dominates([0.9, 1000], [0.9, 1000], [1, -1])     # equal vectors never dominate
    assert P.dominates([0.9, 999], [0.9, 1000], [1, -1])
    # lower-is-better metric
    f = P.front([{"metric": 1.0, "ram_bytes": 10}, {"metric": 2.0, "ram_bytes": 10}], ["metric", "ram_bytes"], ())
    assert f["front"] == [0]
    # three axes: no single point wins all, every non-dominated point stays
    f = P.front([{"metric": .9, "a": 1, "b": 9}, {"metric": .9, "a": 9, "b": 1}, {"metric": .9, "a": 9, "b": 9}],
                ["metric", "a", "b"], ("metric",))
    assert sorted(f["front"]) == [0, 1] and 2 in f["dominated"]


def _pt(trial, metric, costs, pick=False, feasible=True):
    return {"trial": trial, "candidate": "cnn1d", "metric": metric, "pick": pick, "feasible": feasible,
            "costs": {"md6605": costs}}


def test_pareto_fronts_per_target_and_axis():
    pts = [_pt(1, 0.90, {"ram_bytes": 1000, "flash_bytes": 9000, "latency_ms": 5.0}),
           _pt(2, 0.92, {"ram_bytes": 2000, "flash_bytes": 8000, "latency_ms": 9.0}),
           _pt(3, 0.85, {"ram_bytes": 3000, "flash_bytes": 9500, "latency_ms": 7.0}),
           _pt(4, 0.99, {"ram_bytes": 900, "flash_bytes": None, "latency_ms": None})]
    fr = P.fronts(pts, lower_better=False)["md6605"]
    assert fr["axes"] == ["ram_bytes", "flash_bytes", "latency_ms"]
    assert sorted(fr["front"]) == [1, 2] and fr["missing"] == [4] and fr["dominated"][3] in (1, 2)
    assert sorted(fr["fronts"]["ram_bytes"]["front"]) == [4]               # 0.99 at 900 B beats all on RAM
    assert fr["fronts"]["flash_bytes"]["front"] == [2] and fr["fronts"]["flash_bytes"]["missing"] == [4]
    assert sorted(fr["fronts"]["latency_ms"]["front"]) == [1, 2]
    # an axis no point knows is dropped from the full front
    pts2 = [_pt(1, 0.9, {"ram_bytes": 10, "flash_bytes": None, "latency_ms": None}),
            _pt(2, 0.8, {"ram_bytes": 20, "flash_bytes": None, "latency_ms": None})]
    fr2 = P.fronts(pts2, False)["md6605"]
    assert fr2["axes"] == ["ram_bytes"] and fr2["front"] == [1]


def test_study_points_include_search_trials_and_any_completed_trial_can_be_frozen(tmp_path):
    p = _rul_csv(tmp_path / "r.csv")
    cfg = _seq_cfg(p, "r18p", deployment={"profiler": "fake", "targets": ["md6605"]}, search={"max_trials": 4},
                   selection={"shortlist": 1})
    st = Study.create(cfg, tmp_path / "runs")
    st.run(InlineExecutor())
    pts = P.study_points(st)
    lb = {r["trial"] for r in st.leaderboard()}
    stages = {p_["stage"] for p_ in pts}
    assert "shortlist" in stages and pts and all(p_["costs"]["md6605"]["ram_bytes"] for p_ in pts)
    digests = [(p_["candidate"], C.digest(p_["config"])) for p_ in pts]
    assert len(digests) == len(set(digests))                     # one point per configuration
    fr = P.fronts(pts, st.lower_better)["md6605"]
    assert fr["front"]
    off_lb = [p_ for p_ in pts if p_["trial"] not in lb]
    if off_lb:                                                    # a search trial chosen on the Pareto view
        man = st.freeze(off_lb[0]["trial"])
        assert man["trial"] == off_lb[0]["trial"]


# ---- API: Pareto, promote, project hand-off --------------------------------------------------------------------------
@pytest.fixture()
def client():
    from fastapi.testclient import TestClient

    from backend.app import app
    with TestClient(app) as c:
        r = c.post("/api/auth/login", json={"email": os.environ["SAI_PLATFORM_ADMIN_EMAIL"],
                                            "password": os.environ["SAI_PLATFORM_ADMIN_PASSWORD"]})
        c.headers["Authorization"] = f"Bearer {r.json()['token']}"
        yield c


def _wait(c, jid, timeout=900):
    for _ in range(timeout):
        j = c.get(f"/api/jobs/{jid}").json()
        if j["status"] in ("succeeded", "failed", "cancelled"):
            return j
        time.sleep(1)
    raise AssertionError("timeout")


def _fake_sai(self, candidate_id, cfg, input_spec, targets):
    """SAI's plan stand-in: costs grow with width x layers; md6605 budget lines apply."""
    w, L = int(cfg.get("width", 32)), int(cfg.get("layers", 2))
    out = {}
    for t in targets:
        ram = 200 + w * L * 40
        out[t] = {"ram_bytes": ram, "flash_bytes": 3000 + w * L * 300, "latency_ms": w * L / 10.0,
                  "fits_board": ram <= 6144, "evidence": {"ram_bytes": "fake"}}
    return out


def test_pareto_api_and_use_this_model(client, monkeypatch):
    from backend import automl_bridge
    monkeypatch.setattr(automl_bridge.SaiProfiler, "evaluate", _fake_sai)
    ds = client.post("/api/datasets/demo", json={"template_id": "gas-sense", "per_class": 30}).json()
    r = client.post("/api/automl/studies", json={"dataset_id": ds["id"], "preset": "smoke", "max_trials": 3,
                                                 "models": ["cnn1d"], "targets": ["md6605"], "qat": "always",
                                                 "qat_epochs": 1})
    assert r.status_code == 200, r.text
    jid = r.json()["id"]
    bad = client.post("/api/automl/studies", json={"dataset_id": ds["id"], "qat": "sometimes"})
    assert bad.status_code in (400, 409)
    done = _wait(client, jid)
    assert done["status"] == "succeeded", done.get("error")
    v = client.get(f"/api/automl/studies/{jid}/pareto")
    assert v.status_code == 200, v.text
    v = v.json()
    assert v["metric"] and v["points"] and v["can_promote"] and v["frozen"] is None
    T = v["targets"]["md6605"]
    assert T["front"] and T["budget"]["ram_bytes"] == 4096 + 2048 and T["budget"]["flash_bytes"] == 65536
    assert set(T["fronts"]) == {"ram_bytes", "flash_bytes", "latency_ms"}
    pk = v["picked"]
    assert pk and pk["source"] == "pick rule" and pk["why"] and "md6605" in pk["on_front"]
    for p_ in v["points"]:
        assert {"float", "ptq", "qat", "metric", "costs"} <= set(p_) and p_["basis"] == "int8"
    d = client.get(f"/api/automl/studies/{jid}").json()
    r0 = d["leaderboard"][0]
    assert r0["qat"]["mode"] == "always" and "primary_int8_ptq" in r0
    # "use this model": promote a front point the way the best one is promoted (freeze -> project)
    choice = sorted(T["front"])[-1]
    man = client.post(f"/api/automl/studies/{jid}/freeze", json={"trial": choice})
    assert man.status_code == 200, man.text
    assert man.json()["trial"] == choice
    v2 = client.get(f"/api/automl/studies/{jid}/pareto").json()
    assert v2["frozen"] == choice and not v2["can_promote"] and v2["picked"]["source"] == "frozen"
    assert v2["picked"]["trial"] == choice
    assert client.get("/api/automl/studies/job_nope/pareto").status_code == 404


def test_project_inherits_the_qat_decision():
    from backend.api.automl import _project_qat
    assert _project_qat({"quantization": {"qat": "off"}}, {"refit": {"quantization": "ptq + QAT"}}) == "off"
    assert _project_qat({"quantization": {"qat": "auto"}}, {"refit": {"quantization": "ptq + QAT"}}) == "always"
    assert _project_qat({"quantization": {"qat": "auto"}}, {"refit": {"quantization": "ptq"}}) == "auto"
    assert _project_qat({}, {}) == "auto"
    from backend import trainer
    assert trainer.normalize_training({"qat": "always"})["qat"] == "always"
