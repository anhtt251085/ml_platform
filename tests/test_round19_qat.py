# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Round 19 (engine 0.20.0): QAT's `auto` rule sized to its decision data. auto fine-tunes when INT8 loses more
than qat_min_drop on the held-out early-stopping part OR when that part is too small to resolve the threshold
(qat_min_windows: "no loss seen" on n windows bounds the loss by 1 - 0.05^(1/n), ~3/n); the fine-tuned copy is
kept when its INT8 is better there, or equal with a lower cross-entropy of the true class. The study budget is
still respected and a kept copy is never worse than PTQ on the decision part. No SAI compiler needed."""

from __future__ import annotations

import copy
import math
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "automl"))

from sai_automl import __version__  # noqa: E402
from sai_automl import trial as TR  # noqa: E402


def test_engine_version():
    assert __version__ == "0.20.0"


# ---- the minimum decision size -------------------------------------------------------------------------------------
def test_min_windows_is_the_rule_of_three():
    assert TR.qat_min_windows(0.01) == 299
    for thr in (0.005, 0.01, 0.02, 0.05, 0.1, 0.3):
        n = TR.qat_min_windows(thr)
        assert (1 - thr) ** n <= 0.05 < (1 - thr) ** (n - 1)       # smallest n where no-loss-seen bounds it at 95 %
        assert abs(n - 3 / thr) <= 0.02 * 3 / thr + 1               # ~3 / threshold
    assert TR.qat_min_windows(1.0) == 1 and TR.qat_min_windows(0) > 10 ** 12
    assert TR.qat_min_windows(0.01, 0.99) > TR.qat_min_windows(0.01)


def test_trigger_at_boundary_sizes():
    need = TR.qat_min_windows(0.01)
    run, why = TR.qat_trigger("auto", 0.0, need - 1, 0.01)            # one window short: cannot tell, fine-tune
    assert run and "too few" in why and str(need) in why
    run, why = TR.qat_trigger("auto", 0.0, need, 0.01)                # just large enough, no loss: skip
    assert not run and "not needed" in why
    run, _ = TR.qat_trigger("auto", 0.01, need, 0.01)                 # loss equal to the threshold: within it
    assert not run
    run, why = TR.qat_trigger("auto", 0.0101, 10 ** 6, 0.01)          # loss above it, however large the part
    assert run and "> 0.01" in why
    run, _ = TR.qat_trigger("auto", 0.05, 5, 0.01)
    assert run
    assert TR.qat_trigger("auto", -0.02, 6, 0.01)[0]                 # INT8 better on 6 windows: still can't tell
    assert not TR.qat_trigger("auto", -0.02, 400, 0.01)[0]
    # a coarser threshold needs fewer windows
    assert not TR.qat_trigger("auto", 0.0, 60, 0.05)[0] and TR.qat_trigger("auto", 0.0, 58, 0.05)[0]
    # undefined metric, off, always
    assert not TR.qat_trigger("auto", None, 5, 0.01)[0]
    assert TR.qat_trigger("off", 0.5, 5, 0.01) == (False, "off")
    assert TR.qat_trigger("always", 0.0, 10 ** 6, 0.01)[0]


def test_keep_rule():
    assert TR.qat_keep(0.9, 0.8, False) and not TR.qat_keep(0.8, 0.9, False)
    assert TR.qat_keep(0.8, 0.9, True) and not TR.qat_keep(0.9, 0.8, True)          # error metrics: lower wins
    assert not TR.qat_keep(0.9, 0.9, False)                                      # tie, no evidence: PTQ stays
    assert TR.qat_keep(0.9, 0.9, False, True) and not TR.qat_keep(0.9, 0.9, False, False)
    assert not TR.qat_keep(0.7, 0.9, False, True)                                # a tie-break never beats a loss
    assert not TR.qat_keep(None, 0.9, False) and TR.qat_keep(0.5, None, False)


def test_class_nll():
    p = np.array([[0.9, 0.1], [0.2, 0.8]])
    assert TR.class_nll(p, np.array([0, 1]), 2) == pytest.approx(-(math.log(0.9) + math.log(0.8)) / 2)
    assert TR.class_nll(p, np.array([0, 2]), 2) is None                          # label out of range
    assert TR.class_nll(np.array([[3.0, -1.0], [0.0, 2.0]]), np.array([0, 1]), 2) is None   # not probabilities
    assert TR.class_nll(np.array([0.1, 0.2]), np.array([0, 1]), None) is None    # regression outputs


# ---- qat_step end to end with stand-in models --------------------------------------------------------------------
def _probs(labels, conf=0.95, k=2):
    p = np.full((len(labels), k), (1 - conf) / (k - 1))
    p[np.arange(len(labels)), labels] = conf
    return p


class _Twin:
    def __init__(self, out):
        self.out = out

    def predict(self, X, output_kind="auto"):
        return self.out[: len(X)]


class _FakeAd:
    def __init__(self, float_out, ptq_out, qat_out, epochs=2):
        self.float_out, self.ptq_out, self.qat_out, self.epochs = float_out, ptq_out, qat_out, epochs
        self.tuned, self._calls = False, [0]

    @property
    def calls(self):
        return self._calls[0]

    def __deepcopy__(self, memo):
        return copy.copy(self)

    def predict(self, X, output_kind="auto"):
        return self.float_out[: len(X)]

    def int8_twin(self, X, n=256):
        return _Twin(self.qat_out if self.tuned else self.ptq_out), None

    def qat_finetune(self, train, config, budget):
        self._calls[0] += 1
        assert budget["deadline"] > time.time()
        self.tuned = self.epochs > 0
        return {"epochs": self.epochs, "seconds": 0.01, "stopped": None}


def _step(ad, y, q=None, fold_t0=None, max_seconds=1e9, deadline=None, k=2):
    qa, _ = ad.int8_twin(None)
    X = np.zeros((len(y), 1, 4))
    return TR.qat_step(ad, qa, (X, y), (X, y), X, {"lr": 1e-3}, {"max_seconds": max_seconds, "deadline": deadline,
                                                                  "seed": 0},
                       q or {"qat": "auto", "qat_min_drop": 0.01, "qat_epochs": 2}, "sequence_classification", k,
                       False, "accuracy", False, fold_t0 if fold_t0 is not None else time.time())


@pytest.mark.parametrize("n,runs", [(298, True), (299, False)])
def test_step_decides_by_hold_out_size(n, runs):
    y = np.arange(n) % 2
    ad = _FakeAd(_probs(y), _probs(y), _probs(y, 0.99))          # INT8 loses nothing on the hold-out
    rec, _ = _step(ad, y)
    assert rec["ran"] is runs and ad.calls == int(runs) and rec["decide_windows"] == n
    assert ("too few" in rec["trigger"]) if runs else ("not needed" in rec["reason"])


def test_step_tie_goes_to_lower_cross_entropy():
    y = np.arange(20) % 2
    ptq = _probs(y, 0.6)
    rec, kept = _step(_FakeAd(_probs(y), ptq, _probs(y, 0.9)), y)            # same accuracy, more confident
    assert rec["ran"] and rec["kept"] and kept is not None and rec["decide_qat"] == rec["decide_ptq"]
    assert rec["decide_nll_qat"] < rec["decide_nll_ptq"] and "cross-entropy" in rec["reason"]
    rec, kept = _step(_FakeAd(_probs(y), ptq, _probs(y, 0.55)), y)           # same accuracy, less confident
    assert rec["ran"] and not rec["kept"] and kept is None and "PTQ model kept" in rec["reason"]


def test_step_never_worse_than_ptq_on_the_decision_part():
    rng = np.random.default_rng(19)
    for i in range(120):
        n = int(rng.integers(4, 60))
        y = rng.integers(0, 3, n)
        outs = [rng.dirichlet(np.ones(3), n) for _ in range(3)]
        if i % 3 == 0:                                         # many ties in accuracy
            outs[2] = outs[1][:, [0, 1, 2]] * 0.5 + _probs(np.argmax(outs[1], 1), 0.9, 3) * 0.5
        rec, kept = _step(_FakeAd(*outs), y, k=3)
        assert rec["ran"]                                      # < 299 windows: auto always fine-tunes
        if kept is not None:
            assert rec["decide_qat"] >= rec["decide_ptq"]
            if rec["decide_qat"] == rec["decide_ptq"]:
                assert rec["decide_nll_qat"] < rec["decide_nll_ptq"]
        else:
            assert not rec["kept"]


def test_step_still_respects_the_budget():
    y = np.arange(20) % 2
    good, ptq = _probs(y), _probs(np.zeros(20, int))
    ad = _FakeAd(good, ptq, good)                              # small hold-out triggers, but no time left
    rec, kept = _step(ad, y, fold_t0=time.time() - 100, max_seconds=50)
    assert not rec["ran"] and "budget" in rec["reason"] and ad.calls == 0 and kept is None
    ad = _FakeAd(good, ptq, good)
    rec, kept = _step(ad, y, deadline=time.time() - 1)
    assert not rec["ran"] and ad.calls == 0 and kept is None
    ad = _FakeAd(good, ptq, good, epochs=0)                    # ran out of time before one epoch
    rec, kept = _step(ad, y)
    assert not rec["ran"] and kept is None and "budget" in rec["reason"]


def test_step_regression_ties_keep_ptq():
    y = np.linspace(0, 1, 30)
    f, ptq = y + 0.1, y + 0.2
    rec, kept = TR.qat_step(_FakeAd(f, ptq, ptq.copy()), _Twin(ptq), (np.zeros((30, 1, 4)), y),
                            (np.zeros((30, 1, 4)), y), np.zeros((30, 1, 4)), {}, {"seed": 0},
                            {"qat": "auto", "qat_min_drop": 0.01, "qat_epochs": 1}, "sequence_regression", None,
                            False, "rmse", True, time.time())
    assert rec["ran"] and not rec["kept"] and kept is None                   # no cross-entropy: tie stays PTQ


# ---- the benchmark uses the engine's rule -----------------------------------------------------------------------
def test_benchmark_new_auto_is_the_engine_rule():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
    saved = dict(os.environ)
    try:
        import qat_benchmark as QB              # its import points SAI_PLATFORM_DATA at a scratch directory
    finally:
        os.environ.clear()
        os.environ.update(saved)
    base = {"val_float": 0.95, "val_ptq": 0.95, "val_qat": 0.95, "n_val": 20, "n_train": 80, "ptq": 0.9, "qat": 0.93,
            "val_nll_ptq": 0.3, "val_nll_qat": 0.2, "agree_ptq_tr": 1.0, "agree_ptq_va": 1.0, "agree_qat_tr": 1.0,
            "agree_qat_va": 1.0}
    r = dict(base)
    QB.decide(r)
    assert not r["triggered"] and r["new_triggered"] and r["new_kept"] and r["new_final"] == 0.93
    r = dict(base, n_val=400)
    QB.decide(r)
    assert not r["new_triggered"] and r["new_final"] == 0.9
    r = dict(base, val_nll_qat=0.4)
    QB.decide(r)
    assert r["new_triggered"] and not r["new_kept"]
