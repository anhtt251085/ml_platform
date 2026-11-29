# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""AutoML engine (automl/sai_automl) acceptance tests: A0 (schema, manifests, injected leakage, fold-local
transforms), A1 (adapter contracts, failures reported), A3 (interrupt / resume, no test access, timeouts) and A4
(replay, freeze before the sealed test, test opened once). No SAI compiler needed."""

from __future__ import annotations

import csv
import json
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "automl"))

from sai_automl import config as C  # noqa: E402
from sai_automl import data as D  # noqa: E402
from sai_automl import preprocess, protocol, registry  # noqa: E402
from sai_automl.study import InlineExecutor, LocalExecutor, Study, StudyError  # noqa: E402

pytest.importorskip("sklearn")


def _tab_csv(path: Path, n=360, leak=None, dup=False):
    rng = np.random.default_rng(0)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        cols = ["machine", "t", "a", "b", "site", "label"] + (["leak"] if leak else [])
        w.writerow(cols)
        for i in range(n):
            a, b = rng.normal(size=2)
            site = ["n", "s", "e"][i % 3]
            y = "fault" if a + 0.6 * b + (0.7 if site == "n" else 0) + rng.normal(0, .4) > 0.5 else "ok"
            row = [f"m{i // 12}", i, f"{a:.5f}", f"{b:.5f}", site, y]
            if leak:
                row.append(y)
            w.writerow(row)
            if dup and i % 10 == 0:
                w.writerow(row[:1] and [f"m{(i // 12 + 7) % 30}"] + row[1:])
    return path


def _rul_csv(path: Path, engines=14):
    rng = np.random.default_rng(1)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["engine", "cycle", "s1", "s2", "rul"])
        for e in range(engines):
            life = int(rng.integers(80, 140))
            for t in range(life):
                d = (t / life) ** 2
                w.writerow([f"e{e}", t, f"{d + rng.normal(0, .05):.4f}", f"{2 * d + rng.normal(0, .1):.4f}", life - 1 - t])
    return path


def _cfg(path, **kw):
    c = {"schema_version": 1, "study": kw.pop("study", "s1"), "task": "tabular_classification",
         "data": {"path": str(path), "target": "label", "entity": "machine", "features": ["a", "b", "site"]},
         "protocol": {"inner_folds": 3, "seeds": [17]},
         "models": ["dummy", "linear", "hist_gb"], "search": {"preset": "smoke", "max_trials": 5, "sampler": "random"},
         "execution": {"backend": "inline"}, "selection": {"shortlist": 2}}
    for k, v in kw.items():
        if isinstance(v, dict) and isinstance(c.get(k), dict):
            c[k] = {**c[k], **v}
        else:
            c[k] = v
    return c


# ---- A0 -----------------------------------------------------------------------------------------------------------
def test_invalid_configs_are_rejected_with_every_problem():
    with pytest.raises(C.ConfigError) as e:
        C.validate({"schema_version": 2, "study": "bad name!", "task": "image_classification", "data": {},
                    "protocol": {"split": "kfold", "inner_folds": 1}, "selection": {"ensemble": "yes", "final_test": "open"},
                    "search": {"scheduler": "bohb"}, "constraints": {"max_speed": 3}})
    msg = " ".join(e.value.problems)
    for part in ("schema_version", "study:", "ongoing feature", "data.path", "inner_folds", "ensemble",
                 "final_test", "BOHB", "max_speed"):
        assert part in msg, part
    with pytest.raises(C.ConfigError, match="data.entity"):
        C.validate({"schema_version": 1, "study": "x", "task": "sequence_regression", "data": {"path": "x", "target": "y"}})


def test_split_manifest_is_deterministic_and_grouped(tmp_path):
    p = _tab_csv(tmp_path / "t.csv")
    cfg = C.validate(_cfg(p))
    ds = D.load(cfg)
    a, b = protocol.plan(ds, cfg["protocol"]), protocol.plan(ds, cfg["protocol"])
    assert a.to_manifest()["hash"] == b.to_manifest()["hash"] and a.scheme == "group_kfold"
    g = ds.entity
    assert not set(g[a.test_rows]) & set(g[a.dev_rows])
    for tr, va in a.folds:
        assert not set(g[tr]) & set(g[va])
    other = protocol.plan(ds, {**cfg["protocol"], "seeds": [99]})
    assert other.to_manifest()["hash"] != a.to_manifest()["hash"]


@pytest.mark.parametrize("case", ["ignore_groups", "label_copy", "group_overlap_manifest", "duplicates_across",
                                  "too_few_groups"])
def test_injected_leakage_fails_closed(tmp_path, case):
    p = _tab_csv(tmp_path / "t.csv", leak=(case == "label_copy"), dup=(case == "duplicates_across"))
    cfg = _cfg(p)
    if case == "ignore_groups":
        cfg["protocol"]["split"] = "stratified_kfold"
    if case == "label_copy":
        cfg["data"]["features"] = ["a", "b", "leak"]
    if case == "group_overlap_manifest":
        man = tmp_path / "m.csv"
        with open(man, "w") as f:
            f.write("unit,partition\n" + "".join(f"m{i},{'test' if i < 5 else 'dev'}\n" for i in range(30)))
        cfg["protocol"].update(test="manifest", split_manifest=str(man))
        cfg = C.validate(cfg)
        ds = D.load(cfg)
        sp = protocol.plan(ds, cfg["protocol"], protocol.load_manifest_file(str(man)))
        sp.dev_rows = np.concatenate([sp.dev_rows, sp.test_rows[:3]])          # a "bug" that leaks test rows into dev
        with pytest.raises(protocol.SplitError, match="both development and test"):
            protocol.check(ds, sp)
        return
    if case == "too_few_groups":                        # two groups: no meaningful grouped test partition
        cfg["data"]["entity"] = "label"
        cfg["data"]["target"] = "site"
        cfg["data"]["features"] = ["a", "b"]
    cfg = C.validate(cfg)
    with pytest.raises((protocol.SplitError, StudyError, D.DataError)):
        Study.create(cfg, tmp_path / "runs")


def test_time_split_validation_is_always_later(tmp_path):
    p = _tab_csv(tmp_path / "t.csv")
    cfg = C.validate(_cfg(p, data={"entity": None, "time": "t"}, protocol={"test": "later_interval", "embargo": 3}))
    ds = D.load(cfg)
    sp = protocol.plan(ds, cfg["protocol"])
    assert sp.scheme == "rolling_origin" and ds.time[sp.dev_rows].max() < sp.time_cut - 3 + 1e-9
    for tr, va in sp.folds:
        assert ds.time[va].min() > ds.time[tr].max()


def test_preprocessing_is_fitted_on_the_training_fold_only(tmp_path):
    p = _tab_csv(tmp_path / "t.csv")
    cfg = C.validate(_cfg(p))
    ds = D.load(cfg)
    sp = protocol.plan(ds, cfg["protocol"])
    tr, va = sp.folds[0]
    ex_tr, ex_va = preprocess.build(ds, tr, cfg), preprocess.build(ds, va, cfg)
    pipe = preprocess.Pipeline("table").fit(ex_tr)
    assert np.allclose(pipe.state["mean"][:2], ex_tr.X.mean(0))
    assert not np.allclose(pipe.state["mean"][:2], ex_va.X.mean(0))
    assert set(pipe.state["categories"]["site"]) <= set(ex_tr.cat["site"])


def test_windows_are_built_inside_entities_after_the_split(tmp_path):
    p = _rul_csv(tmp_path / "r.csv")
    cfg = C.validate({"schema_version": 1, "study": "r", "task": "sequence_regression",
                      "data": {"path": str(p), "entity": "engine", "time": "cycle", "target": "rul",
                               "features": ["s1", "s2"], "window": 16, "hop": 8},
                      "protocol": {"inner_folds": 3, "seeds": [3]}})
    ds = D.load(cfg)
    sp = protocol.plan(ds, cfg["protocol"])
    ex = preprocess.build(ds, sp.test_rows, cfg)
    assert set(ex.groups) == set(ds.entity[sp.test_rows])
    assert ex.X.shape[1:] == (2, 16) and (ex.y >= 0).all()
    # the target is the RUL at the window's last step: never negative, and consecutive windows decrease by the hop
    e0 = ex.groups == ex.groups[0]
    assert np.allclose(np.diff(ex.y[e0]), -8)


# ---- A1: adapter contracts ------------------------------------------------------------------------------------------
@pytest.mark.parametrize("cid", [c.id for c in registry.CANDIDATES])
def test_adapter_contract_or_explicitly_blocked(tmp_path, cid):
    cand = registry.get(cid)
    if cand.available():
        assert cand.info()["status"] == "blocked" and ("install" in cand.info()["reason"]
                                                       or "licence" in cand.info()["reason"])
        return
    from sai_automl.trial import make_adapter
    seq = cand.input_kind == "sequence_raw"
    rng = np.random.default_rng(0)
    for task in [t for t in cand.tasks if t.startswith("sequence" if seq else "tabular")][:2]:
        cls = task.endswith("classification")
        X = rng.normal(size=(60, 3, 16)).astype(np.float32) if seq else rng.normal(size=(60, 5))
        y = (rng.random(60) * 3).astype(int) if cls else rng.normal(size=60)
        ds = type("DS", (), {"classes": ["a", "b", "c"] if cls else [], "classification": cls})()
        cfg = {"protocol": {"causal": True}}
        ad = make_adapter(cand, ds, cfg)
        conf = cand.space.defaults({"family": "classification" if cls else "regression"})
        if seq:
            conf.update(width=8, layers=1)
        ad.fit((X, y), (X[:10], y[:10]), conf, {"seed": 0, "epochs": 2}, None)
        pr = ad.predict(X[:7])
        if cls:
            assert pr.shape == (7, 3) and np.allclose(pr.sum(1), 1, atol=1e-5) and pr.dtype == np.float64
        else:
            assert pr.shape == (7,) and np.isfinite(pr).all()
            with pytest.raises(Exception, match="probabilities"):
                ad.predict(X[:2], output_kind="probabilities")
        ad.save(tmp_path / f"{cid}_{task}")
        ad2 = make_adapter(cand, ds, cfg)
        ad2.load(tmp_path / f"{cid}_{task}")
        assert np.allclose(ad2.predict(X[:7]), pr, atol=1e-6)


def test_tampered_checkpoint_is_refused(tmp_path):
    from sai_automl.adapters.classical import ClassicalAdapter
    ad = ClassicalAdapter("linear", True, 2)
    X, y = np.random.default_rng(0).normal(size=(40, 3)), np.arange(40) % 2
    ad.fit((X, y), None, {}, {}, None)
    ad.save(tmp_path / "m")
    (tmp_path / "m" / "model.pkl").write_bytes(b"not the model")
    with pytest.raises(RuntimeError, match="hash"):
        ClassicalAdapter("linear", True, 2).load(tmp_path / "m")


# ---- A3 / A4: study lifecycle ----------------------------------------------------------------------------------------
def test_study_lifecycle_resume_sealed_test_and_replay(tmp_path):
    p = _tab_csv(tmp_path / "t.csv")
    cfg = _cfg(p, models=["dummy", "linear", "random_forest", "xgboost_not_a_model", "cnn1d"],
               search={"max_trials": 6, "sampler": "tpe", "startup_random_trials": 2})
    st = Study.create(C.validate(cfg), tmp_path / "runs")
    assert (st.dir / "sealed" / "test.npz").exists()
    dev = np.load(st.dir / "data" / "dev.npz")["source_rows"]
    test = np.load(st.dir / "sealed" / "test.npz")["source_rows"]
    assert not set(dev) & set(test)
    # interrupt after 3 trials
    stop = threading.Event()
    seen = []
    st.run(InlineExecutor(), stop=stop, on_trial=lambda t: (seen.append(t["id"]), len(seen) >= 3 and stop.set()))
    assert st.state() == "PAUSED"
    before = {t["id"]: t["result"] for t in st.store.trials() if t["status"] == "COMPLETED"}
    # a coordinator crash leaves a trial RUNNING: resume re-runs it under the same id
    crashed = st.store.add("random", "linear", {"C": 0.5}, [17], 1.0)
    st.store.update(crashed, status="RUNNING")
    st2 = Study.create(C.validate(cfg), tmp_path / "runs")          # same config: reopens the same study
    st2.run(InlineExecutor())
    rows = st2.store.trials()
    ids = [t["id"] for t in rows]
    assert len(ids) == len(set(ids))
    assert all(next(t for t in rows if t["id"] == k)["result"] == v for k, v in before.items())
    assert next(t for t in rows if t["id"] == crashed)["status"] == "COMPLETED"
    skipped = {t["candidate"]: t["reason"] for t in rows if t["status"] == "SKIPPED"}
    assert "cnn1d" in skipped and "unknown candidate" in skipped["xgboost_not_a_model"]
    assert any(t["stage"] == "tpe" for t in rows) and any(t["stage"] == "shortlist" for t in rows)
    assert all(t["stage"] != "shortlist" or len(t["seeds"]) == 3 for t in rows)
    # the spec a worker gets has no path to the sealed data
    spec = st2._spec(999, "linear", {}, [17], 1.0, "random")
    assert str(st2.dir / "sealed") not in json.dumps(spec) and "test.npz" not in json.dumps(spec)
    # changing the config of an existing study is refused
    with pytest.raises(StudyError, match="different configuration"):
        Study.create(C.validate({**cfg, "search": {**cfg["search"], "max_trials": 7}}), tmp_path / "runs")
    with pytest.raises(StudyError, match="freeze"):
        st2.evaluate_sealed()
    man = st2.freeze()
    assert man["model_sha256"] and man["split_hash"] and man["config_hash"]
    res = st2.evaluate_sealed()
    assert res["primary"] is not None and res["n"] > 0 and "generalization_gap" in res
    with pytest.raises(StudyError, match="already used"):
        st2.evaluate_sealed()
    lb = st2.leaderboard()
    rep = st2.replay(lb[0]["trial"])
    assert rep["reproduced"], rep
    assert (st2.dir / "model_card.md").exists() and (st2.dir / "report.html").exists()


def test_hard_constraints_never_pass_on_unknown_resources(tmp_path):
    p = _tab_csv(tmp_path / "t.csv")
    cfg = C.validate(_cfg(p, study="cons", constraints={"max_ram_bytes": 4096}))
    st = Study.create(cfg, tmp_path / "runs")
    st.run(InlineExecutor())
    lb = st.leaderboard()
    assert lb and all(not r["feasible"] for r in lb)
    with pytest.raises(StudyError, match="constraints"):
        st.freeze()


def test_local_executor_isolates_and_times_out(tmp_path):
    p = _rul_csv(tmp_path / "r.csv")
    cfg = C.validate({"schema_version": 1, "study": "slow", "task": "sequence_regression",
                      "data": {"path": str(p), "entity": "engine", "time": "cycle", "target": "rul",
                               "features": ["s1", "s2"], "window": 16, "hop": 4},
                      "protocol": {"inner_folds": 3, "seeds": [3]}, "models": ["dummy"],
                      "search": {"max_trials": 1, "sampler": "defaults", "trial_timeout_seconds": 120},
                      "execution": {"backend": "local"}})
    st = Study.create(cfg, tmp_path / "runs")
    spec = st._spec(1, "dummy", {}, [3], 1.0, "defaults")
    ok = LocalExecutor(timeout=120, threads=1).run(spec)
    assert ok["status"] == "COMPLETED" and ok["cost"]["peak_rss_bytes"] > 0
    spec2 = st._spec(2, "hist_gb", {"max_iter": 500}, [3], 1.0, "defaults")
    slow = LocalExecutor(timeout=0.01, threads=1).run(spec2)
    assert slow["status"] == "FAILED" and "timeout" in slow["reason"]


def test_capabilities_list_supported_blocked_and_ongoing():
    cap = registry.capabilities()
    st = {c["id"]: c["status"] for c in cap["candidates"]}
    assert st["dummy"] == "supported" and st["linear"] == "supported"
    assert {o["id"] for o in cap["ongoing"]} >= {"patchcore_padim", "late_fusion"}
    assert next(c for c in cap["candidates"] if c["id"] == "random_forest")["deploy"]["sai"] is None
    assert next(c for c in cap["candidates"] if c["id"] == "gru")["deploy"]["sai"] == "xmodels"
    assert st["tabpfn"] in ("supported", "blocked") and st["chronos_bolt"] in ("supported", "blocked")
    with pytest.raises(KeyError, match="ongoing"):
        registry.get("patchcore_padim")
