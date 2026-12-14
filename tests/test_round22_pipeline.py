# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Round 22: the training pipeline and the job queue under multi-tenant load and faults.

Job lifecycle (claim races, a worker killed mid-job, crash loops, cancel of a lost job, wall-clock limit, a stuck
step), per-organisation fairness and caps, job ids and logs as customers see them, architecture size budget,
training memory / cancel bounds, INT8 export and calibration fits on degenerate numbers."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid

import numpy as np
import pytest
import torch

from backend import archspec, calibrate, catalog, config, db, jobqueue, pipeline, qexport, trainer

db.init()


def _uid(prefix: str) -> str:
    return f"{prefix}{uuid.uuid4().hex[:8]}"


def _insert(kind="calibration", status="queued", worker=None, updated=None, attempts=0, org=None, created=None,
            cancel=0, priority=0) -> str:
    jid = _uid("job_r22")
    stages = [{"key": k, "title": t, "status": "pending"} for k, t in jobqueue.STAGES[kind]]
    with db.conn() as c:
        c.execute("INSERT INTO jobs (id, kind, status, stages, params, created, updated, worker, attempts,"
                  " cancel_requested, priority, progress, org_id) VALUES (?,?,?,?,?,?,?,?,?,?,?,0,?)",
                  (jid, kind, status, json.dumps(stages), "{}", created if created is not None else db.now(),
                   updated if updated is not None else db.now(), worker, attempts, cancel, priority, org))
    return jid


def _row(jid):
    with db.conn() as c:
        return db.row(c.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone())


def _close(*jids):
    with db.conn() as c:
        for j in jids:
            c.execute("UPDATE jobs SET status='cancelled' WHERE id=? AND status IN ('queued', 'running')", (j,))


@pytest.fixture
def paused():
    """In-process workers of the app (other tests) claim nothing while a test drives claim() itself."""
    was = bool(db.get_setting("queue_paused", False))
    jobqueue.pause_workers(True)
    with db.conn() as c:            # leftovers of other test files must not compete for these claims
        c.execute("UPDATE jobs SET status='cancelled' WHERE status='queued' AND kind='calibration'")
    try:
        yield
    finally:
        jobqueue.pause_workers(was)


# ---- claim / lease / requeue ---------------------------------------------------------------------------------------
def test_two_workers_never_claim_the_same_job(paused):
    jid = _insert()
    won, barrier = [], threading.Barrier(8)

    def worker(i):
        barrier.wait()
        j = jobqueue.claim(f"race-w{i}", ["calibration"])
        if j:
            won.append((i, j["id"]))

    ts = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    assert [j for _, j in won].count(jid) == 1
    assert _row(jid)["attempts"] == 1
    _close(jid)


def test_a_job_that_kills_its_worker_every_time_fails_after_two_attempts(paused):
    """SIGKILL of the worker mid-job, twice: requeued once, then failed with a reason (no crash loop)."""
    host = _uid("r22host-")
    jid = _insert()
    for attempt in (1, 2):
        j = jobqueue.claim(f"{host}:999999990:t0", ["calibration"])
        assert j and j["id"] == jid and _row(jid)["attempts"] == attempt
        out = jobqueue.requeue_own_host(host)          # the restarted worker finds the dead pid's job
        assert jid in out
    r = _row(jid)
    assert r["status"] == "failed" and r["error"] == "worker lost twice"


def test_stale_job_with_a_cancel_request_ends_cancelled_not_requeued(paused):
    old = db.now() - jobqueue.STALE_RUNNING_S - 10
    a = _insert(status="running", worker="gone:1:t0", updated=old, attempts=1, cancel=1)
    b = _insert(status="running", worker="gone:1:t0", updated=old, attempts=1)
    c_ = _insert(status="running", worker="gone:1:t0", updated=old, attempts=2)
    jobqueue.requeue_stale()
    assert _row(a)["status"] == "cancelled" and _row(a)["error"] == "cancelled by user"
    assert _row(b)["status"] == "queued" and _row(b)["worker"] is None
    assert _row(c_)["status"] == "failed" and _row(c_)["updated"] > old
    host = _uid("r22host-")
    d = _insert(status="running", worker=f"{host}:999999991:t0", attempts=1, cancel=1)
    assert d in jobqueue.requeue_own_host(host)
    assert _row(d)["status"] == "cancelled"
    _close(a, b, c_, d)


def test_queued_job_with_cancel_request_is_never_started(paused):
    jid = _insert(cancel=1)                 # e.g. requeued after the cancel of a running job
    assert jobqueue.claim("w-r22", ["calibration"]) is None
    assert _row(jid)["status"] == "cancelled"


def test_cancel_before_start_and_while_running(paused):
    jid = pipeline.create("calibration", {}, org_id=_uid("org_r22"))["id"]
    pipeline.cancel(jid)
    assert _row(jid)["status"] == "cancelled"
    assert jobqueue.claim("w-r22", ["calibration"]) is None
    j2 = _insert(status="running", worker="w-r22")

    def runner(ctx, p):
        ctx.stage("prepare")
        pipeline.cancel(ctx.id)
        ctx.stage("prepare", "done")
        ctx.stage("run")                    # the next stage notices the cancel
        raise AssertionError("not reached")

    orig = pipeline.run_calibration
    pipeline.run_calibration = runner
    try:
        jobqueue._run(j2, "calibration", {}, worker="w-r22")
    finally:
        pipeline.run_calibration = orig
    r = jobqueue.get(j2)
    assert r["status"] == "cancelled" and r["error"] == "cancelled by user"
    assert "running" not in {s["status"] for s in r["stages"]}


# ---- fairness and caps ---------------------------------------------------------------------------------------------
def test_one_tenant_cannot_starve_another(paused, monkeypatch):
    monkeypatch.setenv("SAI_PLATFORM_ORG_MAX_RUNNING", "0")        # ordering alone, no cap
    a, b = _uid("org_a"), _uid("org_b")
    t0 = db.now() - 1000
    flood = [_insert(org=a, created=t0 + i) for i in range(6)]      # tenant A queued first
    running_a = _insert(status="running", worker="w-x", org=a)
    late_b = _insert(org=b, created=t0 + 100)
    j = jobqueue.claim("w-r22", ["calibration"])
    assert j["id"] == late_b                    # B has nothing running: it goes first
    j = jobqueue.claim("w-r22", ["calibration"])
    assert j["id"] == flood[0]
    _close(*flood, running_a, late_b)


def test_org_running_cap(paused, monkeypatch):
    monkeypatch.setenv("SAI_PLATFORM_ORG_MAX_RUNNING", "1")
    a = _uid("org_a")
    held = _insert(status="running", worker="w-x", org=a)
    q = _insert(org=a)
    assert jobqueue.claim("w-r22", ["calibration"]) is None          # A is at its cap
    assert _row(q)["status"] == "queued"
    _close(held)
    j = jobqueue.claim("w-r22", ["calibration"])
    assert j and j["id"] == q
    _close(q)


def test_org_queued_cap_refuses_with_429(paused, monkeypatch):
    monkeypatch.setenv("SAI_PLATFORM_ORG_MAX_QUEUED", "2")
    org = _uid("org_q")
    made = [pipeline.create("calibration", {}, org_id=org)["id"] for _ in range(2)]
    with pytest.raises(jobqueue.QueueFull) as e:
        pipeline.create("calibration", {}, org_id=org)
    assert e.value.status_code == 429 and "limit 2" in str(e.value)
    other = pipeline.create("calibration", {}, org_id=_uid("org_q"))["id"]    # other tenants are unaffected
    _close(*made, other)


# ---- wall-clock limit ---------------------------------------------------------------------------------------------
def test_job_past_its_time_limit_fails_with_a_reason(monkeypatch):
    monkeypatch.setenv("SAI_PLATFORM_JOB_MAX_S", "0.2")
    jid = _insert(status="running", worker="w-r22")

    def slow(ctx, p):
        ctx.stage("prepare")
        time.sleep(0.4)
        ctx.stage("prepare", "done")
        ctx.stage("run")                    # first check after the limit

    monkeypatch.setattr(pipeline, "run_calibration", slow)
    jobqueue._run(jid, "calibration", {}, worker="w-r22")
    r = jobqueue.get(jid)
    assert r["status"] == "failed" and r["error"].startswith("JobTimeout") and "0 s" in r["error"]
    assert "cancelled" not in {s["status"] for s in r["stages"]}


def test_stuck_step_is_ended_by_the_heartbeat(monkeypatch):
    monkeypatch.setenv("SAI_PLATFORM_JOB_MAX_S", "0.1")
    monkeypatch.setattr(jobqueue, "HEARTBEAT_S", 0.05)
    monkeypatch.setattr(jobqueue, "JOB_GRACE_S", 0.1)
    jid = _insert(status="running", worker="w-r22")
    seen = {}

    def stuck(ctx, p):                      # never checks for cancel / the deadline
        time.sleep(0.6)
        seen["status"] = _row(ctx.id)["status"]

    monkeypatch.setattr(pipeline, "run_calibration", stuck)
    jobqueue._run(jid, "calibration", {}, worker="w-r22")
    assert seen["status"] == "failed"
    assert _row(jid)["status"] == "failed" and "time limit" in _row(jid)["error"]


# ---- ids, directories, logs ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("bad", ["../../etc", "job/../x", "a" * 80, "job x", "/abs", ".hidden"])
def test_job_ids_cannot_escape_the_jobs_directory(bad):
    with pytest.raises(ValueError):
        jobqueue.Ctx(bad, "calibration")
    with pytest.raises(ValueError):
        pipeline.create("calibration", {}, jid=bad)


def test_job_logs_and_errors_carry_no_server_paths(monkeypatch):
    jid = _insert(status="running", worker="w-r22")

    def leaky(ctx, p):
        ctx.stage("prepare")
        ctx.log(f"wrote {config.DATA_DIR}/jobs/{ctx.id}/model.onnx and /usr/lib/x86_64-linux-gnu/libfoo.so")
        raise OSError(f"cannot open {config.DATA_DIR}/datasets/ds_0123456789/data.npz")

    monkeypatch.setattr(pipeline, "run_calibration", leaky)
    jobqueue._run(jid, "calibration", {}, worker="w-r22")
    j = jobqueue.get(jid)
    text = jobqueue.log_text(jid) + j["error"]
    assert str(config.DATA_DIR) not in text and "/usr/lib" not in text
    assert "model.onnx" in text and "data.npz" in j["error"]


# ---- architecture budget ------------------------------------------------------------------------------------------
_IN = {"channels": 1, "height": 1, "width": 128}


@pytest.mark.parametrize("spec,needle", [
    ({"input": {"channels": 512, "height": 512, "width": 8192}, "layers": [{"op": "fc", "out": 1024}]}, "parameters"),
    ({"input": _IN, "layers": [{"op": "fc", "out": 1024}] * 500}, "layers"),
    ({"input": _IN, "layers": [{"op": "fc", "out": 1024}] * 100}, "parameters"),
    ({"input": {"channels": 64, "height": 256, "width": 256}, "layers": [{"op": "pwconv", "out": 128}] * 2 + [{"op": "gap"}]},
     "activation"),
    ({"input": {"channels": 8, "height": 256, "width": 256}, "layers": [{"op": "conv", "out": 32, "k": 31}] * 4}, "MACs"),
    ({"input": _IN, "layers": [{"op": "conv", "out": 8, "stride": 0}]}, "stride"),
    ({"input": _IN, "layers": [{"op": "conv", "out": 8, "dilation": -2}]}, "dilation"),
    ({"input": _IN, "layers": [{"op": "dropout", "p": 5}]}, "dropout"),
    ({"input": _IN, "layers": [{"op": "dropout", "p": "nan"}]}, "p must be"),
    ({"input": _IN, "layers": ["conv"]}, "object"),
    ({"input": _IN, "layers": {"op": "conv"}}, "list"),
    ({"input": _IN, "layers": [], "outputs": "many"}, "outputs"),
    ({"input": {"channels": "1e999", "width": 8}, "layers": []}, "input"),
])
def test_archspec_rejects_oversized_or_malformed_specs_up_front(spec, needle):
    with pytest.raises(archspec.SpecError) as e:
        archspec.normalize(spec)
    assert needle in str(e.value)


def test_builtin_pool_fits_the_budget():
    for t in catalog.builtin().values():
        inp = t["input"]
        n = len(t["labels"]) if t["task"] == "classification" else 1 if t["task"] == "regression" else \
            inp["channels"] * inp.get("height", 1) * inp["width"]
        for layers in t["variants"].values():
            archspec.normalize({"input": inp, "layers": layers, "outputs": n})


# ---- training bounds ------------------------------------------------------------------------------------------------
def _data(n=96, w=32, scale=1.0):
    rng = np.random.default_rng(0)
    y = np.arange(n) % 2
    X = (rng.normal(0, 1, (n, 1, 1, w)) + y[:, None, None, None]).astype(np.float32) * scale
    return X, y, trainer.split(y, "classification")


def test_training_batch_is_capped_by_the_memory_budget(monkeypatch):
    monkeypatch.setenv("SAI_PLATFORM_TRAIN_MEM_MB", "0.05")
    X, y, idx = _data()
    spec = trainer.build_spec([{"op": "conv", "out": 8}], X, "classification", 2)
    lines = []
    net, hist = trainer.train(spec, X, y, idx, "classification", epochs=1, log=lines.append,
                              cfg={"extend_small_data": False, "batch_size": 64})
    assert any("training memory budget" in s for s in lines)
    assert hist


def test_cancel_is_noticed_inside_a_long_epoch(monkeypatch):
    X, y, idx = _data(n=400)
    spec = trainer.build_spec([{"op": "fc", "out": 8}], X, "classification", 2)
    clock = {"t": 0.0}

    class FakeTime:
        @staticmethod
        def time():
            clock["t"] += 5.0               # every batch looks like seconds of work
            return clock["t"]

    monkeypatch.setattr(trainer, "time", FakeTime)
    calls, epochs_done = [], []

    def cancelled():
        calls.append(1)
        return len(calls) >= 2              # the epoch-start check passes, the first in-epoch check cancels

    with pytest.raises(InterruptedError):
        trainer.train(spec, X, y, idx, "classification", epochs=3, cancelled=cancelled,
                      metric=epochs_done.append, cfg={"extend_small_data": False, "batch_size": 16})
    assert not epochs_done                  # stopped before the first epoch finished


def test_divergent_data_fails_with_a_clear_error():
    X, y, idx = _data(scale=3e38)
    spec = trainer.build_spec([{"op": "fc", "out": 8}], X, "classification", 2)
    with pytest.raises(ValueError, match="no finite validation loss"):
        trainer.train(spec, X, y, idx, "classification", epochs=2, cfg={"extend_small_data": False})


def test_predict_in_batches_matches_one_forward():
    X, y, idx = _data(n=40)
    spec = trainer.build_spec([{"op": "conv", "out": 4}, {"op": "gap"}], X, "classification", 2)
    net = archspec.SpecNet(spec).eval()
    with torch.no_grad():
        full = net(torch.from_numpy(X)).numpy()
    np.testing.assert_allclose(trainer.predict(net, X, batch=7), full, rtol=1e-5, atol=1e-6)
    assert trainer.predict(net, X[:0]).shape[0] == 0


# ---- INT8 export / calibration on extreme numbers -------------------------------------------------------------------
def test_act_q_extreme_ranges():
    for lo, hi in ((float("nan"), 1.0), (-float("inf"), 0.0), (0.0, float("inf"))):
        with pytest.raises(qexport.QuantError):
            qexport.act_q(lo, hi)
    for lo, hi in ((0.0, 1e-45), (-1e-44, 0.0), (0.0, 0.0), (-3e38, 3e38)):
        s, z = qexport.act_q(lo, hi)
        assert np.isfinite(s) and s > 0 and -128 <= z <= 127
    with pytest.raises(qexport.QuantError):
        qexport._wq(np.array([[np.nan, 1.0]], np.float32))


def test_export_of_a_diverged_model_is_refused(tmp_path):
    spec = archspec.normalize({"input": _IN, "layers": [{"op": "fc", "out": 4}], "outputs": 2})
    net = archspec.SpecNet(spec).eval()
    with torch.no_grad():
        net.mods[0].weight[0, 0] = float("nan")
    with pytest.raises(qexport.QuantError):
        qexport.export_qdq(net, np.zeros((4, 1, 1, 128), np.float32), tmp_path / "m.onnx")


def test_calibration_fit_ignores_broken_measurements():
    f = calibrate.fit_line([(1000, 3000), (2000, 6000), (1, float("nan")), (5, float("inf")), (-3, 10), (7, -1)])
    assert f["samples"] == 2 and abs(f["slope"] - 3.0) < 1e-9
    r = calibrate.fit_ratio([(1000, 31_000), (float("nan"), 1)])
    assert r["samples"] == 1 and r["slope"] == 31.0
    with pytest.raises(ValueError):
        calibrate.fit_line([(float("nan"), float("nan"))])
    pts = [{"evidence": "measured", "counted": float("inf"), "macs": 10, "scope": "model", "target": "t", "key": "fast"}]
    assert calibrate.fit_points(pts) == []


@pytest.mark.parametrize("body", [
    {"name": "x", "labels": ["a", "b"], "variants": ["tiny"]},
    {"name": ["x"]},
    "not an object",
    {"name": "x", "labels": "ab", "variants": {"tiny": [{"op": "fc", "out": 4}]}},
    {"name": "x", "labels": ["a", "b"], "input": {"channels": 1, "width": 64}, "hop": [1],
     "variants": {"tiny": [{"op": "fc", "out": 4}]}},
    {"name": "x", "labels": ["a", "b"], "input": {"channels": 1, "width": 64},
     "variants": {"tiny": [{"op": "fc", "out": 1024}] * 40}},
])
def test_malformed_or_huge_studio_templates_fail_with_value_errors(body):
    from backend import store
    with pytest.raises(ValueError):
        store.save_template(body)
