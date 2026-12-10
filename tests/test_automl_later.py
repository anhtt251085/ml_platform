# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""AutoML roadmap "Later" (docs/AUTOML_RESEARCH.md): L1 architecture search by regularized evolution over SAI Core
operators, L2 search on the data owner's site through the VPC worker, L3 the assistive advisor, L4 label-issue
detection and active learning, L5 the robustness suite, L6 simulated INT4 (research only)."""

from __future__ import annotations

import http.server
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "automl"))

from sai_automl import AutoML, advisor, bench, datacentric, registry, robustness, site  # noqa: E402

pytest.importorskip("sklearn")
pytest.importorskip("torch")


def _seq(n=600, seed=0, flips=0):
    h = bench.synthetic("sequence_classification", seed, n)
    y = h["y"].copy()
    flip = np.random.default_rng(3).choice(len(y), flips, replace=False) if flips else np.array([], int)
    y[flip] = (y[flip] + 1) % 3
    return h, y, flip


@pytest.fixture(scope="module")
def nas_study(tmp_path_factory):
    h, y, flip = _seq(flips=15)
    aml = AutoML("sequence_classification", study="nas", root=str(tmp_path_factory.mktemp("nas")), models=["nas1d"],
                 search={"max_trials": 12, "sampler": "evolution", "startup_random_trials": 5,
                         "evolution": {"population": 6, "tournament": 3, "fidelity": 0.5}},
                 # qat off: these tests are about search, label review and robustness; with QAT (round 19's auto
                 # fine-tunes on small hold-outs) the INT8 ranking, so the shortlisted configs, change with it
                 quantization={"mode": "ptq", "research_bits": [4], "qat": "off"}, execution={"backend": "inline"})
    aml.fit(h["X"], y, classes=h["classes"], groups=h["groups"])
    return aml, h, y, flip


# ---- L1 ----------------------------------------------------------------------------------------------------------
def test_mutation_keeps_conditional_spaces_valid():
    sp = registry.get("nas1d").space
    rng = np.random.default_rng(0)
    cfg = sp.defaults()
    for _ in range(200):
        new = sp.mutate(cfg, rng)
        assert new != cfg and sp.valid(new) is None
        nb = new["blocks"]
        assert all(f"w{b}" in new for b in range(nb)) and not any(f"w{b}" in new for b in range(nb, 5))
        cfg = new
    assert "nas1d" not in [c.id for c in registry.CANDIDATES if not c.opt_in]        # never part of models: auto


def test_regularized_evolution_mutates_tournament_winners(nas_study):
    aml = nas_study[0]
    tr = {t["id"]: t for t in aml.study.store.trials()}
    evo = [t for t in tr.values() if t["stage"] == "evolution"]
    assert evo and all(t["fidelity"] == 0.5 for t in evo)
    for t in evo:                                   # a child differs from its parent in one gene (+ re-drawn genes)
        parent = tr[t["optuna"]["parent"]]
        assert parent["stage"] in ("random", "evolution") and parent["candidate"] == "nas1d"
        assert t["config"] != parent["config"]
    keys = [json.dumps(t["config"], sort_keys=True) for t in tr.values() if t["stage"] in ("random", "evolution")]
    assert len(keys) == len(set(keys))
    assert any(r["stage"] == "shortlist" for r in aml.leaderboard())            # shortlist re-runs at full fidelity


def test_nas_genome_maps_to_sai_core_operators():
    from backend import archspec, automl_bridge
    cfg = {"blocks": 3, "w0": 16, "k0": 5, "d0": 1, "p0": 1, "w1": 32, "k1": 3, "d1": 2, "p1": 0,
           "w2": 24, "k2": 7, "d2": 4, "p2": 1}
    spec = automl_bridge.to_spec("nas1d", cfg, {"kind": "sequence_windows", "channels": 2, "window": 64, "n_out": 3})
    ops = [l["op"] for l in spec["layers"]]
    assert ops.count("conv") == 3 and ops.count("maxpool") == 2 and ops[-1] == "gap"
    assert archspec.summary(spec)["params"] > 0


# ---- L6 ----------------------------------------------------------------------------------------------------------
def test_int4_is_reported_next_to_int8_never_selected_on(nas_study):
    rows = [r for r in nas_study[0].leaderboard() if r["stage"] == "shortlist"]
    assert rows and all(r["primary_int4"] is not None for r in rows)
    assert all(r["metric_basis"].startswith("int8") for r in rows)


# ---- L4 ----------------------------------------------------------------------------------------------------------
def test_label_issues_find_flipped_labels_from_out_of_fold_predictions(nas_study):
    aml, h, y, flip = nas_study
    iss = datacentric.label_issues(aml.study)
    flagged = {r["row"] for r in iss["issues"]}
    dev_rows = set(int(r) for r in json.loads((aml.study.dir / "data" / "dev.npz.json").read_text()) and
                   np.load(aml.study.dir / "data" / "dev.npz")["source_rows"].tolist())
    planted = set(flip.tolist()) & dev_rows
    assert planted and len(flagged & planted) >= 0.7 * len(planted)              # recall
    assert len(flagged - planted) <= max(2, 0.3 * len(flagged))                   # precision
    for r in iss["issues"]:
        assert r["given"] != r["suggested"] and 0 <= r["self_confidence"] <= 1


def test_active_learning_ranks_uncertain_examples_first(nas_study):
    aml, h, *_ = nas_study
    aml.freeze()
    out = datacentric.rank_for_labelling(aml.study, h["X"][:60], limit=10)
    u = [r["uncertainty"] for r in out["ranked"]]
    assert len(u) == 10 and u == sorted(u, reverse=True)


# ---- L5 ----------------------------------------------------------------------------------------------------------
def test_robustness_suite_runs_in_the_single_test_opening(nas_study):
    aml = nas_study[0]
    robustness.register("unit_spike", lambda X, rng: X + (rng.random(X.shape) < 0.01) * 5.0)
    res = aml.evaluate()
    rb = res["robustness"]
    assert {"noise_snr10", "gain_drift", "dead_channel_0", "dead_channel_1", "speed_5pct", "unit_spike"} <= set(rb["perturbed"])
    assert rb["delta"]["noise_snr30"] is not None
    with pytest.raises(Exception, match="already"):
        aml.study.evaluate_sealed()                                              # still opened once
    X = np.ones((4, 2, 32))
    names = dict(robustness.perturbations(X, ["dead_channel", "gain_drift"]))
    assert (names["dead_channel_1"][:, 1] == 0).all() and names["gain_drift"].shape == X.shape


# ---- L3 ----------------------------------------------------------------------------------------------------------
def test_advisor_proposals_are_validated_scoped_and_recorded(tmp_path):
    h, y, _ = _seq(300)
    aml = AutoML("sequence_classification", study="adv", root=str(tmp_path), models=["cnn1d"],
                 search={"max_trials": 2, "sampler": "random", "startup_random_trials": 2, "advisor": "heuristic"},
                 execution={"backend": "inline"}, quantization={"mode": "none"})
    aml.fit(h["X"], y, classes=h["classes"], groups=h["groups"])
    rec = json.loads((aml.study.dir / "advisor.json").read_text())
    assert rec["accepted"] == {"selection.ensemble": True} and aml.study.cfg["selection"]["ensemble"]
    assert "ch0" not in json.dumps(rec["brief"])                                 # no column names in the brief
    assert "Best on development data" in aml.study.explain()
    seen = {}

    def llm(prompt):
        seen["prompt"] = prompt
        return ('Proposal: {"changes": {"protocol": {"test": "none"}, "data": {"target": "x"}, '
                '"models": ["tabpfn"], "search": {"max_trials": 3, "sampler": "evolution"}}, "notes": ["n"]}')
    advisor.register("fake_llm", advisor.LLMAdvisor(llm, "fake_llm"))
    aml2 = AutoML("sequence_classification", study="adv2", root=str(tmp_path), models=["cnn1d"],
                  search={"max_trials": 2, "sampler": "random", "startup_random_trials": 2, "advisor": "fake_llm"},
                  execution={"backend": "inline"}, quantization={"mode": "none"})
    aml2.fit(h["X"], y, classes=h["classes"], groups=h["groups"])
    rec = json.loads((aml2.study.dir / "advisor.json").read_text())
    assert rec["accepted"] == {"search.max_trials": 3, "search.sampler": "evolution"}
    assert any("protocol" in r for r in rec["rejected"]) and any("data" in r for r in rec["rejected"])
    assert aml2.study.cfg["protocol"]["test"] != "none"
    assert "sealed" not in seen["prompt"] and "test.npz" not in seen["prompt"]
    advisor.register("broken", advisor.LLMAdvisor(lambda p: "no json here"))
    rep = advisor.get("broken").propose({"task": "x"})
    assert rep["changes"] == {} and "no JSON" in rep["notes"][0]


# ---- L2 ----------------------------------------------------------------------------------------------------------
def test_site_report_is_allow_listed(nas_study):
    aml = nas_study[0]
    rep = site.share(aml.study)
    txt = json.dumps(rep, default=str)
    assert rep["leaderboard"] and rep["test"]["primary"] is not None and rep["splits"]["hash"]
    for forbidden in ('"pred":', "predictions_dev", "predictions_test", "source_rows", "ch0", "dev.npz", str(aml.study.dir)):
        assert forbidden not in txt, forbidden
    import re
    assert not re.search(r'"w\d{2,}"', txt)                                       # no example ids
    assert "confusion" not in json.dumps(rep["test"]["metrics"])


CSV = None


class _Store(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.endswith("/plant/line7.csv"):
            body = CSV
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, *a):
        pass


def test_on_site_study_through_the_vpc_worker(tmp_path, monkeypatch):
    global CSV
    os.environ.setdefault("SAI_PLATFORM_DATA", str(tmp_path / "plat"))
    os.environ.setdefault("SAI_PLATFORM_ADMIN_EMAIL", "admin@test.local")
    os.environ.setdefault("SAI_PLATFORM_ADMIN_PASSWORD", "admin-pass-123")
    import socket
    import subprocess

    import uvicorn
    from fastapi.testclient import TestClient

    from backend import vpc
    from backend.app import app
    rng = np.random.default_rng(0)
    rows = ["unit,secret_pressure,secret_flow,state"]
    for i in range(240):
        p, f = rng.normal(), rng.normal()
        rows.append(f"u{i % 24},{p:.4f},{f:.4f},{'leak' if p + 0.5 * f > 0.3 else 'ok'}")
    CSV = ("\n".join(rows) + "\n").encode()
    store = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Store)
    threading.Thread(target=store.serve_forever, daemon=True).start()
    monkeypatch.setattr(vpc, "WAIT_S", 0.3)
    with TestClient(app) as c:
        r = c.post("/api/auth/login", json={"email": os.environ["SAI_PLATFORM_ADMIN_EMAIL"],
                                            "password": os.environ["SAI_PLATFORM_ADMIN_PASSWORD"]})
        c.headers["Authorization"] = f"Bearer {r.json()['token']}"
        w = c.post("/api/admin/vpc-workers", json={"name": "site-1"}).json()
        con = c.post("/api/connectors", json={"kind": "s3", "name": "plant store", "config": {
            "endpoint": f"http://127.0.0.1:{store.server_port}", "bucket": "b", "path_style": True,
            "access_key": "k", "via_worker": True}, "secrets": {}}).json()
        bad = c.post("/api/automl/site-studies", json={"connection_id": con["id"], "task": "tabular_classification",
                                                        "target": "state"})
        assert bad.status_code == 400                                             # no key / query
        t = c.post("/api/automl/site-studies", json={
            "connection_id": con["id"], "key": "plant/line7.csv", "task": "tabular_classification", "target": "state",
            "entity": "unit", "models": ["logistic", "random_forest"], "max_trials": 3}).json()
        s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
        threading.Thread(target=server.run, daemon=True).start()
        for _ in range(50):
            if server.started:
                break
            time.sleep(0.1)
        try:
            (tmp_path / "sec.json").write_text(json.dumps({"plant store": {           # pinned to its endpoint
                "endpoint": f"http://127.0.0.1:{store.server_port}", "bucket": "b", "secret_key": "s"}}))
            env = {**os.environ, "SAI_VPC_TOKEN": w["token"], "SAI_PLATFORM_DATA": str(tmp_path / "w")}
            p = subprocess.run([sys.executable, str(ROOT / "tools" / "vpc_worker.py"), "--server",
                                f"http://127.0.0.1:{port}", "--secrets", str(tmp_path / "sec.json"), "--once"],
                               env=env, capture_output=True, text=True, timeout=600)
            assert p.returncode == 0, p.stderr
        finally:
            server.should_exit = True
            store.shutdown()
            c.post(f"/api/admin/vpc-workers/{w['id']}/disable")       # leave no online worker for other tests
        lst = c.get("/api/automl/site-studies").json()
        mine = next(x for x in lst if x["id"] == t["id"])
        assert mine["status"] == "succeeded", (mine, p.stdout, p.stderr)
        rep = mine["report"]
        assert rep["leaderboard"] and rep["test"]["primary"] is not None and rep["splits"]["n_test"] > 0
        stored = json.dumps(mine)
        assert "secret_pressure" not in stored and "u17" not in stored and "leak" not in stored
        assert not list((tmp_path / "w").glob("**/*.csv"))                     # the worker kept nothing
