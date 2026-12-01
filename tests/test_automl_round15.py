# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Round 15: architecture-library entries, model-pool (Studio) template sizes and inline specs as AutoML candidates,
searched next to the built-in families, costed with SAI plans, promotable to a deployable project."""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "automl"))
os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))
os.environ.setdefault("SAI_PLATFORM_ADMIN_EMAIL", "admin@test.local")
os.environ.setdefault("SAI_PLATFORM_ADMIN_PASSWORD", "admin-pass-123")

pytest.importorskip("torch")
pytest.importorskip("sklearn")

TINY = [{"op": "conv", "out": 8, "k": 5, "stride": 2}, {"op": "maxpool", "k": 2}, {"op": "gap"}]


def test_width_scaling_keeps_the_head_and_attention_heads():
    from backend import automl_spec
    layers = [{"op": "conv", "out": 16, "k": 3}, {"op": "dwconv", "k": 3}, {"op": "pwconv", "out": 24},
              {"op": "gap"}, {"op": "fc", "out": 32, "relu": True}]
    s = automl_spec.spec_for(layers, {"kind": "sequence", "channels": 3, "window": 128}, 5, 0.5)
    outs = [x.get("out") for x in s["layers"] if x["op"] in ("conv", "pwconv", "fc")]
    assert outs == [8, 12, 16] and s["outputs"] == 5                  # the head is not scaled
    att = [{"op": "fc", "out": 24}, {"op": "attention", "heads": 4}, {"op": "layernorm"}, {"op": "gap"}]
    s2 = automl_spec.spec_for(att, {"kind": "sequence", "channels": 3, "window": 64}, 3, 0.75)
    assert s2["layers"][0]["out"] % 4 == 0 and s2.get("layout") == "sequence"
    assert automl_spec.scale_layers(layers, 1.0) == layers


def test_sources_are_checked_on_the_real_input_with_reasons():
    from backend import automl_spec
    srcs = [{"name": "lib 1d", "layers": TINY, "source": "library", "key": "a", "inputs": ["timeseries"],
             "tasks": ["classification"]},
            {"name": "lib 2d", "layers": TINY, "source": "library", "key": "b", "inputs": ["2d"],
             "tasks": ["classification"]},
            {"name": "regression only", "layers": TINY, "source": "library", "key": "c", "inputs": ["timeseries"],
             "tasks": ["regression"]},
            {"name": "too deep", "layers": [{"op": "maxpool", "k": 2}] * 8 + [{"op": "gap"}],
             "source": "custom", "key": "d"},
            {"name": "bad op", "layers": [{"op": "softmax"}], "source": "custom", "key": "e"}]
    models, skipped = automl_spec.models_for(srcs, "sequence_classification",
                                             {"kind": "sequence", "channels": 3, "window": 64}, 4)
    assert [m["options"]["name"] for m in models] == ["lib 1d"]
    m = models[0]
    assert m["adapter"] == "backend.automl_spec:SpecAdapter" and m["deploy"]["sai"] == "core"
    assert m["deploy"]["int8_twin"] and {p["name"] for p in m["space"]} >= {"width", "lr", "batch"}
    why = {s["name"]: s["reason"] for s in skipped}
    assert "2d" in why["lib 2d"] and "regression" in why["regression only"]
    assert "does not build" in why["too deep"] and "does not build" in why["bad op"]
    _, sk = automl_spec.models_for(srcs[:1], "anomaly_detection", {"kind": "sequence", "channels": 3, "window": 64}, 4)
    assert "made for classification" in sk[0]["reason"]                  # anomaly needs an autoencoder (round 16)


def _windows(n=90, C=2, T=64, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, 3, n)
    t = np.arange(T)
    X = rng.normal(0, 0.4, (n, C, T))
    for i in range(n):
        X[i, 0] += np.sin(2 * np.pi * t / (6 + 5 * y[i]))
    return X.astype(np.float32), y


def test_engine_searches_custom_architectures_next_to_families_and_reopens_them(tmp_path):
    from backend import archlib, automl_spec
    from sai_automl import AutoML
    from sai_automl.study import Study
    lib = archlib.get("cnn-1d-s")
    srcs = [{"name": lib["name"], "layers": lib["layers"], "source": "library", "key": lib["id"],
             "inputs": lib["inputs"], "tasks": lib["tasks"]},
            {"name": "tiny", "layers": TINY, "source": "custom", "key": "tiny"}]
    models, _ = automl_spec.models_for(srcs, "sequence_classification",
                                       {"kind": "sequence", "channels": 2, "window": 64}, 3)
    X, y = _windows()
    aml = AutoML("sequence_classification", study="cs", root=str(tmp_path), models=["cnn1d"] + models,
                 search={"max_trials": 3, "sampler": "defaults"}, execution={"backend": "inline"},
                 quantization={"mode": "ptq"}, protocol={"split": "stratified_kfold", "inner_folds": 2})
    aml.fit(X=X, y=y)
    lb = aml.study.leaderboard()
    cands = {r["candidate"] for r in lb}
    assert {m["id"] for m in models} <= cands and "cnn1d" in cands
    spec_rows = [r for r in lb if automl_spec.is_spec(r["candidate"])]
    assert all(r.get("metric_basis", "").startswith("int8") for r in spec_rows)    # the INT8 twin ranked them
    # a fresh process (the API's freeze / promote) re-registers the study's custom models when it opens the study
    from sai_automl import registry
    ids = {m["id"] for m in models}
    registry.CANDIDATES[:] = [c for c in registry.CANDIDATES if c.id not in ids]
    st = Study(aml.study.dir)
    best = next(r for r in lb if automl_spec.is_spec(r["candidate"]))
    man = st.freeze(best["trial"])
    assert man["candidate"] == best["candidate"]
    spec = automl_spec.to_spec(man["candidate"], man["config"], st.input_spec(man["config"]) | {"n_out": 3})
    assert spec["outputs"] == 3 and spec["input"]["channels"] == 2


def test_int8_twin_quantizes_the_spec_convolutions():
    import torch

    from backend import automl_spec
    from sai_automl.adapters.quant import attach
    m = automl_spec._torch_module(automl_spec.spec_for(TINY, {"kind": "sequence", "channels": 2, "window": 64}, 3))
    seen = []
    h = attach(m)
    for mod in m.modules():
        seen += [type(mod).__name__ for _ in mod._forward_hooks]
    h.calibrate(np.random.default_rng(0).normal(size=(8, 2, 64)).astype(np.float32))
    assert "_Conv" in seen and any(n.endswith("_Linear") for n in seen)   # (parametrized class name)
    assert all(lo is not None and hi > lo for lo, hi in h.ranges()[:2])
    with torch.no_grad():
        assert m(torch.zeros(2, 2, 64)).shape == (2, 3)


def _client():
    from fastapi.testclient import TestClient

    from backend.app import app
    return TestClient(app)


def _wait(c, jid, limit=1800):
    for _ in range(limit):
        st = c.get(f"/api/jobs/{jid}").json()
        if st["status"] in ("succeeded", "failed", "cancelled"):
            return st
        time.sleep(1)
    return st


def test_api_study_with_library_and_custom_architectures_promotes_to_a_project():
    from backend import hil, sai_engine
    with _client() as c:
        r = c.post("/api/auth/login", json={"email": os.environ["SAI_PLATFORM_ADMIN_EMAIL"],
                                            "password": os.environ["SAI_PLATFORM_ADMIN_PASSWORD"]})
        c.headers["Authorization"] = f"Bearer {r.json()['token']}"
        ds = c.post("/api/datasets/demo", json={"template_id": "bearing-fault", "per_class": 30}).json()
        bad = c.post("/api/automl/studies", json={"dataset_id": ds["id"], "architectures": ["ds-cnn-2d-s"]})
        assert bad.status_code == 400 and "2d" in bad.json()["detail"]          # only 2-D input entries chosen
        sai = sai_engine.available()
        body = {"dataset_id": ds["id"], "preset": "smoke", "max_trials": 3, "sampler": "defaults",
                "models": ["cnn1d"], "architectures": ["cnn-1d-s", "ds-cnn-2d-s"],
                "custom_specs": [{"name": "tiny", "layers": TINY}], "targets": ["md6605"] if sai else []}
        j = c.post("/api/automl/studies", json=body)
        assert j.status_code == 200, j.text
        names = {a["name"] for a in j.json()["architectures"]}
        assert names == {"CNN-1D S", "tiny"} and j.json()["architectures_skipped"][0]["name"] == "DS-CNN 2D S"
        st = _wait(c, j.json()["id"])
        assert st["status"] == "succeeded", st.get("error")
        info = c.get(f"/api/automl/studies/{j.json()['id']}").json()
        assert set(info["candidate_names"].values()) == {"CNN-1D S", "tiny"}
        spec_rows = [x for x in info["leaderboard"] if x["candidate"] in info["candidate_names"]]
        assert spec_rows
        if sai:                                   # every configuration costed with SAI's plan on the board
            assert all((x.get("resources") or {}).get("md6605", {}).get("ram_bytes") for x in spec_rows)
        fz = c.post(f"/api/automl/studies/{j.json()['id']}/freeze", json={"trial": spec_rows[0]["trial"]})
        assert fz.status_code == 200, fz.text
        if not (sai and hil.available("qemu-virt-rv32")):
            return
        pr = c.post(f"/api/automl/studies/{j.json()['id']}/project", json={"targets": ["md6605"]})
        assert pr.status_code == 200, pr.text
        assert info["candidate_names"][spec_rows[0]["candidate"]] in pr.json()["project"]["name"]
        pj = _wait(c, pr.json()["job"]["id"])
        assert pj["status"] == "succeeded", pj.get("error")
        assert pj["result"]["selected"]["ram"] > 0 and (pj["result"].get("device") or {}).get("agreement") == 1.0
