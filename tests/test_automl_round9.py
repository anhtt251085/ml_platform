# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""int16 front-end inputs (streaming spectrogram, int8 model input written by the front end), front-end cost inside
the search's constraints, deployable MiniRocket, and on-device forecasting (online ETS / Theta with a C runtime)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "automl"))
sys.path.insert(0, str(ROOT / "tests"))
os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))
os.environ.setdefault("SAI_PLATFORM_ADMIN_EMAIL", "admin@test.local")
os.environ.setdefault("SAI_PLATFORM_ADMIN_PASSWORD", "admin-pass-123")

from sai_automl import AutoML, bench  # noqa: E402

pytest.importorskip("sklearn")


def _signal(n=6, C=3, T=256, seed=0):
    rng = np.random.default_rng(seed)
    return (rng.normal(0, 3, (n, C, T)) + 5 * np.sin(np.arange(T) / 5)).astype(np.float32)


# ---- int16 inputs ------------------------------------------------------------------------------------------------
def test_streaming_int16_spectrogram_is_bit_identical_to_the_batch_front_end():
    from backend import features
    X = _signal()
    fe = {"type": "logband_stft", "raw_length": 256, "n_fft": 32, "bands": 8, "channels": 3, "input": "int16",
          "input_scale": features.choose_input_scale(X)}
    batch = features.apply(fe, X)                               # what training sees (int16-rounded signal)
    assert np.array_equal(features.stream_logband(fe, X), batch)
    q8 = [(0.7 + c, -3.0 + c) for c in range(3)]               # per-channel quantizer of the model input
    got = features.stream_logband(fe, X, q8)
    ref = np.stack([batch[:, c] * np.float32(q8[c][0]) + np.float32(q8[c][1]) for c in range(3)], 1)
    ref = np.clip(ref, -128, 127)
    ref = np.where(ref >= 0, np.trunc(ref + np.float32(.5)), np.trunc(ref - np.float32(.5))).astype(np.int8)
    assert np.array_equal(got, ref)                             # = sai_app_quantize_f, no float feature buffer


def test_int16_streaming_spectrogram_fits_the_md6605():
    from backend import automl_bridge, features
    fe = {"type": "logband_stft", "raw_length": 256, "n_fft": 32, "bands": 8, "channels": 3}
    f32 = features.resources(fe, 3)
    i16 = features.resources({**fe, "input": "int16", "input_scale": 0.01}, 3)
    assert i16["streaming"] and i16["raw_bytes"] == 2 * 3 * 32 and i16["feature_bytes"] == 0
    assert i16["ram_bytes"] < f32["ram_bytes"] / 4
    bad = automl_bridge.add_frontend({"ram_bytes": 1684, "flash_bytes": 9000, "latency_ms": 1.0, "fits_board": True},
                                     fe, "md6605")
    ok = automl_bridge.add_frontend({"ram_bytes": 1684, "flash_bytes": 9000, "latency_ms": 1.0, "fits_board": True},
                                    {**fe, "input": "int16", "input_scale": 0.01}, "md6605")
    assert bad["fits_board"] is False and ok["fits_board"] is True
    assert ok["flash_total_bytes"] == 9000 + ok["frontend"]["flash_bytes"]


def test_int16_input_in_the_engine_quantizes_training_windows_and_is_searchable(tmp_path):
    from sai_automl import preprocess
    h = bench.synthetic("sequence_classification", 0, 120)
    aml = AutoML("sequence_classification", study="i16", root=str(tmp_path), models=["minirocket"],
                 search={"max_trials": 1, "sampler": "defaults", "front_end": {"input_format": ["int16", "float32"]}},
                 execution={"backend": "inline"}, quantization={"mode": "none"}, protocol={"seeds": [1]})
    aml.fit(h["X"], h["y"], classes=h["classes"], groups=h["groups"])
    st = aml.study
    assert "input_format" in [p.name for p in st.space(__import__("sai_automl").registry.get("minirocket")).params]
    from sai_automl.trial import load_subset
    ds = load_subset(st.dir / "data" / "dev.npz")
    s = preprocess.input_scale(st.cfg, ds)
    ex = preprocess.build(ds, np.arange(10), st.cfg, {"input_format": "int16"})
    assert np.allclose(ex.X / s, np.round(ex.X / s), atol=1e-3)             # on the int16 grid
    man = st.freeze()
    assert man["refit"]["front_end"]["input_format"] == "int16" and man["refit"]["front_end"]["input_scale"] == s


# ---- front-end cost in the search ----------------------------------------------------------------------------------
def test_front_end_ram_is_part_of_the_resource_constraint(tmp_path):
    from sai_automl import frontend, profiler

    class Fixed:                                   # a profiler that knows the model only (no front end)
        name = "fixed"

        def evaluate(self, cid, cfg, spec, targets):
            return {t: {"ram_bytes": 1000, "flash_bytes": 5000, "latency_ms": 1.0} for t in targets or ["dev"]}
    profiler.register("fixed", Fixed())
    fe = {"type": "logband_stft", "raw_length": 256, "n_fft": 32, "bands": 8, "channels": 3}
    assert frontend.cost({**fe, "input": "int16"})["ram_bytes"] < frontend.cost(fe)["ram_bytes"]
    h = bench.synthetic("sequence_classification", 0, 120)
    aml = AutoML("sequence_classification", study="fc", root=str(tmp_path), models=["minirocket"],
                 search={"max_trials": 1, "sampler": "defaults", "front_end": {"input_format": ["float32", "int16"]}},
                 deployment={"profiler": "fixed", "targets": ["dev"]}, constraints={"max_ram_bytes": 4000},
                 execution={"backend": "inline"}, quantization={"mode": "none"}, protocol={"seeds": [1]})
    aml.fit(h["X"], h["y"], classes=h["classes"], groups=h["groups"])
    st = aml.study
    r32 = st.resources("minirocket", {"features": 168, "input_format": "float32"})["dev"]
    r16 = st.resources("minirocket", {"features": 168, "input_format": "int16"})["dev"]
    assert r32["frontend"]["input"] == "float32" and r16["frontend"]["input"] == "int16"
    assert r32["ram_total_bytes"] == 1000 + r32["frontend"]["ram_bytes"]
    assert r16["frontend"]["raw_bytes"] * 2 == r32["frontend"]["raw_bytes"]
    assert r16["ram_total_bytes"] < r32["ram_total_bytes"]
    st.cfg["constraints"] = {"max_ram_bytes": (r16["ram_total_bytes"] + r32["ram_total_bytes"]) // 2}
    ok32, why32, _ = st.feasibility({"dev": r32})                  # the model alone (1,000 B) would pass
    ok16, _, _ = st.feasibility({"dev": r16})
    assert not ok32 and "max_ram_bytes" in why32[0] and ok16
    assert st._violation({"dev": r32}) > 0 and st._violation({"dev": r16}) == 1e-6


def test_a_configuration_the_deployment_path_refuses_cannot_be_selected(tmp_path):
    from sai_automl import profiler

    class Picky:                                   # takes at most 840 MiniRocket features (like a compiler limit)
        name = "picky"

        def evaluate(self, cid, cfg, spec, targets):
            if int(cfg.get("features", 840)) > 840:
                return {t: {"status": "unsupported", "reason": "too many inputs"} for t in targets}
            return {t: {"ram_bytes": 100, "flash_bytes": 1000, "fits_board": True} for t in targets}
    profiler.register("picky", Picky())
    h = bench.synthetic("sequence_classification", 0, 120)
    aml = AutoML("sequence_classification", study="pk", root=str(tmp_path), models=["minirocket"],
                 search={"max_trials": 1, "sampler": "defaults"},
                 deployment={"profiler": "picky", "targets": ["dev"], "deployable_only": True},
                 execution={"backend": "inline"}, quantization={"mode": "none"}, protocol={"seeds": [1]})
    aml.fit(h["X"], h["y"], classes=h["classes"], groups=h["groups"])
    st = aml.study
    ok, why, _ = st.feasibility(st.resources("minirocket", {"features": 6720}))
    assert not ok and "too many inputs" in why[0]
    assert st.feasibility(st.resources("minirocket", {"features": 840}))[0]
    st.cfg["deployment"]["deployable_only"] = False      # research studies keep reporting it
    assert st.feasibility(st.resources("minirocket", {"features": 6720}))[0]


# ---- MiniRocket ----------------------------------------------------------------------------------------------------
def test_c_minirocket_matches_the_engine_bit_for_bit():
    from backend import features
    from sai_automl.adapters.rocket import minirocket_fit, minirocket_transform
    X = _signal()
    mu, sd = X.mean((0, 2)), X.std((0, 2))
    a, b = (1 / sd).astype(np.float32), (-mu / sd).astype(np.float32)
    Xn = (X * a[None, :, None] + b[None, :, None]).astype(np.float32)     # the normalisation, in float32 like the C
    p = minirocket_fit(Xn, 840, 3)
    fe = {"type": "minirocket", "raw_length": 256, "channels": 3, "params": p,
          "norm": {"mean": mu.tolist(), "std": sd.tolist()}}
    c = features.apply(fe, X)
    assert c.shape == (6, 1, 1, 840)
    assert np.array_equal(c[:, 0, 0], minirocket_transform(Xn, p))
    fe16 = {**fe, "input": "int16", "input_scale": features.choose_input_scale(X)}
    c16 = features.apply(fe16, X)
    assert np.abs(c16 - c).mean() < 0.01                               # int16 rounding moves a few PPVs only
    q = features._apply_kernels(features.lib(), fe16, X, *features.input_affine(fe16, 3), q8=(50.0, -100.0))
    ref = np.clip(c16 * np.float32(50.0) + np.float32(-100.0), -128, 127)
    ref = np.where(ref >= 0, np.trunc(ref + np.float32(.5)), np.trunc(ref - np.float32(.5))).astype(np.int8)
    assert np.array_equal(q, ref)
    h = features.config_header(fe16)
    assert "sai_frontend_units[]" in h and "SAI_FRONTEND_INPUT_INT16 1" in h and "SAI_FRONTEND_FEATURES 840" in h
    # the head's per-feature scaler runs in the front end, before the int8 model input
    F = minirocket_transform(Xn, p)
    mu_f, sd_f = F.mean(0), F.std(0)
    std = {**fe, "params": {**p, "standardize": {"mean": mu_f.tolist(), "scale": sd_f.tolist()}}}
    fa, fb = features.feature_affine(std)
    assert np.array_equal(features.apply(std, X)[:, 0, 0], F * fa + fb)
    assert "sai_frontend_feat_a[]" in features.config_header(std)


def test_minirocket_in_the_engine_and_its_dense_head_spec(tmp_path):
    from backend import automl_bridge
    h = bench.synthetic("sequence_classification", 0, 200)
    aml = AutoML("sequence_classification", study="mr", root=str(tmp_path), models=["minirocket"],
                 search={"max_trials": 1, "sampler": "defaults"}, execution={"backend": "inline"},
                 quantization={"mode": "none"}, protocol={"seeds": [1]})
    aml.fit(h["X"], h["y"], classes=h["classes"], groups=h["groups"])
    assert aml.leaderboard()[0]["primary"] > 0.8
    aml.study.freeze()
    import json
    fj = json.loads((aml.study.dir / "final" / "model" / "frontend.json").read_text())
    assert len(fj["standardize"]["scale"]) == fj["n_features"]
    spec = automl_bridge.to_spec("minirocket", {"features": 840}, {"kind": "sequence_windows", "n_out": 3})
    assert spec["input"]["width"] == 840 and spec["layers"] == []


def _stub_headers(d: Path, n_in: int, channels: int):
    """Our own stand-in for the generated model header (types and macros the example uses), for a compile check."""
    (d / "model").mkdir(parents=True, exist_ok=True)
    (d / "model" / "sai_model.h").write_text(f"""#include <stddef.h>
#include <stdint.h>
#define SAI_OK 0
#define SAI_MODEL_WORKSPACE_BYTES 64
#define SAI_MODEL_WORKSPACE_ALIGNMENT 16
#define SAI_MODEL_INPUT0_BYTES {n_in}
#define SAI_MODEL_OUTPUT0_BYTES 4
#define SAI_MODEL_INPUT0_DTYPE 0
#define SAI_MODEL_OUTPUT0_DTYPE 0
typedef struct {{ int x; }} sai_model_t;
typedef struct {{ void *p; size_t n; int f; }} sai_run_context_t;
typedef struct {{ const void *d; size_t n; const int64_t *s; size_t r; int t; }} sai_tensor_view_t;
typedef struct {{ void *d; size_t n; const int64_t *s; size_t r; int t; }} sai_tensor_buffer_t;
int sai_model_init(sai_model_t *m, const sai_run_context_t *c);
const int64_t *sai_model_input_shape(int i, size_t *n);
const int64_t *sai_model_output_shape(int i, size_t *n);
int sai_model_invoke(sai_model_t *m, const sai_tensor_view_t *in, int ni, sai_tensor_buffer_t *out, int no);
""")


@pytest.mark.parametrize("kind", ["logband_stft", "minirocket", "rocket"])
@pytest.mark.parametrize("inp", ["int16", "float32"])
def test_generated_firmware_compiles(tmp_path, kind, inp):
    if not shutil.which("cc"):
        pytest.skip("no host C compiler")
    from backend import features, pipeline
    from sai_automl.adapters.rocket import minirocket_fit
    X = _signal(4)
    fe = {"type": kind, "raw_length": 256, "channels": 3}
    if kind == "logband_stft":
        fe.update(n_fft=32, bands=8)
    elif kind == "rocket":
        fe.update(kernels=20, seed=1, norm={"mean": [0, 0, 0], "std": [1, 2, 3]})
    else:
        p = minirocket_fit(X, 168, 1)
        p["standardize"] = {"mean": [0.5] * 168, "scale": [0.1] * 168}
        fe.update(params=p, norm={"mean": [0, 0, 0], "std": [1, 2, 3]})
    if inp == "int16":
        fe.update(input="int16", input_scale=0.001)
    C = features.output_shape(fe, 3)[0]
    n_in = int(np.prod(features.output_shape(fe, 3)))
    pre = {"mean": [0.0] * C, "std": [1.0] * C, "input": {"scale": 0.1, "zero_point": 0},
           "output": {"scale": 0.1, "zero_point": 0}, "labels": ["a", "b"], "task": "classification", "frontend": fe}
    tpl = {"name": "t", "labels": ["a", "b"]}
    d = tmp_path
    _stub_headers(d, n_in, C)
    (d / "sai_app.h").write_text(pipeline._app_header(pre, tpl))
    (d / "frontend").mkdir()
    (d / "frontend" / "sai_frontend_config.h").write_text(features.config_header(fe))
    for f in ("sai_features.h", "sai_features.c"):
        shutil.copy(features.SRC / f, d / "frontend" / f)
    src = pipeline._example_main(pre, tpl)
    assert ("sai_push" in src) == (inp == "int16" and kind == "logband_stft")
    assert ("feat[" in src) == (inp == "float32")                         # int16: no float feature buffer
    (d / "main.c").write_text(src)
    p = subprocess.run(["cc", "-std=c11", "-Wall", "-Werror", "-Wno-unused-function", "-I", str(d),
                        "-I", str(d / "frontend"), "-c", str(d / "main.c"), "-o", str(d / "main.o")],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr


def test_minirocket_selection_becomes_an_int16_project():
    from fastapi.testclient import TestClient

    from backend.app import app
    with TestClient(app) as c:
        r = c.post("/api/auth/login", json={"email": os.environ["SAI_PLATFORM_ADMIN_EMAIL"],
                                            "password": os.environ["SAI_PLATFORM_ADMIN_PASSWORD"]})
        c.headers["Authorization"] = f"Bearer {r.json()['token']}"
        ds = c.post("/api/datasets/demo", json={"template_id": "bearing-fault", "per_class": 30}).json()
        j = c.post("/api/automl/studies", json={"dataset_id": ds["id"], "preset": "smoke", "max_trials": 1,
                                                "models": ["minirocket"], "quantization": "none",
                                                "deployable_only": False}).json()
        for _ in range(600):
            st = c.get(f"/api/jobs/{j['id']}").json()
            if st["status"] in ("succeeded", "failed"):
                break
            time.sleep(1)
        assert st["status"] == "succeeded", st.get("error")
        man = c.post(f"/api/automl/studies/{j['id']}/freeze", json={}).json()
        assert man["candidate"] == "minirocket"
        pr = c.post(f"/api/automl/studies/{j['id']}/project", json={"targets": ["cortex-m7"]})
        assert pr.status_code == 200, pr.text
        d2 = c.get(f"/api/datasets/{pr.json()['job']['params']['dataset_id']}").json()
        fe = d2["frontend"]
        assert fe["type"] == "minirocket" and fe["input"] == "int16" and fe["input_scale"] > 0
        assert fe["norm"]["std"] and d2["shape"] == [1, 1, fe["params"]["n_features"]]
        assert len(fe["params"]["standardize"]["scale"]) == fe["params"]["n_features"]
        # the project trains the dense head, not the template's architecture ([] = output layer only)
        pj = pr.json()["job"]["id"]
        for _ in range(300):
            j2 = c.get(f"/api/jobs/{pj}").json()
            text = "\n".join(r["line"] for r in j2["logs"])
            if "params," in text or j2["status"] in ("succeeded", "failed"):
                break
            time.sleep(1)
        assert "dense head only" in text, text[-2000:]
        n_feat, n_cls = fe["params"]["n_features"], len(d2["labels"])
        assert f"size small: {n_feat * n_cls + n_cls:,} params" in text


# ---- on-device forecasting -----------------------------------------------------------------------------------------
def test_online_forecasters_compete_and_export_verified_c(tmp_path):
    pytest.importorskip("scipy")
    from test_automl_round8 import _seasonal
    aml = AutoML("forecasting", study="fc", root=str(tmp_path), models=["seasonal_naive", "ets_online", "theta_online"],
                 forecast={"horizon": 12, "season": 12, "context": 24},
                 search={"max_trials": 3, "sampler": "defaults"}, execution={"backend": "inline"},
                 quantization={"mode": "none"})
    aml.fit(data=_seasonal(), target="y", entity="s", time="t")
    res = {t["candidate"]: t["result"]["primary"] for t in aml.study.store.trials() if t["stage"] == "defaults"}
    assert res["ets_online"] < 0.5 * res["seasonal_naive"]                  # MASE: far better than seasonal naive
    man = aml.study.freeze()
    assert man["candidate"] == "ets_online" and man["deploy"]["c"] == "sai_forecast"
    out = aml.study.export("c")
    d = Path(out["path"])
    assert {"sai_forecast.c", "sai_forecast.h", "sai_forecast_model.h", "example_main.c", "test_main.c",
            "test_vectors.h", "MANIFEST.json"} <= {p.name for p in d.iterdir()}
    assert out["ram_bytes_per_series"] == 72 + 4 * 12          # state struct grew: double Welford sums, phase
    assert "sai_forecast_half_width" in (d / "sai_forecast_model.h").read_text()
    if shutil.which("cc"):
        assert out["host_check"]["verified"], out["host_check"]


def test_forecast_runtime_builds_for_mcus():
    from sai_automl import cexport
    for cc, flags in (("arm-none-eabi-gcc", ["-mcpu=cortex-m4", "-mthumb", "-mfloat-abi=hard", "-mfpu=fpv4-sp-d16"]),
                      (os.environ.get("SAI_MD6605_GCC") or "riscv-none-elf-gcc", ["-march=rv32imfc", "-mabi=ilp32f"])):
        if not shutil.which(cc):
            continue
        with tempfile.TemporaryDirectory() as t:
            p = subprocess.run([cc, "-Os", "-std=c11", "-Wall", "-Werror", *flags, "-c",
                                str(cexport.RUNTIME / "sai_forecast.c"), "-o", str(Path(t) / "f.o")],
                               capture_output=True, text=True)
            assert p.returncode == 0, p.stderr
