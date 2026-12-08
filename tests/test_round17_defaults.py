# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Round 17, smarter defaults: integer MiniRocket (the benchmark's best deployable method) first in the defaults
stage of sequence studies; a many-channel streaming MiniRocket (the ring keeps only the channels the units read,
`max_channels` limits them) that fits the MD6605; the benchmark's search mode; a preview of a study before it
starts (board fit + accuracy priors)."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "automl"))
os.environ.setdefault("SAI_PLATFORM_DATA", tempfile.mkdtemp(prefix="saiplat-"))
os.environ.setdefault("SAI_PLATFORM_ADMIN_EMAIL", "admin@test.local")
os.environ.setdefault("SAI_PLATFORM_ADMIN_PASSWORD", "admin-pass-123")

pytest.importorskip("sklearn")

BENCH = {"features": 6720, "keep": 0.05, "arith": "int", "max_dilation": 8, "prune": "unit"}
RV_GCC = os.environ.get("SAI_MD6605_GCC") or "/opt/xpack/xpack-riscv-none-elf-gcc-13.2.0-2/bin/riscv-none-elf-gcc"


def _many(C=12, T=80, n=40, seed=0):
    """Many-channel windows whose class lives in a few channels."""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % 3
    X = rng.normal(0, 1, (n, C, T)).astype(np.float32)
    t = np.arange(T)
    X[y == 1, 2] += 2.0 * np.sin(t / 3.0)
    X[y == 2, 7 % C] += 2.0 * np.sign(np.sin(t / 5.0))
    return X, y


def _fe(p, X):
    from backend import features
    C, T = X.shape[1:]
    return {"type": "minirocket", "raw_length": T, "channels": C, "params": p, "input": "int16",
            "input_scale": features.choose_input_scale(X), "norm": {"mean": [0.0] * C, "std": [1.0] * C}}


# ---- part 2: channel remap, bit-exact ---------------------------------------------------------------------------------
@pytest.mark.parametrize("stride", [1, 2])
def test_remapped_stream_equals_batch_c_and_the_engine_reference(stride):
    """The units read 3 of 12 channels (max_channels): the streaming C keeps 3 ring rows, yet the features equal the
    batch C front end (sai_minirocket_q15) and the engine's integer reference exactly, padded units included."""
    from backend import features
    from sai_automl.adapters.rocket import RocketAdapter, _conv9
    X, y = _many()
    ad = RocketAdapter(True, 3, "minirocket")
    ad.fit((X, y), None, {**BENCH, "features": 1680, "keep": 0.1, "max_channels": 3, "stride": stride}, {"seed": 5})
    p = ad.state["minirocket"]
    assert p.get("stride", 1) == stride and p["max_channels"] == 3
    fe = _fe(p, X)
    src = features.ring_channels(fe)
    assert 1 <= len(src) <= 3 and len(src) < X.shape[1]
    assert any(u["pad"] for u in p["units"]) and any(not u["pad"] for u in p["units"])
    batch = features.apply(fe, X[:6])
    stream = features.stream_minirocket(fe, X[:6])                  # remapped ring (fewer rows than channels)
    assert np.array_equal(stream, batch)
    assert np.array_equal(features.stream_minirocket(fe, X[:6], remap=False), batch)   # every channel: the same
    xi = features.quantize_input(fe, X[:6]).astype(np.int64)
    qa, qb = features.q15_affine(fe, X.shape[1])
    nrm = np.clip((xi * qa[None, :, None].astype(np.int64) + qb[None, :, None]) >> 15, -32768, 32767)
    ref = [(_conv9(nrm[:, u["channels"]].sum(1), u["dilation"], u["pad"], u["taps"])[:, ::stride] > int(b_)).mean(1)
           for u in p["units"] for b_ in u["biases"]]
    fa = features.feature_affine(fe)
    ref = np.stack(ref, 1).astype(np.float32)
    if fa is not None:
        ref = ref * fa[0] + fa[1]
    assert np.array_equal(batch[:, 0, 0], ref.astype(np.float32))


def test_max_channels_picks_the_informative_channels():
    from sai_automl.adapters.rocket import best_channels
    X, y = _many(seed=1)
    ch = best_channels(X, y, 2, True, 840, 3, "int", "unit", 8, 1)
    assert set(ch) == {2, 7}


def test_remap_header_and_c_harness_under_sanitizers(tmp_path):
    """The generated header's channel remap (ring_src, ring_chans) driven by a C harness built with
    -fsanitize=address,undefined: no memory error, the same features as the Python binding."""
    cc = shutil.which("cc") or shutil.which("gcc")
    if not cc:
        pytest.skip("no host C compiler")
    from backend import features
    from sai_automl.adapters.rocket import RocketAdapter
    X, y = _many(C=10, T=64, seed=2)
    ad = RocketAdapter(True, 3, "minirocket")
    ad.fit((X, y), None, {**BENCH, "features": 840, "keep": 0.2, "max_channels": 4, "stride": 2}, {"seed": 1})
    p = {**ad.state["minirocket"], "standardize": {"mean": [0.25] * ad.state["minirocket"]["n_features"],
                                                   "scale": [0.5] * ad.state["minirocket"]["n_features"]}}
    fe = _fe(p, X)
    hdr = features.config_header(fe)
    src = features.ring_channels(fe)
    assert f"#define SAI_FRONTEND_RING_CHANNELS {len(src)}" in hdr
    assert "sai_frontend_ring_src[] = {" + ", ".join(map(str, src)) + "}" in hdr
    assert max(features.ring_chans(fe)) == len(src) - 1
    (tmp_path / "sai_frontend_config.h").write_text(hdr)
    xs = features.quantize_input(fe, X[:2])
    (tmp_path / "vec.h").write_text(f"#define NW 2\nstatic const int16_t raw[] = {{{', '.join(map(str, xs.ravel().tolist()))}}};\n")
    (tmp_path / "main.c").write_text(r"""
#include <stdio.h>
#include <stdlib.h>
#include "sai_frontend_config.h"
#include "vec.h"
int main(void) {
    /* heap buffers of the exact sizes: AddressSanitizer catches any access past them */
    int16_t *ring = malloc(sizeof(int16_t) * SAI_FRONTEND_RING_CHANNELS * SAI_FRONTEND_RING_LEN);
    uint16_t *counts = malloc(sizeof(uint16_t) * SAI_FRONTEND_FEATURES);
    float *out = malloc(sizeof(float) * SAI_FRONTEND_FEATURES);
    int16_t *smp = malloc(sizeof(int16_t) * SAI_FRONTEND_CHANNELS);
    sai_minirocket_stream_t s;
    if (sai_minirocket_stream_init_remap(&s, SAI_FRONTEND_CHANNELS, SAI_FRONTEND_RAW_LENGTH, SAI_FRONTEND_STRIDE,
            SAI_FRONTEND_UNITS, sai_frontend_units, sai_frontend_thresholds, sai_frontend_ring_chans, sai_frontend_qa,
            sai_frontend_qb, SAI_FRONTEND_FEAT_A, SAI_FRONTEND_FEAT_B, ring, SAI_FRONTEND_RING_LEN, counts,
            sai_frontend_ring_src, SAI_FRONTEND_RING_CHANNELS) != SAI_FEAT_OK) return 2;
    /* a ring too short, a ring row out of range and unit channels past the ring rows are refused */
    sai_minirocket_stream_t bad;
    if (sai_minirocket_stream_init_remap(&bad, SAI_FRONTEND_CHANNELS, SAI_FRONTEND_RAW_LENGTH, SAI_FRONTEND_STRIDE,
            SAI_FRONTEND_UNITS, sai_frontend_units, sai_frontend_thresholds, sai_frontend_ring_chans, sai_frontend_qa,
            sai_frontend_qb, 0, 0, ring, SAI_FRONTEND_RING_LEN - 1, counts, sai_frontend_ring_src,
            SAI_FRONTEND_RING_CHANNELS) == SAI_FEAT_OK) return 3;
    if (sai_minirocket_stream_init_remap(&bad, SAI_FRONTEND_CHANNELS, SAI_FRONTEND_RAW_LENGTH, SAI_FRONTEND_STRIDE,
            SAI_FRONTEND_UNITS, sai_frontend_units, sai_frontend_thresholds, sai_frontend_channels, sai_frontend_qa,
            sai_frontend_qb, 0, 0, ring, SAI_FRONTEND_RING_LEN, counts, sai_frontend_ring_src, 1) == SAI_FEAT_OK
            && SAI_FRONTEND_RING_CHANNELS > 1) return 4;
    static const uint8_t far_src[1] = {SAI_FRONTEND_CHANNELS};
    if (sai_minirocket_stream_init_remap(&bad, SAI_FRONTEND_CHANNELS, SAI_FRONTEND_RAW_LENGTH, SAI_FRONTEND_STRIDE,
            SAI_FRONTEND_UNITS, sai_frontend_units, sai_frontend_thresholds, sai_frontend_ring_chans, sai_frontend_qa,
            sai_frontend_qb, 0, 0, ring, SAI_FRONTEND_RING_LEN, counts, far_src, 1) == SAI_FEAT_OK) return 5;
    for (int w = 0; w < NW; w++) {
        for (int t = 0; t < SAI_FRONTEND_RAW_LENGTH; t++) {
            for (int c = 0; c < SAI_FRONTEND_CHANNELS; c++)
                smp[c] = raw[(w * SAI_FRONTEND_CHANNELS + c) * SAI_FRONTEND_RAW_LENGTH + t];
            int r = sai_minirocket_stream_push(&s, smp, out, 0, 0);
            if (r != (t == SAI_FRONTEND_RAW_LENGTH - 1)) return 6;
        }
        for (int k = 0; k < SAI_FRONTEND_FEATURES; k++) printf("%.9g\n", out[k]);
    }
    free(ring); free(counts); free(out); free(smp);
    return 0;
}
""")
    exe = tmp_path / "h"
    r = subprocess.run([cc, "-std=c11", "-O1", "-g", "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
                        "-ffp-contract=off", "-Wall", "-Werror", "-Wno-unused-function", "-Wno-unused-const-variable",
                        "-I", str(tmp_path), "-I", str(features.SRC), str(tmp_path / "main.c"),
                        str(features.SRC / "sai_features.c"), "-lm", "-o", str(exe)], capture_output=True, text=True)
    if r.returncode and ("asan" in r.stderr.lower() or "sanitizer" in r.stderr.lower()):
        pytest.skip("no sanitizer runtime: " + r.stderr[-200:])
    assert r.returncode == 0, r.stderr[-2000:]
    run = subprocess.run([str(exe)], capture_output=True, text=True, timeout=120,
                         env={**os.environ, "ASAN_OPTIONS": "detect_leaks=1"})
    assert run.returncode == 0, (run.returncode, run.stderr[-2000:])
    got = np.array([float(v) for v in run.stdout.split()], np.float32).reshape(2, -1)
    assert np.array_equal(got, features.apply(fe, X[:2])[:, 0, 0])


# ---- part 2: RAM estimate vs the C buffers, many-channel fit ---------------------------------------------------------
def test_ram_estimate_matches_the_c_struct_and_buffers(tmp_path):
    """features.resources counts the ring (ring channels x ring length int16), one uint16 count per feature and the
    stream state (sizeof(sai_minirocket_stream_t) on the 32-bit MCU + 8 B): checked against the generated header and
    the RV32 compiler's sizeof."""
    from backend import features
    from sai_automl.adapters.rocket import RocketAdapter
    X, y = _many(C=16, T=51, seed=3)
    ad = RocketAdapter(True, 3, "minirocket")
    ad.fit((X, y), None, {**BENCH, "max_channels": 4}, {"seed": 17})
    fe = _fe(ad.state["minirocket"], X)
    r = features.resources(fe, 16)
    hdr = features.config_header(fe)
    macro = {ln.split()[1]: int(ln.split()[2]) for ln in hdr.splitlines()
             if ln.startswith("#define SAI_FRONTEND_") and len(ln.split()) > 2 and ln.split()[2].isdigit()}
    assert r["raw_bytes"] == 2 * macro["SAI_FRONTEND_RING_CHANNELS"] * macro["SAI_FRONTEND_RING_LEN"]
    assert macro["SAI_FRONTEND_RING_CHANNELS"] <= 4 and macro["SAI_FRONTEND_FEATURES"] == 336
    assert r["work_bytes"] == 2 * macro["SAI_FRONTEND_FEATURES"] + features.MR_STREAM_STATE_BYTES
    assert r["ram_bytes"] == r["raw_bytes"] + r["work_bytes"] + 336
    if not Path(RV_GCC).exists():
        pytest.skip("no RISC-V cross compiler")
    (tmp_path / "sai_frontend_config.h").write_text(hdr)
    (tmp_path / "chk.c").write_text(f"""#include "sai_frontend_config.h"
static int16_t ring[SAI_FRONTEND_RING_CHANNELS * SAI_FRONTEND_RING_LEN];
static uint16_t counts[SAI_FRONTEND_FEATURES];
_Static_assert(sizeof(sai_minirocket_stream_t) + 8 == {features.MR_STREAM_STATE_BYTES}, "stream state");
_Static_assert(sizeof(ring) == {r['raw_bytes']}, "ring");
_Static_assert(sizeof(counts) + sizeof(sai_minirocket_stream_t) + 8 == {r['work_bytes']}, "work");
int f(void) {{ return ring[0] + counts[0]; }}
""")
    c = subprocess.run([RV_GCC, "-march=rv32imafc_zicsr", "-mabi=ilp32", "-std=c11", "-c", "-I", str(tmp_path), "-I",
                        str(features.SRC), str(tmp_path / "chk.c"), "-o", str(tmp_path / "chk.o")],
                       capture_output=True, text=True)
    assert c.returncode == 0, c.stderr


def test_many_channel_config_fits_the_md6605_by_the_estimate():
    """NATOPS-shaped data (24 channels x 51): the benchmark configuration's streaming front end needs more than the
    MD6605's 2 KB of application RAM (a ring for every channel); limited to 8 / 4 channels it fits, by the
    platform's estimate, the engine's estimate and on a trained model."""
    from backend import automl_bridge, features
    from sai_automl import frontend
    from sai_automl.adapters.rocket import RocketAdapter
    base = {"type": "minirocket", "raw_length": 51, "channels": 24, "n_features": 6720, "arith": "int",
            "max_dilation": 8, "keep_fraction": 0.05, "seed": 17, "input": "int16"}
    rep = lambda fe: automl_bridge.add_frontend({"ram_bytes": 0, "flash_bytes": 0}, fe, "md6605")  # noqa: E731
    assert rep(base).get("fits_board") is False and features.resources(base, 24)["ram_bytes"] > 2048
    assert frontend.cost(base)["ram_bytes"] > 2048
    for mc in (8, 4):
        fe = {**base, "max_channels": mc}
        r = features.resources(fe, 24)
        assert r["ram_bytes"] <= 2048 and r["raw_bytes"] <= 2 * mc * 49
        assert rep(fe).get("fits_board") is not False
        assert frontend.cost(fe)["ram_bytes"] == r["ram_bytes"]           # engine and platform agree
    X, y = _many(C=24, T=51, n=36, seed=4)
    ad = RocketAdapter(True, 3, "minirocket")
    ad.fit((X, y), None, {**BENCH, "max_channels": 4}, {"seed": 17})
    fe = _fe(ad.state["minirocket"], X)
    r = features.resources(fe, 24)
    assert len(features.ring_channels(fe)) <= 4 and r["ram_bytes"] <= 2048 and r["input_bytes"] == 336
    from sai_automl.adapters.rocket import STREAM_COST, stream_cost      # the per-sample cost follows the ring rows
    p = ad.state["minirocket"]
    assert stream_cost(p, 51, 24) - stream_cost(p, 51, 4) == pytest.approx(51 * 20 * STREAM_COST["sample_ch"])
    assert r["ops"] == int(stream_cost(p, 51, len(features.ring_channels(fe))))


def test_search_space_offers_max_channels_with_integer_kernels():
    from sai_automl import registry
    sp = registry.get("minirocket").space
    p = next(p for p in sp.params if p.name == "max_channels")
    assert p.choices == [0, 12, 8, 4, 2] and p.default == 0 and p.when == {"arith": ["int"]}
    assert "max_channels" not in sp.defaults({"family": "classification"})          # float default: inactive
    cfg = sp.defaults({"family": "classification"}, prefer=BENCH)
    assert cfg["max_channels"] == 0 and cfg["features"] == 6720 and cfg["prune"] == "unit"


# ---- part 1: defaults ordering ------------------------------------------------------------------------------------------
def _study(tmp_path, X, y, models, profiler=None, trials=2, name="r17"):
    from sai_automl import config as C
    from sai_automl.study import Study
    cfg = C.validate({"schema_version": 1, "study": name, "task": "sequence_classification", "data": {"handle": True},
                      "models": models, "search": {"max_trials": trials, "sampler": "defaults"},
                      "execution": {"backend": "inline"},
                      **({"deployment": {"profiler": profiler, "targets": ["md6605"]}} if profiler else {})})
    return Study.create(cfg, tmp_path / "runs", handle={"X": X, "y": y, "classes": ["a", "b", "c"]})


def test_defaults_stage_tries_integer_minirocket_with_the_benchmark_configuration_first(tmp_path):
    pytest.importorskip("torch")
    from sai_automl import registry
    from sai_automl.study import SEQUENCE_FIRST, InlineExecutor
    assert SEQUENCE_FIRST[0] == "minirocket" and all(SEQUENCE_FIRST[1][k] == v for k, v in BENCH.items())
    X, y = _many(C=3, T=64, n=48, seed=6)
    st = _study(tmp_path, X, y, ["cnn1d", "rocket", "minirocket"])
    run_c, _ = st._candidates()
    assert [c.id for c in run_c][:3] == ["cnn1d", "rocket", "minirocket"]          # registry / listed order
    assert [c.id for c in st.defaults_order(run_c)] == ["minirocket", "cnn1d", "rocket"]
    ctx = {"family": "classification"}
    mr = st.default_config(registry.get("minirocket"), ctx)
    assert {k: mr[k] for k in BENCH} == BENCH and mr["stride"] == 1 and mr["max_channels"] == 0
    assert st.default_config(registry.get("cnn1d"), ctx) == st.space(registry.get("cnn1d")).defaults(ctx)
    assert st.default_config(registry.get("rocket"), ctx) == registry.get("rocket").space.defaults(ctx)
    st.run(InlineExecutor())
    d = [t for t in st.store.trials() if t["stage"] == "defaults"]
    assert d[0]["candidate"] == "minirocket" and d[0]["config"]["arith"] == "int" and d[0]["status"] == "COMPLETED"
    assert d[1]["candidate"] == "cnn1d"
    st.cfg = {**st.cfg, "task": "anomaly_detection"}                  # other tasks keep the registry order
    assert [c.id for c in st.defaults_order(run_c)] == [c.id for c in run_c]
    assert st.default_config(registry.get("minirocket"), ctx) == registry.get("minirocket").space.defaults(ctx)


class _FrontEndOnly:
    """A profiler that reports whether the MiniRocket front end fits the MD6605 (the engine's estimate)."""
    name = "r17_fe"

    def evaluate(self, candidate_id, cfg, input_spec, targets):
        from sai_automl import frontend
        fe = input_spec.get("front_end")
        if not isinstance(fe, dict):
            return {t: {"status": "unknown"} for t in targets}
        r = frontend.cost(fe)
        return {t: {"ram_bytes": 0, "flash_bytes": 0, "frontend": r, "ram_total_bytes": r["ram_bytes"],
                    "fits_board": r["ram_bytes"] <= 2048} for t in targets}


def test_defaults_stage_limits_channels_when_the_benchmark_configuration_does_not_fit(tmp_path):
    from sai_automl import profiler
    from sai_automl.study import InlineExecutor
    profiler.register("r17_fe", _FrontEndOnly())
    X, y = _many(C=24, T=51, n=45, seed=7)
    st = _study(tmp_path, X, y, ["minirocket"], profiler="r17_fe", trials=1, name="r17fit")
    st.run(InlineExecutor())
    tr = [t for t in st.store.trials() if t["stage"] == "defaults"]
    assert tr[0]["status"] == "SKIPPED" and tr[0]["reason"].startswith("pre-screen")
    assert tr[0]["config"]["max_channels"] == 0
    ok = [t for t in tr if t["status"] == "COMPLETED"]
    # the largest ring that fits: max_dilation 4 (2,676 B) and max_channels 12 (2,268 B) do not, max_dilation 2 does
    assert [(t["config"]["max_channels"], t["config"]["max_dilation"]) for t in tr[1:3]] == [(0, 4), (12, 8)]
    assert ok and ok[0]["config"]["max_dilation"] == 2 and ok[0]["config"]["max_channels"] == 0
    assert ok[0]["config"]["features"] == 6720 and len(ok) == 1


def test_ring_fallbacks_shrink_the_ring_largest_first():
    from sai_automl import registry
    from sai_automl.study import ring_fallbacks
    sp = registry.get("minirocket").space
    cfg = sp.defaults({"family": "classification"}, prefer=BENCH)
    fb = ring_fallbacks(cfg, sp, 9, 144)                       # ArticularyWordRecognition's shape
    rings = [(min(9, c["max_channels"] or 9)) * (8 * min(17, c["max_dilation"] or 17) + 1) for c in fb]
    assert rings == sorted(rings, reverse=True) and rings[0] < 9 * 65 and len(set(rings)) == len(rings)
    assert [(c["max_channels"], c["max_dilation"]) for c in fb[:4]] == [(4, 0), (8, 8), (4, 16), (0, 4)]
    assert all(c["features"] == 6720 and c["keep"] == 0.05 for c in fb)
    assert ring_fallbacks({**cfg, "arith": "float"}, sp, 9, 144) == []
    assert ring_fallbacks(cfg, sp, 1, 9) == []                  # one channel, dilation 1: nothing smaller


# ---- part 3: benchmark search mode -----------------------------------------------------------------------------------
def test_benchmark_search_section_is_appended_and_replaced():
    sys.path.insert(0, str(ROOT / "tools"))
    import benchmark_suite as bs
    fixed = {"runs": [{"dataset": "NATOPS", "method": "minirocket", "seed": 17, "accuracy": 0.9}]}
    sr = {"generated": "2026-12-08", "trials": 8, "seeds": [17], "families": ["minirocket"], "sai": False,
          "runs": [{"dataset": "NATOPS", "family": "minirocket", "seed": 17, "accuracy": 0.85, "shape": [24, 51],
                    "classes": 6, "config": {"features": 6720, "keep": 0.05, "arith": "int", "max_dilation": 8,
                                             "max_channels": 8},
                    "frontend": {"ram_bytes": 1876, "ring_channels": 8, "fits_md6605": True}}]}
    md = bs._with_search("# Benchmark\n\nfixed section\n", sr, fixed)
    assert md.startswith("# Benchmark\n\nfixed section\n") and bs.SEARCH_HEAD in md
    assert "| NATOPS | 24 × 51, 6 | 0.900 | 0.850 |" in md and "max_channels 8 (1,876 B, 8)" in md
    md2 = bs._with_search(md, {**sr, "runs": [{**sr["runs"][0], "accuracy": 0.8}]}, fixed)
    assert md2.count(bs.SEARCH_HEAD) == 1 and "0.800" in md2 and "fixed section" in md2
    assert bs._with_search(md, None, fixed).count(bs.SEARCH_HEAD) == 0


# ---- part 4: preview -----------------------------------------------------------------------------------------------
def test_preview_priors_come_from_the_nearest_benchmark_datasets():
    from backend import automl_preview as ap
    bench = ap._benchmark()
    assert bench and len(bench["datasets"]) >= 20 and bench["datasets"]["NATOPS"]["n"] == 180
    p = ap.prior("minirocket", {"channels": 24, "length": 51, "classes": 6, "n": 180}, "sequence_classification", bench)
    assert p["datasets"][0] == "NATOPS" and len(p["datasets"]) == ap.NEAREST
    assert p["low"] <= p["median"] <= p["high"] and "prior" in p["note"]
    assert ap.prior("xgboost", {"channels": 1, "length": 100, "classes": 2}, "sequence_classification", bench) is None
    assert ap.prior("minirocket", {"channels": 1, "length": 100}, "sequence_regression", bench) is None


def test_preview_without_sai_many_channels_falls_back_and_fits():
    from backend import automl_preview as ap
    from backend import sai_engine
    if sai_engine.available():
        pytest.skip("checks the no-SAI path")
    X, y = _many(C=24, T=51, n=30, seed=8)
    pv = ap.preview({"X": X, "y": y, "classes": ["a", "b", "c"]}, "sequence_classification", ["md6605"],
                    {"max_ram_bytes": 4096}, ["cnn1d", "minirocket"])
    assert [f["candidate"] for f in pv["families"]] == ["minirocket", "cnn1d"] and not pv["sai"]
    mr = pv["families"][0]
    assert mr["first"] and mr["fallback_from"]["max_dilation"] == 8 and mr["config"]["max_dilation"] == 2
    b = mr["boards"]["md6605"]
    assert b["status"] == "frontend_only" and b["ram_total_bytes"] <= 2048 and b["prescreen"] == "unknown"
    assert pv["families"][1]["boards"]["md6605"]["status"] == "unknown"
    assert "NATOPS" in mr["prior"]["datasets"]


def test_preview_endpoint_without_sai():
    from fastapi.testclient import TestClient

    from backend import sai_engine
    from backend.app import app
    with TestClient(app) as c:
        r = c.post("/api/auth/login", json={"email": os.environ["SAI_PLATFORM_ADMIN_EMAIL"],
                                            "password": os.environ["SAI_PLATFORM_ADMIN_PASSWORD"]})
        c.headers["Authorization"] = f"Bearer {r.json()['token']}"
        ds = c.post("/api/datasets/demo", json={"template_id": "bearing-fault", "per_class": 10}).json()
        bad = c.post("/api/automl/preview", json={"dataset_id": ds["id"], "constraints": {"max_ram": 5}})
        assert bad.status_code == 400
        r = c.post("/api/automl/preview", json={"dataset_id": ds["id"], "targets": ["md6605"],
                                                "constraints": {"max_ram_bytes": 100000, "max_flash_bytes": None}})
        assert r.status_code == 200, r.text
        pv = r.json()
        fam = {f["candidate"]: f for f in pv["families"]}
        assert pv["families"][0]["candidate"] == "minirocket" and pv["families"][0]["first"]
        assert {k: fam["minirocket"]["config"][k] for k in BENCH} == BENCH
        assert "cnn1d" in fam and fam["cnn1d"]["order"] > 1
        p = fam["minirocket"]["prior"]
        assert p and 0 < p["low"] <= p["high"] <= 1 and len(p["datasets"]) == 5
        b = fam["minirocket"]["boards"]["md6605"]
        if not sai_engine.available():
            assert b["status"] == "frontend_only" and b["frontend"]["streaming"] and b["ram_total_bytes"] < 2048
            assert any("SAI" in n for n in pv["notes"])
            assert fam["cnn1d"]["boards"]["md6605"]["status"] == "unknown"
        assert c.post("/api/automl/preview", json={"dataset_id": "nope"}).status_code in (400, 404)
