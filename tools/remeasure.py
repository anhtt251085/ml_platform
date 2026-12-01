# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Re-measure the platform's published live results on today's code, end to end, and write them as a table.

    SAI_REPO=... SAI_MD6605_GCC=... python tools/remeasure.py --out docs/REMEASURE.md [--only spectrogram_int16]

`--only` re-measures some scenarios and keeps the other rows of the previous run (`--no-merge` drops them). The
platform runs on a scratch data directory with SQLite even when SAI_PLATFORM_DATA / SAI_PLATFORM_DB_URL are exported
(`--use-platform-data` to use them).

Each scenario is pinned (fixed configuration, fixed seed, the same demo data), so the numbers are reproducible:
AutoML study (one pinned trial) -> freeze -> SAI project (train, compile, bit-exact evaluation, package) ->
firmware on the emulated MCU over the whole test split -> a front-end board run (front end and model timed apart).
Needs the SAI compiler, the MCU toolchains and QEMU; runs in-process (no server)."""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import _toolenv  # noqa: E402

_toolenv.isolate("remeasure-")              # scratch data + SQLite unless --use-platform-data
os.environ.setdefault("SAI_PLATFORM_ADMIN_EMAIL", "admin@remeasure.local")
os.environ.setdefault("SAI_PLATFORM_ADMIN_PASSWORD", "remeasure-pass-123")

BEARING = {"template_id": "bearing-fault", "per_class": 60}
SCENARIOS = {
    # round 7 claim: the spectrogram model did not fit the MD6605 with float input
    "spectrogram_float": {"title": "Spectrogram CNN, float input (round 7)", "target": "md6605", "input": "float32",
                          "study": {"models": ["cnn2d"], "front_end": {"stft_nfft": [32], "stft_bands": [8]},
                                    "pin": {"cnn2d": {"width": 16, "layers": 2}}}},
    # round 9 claim: int16 streaming spectrogram fits, exact accuracy 0.975
    "spectrogram_int16": {"title": "Spectrogram CNN, int16 streaming (round 9)", "target": "md6605", "input": "int16",
                          "study": {"models": ["cnn2d"], "front_end": {"stft_nfft": [32], "stft_bands": [8],
                                                                       "input_format": ["int16"]},
                                    "pin": {"cnn2d": {"width": 16, "layers": 2}}}},
    # round 8 claim (macro-F1 1.0, later found to be the template CNN): ROCKET with its dense head
    "rocket": {"title": "ROCKET 500 kernels, dense head (round 8, corrected)", "target": "cortex-m7", "input": "int16",
               "study": {"models": ["rocket"], "quantization": "none", "pin": {"rocket": {"kernels": 500, "keep": 1.0}}}},
    # round 9 claim: MiniRocket 6,720 features, exact accuracy 0.95, 111 KB flash
    "minirocket_full": {"title": "MiniRocket 6,720 features (round 9)", "target": "cortex-m7", "input": "int16",
                        "study": {"models": ["minirocket"], "quantization": "none",
                                  "pin": {"minirocket": {"features": 6720, "keep": 1.0, "arith": "float",
                                                         "mix": "unit"}}}},
    # round 10 claim: pruned to 672 features, accuracy 1.0, 17.9 KB flash
    "minirocket_pruned": {"title": "MiniRocket pruned to 672 (round 10)", "target": "cortex-m7", "input": "int16",
                          "study": {"models": ["minirocket"], "quantization": "none",
                                    "pin": {"minirocket": {"features": 6720, "keep": 0.1, "prune": "feature",
                                                           "arith": "float", "mix": "unit"}}}},
    # rounds 11-12: integer, unit-pruned, channels per dilation (shared sums). Its front end needs ~7 KB of RAM,
    # more than the MD6605's 2 KB of application RAM: measured on the Cortex-M7
    "minirocket_int_shared": {"title": "MiniRocket 672, integer, shared sums (round 12)", "target": "cortex-m7",
                              "input": "int16",
                              "study": {"models": ["minirocket"], "quantization": "none",
                                        "pin": {"minirocket": {"features": 6720, "keep": 0.1, "prune": "unit",
                                                               "arith": "int", "mix": "dilation"}}}},
    # round 13: streaming integer MiniRocket on the MD6605 (2 KB of application RAM): receptive field capped
    "minirocket_md6605": {"title": "MiniRocket 336, integer, streaming, max dilation 8 (round 13)", "target": "md6605",
                          "input": "int16",
                          "study": {"models": ["minirocket"], "quantization": "none",
                                    "front_end": {"input_format": ["int16"]},
                                    "pin": {"minirocket": {"features": 6720, "keep": 0.05, "prune": "unit",
                                                           "arith": "int", "mix": "unit", "max_dilation": 8}}}},
    "minirocket_md6605_cost": {"title": "MiniRocket 336, streaming, cost-aware pruning (round 14)", "target": "md6605",
                               "input": "int16",
                               "study": {"models": ["minirocket"], "quantization": "none",
                                         "front_end": {"input_format": ["int16"]},
                                         "pin": {"minirocket": {"features": 6720, "keep": 0.05, "prune": "cost",
                                                                "arith": "int", "mix": "unit", "max_dilation": 8,
                                                                "stride": 1}}}},
    "minirocket_md6605_stride2": {"title": "MiniRocket 336, streaming, stride 2 (round 14)", "target": "md6605",
                                  "input": "int16",
                                  "study": {"models": ["minirocket"], "quantization": "none",
                                            "front_end": {"input_format": ["int16"]},
                                            "pin": {"minirocket": {"features": 6720, "keep": 0.05, "prune": "unit",
                                                                   "arith": "int", "mix": "unit", "max_dilation": 8,
                                                                   "stride": 2}}}},
}


def _wait(c, jid, limit=7200):
    for _ in range(limit):
        st = c.get(f"/api/jobs/{jid}").json()
        if st["status"] in ("succeeded", "failed", "cancelled"):
            return st
        time.sleep(1)
    raise TimeoutError(jid)


def run(name: str, sc: dict, c) -> dict:
    t0 = time.time()
    ds = c.post("/api/datasets/demo", json=BEARING).json()
    body = {"dataset_id": ds["id"], "preset": "smoke", "max_trials": 1, "sampler": "defaults", "seeds": [17],
            "targets": [sc["target"]], "deployable_only": False, **sc["study"]}
    j = c.post("/api/automl/studies", json=body)
    if j.status_code != 200:
        return {"error": f"study: {j.text[:300]}"}
    st = _wait(c, j.json()["id"])
    if st["status"] != "succeeded":
        return {"error": f"study {st['status']}: {st.get('error')}"}
    jid = j.json()["id"]
    fz = c.post(f"/api/automl/studies/{jid}/freeze", json={})
    if fz.status_code != 200:                 # e.g. nothing fits the board: that is the result
        info = c.get(f"/api/automl/studies/{jid}").json()
        lb = (info.get("leaderboard") or [{}])[0]
        reasons = [t["reason"] for t in info.get("trials") or [] if t.get("reason")]
        return {"not_frozen": fz.json().get("detail"), "violations": lb.get("violations") or reasons[:2],
                "resources": (lb.get("resources") or {}).get(sc["target"])}
    man = fz.json()
    pr = c.post(f"/api/automl/studies/{jid}/project", json={"targets": [sc["target"]], "input": sc["input"]})
    if pr.status_code != 200:
        return {"error": f"project: {pr.text[:300]}"}
    pj = _wait(c, pr.json()["job"]["id"])
    if pj["status"] != "succeeded":
        return {"error": f"project {pj['status']}: {pj.get('error')}"}
    rep = pj["result"]
    out = {"scenario": name, "title": sc["title"], "target": sc["target"], "config": man.get("config"),
           "engine_dev_primary": man.get("dev_primary"), "exact": rep["exact"], "device": rep.get("device"),
           "frontend": rep.get("frontend_resources"), "deployable": rep.get("deployable"),
           "evaluation_reason": rep.get("evaluation_reason"),
           "model": {k: rep["selected"].get(k) for k in ("ram", "flash")}, "job": pj["id"]}
    br = c.post("/api/boards/runs", json={"job_id": pj["id"], "target": sc["target"]})
    if br.status_code == 200:
        rid = br.json()["id"]
        for _ in range(1800):
            rr = next((x for x in c.get(f"/api/boards/runs?job_id={pj['id']}").json() if x["id"] == rid), None)
            if rr and rr["status"] in ("succeeded", "failed"):
                break
            time.sleep(1)
        res = (rr or {}).get("result") or {}
        out["board_run"] = {k: res.get(k) for k in ("outputs_match", "frontend_cycles", "cycles", "frontend_ratio",
                                                     "frontend_latency_ms_estimate", "frontend_ms_lower_bound",
                                                     "board", "error")}
    out["seconds"] = round(time.time() - t0)
    return out


def table(rows: list) -> str:
    def f(v, d=3):
        return "-" if v is None else (f"{v:.{d}f}" if isinstance(v, float) else str(v))
    lines = ["| Scenario | Target | Exact (host) | On device (QEMU, test split) | Front end RAM / flash | "
             "Front end on the board run |", "|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("error"):
            lines.append(f"| {r['title']} | {r['target']} | error: {r['error'][:120]} | | | |")
            continue
        if r.get("not_frozen"):
            fr = (r.get("resources") or {}).get("frontend") or {}
            why = "; ".join(r.get("violations") or []) or r["not_frozen"]
            fes = (f"{fr.get('ram_bytes', 0):,} B / {fr.get('flash_bytes', 0):,} B "
                   f"{'(' + '; '.join(fr['violations']) + ')' if fr.get('violations') else ''}") if fr else "-"
            lines.append(f"| {r['title']} | {r['target']} | no model selected: {why[:160]} | - | {fes} | - |")
            continue
        dv = r.get("device") or {}
        dev = (f"{dv['metric']['headline']} {f(dv['metric']['value'])}, {dv['n']} windows, "
               f"{100 * dv['agreement']:.1f} % identical to SAI's bit-exact outputs" if dv.get("status") == "ok"
               else f"{dv.get('status')}: {dv.get('reason', '')[:80]}")
        fe = r.get("frontend") or {}
        fer = (f"{fe.get('ram_bytes', 0):,} B / {fe.get('flash_bytes', 0):,} B"
               + (" (does not fit: " + "; ".join(fe["violations"]) + ")" if fe.get("violations") else "")) if fe else "-"
        b = r.get("board_run") or {}
        brs = "-"
        if b.get("frontend_cycles"):
            ratio = b["frontend_ratio"]
            brs = ((f"{ratio:.0f}x the model's count" if ratio >= 2 else f"{100 * ratio:.0f} % of the model's count")
                   + f" on {b['board']}"
                   + (f"; >= {b['frontend_ms_lower_bound']} ms (instructions / clock)"
                      if b.get("frontend_ms_lower_bound") is not None else "")
                   + ("; outputs match" if b.get("outputs_match") else "; OUTPUTS DIFFER"))
        lines.append(f"| {r['title']} | {r['target']} | {r['exact']['headline']} {f(r['exact']['value'])} | {dev} | "
                     f"{fer} | {brs} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", default=str(ROOT / "docs" / "REMEASURE.md"))
    ap.add_argument("--only", nargs="*", choices=list(SCENARIOS))
    ap.add_argument("--merge", action="store_true", help=argparse.SUPPRESS)        # the default now; kept for scripts
    ap.add_argument("--no-merge", action="store_true",
                    help="with --only: write only these scenarios (default: keep the other rows of the previous run)")
    ap.add_argument(_toolenv.USE_PLATFORM_DATA, action="store_true", help=_toolenv.HELP)
    a = ap.parse_args()
    from fastapi.testclient import TestClient

    from backend import sai_engine
    from backend.app import app
    if not sai_engine.available():
        sys.exit("the SAI compiler is not available (set SAI_REPO)")
    rows = []
    with TestClient(app) as c:
        r = c.post("/api/auth/login", json={"email": os.environ["SAI_PLATFORM_ADMIN_EMAIL"],
                                            "password": os.environ["SAI_PLATFORM_ADMIN_PASSWORD"]})
        c.headers["Authorization"] = f"Bearer {r.json()['token']}"
        for name in a.only or list(SCENARIOS):
            print(f"== {name}", flush=True)
            try:
                row = run(name, SCENARIOS[name], c)
            except Exception as e:                 # noqa: BLE001 - one scenario's failure is a row, not the end
                row = {"error": f"{type(e).__name__}: {e}"}
            row = {"scenario": name, "title": SCENARIOS[name]["title"], "target": SCENARIOS[name]["target"], **row}
            print(json.dumps(row, default=str)[:600], flush=True)
            rows.append(row)
    if not a.no_merge and Path(a.out).with_suffix(".json").exists():
        old = {r["scenario"]: r for r in json.loads(Path(a.out).with_suffix(".json").read_text()) if r.get("scenario")}
        old.update({r["scenario"]: r for r in rows})
        rows = [old[k] for k in SCENARIOS if k in old]
    md = ["# Re-measured results", "",
          f"Generated by `tools/remeasure.py` on {time.strftime('%Y-%m-%d')} (bearing-fault demo data, pinned "
          "configurations, seed 17). Exact = SAI's bit-exact program on the host test split; on device = the "
          "package's own firmware on the emulated MCU over the test split; board run = front end and model timed "
          "apart (emulated counts are not time: ratio and, on instruction-counting ports, a lower bound).", "",
          table(rows), ""]
    Path(a.out).write_text("\n".join(md))
    Path(a.out).with_suffix(".json").write_text(json.dumps(rows, indent=1, default=str))
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
