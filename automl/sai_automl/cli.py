# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""automl validate | run | status | resume | leaderboard | freeze | evaluate | export | replay | capabilities | bench"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _print(obj):
    print(json.dumps(obj, indent=1, default=str))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="automl", description="AutoML research engine (sai_automl)")
    ap.add_argument("--root", default="runs", help="study directory root (default ./runs)")
    ap.add_argument("--data-root", help="keep data paths of a config inside this directory "
                                         "(default: $SAI_AUTOML_DATA_ROOT, else unrestricted)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("validate", "run"):
        sp = sub.add_parser(name)
        sp.add_argument("config")
    for name in ("status", "resume", "leaderboard", "freeze", "evaluate", "export", "report"):
        sp = sub.add_parser(name)
        sp.add_argument("study")
        if name == "freeze":
            sp.add_argument("--trial", type=int)
        if name == "evaluate":
            sp.add_argument("--sealed-test", action="store_true", required=True)
        if name == "export":
            sp.add_argument("--format", default="onnx", choices=["onnx", "native", "c"])
    sp = sub.add_parser("replay")
    sp.add_argument("study")
    sp.add_argument("trial", type=int)
    sub.add_parser("capabilities")
    sp = sub.add_parser("bench", help="run a benchmark suite (suite.yaml or 'builtin')")
    sp.add_argument("suite")
    sp.add_argument("--out", default="bench_out")
    sp.add_argument("--budget", type=int, help="override budget_seconds")
    sp.add_argument("--repeats", help="comma-separated seeds (one study per dataset and seed), e.g. 0,1,2")
    sp.add_argument("--systems", help="comma-separated systems, e.g. sai_automl,aeon_rocket")
    a = ap.parse_args(argv)
    from . import config as C
    from .study import Study, StudyError, open_study
    try:
        if a.cmd == "validate":
            cfg = C.load(a.config, data_root=a.data_root)
            _print({"ok": True, "study": cfg["study"], "digest": C.digest(cfg)})
        elif a.cmd == "run":
            st = Study.create(C.load(a.config, data_root=a.data_root), a.root)
            _print(st.run())
        elif a.cmd == "bench":
            from . import bench
            suite = bench.load_suite(a.suite)
            if a.budget:
                suite["budget_seconds"] = a.budget
            if a.repeats:
                suite["repeats"] = [int(v) for v in a.repeats.split(",") if v.strip()]
            if a.systems:
                suite["systems"] = [v.strip() for v in a.systems.split(",") if v.strip()]
            res = bench.run(suite, a.out)
            print((Path(a.out) / "results.md").read_text())
            _print(res["summary"])
        elif a.cmd == "capabilities":
            from .registry import capabilities
            _print(capabilities())
        else:
            st = open_study(a.root, a.study)
            if a.cmd == "status":
                _print(st.status())
            elif a.cmd == "resume":
                _print(st.run())
            elif a.cmd == "leaderboard":
                _print(st.leaderboard())
            elif a.cmd == "freeze":
                _print(st.freeze(a.trial))
            elif a.cmd == "evaluate":
                _print(st.evaluate_sealed())
            elif a.cmd == "export":
                _print(st.export(a.format))
            elif a.cmd == "report":
                st.write_report()
                _print({"report": str(st.dir / "report.html")})
            elif a.cmd == "replay":
                _print(st.replay(a.trial))
    except (C.ConfigError, StudyError, FileNotFoundError, KeyError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
