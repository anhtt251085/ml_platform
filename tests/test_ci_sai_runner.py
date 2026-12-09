# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""The self-hosted SAI + QEMU CI job (.github/workflows/sai-selfhosted.yml): only trusted code reaches the private
runner, SAI never enters the workflow, and only a redacted JUnit report leaves it."""

from __future__ import annotations

import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WF = ROOT / ".github" / "workflows"
sys.path.insert(0, str(ROOT / "tools"))


def _sai_workflow() -> tuple[str, dict]:
    text = (WF / "sai-selfhosted.yml").read_text()
    return text, yaml.safe_load(text)


def test_only_trusted_code_reaches_the_sai_runner():
    text, wf = _sai_workflow()
    on = wf.get("on", wf.get(True))
    assert "pull_request_target" not in on and "workflow_run" not in on
    assert "push" not in on                                             # no run on every push (cost)
    job = wf["jobs"]["sai-qemu"]
    assert job["runs-on"] == ["self-hosted", "sai"]
    cond = re.sub(r"\s+", " ", job["if"])
    assert "github.event.pull_request.head.repo.full_name == github.repository" in cond
    assert "vars.SAI_RUNNER_ENABLED == 'true' &&" in cond              # off until a runner is registered
    assert "!github.event.pull_request.draft" in cond
    assert job.get("continue-on-error") is True                         # non-blocking until made required
    assert wf["permissions"] == {"contents": "read"}
    # every other job of the repository stays on GitHub-hosted runners
    for f in WF.glob("*.yml"):
        if f.name != "sai-selfhosted.yml":
            for name, j in yaml.safe_load(f.read_text())["jobs"].items():
                assert "self-hosted" not in str(j.get("runs-on")), (f.name, name)


def test_sai_is_never_fetched_cached_or_uploaded():
    text, wf = _sai_workflow()
    steps = wf["jobs"]["sai-qemu"]["steps"]
    uses = [s["uses"].split("@")[0] for s in steps if "uses" in s]
    assert uses == ["actions/checkout", "actions/upload-artifact"]      # no cache, no second checkout
    checkout = next(s for s in steps if s.get("uses", "").startswith("actions/checkout"))
    assert "repository" not in (checkout.get("with") or {})             # this repository only
    assert "mcu_edge_ai" not in text and "git clone" not in text
    up = next(s for s in steps if s.get("uses", "").startswith("actions/upload-artifact"))
    assert up["with"]["path"].endswith("/junit/junit-sai-qemu.xml")    # the redacted report, nothing else
    run = "\n".join(s.get("run", "") for s in steps)
    assert "tools/ci_junit_redact.py" in run and "--tb=no" in run
    assert 'rm -rf "$RUNNER_TEMP/saiplat"' in run                       # SAI builds never outlive the run


def test_junit_report_is_redacted(tmp_path):
    from ci_junit_redact import redact
    src = tmp_path / "full.xml"
    src.write_text("""<?xml version="1.0"?><testsuites><testsuite name="pytest" tests="3" failures="1" errors="0"
        skipped="1" time="1.0" hostname="sai-runner-01"><properties><property name="p" value="SAI_SECRET"/></properties>
        <testcase classname="tests.test_x" name="test_ok" time="0.1"><system-out>SAI plan: secret-op</system-out></testcase>
        <testcase classname="tests.test_x" name="test_bad" time="0.2"><failure message="sai: kernel_gen secret">
        Traceback ... /home/user/mcu_edge_ai/sai/cli.py line 1</failure><system-err>sai stderr</system-err></testcase>
        <testcase classname="tests.test_x" name="test_skip" time="0"><skipped message="no SAI compiler"/></testcase>
        </testsuite></testsuites>""")
    bad = redact(str(src), str(tmp_path / "out.xml"))
    out = (tmp_path / "out.xml").read_text()
    assert bad == ["tests.test_x::test_bad (failure)"]
    for leak in ("secret", "SAI_SECRET", "mcu_edge_ai", "Traceback", "stderr", "sai-runner-01", "message"):
        assert leak not in out, leak
    root = ET.fromstring(out)
    cases = {c.get("name"): [x.tag for x in c] for c in root.iter("testcase")}
    assert cases == {"test_ok": [], "test_bad": ["failure"], "test_skip": ["skipped"]}
    assert root.find("testsuite").get("failures") == "1"


def test_hosted_ci_runs_on_pull_requests_only():
    """CI cost: no run on every push, none for drafts or documentation-only changes; manual runs stay possible."""
    wf = yaml.safe_load((WF / "tests.yml").read_text())
    on = wf.get("on", wf.get(True))
    assert set(on) == {"pull_request", "workflow_dispatch"}
    assert set(on["pull_request"]["types"]) == {"opened", "synchronize", "reopened", "ready_for_review"}
    assert "docs/**" in on["pull_request"]["paths-ignore"]
    assert wf["concurrency"]["cancel-in-progress"] is True
    for name, j in wf["jobs"].items():
        assert "!github.event.pull_request.draft" in j.get("if", ""), name
