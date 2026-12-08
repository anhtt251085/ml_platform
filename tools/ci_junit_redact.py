# Copyright (c) 2026 TLA Lab. All rights reserved. Proprietary and confidential; see LICENSE.
"""Redact a pytest JUnit XML report before it leaves the private SAI runner (.github/workflows/sai-selfhosted.yml).

Kept: suite totals, each test's class, name, time and outcome (an empty <failure/>, <error/> or <skipped/>).
Dropped: failure / error / skip messages and tracebacks, captured stdout / stderr / logs, properties and host
names. Those can quote SAI compiler output, plans, generated C or paths of the SAI checkout, which must not reach
CI artifacts; the full report stays on the runner (see docs/CI_SAI_RUNNER.md).

    python tools/ci_junit_redact.py full.xml redacted.xml     # prints the failing / erroring test ids
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET

KEEP_SUITE = ("name", "tests", "failures", "errors", "skipped", "time", "timestamp")
KEEP_CASE = ("classname", "name", "time")
OUTCOMES = ("failure", "error", "skipped")


def redact(src: str, dst: str) -> list[str]:
    root = ET.parse(src).getroot()
    suites = [root] if root.tag == "testsuite" else list(root.iter("testsuite"))
    out = ET.Element("testsuites")
    bad: list[str] = []
    for s in suites:
        ns = ET.SubElement(out, "testsuite", {k: s.get(k) for k in KEEP_SUITE if s.get(k) is not None})
        for case in s.iter("testcase"):
            nc = ET.SubElement(ns, "testcase", {k: case.get(k) for k in KEEP_CASE if case.get(k) is not None})
            for child in case:
                if child.tag in OUTCOMES:
                    ET.SubElement(nc, child.tag)          # outcome only: no message, no text
                    if child.tag != "skipped":
                        bad.append(f"{case.get('classname')}::{case.get('name')} ({child.tag})")
                    break
    ET.ElementTree(out).write(dst, encoding="utf-8", xml_declaration=True)
    return bad


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    for line in redact(sys.argv[1], sys.argv[2]):
        print(line)
