#!/usr/bin/env python3
"""Day 7 CLI: Unified Conversational AI, Agent Memory & Multi-Turn CI/CD Release Gate."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memlab.gate import run_all_pillars, write_gate_reports  # noqa: E402


def main() -> int:
    report = run_all_pillars()
    write_gate_reports(report, ROOT)

    print(f"Memory & Multi-Turn CI Gate Verdict: {report['verdict']}")
    for pillar in report["pillars"]:
        icon = "PASS" if pillar["passed"] else "FAIL"
        print(f"  [{icon}] {pillar['pillar']}: {pillar['summary']}")

    if report["verdict"] != "PASS":
        print(f"Blocking pillars: {', '.join(report['blocking_pillars'])}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
