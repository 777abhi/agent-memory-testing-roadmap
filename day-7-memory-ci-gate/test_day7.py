"""Day 7 Lab Tests: Unified Multi-Turn & Agent Memory CI/CD Release Gate."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from memlab.gate import run_all_pillars, write_gate_reports

ROOT = Path(__file__).resolve().parent.parent


class TestDay7MemoryCIGate(unittest.TestCase):
    def test_all_six_pillars_pass_and_write_reports(self) -> None:
        report = run_all_pillars()
        self.assertEqual(report["verdict"], "PASS")
        self.assertEqual(report["blocking_pillars"], [])
        self.assertEqual(len(report["pillars"]), 6)

        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp)
            write_gate_reports(report, out_dir)
            json_data = json.loads((out_dir / "memory-gate-report.json").read_text(encoding="utf-8"))
            md_text = (out_dir / "memory-gate-report.md").read_text(encoding="utf-8")
            self.assertEqual(json_data["verdict"], "PASS")
            self.assertIn("day4_session_isolation", md_text)
            self.assertIn("day6_state_rollback", md_text)

    def test_gate_cli_exits_zero_on_pass(self) -> None:
        proc = subprocess.run(
            [sys.executable, str(ROOT / "day-7-memory-ci-gate" / "gate.py")],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("Verdict: PASS", proc.stdout)


if __name__ == "__main__":
    unittest.main()
