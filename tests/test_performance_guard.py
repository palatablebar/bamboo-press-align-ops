"""Tests for the no-regression performance guard (per-1000 time and peak memory ceilings)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from bamboo_press_align.press_replay_audit import PressReplayAuditService


class TestPerformanceGuard(unittest.TestCase):
    def test_guard_passes_against_frozen_baseline(self) -> None:
        # Use the same 800-item scale as the frozen reference for a stable per-1000 comparison.
        report = PressReplayAuditService().run_performance_guard(items=800, batches=16)
        self.assertTrue(report.passed, report.violations)
        self.assertEqual(report.violations, ())
        self.assertGreater(report.elapsed_ms_per_thousand, 0.0)
        self.assertGreater(report.peak_memory_kib, 0.0)
        payload = report.to_dict()
        self.assertIn("max_elapsed_ms_per_thousand", payload)
        self.assertIn("reference_peak_memory_kib", payload)

    def test_guard_flags_breach_with_tight_custom_baseline(self) -> None:
        # An impossibly tight ceiling must produce a structured violation.
        with tempfile.TemporaryDirectory() as tmp:
            baseline = Path(tmp) / "baseline.json"
            baseline.write_text(
                json.dumps(
                    {
                        "reference_elapsed_ms": 0.0001,
                        "reference_peak_memory_kib": 0.0001,
                        "max_elapsed_ms_per_thousand": 0.0001,
                        "max_peak_memory_kib": 0.0001,
                        "time_guard_tolerance_ratio": 1.0,
                        "memory_guard_tolerance_ratio": 1.0,
                    }
                ),
                encoding="utf-8",
            )
            report = PressReplayAuditService().run_performance_guard(
                items=120, batches=4, baseline_path=baseline
            )
            self.assertFalse(report.passed)
            self.assertTrue(report.violations)
            self.assertTrue(any("time_per_thousand" in v for v in report.violations))
            self.assertTrue(any("peak_memory" in v for v in report.violations))


if __name__ == "__main__":
    unittest.main()
