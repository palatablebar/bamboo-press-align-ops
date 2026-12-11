"""Unit tests for the clean-sample sufficiency gate (update / stage / hold policy)."""

from __future__ import annotations

import unittest

from bamboo_press_align.sample_gate import (
    ACTION_HOLD,
    ACTION_STAGE,
    ACTION_UPDATE,
    GateInput,
    SampleGateConfig,
    SampleSufficiencyGate,
)


class TestSampleSufficiencyGate(unittest.TestCase):
    def setUp(self) -> None:
        self.gate = SampleSufficiencyGate(
            SampleGateConfig(min_update_samples=8, max_single_bay_fraction=0.75)
        )

    def test_hold_when_no_clean_samples(self) -> None:
        dec = self.gate.evaluate(GateInput(0, {}, staged_sample_count=0))
        self.assertEqual(dec.action, ACTION_HOLD)
        self.assertIn("no_clean_samples", dec.reasons)
        self.assertTrue(dec.rationale)

    def test_stage_when_below_minimum_even_with_staged_pool(self) -> None:
        # 3 staged + 4 new = 7 < 8 -> stage, weights must not move.
        dec = self.gate.evaluate(
            GateInput(
                4, {"BAY-A": 2, "BAY-B": 2},
                staged_sample_count=3, staged_bay_counts={"BAY-A": 1, "BAY-B": 2},
            )
        )
        self.assertEqual(dec.action, ACTION_STAGE)
        self.assertIn("below_min_update_samples", dec.reasons)
        self.assertEqual(dec.projected_sample_count, 7)

    def test_update_when_sufficient_and_multi_bay(self) -> None:
        dec = self.gate.evaluate(
            GateInput(10, {"BAY-A": 5, "BAY-B": 3, "BAY-C": 2}, staged_sample_count=0)
        )
        self.assertEqual(dec.action, ACTION_UPDATE)
        self.assertEqual(dec.eligible_bay_count, 3)
        self.assertEqual(dec.dominant_bay, "BAY-A")
        self.assertAlmostEqual(dec.dominant_bay_fraction, 0.5)

    def test_stage_when_single_bay_dominates_even_if_count_sufficient(self) -> None:
        # 9 samples clear the floor of 8, but one bay supplies 8/9 = 89% > 75% cap.
        dec = self.gate.evaluate(
            GateInput(9, {"BAY-A": 8, "BAY-B": 1}, staged_sample_count=0)
        )
        self.assertEqual(dec.action, ACTION_STAGE)
        self.assertIn("single_bay_dominated", dec.reasons)
        self.assertEqual(dec.dominant_bay, "BAY-A")

    def test_staged_pool_dominance_uses_combined_bay_counts(self) -> None:
        # Staged pool already concentrated in BAY-A: combined pool breaches the cap -> stage.
        concentrated = self.gate.evaluate(
            GateInput(
                2, {"BAY-A": 2},
                staged_sample_count=8, staged_bay_counts={"BAY-A": 8},
            )
        )
        self.assertEqual(concentrated.action, ACTION_STAGE)
        self.assertIn("single_bay_dominated", concentrated.reasons)

        # A balanced fresh pool with the same count clears both the floor and the cap -> update.
        balanced = self.gate.evaluate(
            GateInput(10, {"BAY-A": 5, "BAY-B": 5}, staged_sample_count=0)
        )
        self.assertEqual(balanced.action, ACTION_UPDATE)

    def test_config_validation(self) -> None:
        with self.assertRaises(ValueError):
            SampleGateConfig(min_update_samples=0)
        with self.assertRaises(ValueError):
            SampleGateConfig(max_single_bay_fraction=0.0)
        with self.assertRaises(ValueError):
            SampleGateConfig(max_single_bay_fraction=1.5)

    def test_gate_input_rejects_inconsistent_bay_counts(self) -> None:
        with self.assertRaises(ValueError):
            GateInput(5, {"BAY-A": 2, "BAY-B": 2})
        with self.assertRaises(ValueError):
            GateInput(-1, {})

    def test_decision_serializes_to_dict(self) -> None:
        dec = self.gate.evaluate(GateInput(10, {"BAY-A": 5, "BAY-B": 5}))
        payload = dec.to_dict()
        self.assertEqual(payload["action"], ACTION_UPDATE)
        self.assertEqual(payload["min_update_samples"], 8)
        self.assertIsInstance(payload["reasons"], list)
        self.assertTrue(payload["rationale"])


if __name__ == "__main__":
    unittest.main()
