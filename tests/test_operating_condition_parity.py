"""Parity tests for the two operating conditions called out in the press-loss scenario.

Condition A: a large common temperature offset shifts every platen reading by ~1e9.
Condition B: strip moisture is perfectly constant (zero-variance channel).

Under both conditions, micro-batch (chunked/staged) and full-batch training must reach
bit-identical fixed-point accumulators, parity digests, and updated weights.
"""

from __future__ import annotations

import unittest

from bamboo_press_align.glue_bond_norm import GlueBondNormService
from bamboo_press_align.char_grad_scheduler import CharGradSchedulerService
from bamboo_press_align.platen_batch_intake import IntakePolicy, PlatenBatchIntakeService, PlatenReading
from bamboo_press_align.press_replay_audit import generate_press_readings
from bamboo_press_align.press_shard_combine import PressShardCombineService


class TestOperatingConditionParity(unittest.TestCase):
    def _run_reduction(self, readings: list[PlatenReading], chunks: list[list[PlatenReading]]) -> tuple[str, str]:
        intake = PlatenBatchIntakeService(IntakePolicy(4))
        norm = GlueBondNormService()
        combiner = PressShardCombineService()
        scheduler = CharGradSchedulerService()

        # One shared reference baseline (as the pipeline freezes for a staging sequence).
        ref_norm = norm.fit_snapshot(readings, resin_revision=1)
        probe = scheduler.lookahead_weights()

        partials = []
        for chunk in chunks:
            ing = intake.ingest(chunk)
            partials.append(
                combiner.reduce_rows(
                    norm.transform_readings(ing.valid_readings, ref_norm), probe, "chunk"
                )
            )
        summary = combiner.combine_shards(partials, label="chunked")
        step = scheduler.apply_combined_summary(summary, 0, 1)
        return summary.parity_digest, step.weight_digest

    def _reference_full(self, readings: list[PlatenReading]) -> tuple[str, str]:
        return self._run_reduction(readings, [list(readings)])

    def test_large_temperature_offset_chunked_equals_full(self) -> None:
        # Shift every temperature by 1e9 — far larger than the within-batch variation.
        base = generate_press_readings(count=24, seed=2718)
        offset = 1_000_000_000.0
        shifted = [
            PlatenReading(
                r.press_bay, r.daylight_tier, r.billet_id, r.cycle_ts_ms, r.resin_formula_rev,
                r.platen_temp_c + offset, r.hydraulic_mpa, r.resin_solids_pct,
                r.strip_moisture_pct, r.target_shear_mpa, r.is_spacer_pad,
            )
            for r in base
        ]
        # Confirm the offset really dwarfs the channel's natural spread.
        temps = [r.platen_temp_c for r in shifted]
        self.assertGreater(min(temps), offset)
        self.assertLess(max(temps) - min(temps), 20.0)

        chunks = [shifted[:6], shifted[6:12], shifted[12:18], shifted[18:]]
        chunk_digest, chunk_w = self._run_reduction(shifted, chunks)
        full_digest, full_w = self._reference_full(shifted)
        self.assertEqual(chunk_digest, full_digest)
        self.assertEqual(chunk_w, full_w)
        self.assertEqual(len(chunk_digest), 64)

    def test_constant_moisture_zero_variance_chunked_equals_full(self) -> None:
        base = generate_press_readings(count=24, seed=3141)
        # Freeze the moisture channel to a single constant -> zero variance guard engages.
        constant_moist = [
            PlatenReading(
                r.press_bay, r.daylight_tier, r.billet_id, r.cycle_ts_ms, r.resin_formula_rev,
                r.platen_temp_c, r.hydraulic_mpa, r.resin_solids_pct,
                9.0, r.target_shear_mpa, r.is_spacer_pad,
            )
            for r in base
        ]
        norm = GlueBondNormService()
        snap = norm.fit_snapshot(constant_moist, resin_revision=1)
        moisture_stat = snap.by_name()["strip_moisture_pct"]
        self.assertTrue(moisture_stat.is_zero_variance)
        self.assertEqual(moisture_stat.std_dev, 0.0)

        chunks = [constant_moist[:8], constant_moist[8:16], constant_moist[16:]]
        chunk_digest, chunk_w = self._run_reduction(constant_moist, chunks)
        full_digest, full_w = self._reference_full(constant_moist)
        self.assertEqual(chunk_digest, full_digest)
        self.assertEqual(chunk_w, full_w)

    def test_pipeline_staged_path_holds_under_temperature_offset(self) -> None:
        # End-to-end through the real pipeline: offset temps, small batches forced to stage.
        base = generate_press_readings(count=24, seed=1618)
        shifted = [
            PlatenReading(
                r.press_bay, r.daylight_tier, r.billet_id, r.cycle_ts_ms, r.resin_formula_rev,
                r.platen_temp_c + 1_000_000_000.0, r.hydraulic_mpa, r.resin_solids_pct,
                r.strip_moisture_pct, r.target_shear_mpa, r.is_spacer_pad,
            )
            for r in base
        ]
        from bamboo_press_align.pipeline import BambooPressPipeline
        from bamboo_press_align.sample_gate import SampleGateConfig, SampleSufficiencyGate

        micro_pipe = BambooPressPipeline(
            db_path=":memory:",
            config={"sample_gate": {"min_update_samples": 25, "max_single_bay_fraction": 1.0}},
        )
        micros = [shifted[:8], shifted[8:16], shifted[16:24]]
        micro_pipe.ingest_batch("o1", micros[0], expected_revision=0)
        micro_pipe.ingest_batch("o2", micros[1], expected_revision=1)
        micro_pipe._gate = SampleSufficiencyGate(
            SampleGateConfig(min_update_samples=24, max_single_bay_fraction=1.0)
        )
        micro_pipe.ingest_batch("o3", micros[2], expected_revision=2)

        full_pipe = BambooPressPipeline(
            db_path=":memory:",
            config={"sample_gate": {"min_update_samples": 24, "max_single_bay_fraction": 1.0}},
        )
        full_pipe.ingest_batch("offset-full", shifted, expected_revision=0)

        self.assertEqual(
            micro_pipe.get_state()["weight_state"]["weights"],
            full_pipe.get_state()["weight_state"]["weights"],
        )
        self.assertEqual(
            micro_pipe.get_state()["parity_digest"], full_pipe.get_state()["parity_digest"]
        )
        micro_pipe.close()
        full_pipe.close()


if __name__ == "__main__":
    unittest.main()
