"""Integration tests: quarantine isolation, gate decisions, parity, audit, and rollback recovery."""

from __future__ import annotations

import unittest

from bamboo_press_align.pipeline import BambooPressPipeline
from bamboo_press_align.platen_batch_intake import PlatenReading
from bamboo_press_align.press_replay_audit import generate_press_readings


def _anomalous_bay_batch() -> list[PlatenReading]:
    """Healthy A/B/C readings plus a pressure-loss BAY-Z with absurd shear residuals."""
    readings = generate_press_readings(count=12, seed=202, bays=("BAY-A", "BAY-B", "BAY-C"))
    for i in range(6):
        readings.append(
            PlatenReading(
                "BAY-Z", i + 1, f"Z-{i}", 1_710_000_200_000 + i * 1000, 1,
                160.0, 3.8, 49.0, 9.0, 45.0 + i,
            )
        )
    return readings


class TestQuarantineIsolation(unittest.TestCase):
    def test_quarantined_bay_never_moves_weights_or_norm(self) -> None:
        base = generate_press_readings(count=18, seed=101, bays=("BAY-A", "BAY-B", "BAY-C"))
        faulty = _anomalous_bay_batch()
        clean_only = [r for r in faulty if r.press_bay != "BAY-Z"]

        # Path A: faulty bay present, system quarantines and excludes it.
        pipe_a = BambooPressPipeline(db_path=":memory:")
        pipe_a.ingest_batch("base", base, expected_revision=0)
        res = pipe_a.ingest_batch("faulty", faulty, expected_revision=1)

        # Path B: identical run where the faulty bay never existed.
        pipe_b = BambooPressPipeline(db_path=":memory:")
        pipe_b.ingest_batch("base", base, expected_revision=0)
        pipe_b.ingest_batch("clean", clean_only, expected_revision=1)

        self.assertIn("BAY-Z", res["quarantined_bays"])
        self.assertEqual(res["quarantined_excluded_samples"], 6)
        self.assertEqual(res["clean_samples"], 12)
        self.assertTrue(res["weights_updated"])  # updated from the 12 healthy samples only
        self.assertEqual(
            pipe_a.get_state()["weight_state"]["weights"],
            pipe_b.get_state()["weight_state"]["weights"],
        )
        self.assertEqual(
            pipe_a.get_state()["parity_digest"], pipe_b.get_state()["parity_digest"]
        )
        norm_a, norm_b = (
            pipe_a.get_state()["normalization"],
            pipe_b.get_state()["normalization"],
        )
        self.assertEqual(
            [s["count"] for s in norm_a["feature_stats"]],
            [s["count"] for s in norm_b["feature_stats"]],
        )
        pipe_a.close()
        pipe_b.close()

    def test_full_and_clean_parity_digests_distinct_under_quarantine(self) -> None:
        pipe = BambooPressPipeline(db_path=":memory:")
        pipe.ingest_batch(
            "base", generate_press_readings(count=18, seed=101, bays=("BAY-A", "BAY-B", "BAY-C")),
            expected_revision=0,
        )
        res = pipe.ingest_batch("faulty", _anomalous_bay_batch(), expected_revision=1)
        self.assertNotEqual(
            res["full_batch_parity_digest"], res["clean_batch_parity_digest"]
        )
        pipe.close()


class TestSampleGateFlow(unittest.TestCase):
    def _stage_config(self, minimum: int) -> dict[str, object]:
        return {"sample_gate": {"min_update_samples": minimum, "max_single_bay_fraction": 1.0}}

    def test_small_clean_batches_stage_without_touching_weights(self) -> None:
        cfg = self._stage_config(100)
        pipe = BambooPressPipeline(db_path=":memory:", config=cfg)
        readings = generate_press_readings(count=12, seed=313, bays=("BAY-A", "BAY-B"))
        genesis_weights = list(pipe.get_state()["weight_state"]["weights"])

        r1 = pipe.ingest_batch("s1", readings[:6], expected_revision=0)
        r2 = pipe.ingest_batch("s2", readings[6:], expected_revision=1)
        self.assertEqual(r1["gate_decision"]["action"], "stage")
        self.assertEqual(r2["gate_decision"]["action"], "stage")
        self.assertFalse(r1["weights_updated"])
        self.assertFalse(r2["weights_updated"])
        self.assertEqual(pipe.get_state()["weight_state"]["weights"], genesis_weights)
        self.assertEqual(pipe.get_state()["staged_buffer"]["sample_count"], 12)
        pipe.close()

    def test_hold_when_all_bays_quarantined(self) -> None:
        cfg = self._stage_config(1)
        pipe = BambooPressPipeline(db_path=":memory:", config=cfg)
        z_base = generate_press_readings(count=12, seed=55, bays=("BAY-Z",))
        pipe.ingest_batch("z-base", z_base, expected_revision=0)
        all_bad = [
            PlatenReading("BAY-Z", i + 1, f"Z{i}", 1_710_000_000_000 + i * 1000, 1,
                          160.0, 3.8, 49.0, 9.0, 50.0 + i)
            for i in range(12)
        ]
        res = pipe.ingest_batch("all-bad", all_bad, expected_revision=1)
        self.assertEqual(res["gate_decision"]["action"], "hold")
        self.assertEqual(res["clean_samples"], 0)
        self.assertFalse(res["weights_updated"])
        self.assertEqual(res["event_type"], "hold")
        pipe.close()

    def test_staged_flush_is_bit_identical_to_full_batch(self) -> None:
        group = generate_press_readings(count=24, seed=777, bays=("BAY-A", "BAY-B", "BAY-C"))
        micros = [group[:8], group[8:16], group[16:24]]

        # Micro-batch path: first two batches stage (threshold 25), third flushes at threshold 24.
        pipe_micro = BambooPressPipeline(
            db_path=":memory:",
            config={"sample_gate": {"min_update_samples": 25, "max_single_bay_fraction": 1.0}},
        )
        pipe_micro.ingest_batch("m1", micros[0], expected_revision=0)
        pipe_micro.ingest_batch("m2", micros[1], expected_revision=1)
        from bamboo_press_align.sample_gate import SampleGateConfig, SampleSufficiencyGate
        pipe_micro._gate = SampleSufficiencyGate(
            SampleGateConfig(min_update_samples=24, max_single_bay_fraction=1.0)
        )
        flush = pipe_micro.ingest_batch("m3", micros[2], expected_revision=2)
        self.assertEqual(flush["gate_decision"]["action"], "update")
        self.assertEqual(flush["flushed_sample_count"], 24)

        # Full-batch path: same 24 readings in one commit.
        pipe_full = BambooPressPipeline(
            db_path=":memory:",
            config={"sample_gate": {"min_update_samples": 24, "max_single_bay_fraction": 1.0}},
        )
        pipe_full.ingest_batch("full", group, expected_revision=0)

        self.assertEqual(
            pipe_micro.get_state()["weight_state"]["weights"],
            pipe_full.get_state()["weight_state"]["weights"],
        )
        self.assertEqual(
            pipe_micro.get_state()["parity_digest"],
            pipe_full.get_state()["parity_digest"],
        )
        self.assertEqual(
            pipe_micro.get_state()["cumulative_sample_count"],
            pipe_full.get_state()["cumulative_sample_count"],
        )
        pipe_micro.close()
        pipe_full.close()

    def test_two_independent_stage_flush_sequences_match_full_batches(self) -> None:
        # Regression: a later flush must add to (not replace) the previously committed total.
        cfg = {"sample_gate": {"min_update_samples": 12, "max_single_bay_fraction": 1.0}}
        g1 = generate_press_readings(count=24, seed=11, bays=("BAY-A", "BAY-B", "BAY-C"))
        g2 = generate_press_readings(count=24, seed=22, bays=("BAY-A", "BAY-B", "BAY-C"))

        staged_pipe = BambooPressPipeline(db_path=":memory:", config=cfg)
        staged_pipe.ingest_batch("a1", g1[:8], expected_revision=0)
        staged_pipe.ingest_batch("a2", g1[8:16], expected_revision=1)
        staged_pipe.ingest_batch("b1", g2[:8], expected_revision=2)
        staged_pipe.ingest_batch("b2", g2[8:16], expected_revision=3)

        full_pipe = BambooPressPipeline(
            db_path=":memory:",
            config={"sample_gate": {"min_update_samples": 1, "max_single_bay_fraction": 1.0}},
        )
        full_pipe.ingest_batch("x1", g1[:16], expected_revision=0)
        full_pipe.ingest_batch("x2", g2[:16], expected_revision=1)

        self.assertEqual(
            staged_pipe.get_state()["cumulative_sample_count"],
            full_pipe.get_state()["cumulative_sample_count"],
        )
        self.assertEqual(
            staged_pipe.get_state()["weight_state"]["weights"],
            full_pipe.get_state()["weight_state"]["weights"],
        )
        self.assertEqual(
            staged_pipe.get_state()["parity_digest"], full_pipe.get_state()["parity_digest"]
        )
        staged_pipe.close()
        full_pipe.close()


class TestDispositionAuditAndRollback(unittest.TestCase):
    def test_dispositions_persist_and_survive_rollback(self) -> None:
        pipe = BambooPressPipeline(db_path=":memory:")
        pipe.ingest_batch(
            "base", generate_press_readings(count=18, seed=101, bays=("BAY-A", "BAY-B", "BAY-C")),
            expected_revision=0,
        )
        faulty_res = pipe.ingest_batch("faulty", _anomalous_bay_batch(), expected_revision=1)
        fault_rev = faulty_res["revision_id"]

        pipe.rollback_revision(1, reason="press_loss_investigation")
        rows = pipe.list_dispositions(batch_key="faulty")
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["revision_id"], fault_rev)
        self.assertEqual(row["action"], "update")
        self.assertEqual(row["drift_status"], "quarantine_triggered")
        self.assertIn("BAY-Z", row["quarantined_bays"])
        self.assertEqual(row["excluded_sample_count"], 6)
        self.assertTrue(row["rationale"])
        self.assertTrue(row["gate_reasons"])

        # Rollback cleared the in-memory quarantine registry but kept the audit trail.
        self.assertEqual(pipe.get_state()["void_fence"]["quarantined_bays"], [])
        self.assertEqual(len(pipe.list_dispositions()), 2)
        pipe.close()

    def test_rollback_restores_staged_buffer_and_frozen_baseline(self) -> None:
        cfg = {"sample_gate": {"min_update_samples": 100}}
        pipe = BambooPressPipeline(db_path=":memory:", config=cfg)
        readings = generate_press_readings(count=12, seed=313, bays=("BAY-A", "BAY-B"))
        pipe.ingest_batch("s1", readings[:6], expected_revision=0)
        pipe.ingest_batch("s2", readings[6:], expected_revision=1)
        self.assertEqual(pipe.get_state()["staged_buffer"]["sample_count"], 12)

        pipe.rollback_revision(1, reason="staged_rehearsal")
        staged = pipe.get_state()["staged_buffer"]
        self.assertEqual(staged["sample_count"], 6)
        self.assertEqual(staged["bay_counts"], {"BAY-A": 3, "BAY-B": 3})
        self.assertIsNotNone(pipe._frozen_gradient_norm)
        pipe.close()

    def test_durable_staged_buffer_survives_db_reopen(self) -> None:
        import tempfile
        from pathlib import Path

        tmpdir = Path(tempfile.mkdtemp())
        db_path = str(tmpdir / "durability.db")
        cfg = {"sample_gate": {"min_update_samples": 100}}
        readings = generate_press_readings(count=12, seed=313, bays=("BAY-A", "BAY-B"))

        first = BambooPressPipeline(db_path=db_path, config=cfg)
        first.ingest_batch("s1", readings[:6], expected_revision=0)
        first.ingest_batch("s2", readings[6:], expected_revision=1)
        first.close()

        reopened = BambooPressPipeline(db_path=db_path, config=cfg)
        self.assertEqual(reopened.get_state()["staged_buffer"]["sample_count"], 12)
        self.assertIsNotNone(reopened._frozen_gradient_norm)
        self.assertEqual(len(reopened.list_dispositions()), 2)
        reopened.close()


if __name__ == "__main__":
    unittest.main()
