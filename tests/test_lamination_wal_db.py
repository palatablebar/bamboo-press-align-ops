"""Unit tests for lamination_wal_db SQLite WAL persistence, locking, and rollback."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from bamboo_press_align.char_grad_scheduler import CharGradSchedulerService
from bamboo_press_align.glue_bond_norm import GlueBondNormService, NormalizedPlatenRow
from bamboo_press_align.lamination_wal_db import (
    LaminationWalDbService,
    LedgerConfig,
    LedgerConflictError,
    OptimisticLockError,
)
from bamboo_press_align.press_shard_combine import PressShardCombineService
from bamboo_press_align.void_outlier_fence import VoidOutlierFenceService


class TestLaminationWalDb(unittest.TestCase):
    def _init_services(self, db_path: str = ":memory:") -> tuple[
        LaminationWalDbService,
        GlueBondNormService,
        PressShardCombineService,
        CharGradSchedulerService,
        VoidOutlierFenceService,
    ]:
        norm = GlueBondNormService()
        combiner = PressShardCombineService()
        sched = CharGradSchedulerService()
        fence = VoidOutlierFenceService()
        db = LaminationWalDbService(LedgerConfig(db_path=db_path))
        empty = combiner.empty_aggregate("genesis")
        db.initialize_genesis(
            weight_state=sched.state,
            norm_snapshot=norm.baseline_snapshot,
            fence_state=fence.snapshot_state(),
            empty_aggregate=empty,
            parity_digest=combiner.summarize(empty).parity_digest,
        )
        return db, norm, combiner, sched, fence

    def _agg(self, combiner: PressShardCombineService, seed_bias: float) -> object:
        rows = [
            NormalizedPlatenRow("BAY-A", 1, f"B-{seed_bias}", 1000, 1, (0.2, -0.1, 0.3, -0.2), 12.0 + seed_bias)
        ]
        return combiner.reduce_rows(rows, (0.8, 0.5, 0.4, -0.5, 12.0), f"agg-{seed_bias}")

    def test_wal_journal_mode_enabled_on_file_db(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = str(Path(tmpdir) / "lamination.sqlite3")
            db, _, _, _, _ = self._init_services(db_file)
            try:
                self.assertEqual(db.journal_mode(), "wal")
                self.assertEqual(db.current_revision(), 0)
            finally:
                db.close()

    def test_idempotent_batch_key_replay_and_digest_conflict(self) -> None:
        db, norm, combiner, sched, fence = self._init_services()
        try:
            agg = self._agg(combiner, 0.5)
            summ = combiner.summarize(agg)
            rec1 = db.commit_batch(
                "key-001", 0, "payload-abc", agg, agg, summ.parity_digest,
                sched.state, norm.baseline_snapshot, fence.snapshot_state(),
            )
            self.assertFalse(rec1.replayed)
            self.assertEqual(rec1.revision_id, 1)

            replay = db.commit_batch(
                "key-001", 0, "payload-abc", agg, agg, summ.parity_digest,
                sched.state, norm.baseline_snapshot, fence.snapshot_state(),
            )
            self.assertTrue(replay.replayed)
            self.assertEqual(replay.revision_id, 1)
            self.assertEqual(db.current_revision(), 1)

            with self.assertRaises(LedgerConflictError):
                db.commit_batch(
                    "key-001", 1, "payload-DIFFERENT", agg, agg, summ.parity_digest,
                    sched.state, norm.baseline_snapshot, fence.snapshot_state(),
                )
        finally:
            db.close()

    def test_optimistic_lock_rejects_stale_expected_revision(self) -> None:
        db, norm, combiner, sched, fence = self._init_services()
        try:
            agg = self._agg(combiner, 0.2)
            summ = combiner.summarize(agg)
            db.commit_batch(
                "k1", 0, "p1", agg, agg, summ.parity_digest,
                sched.state, norm.baseline_snapshot, fence.snapshot_state(),
            )
            with self.assertRaises(OptimisticLockError):
                db.commit_batch(
                    "k2", 0, "p2", agg, agg, summ.parity_digest,
                    sched.state, norm.baseline_snapshot, fence.snapshot_state(),
                )
        finally:
            db.close()

    def test_late_batch_revocation_marks_revoked_and_advances_revision(self) -> None:
        db, norm, combiner, sched, fence = self._init_services()
        try:
            agg1 = self._agg(combiner, 0.3)
            agg2 = self._agg(combiner, 0.7)
            sum1 = combiner.summarize(agg1)
            sum12 = combiner.combine_shards([agg1, agg2])
            db.commit_batch(
                "b1", 0, "p1", agg1, agg1, sum1.parity_digest,
                sched.state, norm.baseline_snapshot, fence.snapshot_state(),
            )
            db.commit_batch(
                "b2", 1, "p2", agg2, sum12.aggregate, sum12.parity_digest,
                sched.state, norm.baseline_snapshot, fence.snapshot_state(),
            )
            rev = db.record_revocation(
                "b2", 2, "sensor_recalibration", agg1, sum1.parity_digest,
                sched.state, norm.baseline_snapshot, fence.snapshot_state(),
            )
            self.assertEqual(rev.revoked_at_revision, 3)
            self.assertEqual(rev.updated_parity_digest, sum1.parity_digest)
            _, status, _ = db.get_commit_aggregate("b2")
            self.assertEqual(status, "revoked")
        finally:
            db.close()

    def test_rollback_restores_target_revision_and_marks_superseded_commits(self) -> None:
        db, norm, combiner, sched, fence = self._init_services()
        try:
            agg1 = self._agg(combiner, 0.1)
            agg2 = self._agg(combiner, 0.9)
            sum1 = combiner.summarize(agg1)
            sum12 = combiner.combine_shards([agg1, agg2])
            db.commit_batch(
                "b1", 0, "p1", agg1, agg1, sum1.parity_digest,
                sched.state, norm.baseline_snapshot, fence.snapshot_state(),
            )
            db.commit_batch(
                "b2", 1, "p2", agg2, sum12.aggregate, sum12.parity_digest,
                sched.state, norm.baseline_snapshot, fence.snapshot_state(),
            )
            rb = db.rollback_to_revision(1, reason="defect_detected")
            self.assertEqual(rb.previous_revision, 2)
            self.assertEqual(rb.restored_revision, 1)
            self.assertEqual(rb.rolled_back_commit_count, 1)
            self.assertEqual(db.current_revision(), 1)
            _, status_b2, _ = db.get_commit_aggregate("b2")
            self.assertEqual(status_b2, "rolled_back")
        finally:
            db.close()

    def test_rollback_rejects_unknown_or_future_revision(self) -> None:
        db, _, _, _, _ = self._init_services()
        try:
            with self.assertRaises(KeyError):
                db.rollback_to_revision(99)
        finally:
            db.close()


class TestDispositionAuditTable(unittest.TestCase):
    def _db(self, tmp: str | None = None) -> LaminationWalDbService:
        norm = GlueBondNormService()
        combiner = PressShardCombineService()
        sched = CharGradSchedulerService()
        fence = VoidOutlierFenceService()
        db = LaminationWalDbService(LedgerConfig(db_path=tmp or ":memory:"))
        empty = combiner.empty_aggregate("genesis")
        db.initialize_genesis(
            weight_state=sched.state,
            norm_snapshot=norm.baseline_snapshot,
            fence_state=fence.snapshot_state(),
            empty_aggregate=empty,
            parity_digest=combiner.summarize(empty).parity_digest,
        )
        return db

    def _disposition(self, action: str) -> dict[str, object]:
        return {
            "action": action,
            "drift_status": "quarantine_triggered",
            "quarantined_bays": ["BAY-Z"],
            "excluded_sample_count": 6,
            "clean_sample_count": 12,
            "staged_sample_count": 0 if action == "update" else 12,
            "gate_reasons": ["single_bay_dominated"] if action != "update" else ["sufficient_clean_samples"],
            "rationale": "test rationale",
        }

    def test_stage_revision_persists_disposition_and_staged_buffer(self) -> None:
        db = self._db()
        try:
            combiner = PressShardCombineService()
            agg = combiner.empty_aggregate("staged")
            staged_json = '{"sample_count": 12, "staged_batches": 2}'
            db.commit_batch(
                "stage-1", 0, "pd", agg, agg, "digest-x",
                CharGradSchedulerService().state,
                GlueBondNormService().baseline_snapshot,
                VoidOutlierFenceService().snapshot_state(),
                event_type="stage",
                disposition=self._disposition("stage"),
                register_batch_key=False,
                staged_buffer_json=staged_json,
            )
            rec = db.get_revision(1)
            self.assertEqual(rec.event_type, "stage")
            self.assertIn("sample_count", rec.staged_buffer_json)

            rows = db.list_dispositions()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].action, "stage")
            self.assertEqual(rows[0].quarantined_bays, ("BAY-Z",))
            self.assertEqual(rows[0].gate_reasons, ("single_bay_dominated",))
            # Stage revisions must not register an idempotency batch_key.
            with self.assertRaises(KeyError):
                db.get_commit_aggregate("stage-1")
        finally:
            db.close()

    def test_dispositions_survive_rollback_and_filter_by_revision(self) -> None:
        db = self._db()
        try:
            combiner = PressShardCombineService()
            sched = CharGradSchedulerService()
            norm = GlueBondNormService()
            fence = VoidOutlierFenceService()
            agg = combiner.empty_aggregate("a")
            db.commit_batch(
                "c1", 0, "p1", agg, agg, "d1",
                sched.state, norm.baseline_snapshot, fence.snapshot_state(),
                disposition=self._disposition("update"),
            )
            db.commit_batch(
                "c2", 1, "p2", agg, agg, "d2",
                sched.state, norm.baseline_snapshot, fence.snapshot_state(),
                event_type="hold", disposition=self._disposition("hold"),
                register_batch_key=False,
            )
            db.rollback_to_revision(1, reason="reconcile")
            # Append-only rows remain queryable after the head moves back.
            self.assertEqual(len(db.list_dispositions()), 2)
            self.assertEqual(len(db.list_dispositions(revision_id=2)), 1)
            self.assertEqual(db.list_dispositions(revision_id=2)[0].action, "hold")
            self.assertEqual(db.list_dispositions(batch_key="c1")[0].revision_id, 1)
        finally:
            db.close()

    def test_legacy_schema_migrates_staged_buffer_column(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            import sqlite3
            db_file = Path(tmp) / "legacy.db"
            # Create a minimal legacy revisions table without the staged column.
            conn = sqlite3.connect(db_file)
            conn.execute(
                "CREATE TABLE lamination_revisions (revision_id INTEGER PRIMARY KEY,"
                " parent_revision INTEGER, event_type TEXT, batch_key TEXT,"
                " weight_state_json TEXT, norm_snapshot_json TEXT, fence_state_json TEXT,"
                " aggregate_json TEXT, parity_digest TEXT, is_active INTEGER, created_at_ms INTEGER);"
            )
            conn.execute(
                "CREATE TABLE ledger_head (id INTEGER PRIMARY KEY CHECK (id=1),"
                " current_revision INTEGER, max_revision_id INTEGER);"
            )
            conn.commit()
            conn.close()

            db = self._db(str(db_file))  # construction runs the forward migration
            try:
                cols = {
                    row[1]
                    for row in db._conn.execute("PRAGMA table_info(lamination_revisions);").fetchall()
                }
                self.assertIn("staged_buffer_json", cols)
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()
