"""End-to-end orchestration pipeline for multi-daylight bamboo hot-press alignment."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping

from bamboo_press_align.char_grad_scheduler import CharGradSchedulerService, SchedulerConfig
from bamboo_press_align.glue_bond_norm import GlueBondNormService, NormConfig, NormalizationSnapshot
from bamboo_press_align.lamination_wal_db import LaminationWalDbService, LedgerConfig, RevisionRecord
from bamboo_press_align.platen_batch_intake import (
    IntakePolicy,
    PlatenBatchIntakeService,
    PlatenReading,
    parse_platen_reading,
)
from bamboo_press_align.press_shard_combine import PressShardCombineService, ShardCombineConfig
from bamboo_press_align.sample_gate import (
    ACTION_HOLD,
    ACTION_STAGE,
    ACTION_UPDATE,
    GateInput,
    SampleGateConfig,
    SampleSufficiencyGate,
)
from bamboo_press_align.void_outlier_fence import VoidFenceConfig, VoidOutlierFenceService


def load_default_config(config_path: Path | None = None) -> dict[str, object]:
    """Load default JSON configuration from config/defaults.json if present."""
    candidate = config_path or (Path(__file__).resolve().parents[2] / "config" / "defaults.json")
    return dict(json.loads(candidate.read_text(encoding="utf-8"))) if candidate.is_file() else {}


class BambooPressPipeline:
    """Coordinates intake, shifted normalization, fixed-point reduction, scheduling, fencing, and WAL."""

    def __init__(self, db_path: str = ":memory:", config: Mapping[str, object] | None = None) -> None:
        cfg = dict(config) if config is not None else load_default_config()
        ic = dict(cfg.get("intake", {}))  # type: ignore[arg-type]
        nc = dict(cfg.get("normalization", {}))  # type: ignore[arg-type]
        cc = dict(cfg.get("shard_combine", {}))  # type: ignore[arg-type]
        sc = dict(cfg.get("scheduler", {}))  # type: ignore[arg-type]
        fc = dict(cfg.get("void_fence", {}))  # type: ignore[arg-type]
        gc = dict(cfg.get("sample_gate", {}))  # type: ignore[arg-type]
        lc = dict(cfg.get("ledger", {}))  # type: ignore[arg-type]

        self._intake = PlatenBatchIntakeService(
            IntakePolicy(int(ic.get("shard_count", 4)), allow_duplicate_billets=bool(ic.get("allow_duplicate_billets", False)))
        )
        self._norm = GlueBondNormService(
            NormConfig(int(nc.get("decimal_precision", 34)), float(nc.get("variance_floor", 1e-12)))
        )
        self._combiner = PressShardCombineService(ShardCombineConfig(int(cc.get("fixed_scale_exp", 11))))
        self._scheduler = CharGradSchedulerService(
            SchedulerConfig(
                base_lr=float(sc.get("base_lr", 0.05)),
                momentum=float(sc.get("momentum", 0.7)),
                curing_decay=float(sc.get("curing_decay", 0.08)),
                max_grad_norm=float(sc.get("max_grad_norm", 4.0)),
                l2_regularization=float(sc.get("l2_regularization", 0.001)),
            )
        )
        self._fence = VoidOutlierFenceService(
            VoidFenceConfig(
                quarantine_z_threshold=float(fc.get("quarantine_z_threshold", 3.5)),
                drift_warning_threshold=float(fc.get("drift_warning_threshold", 2.2)),
                min_baseline_samples=int(fc.get("min_baseline_samples", 4)),
                temperature_scale=float(fc.get("temperature_scale", 1.0)),
            )
        )
        self._gate = SampleSufficiencyGate(
            SampleGateConfig(
                min_update_samples=int(gc.get("min_update_samples", 8)),
                max_single_bay_fraction=float(gc.get("max_single_bay_fraction", 0.75)),
                auto_flush_when_sufficient=bool(gc.get("auto_flush_when_sufficient", True)),
            )
        )
        # Frozen normalization snapshot shared by every micro-batch in a staging sequence.
        self._frozen_gradient_norm: object = None
        resolved_db = db_path or str(lc.get("db_path", ":memory:"))
        self._db = LaminationWalDbService(LedgerConfig(resolved_db, int(lc.get("busy_timeout_ms", 5000))))

        empty_agg = self._combiner.empty_aggregate("genesis")
        head = self._db.initialize_genesis(
            self._scheduler.state, self._norm.baseline_snapshot, self._fence.snapshot_state(),
            empty_agg, self._combiner.summarize(empty_agg).parity_digest,
        )
        self._sync_modules_from_record(head)

    def _sync_modules_from_record(self, record: RevisionRecord) -> None:
        self._norm.reset_for_revision(record.revision_id, record.norm_snapshot)
        self._scheduler.rollback_to_state(record.weight_state)
        staged_payload = json.loads(record.staged_buffer_json or "{}")
        if staged_payload:
            self._scheduler.restore_staged_buffer(staged_payload)
            frozen = staged_payload.get("frozen_norm")
            self._frozen_gradient_norm = (
                NormalizationSnapshot.from_dict(frozen) if frozen else None
            )
        else:
            self._frozen_gradient_norm = None
        self._fence.restore_state(record.fence_state)

    def close(self) -> None:
        self._db.close()

    def _reduce_shards(
        self,
        shard_map: Mapping[int, tuple[PlatenReading, ...]],
        merged_norm: object,
        probe_weights: tuple[float, float, float, float, float],
        label_prefix: str,
    ) -> list[object]:
        return [
            self._combiner.reduce_rows(
                self._norm.transform_readings(shard_map[sid], merged_norm),
                probe_weights, f"{label_prefix}-{sid}",
            )
            for sid in sorted(shard_map) if shard_map[sid]
        ]

    def ingest_batch(
        self,
        batch_key: str,
        readings: Iterable[PlatenReading | Mapping[str, object]],
        expected_revision: int | None = None,
        causal_cutoff_ts_ms: int | None = None,
    ) -> dict[str, object]:
        """Ingest via the platen entry, quarantine faulty bays, gate clean samples, and WAL-commit.

        Two fixed-point views are produced per batch:
        - the *full* aggregate feeds drift detection and the audit trail only;
        - the *clean* aggregate (every quarantined bay removed) is the sole path into the
          gradient step and the cumulative ledger, so isolated bays can never move formal weights.
        """
        typed = [r if isinstance(r, PlatenReading) else parse_platen_reading(r) for r in readings]
        intake_res = self._intake.ingest(typed, causal_cutoff_ts_ms=causal_cutoff_ts_ms)
        if not intake_res.valid_readings:
            raise ValueError("No valid finite non-spacer platen readings remained after intake filtering")

        head_rev = self._db.current_revision()
        exp_rev = head_rev if expected_revision is None else int(expected_revision)
        head_rec = self._db.get_revision(head_rev)
        next_rev = head_rev + 1

        # Full view is reduced against the head baseline purely for drift/quarantine evidence.
        head_norm = head_rec.norm_snapshot
        probe_weights = self._scheduler.lookahead_weights()
        full_aggs = self._reduce_shards(intake_res.shard_map, head_norm, probe_weights, "full")
        full_sum = self._combiner.combine_shards(full_aggs, label=batch_key)

        try:
            fence_dec = self._fence.evaluate_batch(full_sum, head_rev, next_rev, self._combiner.scale)
            quarantined = set(fence_dec.active_quarantined_bays)

            # Quarantine is enforced BEFORE normalization: faulty bays may not enter the
            # shift-anchored baseline either, otherwise high-offset readings leak into clean rows.
            clean_readings = tuple(
                r for r in intake_res.valid_readings if r.press_bay not in quarantined
            )
            clean_shards: dict[int, tuple[PlatenReading, ...]] = {}
            for sid, items in intake_res.shard_map.items():
                kept = tuple(r for r in items if r.press_bay not in quarantined)
                if kept:
                    clean_shards[sid] = kept

            # Running statistics advance with clean data regardless of the gate action; moment
            # merging is associative so micro-batch and full-batch paths reach the same snapshot.
            batch_norm = self._norm.fit_snapshot(clean_readings, resin_revision=next_rev)
            merged_norm = self._norm.merge_snapshots(head_norm, batch_norm, next_rev)

            # Freeze the GRADIENT baseline for the whole stage sequence: every micro-batch in a
            # staging run reduces against the same snapshot, so their fixed-point gradient sums add
            # up to exactly the full-batch reduction (the source of the partition parity guarantee).
            frozen_norm = self._frozen_gradient_norm or head_norm
            clean_aggs = self._reduce_shards(clean_shards, frozen_norm, probe_weights, "clean")
            clean_sum = self._combiner.combine_shards(clean_aggs, label=f"{batch_key}:clean")
            excluded_n = full_sum.aggregate.sample_count - clean_sum.aggregate.sample_count
            clean_bay_counts = {
                stat.press_bay: stat.count for stat in clean_sum.aggregate.bay_stats if stat.count > 0
            }

            staged_before = self._scheduler.staged_buffer()
            gate_input = GateInput(
                clean_sample_count=clean_sum.aggregate.sample_count,
                clean_bay_counts=clean_bay_counts,
                staged_sample_count=staged_before.sample_count,
                staged_bay_counts=staged_before.bay_counts,
            )
            gate_dec = self._gate.evaluate(gate_input)

            event_type, step_res = "commit", None
            flushed_n = 0
            if gate_dec.action == ACTION_UPDATE:
                if staged_before.sample_count > 0:
                    # Merge previously staged clean samples with this batch, then step once.
                    self._scheduler.stage_aggregate(
                        clean_sum.aggregate, head_rev, bay_counts=clean_bay_counts
                    )
                    pooled_buffer = self._scheduler.staged_buffer()
                    flush_pool_agg = self._combiner.aggregate_from_staged_buffer(
                        pooled_buffer, label=f"{batch_key}:flush-pool"
                    )
                    flushed_n = pooled_buffer.sample_count
                    step_res = self._scheduler.commit_staged(head_rev, next_rev, self._combiner.scale)
                else:
                    flushed_n = clean_sum.aggregate.sample_count
                    flush_pool_agg = clean_sum.aggregate
                    step_res = self._scheduler.apply_combined_summary(clean_sum, head_rev, next_rev)
                clean_ledger_agg = flush_pool_agg
                self._frozen_gradient_norm = None
            elif gate_dec.action == ACTION_STAGE:
                if self._frozen_gradient_norm is None:
                    self._frozen_gradient_norm = head_norm
                # Samples are buffered in exact fixed-point form against the frozen baseline;
                # formal weights stay untouched and production keeps flowing.
                self._scheduler.stage_aggregate(
                    clean_sum.aggregate, head_rev, bay_counts=clean_bay_counts
                )
                event_type = "stage"
                clean_ledger_agg = self._combiner.empty_aggregate(f"{batch_key}:staged")
            else:  # ACTION_HOLD — no clean samples, nothing to stage or step.
                event_type = "hold"
                clean_ledger_agg = self._combiner.empty_aggregate(f"{batch_key}:held")

            self._norm.update_baseline(batch_norm)

            # Stage revisions contribute an empty aggregate, so plain addition is always correct.
            # A flush pool already includes the current batch; adding it to the head cumulative
            # (which holds only previously COMMITTED samples, never staged ones) avoids double
            # counting and keeps the total identical to one full-batch run across many sequences.
            cum_sum = self._combiner.combine_shards(
                [head_rec.cumulative_aggregate, clean_ledger_agg], f"rev-{next_rev}"
            )

            disposition = {
                "action": gate_dec.action,
                "drift_status": fence_dec.status,
                "quarantined_bays": sorted(quarantined),
                "excluded_sample_count": excluded_n,
                "clean_sample_count": clean_sum.aggregate.sample_count,
                "staged_sample_count": self._scheduler.staged_buffer().sample_count,
                "gate_reasons": list(gate_dec.reasons),
                "rationale": gate_dec.rationale,
            }
            staged_after = self._scheduler.staged_buffer()
            frozen_payload = (
                self._frozen_gradient_norm.to_dict()
                if self._frozen_gradient_norm is not None else None
            )
            staged_json = json.dumps(
                {
                    "staged_batches": staged_after.staged_batches,
                    "sample_count": staged_after.sample_count,
                    "grad_sums_micro": list(staged_after.grad_sums_micro),
                    "feature_sums_micro": list(staged_after.feature_sums_micro),
                    "target_sum_micro": staged_after.target_sum_micro,
                    "sq_error_sum_micro": staged_after.sq_error_sum_micro,
                    "bay_counts": dict(staged_after.bay_counts),
                    "bay_stats": [
                        {
                            "press_bay": stat.press_bay,
                            "count": stat.count,
                            "residual_sum_micro": stat.residual_sum_micro,
                            "sq_residual_sum_micro": stat.sq_residual_sum_micro,
                        }
                        for stat in staged_after.bay_stats
                    ],
                    "frozen_norm": frozen_payload,
                },
                sort_keys=True,
                separators=(",", ":"),
            )
            receipt = self._db.commit_batch(
                batch_key, exp_rev, intake_res.canonical_digest, clean_ledger_agg, cum_sum.aggregate,
                cum_sum.parity_digest, self._scheduler.state, self._norm.baseline_snapshot,
                self._fence.snapshot_state(),
                event_type=event_type, disposition=disposition,
                register_batch_key=(gate_dec.action == ACTION_UPDATE),
                staged_buffer_json=staged_json,
            )
            sync_rev = self._db.current_revision() if receipt.replayed else receipt.revision_id
            self._sync_modules_from_record(self._db.get_revision(sync_rev))
        except Exception:
            self._sync_modules_from_record(head_rec)
            raise

        current_weights = list(self._scheduler.state.weights)
        return {
            "batch_key": receipt.batch_key,
            "revision_id": receipt.revision_id,
            "replayed": receipt.replayed,
            "event_type": event_type,
            "valid_samples": len(intake_res.valid_readings),
            "rejected_samples": len(intake_res.rejected),
            "quarantined_excluded_samples": excluded_n,
            "clean_samples": clean_sum.aggregate.sample_count,
            "full_batch_parity_digest": full_sum.parity_digest,
            "clean_batch_parity_digest": clean_sum.parity_digest,
            "cumulative_parity_digest": cum_sum.parity_digest,
            "weight_digest": step_res.weight_digest if step_res is not None else None,
            "weights_updated": gate_dec.action == ACTION_UPDATE and not receipt.replayed,
            "updated_weights": current_weights,
            "flushed_sample_count": flushed_n,
            "staged_buffer": {
                "staged_batches": self._scheduler.staged_buffer().staged_batches,
                "sample_count": self._scheduler.staged_buffer().sample_count,
                "bay_counts": self._scheduler.staged_buffer().bay_counts,
            },
            "drift_status": fence_dec.status,
            "quarantined_bays": [q.press_bay for q in self._fence.snapshot_state().quarantined_bays],
            "gate_decision": gate_dec.to_dict(),
            "disposition_rationale": gate_dec.rationale,
        }

    def revoke_batch(
        self, batch_key: str, reason: str = "late_billet_revocation", expected_revision: int | None = None
    ) -> dict[str, object]:
        """Retract a committed batch's exact fixed-point contribution and record revocation."""
        head_rev = self._db.current_revision()
        exp_rev = head_rev if expected_revision is None else int(expected_revision)
        head_rec = self._db.get_revision(head_rev)
        batch_agg, _, _ = self._db.get_commit_aggregate(batch_key)
        delta = self._combiner.build_retraction_delta(batch_key, batch_agg, reason=reason)
        updated_sum = self._combiner.apply_retraction_delta(head_rec.cumulative_aggregate, delta)
        receipt = self._db.record_revocation(
            batch_key, exp_rev, reason, updated_sum.aggregate, updated_sum.parity_digest,
            head_rec.weight_state, head_rec.norm_snapshot, head_rec.fence_state,
        )
        self._sync_modules_from_record(self._db.get_revision(receipt.revoked_at_revision))
        return {
            "batch_key": receipt.batch_key,
            "revoked_at_revision": receipt.revoked_at_revision,
            "retracted_samples": receipt.retracted_samples,
            "updated_parity_digest": receipt.updated_parity_digest,
            "reason": receipt.reason,
        }

    def rollback_revision(self, target_revision: int, reason: str = "operator_rollback") -> dict[str, object]:
        """Roll back SQLite WAL head and atomically fence/reset norm, scheduler, and void fence."""
        receipt = self._db.rollback_to_revision(target_revision=target_revision, reason=reason)
        self._sync_modules_from_record(receipt.restored_record)
        return {
            "previous_revision": receipt.previous_revision,
            "restored_revision": receipt.restored_revision,
            "rolled_back_commit_count": receipt.rolled_back_commit_count,
            "reason": receipt.reason,
            "restored_weights": list(self._scheduler.state.weights),
            "active_quarantined_bays": [q.press_bay for q in self._fence.snapshot_state().quarantined_bays],
            "parity_digest": receipt.restored_record.parity_digest,
        }

    def list_dispositions(
        self, batch_key: str | None = None, revision_id: int | None = None
    ) -> list[dict[str, object]]:
        """Return the append-only disposition audit trail (survives rollback)."""
        return [rec.to_dict() for rec in self._db.list_dispositions(batch_key, revision_id)]

    def get_state(self) -> dict[str, object]:
        """Return current durable ledger head, model parameters, drift fence, and commit history."""
        head_rev = self._db.current_revision()
        rec = self._db.get_revision(head_rev)
        commits = self._db.list_commits()
        return {
            "current_revision": head_rev,
            "journal_mode": self._db.journal_mode(),
            "weight_state": self._scheduler.state.to_dict(),
            "staged_buffer": {
                "staged_batches": self._scheduler.staged_buffer().staged_batches,
                "sample_count": self._scheduler.staged_buffer().sample_count,
                "bay_counts": self._scheduler.staged_buffer().bay_counts,
            },
            "normalization": self._norm.baseline_snapshot.to_dict(),
            "void_fence": self._fence.snapshot_state().to_dict(),
            "cumulative_sample_count": rec.cumulative_aggregate.sample_count,
            "parity_digest": rec.parity_digest,
            "commit_count": len(commits),
            "commits": commits,
        }
