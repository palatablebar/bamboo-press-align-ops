"""Contracts for SQLite WAL lamination revision ledger and optimistic locking."""

from __future__ import annotations

from dataclasses import dataclass

from bamboo_press_align.char_grad_scheduler.contracts import WeightState
from bamboo_press_align.glue_bond_norm.contracts import NormalizationSnapshot
from bamboo_press_align.press_shard_combine.contracts import PlatenShardAggregate
from bamboo_press_align.void_outlier_fence.contracts import VoidFenceState


class OptimisticLockError(RuntimeError):
    """Raised when a commit or revocation sees a stale head revision."""


class LedgerConflictError(RuntimeError):
    """Raised when an existing batch_key is resubmitted with a different payload digest."""


@dataclass(frozen=True)
class LedgerConfig:
    """SQLite WAL connection and lock timeout configuration."""

    db_path: str = ":memory:"
    busy_timeout_ms: int = 5000


@dataclass(frozen=True)
class RevisionRecord:
    """Full persisted checkpoint state for one lamination revision."""

    revision_id: int
    parent_revision: int | None
    event_type: str
    batch_key: str | None
    weight_state: WeightState
    norm_snapshot: NormalizationSnapshot
    fence_state: VoidFenceState
    cumulative_aggregate: PlatenShardAggregate
    parity_digest: str
    is_active: bool
    created_at_ms: int
    staged_buffer_json: str = "{}"


@dataclass(frozen=True)
class CommitReceipt:
    """Result of an atomic batch commit or idempotent replay."""

    batch_key: str
    revision_id: int
    payload_digest: str
    parity_digest: str
    sample_count: int
    replayed: bool


@dataclass(frozen=True)
class RevocationReceipt:
    """Result of revoking a previously committed batch and recording its delta."""

    batch_key: str
    revoked_at_revision: int
    reason: str
    retracted_samples: int
    updated_parity_digest: str


@dataclass(frozen=True)
class RollbackReceipt:
    """Result of rolling back head revision and returning exact checkpoint snapshots."""

    previous_revision: int
    restored_revision: int
    reason: str
    rolled_back_commit_count: int
    restored_record: RevisionRecord


@dataclass(frozen=True)
class DispositionRecord:
    """Append-only audit row describing how one press batch was dispositioned.

    Rows survive rollback: they are never deleted or rewritten, so a post-rollback
    reconciliation can always recover what the system decided and why at the time.
    """

    disposition_id: int
    batch_key: str
    revision_id: int
    event_type: str
    action: str
    drift_status: str
    quarantined_bays: tuple[str, ...]
    excluded_sample_count: int
    clean_sample_count: int
    staged_sample_count: int
    gate_reasons: tuple[str, ...]
    rationale: str
    payload_digest: str
    created_at_ms: int

    def to_dict(self) -> dict[str, object]:
        return {
            "disposition_id": self.disposition_id,
            "batch_key": self.batch_key,
            "revision_id": self.revision_id,
            "event_type": self.event_type,
            "action": self.action,
            "drift_status": self.drift_status,
            "quarantined_bays": list(self.quarantined_bays),
            "excluded_sample_count": self.excluded_sample_count,
            "clean_sample_count": self.clean_sample_count,
            "staged_sample_count": self.staged_sample_count,
            "gate_reasons": list(self.gate_reasons),
            "rationale": self.rationale,
            "payload_digest": self.payload_digest,
            "created_at_ms": self.created_at_ms,
        }
