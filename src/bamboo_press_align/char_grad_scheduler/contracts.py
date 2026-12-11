"""Contracts for lookahead micro-batch gradient scheduling and revision fencing."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping
from typing import Mapping


class RevisionFenceError(RuntimeError):
    """Raised when an update targets a stale or mismatched resin/model revision."""


@dataclass(frozen=True)
class SchedulerConfig:
    """Hyperparameters for curing-stage decayed lookahead gradient updates."""

    base_lr: float = 0.05
    momentum: float = 0.7
    curing_decay: float = 0.08
    max_grad_norm: float = 4.0
    l2_regularization: float = 0.001


@dataclass(frozen=True)
class WeightState:
    """Serializable parameter and momentum checkpoint bound to a revision."""

    weights: tuple[float, float, float, float, float]
    velocity: tuple[float, float, float, float, float]
    step_index: int
    active_revision: int

    def to_dict(self) -> dict[str, object]:
        return {
            "weights": list(self.weights),
            "velocity": list(self.velocity),
            "step_index": self.step_index,
            "active_revision": self.active_revision,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object]) -> "WeightState":
        raw_w = payload["weights"]
        raw_v = payload["velocity"]
        return cls(
            weights=(
                float(raw_w[0]),  # type: ignore[index]
                float(raw_w[1]),  # type: ignore[index]
                float(raw_w[2]),  # type: ignore[index]
                float(raw_w[3]),  # type: ignore[index]
                float(raw_w[4]),  # type: ignore[index]
            ),
            velocity=(
                float(raw_v[0]),  # type: ignore[index]
                float(raw_v[1]),  # type: ignore[index]
                float(raw_v[2]),  # type: ignore[index]
                float(raw_v[3]),  # type: ignore[index]
                float(raw_v[4]),  # type: ignore[index]
            ),
            step_index=int(payload["step_index"]),
            active_revision=int(payload["active_revision"]),
        )


@dataclass(frozen=True)
class StagedGradientBuffer:
    """Snapshot of uncommitted micro-batch fixed-point accumulations.

    Beyond gradient sums, the full fixed-point feature/target/squared-error totals and
    per-bay residual stats are retained so a flush can reconstruct the exact pooled
    aggregate that a single full-batch reduction would have produced.
    """

    bound_revision: int
    staged_batches: int
    sample_count: int
    grad_sums_micro: tuple[int, int, int, int, int]
    bay_counts: Mapping[str, int] = field(default_factory=dict)
    feature_sums_micro: tuple[int, int, int, int] = (0, 0, 0, 0)
    target_sum_micro: int = 0
    sq_error_sum_micro: int = 0
    bay_stats: tuple[object, ...] = field(default_factory=tuple)

    def projected_bay_counts(self, extra: Mapping[str, int]) -> dict[str, int]:
        """Merge staged per-bay counts with a new batch's counts for gate evaluation."""
        merged: dict[str, int] = {bay: int(n) for bay, n in self.bay_counts.items()}
        for bay, n in extra.items():
            merged[bay] = merged.get(bay, 0) + int(n)
        return merged


@dataclass(frozen=True)
class LookaheadStepResult:
    """Outcome of one clipped, curing-decayed lookahead parameter update."""

    previous_weights: tuple[float, float, float, float, float]
    updated_weights: tuple[float, float, float, float, float]
    clipped_gradient: tuple[float, float, float, float, float]
    grad_l2_norm: float
    was_clipped: bool
    effective_lr: float
    step_index: int
    active_revision: int
    weight_digest: str
