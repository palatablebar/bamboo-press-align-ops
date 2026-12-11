"""Contracts for the clean-sample sufficiency gate deciding update / stage / hold."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping


# Machine-readable action codes used in WAL disposition records and API responses.
ACTION_UPDATE = "update"
ACTION_STAGE = "stage"
ACTION_HOLD = "hold"


@dataclass(frozen=True)
class SampleGateConfig:
    """Thresholds controlling when clean samples may move the formal weights."""

    min_update_samples: int = 8
    max_single_bay_fraction: float = 0.75
    auto_flush_when_sufficient: bool = True

    def __post_init__(self) -> None:
        if self.min_update_samples <= 0:
            raise ValueError("min_update_samples must be positive")
        if not (0.0 < self.max_single_bay_fraction <= 1.0):
            raise ValueError("max_single_bay_fraction must lie in (0.0, 1.0]")


@dataclass(frozen=True)
class GateInput:
    """Bay-level clean (post-quarantine) sample counts presented to the gate."""

    clean_sample_count: int
    clean_bay_counts: Mapping[str, int]
    staged_sample_count: int = 0
    staged_bay_counts: Mapping[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.clean_sample_count < 0 or self.staged_sample_count < 0:
            raise ValueError("sample counts must be non-negative")
        counted = sum(int(n) for n in self.clean_bay_counts.values())
        if counted != self.clean_sample_count:
            raise ValueError(
                f"clean_bay_counts sum {counted} != clean_sample_count {self.clean_sample_count}"
            )
        staged_counted = sum(int(n) for n in self.staged_bay_counts.values())
        if staged_counted != self.staged_sample_count:
            raise ValueError(
                f"staged_bay_counts sum {staged_counted} != staged_sample_count {self.staged_sample_count}"
            )
        if any(int(n) < 0 for n in self.clean_bay_counts.values()):
            raise ValueError("bay counts must be non-negative")


@dataclass(frozen=True)
class GateDecision:
    """Explainable sufficiency verdict; ``reasons`` are stable machine-readable codes."""

    action: str
    clean_sample_count: int
    eligible_bay_count: int
    dominant_bay: str | None
    dominant_bay_fraction: float
    staged_sample_count: int
    projected_sample_count: int
    threshold: int
    reasons: tuple[str, ...] = field(default_factory=tuple)
    rationale: str = ""

    def to_dict(self) -> dict[str, object]:
        return {
            "action": self.action,
            "clean_sample_count": self.clean_sample_count,
            "eligible_bay_count": self.eligible_bay_count,
            "dominant_bay": self.dominant_bay,
            "dominant_bay_fraction": round(self.dominant_bay_fraction, 6),
            "staged_sample_count": self.staged_sample_count,
            "projected_sample_count": self.projected_sample_count,
            "min_update_samples": self.threshold,
            "reasons": list(self.reasons),
            "rationale": self.rationale,
        }
