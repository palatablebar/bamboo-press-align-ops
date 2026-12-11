"""Pure deterministic sample-sufficiency gate: update formal weights, stage, or hold."""

from __future__ import annotations

from bamboo_press_align.sample_gate.contracts import (
    ACTION_HOLD,
    ACTION_STAGE,
    ACTION_UPDATE,
    GateDecision,
    GateInput,
    SampleGateConfig,
)


class SampleSufficiencyGate:
    """Decides whether clean (non-quarantined) samples may step the formal weights.

    The gate never touches model state itself; it returns an explainable verdict that
    the pipeline enforces. Keeping it pure makes the update/stage/hold policy unit-testable
    and independent of the SQLite ledger.
    """

    def __init__(self, config: SampleGateConfig | None = None) -> None:
        self._config = config or SampleGateConfig()

    @property
    def config(self) -> SampleGateConfig:
        return self._config

    def evaluate(self, gate_input: GateInput) -> GateDecision:
        cfg = self._config
        clean_n = gate_input.clean_sample_count
        staged_n = gate_input.staged_sample_count
        projected = staged_n + clean_n

        # Dominance is judged over the COMBINED pool (staged + new) because that is the exact
        # set whose fixed-point gradient will step the weights on an update/flush.
        staged_bay_counts = gate_input.staged_bay_counts
        pool_bay_counts: dict[str, int] = {
            bay: int(n) for bay, n in staged_bay_counts.items()
        }
        for bay, n in gate_input.clean_bay_counts.items():
            pool_bay_counts[bay] = pool_bay_counts.get(bay, 0) + int(n)

        bay_counts = {bay: n for bay, n in gate_input.clean_bay_counts.items() if n > 0}
        eligible_bays = len(pool_bay_counts)
        if pool_bay_counts and projected > 0:
            dominant_bay = max(sorted(pool_bay_counts), key=lambda b: pool_bay_counts[b])
            dominant_fraction = float(pool_bay_counts[dominant_bay]) / float(projected)
        else:
            dominant_bay, dominant_fraction = None, 0.0

        # 1) No clean samples survived intake + quarantine: nothing may move the weights.
        if clean_n <= 0:
            return GateDecision(
                action=ACTION_HOLD,
                clean_sample_count=0,
                eligible_bay_count=0,
                dominant_bay=None,
                dominant_bay_fraction=0.0,
                staged_sample_count=staged_n,
                projected_sample_count=staged_n,
                threshold=cfg.min_update_samples,
                reasons=("no_clean_samples",),
                rationale=(
                    "All readings were masked or sourced from quarantined press bays; "
                    "the batch is held without stepping formal weights."
                ),
            )

        # 2) Even after merging previously staged samples the pool is below the floor.
        if projected < cfg.min_update_samples:
            return GateDecision(
                action=ACTION_STAGE,
                clean_sample_count=clean_n,
                eligible_bay_count=eligible_bays,
                dominant_bay=dominant_bay,
                dominant_bay_fraction=dominant_fraction,
                staged_sample_count=staged_n,
                projected_sample_count=projected,
                threshold=cfg.min_update_samples,
                reasons=("below_min_update_samples",),
                rationale=(
                    f"Only {projected} clean samples would be available "
                    f"({staged_n} staged + {clean_n} new); the minimum for a formal "
                    f"update is {cfg.min_update_samples}. Samples are staged so "
                    "production keeps flowing without a high-variance weight step."
                ),
            )

        # 3) Enough in total, but a single good bay would dominate the gradient.
        if dominant_fraction > cfg.max_single_bay_fraction:
            return GateDecision(
                action=ACTION_STAGE,
                clean_sample_count=clean_n,
                eligible_bay_count=eligible_bays,
                dominant_bay=dominant_bay,
                dominant_bay_fraction=dominant_fraction,
                staged_sample_count=staged_n,
                projected_sample_count=projected,
                threshold=cfg.min_update_samples,
                reasons=("single_bay_dominated",),
                rationale=(
                    f"Bay {dominant_bay} supplies {dominant_fraction:.0%} of the clean "
                    f"samples, above the {cfg.max_single_bay_fraction:.0%} single-bay cap. "
                    "Updating now would over-fit one press bay; the batch is staged until "
                    "other healthy bays broaden the pool."
                ),
            )

        # 4) Sufficient, multi-bay, representative pool: safe to step the formal weights.
        return GateDecision(
            action=ACTION_UPDATE,
            clean_sample_count=clean_n,
            eligible_bay_count=eligible_bays,
            dominant_bay=dominant_bay,
            dominant_bay_fraction=dominant_fraction,
            staged_sample_count=staged_n,
            projected_sample_count=projected,
            threshold=cfg.min_update_samples,
            reasons=("sufficient_clean_samples", "multi_bay_representation"),
            rationale=(
                f"{projected} clean samples across {eligible_bays} healthy bay(s) clear "
                f"the minimum of {cfg.min_update_samples} and the single-bay cap; the "
                "formal weights are updated once from the combined fixed-point pool."
            ),
        )
