"""Public interface for the clean-sample sufficiency decision gate."""

from bamboo_press_align.sample_gate.contracts import (
    ACTION_HOLD,
    ACTION_STAGE,
    ACTION_UPDATE,
    GateDecision,
    GateInput,
    SampleGateConfig,
)
from bamboo_press_align.sample_gate.service import SampleSufficiencyGate

__all__ = [
    "ACTION_HOLD",
    "ACTION_STAGE",
    "ACTION_UPDATE",
    "GateDecision",
    "GateInput",
    "SampleGateConfig",
    "SampleSufficiencyGate",
]
