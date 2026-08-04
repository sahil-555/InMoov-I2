"""Grasp-reasoning data contract — the GraspPose every grasp backend emits and the
controller consumes.

Backends: ``grasp.analytic`` (shape-primitive synthesis, the proposal's guaranteed
path), ``grasp.synth_net`` (learned PointNet-style regressor), and
``grasp.affordance_nim`` (VLM affordance hint). All return a ``GraspPose`` so the
FSM controller is backend-agnostic.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GraspPose:
    """A commanded grasp for the InMoov i2 hand, in the hand/palm frame.

    closure  : target finger-flex fraction in [0,1] (maps to tendon pull / servo PWM).
    wrist    : wrist pitch angle (rad), clamped to WRIST_RANGE by the controller.
    approach : unit approach direction in the palm frame (where the hand reaches from).
    width    : object width estimate (m) — informs closure and contact expectation.
    score    : grasp-quality / feasibility score in [0,1] (higher = better).
    primitive: shape primitive used ('box' | 'sphere' | 'cylinder' | 'unknown').
    feasible : analytic/learned feasibility verdict (cheap pre-filter for the FSM).
    target_name: name of the body to target in simulation (defaults to 'object').
    """
    closure: float
    wrist: float = 0.0
    approach: tuple[float, float, float] = (0.0, 0.0, 1.0)
    width: float = 0.0
    score: float = 0.0
    primitive: str = "unknown"
    feasible: bool = True
    target_name: str = "object"

    def clamped(self) -> "GraspPose":
        """Closure clamped to [0,1]; wrist clamped to the hand's WRIST_RANGE."""
        from ..common.handspec import WRIST_RANGE

        lo, hi = WRIST_RANGE
        return GraspPose(
            closure=max(0.0, min(1.0, self.closure)),
            wrist=max(lo, min(hi, self.wrist)),
            approach=self.approach,
            width=self.width,
            score=self.score,
            primitive=self.primitive,
            feasible=self.feasible,
            target_name=self.target_name,
        )
