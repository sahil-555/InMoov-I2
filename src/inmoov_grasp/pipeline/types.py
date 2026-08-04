"""Pipeline data contracts — the per-episode result the orchestrator produces and
the evaluator consumes.

One ``EpisodeResult`` summarises a single perceive -> reason -> execute -> verify
attempt on one scene, with everything the eval metrics need (success, retries,
failure mode, per-stage latency, detection bookkeeping).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..grasp.types import GraspPose


# Canonical failure-mode vocabulary (eval groups failures by these).
FAILURE_MODES = (
    "none",            # success
    "not_detected",    # perception found no object
    "infeasible",      # grasp reasoning rejected the object (out of envelope/reach)
    "no_contact",      # fingers closed but never contacted the object
    "slipped",         # contacted then lost during lift/verify
    "exhausted",       # retries used up without success
)


@dataclass
class StageTiming:
    name: str
    ms: float


@dataclass
class EpisodeResult:
    success: bool
    failure_mode: str = "none"
    grasp_attempted: bool = False
    n_retries: int = 0
    n_detections: int = 0
    contacts: int = 0
    latency_ms: float = 0.0
    grasp: GraspPose | None = None
    stages: list[StageTiming] = field(default_factory=list)
    servo_commands: list[tuple[int, int]] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.failure_mode not in FAILURE_MODES:
            raise ValueError(f"unknown failure_mode {self.failure_mode!r}; "
                             f"allowed: {FAILURE_MODES}")

    def add_stage(self, name: str, ms: float) -> None:
        self.stages.append(StageTiming(name, ms))
        self.latency_ms += ms

    def to_dict(self) -> dict:
        return {
            "success": self.success,
            "failure_mode": self.failure_mode,
            "grasp_attempted": self.grasp_attempted,
            "n_retries": self.n_retries,
            "n_detections": self.n_detections,
            "contacts": self.contacts,
            "latency_ms": round(self.latency_ms, 3),
            "stages": [{"name": s.name, "ms": round(s.ms, 3)} for s in self.stages],
            "n_servo_commands": len(self.servo_commands),
            "meta": self.meta,
        }
