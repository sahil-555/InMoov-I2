"""The three proposal baselines + the full system, as configured pipelines.

All share one orchestrator (``pipeline.run.GraspPipeline``) so the comparison is
apples-to-apples — only the named capability differs:

- ``scripted``          : no perception, no reasoning — close on every object.
- ``detect_only``       : perception, but no grasp-feasibility reasoning.
- ``pose_no_feedback``  : full perception + reasoning, but open-loop close (no cutoff).
- ``full``              : the proposed closed-loop system (+ learned feasibility).
"""
from __future__ import annotations

from ..pipeline.run import GraspPipeline


def scripted_pipeline(**kw) -> GraspPipeline:
    return GraspPipeline(perceive=False, reason=False, closed_loop=True, **kw)


def detect_only_pipeline(**kw) -> GraspPipeline:
    return GraspPipeline(perceive=True, reason=False, closed_loop=True, **kw)


def pose_no_feedback_pipeline(feas_model=None, **kw) -> GraspPipeline:
    return GraspPipeline(feas_model=feas_model, perceive=True, reason=True,
                         closed_loop=False, **kw)


def full_pipeline(feas_model=None, **kw) -> GraspPipeline:
    return GraspPipeline(feas_model=feas_model, perceive=True, reason=True,
                         closed_loop=True, **kw)


def build_systems(feas_model=None) -> dict[str, GraspPipeline]:
    """Name -> pipeline for the full comparison (full system first)."""
    return {
        "full": full_pipeline(feas_model),
        "scripted": scripted_pipeline(),
        "detect_only": detect_only_pipeline(),
        "pose_no_feedback": pose_no_feedback_pipeline(feas_model),
    }
