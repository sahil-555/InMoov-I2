"""Grasp-quality score — proposal Eq. 4.

    Q = w_align * alignment + w_contact * contact + w_closure * closure

with default weights from the proposal/plan: alignment 0.5, contact 0.3,
closure 0.15. Each sub-score is expected in [0, 1]; the result is clamped to
[0, sum(weights)]. Pure Python so it tests without the ML stack.
"""
from __future__ import annotations

from dataclasses import dataclass

W_ALIGN = 0.5
W_CONTACT = 0.3
W_CLOSURE = 0.15


@dataclass(frozen=True)
class QualityWeights:
    align: float = W_ALIGN
    contact: float = W_CONTACT
    closure: float = W_CLOSURE

    @property
    def total(self) -> float:
        return self.align + self.contact + self.closure


def _unit(x: float) -> float:
    return max(0.0, min(1.0, x))


def grasp_quality(alignment: float, contact: float, closure: float,
                  weights: QualityWeights = QualityWeights()) -> float:
    """Weighted grasp-quality score. Inputs clamped to [0,1] before weighting."""
    return (weights.align * _unit(alignment)
            + weights.contact * _unit(contact)
            + weights.closure * _unit(closure))
