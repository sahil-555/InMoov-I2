"""Joint-angle <-> servo-PWM mapping with joint-limit + mechanical-slack clamps.

InMoov fingers are tendon-driven through printed parts with backlash (proposal
Appendix B). `slack_rad` trims a margin off each end of travel so calibrated
closing thresholds stay conservative and the hand never commands past safe limits.
Pure Python; calibrated values per finger live in configs/ later.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ServoCal:
    angle_min: float            # rad, joint angle at pwm_min
    angle_max: float            # rad, joint angle at pwm_max
    pwm_min: int = 500          # microseconds
    pwm_max: int = 2500         # microseconds
    invert: bool = False
    slack_rad: float = 0.0      # safety margin trimmed from each travel end

    @property
    def lo(self) -> float:
        return self.angle_min + self.slack_rad

    @property
    def hi(self) -> float:
        return self.angle_max - self.slack_rad


def angle_to_pwm(cal: ServoCal, angle: float) -> int:
    span = cal.angle_max - cal.angle_min
    if span == 0:
        raise ValueError("ServoCal angle span is zero")
    a = max(cal.lo, min(cal.hi, angle))
    t = (a - cal.angle_min) / span
    if cal.invert:
        t = 1.0 - t
    return int(round(cal.pwm_min + t * (cal.pwm_max - cal.pwm_min)))


def pwm_to_angle(cal: ServoCal, pwm: int) -> float:
    pwm_span = cal.pwm_max - cal.pwm_min
    if pwm_span == 0:
        raise ValueError("ServoCal pwm span is zero")
    t = (pwm - cal.pwm_min) / pwm_span
    if cal.invert:
        t = 1.0 - t
    return cal.angle_min + t * (cal.angle_max - cal.angle_min)
