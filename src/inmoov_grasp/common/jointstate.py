"""JointState — the shared pose vocabulary used by the sim, the viewer, and control.

A JointState is serialisable to/from the exact JSON the Three.js viewer reads and
the MuJoCo sweep writes, so a pose can round-trip between digital twins:
    {"wrist": 0.0, "fingers": {"index": [0,0,0], "thumb": [0,0,0], ...}}
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field

from .handspec import FINGERS, FINGER_NAMES, clamp_joint, get_finger


@dataclass
class JointState:
    wrist: float = 0.0
    fingers: dict[str, list[float]] = field(default_factory=dict)

    @classmethod
    def zeros(cls) -> "JointState":
        return cls(wrist=0.0, fingers={f.name: [0.0] * f.n_joints for f in FINGERS})

    @classmethod
    def curled(cls, t: float) -> "JointState":
        """Uniform curl pose: t in [0,1] maps each joint to its full range."""
        t = max(0.0, min(1.0, t))
        fingers = {}
        for f in FINGERS:
            fingers[f.name] = [lo + t * (hi - lo) for (lo, hi) in f.joint_limits]
        return cls(wrist=0.0, fingers=fingers)

    def clamped(self) -> "JointState":
        out = JointState(wrist=self.wrist, fingers={})
        for name, angles in self.fingers.items():
            f = get_finger(name)
            out.fingers[name] = [clamp_joint(f, i, a) for i, a in enumerate(angles)]
        return out

    def to_dict(self) -> dict:
        return {"wrist": self.wrist, "fingers": self.fingers}

    @classmethod
    def from_dict(cls, d: dict) -> "JointState":
        return cls(wrist=float(d.get("wrist", 0.0)), fingers={k: list(map(float, v)) for k, v in d.get("fingers", {}).items()})

    def to_json(self, **kw) -> str:
        return json.dumps(self.to_dict(), **kw)

    @classmethod
    def from_json(cls, s: str) -> "JointState":
        return cls.from_dict(json.loads(s))
