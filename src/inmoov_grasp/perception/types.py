"""Perception data contracts — the fixed vocabulary every perception backend speaks.

Both the in-sim perceiver (consumes MuJoCo render channels: seg + depth + true
poses) and the real perceiver (YOLOv8 + SAM2 + Depth-Anything, weight-gated) emit
the SAME ``PerceptionResult`` so the grasp/control/eval layers never know or care
which backend produced it. This is what lets the closed loop run fully offline in
sim and stay hardware/cloud-ready unchanged.

Pure dataclasses + numpy; no torch/mujoco import at module load (mujoco is imported
lazily only inside ``Intrinsics.from_mujoco``).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class Intrinsics:
    """Pinhole camera intrinsics (pixels)."""
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int

    @classmethod
    def from_mujoco(cls, model, camera: str, width: int, height: int) -> "Intrinsics":
        """Derive intrinsics from a MuJoCo camera's vertical FOV (square pixels)."""
        import math

        import mujoco

        cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera)
        if cam_id < 0:
            raise KeyError(f"camera {camera!r} not in model")
        fovy = float(model.cam_fovy[cam_id])  # degrees, vertical
        fy = (height / 2.0) / math.tan(math.radians(fovy) / 2.0)
        fx = fy  # square pixels
        return cls(fx=fx, fy=fy, cx=width / 2.0, cy=height / 2.0,
                   width=width, height=height)

    def deproject(self, depth: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        """Back-project a depth image to an (N,3) point cloud in the camera frame.

        Pinhole model: X=(u-cx)*z/fx, Y=(v-cy)*z/fy, Z=z. Points with z<=0 (or
        outside ``mask``) are dropped. Camera convention: +x right, +y down, +z
        forward (into the scene), matching MuJoCo's metric depth buffer.
        """
        depth = np.asarray(depth, dtype="float32")
        h, w = depth.shape
        us, vs = np.meshgrid(np.arange(w), np.arange(h))
        valid = depth > 0
        if mask is not None:
            valid &= mask.astype(bool)
        z = depth[valid]
        u = us[valid].astype("float32")
        v = vs[valid].astype("float32")
        x = (u - self.cx) * z / self.fx
        y = (v - self.cy) * z / self.fy
        return np.stack([x, y, z], axis=-1).astype("float32")


@dataclass
class Detection:
    """One detected object instance.

    ``features`` is the canonical 7-d perception feature vector (see
    ``perception.features.extract_features``) that the v1 feasibility MLP consumes,
    so a Detection plugs straight into the trained grasp head.
    """
    label: str
    score: float
    bbox: tuple[int, int, int, int]          # x0, y0, x1, y1 (pixels, inclusive box)
    obj_id: int = -1                         # MuJoCo seg id when known, else -1
    mask: np.ndarray | None = None           # bool HxW instance mask
    features: np.ndarray | None = None       # 7-d feature vector (float32)
    points: np.ndarray | None = None         # (N,3) per-object cloud, camera frame

    @property
    def center(self) -> tuple[float, float]:
        x0, y0, x1, y1 = self.bbox
        return ((x0 + x1) / 2.0, (y0 + y1) / 2.0)

    @property
    def area(self) -> int:
        x0, y0, x1, y1 = self.bbox
        return max(0, x1 - x0) * max(0, y1 - y0)


@dataclass
class PerceptionResult:
    """Everything one perception pass yields about a frame."""
    rgb: np.ndarray
    depth: np.ndarray
    detections: list[Detection] = field(default_factory=list)
    intrinsics: Intrinsics | None = None

    @property
    def primary(self) -> Detection | None:
        """The most salient detection (largest apparent area), or None."""
        if not self.detections:
            return None
        return max(self.detections, key=lambda d: d.area)
