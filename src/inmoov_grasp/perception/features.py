"""Canonical perception feature extractor — the single source of truth for the 7-d
vector the v1 grasp-feasibility MLP consumes.

The vector encodes apparent size / position / height of an object from its instance
mask + depth image (exactly what SAM2 mask + Depth-Anything depth yield on real
hardware, and what the MuJoCo seg+depth render yields in sim):

    [area_frac, centroid_x, centroid_y, bbox_w, bbox_h, mean_depth/scale, visible]

``sim.dataset`` (training-data generation) and the live ``SimPerceiver`` both call
``extract_features`` so the model never sees a different feature distribution at
train vs inference time.
"""
from __future__ import annotations

import numpy as np

DEPTH_SCALE = 0.5   # m — fixed normaliser so depth is comparable across samples
MIN_AREA = 5        # px — below this the object is treated as not visible
FEATURE_DIM = 7


def extract_features(mask: np.ndarray, depth: np.ndarray,
                     depth_scale: float = DEPTH_SCALE,
                     min_area: int = MIN_AREA) -> tuple[np.ndarray, bool]:
    """Return ``(features[7], visible)`` for a single object given its boolean mask
    and the frame's metric depth image (same HxW)."""
    mask = np.asarray(mask, dtype=bool)
    depth = np.asarray(depth, dtype="float32")
    h, w = mask.shape
    area = int(mask.sum())
    if area >= min_area:
        ys, xs = np.where(mask)
        feats = [
            area / (h * w),
            xs.mean() / w,
            ys.mean() / h,
            (xs.max() - xs.min() + 1) / w,
            (ys.max() - ys.min() + 1) / h,
            float(depth[mask].mean()) / depth_scale,
            1.0,
        ]
        return np.array(feats, dtype="float32"), True
    return np.array([0.0, 0.5, 0.5, 0.0, 0.0, 0.0, 0.0], dtype="float32"), False


def mask_from_seg(seg: np.ndarray, obj_id: int) -> np.ndarray:
    """Boolean instance mask for ``obj_id`` from a MuJoCo segmentation image."""
    return np.asarray(seg) == obj_id


def bbox_from_mask(mask: np.ndarray) -> tuple[int, int, int, int]:
    """Inclusive pixel bbox (x0, y0, x1, y1) for a boolean mask; zeros if empty."""
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        return (0, 0, 0, 0)
    ys, xs = np.where(mask)
    return (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
