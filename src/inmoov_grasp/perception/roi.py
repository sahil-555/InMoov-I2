"""ROI helpers: crop a region of interest and back-project it to a per-object
point cloud (camera frame), using the fixed camera ``Intrinsics``.

Pure numpy (deprojection lives on ``Intrinsics``); Open3D is only needed for the
downstream table-plane removal in ``sensing.rgbd``.
"""
from __future__ import annotations

import numpy as np

from .types import Intrinsics


def expand_bbox(bbox: tuple[int, int, int, int], margin: int,
                width: int, height: int) -> tuple[int, int, int, int]:
    """Grow a bbox by ``margin`` px, clamped to the image bounds."""
    x0, y0, x1, y1 = bbox
    return (max(0, x0 - margin), max(0, y0 - margin),
            min(width - 1, x1 + margin), min(height - 1, y1 + margin))


def crop(img: np.ndarray, bbox: tuple[int, int, int, int]) -> np.ndarray:
    """Crop an HxW(xC) image to an inclusive pixel bbox."""
    x0, y0, x1, y1 = bbox
    return img[y0:y1 + 1, x0:x1 + 1]


def object_points(depth: np.ndarray, mask: np.ndarray,
                  intrinsics: Intrinsics) -> np.ndarray:
    """Back-project the masked pixels of ``depth`` to an (N,3) cloud (camera frame).
    Drops zero/negative depth automatically (see ``Intrinsics.deproject``)."""
    return intrinsics.deproject(depth, mask=mask)


def cloud_centroid(points: np.ndarray) -> np.ndarray:
    """Centroid of an (N,3) cloud; zeros for an empty cloud."""
    points = np.asarray(points, dtype="float32")
    if points.size == 0:
        return np.zeros(3, dtype="float32")
    return points.mean(axis=0)


def cloud_extent(points: np.ndarray) -> np.ndarray:
    """Axis-aligned bounding-box extent (dx,dy,dz) of an (N,3) cloud; zeros if empty.
    A cheap object-size estimate for grasp-width reasoning."""
    points = np.asarray(points, dtype="float32")
    if points.size == 0:
        return np.zeros(3, dtype="float32")
    return points.max(axis=0) - points.min(axis=0)
