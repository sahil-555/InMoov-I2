"""RGB-D fusion + table-plane removal (Open3D).

Turns an aligned RGB + metric-depth pair into a coloured point cloud and strips the
dominant supporting plane (the table) by RANSAC, leaving the object points the grasp
reasoner works on. Open3D is imported lazily so the package imports without it.
"""
from __future__ import annotations

import numpy as np

from ..perception.types import Intrinsics


def make_point_cloud(rgb: np.ndarray, depth: np.ndarray, intrinsics: Intrinsics):
    """Fuse RGB + depth into an Open3D coloured point cloud (camera frame).

    Returns an ``open3d.geometry.PointCloud``. Zero-depth pixels are dropped.
    """
    import open3d as o3d

    valid = np.asarray(depth, dtype="float32") > 0
    pts = intrinsics.deproject(depth, mask=valid)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts.astype("float64"))
    if rgb is not None:
        cols = np.asarray(rgb, dtype="float32")
        if cols.max() > 1.0:
            cols = cols / 255.0
        pcd.colors = o3d.utility.Vector3dVector(cols[valid].astype("float64"))
    return pcd


def segment_plane(points: np.ndarray, distance_threshold: float = 0.005,
                  ransac_n: int = 3, num_iterations: int = 200,
                  seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """RANSAC dominant-plane fit on an (N,3) array.

    Returns ``(plane_model[4], inlier_mask[N] bool)`` where plane_model is
    ``[a,b,c,d]`` for ``a x + b y + c z + d = 0``.
    """
    import open3d as o3d

    points = np.asarray(points, dtype="float64")
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    try:
        model, inliers = pcd.segment_plane(
            distance_threshold=distance_threshold, ransac_n=ransac_n,
            num_iterations=num_iterations, probability=0.999)
    except TypeError:  # older Open3D without the probability/seed kwargs
        model, inliers = pcd.segment_plane(distance_threshold, ransac_n, num_iterations)
    mask = np.zeros(len(points), dtype=bool)
    mask[np.asarray(inliers, dtype=int)] = True
    return np.asarray(model, dtype="float32"), mask


def remove_table_plane(points: np.ndarray, distance_threshold: float = 0.005,
                       min_points: int = 10) -> dict:
    """Strip the dominant plane from an (N,3) cloud.

    Returns ``{"object": (M,3), "plane": (K,3), "plane_model": [4],
    "n_object": M, "n_plane": K}``. With too few points to fit a plane the input
    is returned unchanged as the object cloud.
    """
    points = np.asarray(points, dtype="float32")
    if len(points) < max(min_points, 3):
        return {"object": points, "plane": np.empty((0, 3), "float32"),
                "plane_model": np.zeros(4, "float32"),
                "n_object": len(points), "n_plane": 0}
    model, inliers = segment_plane(points, distance_threshold=distance_threshold)
    obj = points[~inliers]
    plane = points[inliers]
    return {"object": obj, "plane": plane, "plane_model": model,
            "n_object": int(len(obj)), "n_plane": int(len(plane))}
