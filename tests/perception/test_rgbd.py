import numpy as np

from inmoov_grasp.perception.types import Intrinsics
from inmoov_grasp.sensing.rgbd import (make_point_cloud, remove_table_plane,
                                       segment_plane)


def _plane_plus_blob(seed=0):
    rng = np.random.default_rng(seed)
    # z=0 table plane (400 pts) + a raised blob at z~0.05 (60 pts)
    plane = np.column_stack([rng.uniform(-0.1, 0.1, 400),
                             rng.uniform(-0.1, 0.1, 400),
                             rng.normal(0.0, 0.0005, 400)])
    blob = np.column_stack([rng.uniform(-0.01, 0.01, 60),
                            rng.uniform(-0.01, 0.01, 60),
                            rng.uniform(0.04, 0.06, 60)])
    return np.vstack([plane, blob]).astype("float32")


def test_segment_plane_finds_table():
    pts = _plane_plus_blob()
    model, mask = segment_plane(pts, distance_threshold=0.005)
    assert model.shape == (4,)
    assert mask.sum() >= 350           # most plane pts are inliers


def test_remove_table_plane_leaves_object():
    pts = _plane_plus_blob()
    out = remove_table_plane(pts, distance_threshold=0.005)
    assert out["n_object"] >= 40        # blob survives
    assert out["n_plane"] >= 350        # plane removed
    assert out["object"][:, 2].mean() > 0.02   # object sits above the table


def test_remove_table_plane_handles_tiny_cloud():
    out = remove_table_plane(np.zeros((2, 3), "float32"))
    assert out["n_object"] == 2 and out["n_plane"] == 0


def test_make_point_cloud_colours():
    intr = Intrinsics(100, 100, 8, 6, 16, 12)
    depth = np.full((12, 16), 0.3, dtype="float32")
    rgb = np.full((12, 16, 3), 128, dtype="uint8")
    pcd = make_point_cloud(rgb, depth, intr)
    assert len(pcd.points) == 16 * 12
    assert len(pcd.colors) == 16 * 12
