import numpy as np

from inmoov_grasp.perception.roi import (cloud_centroid, cloud_extent, crop,
                                         expand_bbox, object_points)
from inmoov_grasp.perception.types import Intrinsics


def test_object_points_deprojects_masked_pixels():
    intr = Intrinsics(100, 100, 80, 60, 160, 120)
    depth = np.zeros((120, 160), dtype="float32")
    depth[60, 80] = 0.4
    depth[61, 81] = 0.4
    mask = np.zeros((120, 160), dtype=bool)
    mask[60, 80] = True
    pts = object_points(depth, mask, intr)
    assert pts.shape == (1, 3)          # only masked pixel
    np.testing.assert_allclose(pts[0], [0.0, 0.0, 0.4], atol=1e-6)


def test_crop_and_expand():
    img = np.arange(100).reshape(10, 10)
    assert crop(img, (2, 3, 4, 5)).shape == (3, 3)
    assert expand_bbox((5, 5, 6, 6), 3, 10, 10) == (2, 2, 9, 9)


def test_centroid_and_extent():
    pts = np.array([[0, 0, 1], [2, 0, 1], [0, 4, 3]], dtype="float32")
    np.testing.assert_allclose(cloud_centroid(pts), pts.mean(0))
    np.testing.assert_allclose(cloud_extent(pts), [2, 4, 2])
    assert cloud_centroid(np.empty((0, 3))).tolist() == [0, 0, 0]
