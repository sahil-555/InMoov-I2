import numpy as np
import pytest

from inmoov_grasp.sensing.camera import calibrate_intrinsics, intrinsics_from_config
from inmoov_grasp.sensing.depth import (DepthEstimator, to_metric_from_plane,
                                        to_metric_from_reference)


def test_intrinsics_from_config_none_when_uncalibrated():
    # shipped configs/camera.yaml has null intrinsics
    assert intrinsics_from_config() is None


def test_calibrate_returns_none_without_boards():
    blanks = [np.zeros((48, 64, 3), dtype="uint8") for _ in range(4)]
    intr, err = calibrate_intrinsics(blanks)
    assert intr is None and err is None


def test_depth_estimator_gated_without_weights():
    de = DepthEstimator(model_path=None)
    assert de.available() is False
    with pytest.raises(RuntimeError):
        de.predict(np.zeros((8, 8, 3), dtype="uint8"))


def test_to_metric_from_plane_scales():
    rel = np.array([[1.0, 2.0], [3.0, 4.0]], dtype="float32")
    plane = np.array([[True, True], [False, False]])   # median over plane = 1.5
    metric = to_metric_from_plane(rel, plane, table_distance_m=0.6)
    assert abs(float(np.median(metric[plane])) - 0.6) < 1e-5


def test_to_metric_from_reference():
    rel = np.array([2.0, 4.0], dtype="float32")
    m = to_metric_from_reference(rel, ref_rel=2.0, ref_metric_m=0.5)
    np.testing.assert_allclose(m, [0.5, 1.0])
    with pytest.raises(ValueError):
        to_metric_from_reference(rel, 0.0, 0.5)
