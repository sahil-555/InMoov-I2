import numpy as np

from inmoov_grasp.grasp.analytic import (grasp_from_detection, load_feasibility,
                                         plan_grasp, primitive_of,
                                         synthesize_grasp)
from inmoov_grasp.grasp.types import GraspPose
from inmoov_grasp.perception.types import Detection, PerceptionResult
from inmoov_grasp.sim.grasp_sampler import GRASP_MAX_HALF


def test_synthesize_feasible_midsize_box():
    g = synthesize_grasp("box", (0.011, 0.011, 0.011), (0.0, 0.05, 0.0))
    assert isinstance(g, GraspPose)
    assert g.feasible is True
    assert 0.5 <= g.closure <= 1.0
    assert 0.0 < g.score <= 1.0
    assert g.primitive == "box"


def test_synthesize_infeasible_when_too_big():
    g = synthesize_grasp("box", (0.05, 0.05, 0.05), (0.0, 0.05, 0.0))
    assert g.feasible is False
    assert g.score < 0.3              # gated down when infeasible


def test_smaller_object_needs_more_closure():
    small = synthesize_grasp("box", (0.005, 0.005, 0.005), (0, 0.05, 0))
    big = synthesize_grasp("box", (0.017, 0.017, 0.017), (0, 0.05, 0))
    assert small.closure >= big.closure


def test_primitive_of():
    assert primitive_of("Sphere") == "sphere"
    assert primitive_of("mug") == "unknown"


def test_grasp_from_detection_feasible_by_size_not_camera_frame():
    # regression: a graspable-size object (half ~12mm) must be feasible on the
    # analytic-only path; camera-frame depth must NOT leak into the workspace check.
    graspable = np.random.default_rng(0).uniform(-0.012, 0.012, (300, 3)).astype("float32")
    det = Detection("box", 1.0, (60, 50, 90, 80), points=graspable,
                    features=np.zeros(7, "float32"))
    assert grasp_from_detection(det).feasible is True
    toobig = np.random.default_rng(1).uniform(-0.04, 0.04, (300, 3)).astype("float32")
    detb = Detection("box", 1.0, (10, 10, 150, 150), points=toobig,
                     features=np.zeros(7, "float32"))
    assert grasp_from_detection(detb).feasible is False


def test_grasp_from_detection_uses_points():
    pts = np.random.default_rng(0).uniform(-0.01, 0.01, (200, 3)).astype("float32")
    det = Detection("box", 1.0, (10, 10, 30, 30), points=pts,
                    features=np.zeros(7, "float32"))
    g = grasp_from_detection(det)
    assert isinstance(g, GraspPose)
    assert g.width > 0


def test_plan_grasp_none_without_detections():
    pr = PerceptionResult(rgb=np.zeros((4, 4, 3)), depth=np.zeros((4, 4)))
    assert plan_grasp(pr) is None


def test_plan_grasp_with_trained_model_if_present():
    """If the Phase-4 checkpoint exists, plan_grasp returns a learned score."""
    bundle = load_feasibility()
    feats = np.array([0.012, 0.5, 0.52, 0.1, 0.12, 0.45, 1.0], dtype="float32")
    det = Detection("box", 1.0, (60, 50, 90, 80), features=feats,
                    points=np.random.default_rng(1).uniform(-0.01, 0.01, (50, 3)).astype("float32"))
    pr = PerceptionResult(rgb=np.zeros((120, 160, 3)), depth=np.zeros((120, 160)),
                          detections=[det])
    g = plan_grasp(pr, feas_model=bundle)
    assert g is not None
    assert 0.0 <= g.score <= 1.0
