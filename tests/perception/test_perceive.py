import mujoco
import numpy as np

from inmoov_grasp.perception.perceive import SimPerceiver, object_geom_ids
from inmoov_grasp.perception.types import PerceptionResult
from inmoov_grasp.sim.scene import make_scene


def test_sim_perceiver_detects_visible_object():
    m = make_scene(shape="box", size=(0.012, 0.012, 0.012), pos=(0.0, 0.045, 0.06))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    sp = SimPerceiver(m, width=160, height=120)
    pr = sp.perceive(d)
    assert isinstance(pr, PerceptionResult)
    assert pr.depth.shape == (120, 160)
    assert pr.intrinsics is not None and pr.intrinsics.fx > 0
    assert len(pr.detections) >= 1
    det = pr.primary
    assert det.features.shape == (7,) and det.features[-1] == 1.0
    assert det.points is not None and len(det.points) > 0
    # object is in front of the camera (positive metric depth)
    assert det.points[:, 2].mean() > 0


def test_object_geom_ids_found():
    m = make_scene()
    assert len(object_geom_ids(m)) >= 1
