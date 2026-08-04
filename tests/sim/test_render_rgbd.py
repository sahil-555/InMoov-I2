import mujoco
from inmoov_grasp.sim.scene import make_scene
from inmoov_grasp.sim.render_rgbd import render


def test_render_shapes_and_object_visible():
    m = make_scene()
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    out = render(m, d, w=160, h=120)
    assert out["rgb"].shape == (120, 160, 3)
    assert out["depth"].shape == (120, 160)
    assert (out["seg"] >= 0).any()
