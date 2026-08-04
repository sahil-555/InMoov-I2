import mujoco
from inmoov_grasp.sim.scene import make_scene


def test_object_present_and_falls():
    m = make_scene(shape="box", size=(0.015, 0.015, 0.015), pos=(0.0, 0.045, 0.12))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    oid = m.body("object").id
    z0 = float(d.xpos[oid][2])
    for _ in range(400):
        mujoco.mj_step(m, d)
    assert float(d.xpos[oid][2]) < z0
