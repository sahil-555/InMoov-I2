"""The controller must not call a grasp successful when nothing was grasped.

Regression test for a criterion defect: `success` was set from actuator travel
alone (`achieved > 0.05`), so an object the hand never touched -- even one 200 mm
away -- was reported as a successful grasp. That made the end-to-end success rate
measure "did the servos move", which is why the blind `scripted` baseline scored
1.00 on graspable objects.

The field's convention is that a grasp counts only if the object is actually
held; these tests encode the weakest form of that: some hand/object contact must
survive the close.
"""
from __future__ import annotations

from inmoov_grasp.control.controller import GraspController
from inmoov_grasp.grasp.types import GraspPose
from inmoov_grasp.sim.hand_env import HandEnv
from inmoov_grasp.sim.scene import make_scene


def _run(pos, edge_mm=20.0, closure=0.9):
    h = edge_mm / 2000.0
    env = HandEnv.from_model(make_scene(shape="box", size=(h, h, h), pos=pos))
    grasp = GraspPose(closure=closure, wrist=0.0, feasible=True,
                      primitive="power", score=1.0)
    return GraspController(env).execute(grasp)


def test_untouched_object_is_not_a_success():
    """An object far outside the workspace is never grasped, however far the
    fingers travel."""
    r = _run((0.0, 0.20, 0.05))
    assert r.physics_contacts == 0, "precondition: the hand must not reach this object"
    assert r.success is False
    assert r.failure_mode != "none"


def test_out_of_reach_object_is_not_a_success():
    r = _run((0.0, 0.085, 0.03), edge_mm=12.0)
    assert r.physics_contacts == 0
    assert r.success is False


def test_held_object_is_still_a_success():
    """The fix must not suppress genuine grasps: an object inside the measured
    12-50 mm envelope, placed in the workspace, still succeeds."""
    r = _run((0.0, 0.05, 0.0), edge_mm=20.0)
    assert r.physics_contacts >= 1
    assert r.success is True
    assert r.failure_mode == "none"
