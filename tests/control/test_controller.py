from inmoov_grasp.control.controller import GraspController, run_grasp
from inmoov_grasp.grasp.analytic import synthesize_grasp
from inmoov_grasp.grasp.types import GraspPose
from inmoov_grasp.sim.hand_env import HandEnv
from inmoov_grasp.sim.scene import make_scene


def test_feasible_grasp_succeeds_closed_loop():
    m = make_scene(shape="box", size=(0.012, 0.012, 0.012), pos=(0.0, 0.05, 0.0))
    g = synthesize_grasp("box", (0.012, 0.012, 0.012), (0.0, 0.05, 0.0))
    assert g.feasible
    r = run_grasp(m, g)
    assert r.success and r.failure_mode == "none"
    assert r.achieved_closure > 0.05
    assert len(r.servo_commands) == 6
    assert "pregrasp" in r.states and "verify" in r.states
    assert r.n_retries == 0


def test_infeasible_grasp_short_circuits():
    m = make_scene(shape="box", size=(0.05, 0.05, 0.05), pos=(0.0, 0.05, 0.0))
    g = GraspPose(closure=0.8, feasible=False)
    r = run_grasp(m, g)
    assert r.success is False
    assert r.failure_mode == "infeasible"
    assert r.achieved_closure == 0.0


def test_contact_cutoff_on_blocked_finger():
    # force a feasible attempt on a too-big object: fingers seat -> contact cutoff
    m = make_scene(shape="box", size=(0.05, 0.05, 0.05), pos=(0.0, 0.05, 0.0))
    g = GraspPose(closure=1.0, feasible=True)
    env = HandEnv.from_model(m)
    r = GraspController(env).execute(g)
    assert r.contact_detected is True          # fingers seated -> contact detected
    assert r.achieved_closure < 1.0            # stopped before full close


def test_result_is_serialisable_fields():
    m = make_scene()
    g = synthesize_grasp("box", (0.012, 0.012, 0.012), (0.0, 0.05, 0.0))
    r = run_grasp(m, g)
    assert isinstance(r.physics_contacts, int)
    assert set(("primitive", "score")).issubset(r.meta)
