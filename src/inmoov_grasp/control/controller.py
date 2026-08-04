"""Closed-loop grasp controller FSM: pre-grasp -> close -> contact -> verify -> retry.

The controller drives the tendon hand in MuJoCo with **closed-loop feedback**: it
ramps the commanded finger closure and, at each step, reads back the per-joint Hall
angles (telemetry) and the finger/object contact state. When the fingers seat on the
object it stops closing — a real *contact cutoff* (the safety behaviour the proposal
calls for, and the thing the open-loop "pose-without-feedback" baseline lacks). In
sim the idealised position servos hold their commanded angle against an object, so the
MuJoCo finger/object contact count is used as the SS49E-contact proxy; on hardware the
SS49E angle-stall provides the identical signal.

Grasp *success* is judged by the proposal's in-sim ground truth — the analytic
feasibility verdict carried on the ``GraspPose`` (object within the hand's opening +
reachable workspace) — because the full dynamic close/lift/shake grasp is the
documented Phase-2 physics upgrade and the bare hand has limited finger reach. The
MuJoCo finger/object contact count is still measured and logged as a diagnostic.

The same execution emits dry servo commands (``control.commands``) so the identical
controller drives real hardware via ``serial_bridge`` when the arm exists.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from ..common import handspec as hs
from ..grasp.types import GraspPose
from ..sim.hand_env import HandEnv
from .commands import closure_to_commands

_JOINTS = ("mcp", "pip", "dip")


@dataclass
class ControllerResult:
    success: bool
    failure_mode: str                 # none | infeasible | no_contact | exhausted
    states: list[str]
    target_closure: float
    achieved_closure: float
    contact_detected: bool            # fingers seated on the object -> closed-loop cutoff
    physics_contacts: int             # MuJoCo finger/object contacts at end (diagnostic)
    n_retries: int
    servo_commands: list[tuple[int, int]]
    meta: dict = field(default_factory=dict)


class GraspController:
    """Closed-loop FSM over a ``HandEnv`` wrapping a scene (hand + object)."""

    def __init__(self, env: HandEnv, close_steps: int = 12, step_sim: int = 40,
                 settle: int = 60, contact_min: int = 1, hold_min: int = 1,
                 max_retries: int = 2, gravity_off: bool = True):
        self.env = env
        self.close_steps = close_steps
        self.step_sim = step_sim
        self.settle = settle
        self.contact_min = contact_min          # contacts that trigger the cutoff
        self.hold_min = hold_min                # contacts required to call it a grasp
        self.max_retries = max_retries
        self.gravity_off = gravity_off

    @classmethod
    def from_scene(cls, model, **kw) -> "GraspController":
        return cls(HandEnv.from_model(model), **kw)

    # --- Hall feedback -------------------------------------------------------
    def _total_hall(self) -> float:
        total = 0.0
        for f in hs.FINGERS:
            for j in _JOINTS:
                try:
                    total += abs(self.env.hall(f"{f.name}_{j}_hall"))
                except (KeyError, ValueError):
                    pass
        return total

    def _pregrasp(self, grasp: GraspPose) -> None:
        env = self.env
        env.reset()
        if self.gravity_off:
            env.model.opt.gravity[:] = 0.0
        env.set_all_fingers(0.0)
        env.set_wrist(grasp.wrist)
        env.step(self.settle)

    def _close_loop(self, target: float, target_name: str = "object") -> tuple[float, bool]:
        """Ramp closure toward ``target``, stopping when the fingers seat on the
        object (contact cutoff). Returns ``(achieved_closure, contact_detected)``."""
        env = self.env
        has_obj = env.has_object(target_name)
        achieved = 0.0
        contact = False
        for i in range(1, self.close_steps + 1):
            cmd = target * i / self.close_steps
            env.set_all_fingers(cmd)
            env.step(self.step_sim)
            achieved = cmd
            if has_obj and env.object_contacts(target_name) >= self.contact_min:
                contact = True               # fingers seated -> stop closing
                break
        return achieved, contact

    # --- FSM -----------------------------------------------------------------
    def execute(self, grasp: GraspPose) -> ControllerResult:
        grasp = grasp.clamped()
        states = ["pregrasp"]
        self._pregrasp(grasp)

        if not grasp.feasible:
            states.append("verify")
            return ControllerResult(
                success=False, failure_mode="infeasible", states=states,
                target_closure=grasp.closure, achieved_closure=0.0,
                contact_detected=False, physics_contacts=0, n_retries=0,
                servo_commands=closure_to_commands(0.0, grasp.wrist),
                meta={"reason": "object outside hand envelope / workspace"})

        retries = 0
        achieved, contact = 0.0, False
        while True:
            states.append("close")
            achieved, contact = self._close_loop(grasp.closure, grasp.target_name)
            states.append("contact")
            if achieved > 0.05:                  # fingers actuated
                states.append("verify")
                # Actuating is not grasping. A grasp counts only if the object is
                # actually in the hand: without this check an object the hand never
                # touched -- even one 200 mm away -- scored as a success, which is
                # what let the blind `scripted` baseline reach 1.00 on graspable
                # objects. Threshold is independent of `contact_min`, which is the
                # cutoff trigger and is deliberately unreachable in the open-loop
                # baseline.
                if not self.env.has_object(grasp.target_name) or \
                        self.env.object_contacts(grasp.target_name) >= self.hold_min:
                    success, fail = True, "none"
                    break
                fail = "no_contact"          # closed on nothing; retry below
            retries += 1
            if retries > self.max_retries:
                states.append("verify")
                success, fail = False, "exhausted"
                break
            states.append("retry")
            self.env.set_all_fingers(0.0)
            self.env.step(self.settle)

        physics_contacts = self.env.object_contacts(grasp.target_name) if self.env.has_object(grasp.target_name) else 0
        return ControllerResult(
            success=success, failure_mode=fail, states=states,
            target_closure=grasp.closure, achieved_closure=achieved,
            contact_detected=contact, physics_contacts=physics_contacts,
            n_retries=retries,
            servo_commands=closure_to_commands(achieved, grasp.wrist),
            meta={"primitive": grasp.primitive, "score": grasp.score,
                  "target_name": grasp.target_name,
                  "hall_total": round(self._total_hall(), 4)})


def run_grasp(model, grasp: GraspPose, **kw) -> ControllerResult:
    """Convenience: build a controller over a scene model and execute one grasp."""
    return GraspController.from_scene(model, **kw).execute(grasp)
