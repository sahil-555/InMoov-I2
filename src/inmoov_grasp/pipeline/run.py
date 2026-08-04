"""Async node-graph orchestrator: perception -> grasp reasoning -> execute -> feedback.

``GraspPipeline`` wires the whole closed loop over one MuJoCo scene and returns an
``EpisodeResult``. Stages are async coroutines (the node graph) timed individually, so
latency is attributed per stage. Configuration flags let the same orchestrator express
the proposal's comparison baselines without a separate codebase:

    perceive=False             -> scripted (no vision; attempt every object)
    reason=False               -> detect-only (vision, but no feasibility reasoning)
    closed_loop=False          -> pose-without-feedback (open-loop close, no cutoff)
    perceive=reason=closed_loop=True (+ feas_model) -> the full proposed system

Ground truth (analytic graspability) is recorded in ``meta`` so the evaluator can
score decisions and end-to-end success.
"""
from __future__ import annotations

import asyncio
import time

import mujoco

from ..control.controller import GraspController
from ..grasp.analytic import grasp_from_detection, plan_grasp
from ..grasp.types import GraspPose
from ..perception.perceive import SimPerceiver
from ..sim.grasp_sampler import analytic_graspable
from ..sim.scene import make_scene
from .types import EpisodeResult

# Closed-loop cutoff is suppressed for the open-loop baseline by an effectively
# unreachable contact threshold (never stops early -> closes to target).
_NO_CUTOFF = 10 ** 9


def sample_scene_params(n: int, seed: int = 0) -> list[dict]:
    """A labelled scene set mirroring the training-data distribution (mix of
    graspable and non-graspable objects across box/sphere/cylinder).

    Delegates to ``sim.scene_sampler`` -- the single source of truth for the
    (shape, size, pos) distribution -- so this eval scene set and the feasibility-MLP
    training set (``sim.dataset.generate``) can never drift apart."""
    from ..sim.scene_sampler import sample_scenes

    return sample_scenes(n, seed=seed)


class GraspPipeline:
    def __init__(self, feas_model=None, *, perceive: bool = True, reason: bool = True,
                 closed_loop: bool = True, fixed_closure: float = 0.7,
                 width: int = 160, height: int = 120, depth_noise: float = 0.0,
                 controller_kw: dict | None = None):
        self.feas_model = feas_model
        self.perceive = perceive
        self.reason = reason
        self.closed_loop = closed_loop
        self.fixed_closure = fixed_closure
        self.width = width
        self.height = height
        self.depth_noise = depth_noise
        self.controller_kw = dict(controller_kw or {})
        if not closed_loop:
            self.controller_kw.setdefault("contact_min", _NO_CUTOFF)

    # --- stages (the node graph) --------------------------------------------
    async def _perceive(self, model, data):
        if not self.perceive:
            return None
        return SimPerceiver(model, width=self.width, height=self.height,
                            depth_noise=self.depth_noise).perceive(data)

    async def _reason(self, perception, target_name: str | None = None) -> GraspPose | None:
        if not self.perceive:                       # scripted: attempt blindly
            return GraspPose(closure=self.fixed_closure, feasible=True, target_name=target_name or "object")
        if perception is None or not perception.detections:
            return None
        if not self.reason:                         # detect-only: attempt if seen
            det = perception.primary if target_name is None else next((d for d in perception.detections if d.label == target_name), None)
            if det is None:
                return None
            return GraspPose(closure=self.fixed_closure, feasible=True,
                             primitive=det.label, target_name=det.label)
        return plan_grasp(perception, feas_model=self.feas_model, target_name=target_name)

    async def _execute(self, model, grasp: GraspPose):
        return GraspController.from_scene(model, **self.controller_kw).execute(grasp)

    # --- episode -------------------------------------------------------------
    async def run_episode_async(self, params: dict) -> EpisodeResult:
        if "objects" in params:
            model = make_scene(objects=params["objects"])
            target_idx = params.get("target_index", 0)
            target = params["objects"][target_idx]
            gt = bool(analytic_graspable(target["size"], target["pos"]))
            target_name = f"object_{target_idx}" if len(params["objects"]) > 1 else "object"
            meta = {
                "shape": target["shape"],
                "size_mm": round(float(max(target["size"])) * 1000, 1),
                "pos": [round(float(x), 4) for x in target["pos"]],
                "multiple_objects": len(params["objects"]),
                "target_name": target_name,
            }
            return await self.run_on_model_async(model, gt, meta, target_name=target_name)
        else:
            model = make_scene(**params)
            gt = bool(analytic_graspable(params["size"], params["pos"]))
            return await self.run_on_model_async(model, gt, _obj_meta(params))

    async def run_on_model_async(self, model, gt: bool, obj_meta: dict | None = None,
                                 target_name: str | None = None) -> EpisodeResult:
        """Run the loop on a prebuilt scene model (used for clutter/occlusion sweeps)."""
        obj_meta = obj_meta or {}
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        res = EpisodeResult(success=False)

        t = time.perf_counter()
        perception = await self._perceive(model, data)
        res.add_stage("perceive", (time.perf_counter() - t) * 1e3)
        res.n_detections = 0 if perception is None else len(perception.detections)
        detected = res.n_detections > 0

        t = time.perf_counter()
        grasp = await self._reason(perception, target_name=target_name)
        res.add_stage("reason", (time.perf_counter() - t) * 1e3)

        if grasp is None:
            res.failure_mode = "not_detected"
            res.meta = {"gt_graspable": gt, "detected": detected,
                        "predicted_feasible": False, **obj_meta}
            return res

        t = time.perf_counter()
        ctrl = await self._execute(model, grasp)
        res.add_stage("execute", (time.perf_counter() - t) * 1e3)

        res.success = bool(ctrl.success)
        res.failure_mode = ctrl.failure_mode
        res.grasp_attempted = True
        res.n_retries = ctrl.n_retries
        res.contacts = ctrl.physics_contacts
        res.grasp = grasp
        res.servo_commands = ctrl.servo_commands
        res.meta = {"gt_graspable": gt, "detected": detected,
                    "predicted_feasible": bool(grasp.feasible),
                    "contact_detected": ctrl.contact_detected,
                    "achieved_closure": ctrl.achieved_closure,
                    "target_closure": ctrl.target_closure,
                    "score": grasp.score, **obj_meta}
        return res

    def run_episode(self, params: dict) -> EpisodeResult:
        return asyncio.run(self.run_episode_async(params))

    def run_many(self, scene_params: list[dict]) -> list[EpisodeResult]:
        return [self.run_episode(p) for p in scene_params]


def _obj_meta(params: dict) -> dict:
    return {"shape": params.get("shape"),
            "size_mm": round(float(max(params["size"])) * 1000, 1),
            "pos": [round(float(x), 4) for x in params["pos"]]}
