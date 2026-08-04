"""Robustness sweeps (clutter / occlusion / sensor-noise / operating envelope).

Each sweep re-runs a pipeline over perturbed scenes and reports how grasp-decision
accuracy and end-to-end success degrade with the perturbation, characterising the
system's operating envelope (proposal evaluation: robustness analysis).
"""
from __future__ import annotations

import asyncio

import mujoco
import numpy as np

from ..sim.grasp_sampler import analytic_graspable
from ..sim.scene import _mesh_assets, scene_xml
from .metrics import decision_metrics, endtoend_metrics


def _level_summary(level, results) -> dict:
    e2e = endtoend_metrics(results)
    dec = decision_metrics([r.meta.get("predicted_feasible", False) for r in results],
                           [r.meta.get("gt_graspable", False) for r in results])
    return {"level": level, "n": len(results),
            "success_rate_on_graspable": e2e["success_rate_on_graspable"],
            "detection_rate": e2e["detection_rate"],
            "decision_accuracy": dec["accuracy"], "decision_f1": dec["f1"]}


def size_sweep(system, scenes, scales=(0.6, 1.0, 1.4, 2.0)) -> list[dict]:
    out = []
    for s in scales:
        perturbed = [{**sc, "size": tuple(v * s for v in sc["size"])} for sc in scenes]
        out.append(_level_summary(s, system.run_many(perturbed)))
    return out


def reach_sweep(system, scenes, shifts=(0.0, 0.02, 0.05, 0.1)) -> list[dict]:
    out = []
    for dx in shifts:
        perturbed = [{**sc, "pos": (sc["pos"][0] + dx, sc["pos"][1], sc["pos"][2])}
                     for sc in scenes]
        out.append(_level_summary(dx, system.run_many(perturbed)))
    return out


def noise_sweep(system, scenes, sigmas=(0.0, 0.01, 0.03, 0.06)) -> list[dict]:
    """Sweep additive depth-sensor noise (m). Temporarily sets the pipeline's
    depth_noise so the same configured system is measured under each noise level."""
    out = []
    saved = system.depth_noise
    try:
        for sg in sigmas:
            system.depth_noise = sg
            out.append(_level_summary(sg, system.run_many(scenes)))
    finally:
        system.depth_noise = saved
    return out


def make_clutter_scene(target: dict, distractors: list[dict]):
    """Scene with the graspable target (body 'object') plus distractor bodies
    (ignored by perception, but they physically occlude the target in the render)."""
    xml = scene_xml(shape=target["shape"], size=target["size"], pos=target["pos"])
    for i, d in enumerate(distractors):
        sz = " ".join(f"{v:.6g}" for v in d["size"])
        ps = " ".join(f"{v:.6g}" for v in d["pos"])
        body = (f'    <body name="distractor_{i}" pos="{ps}">\n'
                f'      <freejoint/>\n'
                f'      <geom type="{d.get("shape", "box")}" size="{sz}" mass="0.02" '
                f'rgba="0.4 0.4 0.8 1"/>\n    </body>\n')
        xml = xml.replace("</worldbody>", body + "</worldbody>")
    return mujoco.MjModel.from_xml_string(xml, _mesh_assets())


def clutter_sweep(system, scenes, counts=(0, 1, 2, 3), seed: int = 0) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for k in counts:
        results = []
        for sc in scenes:
            distractors = []
            for _ in range(k):
                ds = float(rng.uniform(0.006, 0.016))
                # place distractors near the target so they can occlude it
                dp = (sc["pos"][0] + float(rng.uniform(-0.02, 0.02)),
                      sc["pos"][1] + float(rng.uniform(-0.01, 0.03)),
                      sc["pos"][2] + float(rng.uniform(-0.02, 0.02)))
                distractors.append({"shape": "box", "size": (ds, ds, ds), "pos": dp})
            model = make_clutter_scene(sc, distractors)
            gt = bool(analytic_graspable(sc["size"], sc["pos"]))
            meta = {"shape": sc["shape"],
                    "size_mm": round(float(max(sc["size"])) * 1000, 1)}
            results.append(asyncio.run(system.run_on_model_async(model, gt, meta)))
        out.append(_level_summary(k, results))
    return out


def run_all(system, scenes) -> dict:
    """All robustness axes for one system (small level sets for speed)."""
    return {
        "size": size_sweep(system, scenes),
        "reach": reach_sweep(system, scenes),
        "noise": noise_sweep(system, scenes),
        "clutter": clutter_sweep(system, scenes),
    }
