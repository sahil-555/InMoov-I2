"""Synthetic grasp dataset. Per sample: randomize a placed object, render the FIXED
workspace camera, and store BOTH a 4x96x96 RGB-D image `x` (for the future CNN) and a
7-d perception feature vector `f` extracted from the object mask + depth:
  [area_frac, centroid_x, centroid_y, bbox_w, bbox_h, mean_depth/scale, visible].
These encode apparent size/position/height, so the v1 MLP learns graspability from them.
Label = analytic grasp feasibility. Writes npz + index.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import mujoco
import numpy as np

from .scene import make_scene
from .domain_random import randomize
from .render_rgbd import render
from .grasp_sampler import simulate_grasp
from .scene_sampler import sample_scene as _sample_scene

SHAPES = ("box", "sphere", "cylinder")
FRAME = 96
DEPTH_SCALE = 0.5  # m, fixed so depth is comparable across samples


def _features(img, obj_gid):
    # Canonical extractor (perception.features) — same math used by the live
    # SimPerceiver, so train-time and inference-time features can never drift.
    from ..perception.features import extract_features, mask_from_seg

    mask = mask_from_seg(img["seg"], obj_gid)
    return extract_features(mask, img["depth"], depth_scale=DEPTH_SCALE)


def _image(img, out=FRAME):
    rgb = img["rgb"].astype("float32") / 255.0
    depth = img["depth"].astype("float32")
    depth = depth / (float(depth.max()) or 1.0)
    rgb = cv2.resize(rgb, (out, out))
    depth = cv2.resize(depth, (out, out))
    return np.concatenate([rgb, depth[..., None]], axis=-1).transpose(2, 0, 1).astype("float32")


def generate(n, out, seed=0, w=160, h=120, physics=False):
    """Generate a synthetic grasp dataset.

    physics=False -> label = analytic feasibility (fast, the v1 path).
    physics=True  -> label = real dynamic grasp (close-lift-shake-retain, the
    "next level" upgrade) and objects are spawned in the hand's reachable zone so
    the positives/negatives are balanced enough to learn from.
    """
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    index = []
    for i in range(n):
        if physics:
            # Physics-labeled (close/lift/shake) mode spawns in a tighter reachable
            # zone so positives/negatives stay learnable; not used by eval.py (which
            # always scores against the analytic label), so kept distinct on purpose.
            shape = SHAPES[int(rng.integers(len(SHAPES)))]
            s = float(rng.uniform(0.006, 0.018))
            pos = (float(rng.uniform(-0.02, 0.02)),
                   float(rng.uniform(0.030, 0.060)),
                   float(rng.uniform(-0.010, 0.015)))
            size = (s, s, s)
        else:
            # Analytic-labeled mode: draw from the SAME canonical distribution as
            # pipeline.run.sample_scene_params (via sim.scene_sampler) so the
            # feasibility MLP is trained on exactly the eval scene distribution.
            obj = _sample_scene(rng)
            shape, size, pos = obj["shape"], obj["size"], obj["pos"]
            s = size[0]
        m = make_scene(shape=shape, size=size, pos=pos)
        dr = randomize(m, seed + i)
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        img = render(m, d, w=w, h=h, camera="grasp_cam")
        f, vis = _features(img, m.ngeom - 1)
        x = _image(img)
        if physics:
            from .grasp_physics import physics_grasp
            success = bool(physics_grasp(shape=shape, size=size, pos=pos)["success"])
        else:
            success = bool(simulate_grasp(shape=shape, size=size, pos=pos)["success"])
        fn = out / f"sample_{i:05d}.npz"
        np.savez_compressed(fn, x=x, f=f, success=success, visible=vis,
                            shape=shape, size=s, pos=np.array(pos))
        index.append({"file": fn.name, "shape": shape, "size_mm": round(s * 1000, 1),
                      "visible": bool(vis), "success": success, "dr": dr,
                      "label": "physics" if physics else "analytic"})
    (out / "index.json").write_text(json.dumps(index, indent=2), encoding="utf-8")
    return n
