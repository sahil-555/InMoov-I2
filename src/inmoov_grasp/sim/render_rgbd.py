"""Offscreen RGB + depth + segmentation render via mujoco.Renderer.
Pass camera="grasp_cam" to use the fixed workspace camera; None uses the free camera.
"""
from __future__ import annotations

import mujoco
import numpy as np


def render(model, data, w: int = 320, h: int = 240, camera=None) -> dict:
    # Always close the Renderer: it holds a GL context, and leaking contexts across
    # many renders corrupts the offscreen viewport (order-dependent test failures).
    r = mujoco.Renderer(model, height=h, width=w)
    try:
        def upd():
            if camera is None:
                r.update_scene(data)
            else:
                r.update_scene(data, camera=camera)

        upd(); rgb = r.render().copy()
        r.enable_depth_rendering(); upd(); depth = r.render().copy(); r.disable_depth_rendering()
        r.enable_segmentation_rendering(); upd()
        seg = r.render()[:, :, 0].astype(np.int32).copy()
        r.disable_segmentation_rendering()
    finally:
        r.close()
    return {"rgb": rgb, "depth": depth.astype("float32"), "seg": seg}
