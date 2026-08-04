"""Seeded domain randomization: vary object colour, friction, and lighting."""
from __future__ import annotations

import numpy as np


def randomize(model, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    rgba = rng.uniform(0.2, 0.9, size=3)
    fric = float(rng.uniform(0.6, 1.4))
    light = float(rng.uniform(0.4, 1.0))
    if model.ngeom:
        model.geom_rgba[-1][:3] = rgba            # object geom is added last
    model.geom_friction[:, 0] = fric
    if model.nlight:
        model.light_diffuse[0] = [light, light, light]
    return {"rgba": [round(float(x), 4) for x in rgba],
            "friction": round(fric, 4), "light": round(light, 4)}
