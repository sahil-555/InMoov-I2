"""Canonical labelled-scene sampler — the single source of truth for the
(shape, size, pos) distribution used to build a graspable/non-graspable object
scene, so the feasibility-MLP training set (``sim.dataset.generate``, analytic
label path) and the eval labelled scene set (``pipeline.run.sample_scene_params``)
can never drift apart. Both import ``sample_scene`` / ``sample_scenes`` from here
instead of each hard-coding their own ranges.

Range rationale: size spans past the graspable envelope on both ends
(``sim.grasp_sampler.GRASP_MIN_HALF``/``GRASP_MAX_HALF``) and position spans past
the reachable ``WORKSPACE`` on all three axes, so roughly half the samples are
negatives (too small/large or out of reach) -- a balanced label distribution for
the classifier without hand-picking pass/fail examples.
"""
from __future__ import annotations

import numpy as np

SHAPES = ("box", "sphere", "cylinder")
SIZE_RANGE = (0.004, 0.022)                              # m, half-extent
POS_RANGE = {"x": (-0.035, 0.035), "y": (0.025, 0.085), "z": (-0.035, 0.035)}


def sample_scene(rng: np.random.Generator) -> dict:
    """Draw one ``{shape, size, pos}`` scene dict from the canonical distribution."""
    shape = SHAPES[int(rng.integers(len(SHAPES)))]
    s = float(rng.uniform(*SIZE_RANGE))
    pos = (float(rng.uniform(*POS_RANGE["x"])),
           float(rng.uniform(*POS_RANGE["y"])),
           float(rng.uniform(*POS_RANGE["z"])))
    return {"shape": shape, "size": (s, s, s), "pos": pos}


def sample_scenes(n: int, seed: int = 0) -> list[dict]:
    """``n`` scene dicts drawn from the canonical distribution with a fixed seed."""
    rng = np.random.default_rng(seed)
    return [sample_scene(rng) for _ in range(n)]
