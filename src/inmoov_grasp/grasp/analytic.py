"""Shape-primitive analytic grasp synthesis + the learned-feasibility combiner.

The proposal's guaranteed grasp path: reason about the object as a primitive
(box / sphere / cylinder), decide whether it fits the hand's opening and reachable
workspace, and emit a concrete ``GraspPose`` (target closure, wrist, approach,
width). ``plan_grasp`` then optionally rescores the grasp with the trained v1
feasibility MLP (Phase 4) on the detection's 7-d features, giving a learned score on
top of the analytic geometry. Pure-python by default; torch is imported lazily only
when a learned model is actually used, so analytic-only callers stay light.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from ..common.config import repo_root
from ..perception.roi import cloud_extent
from ..perception.types import Detection, PerceptionResult
from ..sim.grasp_sampler import (GRASP_MAX_HALF, GRASP_MIN_HALF, analytic_graspable)
from .quality import grasp_quality
from .types import GraspPose

_MID_HALF = 0.5 * (GRASP_MIN_HALF + GRASP_MAX_HALF)
_DEFAULT_CKPT = repo_root() / "checkpoints" / "feasibility_mlp.pt"


def primitive_of(shape: str) -> str:
    s = (shape or "").lower()
    return s if s in ("box", "sphere", "cylinder") else "unknown"


def _closure_for_half(half: float) -> float:
    """Smaller objects need more finger curl to seat; bigger ones less. Maps the
    object half-extent across the graspable envelope to a target closure in [0.5,1]."""
    span = GRASP_MAX_HALF - GRASP_MIN_HALF
    t = 0.0 if span <= 0 else (half - GRASP_MIN_HALF) / span
    return float(np.clip(1.0 - 0.45 * np.clip(t, 0.0, 1.0), 0.5, 1.0))


def _fit_score(half: float) -> float:
    """1 at the centre of the graspable envelope, decaying to its edges."""
    span = GRASP_MAX_HALF - GRASP_MIN_HALF
    if span <= 0:
        return 0.0
    return float(np.clip(1.0 - abs(half - _MID_HALF) / (0.5 * span), 0.0, 1.0))


def synthesize_grasp(shape: str, size, pos) -> GraspPose:
    """Analytic grasp for a primitive of given half-sizes at a hand-frame position."""
    half = float(max(size))
    feasible = analytic_graspable(size, pos)
    fit = _fit_score(half)
    score = grasp_quality(alignment=1.0, contact=fit, closure=fit) / grasp_quality(1, 1, 1)
    return GraspPose(
        closure=_closure_for_half(half),
        wrist=0.0,
        approach=(0.0, 0.0, -1.0),          # top-down reach in the palm frame
        width=2.0 * half,
        score=float(score if feasible else 0.15 * score),
        primitive=primitive_of(shape),
        feasible=bool(feasible),
    ).clamped()


def grasp_from_detection(det: Detection) -> GraspPose:
    """Analytic grasp from a perception ``Detection``: estimate object width from its
    point cloud (preferred) or apparent bbox, then synthesise.

    Feasibility is judged by **size-fit** (does the object fit the hand's opening) —
    frame-independent and the only thing a single camera reliably gives. A detected
    object is assumed to be within the camera's workspace, so a nominal in-workspace
    position is used (the camera-frame centroid is NOT a hand-frame coordinate and
    must not be fed to the hand-frame workspace test). The learned MLP path
    (``plan_grasp`` with a model) supersedes this with workspace cues from the
    features it was trained on."""
    if det.points is not None and len(det.points) > 0:
        ext = cloud_extent(det.points)
        half = float(max(ext[:2]) / 2.0)      # lateral extent -> half-width
    else:
        # fall back to apparent size: bbox width fraction * a nominal scale
        x0, _, x1, _ = det.bbox
        half = float(np.clip((x1 - x0) / 320.0 * GRASP_MAX_HALF, GRASP_MIN_HALF / 2,
                             GRASP_MAX_HALF * 1.5))
    nominal_pos = (0.0, 0.05, 0.0)            # in-workspace by construction (detected)
    g = synthesize_grasp(det.label if det.label in ("box", "sphere", "cylinder")
                         else "box", (half, half, half), nominal_pos)
    return GraspPose(
        closure=g.closure,
        wrist=g.wrist,
        approach=g.approach,
        width=g.width,
        score=g.score,
        primitive=g.primitive,
        feasible=g.feasible,
        target_name=det.label,
    )


# --- learned feasibility (Phase-4 v1 MLP) -----------------------------------
def load_feasibility(ckpt: str | Path | None = None):
    """Load the trained feasibility MLP + its normalisation stats + calibrated
    decision threshold. Returns ``(model, mu, sd, thresh)`` or ``None`` if no
    checkpoint exists (analytic-only mode). ``thresh`` is the balanced-accuracy-
    optimal threshold calibrated on the training split's held-out val set (see
    ``scripts/train_grasp.py``); checkpoints saved before calibration was added
    fall back to 0.5."""
    path = Path(ckpt) if ckpt is not None else _DEFAULT_CKPT
    if not path.exists():
        return None
    import torch

    from .feasibility_net import GraspFeasibilityMLP

    blob = torch.load(path, map_location="cpu", weights_only=False)  # our own ckpt
    mu = np.asarray(blob["mu"], dtype="float32")
    sd = np.asarray(blob["sd"], dtype="float32")
    model = GraspFeasibilityMLP(in_dim=len(mu))
    model.load_state_dict(blob["state"])
    model.eval()
    thresh = float(blob.get("thresh", 0.5))
    return model, mu, sd, thresh


def score_features(model_bundle, features: np.ndarray) -> float:
    """Probability of graspability for a 7-d feature vector via the loaded MLP."""
    import torch

    model, mu, sd, _thresh = model_bundle
    x = (np.asarray(features, dtype="float32") - mu) / sd
    with torch.no_grad():
        p = torch.sigmoid(model(torch.tensor(x).unsqueeze(0))).item()
    return float(p)


def plan_grasp(perception: PerceptionResult, feas_model=None,
               thresh: float | None = None, target_name: str | None = None) -> GraspPose | None:
    """Choose a grasp for the targeted object, or select the best option among detections.

    Geometry is analytic; if ``feas_model`` (from ``load_feasibility``) is supplied
    its learned probability replaces the analytic score and sets feasibility.
    ``thresh`` overrides the decision threshold; when left ``None`` (default) the
    model's own calibrated threshold (persisted in the checkpoint by
    ``load_feasibility``) is used, falling back to 0.5 if none is available.
    Returns ``None`` when nothing was detected.
    """
    if not perception.detections:
        return None

    candidates = []
    for det in perception.detections:
        if target_name is not None and det.label != target_name:
            continue
        g = grasp_from_detection(det)
        if feas_model is not None and det.features is not None:
            p = score_features(feas_model, det.features)
            t = thresh if thresh is not None else feas_model[3]
            g = GraspPose(closure=g.closure, wrist=g.wrist, approach=g.approach,
                          width=g.width, score=p, primitive=g.primitive,
                          feasible=bool(p >= t), target_name=det.label).clamped()
        candidates.append(g)

    if not candidates:
        return None

    return max(candidates, key=lambda g: g.score)
