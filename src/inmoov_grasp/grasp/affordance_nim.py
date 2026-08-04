"""NIM-VLM grasp-affordance reasoning.

For "any object" the proposal offloads high-level affordance reasoning (where/how to
grasp this unfamiliar thing) to a NIM vision-language model. This is strictly an
enhancement layer: with no key/network it returns an empty hint and the caller keeps
the analytic grasp. The client is injectable for testing.
"""
from __future__ import annotations

import json
import re

import numpy as np

from ..nim_client import NimClient
from .types import GraspPose

DEFAULT_VLM = "nvidia/vila"

_PROMPT = (
    "A robot hand must grasp the {label} in this image. Reply ONLY with JSON: "
    '{{"grasp_type": "pinch|power|top|side", "approach": "top|side|front", '
    '"confidence": <0..1>, "reason": "<short>"}}. No markdown, no prose.'
)


def _extract_json(text: str):
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not m:
            return None
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None


def affordance_hint(rgb: np.ndarray, label: str, client: NimClient | None = None,
                    model: str = DEFAULT_VLM) -> dict:
    """Return a VLM affordance hint dict (``{}`` offline or on any failure)."""
    client = client or NimClient.from_config()
    if not client.available():
        return {}
    resp = client.vision_chat(rgb, _PROMPT.format(label=label), model=model,
                              max_tokens=128)
    if not resp.ok:
        return {}
    data = _extract_json(resp.text)
    return data if isinstance(data, dict) else {}


def apply_affordance(grasp: GraspPose, hint: dict) -> GraspPose:
    """Fold a VLM hint into an analytic grasp. A 'pinch' suggestion lightens the
    closure; a 'side' approach tilts the wrist. Unknown/empty hints are a no-op, so
    the analytic grasp is always a safe floor."""
    if not hint:
        return grasp
    closure = grasp.closure
    wrist = grasp.wrist
    if hint.get("grasp_type") == "pinch":
        closure = min(closure, 0.7)
    if hint.get("approach") == "side":
        from ..common.handspec import WRIST_RANGE
        wrist = WRIST_RANGE[1] * 0.5
    return GraspPose(closure=closure, wrist=wrist, approach=grasp.approach,
                     width=grasp.width, score=grasp.score,
                     primitive=grasp.primitive, feasible=grasp.feasible).clamped()
