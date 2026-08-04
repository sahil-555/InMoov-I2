"""Open-vocabulary detection via the NVIDIA NIM cloud (VLM grounding).

The 6 GB GTX 1060 can't host a big open-vocab detector, so "find any object the user
names" is offloaded to a NIM vision-language model that returns JSON boxes. This is
an *accelerator*: with no key/network (``client.available() == False``) or on any
error, ``open_vocab_detect`` returns ``[]`` and the caller falls back to the local
YOLO / sim-seg backend. The client is injectable for testing (no live call needed).
"""
from __future__ import annotations

import json
import re

import numpy as np

from ..nim_client import NimClient
from .types import Detection

DEFAULT_VLM = "meta/llama-3.2-11b-vision-instruct"

_PROMPT = (
    "You are an object detector. Find every instance of these classes in the image: "
    "{classes}. Respond ONLY with a JSON array; each element is "
    '{{"label": <class>, "bbox": [x0, y0, x1, y1], "score": <0..1>}} '
    "where the bbox is in PIXEL coordinates (origin top-left). No prose, no markdown."
)


def _extract_json(text: str):
    """Pull the first JSON array out of a model reply (tolerates ``` fences/prose)."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\[.*\]", text, flags=re.DOTALL)
        if not m:
            return None
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None


def parse_detections(text: str, width: int, height: int) -> list[Detection]:
    """Parse a VLM reply into ``Detection``s. Normalised (0..1) boxes are scaled to
    pixels; malformed entries are skipped."""
    data = _extract_json(text)
    if not isinstance(data, list):
        return []
    out: list[Detection] = []
    for item in data:
        if not isinstance(item, dict) or "bbox" not in item:
            continue
        bb = item["bbox"]
        if not (isinstance(bb, (list, tuple)) and len(bb) == 4):
            continue
        x0, y0, x1, y1 = (float(v) for v in bb)
        if max(x0, y0, x1, y1) <= 1.0:           # normalised -> pixels
            x0, x1 = x0 * width, x1 * width
            y0, y1 = y0 * height, y1 * height
        x0, x1 = sorted((int(x0), int(x1)))
        y0, y1 = sorted((int(y0), int(y1)))
        out.append(Detection(label=str(item.get("label", "object")),
                             score=float(item.get("score", 1.0)),
                             bbox=(x0, y0, x1, y1)))
    return out


def open_vocab_detect(rgb: np.ndarray, classes, client: NimClient | None = None,
                      model: str = DEFAULT_VLM, max_tokens: int = 512) -> list[Detection]:
    """Detect ``classes`` (list[str]) in ``rgb`` via NIM. Returns ``[]`` offline or
    on any failure so callers can fall back."""
    client = client or NimClient.from_config()
    if not client.available():
        return []
    h, w = np.asarray(rgb).shape[:2]
    prompt = _PROMPT.format(classes=", ".join(classes))
    resp = client.vision_chat(rgb, prompt, model=model, max_tokens=max_tokens)
    if not resp.ok:
        return []
    return parse_detections(resp.text, w, h)
