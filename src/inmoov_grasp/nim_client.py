"""OpenAI-compatible NVIDIA NIM client with graceful offline fallback.

Heavy "any-object" reasoning (open-vocab detection + VLM affordance) is offloaded
to the NVIDIA NIM cloud so it fits the 6 GB GTX 1060. This client talks the
OpenAI ``/v1/chat/completions`` protocol over the stdlib (urllib) — no ``openai``
or ``requests`` dependency — and is **safe to import and construct with no key**:
``available()`` reports readiness and callers fall back to local/sim behaviour
when the key or network is absent (proposal: NIM is an accelerator, never a
hard dependency).

The key is read from the ``NVIDIA_API_KEY`` env var (or a gitignored ``.env``);
it is never written to disk or logged.
"""
from __future__ import annotations

import base64
import json
import urllib.error
import urllib.request
from dataclasses import dataclass

from .common.config import get_secret, load_yaml, repo_root

DEFAULT_BASE_URL = "https://integrate.api.nvidia.com/v1"


@dataclass
class NimResponse:
    ok: bool
    text: str = ""
    raw: dict | None = None
    error: str | None = None


class NimClient:
    def __init__(self, base_url: str | None = None, api_key: str | None = None,
                 timeout_s: float = 30.0):
        self.base_url = (base_url or DEFAULT_BASE_URL).rstrip("/")
        self.api_key = api_key if api_key is not None else get_secret("NVIDIA_API_KEY")
        self.timeout_s = timeout_s

    # --- construction helpers ------------------------------------------------
    @classmethod
    def from_config(cls, path: str | None = None) -> "NimClient":
        """Build from configs/nim.yaml (base_url, api_key_env, timeout_s)."""
        cfg_path = path or (repo_root() / "configs" / "nim.yaml")
        try:
            cfg = load_yaml(cfg_path)
        except FileNotFoundError:
            cfg = {}
        key_env = cfg.get("api_key_env", "NVIDIA_API_KEY")
        return cls(base_url=cfg.get("base_url"),
                   api_key=get_secret(key_env),
                   timeout_s=float(cfg.get("timeout_s", 30.0)))

    def available(self) -> bool:
        """True iff a key is present — callers use this to choose cloud vs local."""
        return bool(self.api_key)

    # --- low-level call ------------------------------------------------------
    def chat(self, messages: list[dict], model: str, max_tokens: int = 512,
             temperature: float = 0.0) -> NimResponse:
        """One OpenAI-compatible chat completion. Never raises on network/HTTP
        failure — returns ``NimResponse(ok=False, error=...)`` so the pipeline
        degrades instead of crashing."""
        if not self.available():
            return NimResponse(ok=False, error="no NVIDIA_API_KEY (offline)")
        body = json.dumps({
            "model": model, "messages": messages,
            "max_tokens": max_tokens, "temperature": temperature,
        }).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=body, method="POST",
            headers={"Authorization": f"Bearer {self.api_key}",
                     "Content-Type": "application/json",
                     "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return NimResponse(ok=False, error=f"HTTP {e.code}: {e.reason}")
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            return NimResponse(ok=False, error=f"network: {e}")
        except json.JSONDecodeError as e:
            return NimResponse(ok=False, error=f"bad json: {e}")
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            return NimResponse(ok=False, error="malformed response", raw=data)
        return NimResponse(ok=True, text=text, raw=data)

    # --- vision helpers ------------------------------------------------------
    @staticmethod
    def image_data_url(image, fmt: str = "jpg") -> str:
        """Encode an RGB ndarray (or raw bytes) as a base64 data URL for a vision
        message. Lazy-imports cv2 only when given an array."""
        if isinstance(image, (bytes, bytearray)):
            raw = bytes(image)
        else:
            import cv2
            import numpy as np

            arr = np.asarray(image)
            if arr.ndim == 3 and arr.shape[2] == 3:
                arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
            ok, buf = cv2.imencode(f".{fmt}", arr)
            if not ok:
                raise ValueError("cv2.imencode failed")
            raw = buf.tobytes()
        b64 = base64.b64encode(raw).decode("ascii")
        mime = "jpeg" if fmt in ("jpg", "jpeg") else fmt
        return f"data:image/{mime};base64,{b64}"

    def vision_chat(self, image, prompt: str, model: str,
                    max_tokens: int = 512, temperature: float = 0.0) -> NimResponse:
        """Single-image VLM query (image + text -> text)."""
        content = [
            {"type": "text", "text": prompt},
            {"type": "image_url", "image_url": {"url": self.image_data_url(image)}},
        ]
        return self.chat([{"role": "user", "content": content}], model=model,
                         max_tokens=max_tokens, temperature=temperature)
