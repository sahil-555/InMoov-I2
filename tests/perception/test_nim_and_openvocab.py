import numpy as np
import pytest

from inmoov_grasp.common.config import get_secret
from inmoov_grasp.nim_client import NimClient, NimResponse
from inmoov_grasp.perception.openvocab_nim import open_vocab_detect, parse_detections


# --- NIM client (offline-safe) ---------------------------------------------
def test_client_offline_returns_error_not_raise():
    c = NimClient(api_key="")          # explicit empty key == forced offline
    assert c.available() is False
    r = c.chat([{"role": "user", "content": "hi"}], model="x")
    assert r.ok is False and "offline" in (r.error or "")


def test_image_data_url_encodes_png():
    url = NimClient.image_data_url(np.zeros((4, 4, 3), dtype="uint8"))
    assert url.startswith("data:image/jpeg;base64,")


# --- VLM JSON parsing -------------------------------------------------------
def test_parse_pixel_boxes():
    txt = '[{"label":"cup","bbox":[10,20,30,40],"score":0.9}]'
    dets = parse_detections(txt, width=160, height=120)
    assert len(dets) == 1 and dets[0].bbox == (10, 20, 30, 40)
    assert dets[0].label == "cup"


def test_parse_normalised_boxes_scaled_to_pixels():
    txt = '```json\n[{"label":"box","bbox":[0.0,0.0,0.5,0.5]}]\n```'
    dets = parse_detections(txt, width=200, height=100)
    assert dets[0].bbox == (0, 0, 100, 50)


def test_parse_garbage_returns_empty():
    assert parse_detections("sorry, no objects", 100, 100) == []


def test_open_vocab_offline_returns_empty():
    dets = open_vocab_detect(np.zeros((8, 8, 3), "uint8"), ["cup"],
                             client=NimClient(api_key=""))
    assert dets == []


def test_open_vocab_with_fake_client():
    class FakeClient(NimClient):
        def __init__(self):
            super().__init__(api_key="fake")

        def vision_chat(self, *a, **k):
            return NimResponse(ok=True, text='[{"label":"pen","bbox":[1,2,3,4]}]')

    dets = open_vocab_detect(np.zeros((8, 8, 3), "uint8"), ["pen"], client=FakeClient())
    assert len(dets) == 1 and dets[0].label == "pen"


# --- live smoke (only if a key is configured + network reachable) ----------
@pytest.mark.skipif(not get_secret("NVIDIA_API_KEY"), reason="no NVIDIA_API_KEY")
def test_nim_live_smoke():
    c = NimClient.from_config()
    r = c.chat([{"role": "user", "content": "Reply with exactly: PONG"}],
               model="meta/llama-3.2-11b-vision-instruct", max_tokens=8)
    if not r.ok:                      # network may be unavailable in CI
        pytest.skip(f"NIM unreachable: {r.error}")
    assert "PONG" in r.text.upper()
