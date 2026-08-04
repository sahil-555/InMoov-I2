import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def test_viewer_has_thumb_base():
    subprocess.run([sys.executable, str(ROOT / "scripts" / "dump_hand_json.py")], check=True)
    data = json.loads((ROOT / "viewer" / "hand.json").read_text())
    blob = json.dumps(data)
    assert "thumb_cmc_opp" in blob and "thumb_cmc_flex" in blob
    # thumb is the 2-phalanx i2 thumb
    thumb = next(f for f in data["fingers"] if f["name"] == "thumb")
    assert len(thumb["links"]) == 2
