"""Inject a free-floating primitive object into the hand model -> a graspable scene."""
from __future__ import annotations

import mujoco

from .hand_env import DEFAULT_MODEL


def scene_xml(shape: str = "box", size=(0.02, 0.02, 0.02),
              pos=(0.0, 0.045, 0.06), mass: float = 0.05,
              objects: list[dict] | None = None) -> str:
    hand = DEFAULT_MODEL.read_text(encoding="utf-8")
    if objects is None:
        objects = [{"shape": shape, "size": size, "pos": pos, "mass": mass}]
    
    obj_str = ""
    for i, obj in enumerate(objects):
        sz = " ".join(f"{s:.6g}" for s in obj["size"])
        ps = " ".join(f"{p:.6g}" for p in obj["pos"])
        sh = obj["shape"]
        ms = obj.get("mass", 0.05)
        name = f"object_{i}" if len(objects) > 1 else "object"
        obj_str += (f'    <body name="{name}" pos="{ps}">\n'
                    f'      <freejoint/>\n'
                    f'      <geom type="{sh}" size="{sz}" mass="{ms}" rgba="0.9 0.5 0.2 1" '
                    f'friction="2 0.1 0.1"/>\n    </body>\n')
    return hand.replace("</worldbody>", obj_str + "</worldbody>")


def _mesh_assets() -> dict:
    """Mesh OBJs as an in-memory asset dict so the model loads from a string
    (no file base dir) — keyed as MuJoCo resolves them: meshdir + filename."""
    md = DEFAULT_MODEL.parent / "meshes"
    # only the meshes the MJCF references: top-level skins/colliders + the oriented
    # real printed parts (skip real/raw/ and *_raw duplicates — MuJoCo keys assets by
    # basename and rejects repeats). Key as MuJoCo resolves: meshdir + relative path.
    paths = list(md.glob("*.obj")) + list((md / "real").glob("*_oriented.obj"))
    return {f"meshes/{p.relative_to(md).as_posix()}": p.read_bytes() for p in paths}


def make_scene(**kw) -> mujoco.MjModel:
    return mujoco.MjModel.from_xml_string(scene_xml(**kw), _mesh_assets())
