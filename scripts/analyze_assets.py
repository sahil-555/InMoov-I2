"""Inventory the InMoov i2 right-arm print assets: parse gcode for real printed
mass + infill, load STL for solid geometry, cross-check, and render key meshes
headless (matplotlib Poly3DCollection — no GL, works on any box).

    python scripts/analyze_assets.py
Outputs reports/assets/<part>.png + reports/assets/inventory.json + prints a table.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import trimesh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "3d textures"
OUT = ROOT / "reports" / "assets"
OUT.mkdir(parents=True, exist_ok=True)

G_RE = re.compile(r"total filament used \[g\]\s*=\s*([\d.]+)")
CM3_RE = re.compile(r"filament used \[cm3\]\s*=\s*([\d.]+)")
INFILL_RE = re.compile(r"sparse_infill_density\s*=\s*([\d.]+)%")
TIME_RE = re.compile(r"estimated printing time \(normal mode\)\s*=\s*(.+)")


def parse_gcode(p: Path) -> dict:
    g = cm3 = infill = None
    tstr = ""
    with open(p, "r", errors="ignore") as fh:
        for _ in range(400):                      # all metadata is in the header
            line = fh.readline()
            if not line:
                break
            if g is None and (m := G_RE.search(line)):
                g = float(m.group(1))
            if cm3 is None and (m := CM3_RE.search(line)):
                cm3 = float(m.group(1))
            if infill is None and (m := INFILL_RE.search(line)):
                infill = float(m.group(1))
            if not tstr and (m := TIME_RE.search(line)):
                tstr = m.group(1).strip()
    return {"mass_g": g, "plastic_cm3": cm3, "infill_pct": infill, "print_time": tstr}


def stl_stats(p: Path) -> dict:
    try:
        m = trimesh.load(p, force="mesh")
    except Exception as e:
        return {"error": str(e)[:80]}
    ext = m.bounds[1] - m.bounds[0]
    return {
        "tris": int(len(m.faces)),
        "watertight": bool(m.is_watertight),
        "bbox_mm": [round(float(x), 1) for x in ext],
        "solid_cm3": round(float(m.volume) / 1000.0, 2) if m.is_volume else None,
    }


def render_stl(p: Path, out_png: Path) -> bool:
    try:
        m = trimesh.load(p, force="mesh")
    except Exception:
        return False
    fig = plt.figure(figsize=(5, 5))
    ax = fig.add_subplot(111, projection="3d")
    tri = m.vertices[m.faces]
    coll = Poly3DCollection(tri, alpha=1.0, facecolor="#7fa8d6", edgecolor="none")
    ax.add_collection3d(coll)
    b0, b1 = m.bounds
    ctr = (b0 + b1) / 2
    r = float((b1 - b0).max()) / 2
    ax.set_xlim(ctr[0]-r, ctr[0]+r); ax.set_ylim(ctr[1]-r, ctr[1]+r); ax.set_zlim(ctr[2]-r, ctr[2]+r)
    ax.set_box_aspect((1, 1, 1)); ax.view_init(elev=22, azim=-60)
    ax.set_title(p.stem, fontsize=9); ax.set_axis_off()
    fig.tight_layout(); fig.savefig(out_png, dpi=110); plt.close(fig)
    return True


def stem_key(name: str) -> str:
    # strip slicer suffix "_PLA_2h1m" and trailing version junk for matching gcode<->stl
    return re.sub(r"_PLA_.*$", "", name).strip()


def main() -> None:
    gcodes = sorted(ASSETS.rglob("*.gcode"))
    stls = sorted(ASSETS.rglob("*.stl"))
    inv = {"gcode": {}, "stl": {}, "rendered": []}

    print(f"\n{'PART (gcode)':42} {'mass_g':>7} {'infill':>7} {'cm3':>7}  time")
    print("-" * 80)
    total_mass = 0.0
    for p in gcodes:
        d = parse_gcode(p)
        key = f"{p.parent.name}/{stem_key(p.stem)}"
        inv["gcode"][key] = d
        if d["mass_g"]:
            total_mass += d["mass_g"]
        print(f"{stem_key(p.stem)[:42]:42} {d['mass_g'] or 0:7.1f} "
              f"{(str(d['infill_pct'])+'%') if d['infill_pct'] is not None else '?':>7} "
              f"{d['plastic_cm3'] or 0:7.1f}  {d['print_time']}")
    print("-" * 80)
    print(f"{'TOTAL printed mass (all gcode parts)':42} {total_mass:7.1f} g")

    print(f"\n{'PART (stl)':36} {'tris':>7} {'watertt':>8} {'bbox_mm (x,y,z)':>22} {'solid_cm3':>9}")
    print("-" * 90)
    key_render = ("FingersX5", "PalmPDI6225", "HandPDI6225", "WristLargeV2",
                  "FingersTipX5", "HandCoverV1", "WristGearV1", "FingersMoldX5")
    for p in stls:
        s = stl_stats(p)
        inv["stl"][p.stem] = s
        bb = s.get("bbox_mm", ["?"])
        print(f"{p.stem[:36]:36} {s.get('tris','?'):>7} {str(s.get('watertight','?')):>8} "
              f"{str(bb):>22} {str(s.get('solid_cm3','?')):>9}")
        if any(k in p.stem for k in key_render):
            png = OUT / f"{p.stem}.png"
            if render_stl(p, png):
                inv["rendered"].append(png.name)

    (OUT / "inventory.json").write_text(json.dumps(inv, indent=2), encoding="utf-8")
    print(f"\nrendered {len(inv['rendered'])} meshes -> {OUT}")
    print("ASSETS_OK")


if __name__ == "__main__":
    main()
