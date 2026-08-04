"""Parse Orca/Flashforge gcode headers for the real printed mass + infill of each
InMoov i2 part. Mass [g] is the slicer's actual filament-used figure (walls+infill),
so it is the ground-truth body mass for the MuJoCo model."""
from __future__ import annotations

import json
import re
from pathlib import Path

_CACHE = Path(__file__).resolve().parents[3] / "assets" / "hand" / "part_masses.json"

_G = re.compile(r"total filament used \[g\]\s*=\s*([\d.]+)")
_CM3 = re.compile(r"filament used \[cm3\]\s*=\s*([\d.]+)")
_INFILL = re.compile(r"sparse_infill_density\s*=\s*([\d.]+)%")


def parse_gcode_mass(path) -> dict:
    g = cm3 = infill = None
    with open(path, "r", errors="ignore") as fh:
        for _ in range(400):
            line = fh.readline()
            if not line:
                break
            if g is None and (m := _G.search(line)):
                g = float(m.group(1))
            if cm3 is None and (m := _CM3.search(line)):
                cm3 = float(m.group(1))
            if infill is None and (m := _INFILL.search(line)):
                infill = float(m.group(1))
    return {"mass_g": g, "plastic_cm3": cm3, "infill_pct": infill}


def _stem(name: str) -> str:
    return re.sub(r"_PLA_.*$", "", name).strip()


def build_mass_table(assets_dir) -> dict:
    """Real printed mass per part, keyed by part stem.

    Prefers the slicer output when the gcode is present. Those sliced files run to
    ~180 MB and are not redistributed with the code, so when they are absent this
    falls back to ``assets/hand/part_masses.json`` -- generated from those same
    files and committed alongside the model. Both paths give identical numbers, so
    the twin regenerates from a clean checkout without the slicer output.
    """
    table: dict[str, dict] = {}
    for p in Path(assets_dir).rglob("*.gcode"):
        table[_stem(p.name)] = parse_gcode_mass(p)
    if not table and _CACHE.exists():
        return json.loads(_CACHE.read_text(encoding="utf-8"))
    return table
