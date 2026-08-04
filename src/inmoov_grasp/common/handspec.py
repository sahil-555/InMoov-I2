"""Canonical InMoov i2 hand specification — the single source of truth.

Dimensions come straight from the research proposal (Sahil Khandual, Apr 2025):
  finger root offsets (mm): thumb 35 / index 42 / middle 45 / ring 41 / pinky 38
  phalanx link lengths (mm): proximal 25 / middle 20 / distal 15
  wrist: 1 DOF.

Everything downstream is generated from this module so the MuJoCo model, the
forward kinematics, and the Three.js viewer can never drift apart:
  handspec.py ──► scripts/gen_hand_mjcf.py  ──► assets/hand/inmoov_i2.xml  (MuJoCo)
              ──► control/kinematics.py      ──► FK / IK
              ──► scripts/dump_hand_json.py  ──► viewer/hand.json          (Three.js)

Frame: wrist origin at (0,0,0). +y points along the palm toward the fingertips,
+z is up (palm-back), +x is lateral. A finger at yaw=0 extends along +y and curls
toward -z. The thumb has a non-zero yaw for opposition.
Units are SI (metres, radians) everywhere in code; mm only appear here as inputs.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MM: float = 0.001  # millimetres -> metres

# Phalanx link lengths (proximal, middle, distal) = PIN-TO-PIN distances, NOT the
# printed part lengths. The real parts are 50 / 39 / 22 mm long, but each part's
# distal tongue inserts INTO the next part's clevis and shares its M3 pin — ~7 mm
# of overlap per joint. Using part lengths as links (the earlier bug) makes it
# geometrically impossible for the meshes to overlap: every joint showed a 5 mm
# void ("beads on a string", user screenshot 2026-07-17). Pin-to-pin: 43 / 32,
# distal tip keeps its full 22 mm (no further joint). Fingertip reach = 97 mm,
# consistent with the physical assembly (50+39+22 - 2x7 overlap).
# (distal = 17: the 22 mm tip part minus its 5 mm pin inset — no further joint,
# so the mesh set back by the pin inset ends exactly at the kinematic tip.)
# Kinematic links are HINGE-TO-HINGE, i.e. the pin-bore separation measured on the
# printed parts (37.03 / 26.10 / 12.31 mm), not the parts' overall envelope. The old
# 43/32/17 values were ~6 mm long per link, which left every clevis sitting past its
# pin instead of concentric with it.
LINKS: tuple[float, float, float] = (37.03 * MM, 26.10 * MM, 12.31 * MM)

# Per-joint curl limits (lo, hi) in radians: MCP, PIP, DIP.
JOINT_LIMITS: tuple[tuple[float, float], ...] = (
    (0.0, math.radians(90)),
    (0.0, math.radians(100)),
    (0.0, math.radians(70)),
)

WRIST_RANGE: tuple[float, float] = (math.radians(-45), math.radians(45))

# Thumb carpometacarpal (CMC) base — the 2 DOF that make the thumb opposable:
#   opposition swings the thumb across the palm toward the finger pads,
#   flexion tilts the thumb base down. (2 spare forearm servos on real hardware.)
THUMB_CMC_OPP_RANGE: tuple[float, float] = (0.0, 1.6)   # rad — swing across the palm
# 2nd CMC servo = the i2 "double actuation": ROLLS the thumb about its own long
# axis (pro/supination), turning its curl plane toward the palm centre.
THUMB_CMC_FLEX_RANGE: tuple[float, float] = (0.0, 1.5)

# Palm box (half-sizes, metres) and forearm box, for the assembled model.
PALM_HALF: tuple[float, float, float] = (0.040, 0.028, 0.009)   # x,y,z half-extents (real palm)
PALM_CENTER: tuple[float, float, float] = (0.0, 0.012, 0.0)
# Forearm stub sits BEHIND the real wrist-bracket mesh (bracket spans world
# y -71..-209 mm); slimmer than the bracket so the printed part reads as the
# structure and nothing overlaps the palm (whose mesh reaches back to y=-71 mm).
FOREARM_HALF: tuple[float, float, float] = (0.028, 0.045, 0.014)
FOREARM_CENTER: tuple[float, float, float] = (0.0, -0.255, 0.0)

# --- Physical hardware (the user's actual build) ---------------------------------
# TENDON-DRIVEN: MG995 position servos live in the FOREARM and pull tendons
# routed through PTFE (2x3 mm) Bowden tubes to each finger; printed springs return
# the fingers (passive extension). SS49E linear Hall sensors read a magnet on each
# joint -> per-joint absolute angle (closed-loop feedback + contact detection).
# (The official i2 BOM lists JX/PDI-6225MG 25 kg*cm; this build uses 6x MG995 —
# ~11 kg*cm at 6 V — which still comfortably exceeds the tendon loads here.)
MOTORS_IN_ARM = True
SERVO_MODEL = "MG995"
SERVO_RANGE_DEG = 180                 # position servo
SERVO_PWM: tuple[int, int] = (500, 2500)   # microseconds
SERVO_TORQUE_KGCM = 11.0              # MG995 stall @ 6 V (~9.4 @ 4.8 V)
SERVO_STALL_NM = SERVO_TORQUE_KGCM * 0.0980665   # kg*cm -> N*m  (~2.45)
SERVO_SPEED_S_PER_60DEG = 0.16        # ~0.16 s/60deg
SERVO_COUNT = 6                       # FITTED on this build: 5 finger tendons + wrist
HALL_SENSOR = "SS49E"                 # linear Hall + magnet, per-joint angle
# FITTED: one Hall module per fingertip (5). The UNO exposes 6 analog inputs, so a
# 5-sensor fingertip set is the practical ceiling without a second board; the
# firmware reads them on A0..A4.
HALL_COUNT = 5

# Passive finger-return springs, modelled as joint springs (rest = extended).
SPRING_STIFFNESS = 0.05               # N*m/rad (tune to the real springs)
SPRING_DAMPING = 0.02
SPRING_REF = 0.0                      # extended at rest

# One tendon (one arm servo) flexes each finger; the spring returns it.
TENDON_PER_FINGER = True

# Servo allocation (ASSUMPTION — refine once parts are weighed/confirmed):
#   5 finger flexors + 1 wrist + 1 thumb opposition = 7 used, 3 spare.
SERVO_ALLOCATION = {
    "pinky": 1, "ring": 1, "middle": 1, "index": 1,
    "thumb": 1, "wrist": 1, "thumb_opposition": 1,
}


@dataclass(frozen=True)
class Finger:
    """One finger: where its base sits, which way it points, and its phalanges."""
    name: str
    base: tuple[float, float, float]                 # MCP position, palm frame (m)
    yaw: float                                       # abduction in palm plane (rad)
    links: tuple[float, ...] = LINKS
    joint_limits: tuple[tuple[float, float], ...] = JOINT_LIMITS

    @property
    def n_joints(self) -> int:
        return len(self.links)

    @property
    def forward(self) -> tuple[float, float, float]:
        """Unit extension direction when the finger is straight (yaw applied)."""
        return (math.sin(self.yaw), math.cos(self.yaw), 0.0)

    @property
    def curl_axis(self) -> tuple[float, float, float]:
        """Hinge axis (perpendicular to forward and to +z) — the curl rotation axis."""
        return (math.cos(self.yaw), -math.sin(self.yaw), 0.0)

    @property
    def length(self) -> float:
        return sum(self.links)


def _finger(name: str, x_mm: float, y_mm: float, yaw_deg: float) -> Finger:
    return Finger(name=name, base=(x_mm * MM, y_mm * MM, 11 * MM), yaw=math.radians(yaw_deg))


# i2 thumb: TWO phalanges only (not three), mounted at the palm's radial EDGE and
# angled across the palm (yaw) so flexion + opposition carry the pad toward the
# finger pads. Lower z than the fingers (palmar offset) so it isn't embedded in
# the palm slab and meets the fingertips as they curl.
# Longer thumb (proximal 34 / distal 36 mm): the real i2 thumb is the longest digit
# and its metacarpal places the knuckle well forward — modelled here by a long 2-link
# thumb based at the DISTAL-radial palm corner (see _thumb), which is what makes a
# true thumb<->index pinch geometrically reachable (reachability re-derivation,
# reports/_pinch_solve.py: analytic min pad gap 0.1 mm vs 28 mm for the old mount).
# Same hinge-to-hinge basis as LINKS. The thumb distal uses the tip mesh stretched
# 30/22 in y, so its bore separation scales with it: 12.31 * 30/22 = 16.79 mm.
THUMB_LINKS: tuple[float, float] = (37.03 * MM, 16.79 * MM)  # pin-to-pin (prox part=50, 7mm clevis overlap; distal = stretched tip part minus pin inset)
THUMB_JOINT_LIMITS: tuple[tuple[float, float], ...] = (JOINT_LIMITS[0], JOINT_LIMITS[1])


def _thumb() -> Finger:
    # Mount at the palm's DISTAL-radial corner (y≈44 mm, level with the finger MCPs;
    # the real thumb's long metacarpal puts its knuckle this far forward). Rest yaw
    # abducts the thumb OUT to the radial side, in-plane (positive z => never dangles
    # under the palm = never "inverted"). Opposition (2nd CMC servo) then swings the
    # long thumb across the palm so its pad meets the curled index pad — a real pinch.
    # Base sits at the palm's radial-PALMAR corner, below the palm slab (z=-17mm; prox capsule r=6mm must clear the palm collider bottom at z=-9mm)
    # like the real mount — at z=0 the thumb's proximal clevis physically overlaps
    # the palm plate (rest-pose collider contact, confirmed in MuJoCo).
    return Finger(name="thumb", base=(-30 * MM, 30 * MM, -8 * MM),
                  yaw=math.radians(-42), links=THUMB_LINKS,
                  joint_limits=THUMB_JOINT_LIMITS)


# RIGHT hand, dorsal view (back up, fingers +y): the thumb sits on the LEFT
# (radial) side next to the index. x is mirrored vs the proposal's original
# left-hand listing so the printed RIGHT hand matches the model.
FINGERS: tuple[Finger, ...] = (
    _finger("pinky", 24, 38, 0),
    _finger("ring", 8, 41, 0),
    _finger("middle", -8, 45, 0),
    _finger("index", -22, 42, 0),
    _thumb(),
)

FINGER_NAMES: tuple[str, ...] = tuple(f.name for f in FINGERS)


def get_finger(name: str) -> Finger:
    for f in FINGERS:
        if f.name == name:
            return f
    raise KeyError(f"unknown finger {name!r}; known: {FINGER_NAMES}")


def clamp_joint(finger: Finger, joint_idx: int, angle: float) -> float:
    lo, hi = finger.joint_limits[joint_idx]
    return max(lo, min(hi, angle))


# --- Mesh + mass assets ----------------------------------------------------------
from pathlib import Path  # noqa: E402

MESH_DIR = Path(__file__).resolve().parents[2].parent / "assets" / "hand" / "meshes"
PLA_DENSITY_G_CM3 = 1.24
EFFECTIVE_FILL = 0.55   # walls+infill effective fill for STL-only parts (no gcode)


def body_mass(stem: str, mass_table: dict, solid_cm3: float | None = None) -> float:
    """Real printed mass (grams): gcode grams if known, else estimated from solid
    volume as solid_cm3 * PLA_DENSITY * EFFECTIVE_FILL."""
    rec = mass_table.get(stem)
    if rec and rec.get("mass_g"):
        return float(rec["mass_g"])
    if solid_cm3 is not None:
        return float(solid_cm3) * PLA_DENSITY_G_CM3 * EFFECTIVE_FILL
    raise KeyError(f"no mass for {stem!r} and no solid_cm3 given")
