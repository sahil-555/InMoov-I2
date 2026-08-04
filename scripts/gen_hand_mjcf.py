"""Generate the assembled MuJoCo model assets/hand/inmoov_i2.xml from handspec.py.

Hardware-faithful: tendon-driven (one fixed tendon + one arm servo per finger),
passive joint springs for finger return (rest = extended), and a jointpos sensor
per joint modelling the SS49E Hall feedback. Pure text generation (no mujoco import):
    python scripts/gen_hand_mjcf.py
Positive tendon control flexes the finger; releasing it lets the spring re-extend.
"""
from __future__ import annotations

import dataclasses
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from inmoov_grasp.common import handspec as hs  # noqa: E402
from inmoov_grasp.sim.gcode_mass import build_mass_table  # noqa: E402

# --- gcode-derived per-body masses (kg) ------------------------------------------
_MASS = build_mass_table(ROOT / "3d textures")
_FINGERS_G = hs.body_mass("i2_FingersX5V2", _MASS)                 # printed mass, 5 fingers
_TIPS_G = hs.body_mass("i2_FingersTipX5V2", _MASS)                # 5 fingertips
_PALM_G = (hs.body_mass("i2_HandPDI6225V2", _MASS, solid_cm3=59.97)  # STL-only, estimated
           + hs.body_mass("i2_HandCoverV1", _MASS)                # cover (gcode)
           + hs.body_mass("i2_PalmCoverV2", _MASS))               # cover (gcode)
_N_PHALANX = sum(f.n_joints for f in hs.FINGERS)                  # 4x3 + thumb 2 = 14
_PH_KG = _FINGERS_G / _N_PHALANX / 1000.0                         # per phalanx
_TIP_KG = _TIPS_G / len(hs.FINGERS) / 1000.0                      # per fingertip
_PALM_KG = _PALM_G / 1000.0

R = (0.0070, 0.0060, 0.0050)  # capsule collider radii proximal..distal.
# Sized as close to the visible printed-phalanx half-width (~10.0/8.6/7.4 mm) as the
# grasp/pinch tests allow, so an object contacts near the finger's SKIN instead of
# several mm inside it. (8/7/6 mm was measured to break test_thumb_pinches_index.)
JN = ("mcp", "pip", "dip")

# Grippy contact: the fingertips/palm get silicone pads (high friction ~1.5-2);
# friction 2 also makes the grasp hold robustly (friction 1 is knife-edge brittle).
FRICTION = "2 0.1 0.1"

# NOTE: a full stiff-contact re-tune was attempted (implicitfast integrator, elliptic
# cone, stiff solref/solimp, higher finger kp, added damping) to stop objects visually
# sinking into the fingers. It was methodically validated and REJECTED: stiff contacts
# make the firm grasp miss small objects (24 mm) and pin huge ones (120 mm) to the palm,
# breaking the realistic 24-60 mm envelope. The soft-contact model below is correct;
# its settled penetration is already ~0.3 mm (the visible overlap is the decorative
# finger mesh being wider than the hidden capsule collider — cosmetic, not physical).
FINGER_KP = 2               # tendon-actuator gain

# Mesh assets emitted into the <asset> block (files live in assets/hand/meshes/).
# Palm: real STL as the *visual*; collider is a box (the cupped palm's convex hull
# over-fills the compressed grasp workspace and breaks grasp physics — design's
# documented primitive-collider fallback). Fingertips get mesh hull colliders (Task 5).
MESH_FILES = ["palm_visual.obj"] + [f"fingertip_{i}.obj" for i in range(5)]

# Palm STL is in its own frame: lateral=X, thickness=Y, length=Z, origin at a corner.
# Map it into the model frame (+y toward fingertips, +z up): rotate -90 deg about X
# (length Z -> +Y), then translate to centre laterally and sit on the finger plane.
PALM_MESH_EULER = "-1.5708 0 0"
PALM_MESH_POS = (-0.045, 0.0, 0.019)

# Opposition rotates about palm-normal (z). Sign chosen so +opp swings the thumb
# TOWARD the finger pads on the RIGHT hand (validated by the opposition test).
THUMB_OPP_AXIS = "0 0 -1"

# Fixed CMC mount tilt (euler, rad) of the whole thumb base. 0 = thumb rests
# in-plane (natural, abducted), opposition drives the cross-palm motion. A large
# down-tilt reaches a tighter pinch but makes the thumb dangle under the palm.
THUMB_BASE_EULER = "0 0 0"


def _v(t) -> str:
    return " ".join(f"{x:.6g}" for x in t)


# HandPDI6225V2 is ~107 mm long but the handspec kinematic palm is ~45 mm; squash
# the visual's length (STL-Z) so the palm ends at the finger bases and stays clear
# of the grasp/camera column (a longer palm blanks the top-down object detection).
PALM_VISUAL_SCALE = "1 1 0.42"

# --- REAL printed-part assembly --------------------------------------------------
# Mount the user's actual InMoov i2 meshes as the visible skin. One generic phalanx
# mesh per joint (the real fingers are identical parts), reused across all fingers.
REAL_MESHES = {
    "real_prox": "real/prox_oriented.obj",   # proximal phalanx (50 mm), joint at origin
    "real_mid":  "real/mid_oriented.obj",    # middle phalanx   (39 mm)
    "real_tip":  "real/tip_oriented.obj",    # fingertip        (22 mm)
    "real_palm": "real/palm_oriented.obj",   # solid hand body (HandPDI6225V2), model frame
    "real_wrist": "real/wrist_oriented.obj",  # wrist bracket (i2_WristLargeV2), origin at
                                               # the palm-attachment interface, body y<=0
                                               # (see reports/_wrist_prep.py)
    # Covers that CLOSE the hand like the official i2 build (both Ry180 from print
    # orientation, picked visually against the palm plate — reports/_close_hand.py):
    "real_hand_cover": "real/hand_cover_oriented.obj",  # dorsal skin, InMoov logo up
    "real_palm_cover": "real/palm_cover_oriented.obj",  # palmar skin, smooth face down
}
# Native +y length of each phalanx mesh (m) — used to y-scale the mesh onto a body
# whose link length differs (e.g. the shorter thumb).
REAL_MESH_LEN = {"real_prox": 0.050, "real_mid": 0.039, "real_tip": 0.022}
_PHALANX_MESH = ("real_prox", "real_mid", "real_tip")
# The thumb's 2nd phalanx link is 30 mm; stretch the 22 mm tip mesh to fit so the
# thumb tip still reads as a rounded fingertip. (MuJoCo scale is per-mesh-asset.)
# A pure y-only stretch visibly balloons the mesh's rounded pad into an egg shape
# (round-trip verified: render_tune4b_thumb_tip.png vs render_tune4b_normal_tip.png);
# widening x/z a bit (still safely under the proximal phalanx's own radius, so the
# tip never bulges past the shaft it's mounted on) softens that anisotropy while
# keeping the y-factor exactly link_length/native_length (30/22) — that one must
# stay exact or the visual mesh falls short of the true kinematic/collider length.
SCALED_MESHES = {"real_thumb_tip": ("real/tip_oriented.obj", f"1.15 {30/22:.4f} 1.15")}
# Real forearm parts, oriented long-axis +y (reports/_arm_prep.py). Mounted as decorative
# forearm skin behind the wrist. Tuned poses in _forearm_arm_xml().
ARM_MESHES = {
    "arm_shell": "real/arm/HighArmSideV3.obj",  # curved forearm cover
    "arm_frame": "real/arm/LowArmSideV3.obj",   # forearm structural frame
    "arm_elbow": "real/arm/robpart2V4.obj",     # elbow / upper-arm base
}
# The raw InMoov arm STLs carry no assembly transforms (they mount as floating,
# misfit parts), so the forearm keeps the open servo bed — like the real i2 — and the
# arm is completed past the elbow with clean primitives instead of the raw meshes.
ARM_REAL_MESHES = False
# Place the solid hand-body mesh so its distal edge meets the finger bases. The
# mesh's own origin is at its centroid (native y in [-59.2, 59.2] mm), so this only
# controls the distal edge; z is chosen to minimize the seam gap/overlap between
# the mesh's real (non-flat) finger-base surface and the fingers' flat z=11 mm MCP
# height across all 4 fingers (measured via reports/_seam_fit.py: gap was 2.2-5.0 mm
# at z=0, minimax-optimal at +3.6 mm -> gap/overlap <=1.4 mm at every finger).
REAL_PALM_POS = (0.0, -0.012, 0.0096)  # z chosen so the MCP row passes THROUGH the
# palm thickness (59%) instead of sitting on its dorsal edge (96%), which made the
# fingers read as hinged off the back of a flat plate rather than mounted in the hand.
# Wrist bracket mesh origin is its palm-attachment interface (y=0 in its own
# frame, body extends to y<=0). The palm mesh's own origin is at its CENTROID
# (native y in [-59.2, 59.2] mm, not at an edge) so mounting the wrist at the same
# y as the palm buried it ~59 mm deep inside the palm shell (confirmed by per-mesh
# color render: render_tune2_wrist_seam_persp.png showed the palm poking through a
# hole in the wrist mesh). Mount the wrist's interface flush against the palm
# mesh's actual proximal (back) face instead: REAL_PALM_POS.y + palm-local y-min.
# z tracks the palm's z shift so the two meshes stay level with each other.
REAL_WRIST_POS = (0.0, -0.012 - 0.05919, 0.0036)

# The wrist HINGE must sit at the real palm<->wrist-bracket interface (the palm
# mesh's proximal face, y = REAL_WRIST_POS.y), not at the palm body origin (y=0,
# which is mid-palm on the 118 mm real hand body). A mid-palm hinge makes the hand
# pivot around its own middle and leaves 71 mm of palm jutting behind the "wrist" —
# visually the fingers read as emerging from the wrong end of the wrist assembly.
WRIST_AXIS_POS = (0.0, REAL_WRIST_POS[1], 0.0)

# --- bolted-joint look ------------------------------------------------------------
# Each phalanx mesh is set back NEST along its own axis so its proximal clevis wraps
# the previous segment's rounded end (the printed parts pin together like the real
# hand). Each hinge carries flush M3-style hardware: a slim steel pin shaft that
# stays INSIDE the clevis walls plus a small flush head/nut face at each side —
# per-joint half-widths because the clevis narrows toward the fingertip. (A fat
# near-black pin poking past the walls reads as a blob, not a bolt.)
NEST = 0.005
# --- hinge-concentricity correction -------------------------------------------------
# Each printed phalanx must rotate about its PIN BORE, not about the mesh centroid.
# Measured (grid-search circle fit, 100% angular coverage) the bore sat 2.6-3.6 mm off
# the hinge origin on every phalanx, which compounds over three joints and produces the
# "exploded"/proud-knuckle profile. These offsets, in body frame (x, y, z) metres, put
# the bore back on the hinge axis. Visual meshes only - colliders are unaffected.
# InMoov i2 mating convention (confirmed against the physical build):
#   palm = FEMALE clevis  ->  phalanx presents MALE tongue at its PROXIMAL end,
#   and its own FEMALE clevis distally receives the next phalanx's MALE tongue.
# The shipped STL is authored female-at-y0 / male-at-ymax, so each phalanx is rotated
# 180 deg about the dorsal (z) axis and then translated so the MALE-END PIN BORE
# (measured r = 1.6-2.4 mm, i.e. M3 clearance) lands exactly on the hinge origin.
MALE_BORE = (            # native-mesh (y, z) of the male-end pin hole, metres
    (0.04368, -0.00042),   # proximal
    (0.03210, -0.00064),   # middle
    (0.01481, -0.00135),   # distal / tip
)
PHALANX_FLIP = ' euler="0 0 3.141593"'   # male end forward, dorsal face preserved
BOLT_HW = (0.0080, 0.0064, 0.0064)   # pin half-width per joint (MCP, PIP, DIP)
BOLT_STEEL = "0.55 0.56 0.60 1"

# --- Hall feedback + passive return springs (visible hardware) --------------------
# The physics already models these (jointpos sensors + joint stiffness/springref);
# these geoms give them a BODY so the render shows the real electromechanics:
#   * SS49E linear Hall sensor: TO-92 epoxy package (~4x3x1.5 mm) + tinned legs,
#     clipped to the dorsal side of the knuckle beside the pin.
#   * Ø2.5x1 mm disc magnet: pressed into the pin so it rotates under the sensor.
#   * printed return spring: a steel coil wrapping the MCP pin dorsally (one per
#     finger, exactly as the real i2 extends the digit when the tendon releases).
# All are decorative: contype/conaffinity 0, mass 0 (mass lives on the colliders).
# Measured phalanx half-widths are 9.9 / 8.0 / 8.1 mm, so the old 11.5 mm offset left
# the sensor floating in free space beside every finger. Seat it ON the side wall.
# The Hall PCB PROTRUDES from the distal housing (tip half-width 8.1 mm) so its
# sensing face can see the magnet in the silicone pad. Straddle the wall, do not bury.
HALL_LAT = 0.0092         # lateral offset of the sensor package from the pin (m)
# Layering at the finger, dorsal -> palmar, as on the real hand:
#   return spring (top)  ->  Hall sensor + wires (middle)  ->  tendon line (bottom).
# Spring and Hall were only 0.6 mm apart and read as one lump; separated here.
HALL_DZ = 0.0000          # middle layer: on the joint centreline
# Silicone fingertip pad cast from i2_FingersMoldX5V3, with the disc magnet
# (2.5 x 1 mm) embedded in it facing the Hall PCB.
SIL_R = 0.0072            # pad radius (m)
SIL_LEN = 0.0060          # pad length along the finger (m)
TIP_MAG_R = 0.00125       # disc magnet radius (m)
MAGNET_R = 0.00125        # Ø2.5 mm disc
# Return-spring coil: slim + tight so it reads as one clean spring per finger, not a
# tangle across the knuckle row (earlier fat 3-turn coils looked like a mess).
SPRING_R = 0.0028         # coil radius (wraps the pin)
SPRING_TURNS = 4.0
SPRING_SEGS = 32
SPRING_WIRE = 0.00065     # coil wire thickness
SPRING_HALFW = 0.0055     # coil half-length along the pin axis
# clevis half-height at the joint is ~6.1 mm; keep coil outer radius inside that.
SPRING_DZ = 0.0042        # top layer: coil clears the Hall body below it
# Decorative fishing-line tendon on the palmar side of each phalanx (the real i2 is
# driven by braided fishing line from the forearm servos).
TENDON_LINE = "0.86 0.85 0.80 1"   # off-white braided line
TENDON_R = 0.00045


def _assets_xml() -> str:
    lines = ["  <asset>"]
    # Studio backdrop + grounded floor for a proper render (flat grey read as a CAD dump).
    lines.append('    <texture name="skybox" type="skybox" builtin="gradient" '
                 'rgb1="0.18 0.20 0.25" rgb2="0.03 0.04 0.06" width="512" height="512"/>')
    lines.append('    <texture name="grid" type="2d" builtin="checker" rgb1="0.15 0.16 0.19" '
                 'rgb2="0.19 0.20 0.24" width="512" height="512"/>')
    lines.append('    <material name="floor" texture="grid" texrepeat="10 10" '
                 'reflectance="0.18" specular="0.4" shininess="0.4"/>')
    for f in MESH_FILES:
        name = f[:-4]
        scale = f' scale="{PALM_VISUAL_SCALE}"' if name == "palm_visual" else ""
        lines.append(f'    <mesh name="{name}" file="{f}"{scale}/>')
    # REAL printed InMoov i2 parts (assets/hand/meshes/real/*_oriented.obj), used as
    # the visible skin of the articulated hand: one phalanx mesh per joint + the solid
    # hand body as the palm. Origins are at the proximal joint, long axis +y.
    for name, file in REAL_MESHES.items():
        lines.append(f'    <mesh name="{name}" file="{file}"/>')
    for name, (file, scale) in SCALED_MESHES.items():
        lines.append(f'    <mesh name="{name}" file="{file}" scale="{scale}"/>')
    # Real InMoov forearm parts (converted + oriented by reports/_arm_prep.py). Off by
    # default — the raw STLs carry no assembly transforms and mount as misfit parts.
    if ARM_REAL_MESHES:
        for name, file in ARM_MESHES.items():
            lines.append(f'    <mesh name="{name}" file="{file}"/>')
    # Materials: warm glossy PLA like the real prints (official photos), polished
    # steel for the joint hardware — flat grey default read as untextured CAD.
    lines.append('    <material name="pla" specular="0.5" shininess="0.42" reflectance="0.08" rgba="0.95 0.94 0.9 1"/>')
    lines.append('    <material name="pla_grey" specular="0.45" shininess="0.35" reflectance="0.06" rgba="0.74 0.75 0.78 1"/>')
    lines.append('    <material name="steel" specular="0.95" shininess="0.9" reflectance="0.3" rgba="0.62 0.63 0.66 1"/>')
    lines.append('    <material name="rubber_blk" specular="0.15" shininess="0.1" rgba="0.12 0.12 0.14 1"/>')
    # Hall hardware: black epoxy TO-92, tinned legs, nickel magnet, blued spring steel.
    lines.append('    <material name="hall_epoxy" specular="0.3" shininess="0.25" rgba="0.08 0.08 0.09 1"/>')
    lines.append('    <material name="hall_leg" specular="0.85" shininess="0.75" reflectance="0.25" rgba="0.78 0.79 0.82 1"/>')
    lines.append('    <material name="magnet" specular="0.95" shininess="0.9" reflectance="0.35" rgba="0.82 0.83 0.86 1"/>')
    lines.append('    <material name="spring_steel" specular="0.95" shininess="0.85" reflectance="0.3" rgba="0.66 0.70 0.76 1"/>')
    lines.append('    <material name="silicone" specular="0.25" shininess="0.55" rgba="0.30 0.32 0.36 1"/>')
    lines.append('    <material name="pcb" specular="0.2" shininess="0.3" rgba="0.05 0.22 0.12 1"/>')
    lines.append('    <material name="tendon_line" specular="0.3" shininess="0.2" rgba="0.86 0.85 0.8 1"/>')
    # Servo hardware in the forearm bed.
    lines.append('    <material name="servo_body" specular="0.15" shininess="0.2" rgba="0.10 0.12 0.20 1"/>')
    lines.append('    <material name="servo_horn" specular="0.5" shininess="0.4" rgba="0.90 0.90 0.92 1"/>')
    lines.append('    <material name="bed" specular="0.15" shininess="0.2" rgba="0.16 0.17 0.20 1"/>')
    lines.append("  </asset>")
    return "\n".join(lines)


def _silicone_tip_xml(ind: str, fx: float, fy: float, link: float) -> list[str]:
    """Silicone fingertip pad + embedded disc magnet at the distal end of the tip.
    This is the part cast from i2_FingersMoldX5V3; without it the printed tip renders
    as an open socket."""
    g: list[str] = []
    y0 = link - 0.0015                       # pad starts just inside the printed tip
    y1 = y0 + SIL_LEN
    g.append(f'{ind}<geom type="capsule" fromto="{fx*y0:.6g} {fy*y0:.6g} 0 '
             f'{fx*y1:.6g} {fy*y1:.6g} 0" size="{SIL_R:.6g}" contype="0" '
             f'conaffinity="0" mass="0" material="silicone"/>')
    # disc magnet embedded in the pad, facing the Hall PCB
    ym = y0 + SIL_LEN * 0.5
    g.append(f'{ind}<geom type="cylinder" fromto="{fx*ym:.6g} {fy*ym:.6g} 0.0030 '
             f'{fx*ym:.6g} {fy*ym:.6g} 0.0040" size="{TIP_MAG_R:.6g}" contype="0" '
             f'conaffinity="0" mass="0" material="magnet"/>')
    return g


SHOW_HALL_HARDWARE = False   # the TO-92 package + legs read as a part poking out of
# the finger sideways; the Hall feedback itself is modelled by the jointpos sensors and
# is unaffected by hiding this decorative geometry.


def _hall_xml(ind: str, ax: float, ay: float, fx: float, fy: float) -> list[str]:
    if not SHOW_HALL_HARDWARE:
        return []
    """SS49E Hall sensor + disc magnet at the joint (body-local origin = the pin).
    (ax, ay) is the pin (lateral) unit axis; (fx, fy) the finger-forward unit."""
    g: list[str] = []
    # Ø2.5x1 mm magnet pressed into the pin, rotates under the sensor.
    g.append(f'{ind}<geom type="cylinder" fromto="{ax*0.0075:.6g} {ay*0.0075:.6g} 0 '
             f'{ax*0.0085:.6g} {ay*0.0085:.6g} 0" size="{MAGNET_R:.6g}" contype="0" '
             f'conaffinity="0" mass="0" material="magnet"/>')
    # TO-92 epoxy package, clipped to the dorsal side beside the pin.
    cx, cy, cz = ax * HALL_LAT, ay * HALL_LAT, HALL_DZ
    g.append(f'{ind}<geom type="box" pos="{cx:.6g} {cy:.6g} {cz:.6g}" '
             f'size="0.0022 0.0016 0.0015" contype="0" conaffinity="0" mass="0" '
             f'material="hall_epoxy"/>')
    # three tinned legs running proximally (-forward) out of the package.
    for k in (-1, 0, 1):
        lx = cx + ax * 0.0011 * k
        ly = cy + ay * 0.0011 * k
        g.append(f'{ind}<geom type="capsule" fromto="{lx:.6g} {ly:.6g} {cz-0.0015:.6g} '
                 f'{lx - fx*0.004:.6g} {ly - fy*0.004:.6g} {cz-0.0032:.6g}" size="0.0003" '
                 f'contype="0" conaffinity="0" mass="0" material="hall_leg"/>')
    return g


def _spring_xml(ind: str, ax: float, ay: float, fx: float, fy: float) -> list[str]:
    """Passive return-spring coil wrapping the MCP pin on the dorsal (extensor) side.
    Rigid body-local helix (one per finger) — a faithful still of the printed spring
    that re-extends the digit when the flexor tendon releases."""
    import math
    pts = []
    for k in range(SPRING_SEGS + 1):
        t = k / SPRING_SEGS
        along = (t * 2 - 1) * SPRING_HALFW
        th = t * SPRING_TURNS * 2 * math.pi
        c, s = math.cos(th), math.sin(th)
        px = ax * along + SPRING_R * s * fx
        py = ay * along + SPRING_R * s * fy
        pz = SPRING_DZ + SPRING_R * c
        pts.append((px, py, pz))
    g: list[str] = []
    for (x0, y0, z0), (x1, y1, z1) in zip(pts, pts[1:]):
        g.append(f'{ind}<geom type="capsule" fromto="{x0:.6g} {y0:.6g} {z0:.6g} '
                 f'{x1:.6g} {y1:.6g} {z1:.6g}" size="{SPRING_WIRE:.6g}" contype="0" '
                 f'conaffinity="0" mass="0" material="spring_steel"/>')
    # End-hook "needles": the straightened wire loops at each coil end that hook onto the
    # anchor pins across the knuckle and hold the finger under return tension. Each end
    # runs from the last coil point out to a small anchor eyelet on the dorsal surface.
    (ex0, ey0, ez0) = pts[0]
    (ex1, ey1, ez1) = pts[-1]
    a0 = (fx * -0.004, fy * -0.004, SPRING_DZ)      # proximal anchor (toward the palm)
    a1 = (fx * (SPRING_HALFW + 0.006), fy * (SPRING_HALFW + 0.006), SPRING_DZ)  # distal anchor
    for (px, py, pz), (ax_, ay_, az_) in ((pts[0], a0), (pts[-1], a1)):
        g.append(f'{ind}<geom type="capsule" fromto="{px:.6g} {py:.6g} {pz:.6g} '
                 f'{ax_:.6g} {ay_:.6g} {az_:.6g}" size="{SPRING_WIRE:.6g}" contype="0" '
                 f'conaffinity="0" mass="0" material="spring_steel"/>')
        # anchor eyelet the needle hooks through
        g.append(f'{ind}<geom type="cylinder" fromto="{ax_ - ax_*0.15:.6g} {ay_ - ay_*0.15:.6g} {az_ - 0.0015:.6g} '
                 f'{ax_:.6g} {ay_:.6g} {az_ + 0.0015:.6g}" size="0.0011" contype="0" '
                 f'conaffinity="0" mass="0" material="steel"/>')
    return g


def _fishing_line_xml(ind: str, fx: float, fy: float, link: float, first: bool) -> list[str]:
    """A run of braided fishing line down the palmar (-z) side of one phalanx, from the
    joint toward the fingertip — the visible tendon of the real i2 hand."""
    z = -0.0052  # palmar offset (under the phalanx, clear of the collider capsule)
    x1, y1 = fx * (link - 0.002), fy * (link - 0.002)
    return [f'{ind}<geom type="capsule" fromto="0 0 {z:.6g} {x1:.6g} {y1:.6g} {z:.6g}" '
            f'size="{TENDON_R:.6g}" contype="0" conaffinity="0" mass="0" '
            f'material="tendon_line"/>']


def _finger_xml(f: hs.Finger, indent: str = "        ") -> str:
    fx, fy, _ = f.forward
    ax, ay, _ = f.curl_axis
    axis = (-ax, -ay, 0.0)  # negate so positive angle curls toward -z
    # fingertip mesh index = left->right rank by X centroid; use the canonical
    # base (the thumb's base is overridden to origin under its CMC wrapper).
    base_x = hs.get_finger(f.name).base[0]
    rank = sum(1 for g in hs.FINGERS if g.base[0] < base_x)
    n = len(f.links)
    lines: list[str] = []
    pos = f.base
    depth = 0
    tip = (0.0, 0.0, 0.0)
    for i, link in enumerate(f.links):
        ind = indent + "  " * depth
        bname = f"{f.name}_{('prox', 'mid', 'dist')[i]}"
        lines.append(f'{ind}<body name="{bname}" pos="{_v(pos)}">')
        lo, hi = f.joint_limits[i]
        lines.append(f'{ind}  <joint name="{f.name}_{JN[i]}" type="hinge" '
                     f'axis="{_v(axis)}" range="{lo:.6g} {hi:.6g}"/>')
        tip = (fx * link, fy * link, 0.0)
        is_thumb = f.name == "thumb"
        # distal capsule is visual-only (mass on the fingertip mesh); others carry
        # their phalanx mass so the body inertia is gcode-accurate.
        if i == n - 1:
            flags = ' contype="0" conaffinity="0" mass="0"'
        else:
            flags = f' mass="{_PH_KG:.6g}"'
        # The capsule is a HIDDEN collider (alpha 0); the real printed phalanx mesh is
        # the visible skin. The thumb's distal uses a stretched tip mesh; both thumb
        # meshes are yaw-rotated so the mesh +y aligns with the thumb's forward axis.
        lines.append(f'{ind}  <geom type="capsule" fromto="0 0 0 {_v(tip)}" '
                     f'size="{R[min(i, len(R)-1)]:.6g}"{flags} rgba="0 0 0 0"/>')
        # BOLTED joints: the phalanx mesh is set back NEST along its own axis so its
        # clevis knuckle wraps the previous segment's rounded end (the real parts pin
        # together), with flush M3 hardware along the hinge axis: slim steel shaft
        # inside the clevis + a small head/nut face flush against each side wall.
        mb = MALE_BORE[0] if i == 0 else (MALE_BORE[2] if i == n - 1 else MALE_BORE[1])
        if is_thumb and i == n - 1:
            # real_thumb_tip is the tip mesh scaled (1.15, 30/22, 1.15); its bore moves
            # with the mesh, so the compensating offset must scale identically.
            mb = (mb[0] * (30.0 / 22.0), mb[1] * 1.15)
        # The mesh is rotated about z by `rot` (pi for the fingers, pi - yaw for the
        # thumb). The male bore therefore lands at R(rot).(0, mb_y, mb_z); translate by
        # the negative of that so it returns to the hinge. Deriving the offset FROM the
        # rotation keeps thumb and fingers consistent -- using the forward vector instead
        # left the thumb bores ~7-8 mm off their hinges.
        rot = (math.pi - f.yaw) if is_thumb else math.pi
        nest = (mb[0] * math.sin(rot), -mb[0] * math.cos(rot), -mb[1])
        hw = BOLT_HW[min(i, len(BOLT_HW) - 1)]
        ax_, ay_ = axis[0], axis[1]
        lines.append(f'{ind}  <geom type="cylinder" fromto="{-ax_ * hw:.6g} {-ay_ * hw:.6g} 0 '
                     f'{ax_ * hw:.6g} {ay_ * hw:.6g} 0" size="0.0016" contype="0" '
                     f'conaffinity="0" mass="0" material="steel"/>')
        for s in (-1.0, 1.0):
            h0, h1 = s * hw, s * (hw + 0.0011)
            lines.append(f'{ind}  <geom type="cylinder" fromto="{ax_ * h0:.6g} {ay_ * h0:.6g} 0 '
                         f'{ax_ * h1:.6g} {ay_ * h1:.6g} 0" size="0.0030" contype="0" '
                         f'conaffinity="0" mass="0" material="steel"/>')
        if is_thumb:
            mesh = "real_prox" if i == 0 else "real_thumb_tip"
            # The thumb takes the SAME male-proximal flip as the fingers. Both the flip
            # and the CMC yaw are rotations about z, so they compose by addition; without
            # this the thumb received the flip's translation but not its rotation and
            # detached from the palm entirely.
            euler = f' euler="0 0 {math.pi - f.yaw:.6g}"'
        else:
            mesh = "real_tip" if i == n - 1 else ("real_prox" if i == 0 else "real_mid")
            # The tip part is authored rolled 180 deg about the finger's long axis
            # relative to prox/mid: measured face widths were 11.1 mm dorsal /
            # 10.8 mm palmar, i.e. mirrored versus 10.0/14.8 on the proximal phalanx.
            # Roll it back so every phalanx presents its wide pad face palmar.
            euler = PHALANX_FLIP
        lines.append(f'{ind}  <geom type="mesh" mesh="{mesh}" pos="{_v(nest)}" contype="0" '
                     f'conaffinity="0" mass="0" material="pla"{euler}/>')
        # visible feedback hardware: a Hall sensor + magnet at every joint, and the
        # printed return spring wrapping the base (MCP) pin of each finger.
        # HALL_COUNT = 5: one sensor per FINGERTIP, not one per joint (the real build
        # has five modules, read on A0..A4 - see handspec.HALL_COUNT and Appendix A).
        if i == n - 1:
            lines.extend(_hall_xml(ind + "  ", ax_, ay_, fx, fy))
            lines.extend(_silicone_tip_xml(ind + "  ", fx, fy, link))
        if i == 0:
            lines.extend(_spring_xml(ind + "  ", ax_, ay_, fx, fy))
        lines.extend(_fishing_line_xml(ind + "  ", fx, fy, link, i == 0))
        pos = tip
        depth += 1
    ind = indent + "  " * depth
    # fingertip convex-hull collider at the true tip: carries the distal phalanx +
    # fingertip printed mass.
    lines.append(f'{ind}<geom type="mesh" mesh="fingertip_{rank}" pos="{_v(tip)}" '
                 f'group="3" friction="{FRICTION}" mass="{_PH_KG + _TIP_KG:.6g}" rgba="0 0 0 0"/>')
    # functional FK marker only — invisible (the fat red debug balls cheapened
    # every render; user screenshot 2026-07-17)
    lines.append(f'{ind}<site name="{f.name}_tip" pos="{_v(tip)}" size="0.0015" rgba="1 .3 .3 0"/>')
    for d in range(depth - 1, -1, -1):
        lines.append(indent + "  " * d + "</body>")
    return "\n".join(lines)


def _body_xml(f: hs.Finger) -> str:
    """A finger; the thumb additionally gets a 2-DOF CMC base (opposition + flexion)
    wrapping its phalanx chain, which is what makes the thumb opposable."""
    if f.name != "thumb":
        return _finger_xml(f)
    o0, o1 = hs.THUMB_CMC_OPP_RANGE
    c0, c1 = hs.THUMB_CMC_FLEX_RANGE
    ind = "        "
    inner = _finger_xml(dataclasses.replace(f, base=(0.0, 0.0, 0.0)), indent=ind + "  ")
    # 2nd CMC DOF = the real i2 "double actuation": the second servo ROLLS the whole
    # thumb about its own long axis (pro/supination), turning the thumb's curl plane
    # toward the palm centre — not a plain x-axis base flexion.
    roll_axis = f.forward
    return "\n".join([
        f'{ind}<body name="thumb_base" pos="{_v(f.base)}" euler="{THUMB_BASE_EULER}">',
        f'{ind}  <inertial pos="0 0 0" mass="0.01" diaginertia="2e-6 2e-6 2e-6"/>',
        f'{ind}  <joint name="thumb_cmc_opp" type="hinge" axis="{THUMB_OPP_AXIS}" range="{o0:.6g} {o1:.6g}"/>',
        f'{ind}  <joint name="thumb_cmc_flex" type="hinge" axis="{_v(roll_axis)}" range="{c0:.6g} {c1:.6g}"/>',
        inner,
        f'{ind}</body>',
    ])


def _tendons_xml() -> str:
    lines = []
    for f in hs.FINGERS:
        joints = "\n".join(f'      <joint joint="{f.name}_{JN[i]}" coef="1"/>'
                           for i in range(f.n_joints))
        lines.append(f'    <fixed name="{f.name}_tendon">\n{joints}\n    </fixed>')
    return "\n".join(lines)


def _actuators_xml() -> str:
    wlo, whi = hs.WRIST_RANGE
    # kp=20: with the hinge at the real palm/bracket interface the hand's weight
    # acts on a ~71mm longer lever arm; kp=4 let the wrist droop at rest (broke the
    # pinch alignment). The real MG995 (~11 kg*cm at 6 V) holds this easily.
    lines = [f'    <position name="wrist_act" joint="wrist" '
             f'ctrlrange="{wlo:.6g} {whi:.6g}" kp="20"/>']
    for f in hs.FINGERS:
        flex_max = sum(hi for _, hi in f.joint_limits)  # tendon length range
        lines.append(f'    <position name="{f.name}_act" tendon="{f.name}_tendon" '
                     f'ctrlrange="0 {flex_max:.6g}" kp="{FINGER_KP}"/>')
    o0, o1 = hs.THUMB_CMC_OPP_RANGE
    c0, c1 = hs.THUMB_CMC_FLEX_RANGE
    # strong CMC hold: the MG995 has ample torque here, and the base must not
    # droop under grasp load (a weak hold collapses the cage).
    lines.append(f'    <position name="thumb_opp_act" joint="thumb_cmc_opp" '
                 f'ctrlrange="{o0:.6g} {o1:.6g}" kp="12"/>')
    lines.append(f'    <position name="thumb_cmc_flex_act" joint="thumb_cmc_flex" '
                 f'ctrlrange="{c0:.6g} {c1:.6g}" kp="12"/>')
    return "\n".join(lines)


def _sensors_xml() -> str:
    lines = []
    for f in hs.FINGERS:
        for i in range(f.n_joints):
            lines.append(f'    <jointpos name="{f.name}_{JN[i]}_hall" joint="{f.name}_{JN[i]}"/>')
    lines.append('    <jointpos name="wrist_hall" joint="wrist"/>')
    lines.append('    <jointpos name="thumb_cmc_opp_hall" joint="thumb_cmc_opp"/>')
    lines.append('    <jointpos name="thumb_cmc_flex_hall" joint="thumb_cmc_flex"/>')
    for f in hs.FINGERS:
        lines.append(f'    <tendonpos name="{f.name}_tendon_len" tendon="{f.name}_tendon"/>')
    return "\n".join(lines)


def _servo_bed_xml(ind: str) -> str:
    """The real i2 forearm servo bed: six standard (MG995-class) servos in two rows of
    three, each with a white output horn and a fishing-line takeoff, sitting in a printed
    cradle behind the wrist. Decorative (mass 0, non-colliding) — the tendon physics lives
    in the <tendon>/<actuator> blocks."""
    y0 = WRIST_AXIS_POS[1] - 0.035      # bed starts just behind the wrist bracket
    yc0 = y0 - 0.055                    # cradle centre
    g: list[str] = []
    # low printed tray with two short side walls — servos stand proud and visible.
    g.append(f'{ind}<geom type="box" pos="0 {yc0:.6g} -0.013" size="0.034 0.062 0.006" '
             f'material="bed" mass="0"/>')
    for x in (-0.031, 0.031):
        g.append(f'{ind}<geom type="box" pos="{x:.6g} {yc0:.6g} -0.003" '
                 f'size="0.003 0.062 0.010" material="pla" mass="0"/>')
    # 6 standard MG995-class servos: two rows of three, dark cases standing proud, each
    # with a white output horn and a fishing-line takeoff toward the wrist.
    sx, sy, sz = 0.0095, 0.018, 0.019
    for x in (-0.014, 0.014):
        for k in range(3):
            cy = y0 - 0.02 - k * 0.037
            g.append(f'{ind}<geom type="box" pos="{x:.6g} {cy:.6g} 0.004" '
                     f'size="{sx:.6g} {sy:.6g} {sz:.6g}" material="servo_body" mass="0"/>')
            # mounting tabs (the MG995 flange) + output horn on top toward the wrist end
            g.append(f'{ind}<geom type="box" pos="{x:.6g} {cy + sy + 0.002:.6g} 0.012" '
                     f'size="{sx:.6g} 0.003 0.003" material="servo_body" mass="0"/>')
            g.append(f'{ind}<geom type="cylinder" pos="{x:.6g} {cy + 0.010:.6g} {sz + 0.003:.6g}" '
                     f'size="0.006 0.0018" material="servo_horn" mass="0"/>')
            # fishing-line takeoff from the horn, forward toward the wrist channel
            g.append(f'{ind}<geom type="capsule" fromto="{x:.6g} {cy + 0.010:.6g} {sz + 0.004:.6g} '
                     f'{x * 0.35:.6g} {y0 + 0.015:.6g} 0.004" size="{TENDON_R:.6g}" '
                     f'material="tendon_line" mass="0"/>')
    return "\n".join(g)


_YM = WRIST_AXIS_POS[1]


def _forearm_arm_xml(ind: str) -> str:
    """Complete the arm past the servo bed: an elbow hinge joint, then a tapered
    upper-arm (bicep) segment angling up. Clean primitives — decorative, mass 0."""
    ye = _YM - 0.255                 # elbow centre, behind the servo bed
    g = []
    # elbow yoke: two printed side plates + a steel hinge pin across them
    for x in (-0.030, 0.030):
        g.append(f'{ind}<geom type="box" pos="{x:.6g} {ye + 0.01:.6g} 0.004" '
                 f'size="0.004 0.022 0.026" material="pla" mass="0"/>')
    g.append(f'{ind}<geom type="cylinder" fromto="-0.034 {ye:.6g} 0.004 0.034 {ye:.6g} 0.004" '
             f'size="0.006" material="steel" mass="0"/>')
    # elbow rubber boot over the joint
    g.append(f'{ind}<geom type="sphere" pos="0 {ye:.6g} 0.004" size="0.026" '
             f'material="rubber_blk" mass="0"/>')
    # upper arm (bicep): tapered shell angling up-and-back from the elbow
    g.append(f'{ind}<geom type="cylinder" fromto="0 {ye:.6g} 0.004 0 {ye - 0.055:.6g} 0.055" '
             f'size="0.032" material="pla" mass="0"/>')
    g.append(f'{ind}<geom type="cylinder" fromto="0 {ye - 0.055:.6g} 0.055 0 {ye - 0.10:.6g} 0.115" '
             f'size="0.037" material="pla" mass="0"/>')
    g.append(f'{ind}<geom type="sphere" pos="0 {ye - 0.10:.6g} 0.115" size="0.038" '
             f'material="pla" mass="0"/>')
    return "\n".join(g)


def build_xml() -> str:
    fingers_xml = "\n".join(_body_xml(f) for f in hs.FINGERS)
    wlo, whi = hs.WRIST_RANGE
    return f'''<mujoco model="inmoov_i2_hand">
  <compiler angle="radian" autolimits="true" meshdir="meshes"/>
  <option gravity="0 0 -9.81" timestep="0.002"/>
{_assets_xml()}
  <default>
    <joint damping="{hs.SPRING_DAMPING}" armature="0.01" stiffness="{hs.SPRING_STIFFNESS}" springref="{hs.SPRING_REF}"/>
    <geom friction="{FRICTION}"/>
  </default>
  <visual>
    <global offwidth="1280" offheight="960" azimuth="140" elevation="-18"/>
    <quality shadowsize="8192" offsamples="8"/>
    <headlight ambient="0.30 0.30 0.32" diffuse="0.38 0.38 0.40" specular="0.2 0.2 0.2"/>
    <map fogstart="2.5" fogend="5.5" znear="0.001"/>
    <rgba haze="0.12 0.13 0.16 1"/>
  </visual>
  <worldbody>
    <light name="key" pos="0.25 0.10 0.55" dir="-0.35 -0.15 -1" directional="false" castshadow="true" diffuse="0.92 0.90 0.86" specular="0.3 0.3 0.3"/>
    <light name="fill" pos="-0.35 -0.05 0.40" dir="0.5 0.15 -1" directional="false" castshadow="false" diffuse="0.32 0.35 0.42"/>
    <light name="rim" pos="0 -0.40 0.30" dir="0 1 -0.5" directional="false" castshadow="false" diffuse="0.45 0.47 0.55"/>
    <camera name="grasp_cam" pos="0 0.05 0.30" xyaxes="1 0 0 0 1 0"/>
    <geom name="floor" type="plane" pos="0 -0.06 -0.12" size="1 1 0.1" material="floor"/>
    <body name="forearm" pos="0 0 0">
      <!-- wrist cuff (short dark collar joining the hand to the forearm) -->
      <geom type="cylinder" fromto="0 {WRIST_AXIS_POS[1]:.6g} 0 0 {WRIST_AXIS_POS[1]-0.014:.6g} 0" size="0.022" material="rubber_blk" mass="0"/>
      <!-- forearm servo bed: 6 MG995 servos driving the fishing-line tendons -->
{_servo_bed_xml("      ")}
      <!-- real InMoov forearm skin (cover + elbow) -->
{_forearm_arm_xml("      ")}
      <body name="palm" pos="0 0 0">
        <joint name="wrist" type="hinge" axis="1 0 0" pos="{_v(WRIST_AXIS_POS)}" range="{wlo:.6g} {whi:.6g}" stiffness="0" springref="0"/>
        <geom type="mesh" mesh="real_palm" pos="{_v(REAL_PALM_POS)}" contype="0" conaffinity="0" material="pla_grey" mass="0"/>
        <geom type="mesh" mesh="real_hand_cover" pos="0 -0.012 0.014" contype="0" conaffinity="0" material="pla" mass="0"/>
        <geom type="mesh" mesh="real_palm_cover" pos="0 -0.012 -0.010" contype="0" conaffinity="0" material="pla" mass="0"/>
        <geom name="palm_collider" type="box" size="{_v(hs.PALM_HALF)}" pos="{_v(hs.PALM_CENTER)}" group="3" friction="{FRICTION}" mass="{_PALM_KG:.6g}" rgba="0 0 0 0"/>
{fingers_xml}
      </body>
    </body>
  </worldbody>
  <tendon>
{_tendons_xml()}
  </tendon>
  <actuator>
{_actuators_xml()}
  </actuator>
  <sensor>
{_sensors_xml()}
  </sensor>
</mujoco>
'''


def main() -> None:
    out = ROOT / "assets" / "hand" / "inmoov_i2.xml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_xml(), encoding="utf-8")
    n_act = 1 + len(hs.FINGERS)
    print(f"wrote {out} ({out.stat().st_size} bytes): {len(hs.FINGERS)} finger tendons "
          f"+ wrist = {n_act} servos ({hs.SERVO_MODEL}, in arm), springs + Hall sensors")


if __name__ == "__main__":
    main()
