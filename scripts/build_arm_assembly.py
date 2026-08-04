#!/usr/bin/env python3
"""Build the InMoov right arm (hand -> wrist rotation -> forearm -> elbow -> bicep).

1. Converts official InMoov STLs (assets/arm/stl, mm, print orientation) into
   centered, arm-frame OBJ meshes in metres (assets/arm/meshes).
2. Builds a PDI-6225MG servo mesh from primitives (the 'motor').
3. Emits assets/arm/scene_arm.xml: full arm with two demo joints
   (elbow hinge, forearm/wrist rotation) + the validated HAND subtree embedded.

Frame: +y runs elbow -> fingertips (matches the hand model), +z dorsal, +x lateral.
Elbow pivot at y=0. Placements are guide-level (renders/animation), not CAD-registered.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import trimesh

ROOT = Path(__file__).resolve().parents[1]
STL = ROOT / "assets" / "arm" / "stl"
MESHES = ROOT / "assets" / "arm" / "meshes"
MESHES.mkdir(exist_ok=True)
HAND_XML = ROOT / "assets" / "hand" / "inmoov_i2.xml"
OUT_XML = ROOT / "assets" / "arm" / "scene_arm.xml"

MM = 0.001


def rot(axis: str, deg: float) -> np.ndarray:
    ax = {"x": [1, 0, 0], "y": [0, 1, 0], "z": [0, 0, 1]}[axis]
    return trimesh.transformations.rotation_matrix(np.radians(deg), ax)


# name -> (stl file, list of rotations print-frame -> arm-frame)
# Print frame: z = build direction. Arm frame: +y along arm.
PARTS = {
    # forearm shells: printed standing (z along arm) -> x-90 maps z->+y
    "robpart2": ("robpart2V4.stl", [rot("x", -90)]),
    "robpart3": ("robpart3V4.stl", [rot("x", -90), rot("y", 180)]),
    "robpart4": ("robpart4V4.stl", [rot("x", -90)]),
    "robpart5": ("robpart5V4.stl", [rot("x", -90), rot("y", 180)]),
    "robring": ("RobRingV3.stl", [rot("x", -90)]),          # flat ring -> normal +y
    # forearm internals
    "servobed": ("RobServoBedV6.stl", []),  # already 111mm along y
    "pulleys": ("servo-pulleyX5.stl", [rot("x", -90)]),
    "tensioner": ("TensionerRightV1.stl", []),
    "cablefront": ("RobCableFrontV3.stl", []),
    "cableback": ("RobCableBackV3.stl", []),
    # wrist rotation stack
    "rotawrist1": ("RotaWrist1V4.stl", [rot("x", -90)]),
    "rotawrist2": ("RotaWrist2V3.stl", [rot("x", -90)]),
    "rotawrist3": ("RotaWrist3V3.stl", [rot("x", -90)]),
    "wristgears": ("WristGearsV5.stl", [rot("x", -90)]),
    "cableholderwrist": ("CableHolderWristV5.stl", []),
    # elbow
    "elbowshaftgear": ("elbowshaftgearV1.stl", [rot("y", 90)]),  # gear axis -> x (lateral)
    # bicep shells / structure
    "higharmside": ("HighArmSideV3.stl", [rot("y", 90)]),  # plate thickness -> x
    "lowarmside": ("LowArmSideV3.stl", [rot("y", 90)]),
    "reinforcer": ("ReinforcerV2.stl", [rot("y", 90)]),
    "armtopcover1": ("armtopcover1.stl", [rot("x", -90)]),
    "armtopcover2": ("armtopcover2.stl", [rot("x", -90)]),
    "armtopcover3": ("armtopcover3.stl", [rot("x", -90)]),
    # bicep rotation gearbox (the internal gears)
    "rotcenter": ("RotcenterV3.stl", [rot("x", -90)]),   # big base, axis -> y
    "rotgear": ("RotGearV6.stl", [rot("x", -90)]),       # main rotation gear, axis y
    "rotworm": ("RotWormV5.stl", []),                    # worm, axis stays lateral-ish
    "rotmit": ("RotMitV3.stl", [rot("x", -90)]),
    "rottit": ("RotTitV4.stl", [rot("x", -90)]),
    "gearholder": ("GearHolderV1.stl", []),
    "servobase": ("servobaseV1.stl", [rot("z", 90)]),
    "servoholder": ("servoholderV1.stl", [rot("z", 90)]),
    "spacer": ("spacerV1.stl", [rot("x", -90)]),
    "pistonbase": ("PistonbaseantiV2.stl", []),
    "piston": ("PistonanticlockV2.stl", [rot("x", -90)]),  # 88mm -> along y
}


def convert_parts() -> dict[str, tuple[float, float, float]]:
    dims = {}
    for name, (fname, rots) in PARTS.items():
        m = trimesh.load(str(STL / fname), force="mesh")
        for R in rots:
            m.apply_transform(R)
        m.apply_translation(-m.bounding_box.centroid)  # center at bbox center
        m.apply_scale(MM)
        out = MESHES / f"{name}.obj"
        m.export(str(out))
        dims[name] = tuple(np.round(m.extents, 4))
        print(f"{name:18s} {fname:26s} -> {dims[name]}")
    return dims


def build_servo_mesh() -> None:
    """PDI-6225MG: 40x20x40.5 body, flange, output shaft + horn disc."""
    body = trimesh.creation.box((0.0405, 0.020, 0.038))
    flange = trimesh.creation.box((0.0545, 0.020, 0.0025))
    flange.apply_translation((0, 0, 0.012))
    shaft = trimesh.creation.cylinder(radius=0.003, height=0.004)
    shaft.apply_translation((0.010, 0, 0.021))
    horn = trimesh.creation.cylinder(radius=0.010, height=0.002)
    horn.apply_translation((0.010, 0, 0.0245))
    servo = trimesh.util.concatenate([body, flange, shaft, horn])
    servo.apply_scale(1.0)
    servo.export(str(MESHES / "servo_pdi6225.obj"))
    print("servo_pdi6225  built from primitives")


def hand_fragment() -> tuple[str, str]:
    """Extract the palm subtree + hand assets from the validated hand XML."""
    xml = HAND_XML.read_text()
    # assets: keep mesh lines, retarget paths into ../hand/meshes/
    assets = []
    for m in re.finditer(r'<mesh name="([^"]+)" file="([^"]+)"( scale="[^"]+")?/>', xml):
        name, f, scale = m.group(1), m.group(2), m.group(3) or ""
        assets.append(f'    <mesh name="hand_{name}" file="../hand/meshes/{f}"{scale}/>')
    # palm body subtree (from <body name="palm" to its matching close before forearm close)
    start = xml.index('<body name="palm"')
    depth, i = 0, start
    while True:
        nb = xml.index("<body", i + 1) if "<body" in xml[i + 1:] else len(xml)
        ne = xml.index("</body>", i + 1)
        if nb < ne:
            depth += 1
            i = nb
        else:
            if depth == 0:
                end = ne + len("</body>")
                break
            depth -= 1
            i = ne
    palm = xml[start:end]
    palm = re.sub(r'mesh="([^"]+)"', r'mesh="hand_\1"', palm)
    # names must not collide with arm bodies/joints — prefix everything named
    for attr in ("body name", "joint name", "geom name", "site name"):
        palm = palm.replace(f'<{attr.split()[0]} name="', f'<{attr.split()[0]} name="h_')
    return "\n".join(assets), palm


def emit_xml(dims: dict) -> None:
    hand_assets, hand_palm = hand_fragment()

    arm_assets = "\n".join(
        f'    <mesh name="{n}" file="meshes/{n}.obj"/>' for n in PARTS
    ) + '\n    <mesh name="servo" file="meshes/servo_pdi6225.obj"/>'

    def g(mesh, pos, rgba="0.80 0.80 0.85 1", euler="0 0 0"):
        return (f'      <geom type="mesh" mesh="{mesh}" pos="{pos}" euler="{euler}" '
                f'rgba="{rgba}" contype="0" conaffinity="0" mass="0.01"/>')

    servos_fore = "\n".join(
        g("servo", f"{x:.3f} {y:.3f} -0.014", rgba="0.15 0.15 0.17 1")
        for i, (x, y) in enumerate([(-0.015, 0.055), (0.015, 0.055),
                                    (-0.015, 0.095), (0.015, 0.095),
                                    (-0.015, 0.135), (0.015, 0.135)])
    )

    xml = f"""<mujoco model="inmoov_right_arm">
  <compiler angle="radian" autolimits="true" meshdir="."/>
  <option gravity="0 0 0" timestep="0.002"/>
  <visual><global offwidth="1280" offheight="960"/></visual>
  <default>
    <joint damping="0.05" armature="0.01"/>
    <geom rgba="0.80 0.80 0.85 1"/>
  </default>
  <asset>
{arm_assets}
{hand_assets}
  </asset>
  <worldbody>
    <light name="key" pos="0.4 0.2 0.8" dir="-0.45 -0.2 -0.85" diffuse="0.75 0.75 0.75"/>
    <light name="fill" pos="-0.5 -0.3 0.5" dir="0.6 0.35 -0.6" diffuse="0.35 0.35 0.38"/>

    <!-- ===================== BICEP (above the elbow) ===================== -->
    <body name="bicep" pos="0 0 0">
      <geom type="mesh" mesh="higharmside" pos="0.048 -0.105 0" rgba="0.72 0.74 0.80 1" contype="0" conaffinity="0" mass="0.05"/>
      <geom type="mesh" mesh="lowarmside" pos="-0.048 -0.105 0" rgba="0.72 0.74 0.80 1" contype="0" conaffinity="0" mass="0.05"/>
      <geom type="mesh" mesh="reinforcer" pos="0.041 -0.100 0.010" rgba="0.68 0.70 0.76 1" contype="0" conaffinity="0" mass="0.02"/>
      <geom type="mesh" mesh="armtopcover1" pos="0 -0.075 0.045" rgba="0.72 0.74 0.80 1" contype="0" conaffinity="0" mass="0.02"/>
      <geom type="mesh" mesh="armtopcover2" pos="0 -0.135 0.046" rgba="0.72 0.74 0.80 1" contype="0" conaffinity="0" mass="0.02"/>
      <geom type="mesh" mesh="armtopcover3" pos="0 -0.190 0.040" rgba="0.72 0.74 0.80 1" contype="0" conaffinity="0" mass="0.02"/>

      <!-- rotation gearbox (internal): worm drive spins the whole lower arm -->
      <body name="rot_gearbox" pos="0 -0.150 0">
        <geom type="mesh" mesh="rotcenter" pos="0 -0.020 0" rgba="0.55 0.58 0.66 1" contype="0" conaffinity="0" mass="0.04"/>
        <geom type="mesh" mesh="rotgear" pos="0 0.018 0" rgba="0.90 0.62 0.15 1" contype="0" conaffinity="0" mass="0.03"/>
        <geom type="mesh" mesh="rotworm" pos="0.032 0.020 0.030" euler="0 1.5708 0" rgba="0.90 0.62 0.15 1" contype="0" conaffinity="0" mass="0.02"/>
        <geom type="mesh" mesh="rotmit" pos="0 -0.048 0" rgba="0.60 0.63 0.70 1" contype="0" conaffinity="0" mass="0.03"/>
        <geom type="mesh" mesh="rottit" pos="0 -0.070 0" rgba="0.60 0.63 0.70 1" contype="0" conaffinity="0" mass="0.03"/>
        <geom type="mesh" mesh="gearholder" pos="0.035 0.020 0.052" rgba="0.55 0.58 0.66 1" contype="0" conaffinity="0" mass="0.01"/>
        <geom type="mesh" mesh="spacer" pos="0 0.000 0" rgba="0.55 0.58 0.66 1" contype="0" conaffinity="0" mass="0.01"/>
        <geom type="mesh" mesh="servobase" pos="-0.010 -0.095 -0.020" rgba="0.55 0.58 0.66 1" contype="0" conaffinity="0" mass="0.02"/>
        <geom type="mesh" mesh="servoholder" pos="0.012 -0.095 -0.020" rgba="0.55 0.58 0.66 1" contype="0" conaffinity="0" mass="0.02"/>
        <geom type="mesh" mesh="servo" pos="0.000 -0.095 0.008" euler="1.5708 0 0" rgba="0.15 0.15 0.17 1" contype="0" conaffinity="0" mass="0.06"/>
        <geom type="mesh" mesh="pistonbase" pos="0 0.050 -0.040" rgba="0.60 0.63 0.70 1" contype="0" conaffinity="0" mass="0.02"/>
        <geom type="mesh" mesh="piston" pos="0 0.095 -0.040" rgba="0.60 0.63 0.70 1" contype="0" conaffinity="0" mass="0.02"/>
      </body>

      <!-- ===================== ELBOW ===================== -->
      <geom type="mesh" mesh="elbowshaftgear" pos="0.052 0 0" rgba="0.90 0.62 0.15 1" contype="0" conaffinity="0" mass="0.03"/>

      <body name="forearm" pos="0 0 0">
        <joint name="elbow" type="hinge" axis="1 0 0" range="0 1.7" pos="0 0 0"/>

        <!-- forearm shells -->
        <geom type="mesh" mesh="robring" pos="0 0.012 0" rgba="0.72 0.74 0.80 1" contype="0" conaffinity="0" mass="0.02"/>
        <geom type="mesh" mesh="robpart2" pos="0 0.065 -0.024" rgba="0.78 0.80 0.86 1" contype="0" conaffinity="0" mass="0.05"/>
        <geom type="mesh" mesh="robpart3" pos="0 0.065 0.022" rgba="0.78 0.80 0.86 1" contype="0" conaffinity="0" mass="0.05"/>
        <geom type="mesh" mesh="robpart4" pos="0 0.168 -0.024" rgba="0.78 0.80 0.86 1" contype="0" conaffinity="0" mass="0.05"/>
        <geom type="mesh" mesh="robpart5" pos="0 0.168 0.024" rgba="0.78 0.80 0.86 1" contype="0" conaffinity="0" mass="0.05"/>

        <!-- servo bed + the 6 motors + tendon hardware (internal) -->
        <body name="servo_bay" pos="0 0 0">
          <geom type="mesh" mesh="servobed" pos="0 0.100 -0.020" rgba="0.55 0.58 0.66 1" contype="0" conaffinity="0" mass="0.06"/>
{servos_fore}
          <geom type="mesh" mesh="pulleys" pos="0 0.175 -0.010" rgba="0.90 0.62 0.15 1" contype="0" conaffinity="0" mass="0.02"/>
          <geom type="mesh" mesh="tensioner" pos="0 0.190 0.016" rgba="0.60 0.63 0.70 1" contype="0" conaffinity="0" mass="0.02"/>
          <geom type="mesh" mesh="cablefront" pos="0 0.035 0.026" rgba="0.60 0.63 0.70 1" contype="0" conaffinity="0" mass="0.01"/>
          <geom type="mesh" mesh="cableback" pos="0 0.030 -0.028" rgba="0.60 0.63 0.70 1" contype="0" conaffinity="0" mass="0.01"/>
        </body>

        <!-- wrist rotation stack -->
        <geom type="mesh" mesh="rotawrist1" pos="0 0.232 0" rgba="0.72 0.74 0.80 1" contype="0" conaffinity="0" mass="0.03"/>
        <geom type="mesh" mesh="wristgears" pos="0.024 0.244 0.014" rgba="0.90 0.62 0.15 1" contype="0" conaffinity="0" mass="0.01"/>
        <geom type="mesh" mesh="cableholderwrist" pos="0 0.238 -0.022" rgba="0.60 0.63 0.70 1" contype="0" conaffinity="0" mass="0.01"/>

        <body name="wrist_rotator" pos="0 0.262 0">
          <joint name="forearm_rot" type="hinge" axis="0 1 0" range="-1.57 1.57"/>
          <geom type="mesh" mesh="rotawrist2" pos="0 0.000 0" rgba="0.72 0.74 0.80 1" contype="0" conaffinity="0" mass="0.02"/>
          <geom type="mesh" mesh="rotawrist3" pos="0 0.024 0" rgba="0.72 0.74 0.80 1" contype="0" conaffinity="0" mass="0.02"/>

          <!-- ============ THE VALIDATED HAND (real meshes) ============ -->
          <body name="hand_mount" pos="0 0.045 0">
{hand_palm}
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""
    OUT_XML.write_text(xml)
    print(f"\nwrote {OUT_XML}")


if __name__ == "__main__":
    dims = convert_parts()
    build_servo_mesh()
    emit_xml(dims)
    # smoke: load in mujoco
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(OUT_XML))
    print(f"LOADS OK: {m.nbody} bodies, {m.ngeom} geoms, {m.nmesh} meshes, {m.njnt} joints")
