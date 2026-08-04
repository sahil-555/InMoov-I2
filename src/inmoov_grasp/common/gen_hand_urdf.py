#!/usr/bin/env python3
"""Generate InMoov i2 hand URDF from handspec.py.

Outputs: ../../assets/hand/inmoov_i2_hand.urdf

17 DOF: 5 fingers (3 joints each) + wrist (1) + thumb opposition (1)
Meshes: Reference real STL files from 3d textures/InMoov Right i2/
Frames: Wrist at origin; fingers yaw-offset per handspec.
"""
from __future__ import annotations

import math
from pathlib import Path
from . import handspec as hs

MM = 0.001
RAD_TO_DEG = 180 / math.pi

def gen_urdf() -> str:
    """Generate URDF XML for the hand."""

    lines = [
        '<?xml version="1.0"?>',
        '<robot name="inmoov_i2_right_hand">',
        '  <!-- InMoov i2 right hand: 17 DOF, tendon-driven, passive spring return -->',
        '  <!-- Frame: wrist at origin; +y toward fingertips; +z up (palm back) -->',
        '  <!-- MuJoCo extension: keep visual meshes (URDF default discards them) -->',
        '  <mujoco>',
        '    <compiler meshdir="." discardvisual="false" fusestatic="false" balanceinertia="true"/>',
        '  </mujoco>',
        '',
    ]

    # Mesh directory
    mesh_dir = "meshes/real"  # relative to the URDF file (assets/hand/)

    # ========== PALM BASE LINK ==========
    lines.extend([
        '  <!-- ===== PALM BASE ===== -->',
        '  <link name="palm">',
        '    <inertial>',
        '      <origin xyz="0 0.012 0" rpy="0 0 0"/>',
        '      <mass value="0.060"/>',
        '      <inertia ixx="0.00008" ixy="0" ixz="0" iyy="0.00010" iyz="0" izz="0.00009"/>',
        '    </inertial>',
        '    <visual>',
        '      <origin xyz="0 -0.012 0" rpy="0 0 0"/>',
        '      <geometry>',
        f'        <mesh filename="{mesh_dir}/palm_oriented.obj"/>',
        '      </geometry>',
        '      <material name="palm_plastic"><color rgba="0.9 0.9 0.9 1.0"/></material>',
        '    </visual>',
        '    <collision>',
        '      <origin xyz="0 0 0" rpy="0 0 0"/>',
        '      <geometry>',
        '        <box size="0.080 0.056 0.018"/>',
        '      </geometry>',
        '    </collision>',
        '  </link>',
        '',
    ])

    # ========== WRIST JOINT ==========
    lines.extend([
        '  <!-- ===== WRIST PITCH (servo 6) ===== -->',
        '  <joint name="wrist" type="revolute">',
        '    <parent link="palm"/>',
        '    <child link="wrist_link"/>',
        '    <origin xyz="0 0.056 0" rpy="0 0 0"/>',
        '    <axis xyz="1 0 0"/>',
        '    <limit lower="-0.785" upper="0.785" effort="2.45" velocity="2.0"/>',
        '    <dynamics damping="0.02" friction="0.0"/>',
        '  </joint>',
        '',
        '  <link name="wrist_link">',
        '    <inertial>',
        '      <origin xyz="0 0 0" rpy="0 0 0"/>',
        '      <mass value="0.045"/>',
        '      <inertia ixx="0.00005" ixy="0" ixz="0" iyy="0.00006" iyz="0" izz="0.00005"/>',
        '    </inertial>',
        '    <visual>',
        '      <origin xyz="0 0 0" rpy="0 0 0"/>',
        '      <geometry>',
        '        <box size="0.040 0.020 0.020"/>',
        '      </geometry>',
        '      <material name="wrist_plastic"><color rgba="0.85 0.85 0.85 1.0"/></material>',
        '    </visual>',
        '  </link>',
        '',
    ])

    # ========== FINGERS ==========
    finger_specs = [
        (0, "pinky", 1, (24 * MM, 38 * MM, 11 * MM), 0),
        (1, "ring", 1, (8 * MM, 41 * MM, 11 * MM), 0),
        (2, "middle", 1, (-8 * MM, 45 * MM, 11 * MM), 0),
        (3, "index", 1, (-22 * MM, 42 * MM, 11 * MM), 0),
        (4, "thumb", 1, (-33.5 * MM, 28 * MM, 0 * MM), -42),  # yaw offset -42°
    ]

    for finger_idx, finger_name, servo_idx, base_pos, yaw_deg in finger_specs:

        # MCP base link
        lines.extend([
            f'  <!-- ===== {finger_name.upper()} FINGER ===== -->',
            f'  <link name="{finger_name}_base">',
            '    <inertial>',
            '      <origin xyz="0 0.025 0" rpy="0 0 0"/>',
            '      <mass value="0.012"/>',
            '      <inertia ixx="0.000003" ixy="0" ixz="0" iyy="0.000005" iyz="0" izz="0.000004"/>',
            '    </inertial>',
            '    <visual>',
            '      <origin xyz="0 0 0" rpy="0 0 0"/>',
            '      <geometry>',
            f'        <mesh filename="{mesh_dir}/prox_oriented.obj"/>',
            '      </geometry>',
            '      <material name="finger_plastic"><color rgba="0.8 0.8 0.8 1.0"/></material>',
            '    </visual>',
            '  </link>',
            '',
        ])

        # MCP joint (flex)
        yaw_rad = math.radians(yaw_deg)
        cos_y = math.cos(yaw_rad)
        sin_y = math.sin(yaw_rad)
        curl_axis = (cos_y, -sin_y, 0)

        lines.extend([
            f'  <joint name="{finger_name}_mcp" type="revolute">',
            f'    <parent link="palm"/>',
            f'    <child link="{finger_name}_base"/>',
            f'    <origin xyz="{base_pos[0]:.6f} {base_pos[1]:.6f} {base_pos[2]:.6f}" rpy="0 0 {yaw_rad:.6f}"/>',
            f'    <axis xyz="{curl_axis[0]:.6f} {curl_axis[1]:.6f} {curl_axis[2]:.6f}"/>',
            f'    <limit lower="0" upper="1.5708" effort="2.45" velocity="2.0"/>',
            '    <dynamics damping="0.02" friction="0.0"/>',
            '  </joint>',
            '',
        ])

        # PIP joint (proximal)
        lines.extend([
            f'  <joint name="{finger_name}_pip" type="revolute">',
            f'    <parent link="{finger_name}_base"/>',
            f'    <child link="{finger_name}_pip"/>',
            f'    <origin xyz="0 0.050 0" rpy="0 0 0"/>',
            f'    <axis xyz="{curl_axis[0]:.6f} {curl_axis[1]:.6f} {curl_axis[2]:.6f}"/>',
            f'    <limit lower="0" upper="1.745" effort="2.45" velocity="2.0"/>',
            '    <dynamics damping="0.02" friction="0.0"/>',
            '  </joint>',
            '',
            f'  <link name="{finger_name}_pip">',
            '    <inertial>',
            '      <origin xyz="0 0.020 0" rpy="0 0 0"/>',
            '      <mass value="0.008"/>',
            '      <inertia ixx="0.000002" ixy="0" ixz="0" iyy="0.000003" iyz="0" izz="0.000002"/>',
            '    </inertial>',
            '    <visual>',
            '      <origin xyz="0 0 0" rpy="0 0 0"/>',
            '      <geometry>',
            f'        <mesh filename="{mesh_dir}/mid_oriented.obj"/>',
            '      </geometry>',
            '      <material name="finger_plastic"><color rgba="0.8 0.8 0.8 1.0"/></material>',
            '    </visual>',
            '  </link>',
            '',
        ])

        # DIP joint (distal)
        lines.extend([
            f'  <joint name="{finger_name}_dip" type="revolute">',
            f'    <parent link="{finger_name}_pip"/>',
            f'    <child link="{finger_name}_tip"/>',
            f'    <origin xyz="0 0.039 0" rpy="0 0 0"/>',
            f'    <axis xyz="{curl_axis[0]:.6f} {curl_axis[1]:.6f} {curl_axis[2]:.6f}"/>',
            f'    <limit lower="0" upper="1.222" effort="2.45" velocity="2.0"/>',
            '    <dynamics damping="0.02" friction="0.0"/>',
            '  </joint>',
            '',
            f'  <link name="{finger_name}_tip">',
            '    <inertial>',
            '      <origin xyz="0 0.011 0" rpy="0 0 0"/>',
            '      <mass value="0.005"/>',
            '      <inertia ixx="0.000001" ixy="0" ixz="0" iyy="0.000001" iyz="0" izz="0.000001"/>',
            '    </inertial>',
            '    <visual>',
            '      <origin xyz="0 0 0" rpy="0 0 0"/>',
            '      <geometry>',
            f'        <mesh filename="{mesh_dir}/tip_oriented.obj"/>',
            '      </geometry>',
            '      <material name="fingertip_silicone"><color rgba="0.3 0.3 0.3 1.0"/></material>',
            '    </visual>',
            '  </link>',
            '',
        ])

    # ========== THUMB OPPOSITION (CMC) ==========
    lines.extend([
        '  <!-- ===== THUMB CMC OPPOSITION (servo 7) ===== -->',
        '  <joint name="thumb_opposition" type="revolute">',
        '    <parent link="palm"/>',
        '    <child link="thumb_opp"/>',
        '    <origin xyz="-0.035 0.028 0" rpy="0 0 0"/>',
        '    <axis xyz="0 1 0"/>',
        '    <limit lower="0" upper="1.6" effort="2.45" velocity="2.0"/>',
        '    <dynamics damping="0.02" friction="0.0"/>',
        '  </joint>',
        '',
        '  <link name="thumb_opp">',
        '    <inertial>',
        '      <origin xyz="0 0 0" rpy="0 0 0"/>',
        '      <mass value="0.001"/>',
        '      <inertia ixx="0.000001" ixy="0" ixz="0" iyy="0.000001" iyz="0" izz="0.000001"/>',
        '    </inertial>',
        '  </link>',
        '',
    ])

    # ========== CLOSING ==========
    lines.extend([
        '  <!-- ===== TRANSMISSION (future: map servos to joints) ===== -->',
        '  <!-- Servo allocation: 1-5=finger flex, 6=wrist, 7=thumb opposition -->',
        '',
        '</robot>',
    ])

    return '\n'.join(lines)

if __name__ == '__main__':
    urdf_content = gen_urdf()
    out_path = Path(__file__).resolve().parent.parent.parent / "assets" / "hand" / "inmoov_i2_hand.urdf"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(urdf_content)
    print(f"Generated: {out_path}")
    print(f"Lines: {len(urdf_content.splitlines())}")
