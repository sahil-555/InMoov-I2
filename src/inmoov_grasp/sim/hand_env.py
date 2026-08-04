"""MuJoCo hand environment wrapper.

A thin wrapper over ``MjModel``/``MjData`` for the InMoov i2 hand: load the
model, control the five finger tendons + wrist, step the sim, and read back
Hall-sensor joint angles + fingertip positions. Geometry comes from the single
source of truth ``inmoov_grasp.common.handspec``.
"""
from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

from ..common import handspec as hs

DEFAULT_MODEL = Path(__file__).resolve().parents[3] / "assets" / "hand" / "inmoov_i2.xml"


class HandEnv:
    def __init__(self, model_path: Path = DEFAULT_MODEL, model=None):
        # `model` lets callers wrap a scene model (hand + object) built in-memory
        # (sim.scene.make_scene) instead of loading the bare hand from disk.
        self.model = model if model is not None else mujoco.MjModel.from_xml_path(str(model_path))
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)

    @classmethod
    def from_model(cls, model) -> "HandEnv":
        return cls(model=model)

    def has_object(self, body_name: str = "object") -> bool:
        try:
            self.model.body(body_name)
            return True
        except (KeyError, ValueError):
            return False

    def _object_geoms(self, body_name: str = "object") -> set[int]:
        bid = self.model.body(body_name).id
        return {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == bid}

    def _floor_geom_id(self) -> int:
        try:
            return self.model.geom("floor").id
        except (KeyError, ValueError):
            return -1

    def _hand_geoms(self) -> set[int]:
        """Every geom in the hand's kinematic subtree: forearm -> palm -> digits.

        MuJoCo numbers bodies so a parent always precedes its children, so one
        forward pass collects the whole subtree.
        """
        root = -1
        for name in ("forearm", "palm"):
            try:
                root = self.model.body(name).id
                break
            except (KeyError, ValueError):
                continue
        if root < 0:
            return set()
        sub = {root}
        for b in range(root + 1, self.model.nbody):
            if self.model.body_parentid[b] in sub:
                sub.add(b)
        return {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] in sub}

    def object_contacts(self, body_name: str = "object") -> int:
        """Count grasp contacts on the object: object<->hand pairs only.

        This whitelists the hand rather than blacklisting the floor. Blacklisting
        one named geom silently miscounts as soon as a scene gains any other
        static prop: a support plate under the object reads as ~8 'grasp'
        contacts, tripping a contact cutoff before the fingers have moved. Only a
        contact between the object and the hand is evidence of a grasp, so that
        is what gets counted.
        """
        if not self.has_object(body_name):
            return 0
        objg = self._object_geoms(body_name)
        handg = self._hand_geoms()
        if not handg:                       # no hand in this scene -> nothing grasps
            return 0
        n = 0
        for c in self.data.contact[:self.data.ncon]:
            pair = {c.geom1, c.geom2}
            if (pair & objg) and (pair & handg):
                n += 1
        return n

    def object_pos(self, body_name: str = "object"):
        if not self.has_object(body_name):
            return np.zeros(3)
        return self.data.body(body_name).xpos.copy()

    def reset(self):
        mujoco.mj_resetData(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)

    @staticmethod
    def _flex_max(f):
        return sum(hi for _, hi in f.joint_limits)

    def set_finger(self, name, t):
        f = hs.get_finger(name)
        self.data.ctrl[self.model.actuator(f"{name}_act").id] = t * self._flex_max(f)

    def _set_ctrl(self, act_name, value) -> bool:
        try:
            self.data.ctrl[self.model.actuator(act_name).id] = value
            return True
        except (KeyError, ValueError):
            return False  # primitive model without this actuator

    def oppose_thumb(self, t):
        """Engage the opposable thumb base proportionally to closure t in [0,1]:
        swing it across the palm (opposition) and tilt the base in (flexion)."""
        t = max(0.0, min(1.0, t))
        o0, o1 = hs.THUMB_CMC_OPP_RANGE
        c0, c1 = hs.THUMB_CMC_FLEX_RANGE
        self._set_ctrl("thumb_opp_act", o0 + t * (o1 - o0))
        self._set_ctrl("thumb_cmc_flex_act", c0 + t * (c1 - c0))

    def set_all_fingers(self, t):
        for f in hs.FINGERS:
            self.set_finger(f.name, t)
        self.oppose_thumb(t)  # the opposable thumb engages with the grasp

    # Tendon-verified pinch drive (reports/_pinch_solve.py + MuJoCo contact sweep):
    # with the re-derived distal-radial long thumb this brings the thumb pad into
    # real contact with the index pad on the palmar side. (opp, flex, thumb, index)
    PINCH_DRIVE = (1.2, 0.0, 0.4, 0.5)

    def pinch(self, t: float = 1.0):
        """Precision pinch: oppose the thumb across the palm and curl thumb + index
        so the pads MEET on the palmar side (a real thumb<->index pad contact, not a
        mid-air tip-touch). With the re-derived long distal-radial thumb the pads
        actually touch; the index stays lightly curled because a deeper index curl
        dives below the thumb's reach."""
        t = max(0.0, min(1.0, t))
        opp, flex, thumb, index = self.PINCH_DRIVE
        self._set_ctrl("thumb_opp_act", opp * t)
        self._set_ctrl("thumb_cmc_flex_act", flex * t)
        self._set_ctrl("thumb_act", thumb * t * self._flex_max(hs.get_finger("thumb")))
        self._set_ctrl("index_act", index * t * self._flex_max(hs.get_finger("index")))

    def _pad_contacts(self, body_a: str, body_b: str) -> int:
        """Count contacts between two fingertip phalanx bodies (e.g. thumb<->index)."""
        ga = {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == self.model.body(body_a).id}
        gb = {g for g in range(self.model.ngeom) if self.model.geom_bodyid[g] == self.model.body(body_b).id}
        n = 0
        for c in self.data.contact[:self.data.ncon]:
            pair = {c.geom1, c.geom2}
            if (pair & ga) and (pair & gb):
                n += 1
        return n

    def set_wrist(self, a):
        self.data.ctrl[self.model.actuator("wrist_act").id] = a

    def step(self, n=1):
        for _ in range(n):
            mujoco.mj_step(self.model, self.data)

    def settle(self, t, n=300):
        self.set_all_fingers(t)
        self.step(n)

    def hall(self, sensor_name):
        sid = self.model.sensor(sensor_name).id
        return float(self.data.sensordata[self.model.sensor_adr[sid]])

    def fingertip(self, name):
        return self.data.site_xpos[self.model.site(f"{name}_tip").id].copy()
