"""The SE3 bimanual YAM station as a MuJoCo model (MjSpec), shared by the hidden reality and the agent's world.

Robot: the i2rt ``yam_station_linear_4310_d405`` model (MIT, assets/yam_station/), whose forward kinematics match the
recorded station exactly (both arms, every joint). ``left_base`` is the world origin, the right arm sits at y = -0.61,
x points away from the arms, z up; the table top is z = 0.

Cameras (RealSense D405, 640x360, 30 Hz on the real station): ``topdown`` on the gantry (pose re-fitted to the
recorded images: the i2rt nominal pose was ~70 px off), ``wrist_left`` / ``wrist_right`` on the grippers
(i2rt CAD extrinsics). All three use the D405's 58 deg vertical field of view.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable

import mujoco
import numpy as np

ASSETS = Path(__file__).resolve().parent / "assets"
STATION_XML = ASSETS / "yam_station" / "yam_station.xml"
ARMS = ("left", "right")
CAMERAS = ("topdown", "wrist_left", "wrist_right")
W, H = 640, 360
FOVY = 58.0
GRIP_MAX = 0.04695          # finger slide travel (m); opening between the pads is about 2x this
TABLE = dict(x0=-0.16, x1=0.71, y0=-0.99, y1=0.38)
# recorded start pose of the teleop episodes (rad): both arms folded, grippers open
HOME_Q = [0.0, 0.02, 0.03, -0.07, 0.0, 0.0]


def _pos_actuator(act: Any, kp: float, kv: float) -> None:
    act.gaintype = mujoco.mjtGain.mjGAIN_FIXED
    g = [0.0] * 10; g[0] = kp; act.gainprm = g
    act.biastype = mujoco.mjtBias.mjBIAS_AFFINE
    b = [0.0] * 10; b[1] = -kp; b[2] = -kv; act.biasprm = b


def top_calib() -> dict[str, Any]:
    return json.loads((ASSETS / "top_calib.json").read_text())


def _set_damping(j, v: float) -> None:
    """Linear joint damping; MuJoCo >= 3.4 stores damping as a coefficient vector (first term linear)."""
    try:
        j.damping = v
    except TypeError:
        d = np.zeros(np.atleast_1d(j.damping).shape[0]); d[0] = v
        j.damping = d


def build_spec(add_objects: Callable[[Any], None] | None = None, extra_xml: str | None = None, bare: bool = False,
               top: dict[str, Any] | None = None) -> Any:
    """The station spec with table, room, lights, cameras and position actuators; ``add_objects(spec)`` adds a scene,
    ``extra_xml`` is an MJCF fragment (a ``<mujoco>`` document with ``<worldbody>``/``<asset>``) merged in."""
    s = mujoco.MjSpec.from_file(str(STATION_XML))
    s.option.timestep = 0.002
    s.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    s.option.impratio = 10
    s.visual.global_.offwidth, s.visual.global_.offheight = 1280, 720
    s.visual.quality.shadowsize = 4096
    s.visual.headlight.ambient = [0.26, 0.26, 0.26]
    s.visual.headlight.diffuse = [0.30, 0.30, 0.30]
    s.visual.headlight.specular = [0.05, 0.05, 0.05]
    wb = s.worldbody
    c = top if top is not None else top_calib()
    tb = s.body("top_camera"); tb.pos = c["pos"]; tb.quat = c["quat_wxyz_optical"]
    for bn, cn in [("top_camera", "topdown"), ("left_camera", "wrist_left"), ("right_camera", "wrist_right")]:
        cam = s.body(bn).add_camera(); cam.name = cn
        cam.quat = [0, 1, 0, 0]          # optical frame (+z forward, +y down) -> MuJoCo camera (-z forward, +y up)
        cam.fovy = float(c.get("fovy", FOVY)) if cn == "topdown" else FOVY
    # table (top at z = 0) with its centre seam, floor, back wall (the twin only; the agent's own world builds its scene)
    t = TABLE
    if bare:
        for p, d in [([0.9, 0.6, 2.6], [-0.3, -0.3, -1]), ([-0.4, -1.2, 2.4], [0.3, 0.3, -1])]:
            L = wb.add_light(); L.pos = p; L.dir = d; L.diffuse = [0.42, 0.42, 0.42]; L.specular = [0.1, 0.1, 0.1]
            L.castshadow = True
        t = None
    if t is None:
        pass
    else:
      g = wb.add_geom(); g.name = "table"; g.type = mujoco.mjtGeom.mjGEOM_BOX
      g.size = [(t["x1"] - t["x0"]) / 2, (t["y1"] - t["y0"]) / 2, 0.02]
      g.pos = [(t["x0"] + t["x1"]) / 2, (t["y0"] + t["y1"]) / 2, -0.02]
      g.rgba = [0.80, 0.80, 0.78, 1]; g.friction = [0.9, 0.005, 0.0001]
      seam = wb.add_geom(); seam.name = "table_seam"; seam.type = mujoco.mjtGeom.mjGEOM_BOX
      seam.size = [(t["x1"] - t["x0"]) / 2, 0.0008, 0.0002]; seam.pos = [(t["x0"] + t["x1"]) / 2, -0.305, 0.0001]
      seam.rgba = [0.6, 0.6, 0.6, 1]; seam.contype = 0; seam.conaffinity = 0
      fl = wb.add_geom(); fl.name = "floor"; fl.type = mujoco.mjtGeom.mjGEOM_PLANE; fl.size = [4, 4, 0.1]
      fl.pos = [0, 0, -0.74]; fl.rgba = [0.55, 0.42, 0.30, 1]
      wl = wb.add_geom(); wl.name = "wall"; wl.type = mujoco.mjtGeom.mjGEOM_BOX; wl.size = [0.01, 2.5, 1.6]
      wl.pos = [1.05, -0.3, 0.5]; wl.rgba = [0.86, 0.86, 0.84, 1]; wl.contype = 0; wl.conaffinity = 0
      for p, d in [([0.9, 0.6, 2.6], [-0.3, -0.3, -1]), ([-0.4, -1.2, 2.4], [0.3, 0.3, -1])]:
          L = wb.add_light(); L.pos = p; L.dir = d; L.diffuse = [0.42, 0.42, 0.42]; L.specular = [0.1, 0.1, 0.1]
          L.castshadow = True
    for a in ARMS:
        for i in range(1, 7):
            j = s.joint(f"{a}_joint{i}"); _set_damping(j, 1.5); j.armature = 0.05
            act = s.add_actuator(); act.name = f"{a}_j{i}"; act.target = f"{a}_joint{i}"
            act.trntype = mujoco.mjtTrn.mjTRN_JOINT
            _pos_actuator(act, 400.0 if i <= 3 else 120.0, 8.0 if i <= 3 else 2.0)
            act.forcerange = [-40, 40] if i <= 3 else [-15, 15]; act.forcelimited = True
        for jn in ("joint7", "joint8"):
            jj = s.joint(f"{a}_{jn}"); _set_damping(jj, 8.0); jj.armature = 0.01
        act = s.add_actuator(); act.name = f"{a}_grip"; act.target = f"{a}_joint7"; act.trntype = mujoco.mjtTrn.mjTRN_JOINT
        _pos_actuator(act, 1000.0, 20.0); act.forcerange = [-30, 30]; act.forcelimited = True
        act.ctrlrange = [0, GRIP_MAX]; act.ctrllimited = True
        for bn in ("base", "link1", "link2", "link3", "link4", "link5", "gripper", "tip_left", "tip_right", "camera"):
            with __import__("contextlib").suppress(Exception):
                s.body(f"{a}_{bn}").gravcomp = 1.0
        # fingers: the CAD meshes stay visual; their convex hulls would fill the space between the fingers (a hull spans
        # from the pad to the slider carriage), so contacts use two boxes per finger fitted to the mesh: the finger
        # plate with its pad (to 2 mm below the tool point) and the carriage 6-9 cm above the tip.
        for tip, sg in (("tip_left", 1.0), ("tip_right", -1.0)):
            tb = s.body(f"{a}_{tip}")
            for gg in tb.geoms:
                gg.contype = 0; gg.conaffinity = 0
            for nm, pos, half in (("pad", [0.0240 * sg, -0.0495 * sg, -0.06497], [0.0135, 0.005, 0.025]),
                                  ("carriage", [0.0240 * sg, -0.0325 * sg, -0.01197], [0.034, 0.036, 0.016])):
                g = tb.add_geom(); g.name = f"{a}_{tip}_{nm}"; g.type = mujoco.mjtGeom.mjGEOM_BOX
                g.pos = pos; g.quat = [0, 1, 0, 0]; g.size = half; g.group = 3; g.rgba = [0.1, 0.1, 0.1, 0.0]
                g.friction = [1.6, 0.02, 0.0005]; g.condim = 4; g.solref = [0.004, 1.0]; g.mass = 0.005
        s.site(f"tcp_{a}").rgba = [1, 0, 0, 0]
        # real YAM: white arm tubes, black joints and gripper
        look = {"base": 0.10, "link1": 0.12, "link2": 0.88, "link3": 0.86, "link4": 0.12, "link5": 0.12, "gripper": 0.10,
                "tip_left": 0.08, "tip_right": 0.08}
        for bn, v in look.items():
            for gg in s.body(f"{a}_{bn}").geoms:
                gg.rgba = [v, v, v * 1.02 if v < 1 else v, 1]
        for gg in s.body(f"{a}_camera").geoms:
            gg.rgba = [0.75, 0.76, 0.78, 1]
    for a in ARMS:   # adjacent links: no self contacts
        chain = ["base", "link1", "link2", "link3", "link4", "link5", "gripper"]
        for b1, b2 in zip(chain, chain[1:]):
            ex = s.add_exclude(); ex.bodyname1 = f"{a}_{b1}"; ex.bodyname2 = f"{a}_{b2}"
    if add_objects is not None:
        add_objects(s)
    if extra_xml:
        frag = mujoco.MjSpec.from_string(extra_xml)
        fr = s.worldbody.add_frame()
        s.attach(frag, frame=fr, prefix="scene_")
    return s


def compile_model(add_objects: Callable[[Any], None] | None = None, extra_xml: str | None = None, bare: bool = False,
                  top: dict[str, Any] | None = None) -> tuple[Any, Any]:
    s = build_spec(add_objects, extra_xml, bare, top)
    return s, s.compile()
