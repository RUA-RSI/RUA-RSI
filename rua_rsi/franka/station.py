"""The Franka station: FR3 arm + Franka Hand with UMI fingertips, a fixed side camera and a wrist camera.

Frames (as on the real station, see the station brief): the **base frame** has its origin at the robot base, +x forward
(where the arm reaches), +y to the robot's left, +z up; the table top is z = 0. The **flange** is ``fr3_link8``; the
**hand** frame has its origin at the flange, rotated ``hand_yaw_offset_rad`` (-45 deg) about flange z: hand z points
along the fingers, hand y is the direction the fingers close along. The **tool point** (TCP) is ``tcp_offset_m`` along
hand z. Poses for ``move_pose`` are ``[x, y, z, rx, ry, rz]`` of the flange: metres, and extrinsic XYZ Euler angles in
radians (SciPy ``"xyz"``): R = Rz(rz) Ry(ry) Rx(rx).

Camera calibrations follow ``rua_rsi.perception``: upright image, u = column, v = row; ``rot`` is world-from-camera in
MuJoCo's convention (the camera looks along its -z, +y is image up).
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

ASSETS = Path(__file__).resolve().parent / "assets"
ARM_XML = ASSETS / "fr3" / "fr3_arm.xml"
CAMERAS = ("side", "wrist")
CONTROL_DT = 0.05          # one "step" of the budget: 0.05 s of robot time (20 per second)
FINGER_BODY_Z = 0.0584     # Franka Hand: finger carriage origin along hand z


# ---------------------------------------------------------------------------------------------------- config
def load_config(path: str | Path | None = None) -> dict[str, Any]:
    """The station config: ``path``, else ``$RUA_RSI_FRANKA_STATION``, else the packaged estimate."""
    p = Path(path or os.environ.get("RUA_RSI_FRANKA_STATION") or ASSETS / "station.json")
    return json.loads(p.read_text())


def side_pose_known(cfg: dict[str, Any] | None = None) -> bool:
    """Whether the station config holds a measured side camera pose."""
    cfg = cfg or load_config()
    return cfg["cameras"]["side"].get("pose") is not None


def prompt_name(name: str, cfg: dict[str, Any] | None = None) -> str:
    """The prompt for this station: ``<name>_calib.md`` when the side camera's pose is measured and that variant exists."""
    if side_pose_known(cfg):
        alt = name[:-3] + "_calib.md"
        if (Path(__file__).resolve().parents[1] / "harness" / "prompts" / alt).exists():
            return alt
    return name


def image_size(cfg: dict[str, Any], cam: str) -> tuple[int, int]:
    n = cfg["cameras"][cam]["native"]
    w = int(cfg.get("image_width") or n["width"])
    return w, int(round(n["height"] * w / n["width"]))


def intrinsics(cfg: dict[str, Any], cam: str) -> dict[str, float]:
    """Intrinsics at the working image size (the native ones scaled)."""
    n = cfg["cameras"][cam]["native"]
    w, h = image_size(cfg, cam)
    s = w / n["width"]
    return {"width": w, "height": h, "fx": n["fx"] * s, "fy": n["fy"] * s,
            "cx": (n["cx"] + 0.5) * s - 0.5, "cy": (n["cy"] + 0.5) * s - 0.5,
            "fovy_deg": math.degrees(2 * math.atan(h / 2 / (n["fy"] * s)))}


def calib(cfg: dict[str, Any], cam: str, pos: Sequence[float] | None, rot: Any, source: str) -> dict[str, Any]:
    c: dict[str, Any] = dict(intrinsics(cfg, cam))
    c["pos"] = None if pos is None else [float(x) for x in np.asarray(pos).reshape(3)]
    c["rot"] = None if rot is None else np.asarray(rot, dtype=float).reshape(3, 3).tolist()
    c["convention"] = ("upright image, u=column right, v=row down; rot is base-from-camera (MuJoCo: the camera looks along -z, "
                       "+y up); no depth")
    c["source"] = source
    return c


# ---------------------------------------------------------------------------------------------------- rotations
def euler_xyz_to_R(r: Sequence[float]) -> np.ndarray:
    rx, ry, rz = (float(x) for x in r)
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def R_to_euler_xyz(R: np.ndarray) -> list[float]:
    R = np.asarray(R, dtype=float)
    sy = -R[2, 0]
    if abs(sy) < 1 - 1e-9:
        ry = math.asin(sy)
        rx = math.atan2(R[2, 1], R[2, 2])
        rz = math.atan2(R[1, 0], R[0, 0])
    else:   # gimbal lock
        ry = math.copysign(math.pi / 2, sy)
        rx = math.atan2(-R[1, 2], R[1, 1])
        rz = 0.0
    return [rx, ry, rz]


def rotz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def mat_to_quat(R: np.ndarray) -> list[float]:
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=float).reshape(-1))
    return [float(x) for x in q]


def look_at(eye: Sequence[float], target: Sequence[float], roll_deg: float = 0.0) -> np.ndarray:
    """World-from-camera rotation (MuJoCo convention) of a camera at ``eye`` looking at ``target``, image up as close to
    world +z as possible (rotated by ``roll_deg`` about the optical axis). For a camera looking straight down, image up is
    world +x."""
    f = np.asarray(target, float) - np.asarray(eye, float)
    f /= np.linalg.norm(f)
    up = np.array([0.0, 0.0, 1.0]) if abs(f[2]) < 0.999 else np.array([1.0, 0.0, 0.0])
    x = np.cross(f, up); x /= np.linalg.norm(x)
    y = np.cross(x, f)
    R = np.stack([x, y, -f], axis=1)
    if roll_deg:
        a = math.radians(roll_deg)
        R = R @ rotz(a)
    return R


def pose_rot(p: dict[str, Any]) -> np.ndarray:
    """``{"rot": 3x3}`` or ``{"eye", "target"[, "roll_deg"]}`` -> rotation."""
    if p.get("rot") is not None:
        return np.asarray(p["rot"], dtype=float).reshape(3, 3)
    return look_at(p["eye"], p["target"], float(p.get("roll_deg", 0.0)))


def pose_pos(p: dict[str, Any]) -> list[float]:
    return [float(x) for x in (p.get("pos") if p.get("pos") is not None else p["eye"])]


def down_hand_R(yaw: float) -> np.ndarray:
    """Hand frame pointing straight down with the fingers closing along world direction ``yaw`` (in the table plane)."""
    y = np.array([math.cos(yaw), math.sin(yaw), 0.0])
    z = np.array([0.0, 0.0, -1.0])
    return np.stack([np.cross(y, z), y, z], axis=1)


# ---------------------------------------------------------------------------------------------------- model
def hand_xml(cfg: dict[str, Any]) -> str:
    """The flange site, the Franka Hand (rotated about flange z), UMI-style fingertips and the wrist camera, inserted
    into fr3_link7 (the flange is 0.107 m along link7 z)."""
    h = float(cfg["hand_yaw_offset_rad"])
    q = [math.cos(h / 2), 0.0, 0.0, math.sin(h / 2)]
    tcp = float(cfg["tcp_offset_m"])
    tip = tcp + 0.005                       # fingertip end, along hand z
    L = max(0.03, tip - FINGER_BODY_Z - 0.004)
    zc = 0.004 + L / 2
    m = cfg["cameras"]["wrist"]["mount_in_hand"]
    cq = mat_to_quat(pose_rot(m))
    cp = pose_pos(m)
    fr = 'friction="1.6 0.02 0.0005" condim="4" solref="0.004 1" solimp="0.95 0.99 0.001"'

    def finger(name: str, joint: str, quat: str) -> str:
        return f'''
        <body name="{name}" pos="0 0 {FINGER_BODY_Z}" quat="{quat}">
          <inertial mass="0.03" pos="0 0.01 0.04" diaginertia="2e-5 2e-5 5e-6"/>
          <joint name="{joint}" type="slide" axis="0 1 0" range="0 0.04" armature="0.1" damping="2"/>
          <geom name="{name}_mount" type="box" pos="0 0.012 0.0" size="0.012 0.011 0.012" rgba="0.95 0.78 0.12 1" {fr}/>
          <geom name="{name}_pad" type="box" pos="0 0.005 {zc:.4f}" size="0.0125 0.004 {L / 2:.4f}" rgba="0.18 0.72 0.25 1" {fr}/>
          <geom name="{name}_rib" type="box" pos="0 0.016 {0.004 + L * 0.3:.4f}" size="0.0125 0.008 {L * 0.3:.4f}" rgba="0.18 0.72 0.25 1" {fr}/>
        </body>'''

    return f'''<site name="flange" pos="0 0 0.107"/>
                      <body name="hand" pos="0 0 0.107" quat="{q[0]:.7f} 0 0 {q[3]:.7f}" gravcomp="1">
                        <inertial mass="0.73" pos="-0.01 0 0.03" diaginertia="0.001 0.0025 0.0017"/>
                        <geom mesh="hand_0" type="mesh" contype="0" conaffinity="0" rgba="0.90 0.92 0.93 1"/>
                        <geom mesh="hand_1" type="mesh" contype="0" conaffinity="0" rgba="0.15 0.15 0.15 1"/>
                        <geom mesh="hand_2" type="mesh" contype="0" conaffinity="0" rgba="0.15 0.15 0.15 1"/>
                        <geom mesh="hand_3" type="mesh" contype="0" conaffinity="0" rgba="1 1 1 1"/>
                        <geom mesh="hand_4" type="mesh" contype="0" conaffinity="0" rgba="0.90 0.92 0.93 1"/>
                        <geom name="hand_collision" mesh="hand_c" type="mesh" group="3" rgba="0 0 0 0"/>
                        <site name="tcp" pos="0 0 {tcp:.4f}" size="0.003" rgba="1 0 0 0"/>
                        {finger("left_finger", "finger_joint1", "1 0 0 0")}
                        {finger("right_finger", "finger_joint2", "0 0 0 1")}
                        <body name="wrist_cam_body" pos="{cp[0]:.4f} {cp[1]:.4f} {cp[2]:.4f}" quat="{cq[0]:.6f} {cq[1]:.6f} {cq[2]:.6f} {cq[3]:.6f}">
                          <geom type="box" size="0.045 0.0125 0.013" pos="0 0 0.014" rgba="0.12 0.12 0.13 1" contype="0" conaffinity="0" mass="0.07"/>
                          <camera name="wrist" fovy="45"/>
                        </body>
                      </body>'''


FINGER_TAIL = '''
  <tendon>
    <fixed name="split">
      <joint joint="finger_joint1" coef="0.5"/>
      <joint joint="finger_joint2" coef="0.5"/>
    </fixed>
  </tendon>
  <equality>
    <joint joint1="finger_joint1" joint2="finger_joint2" solimp="0.95 0.99 0.001" solref="0.005 1"/>
  </equality>
'''


def build_spec(cfg: dict[str, Any], scene_xml: str | None, side_pose: dict[str, Any] | None,
               lights: bool = True) -> Any:
    """The station (arm, hand, fingers, wrist camera, side camera at ``side_pose``) plus the agent's scene, attached with
    the prefix ``scene_``."""
    import mujoco

    text = ARM_XML.read_text().replace("HAND_HERE", hand_xml(cfg))
    text = text.replace("</actuator>", '''  <general name="gripper" tendon="split" dyntype="none" gaintype="fixed" biastype="affine" forcerange="-{f} {f}" ctrlrange="0 0.04" ctrllimited="true"
      gainprm="400 0 0" biasprm="0 -400 -20"/>
  </actuator>'''.format(f=float(cfg.get("grasp_force_n", 40.0))) + FINGER_TAIL, 1)
    s = mujoco.MjSpec.from_string(text)
    s.meshdir = str(ASSETS / "fr3")
    s.visual.global_.offwidth, s.visual.global_.offheight = 1920, 1080
    s.visual.quality.shadowsize = 4096
    s.visual.headlight.ambient = [0.35, 0.35, 0.35]
    s.visual.headlight.diffuse = [0.35, 0.35, 0.35]
    s.visual.headlight.specular = [0.05, 0.05, 0.05]
    for b in s.bodies:
        if b.name.startswith("fr3_link") or b.name in ("hand", "left_finger", "right_finger", "wrist_cam_body"):
            b.gravcomp = 1.0
    wb = s.worldbody
    if lights:
        for p, d in [([0.5, 0.6, 2.4], [0.0, -0.2, -1.0]), ([0.6, -0.8, 2.2], [0.0, 0.3, -1.0])]:
            L = wb.add_light(); L.pos = p; L.dir = d; L.diffuse = [0.38, 0.38, 0.38]; L.specular = [0.08, 0.08, 0.08]
            L.castshadow = True
    # the side camera, fixed in the base frame (at the agent's estimate in its world)
    cb = wb.add_body(); cb.name = "side_cam_body"
    sp = side_pose or {"pos": [1.3, 0.0, 0.9], "rot": look_at([1.3, 0.0, 0.9], [0.5, 0.0, 0.0]).tolist()}
    cb.pos = pose_pos(sp); cb.quat = mat_to_quat(pose_rot(sp))
    for cam_name, body_name in (("side", None), ("wrist", "wrist")):
        cam = s.camera("wrist") if cam_name == "wrist" else cb.add_camera()
        if cam_name == "side":
            cam.name = "side"
        k = intrinsics(cfg, cam_name)
        # exact pinhole intrinsics (MuJoCo >= 3.2: resolution, focal and principal point in pixels)
        cam.resolution = [k["width"], k["height"]]
        cam.focal_pixel = [k["fx"], k["fy"]]
        cam.principal_pixel = [-(k["cx"] - (k["width"] - 1) / 2), -(k["cy"] - (k["height"] - 1) / 2)]   # MuJoCo: offset of the sensor (opposite sign)
        cam.sensor_size = [k["width"] * 1e-6, k["height"] * 1e-6]
    if scene_xml:
        frag = mujoco.MjSpec.from_string(scene_xml)
        fr = s.worldbody.add_frame()
        s.attach(frag, frame=fr, prefix="scene_")
    return s
