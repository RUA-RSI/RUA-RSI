"""Write a starter world (MJCF) from the first frames.

    python -m rua_rsi.world.init --frames frames --out world.xml

What it fills in from the observations (no privileged information):
  * the agentview camera, placed exactly at the real calibration;
  * a table top, estimated as the dominant horizontal plane in the agentview point cloud;
  * a floating gripper at the real end-effector position, with a wrist camera at the real offset.
The agent then adds the objects.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from .. import settings
from ..perception import point_cloud


def _f(x: float) -> str:
    return f"{x:.4f}"


def _vec(v: Any) -> str:
    return " ".join(_f(float(x)) for x in v)


def _xyaxes(rot: Any) -> str:
    r = np.asarray(rot, dtype=float)
    return _vec(np.concatenate([r[:, 0], r[:, 1]]))


def estimate_table(calib: dict, depth: np.ndarray) -> dict[str, float]:
    pts = point_cloud(calib, depth, stride=2)
    z = pts[:, 2]
    hist, edges = np.histogram(z, bins=np.arange(z.min(), z.max() + 0.005, 0.005))
    k = int(np.argmax(hist))
    top = float((edges[k] + edges[k + 1]) / 2)
    on = pts[np.abs(z - top) < 0.006]
    lo, hi = np.percentile(on[:, :2], 2, axis=0), np.percentile(on[:, :2], 98, axis=0)
    return {
        "top_z": top,
        "cx": float((lo[0] + hi[0]) / 2), "cy": float((lo[1] + hi[1]) / 2),
        "hx": float(max(0.1, (hi[0] - lo[0]) / 2)), "hy": float(max(0.1, (hi[1] - lo[1]) / 2)),
        "inlier_fraction": float(len(on) / len(pts)),
    }


def _quat_wxyz_to_mat(q: Any) -> np.ndarray:
    w, x, y, z = (float(v) for v in q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _twin_gripper_xml(frames: Path, tag: str, arm: str, st: dict) -> tuple[str, str, str]:
    """One floating gripper of a two-arm scene (see rua_rsi.world.twin_robot): names, wrist camera, actuators, weld."""
    from .twin_robot import NAMES, TCP_IN_BODY

    n = NAMES[arm]
    sfx = "" if arm == "right" else "_left"
    eef = np.asarray(st["eef_pos"], dtype=float)
    cam_xml = ""
    cp = frames / f"{n['cam']}_{tag}_calib.json"
    if cp.exists() and st.get("eef_quat_wxyz"):
        # the real wrist camera's pose relative to the real gripper frame (x = approach, y = closing axis) at t0, put on
        # the world's gripper (pointing down, fingers along body x)
        wc = json.loads(cp.read_text())
        r_tcp = _quat_wxyz_to_mat(st["eef_quat_wxyz"])
        p_b = TCP_IN_BODY @ (r_tcp.T @ (np.asarray(wc["pos"], dtype=float) - eef))
        r_b = TCP_IN_BODY @ (r_tcp.T @ np.asarray(wc["rot"], dtype=float))
        cam_xml = f'<camera name="{n["cam"]}" pos="{_vec(p_b)}" xyaxes="{_xyaxes(r_b)}" fovy="{_f(wc["fovy_deg"])}"/>'
    quat = ""
    if st.get("eef_quat_wxyz"):  # start as the real gripper starts (pointing forward); the first move turns it down
        from .twin_robot import _mat_to_quat_wxyz

        quat = f' quat="{_vec(_mat_to_quat_wxyz(_quat_wxyz_to_mat(st["eef_quat_wxyz"]) @ TCP_IN_BODY.T))}"'
    body = f"""    <!-- {arm.upper()} ARM: floating parallel gripper, starting in the real gripper's pose; ee_site{sfx} (between the
         fingertips) == real state["{arm}"]["eef_pos"]; the fingers slide along body x, 0-4.5 cm each (9 cm fully open);
         body -z is the approach direction (move_to points it straight down, fingers along world x at yaw 0). -->
    <body name="{n['mocap']}" mocap="true" pos="{_vec(eef)}"{quat}/>
    <body name="{n['body']}" pos="{_vec(eef)}"{quat} gravcomp="1">
      <freejoint name="{n['body']}_free"/>
      <site name="{n['site']}" pos="0 0 0" size="0.004" rgba="1 0 0 1"/>
      <geom name="palm{sfx}" type="box" pos="0 0 0.072" size="0.065 0.02 0.012" mass="0.3" rgba="0.15 0.15 0.15 1"/>
      {cam_xml}
      <body name="{n['fingers'][0]}_body" pos="0 0 0" gravcomp="1">
        <joint name="{n['fingers'][0]}" type="slide" axis="1 0 0" range="0 0.045" damping="8"/>
        <geom name="{n['fingers'][0]}_pad" type="box" pos="0.005 0 0.02" size="0.005 0.012 0.03" mass="0.05" friction="2 0.02 0.001" rgba="0.3 0.3 0.3 1"/>
      </body>
      <body name="{n['fingers'][1]}_body" pos="0 0 0" gravcomp="1">
        <joint name="{n['fingers'][1]}" type="slide" axis="-1 0 0" range="0 0.045" damping="8"/>
        <geom name="{n['fingers'][1]}_pad" type="box" pos="-0.005 0 0.02" size="0.005 0.012 0.03" mass="0.05" friction="2 0.02 0.001" rgba="0.3 0.3 0.3 1"/>
      </body>
    </body>

"""
    act = "".join(f'    <position name="{f}" joint="{f}" kp="300" ctrlrange="0 0.045" forcerange="-40 40"/>\n' for f in n["fingers"])
    weld = f'    <weld body1="{n["mocap"]}" body2="{n["body"]}" solref="0.01 1" solimp="0.95 0.99 0.001"/>\n'
    return body, act, weld


def build_twin_world_xml(frames: Path, tag: str = "t0") -> tuple[str, dict]:
    """Starter world for a two-arm scene: the head camera, the table and both grippers."""
    ag_calib = json.loads((frames / f"agentview_{tag}_calib.json").read_text())
    ag_depth = np.load(frames / f"agentview_{tag}_depth.npy")
    state = json.loads((frames / f"state_{tag}.json").read_text())
    table = estimate_table(ag_calib, ag_depth)
    bodies, acts, welds = "", "", ""
    for arm in ("right", "left"):
        b, a, w = _twin_gripper_xml(frames, tag, arm, state[arm])
        bodies, acts, welds = bodies + b, acts + a, welds + w
    t = table
    xml = f"""<mujoco model="rua_rsi_world">
  <!-- Generated by rua_rsi.world.init from {frames.name}/*_{tag} (two-arm scene). Edit freely, but keep the names
       ee_target, gripper, ee_site, finger_left, finger_right, wrist (right arm), the same names with _left appended
       (left arm; the left wrist camera is wrist_left), and the agentview camera. -->
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" cone="elliptic" impratio="10"/>
  <visual><global offwidth="{max(640, int(ag_calib.get('width', 640)))}" offheight="{max(640, int(ag_calib.get('height', 480)))}"/><quality shadowsize="2048"/></visual>
  <default>
    <geom condim="4" friction="1.0 0.01 0.001" solref="0.004 1"/>
  </default>

  <worldbody>
    <light name="key" pos="{_f(t['cx'])} {_f(t['cy'])} {_f(t['top_z'] + 2.0)}" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>
    <light name="fill" pos="{_f(t['cx'] + 1.0)} {_f(t['cy'])} {_f(t['top_z'] + 1.5)}" dir="-1 0 -1" diffuse="0.3 0.3 0.3"/>

    <!-- TABLE: dominant plane in the agentview depth (top z = {_f(t['top_z'])}, {t['inlier_fraction']:.0%} of points). -->
    <body name="table" pos="{_f(t['cx'])} {_f(t['cy'])} {_f(t['top_z'] - 0.025)}">
      <geom name="table_top" type="box" size="{_f(t['hx'])} {_f(t['hy'])} 0.025" rgba="0.55 0.45 0.35 1"/>
    </body>

    <!-- CAMERA: matches the real head camera (agentview) calibration. Do not move it. -->
    <camera name="agentview" pos="{_vec(ag_calib['pos'])}" xyaxes="{_xyaxes(ag_calib['rot'])}" fovy="{_f(ag_calib['fovy_deg'])}"/>

{bodies}    <!-- OBJECTS: add one <body name="..."> per object, each with <freejoint/> and simple geoms. -->

  </worldbody>

  <equality>
{welds}  </equality>
  <actuator>
{acts}  </actuator>
</mujoco>
"""
    return xml, {"table": table, "eef_pos": {a: state[a]["eef_pos"] for a in ("left", "right")}, "arms": 2}


def build_world_xml(frames: Path, tag: str = "t0") -> tuple[str, dict]:
    ag_calib = json.loads((frames / f"agentview_{tag}_calib.json").read_text())
    ag_depth = np.load(frames / f"agentview_{tag}_depth.npy")
    state = json.loads((frames / f"state_{tag}.json").read_text())
    if isinstance(state.get("left"), dict) and isinstance(state.get("right"), dict):
        return build_twin_world_xml(frames, tag)
    eef = np.asarray(state["eef_pos"], dtype=float)
    table = estimate_table(ag_calib, ag_depth)

    wrist_xml = ""
    wrist_calib_p = frames / f"wrist_{tag}_calib.json"
    if wrist_calib_p.exists():
        wc = json.loads(wrist_calib_p.read_text())
        rel = np.asarray(wc["pos"]) - eef
        wrist_xml = f'<camera name="wrist" pos="{_vec(rel)}" xyaxes="{_xyaxes(wc["rot"])}" fovy="{_f(wc["fovy_deg"])}"/>'

    # the gripper: the measured Panda hand by default, RUA_RSI_SIM_GRIPPER=template the older one (see SimRobot)
    if settings.sim_profile()["RUA_RSI_SIM_GRIPPER"] == "panda":
        robot_xml = f"""    <!-- ROBOT: floating parallel gripper with the real Panda hand's contact geometry (measured in reality, relative to
         ee_site = eef_pos): finger contact faces 1.8 cm wide spanning 0.95 cm below to 1.2 cm above ee_site, the hand's
         underside 3.0 cm above ee_site and 20 cm wide (across the fingers), 20 N finger force. -->
    <body name="ee_target" mocap="true" pos="{_vec(eef)}"/>
    <body name="gripper" pos="{_vec(eef)}" gravcomp="1">
      <freejoint name="gripper_free"/>
      <site name="ee_site" pos="0 0 0" size="0.004" rgba="1 0 0 1"/>
      <geom name="palm" type="box" pos="0 0 0.0765" size="0.0185 0.1 0.0465" mass="0.3" rgba="0.15 0.15 0.15 1"/>
      {wrist_xml}
      <body name="finger_left_body" pos="0 0 0" gravcomp="1">
        <joint name="finger_left" type="slide" axis="0 1 0" range="0 0.04" damping="100" armature="1" frictionloss="1"/>
        <geom name="finger_left_pad" type="box" pos="0 0.004 0.00125" size="0.009 0.004 0.01075" mass="0.05" friction="2 0.05 0.0001" solref="0.01 0.5" rgba="0.3 0.3 0.3 1"/>
        <geom name="finger_left_link" type="box" pos="0 0.012 0.021" size="0.009 0.004 0.009" contype="0" conaffinity="0" mass="0.01" rgba="0.3 0.3 0.3 1"/>
      </body>
      <body name="finger_right_body" pos="0 0 0" gravcomp="1">
        <joint name="finger_right" type="slide" axis="0 -1 0" range="0 0.04" damping="100" armature="1" frictionloss="1"/>
        <geom name="finger_right_pad" type="box" pos="0 -0.004 0.00125" size="0.009 0.004 0.01075" mass="0.05" friction="2 0.05 0.0001" solref="0.01 0.5" rgba="0.3 0.3 0.3 1"/>
        <geom name="finger_right_link" type="box" pos="0 -0.012 0.021" size="0.009 0.004 0.009" contype="0" conaffinity="0" mass="0.01" rgba="0.3 0.3 0.3 1"/>
      </body>
    </body>

"""
        actuator_xml = """    <position name="finger_left" joint="finger_left" kp="1000" ctrlrange="0 0.04" forcerange="-20 20"/>
    <position name="finger_right" joint="finger_right" kp="1000" ctrlrange="0 0.04" forcerange="-20 20"/>"""
    else:
        robot_xml = f"""    <!-- ROBOT: floating parallel gripper. ee_site (between the fingertips) == real eef_pos. -->
    <body name="ee_target" mocap="true" pos="{_vec(eef)}"/>
    <body name="gripper" pos="{_vec(eef)}" gravcomp="1">
      <freejoint name="gripper_free"/>
      <site name="ee_site" pos="0 0 0" size="0.004" rgba="1 0 0 1"/>
      <geom name="palm" type="box" pos="0 0 0.068" size="0.012 0.052 0.012" mass="0.3" rgba="0.15 0.15 0.15 1"/>
      {wrist_xml}
      <body name="finger_left_body" pos="0 0 0.026" gravcomp="1">
        <joint name="finger_left" type="slide" axis="0 1 0" range="0 0.04" damping="8"/>
        <geom name="finger_left_pad" type="box" pos="0 0.005 0" size="0.009 0.005 0.028" mass="0.05" friction="2 0.02 0.001" rgba="0.3 0.3 0.3 1"/>
      </body>
      <body name="finger_right_body" pos="0 0 0.026" gravcomp="1">
        <joint name="finger_right" type="slide" axis="0 -1 0" range="0 0.04" damping="8"/>
        <geom name="finger_right_pad" type="box" pos="0 -0.005 0" size="0.009 0.005 0.028" mass="0.05" friction="2 0.02 0.001" rgba="0.3 0.3 0.3 1"/>
      </body>
    </body>

"""
        actuator_xml = """    <position name="finger_left" joint="finger_left" kp="300" ctrlrange="0 0.04" forcerange="-40 40"/>
    <position name="finger_right" joint="finger_right" kp="300" ctrlrange="0 0.04" forcerange="-40 40"/>"""
    t = table
    xml = f"""<mujoco model="rua_rsi_world">
  <!-- Generated by rua_rsi.world.init from {frames.name}/*_{tag}. Edit freely, but keep the
       names ee_target, gripper, ee_site, finger_left, finger_right and the agentview camera. -->
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" cone="elliptic" impratio="10"/>
  <visual><global offwidth="640" offheight="640"/><quality shadowsize="2048"/></visual>
  <default>
    <geom condim="4" friction="1.0 0.01 0.001" solref="0.004 1"/>
  </default>

  <worldbody>
    <light name="key" pos="{_f(t['cx'])} {_f(t['cy'])} {_f(t['top_z'] + 2.0)}" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>
    <light name="fill" pos="{_f(t['cx'] + 1.0)} {_f(t['cy'])} {_f(t['top_z'] + 1.5)}" dir="-1 0 -1" diffuse="0.3 0.3 0.3"/>

    <!-- TABLE: dominant plane in the agentview depth (top z = {_f(t['top_z'])}, {t['inlier_fraction']:.0%} of points). -->
    <body name="table" pos="{_f(t['cx'])} {_f(t['cy'])} {_f(t['top_z'] - 0.025)}">
      <geom name="table_top" type="box" size="{_f(t['hx'])} {_f(t['hy'])} 0.025" rgba="0.55 0.45 0.35 1"/>
    </body>

    <!-- CAMERA: matches the real agentview calibration. Do not move it. -->
    <camera name="agentview" pos="{_vec(ag_calib['pos'])}" xyaxes="{_xyaxes(ag_calib['rot'])}" fovy="{_f(ag_calib['fovy_deg'])}"/>

{robot_xml}    <!-- OBJECTS: add one <body name="..."> per object, each with <freejoint/> and simple geoms,
         e.g. <body name="soup_can" pos="x y z"><freejoint/><geom type="cylinder" size="0.033 0.05" mass="0.3" rgba="0.8 0.2 0.1 1"/></body>
         Containers (bowls, baskets) can be built from several box geoms. -->

  </worldbody>

  <equality>
    <weld body1="ee_target" body2="gripper" solref="0.01 1" solimp="0.95 0.99 0.001"/>
  </equality>
  <actuator>
{actuator_xml}
  </actuator>
</mujoco>
"""
    return xml, {"table": table, "eef_pos": eef.tolist()}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m rua_rsi.world.init")
    ap.add_argument("--frames", default="frames")
    ap.add_argument("--out", default="world.xml")
    ap.add_argument("--tag", default="t0")
    a = ap.parse_args(argv)
    from ..toollog import log_tool

    xml, meta = build_world_xml(Path(a.frames), a.tag)
    Path(a.out).write_text(xml)
    log_tool("world.init", out=a.out)
    print(json.dumps({"wrote": a.out, **meta}, indent=1))


if __name__ == "__main__":
    main()
