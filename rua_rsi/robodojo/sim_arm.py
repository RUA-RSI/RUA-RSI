"""RoboDojo's two ARX X5 arms in the agent's MuJoCo world, moving as RoboDojo moves them.

    ./py -m rua_rsi.robodojo.sim_arm --world world.xml      # put the arms into a world (replaces any floating grippers)

What is taken from RoboDojo, so the world's robot does what the real one does:
  * the model: RoboDojo's ``X5A.urdf`` (``x5/X5A.xml``) at RoboDojo's base poses (``env_cfg/robot/dual_x5.yml``); every
    link collides with the scene and with the other links (self-collision on, joint-connected links excepted, as in
    PhysX); gravity off for the robot (``disable_gravity``); the wrist cameras on ``link6`` where the real ones are (from
    their t0 calibration);
  * the drives (``env/robot_manager/robot_config/x5.py``): joint position targets, arm kp 4400 / kd 40 / armature 0.01 /
    effort 100 / velocity limit 5 rad/s, gripper kp 2300 / kd 100 / effort 100; the physics step 0.004 s, 10 physics
    steps per control step;
  * a control step (``src/eval_client/eval_env.py`` ``take_action`` / ``process_control_info``): the arm targets
    interpolated in joint space from the measured joints over the first 8 physics steps and held over the last 2; the
    gripper command (0..1 -> joint7 = joint8 = -0.01..0.044 m) interpolated from the measured finger position the same
    way, then at every physics step kept within 20% of the finger range of the measured finger position
    (``MetaControl.process_gripper_val``); the gripper value RoboDojo reports is that last limited target
    (``obs_manager``), not the finger position, and so is the one here;
  * the planner: RoboDojo's cuRobo planner (``rua_rsi.robodojo.x5.planner``; identical plans for identical inputs);
  * the robot API: ``rua_rsi.robodojo.policy.robot.RoboDojoRobot`` itself, the class that drives the real arms, over
    a stand-in for RoboDojo's ``TASK_ENV`` (``SimTaskEnv``).

Running it again replaces what it added before.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .policy.robot import GRASP_OFFSET_M, RoboDojoRobot, StepBudgetExceeded

X5_DIR = Path(__file__).parent / "x5"
ARMS = ("left", "right")
BASES = {"left": ((-0.3, -0.45, 0.765), (0.707, 0.0, 0.0, 0.707)), "right": ((0.3, -0.45, 0.765), (0.707, 0.0, 0.0, 0.707))}
PREFIX = "x5_"                       # every element the arms add: x5_right_link1, x5_left_joint7, x5_right_act1, ...
PHYS_DT = 0.004                      # env_cfg/sim/sim_config.yml
SUBSTEPS = 10                        # physics steps per control step: 1 / (dt x collect_freq 25)
INTERP = 8                           # floor(0.8 x SUBSTEPS) interpolated, the rest held
GRIP_SCALE = (-0.01, 0.044)          # robot_config.yml gripper_scale (joint7 at command 0 and 1)
GRIP_EPS = 0.2                       # MetaControl.process_gripper_val
ARM_KP, ARM_KD, ARM_ARMATURE, ARM_EFFORT = 4400.0, 40.0, 0.01, 100.0
ARM_VEL_LIMIT = 5.0                  # x5.py arm velocity_limit_sim (rad/s, joints 1-6): PhysX caps the joint velocity
GRIP_KP, GRIP_KD, GRIP_EFFORT = 2300.0, 100.0, 100.0
FINGER_START = 0.044                 # x5.py init joint7 / joint8
WRIST_CAMS = {"right": "wrist", "left": "wrist_left"}
RD_CAMERAS = {"agentview": "cam_head", "wrist": "cam_right_wrist", "wrist_left": "cam_left_wrist"}
DECOMPOSED = ("link3",)              # ARX.usd: link3 convexDecomposition (x5/meshes/link3_part*.stl, CoACD), others convexHull
OLD_ROBOT = ("ee_target", "ee_target_left", "gripper", "gripper_left")   # the floating grippers of earlier worlds


def is_x5_world(xml_path: str | Path) -> bool:
    try:
        return f'name="{PREFIX}right_joint1"' in Path(xml_path).read_text()
    except OSError:
        return False


def world_with_arms(world: str | Path, frames: str | Path | None = None) -> Path:
    """The world a RoboDojo tool runs: the agent's ``world.xml`` with RoboDojo's arms put in (``world_x5.xml`` next to
    it, rebuilt whenever the world or this module is newer). Worlds of other benchmarks, and worlds that already have
    the arms, are returned as they are. The agent never models the robot: it is known exactly."""
    world = Path(world).resolve()
    frames = Path(frames).resolve() if frames else world.parent / "frames"
    if (os.environ.get("RUA_RSI_TWIN_PROFILE") != "robodojo" or os.environ.get("RUA_RSI_X5_ARMS") == "0"
            or is_x5_world(world)
            or not (frames / "state_t0.json").exists()):
        return world
    out = world.with_name(world.stem + "_x5.xml")
    newest = max(world.stat().st_mtime, Path(__file__).stat().st_mtime, (frames / "state_t0.json").stat().st_mtime)
    if not out.exists() or out.stat().st_mtime < newest:
        tmp = world.with_name(f".{world.stem}_x5.{os.getpid()}.xml")
        shutil.copyfile(world, tmp)
        add_arms(tmp, frames)
        tmp.replace(out)
    return out


# ---------------------------------------------------------------------------------------------------------- the model
def _arm_source() -> tuple[str, str]:
    arm = (X5_DIR / "X5A.xml").read_text()
    return (re.search(r"<asset>(.*?)</asset>", arm, re.S).group(1), re.search(r"<worldbody>(.*?)</worldbody>", arm, re.S).group(1))


def _prefixed(text: str, p: str) -> str:
    text = re.sub(r'name="([^"]+)"', lambda m: f'name="{p}{m.group(1)}"', text)
    return re.sub(r'mesh="([^"]+)"', lambda m: f'mesh="{p}{m.group(1)}"', text)


def posed_model(joints: dict[str, Sequence[float]], fingers: float = FINGER_START) -> tuple[Any, Any]:
    """Both arms alone (RoboDojo's model, names as in the world) at the given arm joints: a MuJoCo model and data."""
    import mujoco

    assets, body = _arm_source()
    xml = (f'<mujoco><compiler angle="radian" meshdir="{X5_DIR}"/><asset>'
           + "".join(_prefixed(assets, f"{PREFIX}{a}_") for a in ARMS) + "</asset><worldbody>"
           + "".join(f'<body name="{PREFIX}{a}_base" pos="{" ".join(map(str, p))}" quat="{" ".join(map(str, q))}">'
                     f'{_prefixed(body, f"{PREFIX}{a}_")}</body>' for a, (p, q) in BASES.items()) + "</worldbody></mujoco>")
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    for a in ARMS:
        for k, q in enumerate(list(joints[a])[:6]):
            d.joint(f"{PREFIX}{a}_joint{k + 1}").qpos[0] = q
        for j in ("joint7", "joint8"):
            d.joint(f"{PREFIX}{a}_{j}").qpos[0] = fingers
    mujoco.mj_forward(m, d)
    return m, d


def _project_uv(calib: dict[str, Any], pts: np.ndarray) -> np.ndarray:
    R, c = np.asarray(calib["rot"]), np.asarray(calib["pos"])
    p = (pts - c) @ R
    z = np.maximum(-p[:, 2], 1e-6)
    u = calib["cx"] + calib["fx"] * p[:, 0] / z
    v = calib["cy"] - calib["fy"] * p[:, 1] / z
    return np.stack([u / calib["width"], 1.0 - v / calib["height"]], axis=1).clip(0, 1)


def _write_obj(path: Path, verts: np.ndarray, faces: np.ndarray, uv: np.ndarray | None) -> None:
    lines = [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in verts]
    if uv is None:
        lines += [f"f {a + 1} {b + 1} {c + 1}" for a, b, c in faces]
    else:
        lines += [f"vt {u:.6f} {v:.6f}" for u, v in uv]
        lines += [f"f {a + 1}/{a + 1} {b + 1}/{b + 1} {c + 1}/{c + 1}" for a, b, c in faces]
    path.write_text("\n".join(lines) + "\n")


def _fmt(v: Sequence[float]) -> str:
    return " ".join(f"{float(x):.6f}" for x in v)


def strip(root: ET.Element) -> int:
    """Remove the robot of an earlier world: floating grippers (and their welds and finger actuators), the static arm
    meshes of ``rua_rsi.robodojo.arms``, and arms this module added."""
    removed = 0
    old_names = set(OLD_ROBOT)
    wb = root.find("worldbody")
    if wb is not None:
        for b in list(wb):
            if b.tag == "body" and b.get("name") in old_names:
                old_names |= {e.get("name") for e in b.iter() if e.get("name")}
                wb.remove(b)
                removed += 1
    for parent in list(root.iter()):
        for el in list(parent):
            n = el.get("name") or ""
            refs = {el.get(k) for k in ("body1", "body2", "joint", "joint1", "joint2", "geom1", "geom2", "site")}
            if (n.startswith(PREFIX) or n.startswith("arm_") or n in ("wrist_static", "wrist_left_static")
                    or (el.tag in ("weld", "connect", "position", "motor", "general", "exclude", "pair", "joint")
                        and refs & old_names) or (el.get("mesh") or "").startswith(PREFIX)):
                parent.remove(el)
                removed += 1
    return removed


def _old_keyframes(world: Path, root: ET.Element) -> list[dict[str, Any]]:
    """The world's keyframes by joint and actuator name (adding the arms and removing the floating grippers changes
    the qpos layout); the <keyframe> section is taken out and written back by ``_rewrite_keyframes``."""
    kf = root.find("keyframe")
    if kf is None or not len(kf):
        return []
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(world))
    out = []
    for k in range(m.nkey):
        jq, jv = {}, {}
        for j in range(m.njnt):
            n = m.joint(j).name
            a, nq = int(m.jnt_qposadr[j]), {0: 7, 1: 4}.get(int(m.jnt_type[j]), 1)
            b, nv = int(m.jnt_dofadr[j]), {0: 6, 1: 3}.get(int(m.jnt_type[j]), 1)
            if n:
                jq[n], jv[n] = m.key_qpos[k][a:a + nq].tolist(), m.key_qvel[k][b:b + nv].tolist()
        ctrl = {m.actuator(i).name: float(m.key_ctrl[k][i]) for i in range(m.nu) if m.actuator(i).name}
        out.append({"name": m.key(k).name, "time": float(m.key_time[k]), "qpos": jq, "qvel": jv, "ctrl": ctrl})
    root.remove(kf)
    return out


def _rewrite_keyframes(world: Path, keys: list[dict[str, Any]], st: dict[str, Any]) -> None:
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(world))
    tree = ET.parse(world)
    root = tree.getroot()
    kf = ET.SubElement(root, "keyframe")
    for key in keys:
        qpos, qvel, ctrl = m.qpos0.copy(), np.zeros(m.nv), np.zeros(m.nu)
        for j in range(m.njnt):
            n = m.joint(j).name
            a, b = int(m.jnt_qposadr[j]), int(m.jnt_dofadr[j])
            if n in key["qpos"]:
                v = key["qpos"][n]
                qpos[a:a + len(v)] = v
                qvel[b:b + len(key["qvel"][n])] = key["qvel"][n]
        for a in ARMS:   # the arms at their t0 joints, the fingers open, the drives holding there
            for k, q in enumerate(st[a]["joints"][:6]):
                qpos[m.jnt_qposadr[m.joint(f"{PREFIX}{a}_joint{k + 1}").id]] = q
                ctrl[m.actuator(f"{PREFIX}{a}_act{k + 1}").id] = q
            for k in (7, 8):
                qpos[m.jnt_qposadr[m.joint(f"{PREFIX}{a}_joint{k}").id]] = FINGER_START
                ctrl[m.actuator(f"{PREFIX}{a}_act{k}").id] = GRIP_SCALE[1]
        for i in range(m.nu):
            if m.actuator(i).name in key["ctrl"]:
                ctrl[i] = key["ctrl"][m.actuator(i).name]
        attrs = {"time": str(key["time"]), "qpos": _fmt(qpos), "qvel": _fmt(qvel)}
        if m.nu:
            attrs["ctrl"] = _fmt(ctrl)
        if key["name"]:
            attrs["name"] = key["name"]
        ET.SubElement(kf, "key", attrs)
    ET.indent(tree, space="  ")
    tree.write(world)


def add_arms(world: Path, frames: Path) -> dict[str, Any]:
    """Put RoboDojo's two arms, posed at the episode's t0 joints, into ``world`` (in place)."""
    import mujoco

    from PIL import Image

    world = Path(world).resolve()
    frames = Path(frames).resolve()
    out_dir = world.parent / "assets" / "x5"
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True)
    st = json.loads((frames / "state_t0.json").read_text())
    calib = json.loads((frames / "agentview_t0_calib.json").read_text())
    Image.open(frames / "agentview_t0.png").convert("RGB").save(out_dir / "photo.png")

    tree = ET.parse(world)
    root = tree.getroot()
    keys = _old_keyframes(world, root)
    removed = strip(root)
    opt = root.find("option")
    if opt is None:
        opt = ET.Element("option")
        root.insert(1, opt)
    # PhysX drives are implicit: kd 40 on the light wrist joints needs MuJoCo's implicit damping to stay stable
    opt.set("integrator", "implicitfast")
    ts = float(opt.get("timestep", "0.002"))
    n = PHYS_DT / ts
    if abs(n - round(n)) > 1e-6 or round(n) < 1:   # a physics step of RoboDojo must be whole MuJoCo steps
        opt.set("timestep", "0.002")

    comp = root.find("compiler")
    deg = comp is None or comp.get("angle", "degree") != "radian"   # MuJoCo reads angles in degrees by default
    m, d = posed_model({a: st[a]["joints"] for a in ARMS})
    asset = root.find("asset")
    if asset is None:
        asset = ET.Element("asset")
        root.insert(1, asset)
    ET.SubElement(asset, "texture", name=f"{PREFIX}tex", type="2d", file="assets/x5/photo.png")
    ET.SubElement(asset, "material", name=f"{PREFIX}mat", texture=f"{PREFIX}tex", emission="0.85", specular="0",
                  shininess="0", reflectance="0")
    for f in sorted((X5_DIR / "meshes").glob("*.STL")) + sorted((X5_DIR / "meshes").glob("*.stl")):
        shutil.copyfile(f, out_dir / f.name)
    default = root.find("default")
    if default is None:
        default = ET.Element("default")
        root.insert(list(root).index(asset) + 1, default)
    # the robot's own contact parameters, not the world's defaults: PhysX's default material (ARX.usd binds none):
    # friction 0.5, no restitution
    rd = ET.SubElement(default, "default", {"class": f"{PREFIX}robot"})
    ET.SubElement(rd, "geom", condim="4", friction="0.5 0.005 0.0001", solref="0.004 1", solimp="0.95 0.99 0.001")

    wb = root.find("worldbody")
    acts = root.find("actuator")
    if acts is None:
        acts = ET.SubElement(root, "actuator")
    n_vis = 0
    for a in ARMS:
        p, q = BASES[a]
        base = ET.SubElement(wb, "body", name=f"{PREFIX}{a}_base", pos=_fmt(p), quat=_fmt(q))
        ET.SubElement(base, "inertial", pos="0 0 0", mass="1", diaginertia="0.001 0.001 0.001")  # fixed to the table
        # the arm's bodies, joints and inertias as in X5A.xml; geoms rebuilt below
        _, body_src = _arm_source()
        src = ET.fromstring(f"<root>{_prefixed(body_src, f'{PREFIX}{a}_')}</root>")
        bodies: dict[str, ET.Element] = {f"{PREFIX}{a}_base": base}

        def copy(el: ET.Element, parent: ET.Element) -> None:
            for c in el:
                if c.tag == "body":
                    attrs = dict(c.attrib)
                    fj = next((j for j in c if j.tag == "joint" and j.get("type") == "slide"), None)
                    if fj is not None:
                        # a finger: the model's initial configuration is the fingers open (as in every first frame),
                        # with the joint still reading 0..0.044 as in RoboDojo (ref = the open value)
                        ax = np.array([float(x) for x in fj.get("axis").split()])
                        attrs["pos"] = _fmt(np.array([float(x) for x in attrs["pos"].split()]) + ax * FINGER_START)
                    b = ET.SubElement(parent, "body", attrs, gravcomp="1")
                    bodies[c.get("name")] = b
                    copy(c, b)
                elif c.tag == "inertial":
                    ET.SubElement(parent, "inertial", dict(c.attrib))
                elif c.tag == "geom" and c.get("contype") != "0":
                    # a collision copy of RoboDojo's mesh (convex hull; link3 convex-decomposed, as in ARX.usd)
                    fname = c.get("mesh")[len(f"{PREFIX}{a}_"):]
                    parts = sorted(out_dir.glob(f"{fname}_part*.stl")) if fname in DECOMPOSED else []
                    for k, f in enumerate(parts or [next(f for f in out_dir.iterdir()
                                                         if f.stem == fname and f.suffix.lower() == ".stl")]):
                        mesh = f"{PREFIX}col_{f.stem}"
                        if not any(e.get("name") == mesh for e in asset):
                            ET.SubElement(asset, "mesh", name=mesh, file=f"assets/x5/{f.name}")
                        attrs = {k2: c.get(k2) for k2 in ("pos", "quat") if c.get(k2)}
                        ET.SubElement(parent, "geom", name=f"{PREFIX}{a}_col_{f.stem}", type="mesh", mesh=mesh,
                                      group="3", rgba="0.2 0.2 0.2 1", density="0", **attrs, **{"class": f"{PREFIX}robot"})
                elif c.tag == "joint":
                    j = dict(c.attrib)
                    j.pop("actuatorfrcrange", None)
                    k = int(j["name"][-1])
                    if k <= 6:
                        j["armature"] = str(ARM_ARMATURE)
                        if deg:
                            j["range"] = _fmt([math.degrees(float(x)) for x in j["range"].split()])
                    j["limited"] = "true"
                    if j.get("type") == "slide":
                        j["ref"] = str(FINGER_START)
                    ET.SubElement(parent, "joint", j)
        copy(src, base)
        # geoms: collision copies of RoboDojo's meshes (group 3), and visual copies painted with the head photo
        for g in range(m.ngeom):
            bname = m.body(int(m.geom_bodyid[g])).name
            if not bname.startswith(f"{PREFIX}{a}_"):
                continue
            body_el = bodies.get(bname) or (base if bname == "world" else None)
            if body_el is None:
                body_el = base
            mid = int(m.geom_dataid[g])
            if int(m.geom_contype[g]) != 0:
                continue   # collision copies: added with the bodies above
            # visual: the mesh in its body's frame (so MuJoCo's own re-centring cannot move it), UV from the photo at t0
            va, vn = int(m.mesh_vertadr[mid]), int(m.mesh_vertnum[mid])
            fa, fn = int(m.mesh_faceadr[mid]), int(m.mesh_facenum[mid])
            verts = np.asarray(m.mesh_vert[va:va + vn], dtype=float)
            faces = np.asarray(m.mesh_face[fa:fa + fn], dtype=int)
            Rg = np.zeros(9)
            mujoco.mju_quat2Mat(Rg, m.geom_quat[g])
            vb = verts @ Rg.reshape(3, 3).T + m.geom_pos[g]                       # body frame
            vw = verts @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]          # world frame at t0
            name = f"{PREFIX}{a}_vis{g}"
            _write_obj(out_dir / f"{name}.obj", vb, faces, _project_uv(calib, vw))
            ET.SubElement(asset, "mesh", name=name, file=f"assets/x5/{name}.obj", inertia="shell")
            ET.SubElement(body_el, "geom", name=name, type="mesh", mesh=name, material=f"{PREFIX}mat", contype="0",
                          conaffinity="0", group="1", density="0")
            n_vis += 1
        # the wrist camera, fixed to link6 where the real one is at t0
        cp = frames / f"{WRIST_CAMS[a]}_t0_calib.json"
        if cp.exists():
            c = json.loads(cp.read_text())
            l6 = m.body(f"{PREFIX}{a}_link6").id
            R6, p6 = d.xmat[l6].reshape(3, 3), d.xpos[l6]
            Rc = R6.T @ np.asarray(c["rot"])
            pc = R6.T @ (np.asarray(c["pos"]) - p6)
            ET.SubElement(bodies[f"{PREFIX}{a}_link6"], "camera", name=WRIST_CAMS[a], pos=_fmt(pc),
                          xyaxes=_fmt(list(Rc[:, 0]) + list(Rc[:, 1])), fovy=f"{c['fovy_deg']:.4f}")
        # PhysX leaves out the pairs a joint connects; MuJoCo does that for a moving parent only (the base is static)
        contact = root.find("contact")
        if contact is None:
            contact = ET.Element("contact")
            root.insert(list(root).index(wb) + 1, contact)
        ET.SubElement(contact, "exclude", name=f"{PREFIX}{a}_base_link1", body1=f"{PREFIX}{a}_base",
                      body2=f"{PREFIX}{a}_link1")
        for k in range(1, 7):
            ET.SubElement(acts, "position", name=f"{PREFIX}{a}_act{k}", joint=f"{PREFIX}{a}_joint{k}", kp=str(ARM_KP),
                          kv=str(ARM_KD), forcerange=f"{-ARM_EFFORT} {ARM_EFFORT}", forcelimited="true")
        for k in (7, 8):
            ET.SubElement(acts, "position", name=f"{PREFIX}{a}_act{k}", joint=f"{PREFIX}{a}_joint{k}", kp=str(GRIP_KP),
                          kv=str(GRIP_KD), forcerange=f"{-GRIP_EFFORT} {GRIP_EFFORT}", forcelimited="true")
    ET.indent(tree, space="  ")
    tree.write(world)
    if keys:
        _rewrite_keyframes(world, keys, st)
        tree = ET.parse(world)
    model = mujoco.MjModel.from_xml_path(str(world))   # still compiles
    return {"arms": list(ARMS), "visual_meshes": n_vis, "removed_old_robot_elements": removed,
            "timestep": model.opt.timestep, "cameras": [WRIST_CAMS[a] for a in ARMS]}


# ------------------------------------------------------------------------------------------------- RoboDojo stand-in
class _Robot:
    """What RoboDojoRobot reads of one RoboDojo arm."""

    def __init__(self, arm: str) -> None:
        p, q = BASES[arm]
        self.arm = arm
        self.robot_name = "x5"
        self.entity_origin_pose = list(p) + list(q)


class _Manager:
    def __init__(self, env: "SimTaskEnv") -> None:
        self.env = env
        self.robots = {f"{a}_arm": _Robot(a) for a in ARMS}
        self._planner = None

    @property
    def planner(self) -> dict[str, Any]:
        if self._planner is None:
            from .x5.planner import get_planner

            self._planner = get_planner()
        return {"x5": self._planner}

    def get_robot_by_arm_name(self, name: str) -> _Robot:
        return self.robots[name]

    def get_joint(self, robot: _Robot, env_idx_list: Any = None) -> list[np.ndarray]:
        return [self.env.arm_joints(robot.arm)]


class SimTaskEnv:
    """The parts of RoboDojo's ``TASK_ENV`` that ``RoboDojoRobot`` uses, over the MuJoCo world with the X5 arms."""

    def __init__(self, sim: "X5SimRobot", step_lim: int) -> None:
        self.sim = sim
        self.robot_manager = _Manager(self)
        self.take_action_cnt = [0]
        self.step_lim = int(step_lim)
        self.end_flag = [False]

    def arm_joints(self, arm: str) -> np.ndarray:
        return np.array([self.sim.data.joint(f"{PREFIX}{arm}_joint{k}").qpos[0] for k in range(1, 7)])

    def get_obs(self) -> dict[str, Any]:
        s = self.sim
        state: dict[str, Any] = {}
        for a in ARMS:
            l6 = s.model.body(f"{PREFIX}{a}_link6").id
            q = np.zeros(4)
            import mujoco

            mujoco.mju_mat2Quat(q, s.data.xmat[l6])
            state[f"{a}_arm_joint_state"] = self.arm_joints(a)
            state[f"{a}_ee_joint_state"] = np.array([(s.grip_ctrl[a] - GRIP_SCALE[0]) / (GRIP_SCALE[1] - GRIP_SCALE[0])])
            state[f"{a}_ee_pose"] = np.concatenate([s.data.xpos[l6], q])
        vision = {}
        if s._renderer is not None and s.with_vision and s._want_vision:
            s._want_vision = False
            for alias, rd in RD_CAMERAS.items():
                try:
                    s.model.camera(alias)
                except KeyError:
                    continue
                rgb, depth = s._render(alias)
                calib = s._calib(alias)
                K = np.array([[calib["fx"], 0, calib["cx"]], [0, calib["fy"], calib["cy"]], [0, 0, 1.0]])
                E = np.eye(4)
                E[:3, :3], E[:3, 3] = np.asarray(calib["rot"]), np.asarray(calib["pos"])
                vision[rd] = {"color": rgb, "depth": depth, "intrinsic_matrix": K, "extrinsics_matrix": E}
        return {"state": state, "vision": vision, "instruction": os.environ.get("RUA_RSI_INSTRUCTION", "")}

    def take_action(self, data: dict[str, np.ndarray]) -> None:
        if self.take_action_cnt[0] >= self.step_lim:
            return
        self.take_action_cnt[0] += 1
        self.sim.pending = data
        self.sim._control_step()


class X5SimRobot(RoboDojoRobot):
    """RoboDojo's robot API (the real class) on the X5 arms of the agent's world, plus what ``practice`` reads."""

    ROBOT_PREFIXES = (PREFIX,)

    def __init__(self, xml_path: str | Path, img_hw: int = 480, max_steps: int = 10_000, render: bool = True,
                 img_w: int | None = None, vision: bool = True) -> None:
        import mujoco

        from ..world.twin_robot import TwinSimRobot

        self.mj = mujoco
        self.xml_path = Path(xml_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)
        self.img_h, self.img_w = int(img_hw), int(img_w or img_hw)
        self.max_steps = int(max_steps)
        self.with_vision = vision
        self.frames: list[np.ndarray] = []
        self.move_targets: list[list[float]] = []
        self.move_calls: list[dict[str, Any]] = []
        self.pending: dict[str, np.ndarray] | None = None
        self._want_vision = False   # images only for observe(): state reads need none (and rendering is slow)
        self._n = max(1, int(round(PHYS_DT / self.model.opt.timestep)))
        self._jadr = {a: [int(self.model.joint(f"{PREFIX}{a}_joint{k}").qposadr[0]) for k in range(1, 9)] for a in ARMS}
        self._act = {a: [self.model.actuator(f"{PREFIX}{a}_act{k}").id for k in range(1, 9)] for a in ARMS}
        self._arm_q = np.array([self._jadr[a][k] for a in ARMS for k in range(6)])
        self._arm_dof = np.array([int(self.model.joint(f"{PREFIX}{a}_joint{k}").dofadr[0]) for a in ARMS for k in range(1, 7)])
        self._renderer = None
        if render:
            os.environ.setdefault("MUJOCO_GL", "egl")
            try:
                self._renderer = mujoco.Renderer(self.model, self.img_h, self.img_w)
            except Exception as exc:  # noqa: BLE001
                print(f"[X5SimRobot] rendering disabled: {exc}")
        # t0: the arm joints of the episode's first frame (all zero in RoboDojo), the fingers open, targets = state
        st0 = self._state_t0()
        for a in ARMS:
            for k, q in enumerate((st0[a]["joints"] if st0 else [0.0] * 6)[:6]):
                self.data.qpos[self._jadr[a][k]] = q
            for k in (6, 7):
                self.data.qpos[self._jadr[a][k]] = FINGER_START
        mujoco.mj_forward(self.model, self.data)
        self.grip_ctrl = {a: GRIP_SCALE[1] for a in ARMS}       # RoboDojo's last gripper control (set_robot_init_state)
        for a in ARMS:
            self._set_targets(a, self.data.qpos[self._jadr[a][:6]], self.grip_ctrl[a])
        self.steps = 0
        super().__init__(SimTaskEnv(self, self.max_steps))
        self._twin = TwinSimRobot   # borrowed helpers below

    # ------------------------------------------------------------------ physics
    def _state_t0(self) -> dict[str, Any] | None:
        for f in (self.xml_path.parent / "frames" / "state_t0.json", self.xml_path.parent.parent / "frames" / "state_t0.json"):
            if f.exists():
                try:
                    return json.loads(f.read_text())
                except ValueError:
                    return None
        return None

    def _set_targets(self, a: str, arm: Sequence[float], grip: float) -> None:
        for k in range(6):
            self.data.ctrl[self._act[a][k]] = float(arm[k])
        self.data.ctrl[self._act[a][6]] = float(grip)
        self.data.ctrl[self._act[a][7]] = float(grip)

    def _finger(self, a: str) -> float:
        return float(self.data.qpos[self._jadr[a][6]])

    def _control_step(self) -> None:
        """One RoboDojo control step (take_action) with the targets in ``self.pending``."""
        if self.steps >= self.max_steps:
            raise StepBudgetExceeded(f"step budget of {self.max_steps} exhausted")
        data = self.pending or {}
        self.pending = None
        lo, hi = GRIP_SCALE
        plan = {}
        for a in ARMS:
            cur = self.data.qpos[self._jadr[a][:6]].copy()
            tgt = np.asarray(data.get(f"{a}_arm_joint_state", self.data.ctrl[self._act[a][:6]]), dtype=float).reshape(-1)[:6]
            c = data.get(f"{a}_ee_joint_state")
            g_tgt = (float(np.clip(np.asarray(c, dtype=float).reshape(-1)[0], 0, 1)) * (hi - lo) + lo) if c is not None \
                else self.grip_ctrl[a]
            plan[a] = (cur, tgt, self._finger(a), g_tgt)
        for i in range(SUBSTEPS):
            for a, (cur, tgt, g0, g1) in plan.items():
                if i < INTERP:
                    al = (i + 1) / (INTERP + 1)
                    arm = (1 - al) * cur + al * tgt
                    g = float(np.clip((1 - al) * g0 + al * g1, lo, hi))
                else:
                    arm, g = tgt, float(np.clip(g1, lo, hi))
                real = self._finger(a)
                if abs(g - real) / (hi - lo) >= GRIP_EPS:
                    g = real + (hi - lo) * GRIP_EPS * (1 if g > real else -1)
                self.grip_ctrl[a] = g
                self._set_targets(a, arm, g)
            self._physics_step()
        self.steps += 1
        if self._move_during is not None and not self._move_during.get("step"):
            self._maybe_move_during()
        if self._renderer is not None and self.steps % 2 == 0:
            self.frames.append(self._render("agentview")[0])

    def _physics_step(self) -> None:
        """One RoboDojo physics step (``self._n`` MuJoCo steps), with the arm joints' velocity capped at
        ``ARM_VEL_LIMIT`` as PhysX caps it: a step that ends faster has its velocity clipped and its position moved back
        by the excess over that step."""
        dt, clipped = self.model.opt.timestep, False
        for _ in range(self._n):
            self.mj.mj_step(self.model, self.data)
            v = self.data.qvel[self._arm_dof]
            if np.any(np.abs(v) > ARM_VEL_LIMIT):
                vc = np.clip(v, -ARM_VEL_LIMIT, ARM_VEL_LIMIT)
                self.data.qpos[self._arm_q] -= (v - vc) * dt
                self.data.qvel[self._arm_dof] = vc
                clipped = True
            else:
                clipped = False
        if clipped:   # positions changed after the step: bring the derived quantities up to date
            self.mj.mj_forward(self.model, self.data)

    # ------------------------------------------------------------------ the API calls practice records
    def _move(self, goals: dict[str, tuple[Sequence[float], float | None]], max_steps: int, tol: float) -> dict[str, Any]:
        for a, (xyz, _) in goals.items():
            self.move_targets.append([float(x) for x in xyz])
        out = super()._move(goals, max_steps, tol)
        for a, (xyz, _) in goals.items():
            cur = self._grasp_point(a)
            self.move_calls.append({"arm": a, "goal": [round(float(x), 3) for x in xyz], "max_steps": int(max_steps),
                                    "planned": bool(out.get("planned")), **({"why": out["note"]} if out.get("note") else {})})
        return out

    # ------------------------------------------------------------------ a scene change while the policy acts
    _move_during: dict[str, Any] | None = None

    def set_move_during(self, body: str, shift_xy: Sequence[float], trigger_m: float) -> None:
        """As SimRobot.set_move_during: the first time either grasp point comes within trigger_m of body
        (horizontally), the body is moved by shift_xy on its free joint."""
        from ..world.sim_robot import SimRobot

        SimRobot.set_move_during(self, body, shift_xy, trigger_m)

    def _maybe_move_during(self) -> None:
        ev = self._move_during
        xy = self.data.body(ev["body"]).xpos[:2]
        near = False
        for a in ARMS:
            l6 = self.data.body(f"{PREFIX}{a}_link6")
            grip = l6.xpos + GRASP_OFFSET_M * l6.xmat.reshape(3, 3)[:, 0]
            near |= float(np.linalg.norm(xy - grip[:2])) <= ev["trigger_m"]
        if not near:
            return
        adr, vadr = self.model.jnt_qposadr[ev["joint"]], self.model.jnt_dofadr[ev["joint"]]
        self.data.qpos[adr:adr + 2] += ev["shift_xy"]
        self.data.qvel[vadr:vadr + 6] = 0.0
        self.mj.mj_forward(self.model, self.data)
        ev["step"] = self.steps

    def observe(self) -> dict[str, Any]:
        if self._renderer is None:   # as TwinSimRobot: say so rather than hand back a frame without cameras
            raise RuntimeError("rendering is unavailable in this process (--no-render or no GL); use body_pos() instead")
        self._want_vision = True
        return super().observe()

    def instruction(self) -> str:
        return os.environ.get("RUA_RSI_INSTRUCTION", "")

    # ------------------------------------------------------------------ what practice and success checks read
    def arm_states(self) -> dict[str, tuple[np.ndarray, bool, float]]:
        self._raw()
        return {a: (self._grasp_point(a).copy(), self.grip_goal.get(a, 1.0) < 0.5,
                    float(self.data.qpos[self._jadr[a][6]] + self.data.qpos[self._jadr[a][7]])) for a in ARMS}

    def _is_robot(self, name: str) -> bool:
        return name in ("world", "table") or name.startswith(self.ROBOT_PREFIXES)

    def _render(self, cam: str, collision: bool = False) -> tuple[np.ndarray, np.ndarray]:
        return self._twin._render(self, cam, collision)

    def _has_photo(self) -> bool:
        return self._twin._has_photo(self)

    def _calib(self, cam: str) -> dict[str, Any]:
        return self._twin._calib(self, cam)

    def object_bodies(self) -> list[str]:
        return self._twin.object_bodies(self)

    def perturb(self, seed: int, lo: float = 0.01, hi: float = 0.02) -> dict[str, list[float]]:
        return self._twin.perturb(self, seed, lo, hi)

    def body_names(self) -> list[str]:
        return [self.model.body(i).name for i in range(self.model.nbody)]

    def body_pos(self, name: str) -> np.ndarray:
        return self.data.body(name).xpos.copy()

    def save_video(self, path: str | Path, fps: int = 12) -> str | None:
        return self._twin.save_video(self, path, fps)

    @property
    def _substeps(self) -> int:   # perturb() settles with this many MuJoCo steps
        return self._n * SUBSTEPS


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m rua_rsi.robodojo.sim_arm")
    ap.add_argument("--world", default="world.xml")
    ap.add_argument("--frames", default="frames")
    a = ap.parse_args()
    print(json.dumps(add_arms(Path(a.world), Path(a.frames)), indent=1))


if __name__ == "__main__":
    main()
