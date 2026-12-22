"""RoboCasa's PandaOmron in the agent's MuJoCo world, moving as RoboCasa moves it.

    RUA_RSI_SIM_ROBOT=pandaomron ./py -m rua_rsi.world.practice ...     # chosen by ./py for RoboCasa scenes

The practice world is the agent's world.xml with its own robot (the floating gripper: ee_target, gripper) taken out and
RoboCasa's robot put in, run by robosuite 1.5 exactly as RoboCasa runs it:
  * the model: robosuite's PandaOmron (Omron wheeled base with torso lift, Panda arm, Panda gripper), its root body where
    RoboCasa puts it (``EnvUtils.set_robot_to_position``: the root at (10, 10, 0) turned to the base's heading, the base
    driven to its place by the mobile joints), the arm at the episode's t0 joints (RoboCasa adds Gaussian noise to its
    fixed start pose, so every episode starts differently: ``state()["arm_joints"]`` of the first frame);
  * RoboCasa's cameras on the robot (``CamUtils`` configs for PandaOmron: the agentview cameras on the torso support,
    eye_in_hand on the hand), with the poses and fields of view of the real scene;
  * the controller: robosuite's HYBRID_MOBILE_BASE composite controller as ``create_env`` loads it with RoboCasa's
    changes (arm OSC_POSE in the base frame, base JOINT_VELOCITY_LEGACY, torso JOINT_POSITION; body part order right,
    right_gripper, base, torso), 20 Hz control on 2 ms physics steps, ``lite_physics``, multi-CCD on, sleeping off;
  * the physics options of RoboCasa's world (robosuite's base world: impratio 20, elliptic cones, ...): the agent's own
    <option> is not used;
  * the robot API: ``rua_rsi.reality.robocasa_env.RoboCasaReality`` itself, the class that drives the real robot.

The agent's world keeps its bodies and assets; its default classes are written out on its own elements, so they do not
reach the robot.
"""

from __future__ import annotations

import json
import os
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..reality.robocasa_env import CAMERAS, RoboCasaReality

ROBOT_ENV = "pandaomron"
AGENT_ROBOT = ("ee_target", "ee_target_left", "gripper", "gripper_left")   # the floating grippers of the world templates
ROBOT_PREFIXES = ("robot0_", "mobilebase0_", "gripper0_", "left_eef_target", "right_eef_target")
ROOT_POS = (10.0, 10.0, 0.0)            # RoboCasa: robot_model.set_base_xpos([10, 10, z]) before driving it into place
# RoboCasa's cameras on PandaOmron (robocasa/utils/camera_utils.py CAM_CONFIGS, as compiled in a RoboCasa scene):
# name -> (parent body, pos, quat wxyz, fovy)
ROBOT_CAMERAS = {
    "robot0_agentview_center": ("mobilebase0_support", (-0.6, 0.0, 1.15), (0.63695, 0.33252, -0.31992, -0.61756), 45.0),
    "robot0_agentview_left": ("mobilebase0_support", (-0.5, 0.35, 1.05), (0.55624, 0.29935, -0.37679, -0.67751), 60.0),
    "robot0_agentview_right": ("mobilebase0_support", (-0.5, -0.35, 1.05), (0.67751, 0.37679, -0.29935, -0.55624), 60.0),
    "robot0_frontview": ("mobilebase0_support", (-0.5, 0.0, 0.95), (0.60889, 0.38147, -0.36739, -0.59055), 60.0),
    "robot0_eye_in_hand": ("robot0_right_hand", (0.05, 0.0, 0.0), (0.0, 0.70711, 0.70711, 0.0), 75.0),
}
EEF_SITE = "gripper0_right_grip_site"   # robosuite's eef point (robot0_eef_pos); the world gets an alias "ee_site" there


def wants_pandaomron() -> bool:
    return os.environ.get("RUA_RSI_SIM_ROBOT", "").lower() == ROBOT_ENV


def _state_t0(world: Path) -> dict[str, Any]:
    for f in (world.parent / "frames" / "state_t0.json", world.parent.parent / "frames" / "state_t0.json"):
        if f.exists():
            return json.loads(f.read_text())
    raise FileNotFoundError("frames/state_t0.json (the robot's start state) not found next to the world")


# ---------------------------------------------------------------------------------------------- the agent's world
def inline_defaults(root: ET.Element) -> None:
    """Resolve MuJoCo default classes in place (top-level class "main", nested classes inheriting, ``class`` on an
    element, ``childclass`` on bodies and frames) and remove <default>: explicit attributes win, as in MuJoCo."""
    classes: dict[str, dict[str, dict[str, str]]] = {}

    def build(d: ET.Element, parent: dict[str, dict[str, str]]) -> None:
        attrs = {tag: dict(a) for tag, a in parent.items()}
        for ch in d:
            if ch.tag != "default":
                attrs.setdefault(ch.tag, {}).update(ch.attrib)
        classes[d.get("class", "main")] = attrs
        for ch in d:
            if ch.tag == "default":
                build(ch, attrs)

    for d in root.findall("default"):
        build(d, {})
        root.remove(d)

    def apply(el: ET.Element, cls: str | None) -> None:
        name = el.attrib.pop("class", None) or cls or "main"
        for k, v in classes.get(name, {}).get(el.tag, {}).items():
            el.attrib.setdefault(k, v)

    def walk(el: ET.Element, child_cls: str | None) -> None:
        for ch in el:
            if ch.tag in ("body", "frame"):
                walk(ch, ch.attrib.pop("childclass", None) or child_cls)
            else:
                apply(ch, child_cls)
                walk(ch, child_cls)

    wb = root.find("worldbody")
    if wb is not None:
        walk(wb, None)
    for sec in ("asset", "actuator", "tendon", "equality", "contact", "sensor"):
        for s_ in root.findall(sec):
            for el in s_:
                apply(el, None)


def arena_xml(world: str | Path) -> Path:
    """The agent's world without its robot, with absolute asset paths and its default classes written out.
    Written next to the world as ``world_pandaomron_arena.xml``."""
    world = Path(world).resolve()
    root = ET.parse(world).getroot()
    comp = root.find("compiler")
    base = world.parent
    dirs = {"mesh": None, "texture": None}
    if comp is not None:
        adir = comp.get("assetdir")
        dirs["mesh"] = comp.get("meshdir") or adir
        dirs["texture"] = comp.get("texturedir") or adir
    for asset in root.iter("asset"):
        for el in asset:
            f = el.get("file")
            if f and not os.path.isabs(f):
                sub = dirs["texture"] if el.tag in ("texture",) else dirs["mesh"] if el.tag in ("mesh", "hfield", "skin") else None
                el.set("file", str((base / sub / f) if sub else (base / f)))
    wb = root.find("worldbody")
    if wb is None:
        raise ValueError("world.xml has no <worldbody>")
    # 1. the agent's robot: its bodies (with everything in them) and whatever refers to them
    gone: set[str] = set()

    def strip(parent: ET.Element) -> None:
        for ch in list(parent):
            if ch.tag == "body" and ch.get("name") in AGENT_ROBOT:
                for el in ch.iter():
                    if el.get("name"):
                        gone.add(el.get("name"))
                parent.remove(ch)
            else:
                strip(ch)

    strip(wb)
    refs = ("body", "body1", "body2", "joint", "joint1", "joint2", "site", "geom", "geom1", "geom2", "tendon", "objname",
            "actuator", "camera", "target", "refsite", "cranksite", "slidersite", "jointinparent")
    for _ in range(3):   # tendons that lose a joint, then actuators / sensors on those tendons
        for sec in ("equality", "actuator", "sensor", "tendon", "contact"):
            for s in root.findall(sec):
                for el in list(s):
                    hit = any(el.get(r) in gone for r in refs) or any(c.get("joint") in gone or c.get("site") in gone
                                                                     for c in el.iter() if c is not el)
                    if hit:
                        for c in el.iter():
                            if c.get("name"):
                                gone.add(c.get("name"))
                        s.remove(el)
    for tag in ("keyframe", "option", "size", "visual", "statistic"):
        for el in root.findall(tag):
            root.remove(el)
    # 2. the agent's default classes, written out on every element (robosuite only reads flat, one-level classes)
    inline_defaults(root)
    out = world.parent / "world_pandaomron_arena.xml"
    ET.ElementTree(root).write(out)
    # 3. every body's mass and inertia as the agent's own world compiles them, written out: robosuite's base world
    # counts only geom group 0 towards inertia (inertiagrouprange 0 0), which would leave the world's bodies massless
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(out))
    bodies = list(wb.iter("body"))   # document order = MuJoCo's body ids 1..n
    for i, b in enumerate(bodies, start=1):
        if m.body_mass[i] <= 0:
            continue
        for old in b.findall("inertial"):
            b.remove(old)
        b.insert(0, ET.Element("inertial", pos=" ".join(f"{x:.9g}" for x in m.body_ipos[i]),
                               quat=" ".join(f"{x:.9g}" for x in m.body_iquat[i]), mass=f"{m.body_mass[i]:.9g}",
                               diaginertia=" ".join(f"{max(x, 1e-9):.9g}" for x in m.body_inertia[i])))
    ET.ElementTree(root).write(out)
    return out


# ---------------------------------------------------------------------------------------------- the robosuite env
def _make_env(world: Path, st0: dict[str, Any]) -> Any:
    """A robosuite env: the agent's world as the arena, RoboCasa's PandaOmron as the robot (built lazily: robosuite)."""
    from robosuite.controllers import load_composite_controller_config
    from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
    from robosuite.models.arenas import Arena
    from robosuite.models.tasks import ManipulationTask
    from robosuite.utils.mjcf_utils import array_to_string, find_elements

    arena_path = arena_xml(world)
    root_yaw = float(st0.get("base_yaw", 0.0))   # RoboCasa does not turn the base at spawn (robot_spawn_deviation_rot 0)
    arm_q0 = st0.get("arm_joints")

    class WorldArena(Arena):
        def __init__(self) -> None:
            super().__init__(str(arena_path))

    class PracticeKitchen(ManipulationEnv):
        def __init__(self) -> None:
            cfg = load_composite_controller_config(controller=None, robot="PandaOmron")
            cfg.setdefault("composite_controller_specific_configs", {})["body_part_ordering"] = \
                ["right", "right_gripper", "base", "torso"]
            cfg["body_parts"]["base"]["type"] = "JOINT_VELOCITY_LEGACY"
            super().__init__(robots="PandaOmron", controller_configs=cfg, initialization_noise={"magnitude": 0.0, "type": "gaussian"},
                             use_camera_obs=False, has_renderer=False, has_offscreen_renderer=False,
                             control_freq=20, lite_physics=True, horizon=100_000, ignore_done=True, hard_reset=True,
                             camera_names=[], renderer="mujoco")

        def _load_model(self) -> None:
            super()._load_model()
            rob = self.robots[0]
            if arm_q0 is not None:
                rob.init_qpos = tuple(float(q) for q in arm_q0)
            else:   # older first frames: RoboCasa's fixed start pose, without its noise
                rob.init_qpos = (-0.01612974, -1.03446714, -0.02397936, -2.27550888, 0.03932365, 1.51639493, 0.69615947)
            rob.init_torso_qpos = np.array([0.0])
            rm = rob.robot_model
            rm._elements["root_body"].set("pos", array_to_string(ROOT_POS))
            rm.set_base_ori(np.array([0.0, 0.0, root_yaw]))
            self.mujoco_arena = WorldArena()
            self.model = ManipulationTask(mujoco_arena=self.mujoco_arena, mujoco_robots=[rm], mujoco_objects=[],
                                          enable_multiccd=True, enable_sleeping_islands=False)

        def edit_model_xml(self, xml_str: str) -> str:
            xml_str = super().edit_model_xml(xml_str)
            root = ET.fromstring(xml_str)
            wb = root.find("worldbody")
            for name, (parent, pos, quat, fovy) in ROBOT_CAMERAS.items():
                body = find_elements(root=wb, tags="body", attribs={"name": parent}, return_first=True)
                if body is None:
                    continue
                cam = find_elements(root=body, tags="camera", attribs={"name": name}, return_first=True)
                if cam is None:
                    cam = ET.SubElement(body, "camera", name=name, mode="fixed")
                cam.set("pos", array_to_string(pos))
                cam.set("quat", array_to_string(quat))
                cam.set("fovy", str(fovy))
            grip = find_elements(root=wb, tags="site", attribs={"name": EEF_SITE}, return_first=True)
            if grip is not None:   # "ee_site": the name the world templates (and success checks) use for the eef point
                for body in wb.iter("body"):
                    if grip in list(body):
                        ET.SubElement(body, "site", name="ee_site", pos=grip.get("pos", "0 0 0"), size="0.002",
                                      rgba="0 0 0 0", group="5")
                        break
            return ET.tostring(root).decode("utf8")

        def _reset_internal(self) -> None:
            super()._reset_internal()
            self._place_base()
            # RoboCasa's settle after placing the robot: 10 control steps of physics with an empty action
            action = np.zeros(self.action_spec[0].shape)
            policy_step = True
            for _ in range(10 * int(self.control_timestep / self.model_timestep)):
                self.sim.step1()
                self._pre_action(action, policy_step)
                self.sim.step2()
                policy_step = False

        def _place_base(self) -> None:
            """Drive the mobile joints so the base centre is at the first frame's base_pos (EnvUtils.set_robot_to_position)."""
            m, d = self.sim.model, self.sim.data
            fwd, side = (m.get_joint_qpos_addr(f"mobilebase0_joint_mobile_{j}") for j in ("forward", "side"))
            d.qpos[fwd] = d.qpos[side] = 0.0
            self.sim.forward()
            centre = self.sim.data.site_xpos[m.site_name2id("mobilebase0_center")].copy()
            goal = np.asarray(st0["base_pos"], dtype=float)
            c, s = np.cos(root_yaw), np.sin(root_yaw)
            dx, dy = goal[0] - centre[0], goal[1] - centre[1]
            d.qpos[fwd] = c * dx + s * dy      # the mobile joints move along the root's x and y
            d.qpos[side] = -s * dx + c * dy
            self.sim.forward()

        def reward(self, action: Any = None) -> float:
            return 0.0

        def _check_success(self) -> bool:
            return False

    return PracticeKitchen()


class OmronSimRobot(RoboCasaReality):
    """RoboCasa's robot API (the real class) on the PandaOmron of the agent's world, plus what ``practice`` reads."""

    ROBOT_PREFIXES = ROBOT_PREFIXES

    def __init__(self, xml_path: str | Path, img_hw: int = 512, max_steps: int = 10_000, render: bool = True,
                 img_w: int | None = None) -> None:
        import mujoco

        self.mj = mujoco
        self.xml_path = Path(xml_path).resolve()
        st0 = _state_t0(self.xml_path)
        self.img_h, self.img_w = int(img_hw), int(img_w or img_hw)
        self.img_hw = self.img_h
        self.env = _make_env(self.xml_path, st0)
        self._obs = self.env.reset()
        self.model, self.data = self.env.sim.model._model, self.env.sim.data._data
        self.instruction_text = os.environ.get("RUA_RSI_INSTRUCTION", "")
        self.move_targets: list[list[float]] = []
        self.move_calls: list[dict[str, Any]] = []
        self._renderer = None
        if render:
            os.environ.setdefault("MUJOCO_GL", "egl")
            g = self.model.vis.global_
            g.offwidth, g.offheight = max(g.offwidth, self.img_w), max(g.offheight, self.img_h)
            try:
                self._renderer = mujoco.Renderer(self.model, self.img_h, self.img_w)
            except Exception as exc:  # noqa: BLE001
                print(f"[OmronSimRobot] rendering disabled: {exc}")
        # robosuite draws the robot's collision geoms (group 0) green and hides them in its renders: hide them here too
        m = self.model
        self._robot_geoms = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(ROBOT_PREFIXES)]
        self._robot_collision = [g for g in self._robot_geoms if m.geom_group[g] == 0]
        m.geom_rgba[self._robot_collision, 3] = 0.0
        self._robot_mats = sorted({int(m.geom_matid[g]) for g in self._robot_geoms if m.geom_matid[g] >= 0})
        self._init_robot(max_steps=int(max_steps), settle_steps=10, record_every=2)
        self.profile = {"robot": "PandaOmron (robosuite model and controller, RoboCasa settings)",
                        "arm_start": "first frame" if st0.get("arm_joints") is not None else "RoboCasa default (no noise)"}

    # ------------------------------------------------------------------ images: rendered on demand (the real env
    # renders every step; practice only when asked, and every other step for the video at low cost)
    def _record(self) -> None:
        if self._renderer is not None:
            self.frames.append(self._render("agentview")[0])

    def _render(self, cam: str, collision: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """As the other practice robots; with photo textures (lights off, the photos carry the light) the robot's own
        materials glow a little so it is not drawn black."""
        from .twin_robot import TwinSimRobot

        m = self.model
        photo = not collision and self._has_photo()
        if photo:
            saved = m.mat_emission[self._robot_mats].copy()
            m.mat_emission[self._robot_mats] = np.maximum(saved, 0.6)
        if collision:   # the collision view shows what the physics uses: the robot's collision geoms too
            m.geom_rgba[self._robot_collision, 3] = 1.0
        try:
            return TwinSimRobot._render(self, CAMERAS.get(cam, cam), collision)
        finally:
            if photo:
                m.mat_emission[self._robot_mats] = saved
            if collision:
                m.geom_rgba[self._robot_collision, 3] = 0.0

    def _has_photo(self) -> bool:
        from .twin_robot import TwinSimRobot

        return TwinSimRobot._has_photo(self)

    def _calib(self, mj_name: str) -> dict[str, Any]:
        from ..perception import make_calib

        cam = CAMERAS.get(mj_name, mj_name)
        c = self.model.camera(cam)
        return make_calib(self.img_w, self.img_h, float(c.fovy[0]), self.data.cam(cam).xpos, self.data.cam(cam).xmat.reshape(3, 3))

    def observe(self) -> dict[str, Any]:
        if self._renderer is None:
            raise RuntimeError("rendering is unavailable in this process (--no-render or no GL); use body_pos() instead")
        out: dict[str, Any] = {"state": self.state(), "cameras": {}}
        for alias, mj in CAMERAS.items():
            rgb, depth = self._render(mj)
            out["cameras"][alias] = {"rgb": rgb, "depth": depth, "calib": self._calib(mj)}
        return out

    # ------------------------------------------------------------------ the API calls practice records
    def move_to(self, xyz: Sequence[float], yaw: float | None = None, max_steps: int = 120, tol: float = 0.006) -> dict[str, Any]:
        self.move_targets.append([float(x) for x in xyz])
        d = float(np.linalg.norm(np.asarray(xyz, dtype=float) - np.asarray(self._obs["robot0_eef_pos"], dtype=float)))
        self.move_calls.append({"goal": [round(float(x), 3) for x in xyz], "max_steps": int(max_steps), "distance_m": round(d, 3)})
        return super().move_to(xyz, yaw=yaw, max_steps=max_steps, tol=tol)

    def _step(self, action: np.ndarray) -> None:
        super()._step(action)
        self._control_step()

    def _control_step(self) -> None:
        """After every control step (practice's step recorder hooks in here)."""
        if self._move_during is not None and not self._move_during.get("step"):
            self._maybe_move_during()

    # ------------------------------------------------------------------ a scene change while the policy acts
    _move_during: dict[str, Any] | None = None

    def set_move_during(self, body: str, shift_xy: Sequence[float], trigger_m: float) -> None:
        from .sim_robot import SimRobot

        SimRobot.set_move_during(self, body, shift_xy, trigger_m)

    def _maybe_move_during(self) -> None:
        ev = self._move_during
        xy = self.data.body(ev["body"]).xpos[:2]
        if float(np.linalg.norm(xy - np.asarray(self._obs["robot0_eef_pos"][:2]))) > ev["trigger_m"]:
            return
        adr, vadr = self.model.jnt_qposadr[ev["joint"]], self.model.jnt_dofadr[ev["joint"]]
        self.data.qpos[adr:adr + 2] += ev["shift_xy"]
        self.data.qvel[vadr:vadr + 6] = 0.0
        self.mj.mj_forward(self.model, self.data)
        ev["step"] = self.steps

    # ------------------------------------------------------------------ what practice and success checks read
    def instruction(self) -> str:
        return self.instruction_text

    def is_mobile(self) -> bool:
        return True

    def eef_pos(self) -> np.ndarray:
        return np.asarray(self._obs["robot0_eef_pos"], dtype=float).copy()

    def _is_robot(self, name: str) -> bool:
        return name in ("world", "table") or name.startswith(ROBOT_PREFIXES)

    def object_bodies(self) -> list[str]:
        from .twin_robot import TwinSimRobot

        return TwinSimRobot.object_bodies(self)

    def perturb(self, seed: int, lo: float = 0.01, hi: float = 0.02) -> dict[str, list[float]]:
        """Shift every free body of the world by lo..hi m in a random direction, then let it settle (5 control steps
        with the arm holding, not counted against the budget)."""
        rng = np.random.default_rng(seed)
        shifts = {}
        for j in range(self.model.njnt):
            if self.model.jnt_type[j] != self.mj.mjtJoint.mjJNT_FREE:
                continue
            body = self.model.body(self.model.jnt_bodyid[j]).name
            if self._is_robot(body):
                continue
            ang, r = rng.uniform(0, 2 * np.pi), rng.uniform(lo, hi)
            adr = self.model.jnt_qposadr[j]
            self.data.qpos[adr:adr + 2] += [r * np.cos(ang), r * np.sin(ang)]
            shifts[body] = [round(r * np.cos(ang), 4), round(r * np.sin(ang), 4)]
        self.mj.mj_forward(self.model, self.data)
        for _ in range(5):
            self._obs, _, _, _ = self.env.step(self._action(self._hold_arm()))
        return shifts

    def body_names(self) -> list[str]:
        return [self.model.body(i).name for i in range(self.model.nbody)]

    def body_pos(self, name: str) -> np.ndarray:
        return self.data.body(name).xpos.copy()

    def robot_contacts(self) -> list[dict[str, Any]]:
        """Contacts between the robot and the world (penetrating ones first): a world that overlaps the robot's base
        or arm at the start pushes the real robot around."""
        m, d = self.model, self.data
        out = []
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name
            r1, r2 = b1.startswith(ROBOT_PREFIXES), b2.startswith(ROBOT_PREFIXES)
            if r1 != r2:
                rb, wb = (b1, b2) if r1 else (b2, b1)
                out.append({"robot_body": rb, "world_body": wb, "depth_m": round(float(-c.dist), 4)})
        return sorted(out, key=lambda r: -r["depth_m"])

