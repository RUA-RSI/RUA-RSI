"""The agent's own world: a MuJoCo scene it writes, with the same robot API as reality.

The robot is a floating parallel gripper driven by a mocap body (no arm), which is enough to
rehearse pick/place/push motions. Required names in the MJCF (the template already has them):
  body ``ee_target`` (mocap), body ``gripper`` (welded to it), site ``ee_site`` (between the
  fingertips, matches the real ``eef_pos``), joints/actuators ``finger_left``/``finger_right``,
  camera ``agentview`` (placed from the real calibration) and optionally camera ``wrist``.

Inside its own world the agent may read anything (``body_pos``, ``body_names``) to write checks.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..perception import make_calib, pixel_to_world_from_maps, world_to_pixel
from .. import settings

CONTROL_DT = 0.05     # 20 Hz like LIBERO
MAX_SPEED = 0.25      # m/s for the mocap target (≈ OSC tracking speed)
FINGER_OPEN = 0.04

# The real Panda hand, measured in LIBERO (robosuite 1.4) relative to eef_pos with the gripper pointing down
# (scripts/measure_gripper.py): the finger contact surface (rubber pad plus the flush fingertip below it) spans
# z = -0.0095 .. +0.012 m and is 1.8 cm wide; the hand's underside is 0.030 m above eef_pos and 0.20 m wide;
# fingers close under a 20 N limit (kp 1000, damping 100, armature 1) and the command is ramped by 0.005 m per finger
# per control step, so a full close takes ~8 steps. The measured values are applied to any world at load time (geoms are
# matched by the required finger joint names, so agent edits do not matter); RUA_RSI_SIM_GRIPPER=template keeps the
# world's own gripper (an older template: 5.6 cm tall pads, a hand 5.6 cm up, 40 N fingers).
PANDA_GRIPPER = {
    "pad_half": (0.009, 0.004, 0.01075), "pad_z": 0.00125, "pad_friction": (2.0, 0.05, 0.0001), "pad_solref": (0.01, 0.5),
    "hand_half": (0.0185, 0.100, 0.0465), "hand_z": 0.0765,
    "kp": 1000.0, "force": 20.0, "damping": 100.0, "armature": 1.0, "frictionloss": 1.0, "ramp": 0.005,
}
REAL_OBJECT_MASS_CAP = 0.08  # kg; LIBERO's objects weigh 5-140 g, agents often give 0.2-0.5 kg (RUA_RSI_SIM_MASS=real)

# step_raw as RoboCasa's OSC_POSE controller answers it (measured on the real PandaOmron, 11-13, constant actions on
# each axis at 0.1-1.0 in both signs): a constant action moves the hand at a steady rate per control step, linear in the
# action for translation, saturating for rotation; the rate builds up over a few steps (the kernels: fraction of the
# steady rate reached k steps after the action changed), and the hand coasts on after the action stops (the same kernel
# applied to the change back to zero). Translation and rotation are in the base frame; rotation axes roll, pitch, yaw.
# LIBERO's controller was not measured: in worlds of LIBERO scenes these gains are an approximation.
RAW_POS_GAIN = (0.01286, 0.01296, 0.01231)   # m per step per unit action, base x / y / z
RAW_POS_KERNEL = (0.424, 0.793, 0.884, 0.924, 0.947, 0.964, 0.975, 0.984, 0.991, 0.996)
RAW_ROT_GAIN = (  # rad per step per unit action at |action| = 0.1, 0.25, 0.5, 1.0 (roll, pitch, yaw)
    (0.1264, 0.1199, 0.1106, 0.0964), (0.1152, 0.1099, 0.1012, 0.0725), (0.1219, 0.1131, 0.1014, 0.0666))
RAW_ROT_KERNEL = (0.458, 0.835, 0.912, 0.945, 0.965, 0.978, 0.988, 0.995)
RAW_ROT_LEVELS = (0.1, 0.25, 0.5, 1.0)
# the real eef frame with the hand pointing down is the hand's frame turned 180 degrees about x (x forward, z down)
EEF_FROM_HAND = np.diag([1.0, -1.0, -1.0])


def _quat_mul(q1: Sequence[float], q2: Sequence[float]) -> list[float]:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def _rotvec_quat(v: np.ndarray) -> list[float]:
    """MuJoCo quaternion (w, x, y, z) of a rotation vector."""
    a = float(np.linalg.norm(v))
    if a < 1e-12:
        return [1.0, 0.0, 0.0, 0.0]
    s = math.sin(a / 2) / a
    return [math.cos(a / 2), float(v[0] * s), float(v[1] * s), float(v[2] * s)]


def _quat_mat(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def _mat_quat_xyzw(m: np.ndarray) -> list[float]:
    import mujoco

    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.ascontiguousarray(m, dtype=float).reshape(9))
    return [float(q[1]), float(q[2]), float(q[3]), float(q[0])]


class SimBudgetExceeded(RuntimeError):
    pass


def apply_panda_gripper(model: Any, p: dict[str, Any] = PANDA_GRIPPER) -> list[str]:
    """Give the world's gripper the real Panda finger/hand geometry and dynamics (edits the compiled model in place)."""
    import mujoco

    notes = []
    site = model.site("ee_site")
    gbody = int(site.bodyid[0])
    site_pos = np.asarray(site.pos, dtype=float)
    half = np.asarray(p["pad_half"])
    for jname in ("finger_left", "finger_right"):
        j = model.joint(jname)
        bid = int(j.bodyid[0])
        sgn = 1.0 if float(np.asarray(j.axis)[1]) >= 0 else -1.0
        body_pos = np.asarray(model.body_pos[bid], dtype=float) if int(model.body_parentid[bid]) == gbody else np.zeros(3)
        geoms = [g for g in range(model.ngeom) if int(model.geom_bodyid[g]) == bid]
        boxes = [g for g in geoms if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
        named = [g for g in boxes if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "") == f"{jname}_pad"]
        pad = (named or boxes or [None])[0]
        if pad is None:
            notes.append(f"{jname}: no box geom, left as is")
            continue
        for g in geoms:
            if g != pad:
                model.geom_contype[g] = 0
                model.geom_conaffinity[g] = 0
        model.geom_size[pad] = half
        model.geom_pos[pad] = site_pos + np.array([0.0, sgn * half[1], p["pad_z"]]) - body_pos
        model.geom_quat[pad] = [1, 0, 0, 0]
        model.geom_friction[pad] = p["pad_friction"]
        model.geom_solref[pad] = p["pad_solref"]
        model.geom_rbound[pad] = float(np.linalg.norm(half))
        model.geom_aabb[pad] = [0, 0, 0, *half]
        dof = int(j.dofadr[0])
        model.dof_damping[dof] = p["damping"]
        model.dof_armature[dof] = p["armature"]
        model.dof_frictionloss[dof] = p["frictionloss"]
        a = model.actuator(jname)
        a.gainprm[0] = p["kp"]
        a.biasprm[1] = -p["kp"]
        a.biasprm[2] = 0.0
        model.actuator_forcelimited[a.id] = 1
        model.actuator_forcerange[a.id] = [-p["force"], p["force"]]
    try:
        palm = model.geom("palm").id
    except KeyError:
        palm = None
    if palm is not None and model.geom_type[palm] == mujoco.mjtGeom.mjGEOM_BOX and int(model.geom_bodyid[palm]) == gbody:
        hh = np.asarray(p["hand_half"])
        model.geom_size[palm] = hh
        model.geom_pos[palm] = site_pos + np.array([0.0, 0.0, p["hand_z"]])
        model.geom_quat[palm] = [1, 0, 0, 0]
        model.geom_rbound[palm] = float(np.linalg.norm(hh))
        model.geom_aabb[palm] = [0, 0, 0, *hh]
    else:
        notes.append("no box geom named palm on the gripper body; hand left as is")
    return notes


def cap_object_masses(model: Any, data: Any, cap: float = REAL_OBJECT_MASS_CAP) -> dict[str, float]:
    """Scale each free object's mass (and inertia) down so it weighs at most ``cap`` kg."""
    import mujoco

    scaled = {}
    for j in range(model.njnt):
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        root = int(model.jnt_bodyid[j])
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, root) or ""
        if name == "gripper":
            continue
        sub = [b for b in range(model.nbody) if _in_subtree(model, b, root)]
        total = float(sum(model.body_mass[b] for b in sub))
        if total > cap:
            s = cap / total
            for b in sub:
                model.body_mass[b] *= s
                model.body_inertia[b] *= s
            scaled[name] = round(total, 3)
    if scaled:
        mujoco.mj_setConst(model, data)
    return scaled


def _in_subtree(model: Any, b: int, root: int) -> bool:
    while b > 0:
        if b == root:
            return True
        b = int(model.body_parentid[b])
    return False


class SimRobot:
    def __new__(cls, xml_path: str | Path = "world.xml", img_hw: int = 256, max_steps: int = 10_000, render: bool = True) -> Any:
        from .pandaomron import OmronSimRobot, wants_pandaomron

        if cls is SimRobot and wants_pandaomron():   # RoboCasa practice: the world's robot is RoboCasa's PandaOmron
            return OmronSimRobot(xml_path, img_hw=max(int(img_hw), 512), max_steps=max_steps, render=render)
        return super().__new__(cls)

    def __init__(self, xml_path: str | Path, img_hw: int = 256, max_steps: int = 10_000, render: bool = True) -> None:
        import mujoco

        self.mj = mujoco
        self.xml_path = Path(xml_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)
        profile = settings.sim_profile()   # the same defaults with and without the agent's ./py
        self.profile = {"gripper": profile["RUA_RSI_SIM_GRIPPER"], "mass": profile["RUA_RSI_SIM_MASS"],
                        "timing": settings.sim_timing()}
        self._ramp = 0.0
        if self.profile["gripper"] == "panda":
            self.profile["gripper_notes"] = apply_panda_gripper(self.model)
            self._ramp = PANDA_GRIPPER["ramp"]
        if self.profile["mass"] == "real":
            self.profile["masses_capped"] = cap_object_masses(self.model, self.data)
        self._finger_act = [self.model.actuator(n).id for n in ("finger_left", "finger_right")]
        # RUA_RSI_SIM_ARM=compliant: the real arm is force-limited (OSC), so a blocked gripper stops instead of being
        # driven into the table or an object by the stiff mocap weld: the mocap target may lead the hand by at most 2 cm
        # (more than one control step of free motion, 1.6 cm), which bounds the weld force on an obstacle.
        self.profile["arm"] = profile["RUA_RSI_SIM_ARM"]
        self._arm_lead = 0.02 if self.profile["arm"] == "compliant" else None
        self._gripper_body = self.model.body("gripper").id if self._arm_lead is not None else -1
        self.img_hw = img_hw
        self.max_steps = max_steps
        self.steps = 0
        self.move_targets: list[list[float]] = []  # every move_to goal, for the practice report's reach check
        self.move_calls: list[dict[str, Any]] = []  # goal, max_steps and distance of every move_to (bounded-move check)
        self.frames: list[np.ndarray] = []
        self._grip_closed = False
        self._renderer = None
        if render:
            os.environ.setdefault("MUJOCO_GL", "egl")
            try:
                self._renderer = mujoco.Renderer(self.model, img_hw, img_hw)
            except Exception as exc:  # noqa: BLE001
                # Inside a CLI's own sandbox only EGL device 0 may be visible while the inherited
                # MUJOCO_EGL_DEVICE_ID names the batch's GPU (22/30 Codex world runs hit this in round 1).
                if os.environ.get("MUJOCO_GL") == "egl" and os.environ.get("MUJOCO_EGL_DEVICE_ID", "0") != "0":
                    os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"
                    try:
                        self._renderer = mujoco.Renderer(self.model, img_hw, img_hw)
                    except Exception as exc2:  # noqa: BLE001
                        print(f"[SimRobot] rendering disabled: {exc2}")
                else:
                    print(f"[SimRobot] rendering disabled: {exc}")
        self._mocap = self.model.body("ee_target").mocapid[0]
        self._substeps = max(1, int(round(CONTROL_DT / self.model.opt.timestep)))
        mujoco.mj_forward(self.model, self.data)
        self.profile["hand_start"] = self._hand_to_t0()
        self._set_fingers(direct=True)
        # let contacts settle
        for _ in range(10):
            self._physics_step()

    # ---------------------------------------------------------------- internals
    def _set_fingers(self, direct: bool = False) -> None:
        if self._ramp and not direct:
            return  # _physics_step ramps the command like the real gripper controller
        target = 0.0 if self._grip_closed else FINGER_OPEN
        for a in self._finger_act:
            self.data.ctrl[a] = target

    def _physics_step(self) -> None:
        if not self._ramp:
            self.mj.mj_step(self.model, self.data, nstep=self._substeps)
            return
        target = 0.0 if self._grip_closed else FINGER_OPEN
        r = self._ramp / self._substeps
        for _ in range(self._substeps):
            for a in self._finger_act:
                c = float(self.data.ctrl[a])
                self.data.ctrl[a] = c + float(np.clip(target - c, -r, r))
            self.mj.mj_step(self.model, self.data)

    def _control_step(self) -> None:
        if self.steps >= self.max_steps:
            raise SimBudgetExceeded(f"step budget of {self.max_steps} exhausted")
        self._set_fingers()
        if self._raw is not None:
            self._raw_motion()
        if self._arm_lead is not None:
            hand = self.data.xpos[self._gripper_body].copy()
            lead = self.data.mocap_pos[self._mocap] - hand
            n = float(np.linalg.norm(lead))
            if n > self._arm_lead:
                self.data.mocap_pos[self._mocap] = hand + lead / n * self._arm_lead
        self._physics_step()
        self.steps += 1
        if self._move_during is not None and not self._move_during.get("step"):
            self._maybe_move_during()
        if self._renderer is not None and self.steps % 2 == 0:
            self.frames.append(self._render("agentview")[0])

    def _hand_to_t0(self) -> str:
        """RoboCasa worlds: start the hand where and how the real one is in the first frame (frames/state_t0.json:
        ``eef_pos`` and ``eef_quat_xyzw``). The real hand points along the base's heading with a slight tilt, and its
        fingers open along the base's left-right axis; a world whose mocap starts unrotated would have it 90 degrees off."""
        if not self.is_mobile():
            return "as built"
        st = None
        for f in (self.xml_path.parent / "frames" / "state_t0.json", self.xml_path.parent.parent / "frames" / "state_t0.json"):
            if f.exists():
                st = json.loads(f.read_text())
                break
        if not st or "eef_quat_xyzw" not in st or "eef_pos" not in st:
            return "as built (no eef pose in state_t0.json)"
        x, y, z, w = (float(v) for v in st["eef_quat_xyzw"])
        hand = _quat_mat([w, x, y, z]) @ EEF_FROM_HAND
        q = np.zeros(4)
        self.mj.mju_mat2Quat(q, np.ascontiguousarray(hand).reshape(9))
        self.data.mocap_quat[self._mocap] = q
        gid = self.model.body("gripper").id
        free = [j for j in range(self.model.njnt) if int(self.model.jnt_bodyid[j]) == gid and self.model.jnt_type[j] == 0]
        if free:
            adr = int(self.model.jnt_qposadr[free[0]])
            self.data.qpos[adr + 3:adr + 7] = q
        self.mj.mj_forward(self.model, self.data)
        shift = np.asarray(st["eef_pos"], dtype=float) - self.data.site("ee_site").xpos
        self.data.mocap_pos[self._mocap] += shift
        if free:
            self.data.qpos[adr:adr + 3] += shift
        self.mj.mj_forward(self.model, self.data)
        return "first frame's eef pose"

    # ---------------------------------------------------------------- step_raw (RoboCasa's OSC response, see RAW_*)
    _raw: dict[str, Any] | None = None

    def _base_rot(self) -> np.ndarray:
        yaw = self._base_pose()[2] if self.is_mobile() else 0.0
        c, s = math.cos(yaw), math.sin(yaw)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    @staticmethod
    def _rot_rate(a: float, ax: int) -> float:
        m = min(abs(a), 1.0)
        if m == 0.0:
            return 0.0
        return math.copysign(m * float(np.interp(m, RAW_ROT_LEVELS, RAW_ROT_GAIN[ax])), a)

    def _raw_command(self, action6: np.ndarray) -> None:
        """Set the commanded steady rates (base frame); the change starts its build-up kernel."""
        rate = np.r_[np.asarray(RAW_POS_GAIN) * action6[:3], [self._rot_rate(float(action6[3 + i]), i) for i in range(3)]]
        if self._raw is None:
            self._raw = {"rate": np.zeros(6), "settled": np.zeros(6), "changes": []}
        d = rate - self._raw["rate"]
        if np.any(np.abs(d) > 1e-12):
            self._raw["changes"].append([d, 0])
        self._raw["rate"] = rate

    def _raw_motion(self) -> None:
        """One control step of the hand's motion under step_raw (and its coasting afterwards): moves the mocap target."""
        r = self._raw
        v = r["settled"].copy()
        keep = []
        for ch in r["changes"]:
            d, age = ch
            kp = RAW_POS_KERNEL[age] if age < len(RAW_POS_KERNEL) else 1.0
            kr = RAW_ROT_KERNEL[age] if age < len(RAW_ROT_KERNEL) else 1.0
            v[:3] += d[:3] * kp
            v[3:] += d[3:] * kr
            ch[1] += 1
            if ch[1] >= max(len(RAW_POS_KERNEL), len(RAW_ROT_KERNEL)):
                r["settled"] += d
            else:
                keep.append(ch)
        r["changes"] = keep
        if not keep and not np.any(np.abs(r["settled"]) > 1e-12):
            self._raw = None   # at rest: other calls drive the hand again
            return
        rb = self._base_rot()
        self.data.mocap_pos[self._mocap] += rb @ v[:3]
        q = _quat_mul(_rotvec_quat(rb @ v[3:]), self.data.mocap_quat[self._mocap])
        self.data.mocap_quat[self._mocap] = np.asarray(q) / np.linalg.norm(q)

    def step_raw(self, action: Sequence[float]) -> dict[str, Any]:
        """One low-level arm step: [dx, dy, dz, droll, dpitch, dyaw, gripper] in [-1, 1], in the base frame, as on the
        real robot (RoboCasa's OSC: about 1.3 cm and up to 0.1 rad per step at 1.0, building up over a few steps and
        coasting on for a few steps after the action stops). gripper > 0 closes."""
        a = np.clip(np.asarray(action, dtype=float).reshape(-1)[:7], -1.0, 1.0)
        self._grip_closed = bool(a[6] > 0)
        self._raw_command(a[:6])
        self._control_step()
        return self.state()

    def _settle_raw(self) -> None:
        """A move call takes over from step_raw: the hand stops where it is (the real controller resets its goal)."""
        self._raw = None

    # ---------------------------------------------------------------- a scene change while the policy acts
    _move_during: dict[str, Any] | None = None

    def set_move_during(self, body: str, shift_xy: Sequence[float], trigger_m: float) -> None:
        """Practice option: the first time the gripper comes within ``trigger_m`` of ``body`` (horizontally), the body
        is moved by ``shift_xy`` (metres, on its free joint), as if someone moved it while the robot acts."""
        j = next((j for j in range(self.model.njnt) if self.model.jnt_type[j] == self.mj.mjtJoint.mjJNT_FREE
                  and self.model.body(self.model.jnt_bodyid[j]).name == body), None)
        if j is None:
            raise ValueError(f"{body!r} has no free joint")
        self._move_during = {"body": body, "joint": int(j), "shift_xy": [float(x) for x in shift_xy], "trigger_m": float(trigger_m)}

    def _maybe_move_during(self) -> None:
        ev = self._move_during
        eef = self.data.site("ee_site").xpos
        if float(np.linalg.norm(self.data.body(ev["body"]).xpos[:2] - eef[:2])) > ev["trigger_m"]:
            return
        adr, vadr = self.model.jnt_qposadr[ev["joint"]], self.model.jnt_dofadr[ev["joint"]]
        self.data.qpos[adr:adr + 2] += ev["shift_xy"]
        self.data.qvel[vadr:vadr + 6] = 0.0
        self.mj.mj_forward(self.model, self.data)
        ev["step"] = self.steps

    def _render(self, cam: str, collision: bool = False) -> tuple[np.ndarray, np.ndarray]:
        # geom group 4 holds visual backdrops (rua_rsi.world.appearance): drawn in colour, left out of depth.
        # collision=True draws what the physics uses instead: the primitives appearance hid (group 3), not its photo
        # meshes (group 1) or backdrop.
        import mujoco

        r = self._renderer
        rgb_opt, depth_opt = mujoco.MjvOption(), mujoco.MjvOption()
        rgb_opt.geomgroup[4] = 1
        depth_opt.geomgroup[4] = 0
        if collision:
            for opt in (rgb_opt, depth_opt):
                opt.geomgroup[1], opt.geomgroup[3], opt.geomgroup[4] = 0, 1, 0
        photo = not collision and self._has_photo()
        if photo:  # photo textures carry the real lighting already: scene lights would wash them out
            m = self.model
            saved = (m.light_active.copy(), m.vis.headlight.active, m.vis.headlight.ambient.copy(), m.vis.headlight.diffuse.copy())
            m.light_active[:] = 0
            m.vis.headlight.active = 1
            m.vis.headlight.ambient[:] = 0.05
            m.vis.headlight.diffuse[:] = 0.1
        r.update_scene(self.data, camera=cam, scene_option=rgb_opt)
        rgb = r.render().copy()
        if photo:
            m.light_active[:], m.vis.headlight.active = saved[0], saved[1]
            m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:] = saved[2], saved[3]
        r.enable_depth_rendering()
        r.update_scene(self.data, camera=cam, scene_option=depth_opt)
        depth = r.render().copy().astype(np.float32)
        r.disable_depth_rendering()
        return rgb, depth

    def _has_photo(self) -> bool:
        if not hasattr(self, "_photo"):
            self._photo = any((self.model.material(i).name or "").startswith("photo_") for i in range(self.model.nmat))
        return self._photo

    def _calib(self, cam: str) -> dict[str, Any]:
        c = self.model.camera(cam)
        return make_calib(self.img_hw, self.img_hw, float(c.fovy[0]), self.data.cam(cam).xpos, self.data.cam(cam).xmat.reshape(3, 3))

    # ---------------------------------------------------------------- robot API (same as reality)
    def state(self) -> dict[str, Any]:
        q = [self.data.joint("finger_left").qpos[0], self.data.joint("finger_right").qpos[0]]
        hand = self.data.xmat[self.model.body("gripper").id].reshape(3, 3)
        return {
            "eef_pos": [float(x) for x in self.data.site("ee_site").xpos],
            "eef_quat_xyzw": _mat_quat_xyzw(hand @ EEF_FROM_HAND),
            "gripper_opening_m": float(abs(q[0]) + abs(q[1])),
            "gripper_command": "closed" if self._grip_closed else "open",
            "steps_used": self.steps,
            "steps_left": self.max_steps - self.steps,
        } | ({"base_pos": [self._base[0], self._base[1], 0.0], "base_yaw": self._base[2]} if self.is_mobile() else {})

    def observe(self) -> dict[str, Any]:
        if self._renderer is None:
            raise RuntimeError("rendering is unavailable in this process (no GL); use body_pos() instead")
        cams = {}
        for alias in ("agentview", "wrist"):
            try:
                self.model.camera(alias)
            except KeyError:
                continue
            rgb, depth = self._render(alias)
            cams[alias] = {"rgb": rgb, "depth": depth, "calib": self._calib(alias)}
        return {"state": self.state(), "cameras": cams}

    def move_to(self, xyz: Sequence[float], yaw: float | None = None, max_steps: int = 120, tol: float = 0.006) -> dict[str, Any]:
        self._settle_raw()
        target = np.asarray(xyz, dtype=float)
        self.move_targets.append([float(x) for x in target])
        self.move_calls.append({"goal": [round(float(x), 3) for x in target], "max_steps": int(max_steps),
                                "distance_m": round(float(np.linalg.norm(target - self.data.site("ee_site").xpos)), 3)})
        site_offset = self.data.site("ee_site").xpos - self.data.mocap_pos[self._mocap]
        mocap_goal = target - site_offset
        if yaw is not None:   # turn about world z to that heading; a tilt (roll / pitch from step_raw) is kept, as on the real arm
            m = _quat_mat(self.data.mocap_quat[self._mocap])
            dyaw = float(yaw) - math.atan2(m[1, 0], m[0, 0])
            q = _quat_mul([math.cos(dyaw / 2), 0.0, 0.0, math.sin(dyaw / 2)], self.data.mocap_quat[self._mocap])
            self.data.mocap_quat[self._mocap] = np.asarray(q) / np.linalg.norm(q)
        if self.profile["timing"] == "real":
            return self._move_to_real_timing(target, mocap_goal, int(max_steps), tol)
        reached = False
        for _ in range(int(max_steps)):
            delta = mocap_goal - self.data.mocap_pos[self._mocap]
            step = MAX_SPEED * CONTROL_DT
            n = np.linalg.norm(delta)
            self.data.mocap_pos[self._mocap] += delta if n <= step else delta / n * step
            self._control_step()
            if np.linalg.norm(self.data.site("ee_site").xpos - target) < tol:
                reached = True
                break
        return self._move_result(reached)

    def _move_result(self, reached: bool) -> dict[str, Any]:
        out = {"reached": reached, "eef_pos": self.state()["eef_pos"], "steps_used": self.steps}
        if self.is_mobile():
            out["blocked"] = False if reached else bool(getattr(self, "_last_stall", False))
        return out

    def _move_to_real_timing(self, target: np.ndarray, mocap_goal: np.ndarray, max_steps: int, tol: float) -> dict[str, Any]:
        """Step cost calibrated on reality (round 2 call traces, 2,562 move_to calls): the real controller needs about
        4 + 64 * distance(m) steps and never fewer than 6, because it settles into the 6 mm tolerance slowly; when the
        target cannot be reached (contact, a blocked descent) it keeps trying until max_steps."""
        d = float(np.linalg.norm(target - self.data.site("ee_site").xpos))
        n_total = max(6, int(round(4 + 64 * d)))
        n_move = max(1, n_total - 4)
        start = self.data.mocap_pos[self._mocap].copy()
        reached = False
        hist: list[np.ndarray] = []
        self._last_stall = False
        for k in range(max_steps):
            frac = min(1.0, (k + 1) / n_move)
            self.data.mocap_pos[self._mocap] = start + frac * (mocap_goal - start)
            self._control_step()
            if k + 1 >= n_total and np.linalg.norm(self.data.site("ee_site").xpos - target) < tol:
                reached = True
                break
            if self.is_mobile():  # the RoboCasa arm stops when blocked (< 2 mm in 10 steps), as on the real robot
                hist.append(self.data.site("ee_site").xpos.copy())
                if k + 1 >= n_total and len(hist) > 10 and np.linalg.norm(hist[-1] - hist[-11]) < 0.002:
                    self._last_stall = True
                    break
        return self._move_result(reached)

    def move_delta(self, dxyz: Sequence[float], **kw: Any) -> dict[str, Any]:
        return self.move_to(np.asarray(self.state()["eef_pos"]) + np.asarray(dxyz, dtype=float), **kw)

    # RoboCasa's wheeled base, re-measured on the real scene (10-19): per control step at command 1.0 the base drives
    # about 3.6 cm and turns about 0.066 rad (less than proportionally at lower commands: 0.7 -> 2.2 cm, 0.5 -> 1.2 cm)
    BASE_STEP_M, BASE_STEP_RAD = 0.036, 0.066

    def move_base_by(self, forward_m: float = 0.0, left_m: float = 0.0, turn_rad: float = 0.0, max_steps: int = 150,
                     tol_m: float = 0.015, tol_rad: float = 0.03) -> dict[str, Any]:
        """Imaginary base: the gripper moves rigidly by exactly the requested distance and turn; the step cost is the real
        controller's (about 3 cm and 0.06 rad per step plus 3 stop steps per phase)."""
        self._settle_raw()
        b = self._base_pose()
        d, t = math.hypot(forward_m, left_m), float(turn_rad)
        cost = (int(math.ceil(d / 0.03)) + 3 if d > tol_m else 0) + (int(math.ceil(abs(t) / 0.06)) + 3 if abs(t) > tol_rad else 0)
        n = max(1, min(int(max_steps), cost))
        c, s_ = math.cos(b[2]), math.sin(b[2])
        dx, dy = c * forward_m - s_ * left_m, s_ * forward_m + c * left_m
        frac = min(1.0, n / max(cost, 1))
        dx, dy, t = dx * frac, dy * frac, t * frac
        self.data.mocap_pos[self._mocap][:2] = self.data.mocap_pos[self._mocap][:2] + [dx, dy]
        b[0], b[1] = b[0] + dx, b[1] + dy
        if abs(t) > 0:
            rel = self.data.mocap_pos[self._mocap][:2] - np.array(b[:2])
            cr, sr = math.cos(t), math.sin(t)
            self.data.mocap_pos[self._mocap][:2] = np.array(b[:2]) + [cr * rel[0] - sr * rel[1], sr * rel[0] + cr * rel[1]]
            q = self.data.mocap_quat[self._mocap].copy()
            w1, x1, y1, z1 = math.cos(t / 2), 0.0, 0.0, math.sin(t / 2)
            w2, x2, y2, z2 = q
            self.data.mocap_quat[self._mocap] = [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                                                 w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]
            b[2] += t
        for _ in range(n):
            self._control_step()
        st = self.state()
        return {"reached": frac >= 1.0, "blocked": False, "base_pos": [b[0], b[1], 0.0], "base_yaw": b[2],
                "steps_used": st.get("steps_used", self.steps)}

    def _base_pose(self) -> list[float]:
        """Base x, y, yaw for move_base: from frames/state_t0.json next to the world (RoboCasa scenes record it)."""
        if getattr(self, "_base", None) is None:
            x = y = yaw = 0.0
            for f in (self.xml_path.parent / "frames" / "state_t0.json", self.xml_path.parent.parent / "frames" / "state_t0.json"):
                if f.exists():
                    st = json.loads(f.read_text())
                    if "base_pos" in st:
                        x, y, yaw = float(st["base_pos"][0]), float(st["base_pos"][1]), float(st.get("base_yaw", 0.0))
                        break
            self._base = [x, y, yaw]
            self._mobile = any(f.exists() and "base_pos" in json.loads(f.read_text()) for f in (
                self.xml_path.parent / "frames" / "state_t0.json", self.xml_path.parent.parent / "frames" / "state_t0.json"))
        return self._base

    def is_mobile(self) -> bool:
        """True in a RoboCasa world (the frames record a wheeled base): state() and move_to() then match that robot."""
        self._base_pose()
        return bool(getattr(self, "_mobile", False))

    def move_base(self, forward: float = 0.0, left: float = 0.0, turn: float = 0.0, steps: int = 20) -> dict[str, Any]:
        """Approximate the real wheeled base: the gripper moves rigidly with the base (the cameras stay where they are)."""
        self._settle_raw()
        b = self._base_pose()
        f, l, t = (float(np.clip(v, -1.0, 1.0)) for v in (forward, left, turn))
        for _ in range(int(steps)):
            dyaw = self.BASE_STEP_RAD * t
            c, s_ = math.cos(b[2]), math.sin(b[2])
            dx, dy = self.BASE_STEP_M * (f * c - l * s_), self.BASE_STEP_M * (f * s_ + l * c)
            rel = self.data.mocap_pos[self._mocap][:2] - np.array(b[:2])
            cr, sr = math.cos(dyaw), math.sin(dyaw)
            self.data.mocap_pos[self._mocap][:2] = np.array(b[:2]) + [dx, dy] + [cr * rel[0] - sr * rel[1], sr * rel[0] + cr * rel[1]]
            q = self.data.mocap_quat[self._mocap].copy()
            qz = np.array([math.cos(dyaw / 2), 0.0, 0.0, math.sin(dyaw / 2)])
            w1, x1, y1, z1 = qz
            w2, x2, y2, z2 = q
            self.data.mocap_quat[self._mocap] = [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                                                 w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]
            b[0], b[1], b[2] = b[0] + dx, b[1] + dy, b[2] + dyaw
            self._control_step()
        self.wait(5)
        st = self.state()
        st.update(base_pos=[b[0], b[1]], base_yaw=b[2])
        return st

    def open_gripper(self, steps: int = 15) -> dict[str, Any]:
        self._grip_closed = False
        return self.wait(steps)

    def close_gripper(self, steps: int = 15) -> dict[str, Any]:
        self._grip_closed = True
        return self.wait(steps)

    def wait(self, steps: int = 5) -> dict[str, Any]:
        for _ in range(int(steps)):
            self._control_step()
        return self.state()

    def pixel_to_world(self, camera: str, u: float, v: float) -> np.ndarray:
        cam = self.observe()["cameras"][camera]
        return pixel_to_world_from_maps(cam["calib"], cam["depth"], u, v)

    def world_to_pixel(self, camera: str, xyz: Sequence[float]) -> tuple[float, float, float]:
        return world_to_pixel(self._calib(camera), xyz)

    def instruction(self) -> str:
        return os.environ.get("RUA_RSI_INSTRUCTION", "")

    # ---------------------------------------------------------------- evaluation helpers
    ROBOT_BODIES = ("world", "table", "ee_target", "gripper")

    def object_bodies(self) -> list[str]:
        """Top-level bodies that are not the robot or the table."""
        names = []
        for i in range(1, self.model.nbody):
            b = self.model.body(i)
            if b.parentid[0] == 0 and b.name and b.name not in self.ROBOT_BODIES and not b.name.startswith("finger"):
                names.append(b.name)
        return names

    def perturb(self, seed: int, lo: float = 0.01, hi: float = 0.02) -> dict[str, list[float]]:
        """Shift every free-floating object by a random 1-2 cm in x/y (robustness check)."""
        rng = np.random.default_rng(seed)
        shifts = {}
        for j in range(self.model.njnt):
            if self.model.jnt_type[j] != self.mj.mjtJoint.mjJNT_FREE:
                continue
            body = self.model.body(self.model.jnt_bodyid[j]).name
            if body == "gripper":
                continue
            ang = rng.uniform(0, 2 * np.pi)
            r = rng.uniform(lo, hi)
            adr = self.model.jnt_qposadr[j]
            self.data.qpos[adr:adr + 2] += [r * np.cos(ang), r * np.sin(ang)]
            shifts[body] = [round(r * np.cos(ang), 4), round(r * np.sin(ang), 4)]
        self.mj.mj_forward(self.model, self.data)
        for _ in range(5):
            self._physics_step()
        return shifts

    def strict(self, seed: int) -> dict[str, Any]:
        """Less forgiving contacts (robustness check, 11-06): every free object's sliding friction x0.5-0.7 and mass
        x1.3-1.6, the finger pads' friction x0.6. The real fingers and objects slip more than this world's, so a grasp
        that holds here only barely (a pinch on a thin rim or wall) drops there; under --strict it drops here too."""
        mj = self.mj
        rng = np.random.default_rng(5000 + seed)
        out: dict[str, Any] = {"pad_friction_scale": 0.6, "objects": {}}
        for jname in ("finger_left", "finger_right"):
            try:
                bid = int(self.model.joint(jname).bodyid[0])
            except KeyError:
                continue
            for g in range(self.model.ngeom):
                if int(self.model.geom_bodyid[g]) == bid and self.model.geom_contype[g]:
                    self.model.geom_friction[g, 0] *= 0.6
        for j in range(self.model.njnt):
            if self.model.jnt_type[j] != mj.mjtJoint.mjJNT_FREE:
                continue
            root = int(self.model.jnt_bodyid[j])
            name = self.model.body(root).name
            if name == "gripper":
                continue
            f, m = float(rng.uniform(0.5, 0.7)), float(rng.uniform(1.3, 1.6))
            for b in range(self.model.nbody):
                if _in_subtree(self.model, b, root):
                    self.model.body_mass[b] *= m
                    self.model.body_inertia[b] *= m
            for g in range(self.model.ngeom):
                if _in_subtree(self.model, int(self.model.geom_bodyid[g]), root):
                    self.model.geom_friction[g, 0] *= f
            out["objects"][name] = {"friction_scale": round(f, 2), "mass_scale": round(m, 2)}
        mj.mj_setConst(self.model, self.data)
        mj.mj_forward(self.model, self.data)
        for _ in range(5):
            self._physics_step()
        return out

    # ---------------------------------------------------------------- privileged (own world only)
    def body_names(self) -> list[str]:
        return [self.model.body(i).name for i in range(self.model.nbody)]

    def body_pos(self, name: str) -> np.ndarray:
        return self.data.body(name).xpos.copy()

    def save_video(self, path: str | Path, fps: int = 10) -> str | None:
        if not self.frames:
            return None
        import imageio.v2 as imageio

        imageio.mimsave(str(path), self.frames, fps=fps)
        return str(path)
