"""RoboCasa (RoboCasa365, robosuite 1.5) as hidden "reality", with the same robot API as ``LiberoReality``.

The robot is RoboCasa's PandaOmron (a Panda arm on a wheeled base with a torso lift). The agent drives the arm with
the same ``move_to`` / gripper calls as in LIBERO (world frame, metres) and may move the base with ``move_base``.
Only images, depth, camera calibration and proprioception leave this module; object poses and the task check stay
inside (``success()`` is for the evaluator only).

Runs in RoboCasa's own Python environment (robosuite 1.5 does not coexist with LIBERO's robosuite 1.4): the reality
server is started with ``RUA_RSI_ROBOCASA_PYTHON`` and the repo on ``PYTHONPATH`` (``rua_rsi.loop.server_env``).
"""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..perception import make_calib
from .libero_env import StepBudgetExceeded, _quat_xyzw_to_mat

# agent-facing alias -> RoboCasa camera. The two agentview cameras ride on the robot base (they move with it).
CAMERAS = {"agentview": "robot0_agentview_left", "agentview_right": "robot0_agentview_right",
           "agentview_center": "robot0_agentview_center", "wrist": "robot0_eye_in_hand"}
GRIP_OPEN, GRIP_CLOSE = -1.0, 1.0
POS_SCALE = 0.05  # OSC_POSE output_max: action 1.0 == 5 cm position goal offset (in the base frame)
ROT_SCALE = 0.5
# RoboCasa interface v2 (10-19): every group gets RoboCasa's own horizon (1000 steps for the target tasks)
GROUP_MAX_STEPS = {"atomic": 1000, "composite_seen": 1000, "composite_unseen": 1000}
STALL_STEPS, STALL_M = 10, 0.002  # move_to stops when the gripper moved < 2 mm in the last 10 steps (blocked)


class RoboCasaReality:
    """One RoboCasa task episode (task name, split, seed) with image-only primitives."""

    def __init__(self, group: str, task_name: str, init_index: int = 0, img_hw: int = 256, seed: int = 0,
                 max_steps: int | None = None, split: str = "target", settle_steps: int = 10, record_every: int = 2) -> None:
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])
        visible = [d.strip() for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
        if visible and os.environ.get("MUJOCO_EGL_DEVICE_ID") not in visible:
            os.environ["MUJOCO_EGL_DEVICE_ID"] = visible[0]
        from robocasa.utils.env_utils import create_env

        self.group, self.task_name, self.init_index, self.split, self.seed = group, task_name, init_index, split, seed
        self.img_hw = img_hw
        self.env = create_env(env_name=task_name, split=split, seed=seed, render_onscreen=False,
                              camera_names=list(CAMERAS.values()), camera_heights=img_hw, camera_widths=img_hw,
                              camera_depths=True)
        self._obs = self.env.reset()
        self.ep_meta = self.env.get_ep_meta()
        lang = " ".join(str(self.ep_meta.get("lang", "")).split()).strip()
        self.instruction = lang[:1].lower() + lang[1:] if lang else task_name
        self._init_robot(max_steps or min(GROUP_MAX_STEPS.get(group, 1000), int(getattr(self.env, "horizon", 10_000))),
                         settle_steps, record_every)

    def _init_robot(self, max_steps: int, settle_steps: int, record_every: int) -> None:
        """The robot side of the episode (also used by the practice world, rua_rsi.world.pandaomron)."""
        self.max_steps = max_steps
        self.robot = self.env.robots[0]
        self.cc = self.robot.composite_controller
        self.split_idx = dict(self.cc._action_split_indexes)
        self.action_dim = int(self.cc.action_limits[0].shape[0])
        self.steps = 0
        self.first_success_step: int | None = None
        self.record_every = record_every
        self.frames: list[np.ndarray] = []
        self._gripper_cmd = GRIP_OPEN
        self._hold_pos: np.ndarray | None = None
        for _ in range(settle_steps):  # let objects settle; not counted against the budget
            self._obs, _, _, _ = self.env.step(self._action())
        self._record()

    # ------------------------------------------------------------------ internals
    @property
    def sim(self) -> Any:
        return self.env.sim

    def _base_rot(self) -> np.ndarray:
        return _quat_xyzw_to_mat(self._obs["robot0_base_quat"])

    def _action(self, arm6: Sequence[float] | None = None, base3: Sequence[float] | None = None) -> np.ndarray:
        """Full action vector: arm OSC delta (base frame), gripper, base velocity, torso, mode (base mode if moving)."""
        a = np.zeros(self.action_dim)
        parts = {"right": np.zeros(6) if arm6 is None else np.asarray(arm6, dtype=float),
                 "right_gripper": np.array([self._gripper_cmd]),
                 "base": np.zeros(3) if base3 is None else np.asarray(base3, dtype=float)}
        for name, vec in parts.items():
            if name in self.split_idx:
                s, e = self.split_idx[name]
                if e > s:
                    a[s:e] = vec[: e - s]
        a[-1] = 1.0 if base3 is not None else -1.0
        return a

    def _hold_arm(self) -> np.ndarray:
        arm = np.zeros(6)
        if self._hold_pos is not None:
            err_w = self._hold_pos - np.asarray(self._obs["robot0_eef_pos"], dtype=float)
            arm[:3] = np.clip(self._base_rot().T @ err_w / POS_SCALE, -1.0, 1.0)
        return arm

    def _step(self, action: np.ndarray) -> None:
        if self.steps >= self.max_steps:
            raise StepBudgetExceeded(f"step budget of {self.max_steps} exhausted")
        self._obs, _, _, _ = self.env.step(np.asarray(action, dtype=np.float64))
        self.steps += 1
        if self.first_success_step is None and self._success_now():
            self.first_success_step = self.steps
        if self.steps % self.record_every == 0:
            self._record()

    def _success_now(self) -> bool:
        try:
            return bool(self.env._check_success())
        except Exception:  # noqa: BLE001
            return False

    def _record(self) -> None:
        img = self._obs.get(f"{CAMERAS['agentview']}_image")
        if img is not None:
            self.frames.append(np.ascontiguousarray(img[::-1]).copy())

    def _depth_m(self, raw: np.ndarray) -> np.ndarray:
        m = self.sim.model
        extent = m.stat.extent
        near, far = m.vis.map.znear * extent, m.vis.map.zfar * extent
        d = np.asarray(raw, dtype=np.float64).squeeze()
        return near / (1.0 - d * (1.0 - near / far))

    def _calib(self, mj_name: str) -> dict[str, Any]:
        m, d = self.sim.model, self.sim.data
        cid = m.camera_name2id(mj_name)
        return make_calib(self.img_hw, self.img_hw, float(m.cam_fovy[cid]), d.cam_xpos[cid], d.cam_xmat[cid].reshape(3, 3))

    # ------------------------------------------------------------------ agent-visible API
    def state(self) -> dict[str, Any]:
        o = self._obs
        q = np.asarray(o["robot0_gripper_qpos"], dtype=float)
        rot = self._base_rot()
        return {
            "eef_pos": [float(x) for x in o["robot0_eef_pos"]],
            "eef_quat_xyzw": [float(x) for x in o["robot0_eef_quat"]],
            "gripper_opening_m": float(abs(q[0]) + abs(q[1])),
            "gripper_command": "closed" if self._gripper_cmd > 0 else "open",
            "base_pos": [float(x) for x in o["robot0_base_pos"]],
            "base_yaw": float(np.arctan2(rot[1, 0], rot[0, 0])),
            "arm_joints": [float(self.sim.data.qpos[self.sim.model.get_joint_qpos_addr(f"robot0_joint{k}")]) for k in range(1, 8)],
            "steps_used": self.steps,
            "steps_left": self.max_steps - self.steps,
        }

    def observe(self) -> dict[str, Any]:
        out: dict[str, Any] = {"state": self.state(), "cameras": {}}
        for alias, mj in CAMERAS.items():
            rgb = np.ascontiguousarray(self._obs[f"{mj}_image"][::-1]).copy()
            depth = self._depth_m(self._obs[f"{mj}_depth"])[::-1].astype(np.float32).copy()
            out["cameras"][alias] = {"rgb": rgb, "depth": depth, "calib": self._calib(mj)}
        return out

    def move_to(self, xyz: Sequence[float], yaw: float | None = None, max_steps: int = 120, tol: float = 0.006) -> dict[str, Any]:
        """Servo the end effector to a world position (and optional absolute yaw about world z, radians)."""
        target = np.asarray(xyz, dtype=float)
        self._hold_pos = target
        reached = blocked = False
        hist: list[np.ndarray] = []
        for _ in range(int(max_steps)):
            pos = np.asarray(self._obs["robot0_eef_pos"], dtype=float)
            err_w = target - pos
            hist.append(pos)
            if (len(hist) > STALL_STEPS and np.linalg.norm(err_w) >= tol
                    and np.linalg.norm(hist[-1] - hist[-1 - STALL_STEPS]) < STALL_M and yaw is None):
                blocked = True  # pushing against something: stop instead of servoing until max_steps
                break
            arm = np.zeros(6)
            arm[:3] = np.clip(self._base_rot().T @ err_w / POS_SCALE, -1.0, 1.0)
            yaw_err = 0.0
            if yaw is not None:
                cur = _quat_xyzw_to_mat(self._obs["robot0_eef_quat"])
                yaw_now = float(np.arctan2(cur[1, 0], cur[0, 0]))
                yaw_err = float((float(yaw) - yaw_now + np.pi) % (2 * np.pi) - np.pi)
                arm[5] = np.clip(yaw_err / ROT_SCALE, -1.0, 1.0)
            if np.linalg.norm(err_w) < tol and abs(yaw_err) < 0.05:
                reached = True
                break
            self._step(self._action(arm))
        return {"reached": reached, "blocked": blocked, "eef_pos": self.state()["eef_pos"], "steps_used": self.steps}

    def move_delta(self, dxyz: Sequence[float], **kw: Any) -> dict[str, Any]:
        pos = np.asarray(self._obs["robot0_eef_pos"], dtype=float)
        return self.move_to(pos + np.asarray(dxyz, dtype=float), **kw)

    def move_base(self, forward: float = 0.0, left: float = 0.0, turn: float = 0.0, steps: int = 20) -> dict[str, Any]:
        """Drive the wheeled base for ``steps`` control steps with velocity commands in [-1, 1] (robot frame:
        forward, left, turn counter-clockwise). The arm keeps its pose relative to the base."""
        self._hold_pos = None
        cmd = np.clip([forward, left, turn], -1.0, 1.0)
        for _ in range(int(steps)):
            self._step(self._action(None, cmd))
        for _ in range(5):  # stop the wheels
            self._step(self._action(None, np.zeros(3)))
        return self.state()

    def move_base_by(self, forward_m: float = 0.0, left_m: float = 0.0, turn_rad: float = 0.0, max_steps: int = 150,
                     tol_m: float = 0.015, tol_rad: float = 0.03) -> dict[str, Any]:
        """Drive the base by a distance in its own frame at the call (forward, left, metres), then turn (radians,
        counter-clockwise), closed-loop on the measured base pose. Stops when within tolerance, when blocked (no
        progress) or after max_steps. Returns reached, blocked, base_pos, base_yaw, steps_used."""
        self._hold_pos = None
        st = self.state()
        x0, y0, yaw0 = st["base_pos"][0], st["base_pos"][1], st["base_yaw"]
        c, s = np.cos(yaw0), np.sin(yaw0)
        goal = np.array([x0 + c * forward_m - s * left_m, y0 + s * forward_m + c * left_m])
        yaw_goal = yaw0 + float(turn_rad)
        wrap = lambda a: float((a + np.pi) % (2 * np.pi) - np.pi)  # noqa: E731
        start_steps, blocked = self.steps, False
        phases = ["move", "turn"] + (["move"] if abs(turn_rad) > tol_rad else [])  # the base drifts while turning: re-centre
        for i, phase in enumerate(phases):
            hold = yaw0 if i == 0 else yaw_goal
            hist: list[np.ndarray] = []
            while self.steps - start_steps < int(max_steps):
                st = self.state()
                p, yaw = np.array(st["base_pos"][:2]), st["base_yaw"]
                if phase == "move":
                    e = goal - p
                    if np.linalg.norm(e) < tol_m:
                        break
                    cy, sy = np.cos(yaw), np.sin(yaw)
                    el = np.array([cy * e[0] + sy * e[1], -sy * e[0] + cy * e[1]])
                    v = np.clip(el / 0.08, -1.0, 1.0)
                    v = np.where(np.abs(v) < 0.4, np.sign(v) * 0.4 * (np.abs(el) > tol_m / 2), v)
                    cmd = [v[0], v[1], float(np.clip(wrap(hold - yaw) / 0.3, -0.5, 0.5))]
                    hist.append(p)
                else:
                    ey = wrap(yaw_goal - yaw)
                    if abs(ey) < tol_rad:
                        break
                    w = float(np.clip(ey / 0.3, -1.0, 1.0))
                    cmd = [0.0, 0.0, w if abs(w) >= 0.4 else 0.4 * np.sign(w)]
                    hist.append(np.array([yaw * 0.3, 0.0]))  # 0.3 m per rad for the stall test
                if len(hist) > 12 and np.linalg.norm(hist[-1] - hist[-13]) < 0.005:
                    blocked = True
                    break
                self._step(self._action(None, np.asarray(cmd, dtype=float)))
            for _ in range(3):  # stop the wheels
                self._step(self._action(None, np.zeros(3)))
            if blocked:
                break
        st = self.state()
        e = float(np.linalg.norm(goal - np.array(st["base_pos"][:2])))
        return {"reached": bool(e < 2 * tol_m and abs(wrap(yaw_goal - st["base_yaw"])) < 2 * tol_rad), "blocked": blocked,
                "base_pos": st["base_pos"], "base_yaw": st["base_yaw"], "steps_used": self.steps}

    def gripper(self, close: bool, steps: int = 15) -> dict[str, Any]:
        self._gripper_cmd = GRIP_CLOSE if close else GRIP_OPEN
        for _ in range(int(steps)):
            self._step(self._action(self._hold_arm()))
        return self.state()

    def open_gripper(self, steps: int = 15) -> dict[str, Any]:
        return self.gripper(False, steps)

    def close_gripper(self, steps: int = 15) -> dict[str, Any]:
        return self.gripper(True, steps)

    def wait(self, steps: int = 5) -> dict[str, Any]:
        for _ in range(int(steps)):
            self._step(self._action(self._hold_arm()))
        return self.state()

    def step_raw(self, action: Sequence[float]) -> dict[str, Any]:
        """One low-level arm step: [dx, dy, dz, droll, dpitch, dyaw, gripper] in [-1, 1], OSC in the base frame."""
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        self._gripper_cmd = GRIP_CLOSE if a[6] > 0 else GRIP_OPEN
        self._hold_pos = None
        self._step(self._action(a[:6]))
        return self.state()

    # ------------------------------------------------------------------ evaluator only
    def success(self) -> bool:
        return self._success_now()

    def success_info(self) -> dict[str, Any]:
        return {"success_any_step": self.first_success_step is not None, "first_success_step": self.first_success_step,
                "success_at_end": self.success()}

    def save_video(self, path: str | Path, fps: int = 20) -> str | None:
        if not self.frames:
            return None
        import imageio.v2 as imageio

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(path, self.frames, fps=fps // max(1, self.record_every) or 1)
        return str(path)

    def _object_bodies(self) -> dict[str, int]:
        out = {}
        for name, obj in getattr(self.env, "objects", {}).items():
            with contextlib.suppress(Exception):
                out[name] = self.sim.model.body_name2id(obj.root_body)
        return out

    def debug_ground_truth(self) -> dict[str, Any]:
        return {n: [float(x) for x in self.sim.data.body_xpos[b]] for n, b in self._object_bodies().items()}

    def debug_object_boxes(self) -> dict[str, Any]:
        try:
            m = getattr(self.sim.model, "_model", self.sim.model)
            d = getattr(self.sim.data, "_data", self.sim.data)
            parent = np.asarray(m.body_parentid)
            out = {}
            for name, root in self._object_bodies().items():
                lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
                for g in range(m.ngeom):
                    b = int(m.geom_bodyid[g])
                    while b not in (0, root):
                        b = int(parent[b])
                    if b != root:
                        continue
                    c, h = np.asarray(m.geom_aabb[g][:3]), np.asarray(m.geom_aabb[g][3:])
                    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h + c
                    w = corners @ np.asarray(d.geom_xmat[g]).reshape(3, 3).T + np.asarray(d.geom_xpos[g])
                    lo, hi = np.minimum(lo, w.min(0)), np.maximum(hi, w.max(0))
                if np.all(np.isfinite(lo)):
                    out[name] = {"min": lo.tolist(), "max": hi.tolist(), "size": (hi - lo).tolist()}
            return out
        except Exception as exc:  # noqa: BLE001
            return {"error": f"{type(exc).__name__}: {exc}"}

    def debug_fixture_state(self) -> dict[str, Any]:
        """The task's fixtures (``fixture_refs``: the drawer, door, knob... the task names) and their joints: position,
        travel, how far open in RoboCasa's own measure (0 closed .. 1 fully open; its checks use >= 0.90 open, <= 0.005
        closed), joint type, anchor and axis in the world. Evaluator only: fixture tasks have no movable objects for
        ``debug_ground_truth``."""
        m, d = self.sim.model, self.sim.data
        raw = getattr(m, "_model", m)
        out: dict[str, Any] = {}
        for ref, fx in (getattr(self.env, "fixture_refs", None) or {}).items():
            fx = fx[0] if isinstance(fx, tuple) else fx
            entry: dict[str, Any] = {"fixture": str(getattr(fx, "name", "")), "class": type(fx).__name__}
            with contextlib.suppress(Exception):
                entry["pos"] = [round(float(x), 4) for x in fx.pos]
            joints = {}
            infos = getattr(fx, "_joint_infos", {}) or {}
            norm = {}
            with contextlib.suppress(Exception):
                norm = fx.get_joint_state(self.env, [j for j in infos if "range" in infos[j]])
            for jn in infos:
                try:
                    jid = m.joint_name2id(jn)
                except Exception:  # noqa: BLE001
                    continue
                jtype = {0: "free", 1: "ball", 2: "slide", 3: "hinge"}.get(int(raw.jnt_type[jid]), "?")
                if jtype not in ("slide", "hinge"):
                    continue
                adr = int(raw.jnt_qposadr[jid])
                joints[jn] = {"type": jtype, "qpos": round(float(d.qpos[adr]), 4),
                              "range": [round(float(x), 4) for x in raw.jnt_range[jid]],
                              "open_fraction": round(float(norm[jn]), 4) if jn in norm else None,
                              "anchor": [round(float(x), 4) for x in d.xanchor[jid]],
                              "axis": [round(float(x), 4) for x in d.xaxis[jid]]}
            entry["joints"] = joints
            # RoboCasa's own measure for its checks (0 closed .. 1 open), and the working travel it is taken over:
            # drawers 55 % of their depth, cabinet doors 90 degrees, other fixtures their joint range
            with contextlib.suppress(Exception):
                entry["task_state"] = {k: round(float(v), 4) for k, v in fx.get_door_state(self.env).items()}
            cls = type(fx).__name__
            if cls == "Drawer":
                entry["working_travel"] = round(float(fx.size[1]) * 0.55, 4)
            elif "Cabinet" in cls and any(j["type"] == "hinge" for j in joints.values()):
                entry["working_travel"] = round(float(np.pi / 2), 4)
            out[ref] = entry
        return out

    def goal_info(self) -> dict[str, Any]:
        meta = {k: v for k, v in self.ep_meta.items() if k in ("lang", "layout_id", "style_id", "fixture_refs")}
        meta["objects"] = list(self._object_bodies())
        return {k: (v if isinstance(v, (str, int, float, list, dict)) else str(v)) for k, v in meta.items()}

    def info(self) -> dict[str, Any]:
        return {"suite": self.group, "task_id": self.task_name, "task_name": self.task_name, "init_index": self.init_index,
                "seed": self.seed, "split": self.split, "instruction": self.instruction, "max_steps": self.max_steps,
                "img_hw": self.img_hw}

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.env.close()
