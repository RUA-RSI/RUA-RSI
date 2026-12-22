"""RUA-RSI's two-arm robot API over a live RoboDojo ``TASK_ENV`` (ARX X5 x 2), in RoboDojo's process.

The calls and their meaning follow RUA-RSI's two-arm API (``scene_robodojo.md``): positions are the gripper point
(the centre of the gripping faces) in the world frame, metres, the gripper pointing straight down. A move is planned
by RoboDojo's own CuRobo planner and sent as joint targets, one per control step, with every joint kept under
0.05 rad per step (the speed RoboDojo's position controller tracks; see GPT_6_Astra_Direct_EEF/inspect/deploy.py).
Only images, depth, calibration and proprioception leave this class; object poses and the success check stay in
``TASK_ENV``.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Sequence

import numpy as np

ARMS = ("left", "right")
CAMERAS = {"agentview": "cam_head", "wrist": "cam_right_wrist", "wrist_left": "cam_left_wrist"}
# flange orientation of a straight-down grasp (its +x, the tool axis, along world -z), from GPT_6_Astra_Direct_EEF/pose.py
TOP_DOWN_WXYZ = np.array([0.5, -0.5, 0.5, 0.5])
GRASP_OFFSET_M = 0.1501      # flange -> centre of the gripping faces, along the flange's +x (X5A.urdf)
ARM_STEP_RAD = 0.05          # largest per-step joint change the controller tracks cleanly
GRIP_STEP = 0.25             # gripper command change per step (full range in 4 steps)
GRIP_OPEN, GRIP_CLOSED = 1.0, 0.0   # RoboDojo's 0..1 gripper command (checked in the smoke test)
HOME_LIFT_Z = 0.88           # go_home lifts a lower gripper to this height before the joint-space return


class StepBudgetExceeded(RuntimeError):
    pass


def _q_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _q_to_mat(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _q_yaw(yaw: float) -> np.ndarray:
    return np.array([math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)])


def _np(v: Any) -> np.ndarray:
    if hasattr(v, "detach"):
        v = v.detach().cpu().numpy()
    return np.asarray(v, dtype=np.float64)


def calib_from(intr: np.ndarray, extr: np.ndarray, width: int, height: int) -> dict[str, Any]:
    """RUA-RSI's calib (``rua_rsi.perception.make_calib``) from a 3x3 K and a 4x4 camera-to-world pose.

    RoboDojo's extrinsic is the camera prim's world pose (USD convention: the camera looks along -z, +y up), which is
    the convention RUA-RSI's calib uses.
    """
    fx, fy, cx, cy = float(intr[0, 0]), float(intr[1, 1]), float(intr[0, 2]), float(intr[1, 2])
    return {"width": int(width), "height": int(height), "fovy_deg": math.degrees(2 * math.atan(height / (2 * fy))),
            "fx": fx, "fy": fy, "cx": cx, "cy": cy, "pos": extr[:3, 3].tolist(), "rot": extr[:3, :3].tolist(),
            "convention": "upright image, u=column right, v=row down; rot is world-from-camera (MuJoCo: camera looks "
                          "along -z, +y up); depth = metres along the optical axis"}


class RoboDojoRobot:
    def __init__(self, task_env: Any) -> None:
        self.env = task_env
        self.mgr = task_env.robot_manager
        self.grip_goal: dict[str, float] = {}
        self._obs: dict[str, Any] | None = None
        # a policy (direct mode) that calls without stepping, or runs too long, ends its episode (deploy sets these)
        self.deadline: float | None = None
        self.max_idle_calls: int | None = None
        self._idle_calls = 0
        # the start joints, for go_home (tasks that ask the arms back check the start pose, orientation included)
        self.home = {a: _np(self._raw()["state"][f"{a}_arm_joint_state"]).reshape(-1)[:6].copy() for a in ARMS}

    # ---------------------------------------------------------------- reading
    def _guard(self) -> None:
        import time

        if self.deadline is not None and time.time() > self.deadline:
            raise StepBudgetExceeded("the policy ran past its time limit")
        if self.max_idle_calls is not None:
            self._idle_calls += 1
            if self._idle_calls > self.max_idle_calls:
                raise StepBudgetExceeded(f"{self.max_idle_calls} robot calls in a row without a control step")

    def _raw(self) -> dict[str, Any]:
        self._guard()
        self._obs = self.env.get_obs()
        return self._obs

    def _state_raw(self) -> dict[str, Any]:
        return (self._obs or self._raw()).get("state") or {}

    def steps_used(self) -> int:
        return int(self.env.take_action_cnt[0])

    def steps_left(self) -> int:
        return max(0, int(self.env.step_lim) - self.steps_used())

    def _flange(self, arm: str) -> tuple[np.ndarray, np.ndarray]:
        p = _np(self._state_raw()[f"{arm}_ee_pose"]).reshape(-1)
        return p[:3], p[3:7]

    def _grasp_point(self, arm: str) -> np.ndarray:
        pos, q = self._flange(arm)
        return pos + _q_to_mat(q)[:, 0] * GRASP_OFFSET_M

    def _yaw(self, arm: str) -> float:
        rel = _q_to_mat(self._flange(arm)[1]) @ _q_to_mat(TOP_DOWN_WXYZ).T
        return float(math.atan2(rel[1, 0], rel[0, 0]))

    def state(self) -> dict[str, Any]:
        self._raw()
        st: dict[str, Any] = {}
        for arm in ARMS:
            g = _np(self._state_raw().get(f"{arm}_ee_joint_state", [0.0])).reshape(-1)
            tool = _q_to_mat(self._flange(arm)[1])[:, 0]
            st[arm] = {"eef_pos": self._grasp_point(arm).round(4).tolist(), "yaw": round(self._yaw(arm), 4),
                       "tool_tilt_deg": round(math.degrees(math.acos(float(np.clip(-tool[2], -1.0, 1.0)))), 1),
                       "gripper_command": float(self.grip_goal.get(arm, g[0] if g.size else 0.0)),
                       "gripper_reading": float(g[0]) if g.size else None,
                       "joints": _np(self._state_raw()[f"{arm}_arm_joint_state"]).round(4).tolist()}
        st["eef_pos"] = st["right"]["eef_pos"]
        st["steps_used"], st["steps_left"] = self.steps_used(), self.steps_left()
        return st

    def observe(self) -> dict[str, Any]:
        raw = self._raw()
        cams: dict[str, Any] = {}
        for alias, name in CAMERAS.items():
            v = (raw.get("vision") or {}).get(name)
            if not isinstance(v, dict) or "color" not in v:
                continue
            rgb = np.ascontiguousarray(np.asarray(v["color"])[..., :3]).astype(np.uint8)
            depth = np.asarray(v.get("depth"), dtype=np.float32).reshape(rgb.shape[:2]) if v.get("depth") is not None else None
            if depth is not None:
                depth = np.where(np.isfinite(depth) & (depth > 0), depth, np.nan).astype(np.float32)
            calib = calib_from(np.asarray(v["intrinsic_matrix"], dtype=float),
                               np.asarray(v.get("extrinsics_matrix", v.get("extrinsic_matrix")), dtype=float),
                               rgb.shape[1], rgb.shape[0])
            cams[alias] = {"rgb": rgb, "depth": depth, "calib": calib}
        return {"state": self.state(), "cameras": cams}

    # ---------------------------------------------------------------- acting
    def _held(self) -> dict[str, np.ndarray]:
        s = self._state_raw()
        data = {}
        for arm in ARMS:
            data[f"{arm}_arm_joint_state"] = _np(s[f"{arm}_arm_joint_state"]).astype(np.float32).reshape(-1)[:6].copy()
            g = _np(s[f"{arm}_ee_joint_state"]).astype(np.float32).reshape(-1)[:1].copy()
            if arm in self.grip_goal:
                g[:] = self.grip_goal[arm]
            data[f"{arm}_ee_joint_state"] = g
        return data

    def _step(self, data: dict[str, np.ndarray]) -> None:
        if self.env.end_flag[0]:
            raise StepBudgetExceeded(f"episode ended at step {self.steps_used()} (task done or step limit)")
        if self.steps_left() <= 0:
            raise StepBudgetExceeded(f"step budget used up ({self.steps_used()} / {self.env.step_lim})")
        self.env.take_action(data)
        self._idle_calls = 0
        self._obs = None

    def _plan(self, arm: str, xyz: Sequence[float], yaw: float | None) -> np.ndarray | None:
        yaw = self._yaw(arm) if yaw is None else float(yaw)
        q = _q_mul(_q_yaw(yaw), TOP_DOWN_WXYZ)
        flange = np.asarray(xyz, dtype=float) - _q_to_mat(q)[:, 0] * GRASP_OFFSET_M
        robot = self.mgr.get_robot_by_arm_name(f"{arm}_arm")
        planner = self.mgr.planner.get(robot.robot_name)
        if planner is None:
            return None
        current = self.mgr.get_joint(robot, env_idx_list=[0])[0]
        res = planner.plan_path(current, np.concatenate([flange, q]).tolist(),
                                real_robot_pose=copy.deepcopy(robot.entity_origin_pose))
        if res.get("status") != "Success" or res.get("position") is None:
            return None
        path = _np(res["position"])
        return path if path.ndim == 2 and path.shape[1] == 6 and len(path) and np.isfinite(path).all() else None

    @staticmethod
    def _resample(path: np.ndarray, steps: int) -> np.ndarray:
        src = np.linspace(0.0, 1.0, len(path))
        dst = np.linspace(0.0, 1.0, steps + 1)[1:]
        return np.stack([np.interp(dst, src, path[:, j]) for j in range(6)], axis=1).astype(np.float32)

    def _move(self, goals: dict[str, tuple[Sequence[float], float | None]], max_steps: int, tol: float) -> dict[str, Any]:
        self._raw()
        paths = {}
        for arm, (xyz, yaw) in goals.items():
            p = self._plan(arm, xyz, yaw)
            if p is None:
                return {"reached": False, "planned": False, "eef_pos": self._grasp_point(arm).round(4).tolist(),
                        "steps_used": 0, "note": f"no path for the {arm} arm (out of reach, joint limits or collision)"}
            paths[arm] = p
        need = max(int(np.ceil(np.abs(np.diff(p, axis=0)).sum(axis=0).max() / ARM_STEP_RAD)) if len(p) > 1 else 1
                   for p in paths.values())
        steps = max(1, min(need, int(max_steps)))
        way = {arm: self._resample(p, steps) for arm, p in paths.items()}
        start = self.steps_used()
        for i in range(steps):
            data = self._held()
            for arm in way:
                data[f"{arm}_arm_joint_state"] = way[arm][i]
            self._step(data)
        for _ in range(3):  # let the controller settle on the last target
            if self.steps_left() <= 0:
                break
            data = self._held()
            for arm in way:
                data[f"{arm}_arm_joint_state"] = way[arm][-1]
            self._step(data)
        self._raw()
        out: dict[str, Any] = {"planned": True, "steps_used": self.steps_used() - start}
        errs = {}
        for arm, (xyz, _) in goals.items():
            pos = self._grasp_point(arm)
            errs[arm] = float(np.linalg.norm(pos - np.asarray(xyz, dtype=float)))
            out[f"{arm}_eef_pos"] = pos.round(4).tolist()
        out["error_m"] = round(max(errs.values()), 4)
        out["reached"] = out["error_m"] <= max(tol, 0.006)
        out["eef_pos"] = out[f"{next(iter(goals))}_eef_pos"]
        if need > max_steps:
            out["note"] = f"move compressed from {need} to {max_steps} steps; the arm may lag the path"
        return out

    def move_to(self, xyz: Sequence[float], yaw: float | None = None, max_steps: int = 120, tol: float = 0.006,
                arm: str = "right") -> dict[str, Any]:
        return self._move({arm: (xyz, yaw)}, max_steps, tol)

    def move_both(self, left_xyz: Sequence[float], right_xyz: Sequence[float], left_yaw: float | None = None,
                  right_yaw: float | None = None, max_steps: int = 120, tol: float = 0.006) -> dict[str, Any]:
        return self._move({"left": (left_xyz, left_yaw), "right": (right_xyz, right_yaw)}, max_steps, tol)

    def move_delta(self, dxyz: Sequence[float], arm: str = "right", **kw: Any) -> dict[str, Any]:
        self._raw()
        return self.move_to(self._grasp_point(arm) + np.asarray(dxyz, dtype=float), arm=arm, **kw)

    def gripper(self, close: bool, steps: int = 8, arm: str = "right") -> dict[str, Any]:
        arms = ARMS if arm == "both" else (arm,)
        self._raw()
        target = GRIP_CLOSED if close else GRIP_OPEN
        start = {a: float(self._held()[f"{a}_ee_joint_state"][0]) for a in arms}
        n = max(int(steps), max(int(np.ceil(abs(target - s) / GRIP_STEP)) for s in start.values()))
        for i in range(n):
            for a in arms:
                frac = min(1.0, (i + 1) / max(1, int(np.ceil(abs(target - start[a]) / GRIP_STEP))))
                self.grip_goal[a] = start[a] + (target - start[a]) * frac
            self._step(self._held())
        for a in arms:
            self.grip_goal[a] = target
        return {"steps_used": n, "state": self.state()}

    def open_gripper(self, steps: int = 8, arm: str = "right") -> dict[str, Any]:
        return self.gripper(False, steps, arm)

    def close_gripper(self, steps: int = 8, arm: str = "right") -> dict[str, Any]:
        return self.gripper(True, steps, arm)

    def wait(self, steps: int = 5) -> dict[str, Any]:
        for _ in range(int(steps)):
            self._raw()
            self._step(self._held())
        return {"steps_used": int(steps)}

    def step_raw(self, action: Sequence[float]) -> dict[str, Any]:
        a = np.asarray(action, dtype=np.float32).reshape(14)
        self._raw()
        self.grip_goal["left"], self.grip_goal["right"] = float(a[6]), float(a[13])
        self._step({"left_arm_joint_state": a[:6], "left_ee_joint_state": a[6:7],
                    "right_arm_joint_state": a[7:13], "right_ee_joint_state": a[13:14]})
        return {"steps_used": 1}

    def go_home(self, arm: str = "both", max_steps: int = 120) -> dict[str, Any]:
        """Back to the episode's start joints (so the start position and orientation; the arms start pointing
        forward, not down). A gripper below the safe height is lifted straight up first."""
        arms = ARMS if arm == "both" else (arm,)
        self._raw()
        start = self.steps_used()
        low = {a: self._grasp_point(a) for a in arms if self._grasp_point(a)[2] < HOME_LIFT_Z}
        if low:
            self._move({a: ([p[0], p[1], HOME_LIFT_Z], None) for a, p in low.items()}, max_steps, 0.02)
        self._raw()
        cur = {a: _np(self._state_raw()[f"{a}_arm_joint_state"]).reshape(-1)[:6] for a in arms}
        need = max(int(np.ceil(np.abs(self.home[a] - cur[a]).max() / ARM_STEP_RAD)) for a in arms)
        steps = max(1, min(need, int(max_steps)))
        for i in range(1, steps + 4):  # 3 extra steps to settle, as _move
            data = self._held()
            for a in arms:
                data[f"{a}_arm_joint_state"] = (cur[a] + (self.home[a] - cur[a]) * min(1.0, i / steps)).astype(np.float32)
            self._step(data)
        self._raw()
        err = max(float(np.abs(_np(self._state_raw()[f"{a}_arm_joint_state"]).reshape(-1)[:6] - self.home[a]).max())
                  for a in arms)
        return {"reached": err < 0.05, "joint_error_rad": round(err, 4), "steps_used": self.steps_used() - start,
                "state": self.state()}

    def pixel_to_world(self, camera: str, u: float, v: float) -> list[float]:
        cam = self.observe()["cameras"][camera]
        d = float(cam["depth"][int(round(v)), int(round(u))])
        c = cam["calib"]
        p = np.array([(u - c["cx"]) / c["fx"] * d, -(v - c["cy"]) / c["fy"] * d, -d])
        return (np.asarray(c["pos"]) + np.asarray(c["rot"]) @ p).tolist()

    def world_to_pixel(self, camera: str, xyz: Sequence[float]) -> tuple[float, float, float]:
        c = self.observe()["cameras"][camera]["calib"]
        p = np.asarray(c["rot"]).T @ (np.asarray(xyz, dtype=float) - np.asarray(c["pos"]))
        d = -p[2]
        return (c["cx"] + c["fx"] * p[0] / d, c["cy"] - c["fy"] * p[1] / d, d)
