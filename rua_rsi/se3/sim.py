"""Bimanual YAM station simulation with the RUA-RSI robot API (the two-arm calls: arm="left" / "right", move_both).

Control step 0.05 s (20 Hz, 25 physics steps of 2 ms); joint position control with gravity compensation, like the
real station's 100 Hz position loop. ``move_to`` follows a straight Cartesian line for the tool point (between the
fingertips, i2rt ``tcp`` site) at <= 0.2 m/s with the gripper pointing straight down, solved by damped
least-squares IK every control step.
"""

from __future__ import annotations

import contextlib
import math
from typing import Any, Callable, Sequence

import mujoco
import numpy as np

from ..perception import make_calib
from . import station

DT_CTRL = 0.05
SUB = 25
VMAX = 0.20      # m/s tool speed
WMAX = 2.0       # rad/s about z
ARMS = station.ARMS


try:  # the reality server maps this one to a budget error for the agent
    from ..reality.libero_env import StepBudgetExceeded as _Budget
except Exception:  # noqa: BLE001
    _Budget = RuntimeError


class BudgetExceeded(_Budget):
    pass


def _rotz(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


TILT = math.radians(15.0)   # the approach axis leans 15 deg away from the arm's base, as in the teleop demos


def down_rot(yaw: float, radial: Sequence[float] | None = None, tilt: float | None = None) -> np.ndarray:
    """Tool frame pointing down (tool +z = approach), leaning ``tilt`` away from the arm along the horizontal
    direction ``radial``; the fingers close along world angle ``yaw`` in the table plane (tool +y)."""
    z = np.array([0.0, 0.0, -1.0])
    tilt = TILT if tilt is None else float(tilt)
    if radial is not None and tilt:
        r = np.array([radial[0], radial[1], 0.0]); n = np.linalg.norm(r)
        if n > 1e-6:
            z = math.cos(tilt) * z + math.sin(tilt) * r / n
    # the fingers close along the tool frame's y axis: put it along ``yaw`` (so the tool x axis is at yaw - 90 deg)
    x = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
    x = x - np.dot(x, z) * z; x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


class SE3Sim:
    def __init__(self, add_objects: Callable[[Any], None] | None = None, extra_xml: str | None = None,
                 max_steps: int = 3000, record_every: int = 2, on_step: Callable[["SE3Sim"], None] | None = None,
                 home_q: dict[str, Sequence[float]] | None = None, depth_noise: float = 0.0, seed: int = 0,
                 bare: bool = False, top: dict[str, Any] | None = None, depth: bool = True) -> None:
        self.spec, self.model = station.compile_model(add_objects, extra_xml, bare, top)
        self.has_depth = bool(depth)   # the real station's recordings have no depth: the agent's world can leave it out too
        self.data = mujoco.MjData(self.model)
        self.kin = mujoco.MjData(self.model)            # scratch data for IK
        self.max_steps, self.steps = int(max_steps), 0
        self.record_every = record_every
        self.on_step = on_step
        self.frames: list[np.ndarray] = []
        self.rng = np.random.default_rng(seed)
        self.depth_noise = float(depth_noise)
        m = self.model
        self.qadr = {a: [m.joint(f"{a}_joint{i}").qposadr[0] for i in range(1, 7)] for a in ARMS}
        self.dadr = {a: [m.joint(f"{a}_joint{i}").dofadr[0] for i in range(1, 7)] for a in ARMS}
        self.gadr = {a: [m.joint(f"{a}_joint{j}").qposadr[0] for j in (7, 8)] for a in ARMS}
        self.act = {a: [m.actuator(f"{a}_j{i}").id for i in range(1, 7)] for a in ARMS}
        self.gact = {a: m.actuator(f"{a}_grip").id for a in ARMS}
        self.site = {a: m.site(f"tcp_{a}").id for a in ARMS}
        self.lo = {a: np.array([m.jnt_range[m.joint(f"{a}_joint{i}").id][0] for i in range(1, 7)]) for a in ARMS}
        self.hi = {a: np.array([m.jnt_range[m.joint(f"{a}_joint{i}").id][1] for i in range(1, 7)]) for a in ARMS}
        self.home = {a: np.array((home_q or {}).get(a, station.HOME_Q), dtype=float) for a in ARMS}
        self.q_cmd = {a: self.home[a].copy() for a in ARMS}
        self.g_cmd = {a: 1.0 for a in ARMS}            # 0 closed .. 1 open, the station's gripper_pos scale
        for a in ARMS:
            self.data.qpos[self.qadr[a]] = self.home[a]
            self.data.qpos[self.gadr[a]] = station.GRIP_MAX
        mujoco.mj_forward(m, self.data)
        self._apply_ctrl(1.0)
        self.renderer = mujoco.Renderer(m, station.H, station.W)
        self.renderer_d = mujoco.Renderer(m, station.H, station.W); self.renderer_d.enable_depth_rendering()
        for _ in range(10):      # settle objects
            mujoco.mj_step(m, self.data)

    # ------------------------------------------------------------------ low level
    def _apply_ctrl(self, frac: float, q_from: dict[str, np.ndarray] | None = None) -> None:
        for a in ARMS:
            q = self.q_cmd[a] if q_from is None else q_from[a] + frac * (self.q_cmd[a] - q_from[a])
            self.data.ctrl[self.act[a]] = q
            self.data.ctrl[self.gact[a]] = float(np.clip(self.g_cmd[a], 0, 1)) * station.GRIP_MAX

    def control_step(self) -> None:
        if self.steps >= self.max_steps:
            raise BudgetExceeded(f"step budget of {self.max_steps} exhausted")
        q_from = {a: np.array(self.data.ctrl[self.act[a]]) for a in ARMS}
        for k in range(SUB):
            self._apply_ctrl((k + 1) / SUB, q_from)
            mujoco.mj_step(self.model, self.data)
        self.steps += 1
        if self.on_step is not None:
            self.on_step(self)
        if self.record_every and self.steps % self.record_every == 0:
            self.frames.append(self.render("topdown"))

    def render(self, cam: str) -> np.ndarray:
        self.renderer.update_scene(self.data, camera=cam)
        return self.renderer.render().copy()

    def depth(self, cam: str) -> np.ndarray:
        self.renderer_d.update_scene(self.data, camera=cam)
        d = self.renderer_d.render().astype(np.float32).copy()
        if self.depth_noise > 0:
            d = d + self.rng.normal(0, self.depth_noise, d.shape).astype(np.float32) * d
        return d

    def tcp(self, arm: str) -> tuple[np.ndarray, np.ndarray]:
        sid = self.site[arm]
        return self.data.site_xpos[sid].copy(), self.data.site_xmat[sid].reshape(3, 3).copy()

    def yaw_of(self, arm: str) -> float:
        """Direction in the table plane along which the fingers close (the tool's y axis)."""
        _, R = self.tcp(arm)
        return float(math.atan2(R[1, 1], R[0, 1]))

    def _down_yaw(self, arm: str) -> float:
        """Yaw of the closing axis if the tool is already roughly pointing down; else the wrist's natural down yaw."""
        _, R = self.tcp(arm)
        if R[2, 2] < -0.7:
            return float(math.atan2(R[1, 1], R[0, 1]))
        return -math.pi / 2  # the straight-down pose reached from the folded start (fingers along world y, tool x along -x)

    def base_xy(self, arm: str) -> np.ndarray:
        return self.data.body(f"{arm}_base").xpos[:2].copy()

    def ik(self, arm: str, pos: Sequence[float], R: np.ndarray, q0: np.ndarray, iters: int = 80) -> tuple[np.ndarray, float]:
        """Damped least squares from q0; if that misses, retry from a reach-forward seed (the teleop grasp posture)."""
        q, err, rerr = self._ik1(arm, pos, R, q0, iters)
        if err > 0.004 or rerr > 0.15:
            d = np.asarray(pos)[:2] - self.base_xy(arm)
            seed = np.array([math.atan2(d[1], d[0]), 2.2, 1.9, -1.0, 0.0, float(q0[5])])
            q2, e2, r2 = self._ik1(arm, pos, R, seed, 150)
            if e2 + 0.02 * r2 < err + 0.02 * rerr:
                q, err = q2, e2
        return q, err

    def _ik1(self, arm: str, pos: Sequence[float], R: np.ndarray, q0: np.ndarray, iters: int) -> tuple[np.ndarray, float, float]:
        m, d = self.model, self.kin
        d.qpos[:] = self.data.qpos
        q = np.array(q0, dtype=float)
        rerr = 1e9
        jacp = np.zeros((3, m.nv)); jacr = np.zeros((3, m.nv))
        sid = self.site[arm]; dofs = self.dadr[arm]
        err = 1e9
        for _ in range(iters):
            d.qpos[self.qadr[arm]] = q
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            p = d.site_xpos[sid]; Rc = d.site_xmat[sid].reshape(3, 3)
            ep = np.asarray(pos) - p
            er = 0.5 * (np.cross(Rc[:, 0], R[:, 0]) + np.cross(Rc[:, 1], R[:, 1]) + np.cross(Rc[:, 2], R[:, 2]))
            err = float(np.linalg.norm(ep)); rerr = float(np.linalg.norm(er))
            if err < 5e-4 and rerr < 5e-3:
                break
            mujoco.mj_jacSite(m, d, jacp, jacr, sid)
            J = np.vstack([jacp[:, dofs], 0.15 * jacr[:, dofs]])
            e = np.concatenate([ep, 0.15 * er])
            lam = 0.02
            dq = J.T @ np.linalg.solve(J @ J.T + lam * lam * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.3, 0.3), self.lo[arm], self.hi[arm])
        return q, err, rerr

    # ------------------------------------------------------------------ robot API
    def state(self) -> dict[str, Any]:
        out: dict[str, Any] = {"steps_used": self.steps, "steps_left": self.max_steps - self.steps}
        for a in ARMS:
            p, R = self.tcp(a)
            q = np.asarray(self.data.qpos[self.qadr[a]])
            w = np.zeros(4); mujoco.mju_mat2Quat(w, R.reshape(-1))
            opening = float(2 * np.mean(self.data.qpos[self.gadr[a]]))
            out[a] = {"eef_pos": [float(x) for x in p], "eef_quat_wxyz": [float(x) for x in w], "yaw": self.yaw_of(a),
                      "joints": [float(x) for x in q], "gripper_opening": round(opening, 4),
                      "gripper_command": "closed" if self.g_cmd[a] < 0.5 else "open", "gripper_target": float(self.g_cmd[a])}
        out.update({"eef_pos": out["right"]["eef_pos"], "gripper_command": out["right"]["gripper_command"],
                    "gripper_opening_m": out["right"]["gripper_opening"]})
        return out

    def calib(self, cam: str) -> dict[str, Any]:
        c = self.model.camera(cam).id
        return make_calib(station.W, station.H, float(self.model.cam_fovy[c]), self.data.cam_xpos[c],
                          self.data.cam_xmat[c].reshape(3, 3))

    def observe(self) -> dict[str, Any]:
        out: dict[str, Any] = {"state": self.state(), "cameras": {}}
        for cam in station.CAMERAS:
            dep = self.depth(cam) if self.has_depth else np.full((station.H, station.W), np.nan, np.float32)
            out["cameras"][cam] = {"rgb": self.render(cam), "depth": dep, "calib": self.calib(cam)}
        return out

    def world_to_pixel(self, camera: str, xyz: Sequence[float]) -> tuple[float, float, float]:
        """Project a world point into the current frame of a camera: (u, v, distance along the optical axis)."""
        from ..perception import world_to_pixel
        return world_to_pixel(self.calib(camera), xyz)

    def pixel_to_plane(self, camera: str, u: float, v: float, z: float) -> list[float]:
        """World point where the ray through pixel (u, v) of a camera's current frame meets the horizontal plane at height z."""
        from .geom import ray_plane
        return ray_plane(self.calib(camera), u, v, z)

    def _move(self, goals: dict[str, tuple[Sequence[float], float | None]], max_steps: int, tol: float,
              tilt: dict[str, float | None] | None = None) -> dict[str, Any]:
        tilt = tilt or {}
        start = {a: self.tcp(a)[0] for a in goals}
        yaw0 = {a: self._down_yaw(a) for a in goals}
        tgt = {a: (np.asarray(x, dtype=float), yaw0[a] if y is None else float(y)) for a, (x, y) in goals.items()}
        # a parallel gripper is symmetric: yaw and yaw + pi are the same grasp; turn the shorter way
        dyaw = {a: (tgt[a][1] - yaw0[a] + math.pi / 2) % math.pi - math.pi / 2 for a in goals}
        n = 1
        for a in goals:
            dist = float(np.linalg.norm(tgt[a][0] - start[a]))
            n = max(n, int(math.ceil(dist / (VMAX * DT_CTRL))), int(math.ceil(abs(dyaw[a]) / (WMAX * DT_CTRL))))
        n = min(n, int(max_steps))
        planned = {a: True for a in goals}
        for k in range(1, n + 1):
            f = k / n
            for a in goals:
                p = start[a] + f * (tgt[a][0] - start[a])
                R0 = self.tcp(a)[1] if k == 1 else None
                radial = np.asarray(tgt[a][0][:2]) - self.base_xy(a)
                Rt = down_rot(yaw0[a] + f * dyaw[a], radial, tilt.get(a))
                if R0 is not None and R0[2, 2] > -0.7:      # from a non-down pose: blend orientation over the move
                    from scipy.spatial.transform import Rotation as _R, Slerp as _S
                    self._rot_from = {**getattr(self, "_rot_from", {}), a: R0}
                if a in getattr(self, "_rot_from", {}):
                    from scipy.spatial.transform import Rotation as _R, Slerp as _S
                    sl = _S([0, 1], _R.from_matrix([self._rot_from[a], down_rot(yaw0[a] + dyaw[a], radial, tilt.get(a))]))
                    Rt = sl(min(1.0, f * 1.5)).as_matrix()
                q, err = self.ik(a, p, Rt, self.q_cmd[a])
                if err > 0.01:
                    planned[a] = False
                self.q_cmd[a] = q
            self.control_step()
        self._rot_from = {}
        bias = {a: np.zeros(3) for a in goals}
        for _ in range(12):   # settle at the goal, cancelling the steady-state tracking error
            errs = {a: tgt[a][0] - self.tcp(a)[0] for a in goals}
            if max(float(np.linalg.norm(e)) for e in errs.values()) < tol or self.steps >= self.max_steps:
                break
            for a in goals:
                bias[a] = np.clip(bias[a] + 0.7 * errs[a], -0.015, 0.015)
                radial = np.asarray(tgt[a][0][:2]) - self.base_xy(a)
                q, _e = self.ik(a, tgt[a][0] + bias[a], down_rot(yaw0[a] + dyaw[a], radial, tilt.get(a)), self.q_cmd[a])
                self.q_cmd[a] = q
            self.control_step()
        out: dict[str, Any] = {}
        for a in goals:
            pos = self.tcp(a)[0]; err = float(np.linalg.norm(pos - tgt[a][0]))
            out[a] = {"reached": bool(err < max(tol, 0.008)), "planned": planned[a], "eef_pos": [float(x) for x in pos],
                      "error_m": round(err, 4), "steps_used": self.steps}
        return out

    def move_to(self, xyz: Sequence[float], yaw: float | None = None, max_steps: int = 200, tol: float = 0.006,
                arm: str = "right", tilt: float | None = None) -> dict[str, Any]:
        """``tilt``: how far the approach axis leans away from the arm's base (rad; default TILT = 15 deg, 0 = straight down)."""
        if arm not in ARMS:
            raise ValueError("arm must be 'left' or 'right'")
        return self._move({arm: (xyz, yaw)}, max_steps, tol, {arm: tilt})[arm]

    def move_both(self, left_xyz: Sequence[float], right_xyz: Sequence[float], left_yaw: float | None = None,
                  right_yaw: float | None = None, max_steps: int = 200, tol: float = 0.006, left_tilt: float | None = None,
                  right_tilt: float | None = None) -> dict[str, Any]:
        return self._move({"left": (left_xyz, left_yaw), "right": (right_xyz, right_yaw)}, max_steps, tol,
                          {"left": left_tilt, "right": right_tilt})

    def move_delta(self, dxyz: Sequence[float], arm: str = "right", **kw: Any) -> dict[str, Any]:
        return self.move_to(self.tcp(arm)[0] + np.asarray(dxyz, dtype=float), arm=arm, **kw)

    def gripper(self, close: bool, steps: int = 12, arm: str = "right", width: float | None = None) -> dict[str, Any]:
        arms = ARMS if arm == "both" else (arm,)
        for a in arms:
            self.g_cmd[a] = 0.0 if close else (1.0 if width is None else float(np.clip(width / (2 * station.GRIP_MAX), 0, 1)))
        for _ in range(max(1, int(steps))):
            self.control_step()
        return self.state()

    def open_gripper(self, steps: int = 12, arm: str = "right", width: float | None = None) -> dict[str, Any]:
        """Open fully, or to ``width`` metres between the fingers (0-0.094)."""
        return self.gripper(False, steps, arm, width)

    def close_gripper(self, steps: int = 12, arm: str = "right") -> dict[str, Any]:
        return self.gripper(True, steps, arm)

    def wait(self, steps: int = 5) -> dict[str, Any]:
        for _ in range(int(steps)):
            self.control_step()
        return self.state()

    def go_home(self, arm: str = "both", max_steps: int = 120) -> dict[str, Any]:
        """Joint-space move back to the start pose (the arms' folded rest pose)."""
        arms = ARMS if arm == "both" else (arm,)
        q0 = {a: self.q_cmd[a].copy() for a in arms}
        n = max(1, min(int(max_steps), int(max(np.max(np.abs(self.home[a] - q0[a])) for a in arms) / (1.0 * DT_CTRL)) + 1))
        for k in range(1, n + 1):
            for a in arms:
                self.q_cmd[a] = q0[a] + (k / n) * (self.home[a] - q0[a])
            self.control_step()
        for _ in range(6):
            self.control_step()
        return self.state()

    def step_raw(self, action: Sequence[float]) -> dict[str, Any]:
        """One control step of joint targets: [left 6 joints, left gripper 0..1 (1 open), right 6 joints, right gripper]."""
        a = [float(x) for x in action]
        if len(a) != 14:
            raise ValueError("step_raw takes 14 values: left 6 joints, left gripper, right 6 joints, right gripper")
        self.q_cmd["left"] = np.clip(np.array(a[0:6]), self.lo["left"], self.hi["left"])
        self.q_cmd["right"] = np.clip(np.array(a[7:13]), self.lo["right"], self.hi["right"])
        self.g_cmd["left"], self.g_cmd["right"] = float(np.clip(a[6], 0, 1)), float(np.clip(a[13], 0, 1))
        self.control_step()
        return self.state()

    def save_video(self, path: str, fps: int | None = None) -> str | None:
        if not self.frames:
            return None
        import imageio.v2 as imageio

        imageio.mimsave(path, self.frames, fps=fps or max(1, int(round(1 / DT_CTRL / self.record_every))))
        return str(path)

    def close(self) -> None:
        for r in (getattr(self, "renderer", None), getattr(self, "renderer_d", None)):
            with contextlib.suppress(Exception):
                r.close()
