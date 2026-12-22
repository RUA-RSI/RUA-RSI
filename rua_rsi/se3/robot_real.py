"""The RUA-RSI robot API on the real SE3 bimanual YAM station.

The agent's scripts call the same robot API they used in their own world (``robot_api.md``): ``observe``, ``state``,
``move_to``, ``move_both``, ``move_delta``, ``open_gripper(width=)``, ``close_gripper``, ``go_home``, ``wait``, ``step_raw``,
``pixel_to_plane``, ``world_to_pixel``. This module turns those calls into joint-position targets for the station, with
the same straight-line Cartesian controller and damped least-squares IK (on i2rt's YAM station model) as the agent's world,
plus safety limits. The station itself is reached through a small I/O interface (``StationIO``) that SE3 implements on top
of its own SDK; ``SimIO`` (an agent-built world in MuJoCo) stands in for it in tests.

Control: one control step = 0.05 s (20 Hz). Every step sends one joint target per arm (``StationIO.command``, which
interpolates to it over the step at the station's own rate, 100 Hz) and then reads the joints back.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Protocol, Sequence

import mujoco
import numpy as np

from ..perception import make_calib, world_to_pixel
from . import station
from .geom import ray_plane

DT = 0.05
VMAX = 0.20                     # tool speed in straight-line moves (m/s)
WMAX = 2.0                      # rad/s about the vertical
TILT = math.radians(15.0)
STALL_GAP = 0.008               # commanded minus measured tool point when stalled against contact (m)
ARMS = station.ARMS
FLIP = np.diag([1.0, -1.0, -1.0])

# safety envelope (world frame, metres / radians); the station's own safety layer stays in force on top of these
SAFETY = {
    "workspace": {"x": (0.05, 0.70), "y": (-0.95, 0.35), "z": (0.012, 0.45)},   # tool point; moves aim no lower than z[0]
    "hard_floor_m": 0.008,             # no command ever puts the tool point lower (the fingertips reach ~6 mm below it)
    "max_joint_step_rad": 0.12,        # per 0.05 s control step (2.4 rad/s, about the operator's peak speed in the recordings);
                                       # a larger joint change is spread over several control steps, never sent at once
    "min_arm_separation_m": 0.10,      # between the two tool points
}


class SafetyStop(RuntimeError):
    pass


try:  # the reality server reports this one to the agent as "budget exhausted"
    from ..reality.libero_env import StepBudgetExceeded as _Budget
except Exception:  # noqa: BLE001
    _Budget = RuntimeError


class BudgetExceeded(_Budget):
    pass


class StationIO(Protocol):
    """What the station provides (SE3 implements this on top of its SDK; see station_io_template.py)."""

    def read(self) -> dict[str, Any]:
        """{"left": {"q": [6 joint angles, rad], "g": gripper 0 (closed)..1 (open)}, "right": {...}} - the follower arms."""

    def command(self, targets: dict[str, dict[str, Any]], duration_s: float) -> None:
        """Move both arms to ``{"left": {"q": [...6], "g": 0..1}, "right": {...}}`` over ``duration_s`` (interpolating at the
        station's control rate) and return when the time is up."""

    def images(self) -> dict[str, np.ndarray]:
        """Latest RGB frames, HxWx3 uint8: {"topdown", "wrist_left", "wrist_right"}."""


def down_rot(yaw: float, radial: Sequence[float] | None = None, tilt: float | None = None) -> np.ndarray:
    """Tool frame pointing down (tool +z = approach), leaning ``tilt`` away from the arm along ``radial``; the fingers
    close along world angle ``yaw`` (tool +y). Same as the agent's world."""
    z = np.array([0.0, 0.0, -1.0])
    tilt = TILT if tilt is None else float(tilt)
    if radial is not None and tilt:
        r = np.array([radial[0], radial[1], 0.0]); n = np.linalg.norm(r)
        if n > 1e-6:
            z = math.cos(tilt) * z + math.sin(tilt) * r / n
    x = np.array([math.sin(yaw), -math.cos(yaw), 0.0])
    x = x - np.dot(x, z) * z; x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], axis=1)


class SE3Robot:
    def __init__(self, io: StationIO, topdown_calib: dict[str, Any], max_steps: int = 2400, log_path: str | Path | None = None,
                 record_every: int = 4, safety: dict[str, Any] | None = None, speed: float | None = None,
                 wrist_flip_guard: bool | None = None) -> None:
        self.io, self.max_steps, self.steps = io, int(max_steps), 0
        self.safety = {**SAFETY, **(safety or {})}
        # speed factor (0 < speed <= 1): scales the tool speed of straight-line moves and the joint rate limit; start a new
        # station at 0.3-0.5 (env RUA_RSI_SE3_SPEED) and raise it once the motions look right
        import os
        self.stall_guard = os.environ.get("RUA_RSI_SE3_STALL_GUARD", "1") != "0"
        self.wrist_flip_guard = (os.environ.get("RUA_RSI_SE3_FLIP_GUARD", "1") != "0") if wrist_flip_guard is None else wrist_flip_guard
        self.speed = float(np.clip(float(speed if speed is not None else os.environ.get("RUA_RSI_SE3_SPEED", 1.0)), 0.05, 1.0))
        self.model = mujoco.MjSpec.from_file(str(station.STATION_XML)).compile()
        self.kin = mujoco.MjData(self.model)
        m = self.model
        self.qadr = {a: [m.joint(f"{a}_joint{i}").qposadr[0] for i in range(1, 7)] for a in ARMS}
        self.dadr = {a: [m.joint(f"{a}_joint{i}").dofadr[0] for i in range(1, 7)] for a in ARMS}
        self.gadr = {a: [m.joint(f"{a}_joint{j}").qposadr[0] for j in (7, 8)] for a in ARMS}
        self.site = {a: m.site(f"tcp_{a}").id for a in ARMS}
        self.lo = {a: np.array([m.jnt_range[m.joint(f"{a}_joint{i}").id][0] for i in range(1, 7)]) for a in ARMS}
        self.hi = {a: np.array([m.jnt_range[m.joint(f"{a}_joint{i}").id][1] for i in range(1, 7)]) for a in ARMS}
        self.top = topdown_calib
        self.log = open(log_path, "a") if log_path else None
        self.frames: list[np.ndarray] = []
        self.record_every = record_every
        self._read()
        self.home = {a: self.q[a].copy() for a in ARMS}          # the start pose is home
        self.q_cmd = {a: self.q[a].copy() for a in ARMS}
        self.g_cmd = {a: float(self.g[a]) for a in ARMS}

    # ------------------------------------------------------------------ kinematics
    def _read(self) -> None:
        r = self.io.read()
        self.q = {a: np.asarray(r[a]["q"], dtype=float) for a in ARMS}
        self.g = {a: float(r[a]["g"]) for a in ARMS}
        self._fk(self.q, self.g)

    def _fk(self, q: dict[str, np.ndarray], g: dict[str, float] | None = None) -> None:
        d = self.kin
        for a in ARMS:
            d.qpos[self.qadr[a]] = q[a]
            if g is not None:
                d.qpos[self.gadr[a]] = float(np.clip(g[a], 0, 1)) * station.GRIP_MAX
        mujoco.mj_kinematics(self.model, d)

    def tcp(self, arm: str) -> tuple[np.ndarray, np.ndarray]:
        self._fk(self.q, self.g)
        sid = self.site[arm]
        return self.kin.site_xpos[sid].copy(), self.kin.site_xmat[sid].reshape(3, 3).copy()

    def base_xy(self, arm: str) -> np.ndarray:
        return np.array([0.0, 0.0 if arm == "left" else -0.61])

    def yaw_of(self, arm: str) -> float:
        _, R = self.tcp(arm)
        return float(math.atan2(R[1, 1], R[0, 1]))

    def _down_yaw(self, arm: str) -> float:
        _, R = self.tcp(arm)
        return float(math.atan2(R[1, 1], R[0, 1])) if R[2, 2] < -0.7 else -math.pi / 2

    def _ik1(self, arm: str, pos: Sequence[float], R: np.ndarray, q0: np.ndarray, iters: int) -> tuple[np.ndarray, float, float]:
        m, d = self.model, self.kin
        q = np.array(q0, dtype=float); jacp = np.zeros((3, m.nv)); jacr = np.zeros((3, m.nv))
        sid, dofs = self.site[arm], self.dadr[arm]; err = rerr = 1e9
        for _ in range(iters):
            d.qpos[self.qadr[arm]] = q
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            p = d.site_xpos[sid]; Rc = d.site_xmat[sid].reshape(3, 3)
            ep = np.asarray(pos) - p
            er = 0.5 * (np.cross(Rc[:, 0], R[:, 0]) + np.cross(Rc[:, 1], R[:, 1]) + np.cross(Rc[:, 2], R[:, 2]))
            err, rerr = float(np.linalg.norm(ep)), float(np.linalg.norm(er))
            if err < 5e-4 and rerr < 5e-3:
                break
            mujoco.mj_jacSite(m, d, jacp, jacr, sid)
            J = np.vstack([jacp[:, dofs], 0.15 * jacr[:, dofs]]); e = np.concatenate([ep, 0.15 * er])
            dq = J.T @ np.linalg.solve(J @ J.T + 4e-4 * np.eye(6), e)
            q = np.clip(q + np.clip(dq, -0.3, 0.3), self.lo[arm], self.hi[arm])
        return q, err, rerr

    def _ik_branch(self, arm: str, pos: Sequence[float], R: np.ndarray, q0: np.ndarray) -> tuple[np.ndarray, float, float]:
        q, err, rerr = self._ik1(arm, pos, R, q0, 80)
        if err > 0.004 or rerr > 0.15:
            dxy = np.asarray(pos)[:2] - self.base_xy(arm)
            seed = np.array([math.atan2(dxy[1], dxy[0]), 2.2, 1.9, -1.0, 0.0, float(q0[5])])
            q2, e2, r2 = self._ik1(arm, pos, R, seed, 150)
            if e2 + 0.02 * r2 < err + 0.02 * rerr:
                q, err, rerr = q2, e2, r2
        return q, err, rerr

    def ik(self, arm: str, pos: Sequence[float], R: np.ndarray, q0: np.ndarray) -> tuple[np.ndarray, float]:
        """IK for a tool pose. The parallel gripper is symmetric, so the pose turned half a turn about the tool axis grips the
        same way: with ``wrist_flip_guard`` both are solved and the one nearer the current joints wins. This stops the wrist
        spinning half a turn (or pressing against joint 6's limit) between moves; the wrist camera may then look from the
        other side of the gripper than in the agent's world."""
        cands = [self._ik_branch(arm, pos, R, q0)]
        if self.wrist_flip_guard:
            cands.append(self._ik_branch(arm, pos, R @ np.diag([-1.0, -1.0, 1.0]), q0))
        q, err, _r = min(cands, key=lambda c: c[1] + 0.02 * c[2] + 0.01 * float(np.max(np.abs(c[0] - q0))))
        self._fk(self.q, self.g)
        return q, err

    # ------------------------------------------------------------------ safety + one control step
    def _check(self, targets: dict[str, np.ndarray]) -> None:
        sf = self.safety; ws = sf["workspace"]
        tq = {a: targets.get(a, self.q_cmd[a]) for a in ARMS}
        self._fk(tq)
        tcp = {a: self.kin.site_xpos[self.site[a]].copy() for a in ARMS}
        for a in ARMS:
            for i, ax in enumerate("xyz"):
                lo, hi = ws[ax]
                if ax == "z":
                    lo = sf["hard_floor_m"]
                if not (lo <= tcp[a][i] <= hi):
                    raise SafetyStop(f"{a}: tool point {ax} = {tcp[a][i]:.3f} outside the safe workspace [{lo}, {hi}]")
        if np.linalg.norm(tcp["left"] - tcp["right"]) < sf["min_arm_separation_m"]:
            raise SafetyStop(f"the two tool points would come within {sf['min_arm_separation_m']} m of each other")
        self._fk(self.q, self.g)

    def control_step(self, targets: dict[str, np.ndarray] | None = None) -> None:
        """Send joint targets; a change larger than the joint rate limit is spread over several steps (each one checked)."""
        targets = {a: np.clip(np.asarray(v, dtype=float), self.lo[a], self.hi[a]) for a, v in (targets or {}).items()}
        lim = self.safety["max_joint_step_rad"] * self.speed
        span = max([float(np.max(np.abs(v - self.q_cmd[a]))) for a, v in targets.items()] + [0.0])
        k = max(1, int(math.ceil(span / lim - 1e-9)))
        q0 = {a: self.q_cmd[a].copy() for a in targets}
        for i in range(1, k + 1):
            self._step_once({a: q0[a] + (i / k) * (v - q0[a]) for a, v in targets.items()})

    def _step_once(self, targets: dict[str, np.ndarray]) -> None:
        if self.steps >= self.max_steps:
            raise BudgetExceeded(f"step budget of {self.max_steps} exhausted")
        self._check(targets)
        for a, v in targets.items():
            self.q_cmd[a] = v
        self.io.command({a: {"q": self.q_cmd[a].tolist(), "g": float(np.clip(self.g_cmd[a], 0, 1))} for a in ARMS}, DT)
        self.steps += 1
        self._read()
        if self.log:
            self.log.write(json.dumps({"t": time.time(), "step": self.steps, "cmd": {a: [round(x, 4) for x in self.q_cmd[a]] for a in ARMS},
                                       "g_cmd": self.g_cmd, "q": {a: [round(x, 4) for x in self.q[a]] for a in ARMS}, "g": self.g}) + "\n")
        if self.record_every and self.steps % self.record_every == 0:
            with __import__("contextlib").suppress(Exception):
                imgs = self.io.images()   # the three cameras side by side, at half size: topdown | wrist_left | wrist_right
                self.frames.append(np.concatenate([np.asarray(imgs[c])[::2, ::2] for c in station.CAMERAS], 1))

    # ------------------------------------------------------------------ robot API
    def calib(self, cam: str) -> dict[str, Any]:
        if cam == "topdown":
            return self.top
        self._fk(self.q, self.g)
        b = self.kin.body("left_camera" if cam == "wrist_left" else "right_camera")
        return make_calib(station.W, station.H, station.FOVY, b.xpos.copy(), b.xmat.reshape(3, 3) @ FLIP)

    def state(self) -> dict[str, Any]:
        out: dict[str, Any] = {"steps_used": self.steps, "steps_left": self.max_steps - self.steps}
        for a in ARMS:
            p, R = self.tcp(a)
            w = np.zeros(4); mujoco.mju_mat2Quat(w, R.reshape(-1))
            out[a] = {"eef_pos": [float(x) for x in p], "eef_quat_wxyz": [float(x) for x in w], "yaw": self.yaw_of(a),
                      "joints": [float(x) for x in self.q[a]], "gripper_opening": round(float(2 * self.g[a] * station.GRIP_MAX), 4),
                      "gripper_command": "closed" if self.g_cmd[a] < 0.5 else "open", "gripper_target": float(self.g_cmd[a])}
        out.update({"eef_pos": out["right"]["eef_pos"], "gripper_command": out["right"]["gripper_command"],
                    "gripper_opening_m": out["right"]["gripper_opening"]})
        return out

    def observe(self) -> dict[str, Any]:
        imgs = self.io.images()
        nan = np.full((station.H, station.W), np.nan, np.float32)
        return {"state": self.state(), "cameras": {c: {"rgb": np.asarray(imgs[c], dtype=np.uint8), "depth": nan, "calib": self.calib(c)}
                                                   for c in station.CAMERAS}}

    def world_to_pixel(self, camera: str, xyz: Sequence[float]) -> tuple[float, float, float]:
        return world_to_pixel(self.calib(camera), xyz)

    def pixel_to_plane(self, camera: str, u: float, v: float, z: float) -> list[float]:
        return ray_plane(self.calib(camera), u, v, z)

    def _move(self, goals: dict[str, tuple[Sequence[float], float | None]], max_steps: int, tol: float,
              tilt: dict[str, float | None] | None = None) -> dict[str, Any]:
        tilt = tilt or {}
        start = {a: self.tcp(a)[0] for a in goals}
        yaw0 = {a: self._down_yaw(a) for a in goals}
        tgt = {a: (np.asarray(x, dtype=float).copy(), yaw0[a] if y is None else float(y)) for a, (x, y) in goals.items()}
        floor = self.safety["workspace"]["z"][0]
        clamped = {a: bool(tgt[a][0][2] < floor) for a in goals}
        for a in goals:   # never aim the tool point below the floor of the safe workspace: aim at the floor instead
            tgt[a][0][2] = max(float(tgt[a][0][2]), floor)
        dyaw = {a: (tgt[a][1] - yaw0[a] + math.pi / 2) % math.pi - math.pi / 2 for a in goals}
        rot0 = {a: self.tcp(a)[1] for a in goals}
        n = 1
        for a in goals:
            n = max(n, int(math.ceil(np.linalg.norm(tgt[a][0] - start[a]) / (VMAX * self.speed * DT))),
                    int(math.ceil(abs(dyaw[a]) / (WMAX * self.speed * DT))))
        n = min(n, int(max_steps))
        planned = {a: True for a in goals}
        blocked = {a: False for a in goals}      # stalled against something: stop pushing (bounds the contact force)
        f_arm = {a: 0.0 for a in goals}
        hist: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {a: [] for a in goals}
        from scipy.spatial.transform import Rotation as _R, Slerp as _S
        for k in range(1, n + 1):
            f = k / n; targets = {}
            for a in goals:
                if blocked[a]:
                    continue
                f_arm[a] = f
                p = start[a] + f * (tgt[a][0] - start[a])
                radial = np.asarray(tgt[a][0][:2]) - self.base_xy(a)
                Rt = down_rot(yaw0[a] + f * dyaw[a], radial, tilt.get(a))
                if rot0[a][2, 2] > -0.7:   # from a non-down pose: blend the orientation over the move
                    Rt = _S([0, 1], _R.from_matrix([rot0[a], down_rot(yaw0[a] + dyaw[a], radial, tilt.get(a))]))(min(1.0, f * 1.5)).as_matrix()
                q, err = self.ik(a, p, Rt, self.q_cmd[a])
                if err > 0.01:
                    planned[a] = False
                targets[a] = q
            if not targets:
                break
            self.control_step(targets)
            for a in targets:
                if self.stall_guard and self._stalled(a, hist[a]):
                    blocked[a] = True
        bias = {a: np.zeros(3) for a in goals}
        for _ in range(12):   # settle, cancelling the steady-state tracking error
            errs = {a: tgt[a][0] - self.tcp(a)[0] for a in goals if not blocked[a]}
            if not errs or max(float(np.linalg.norm(e)) for e in errs.values()) < tol or self.steps >= self.max_steps:
                break
            targets = {}
            for a in errs:
                bias[a] = np.clip(bias[a] + 0.7 * errs[a], -0.015, 0.015)
                radial = np.asarray(tgt[a][0][:2]) - self.base_xy(a)
                aim = tgt[a][0] + bias[a]; aim[2] = max(float(aim[2]), floor)
                targets[a], _e = self.ik(a, aim, down_rot(yaw0[a] + dyaw[a], radial, tilt.get(a)), self.q_cmd[a])
            self.control_step(targets)
            for a in targets:
                if self.stall_guard and self._stalled(a, hist[a], settle=True):
                    blocked[a] = True
        out = {}
        for a in goals:
            pos = self.tcp(a)[0]; err = float(np.linalg.norm(pos - tgt[a][0]))
            out[a] = {"reached": bool(err < max(tol, 0.008)), "planned": planned[a], "eef_pos": [float(x) for x in pos],
                      "error_m": round(err, 4), "steps_used": self.steps}
            if blocked[a]:
                out[a]["blocked"] = True       # stopped against contact before the target (the pushing was cut off)
            if clamped[a]:
                out[a]["clamped_to_floor"] = floor
        return out

    def _stalled(self, arm: str, hist: list[tuple[np.ndarray, np.ndarray]], settle: bool = False) -> bool:
        """The commanded tool point kept moving while the measured one stopped, with a gap of more than ``STALL_GAP``:
        the tool is pressing on something. On the station this keeps a too-low target (e.g. a button top guessed without
        depth) from turning into a large force."""
        self._fk(self.q_cmd)
        cmd = self.kin.site_xpos[self.site[arm]].copy()
        self._fk(self.q, self.g)
        act = self.kin.site_xpos[self.site[arm]].copy()
        hist.append((cmd, act))
        if len(hist) < 4:
            return False
        (c0, a0), (c1, a1) = hist[-4], hist[-1]
        moved = 0.0 if settle else 0.004   # while settling the command creeps by the bias; a standing gap is enough
        return bool(np.linalg.norm(c1 - c0) >= moved and np.linalg.norm(a1 - a0) < 0.0015 and np.linalg.norm(c1 - a1) > STALL_GAP)

    def move_to(self, xyz: Sequence[float], yaw: float | None = None, max_steps: int = 200, tol: float = 0.006,
                arm: str = "right", tilt: float | None = None) -> dict[str, Any]:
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
        for a in (ARMS if arm == "both" else (arm,)):
            self.g_cmd[a] = 0.0 if close else (1.0 if width is None else float(np.clip(width / (2 * station.GRIP_MAX), 0, 1)))
        for _ in range(max(1, int(steps))):
            self.control_step()
        return self.state()

    def open_gripper(self, steps: int = 12, arm: str = "right", width: float | None = None) -> dict[str, Any]:
        return self.gripper(False, steps, arm, width)

    def close_gripper(self, steps: int = 12, arm: str = "right") -> dict[str, Any]:
        return self.gripper(True, steps, arm)

    def wait(self, steps: int = 5) -> dict[str, Any]:
        for _ in range(int(steps)):
            self.control_step()
        return self.state()

    def go_home(self, arm: str = "both", max_steps: int = 120) -> dict[str, Any]:
        arms = ARMS if arm == "both" else (arm,)
        q0 = {a: self.q_cmd[a].copy() for a in arms}
        span = max(float(np.max(np.abs(self.home[a] - q0[a]))) for a in arms)
        n = max(1, min(int(max_steps), int(math.ceil(span / (1.0 * self.speed * DT)))))
        for k in range(1, n + 1):
            self.control_step({a: q0[a] + (k / n) * (self.home[a] - q0[a]) for a in arms})
        for _ in range(6):
            self.control_step()
        return self.state()

    def step_raw(self, action: Sequence[float]) -> dict[str, Any]:
        a = [float(x) for x in action]
        if len(a) != 14:
            raise ValueError("step_raw takes 14 values: left 6 joints, left gripper, right 6 joints, right gripper")
        self.g_cmd["left"], self.g_cmd["right"] = float(np.clip(a[6], 0, 1)), float(np.clip(a[13], 0, 1))
        self.control_step({"left": np.array(a[0:6]), "right": np.array(a[7:13])})
        return self.state()


class SimIO:
    """StationIO on an agent-built world (MuJoCo), for testing the adapter and the hand-over end to end without the station."""

    def __init__(self, scene_xml: str | Path, frames_dir: str | Path, perturb_seed: int | None = None,
                 check: str | Path | None = None, *, track_final_success: bool = False) -> None:
        from .world import WorldView, _load, make_world

        self.sim = make_world(Path(scene_xml), Path(frames_dir), 10 ** 7, perturb_seed, record_every=0, controller="raw")
        self.first_success_step: int | None = None
        self.last_check_result: bool | None = None
        self.last_check_step: int | None = None
        self.check_error: str | None = None
        self.judged = check is not None
        if check is not None:  # a dry run judged by a world's success.py (this world's or another agent's)
            fn, view = _load(Path(check), "dry_run_success").check, WorldView(self.sim)

            def on_step(s: Any) -> None:
                if self.check_error or (self.first_success_step is not None and not track_final_success):
                    return
                try:
                    self.last_check_result = bool(fn(view))
                    self.last_check_step = s.steps
                    if self.last_check_result and self.first_success_step is None:
                        self.first_success_step = s.steps
                except Exception as exc:  # noqa: BLE001
                    self.check_error = f"{type(exc).__name__}: {exc}"

            self.sim.on_step = on_step

    def read(self) -> dict[str, Any]:
        s = self.sim
        return {a: {"q": [float(x) for x in s.data.qpos[s.qadr[a]]],
                    "g": float(np.mean(s.data.qpos[s.gadr[a]]) / station.GRIP_MAX)} for a in ARMS}

    def command(self, targets: dict[str, dict[str, Any]], duration_s: float) -> None:
        s = self.sim
        for a in ARMS:
            s.q_cmd[a] = np.asarray(targets[a]["q"], dtype=float); s.g_cmd[a] = float(targets[a]["g"])
        for _ in range(max(1, int(round(duration_s / DT)))):
            s.control_step()

    def images(self) -> dict[str, np.ndarray]:
        return {c: self.sim.render(c) for c in station.CAMERAS}
