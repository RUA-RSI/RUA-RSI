"""A simulated Franka station (MuJoCo) behind the same I/O as the real one (``StationIO``, see ``robot.py``).

``FrankaSim`` is the physics: the FR3 under stiff joint position control (the real arm runs a joint-impedance controller
on the NUC), the hand's force-limited fingers, the two cameras, and the agent's objects. ``SimIO`` gives it the station's
interface: ``read()``, ``move_pose()`` (inverse kinematics here; the real station does it on the NUC), ``move_joints()``,
``gripper()``, ``images()`` and ``wait()``.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Sequence

import numpy as np

from . import station

SUBSTEPS = int(round(station.CONTROL_DT / 0.002))   # physics steps per control step


class FrankaSim:
    def __init__(self, cfg: dict[str, Any], scene_xml: str | None, side_pose: dict[str, Any] | None, home_q: Sequence[float] | None = None,
                 record_every: int = 2) -> None:
        import mujoco

        self.cfg = cfg
        self.spec = station.build_spec(cfg, scene_xml, side_pose)
        self.model = self.spec.compile()
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.qadr = [m.joint(f"fr3_joint{i}").qposadr[0] for i in range(1, 8)]
        self.dadr = [m.joint(f"fr3_joint{i}").dofadr[0] for i in range(1, 8)]
        self.lo = np.array([m.jnt_range[m.joint(f"fr3_joint{i}").id][0] for i in range(1, 8)])
        self.hi = np.array([m.jnt_range[m.joint(f"fr3_joint{i}").id][1] for i in range(1, 8)])
        self.fadr = [m.joint("finger_joint1").qposadr[0], m.joint("finger_joint2").qposadr[0]]
        self.flange = m.site("flange").id
        self.tcp_site = m.site("tcp").id
        self.home = np.array(home_q if home_q is not None else cfg["home_q"], dtype=float)
        self.data.qpos[self.qadr] = self.home
        self.data.qpos[self.fadr] = 0.04
        self.data.ctrl[:7] = self.home
        self.data.ctrl[7] = 0.04
        mujoco.mj_forward(m, self.data)
        self.kin = mujoco.MjData(m)          # scratch data for IK
        self.steps = 0                        # control steps simulated (0.05 s each)
        self.on_step: Callable[[Any], None] | None = None
        self.record_every = record_every
        self.frames: list[np.ndarray] = []
        self._renderers: dict[tuple[int, int], Any] = {}
        for _ in range(20):
            self._physics_step()

    # ------------------------------------------------------------------ physics
    def _physics_step(self) -> None:
        import mujoco
        mujoco.mj_step(self.model, self.data, nstep=SUBSTEPS)

    def control_step(self) -> None:
        self._physics_step()
        self.steps += 1
        if self.on_step is not None:
            self.on_step(self)
        if self.record_every and self.steps % self.record_every == 0:
            try:
                k = station.intrinsics(self.cfg, "side")
                a = self.render("side", k["width"] // 2, k["height"] // 2)
                b = self.render("wrist", k["width"] // 2, k["height"] // 2)
                self.frames.append(np.concatenate([a, b], 1))
            except Exception:  # noqa: BLE001
                pass

    def run_joint_path(self, q_to: np.ndarray, duration: float) -> None:
        """Min-jerk joint interpolation from the current command to ``q_to`` over ``duration`` seconds."""
        q_from = np.array(self.data.ctrl[:7])
        n = max(1, int(math.ceil(duration / station.CONTROL_DT)))
        for i in range(1, n + 1):
            s = i / n
            s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
            self.data.ctrl[:7] = q_from + (q_to - q_from) * s
            self.control_step()
        for _ in range(4):   # settle
            self.control_step()

    # ------------------------------------------------------------------ kinematics
    def q(self) -> np.ndarray:
        return np.array(self.data.qpos[self.qadr])

    def flange_pose(self, data: Any = None) -> tuple[np.ndarray, np.ndarray]:
        d = data if data is not None else self.data
        return np.array(d.site_xpos[self.flange]), np.array(d.site_xmat[self.flange]).reshape(3, 3)

    def ik(self, pos: Sequence[float], R: np.ndarray, q0: np.ndarray, iters: int = 150) -> tuple[np.ndarray, float, float]:
        """Damped least squares on the flange pose, within joint limits; returns (q, position error m, angle error rad)."""
        import mujoco

        m, d = self.model, self.kin
        d.qpos[:] = self.data.qpos
        q = np.array(q0, dtype=float)
        target_p, target_R = np.asarray(pos, dtype=float), np.asarray(R, dtype=float)
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        ep = er = 1.0
        for _ in range(iters):
            d.qpos[self.qadr] = q
            mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
            p, Rc = np.array(d.site_xpos[self.flange]), np.array(d.site_xmat[self.flange]).reshape(3, 3)
            dp = target_p - p
            Re = target_R @ Rc.T
            ang = np.array([Re[2, 1] - Re[1, 2], Re[0, 2] - Re[2, 0], Re[1, 0] - Re[0, 1]]) * 0.5
            ep, er = float(np.linalg.norm(dp)), float(np.linalg.norm(ang))
            if ep < 2e-4 and er < 2e-3:
                break
            mujoco.mj_jacSite(m, d, jp, jr, self.flange)
            J = np.vstack([jp[:, self.dadr], jr[:, self.dadr]])
            e = np.concatenate([dp, ang])
            lam = 0.05
            dq = J.T @ np.linalg.solve(J @ J.T + lam ** 2 * np.eye(6), e)
            # null space: stay near the start configuration
            N = np.eye(7) - np.linalg.pinv(J) @ J
            dq += N @ (0.05 * (q0 - q))
            q = np.clip(q + np.clip(dq, -0.3, 0.3), self.lo + 1e-3, self.hi - 1e-3)
        return q, ep, er

    # ------------------------------------------------------------------ rendering
    def _renderer(self, w: int, h: int) -> Any:
        import mujoco
        if (w, h) not in self._renderers:
            self._renderers[(w, h)] = mujoco.Renderer(self.model, h, w)
        return self._renderers[(w, h)]

    def render(self, cam: str, w: int | None = None, h: int | None = None) -> np.ndarray:
        k = station.intrinsics(self.cfg, cam)
        r = self._renderer(w or k["width"], h or k["height"])
        r.update_scene(self.data, camera=cam)
        return r.render().copy()

    def camera_pose(self, cam: str) -> tuple[np.ndarray, np.ndarray]:
        c = self.model.camera(cam).id
        return np.array(self.data.cam_xpos[c]), np.array(self.data.cam_xmat[c]).reshape(3, 3)

    def save_video(self, path: str, fps: int = 10) -> str | None:
        if not self.frames:
            return None
        import imageio.v2 as imageio
        imageio.mimsave(path, self.frames, fps=fps)
        return path

    def close(self) -> None:
        for r in self._renderers.values():
            try:
                r.close()
            except Exception:  # noqa: BLE001
                pass
        self._renderers = {}


class SimIO:
    """The station interface on a simulated station (what ``robot.FrankaRobot`` drives, like the real ``StationIO``)."""

    has_depth = False

    def __init__(self, sim: FrankaSim) -> None:
        self.sim = sim
        self.closing = False

    def read(self) -> dict[str, Any]:
        s = self.sim
        p, R = s.flange_pose()
        opening = float(np.sum(s.data.qpos[s.fadr]))           # metres between the finger carriages
        return {"q": [float(x) for x in s.q()], "ee_pose": [float(x) for x in p] + station.R_to_euler_xyz(R),
                "gripper": float(np.clip(1.0 - opening / 0.08, 0.0, 1.0))}

    def move_pose(self, pose: Sequence[float]) -> dict[str, Any]:
        s = self.sim
        R = station.euler_xyz_to_R(pose[3:6])
        q0 = s.q()
        q, ep, er = s.ik(pose[:3], R, q0)
        if ep > 0.01 or er > 0.05:   # the real IK (DROID on the NUC) rejects poses it cannot reach
            return {"ok": False, "error": f"no IK solution within limits (off by {ep * 100:.1f} cm, {math.degrees(er):.1f} deg)"}
        dq = float(np.max(np.abs(q - q0)))
        dist = float(np.linalg.norm(np.asarray(pose[:3]) - s.flange_pose()[0]))
        duration = max(0.6, dq / 0.8, dist / 0.25)
        s.run_joint_path(q, duration)
        return {"ok": True, "duration_s": round(duration, 2)}

    def move_joints(self, q: Sequence[float]) -> dict[str, Any]:
        s = self.sim
        q = np.clip(np.asarray(q, dtype=float), s.lo, s.hi)
        duration = max(0.6, float(np.max(np.abs(q - s.q()))) / 0.8)
        s.run_joint_path(q, duration)
        return {"ok": True, "duration_s": round(duration, 2)}

    def gripper(self, close: bool) -> dict[str, Any]:
        s = self.sim
        self.closing = bool(close)
        s.data.ctrl[7] = 0.0 if close else 0.04
        for _ in range(16):   # 0.8 s: the hand closes at 0.1 m/s (8 cm in 0.8 s)
            s.control_step()
        return {"ok": True}

    def wait(self, seconds: float) -> None:
        for _ in range(max(1, int(round(seconds / station.CONTROL_DT)))):
            self.sim.control_step()

    def images(self) -> dict[str, np.ndarray]:
        return {c: self.sim.render(c) for c in station.CAMERAS}

    def time_s(self) -> float:
        return self.sim.steps * station.CONTROL_DT

    def close(self) -> None:
        self.sim.close()
