"""The robot API of the Franka station, the same in the agent's world and on the real robot.

``FrankaRobot(io, cfg)`` turns a station interface into the API the agent's skills call (``robot_api_franka.md``):
tool-point moves with the gripper pointing down, flange poses, joints, the binary gripper, both cameras with their
calibration, and a step budget (one step = 0.05 s of robot motion). ``io`` is either ``sim.SimIO`` (the agent's world)
or a ``StationIO`` on the real robot (``station_io.py``), which has these methods:

    read()            -> {"q": 7 joint angles (rad), "ee_pose": flange [x, y, z, rx, ry, rz] (m, extrinsic xyz rad),
                          "gripper": 0 open .. 1 closed}
    move_pose(pose6)  -> blocking flange move (IK on the station); may return {"ok": False, "error": ...} or raise
    move_joints(q7)   -> blocking joint move
    gripper(close)    -> close (force-controlled grasp) or open fully; returns when done
    wait(seconds)
    images()          -> {"side": HxWx3 uint8 RGB, "wrist": HxWx3 uint8 RGB}
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import station


class SafetyStop(RuntimeError):
    """A command that would leave the workspace or go through the table; nothing was sent."""


class StepBudgetExceeded(RuntimeError):
    pass


def _resize(img: np.ndarray, w: int, h: int) -> np.ndarray:
    img = np.asarray(img)
    if img.shape[1] == w and img.shape[0] == h:
        return img.astype(np.uint8)
    from PIL import Image
    return np.asarray(Image.fromarray(img.astype(np.uint8)).resize((w, h), Image.BILINEAR))


class FrankaRobot:
    def __init__(self, io: Any, cfg: dict[str, Any] | None = None, max_steps: int = 12000, log_path: str | Path | None = None,
                 side_pose: dict[str, Any] | None = None, real: bool = False) -> None:
        self.io = io
        self.cfg = cfg or station.load_config()
        self.max_steps = int(max_steps)
        self.steps = 0
        self.real = real
        self.h = float(self.cfg["hand_yaw_offset_rad"])
        self.tcp = float(self.cfg["tcp_offset_m"])
        sp = side_pose if side_pose is not None else self.cfg["cameras"]["side"].get("pose")
        self.side = None if sp is None else {"pos": station.pose_pos(sp), "rot": station.pose_rot(sp).tolist(),
                                             "source": "station config" if side_pose is None else "given"}
        m = self.cfg["cameras"]["wrist"]["mount_in_hand"]
        self.mount = {"pos": station.pose_pos(m), "rot": station.pose_rot(m).tolist(), "source": "station config"}
        self.g_cmd = 0.0
        self.log = open(log_path, "a") if log_path else None
        self.last_images: dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------ bookkeeping
    def _clock(self) -> float:
        t = getattr(self.io, "time_s", None)
        return float(t()) if t else time.time()

    def _charge(self, t0: float) -> int:
        n = max(1, int(math.ceil((self._clock() - t0) / station.CONTROL_DT - 1e-6)))
        self.steps += n
        return n

    def _check_budget(self) -> None:
        if self.steps >= self.max_steps:
            raise StepBudgetExceeded(f"step budget of {self.max_steps} used up")

    def _log(self, **kw: Any) -> None:
        if self.log:
            self.log.write(json.dumps({"t": time.time(), "step": self.steps, **kw}, default=str) + "\n"); self.log.flush()

    # ------------------------------------------------------------------ geometry
    def _flange(self) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
        r = self.io.read()
        p = np.asarray(r["ee_pose"][:3], dtype=float)
        R = station.euler_xyz_to_R(r["ee_pose"][3:6])
        return p, R, r

    def _hand_R(self, R_flange: np.ndarray) -> np.ndarray:
        return R_flange @ station.rotz(self.h)

    def _tcp_of(self, p: np.ndarray, R: np.ndarray) -> np.ndarray:
        return p + R @ np.array([0.0, 0.0, self.tcp])

    def _yaw_of(self, R_flange: np.ndarray) -> float:
        y = self._hand_R(R_flange)[:, 1]
        a = math.atan2(y[1], y[0])
        return (a + math.pi / 2) % math.pi - math.pi / 2

    J7_LIMIT = 2.85   # the FR3's last joint turns within +-3.05 rad; keep a margin

    def _flange_target(self, xyz: Sequence[float], yaw: float, R_now: np.ndarray, q7: float | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Flange pose for the tool point at ``xyz``, pointing down, fingers along ``yaw``. Of the two equivalent hand
        orientations (yaw, yaw + pi) it takes the one that turns the wrist less, unless that would take the last joint
        past its limit (pointing down, turning the flange by d about base z turns joint 7 by -d)."""
        cands = []
        for y in (yaw, yaw + math.pi):
            Rf = station.down_hand_R(y) @ station.rotz(-self.h)
            d = math.atan2(Rf[1, 0], Rf[0, 0]) - math.atan2(R_now[1, 0], R_now[0, 0])
            d = (d + math.pi) % (2 * math.pi) - math.pi
            cost = abs(d)
            if q7 is not None and abs(q7 - d) > self.J7_LIMIT:
                cost += 100.0
            cands.append((cost, Rf))
        Rf = min(cands, key=lambda c: c[0])[1]
        p = np.asarray(xyz, dtype=float) - Rf @ np.array([0.0, 0.0, self.tcp])
        return p, Rf

    def _check_workspace(self, tcp: Sequence[float]) -> None:
        ws = self.cfg["workspace"]
        for i, k in enumerate("xyz"):
            lo, hi = ws[k]
            if not lo - 1e-9 <= float(tcp[i]) <= hi + 1e-9:
                raise SafetyStop(f"tool point {k} = {float(tcp[i]):.3f} is outside the workspace {k} in [{lo}, {hi}]; nothing was sent")

    # ------------------------------------------------------------------ robot API
    def state(self) -> dict[str, Any]:
        p, R, r = self._flange()
        tcp = self._tcp_of(p, R)
        g = float(r["gripper"])
        return {"eef_pos": [round(float(x), 5) for x in tcp], "yaw": round(self._yaw_of(R), 4),
                "pointing_down": bool(self._hand_R(R)[2, 2] < -0.97),
                "flange_pose": [round(float(x), 5) for x in r["ee_pose"]],
                "joints": [round(float(x), 4) for x in r["q"]], "gripper": round(g, 3),
                "gripper_opening_m": round(float(self.cfg.get("gripper_max_opening_m", 0.08)) * (1 - g), 4),
                "gripper_command": self.g_cmd, "steps_used": self.steps, "steps_left": self.max_steps - self.steps}

    def calib(self, cam: str) -> dict[str, Any]:
        if cam == "side":
            if self.side is None:
                return station.calib(self.cfg, "side", None, None, "side camera pose unknown: set it with robot.set_camera_pose('side', pos, rot)")
            return station.calib(self.cfg, "side", self.side["pos"], self.side["rot"], f"side camera pose ({self.side['source']})")
        p, R, _ = self._flange()
        Rh = self._hand_R(R)
        pos = p + Rh @ np.asarray(self.mount["pos"])
        rot = Rh @ np.asarray(self.mount["rot"])
        return station.calib(self.cfg, "wrist", pos, rot, f"wrist camera: flange pose x hand-eye mount ({self.mount['source']})")

    def observe(self) -> dict[str, Any]:
        imgs = self.io.images()
        cams = {}
        for c in station.CAMERAS:
            k = station.intrinsics(self.cfg, c)
            rgb = _resize(imgs[c], k["width"], k["height"])
            self.last_images[c] = rgb
            cams[c] = {"rgb": rgb, "depth": np.full((k["height"], k["width"]), np.nan, dtype=np.float32), "calib": self.calib(c)}
        return {"state": self.state(), "cameras": cams}

    def set_camera_pose(self, camera: str, pos: Sequence[float], rot: Any) -> dict[str, Any]:
        """``side``: its pose in the base frame. ``wrist``: its mount in the HAND frame. ``rot`` in MuJoCo's camera convention."""
        R = np.asarray(rot, dtype=float).reshape(3, 3)
        u, _, vt = np.linalg.svd(R)
        R = u @ vt                                   # nearest rotation
        entry = {"pos": [float(x) for x in pos], "rot": R.tolist(), "source": "set by the agent"}
        if camera == "side":
            self.side = entry
        elif camera == "wrist":
            self.mount = entry
        else:
            raise ValueError("camera must be 'side' or 'wrist'")
        self._log(cmd="set_camera_pose", camera=camera, pose=entry)
        return {"camera": camera, **entry}

    def move_pose(self, pose: Sequence[float], max_steps: int = 400) -> dict[str, Any]:
        self._check_budget()
        pose = [float(x) for x in pose]
        R = station.euler_xyz_to_R(pose[3:6])
        tcp = self._tcp_of(np.asarray(pose[:3]), R)
        self._check_workspace(tcp)
        floor = float(self.cfg.get("floor_z_m", 0.008))
        if tcp[2] < floor:
            raise SafetyStop(f"tool point z = {tcp[2]:.3f} below the table floor {floor}; nothing was sent")
        t0 = self._clock()
        rep = self.io.move_pose(pose) or {"ok": True}
        used = self._charge(t0)
        p, Rn, _ = self._flange()
        err = float(np.linalg.norm(p - np.asarray(pose[:3])))
        out = {"ok": bool(rep.get("ok", True)), "error_m": round(err, 4), "steps_used": used,
               "eef_pos": [round(float(x), 4) for x in self._tcp_of(p, Rn)]}
        if not rep.get("ok", True):
            out["rejected"] = rep.get("error", "rejected by the station")
        self._log(cmd="move_pose", pose=pose, result=out)
        return out

    def move_to(self, xyz: Sequence[float], yaw: float | None = None, max_steps: int = 200, tol: float = 0.006,
                segment_m: float | None = None) -> dict[str, Any]:
        """Tool point to ``xyz`` with the gripper pointing down, fingers closing along ``yaw`` (None: keep the current one).
        ``segment_m``: split the move into straight pieces of at most this length (a single move follows a joint-space
        path that can bow a few cm away from the straight line)."""
        self._check_budget()
        xyz = [float(x) for x in xyz]
        floor = float(self.cfg.get("floor_z_m", 0.008))
        clamped = xyz[2] < floor
        if clamped:
            xyz[2] = floor
        self._check_workspace(xyz)
        p, R, r = self._flange()
        start = self._tcp_of(p, R)
        if yaw is None:
            yaw = self._yaw_of(R)
        n = 1
        if segment_m:
            n = max(1, int(math.ceil(float(np.linalg.norm(np.asarray(xyz) - start)) / float(segment_m))))
        used, rejected = 0, None
        for i in range(1, n + 1):
            wp = start + (np.asarray(xyz) - start) * (i / n)
            pf, Rf = self._flange_target(wp, float(yaw), R, float(r["q"][6]))
            pose = [float(x) for x in pf] + station.R_to_euler_xyz(Rf)
            t0 = self._clock()
            rep = self.io.move_pose(pose) or {"ok": True}
            used += self._charge(t0)
            if not rep.get("ok", True):
                rejected = rep.get("error", "rejected by the station")
                break
            p, R, r = self._flange()
        tcp = self._tcp_of(p, R)
        err = float(np.linalg.norm(tcp - np.asarray(xyz)))
        out = {"reached": err <= tol and rejected is None, "eef_pos": [round(float(x), 4) for x in tcp], "error_m": round(err, 4),
               "yaw": round(self._yaw_of(R), 4), "steps_used": used}
        if clamped:
            out["clamped_to_floor"] = True
        if rejected:
            out["rejected"] = rejected
        self._log(cmd="move_to", xyz=xyz, yaw=yaw, result=out)
        return out

    def move_delta(self, dxyz: Sequence[float], **kw: Any) -> dict[str, Any]:
        cur = self.state()["eef_pos"]
        return self.move_to([cur[i] + float(dxyz[i]) for i in range(3)], **kw)

    def move_joints(self, q: Sequence[float], max_steps: int = 400) -> dict[str, Any]:
        self._check_budget()
        t0 = self._clock()
        rep = self.io.move_joints([float(x) for x in q]) or {"ok": True}
        used = self._charge(t0)
        st = self.state()
        out = {"ok": bool(rep.get("ok", True)), "joints": st["joints"], "eef_pos": st["eef_pos"], "steps_used": used}
        self._log(cmd="move_joints", q=list(q), result=out)
        return out

    def go_home(self, max_steps: int = 400, **_: Any) -> dict[str, Any]:
        """Open the gripper and move to the home joint pose (as the station's home())."""
        self.open_gripper()
        return self.move_joints(self.cfg["home_q"], max_steps)

    home = go_home

    def gripper(self, close: bool, steps: int = 16) -> dict[str, Any]:
        self._check_budget()
        t0 = self._clock()
        self.io.gripper(bool(close))
        used = self._charge(t0)
        self.g_cmd = 1.0 if close else 0.0
        st = self.state()
        out = {"closed": bool(close), "gripper": st["gripper"], "gripper_opening_m": st["gripper_opening_m"], "steps_used": used}
        if close:
            # the fingers stop on an object: a grasp leaves them apart; fully closed means nothing between them
            out["holding_something"] = st["gripper_opening_m"] > 0.004
        self._log(cmd="gripper", close=close, result=out)
        return out

    def close_gripper(self, steps: int = 16, **_: Any) -> dict[str, Any]:
        return self.gripper(True, steps)

    def open_gripper(self, steps: int = 16, **_: Any) -> dict[str, Any]:
        return self.gripper(False, steps)

    def wait(self, steps: int = 5) -> dict[str, Any]:
        self._check_budget()
        t0 = self._clock()
        self.io.wait(int(steps) * station.CONTROL_DT)
        return {"steps_used": self._charge(t0)}

    def pixel_to_plane(self, camera: str, u: float, v: float, z: float) -> list[float]:
        from ..se3.geom import ray_plane
        c = self.calib(camera)
        if c["pos"] is None:
            raise ValueError(f"{camera} camera pose unknown: set it with robot.set_camera_pose")
        return ray_plane(c, u, v, z)

    def world_to_pixel(self, camera: str, xyz: Sequence[float]) -> tuple[float, float, float]:
        from ..perception import world_to_pixel
        c = self.calib(camera)
        if c["pos"] is None:
            raise ValueError(f"{camera} camera pose unknown: set it with robot.set_camera_pose")
        return world_to_pixel(c, xyz)

    def fit_camera_pose(self, camera: str, uv: Sequence[Sequence[float]], xyz: Sequence[Sequence[float]],
                        guess: dict[str, Any] | None = None) -> dict[str, Any]:
        from .geom import fit_pose
        return fit_pose(station.intrinsics(self.cfg, camera), uv, xyz, guess)
