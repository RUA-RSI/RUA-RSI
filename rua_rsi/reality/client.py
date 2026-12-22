"""Client side of the reality server. ``RobotClient`` is the ``robot`` object a policy receives."""

from __future__ import annotations

from multiprocessing.connection import Client
from typing import Any, Sequence

import numpy as np

from ..perception import pixel_to_world_from_maps, world_to_pixel


class RealityError(RuntimeError):
    pass


class BudgetExceeded(RealityError):
    pass


class _Conn:
    def __init__(self, address: str, authkey: bytes) -> None:
        self._c = Client(address, family="AF_UNIX", authkey=authkey)

    def call(self, method: str, *args: Any, **kwargs: Any) -> Any:
        self._c.send({"method": method, "args": list(args), "kwargs": kwargs})
        resp = self._c.recv()
        if resp.get("ok"):
            return resp.get("result")
        if resp.get("kind") == "budget":
            raise BudgetExceeded(resp.get("error"))
        raise RealityError(resp.get("error"))

    def close(self) -> None:
        self._c.close()


class RobotClient:
    """The robot API a policy sees. All positions are in the world frame, metres.

    Methods
    -------
    observe() -> dict          cameras {"agentview","wrist"} -> {"rgb","depth","calib"}, plus "state"
    state() -> dict            eef_pos, eef_quat_xyzw, gripper_opening_m, steps_used, steps_left
    move_to(xyz, yaw=None)     servo the gripper to a point (yaw: absolute radians about world z)
    move_delta(dxyz)           relative move
    move_base(forward, left, turn, steps=20)   RoboCasa only: drive the wheeled base (velocities in [-1, 1])
    move_base_by(forward_m, left_m, turn_rad)  RoboCasa only: drive the base by a distance / angle (closed loop)
    arm="left" / "right"       two-arm robots only: which arm move_to / move_delta / grippers / wait act on
    move_both(left_xyz, right_xyz, ...)        two-arm robots only: move both arms at the same time
    open_gripper(), close_gripper(steps=15)
    wait(steps=5)
    step_raw(action7)          [dx,dy,dz,droll,dpitch,dyaw,gripper] in [-1,1] (OSC_POSE)
    pixel_to_world(camera, u, v)   back-project a pixel of the CURRENT frame with its depth
    world_to_pixel(camera, xyz)    project a world point into the CURRENT frame
    """

    def __init__(self, address: str, authkey: bytes, role: str = "agent") -> None:
        if role == "admin":
            address = address + ".admin"
        self._conn = _Conn(address, authkey)

    # robot API
    def observe(self) -> dict[str, Any]:
        return self._conn.call("observe")

    def state(self) -> dict[str, Any]:
        return self._conn.call("state")

    def instruction(self) -> str:
        return self._conn.call("info_public")["instruction"]

    def move_to(self, xyz: Sequence[float], yaw: float | None = None, max_steps: int = 120, tol: float = 0.006,
                arm: str | None = None, **kw: Any) -> dict[str, Any]:
        if arm is not None:  # two-arm scenes only; one-arm servers never receive it
            kw["arm"] = arm
        return self._conn.call("move_to", [float(x) for x in xyz], yaw=yaw, max_steps=max_steps, tol=tol, **kw)

    def move_delta(self, dxyz: Sequence[float], **kw: Any) -> dict[str, Any]:
        if "arm" in kw and kw["arm"] is None:
            kw.pop("arm")
        return self._conn.call("move_delta", [float(x) for x in dxyz], **kw)

    def move_both(self, left_xyz: Sequence[float], right_xyz: Sequence[float], left_yaw: float | None = None,
                  right_yaw: float | None = None, max_steps: int = 120, tol: float = 0.006, **kw: Any) -> dict[str, Any]:
        return self._conn.call("move_both", [float(x) for x in left_xyz], [float(x) for x in right_xyz], left_yaw=left_yaw,
                               right_yaw=right_yaw, max_steps=max_steps, tol=tol, **kw)

    def move_base(self, forward: float = 0.0, left: float = 0.0, turn: float = 0.0, steps: int = 20) -> dict[str, Any]:
        return self._conn.call("move_base", float(forward), float(left), float(turn), int(steps))

    def move_base_by(self, forward_m: float = 0.0, left_m: float = 0.0, turn_rad: float = 0.0, max_steps: int = 150,
                     tol_m: float = 0.015, tol_rad: float = 0.03) -> dict[str, Any]:
        return self._conn.call("move_base_by", float(forward_m), float(left_m), float(turn_rad), int(max_steps), float(tol_m),
                               float(tol_rad))

    def open_gripper(self, steps: int = 15, arm: str | None = None, width: float | None = None) -> dict[str, Any]:
        kw: dict[str, Any] = {} if arm is None else {"arm": arm}
        if width is not None:  # SE3 station: open to this many metres between the fingers
            kw["width"] = float(width)
        return self._conn.call("open_gripper", steps, **kw)

    def close_gripper(self, steps: int = 15, arm: str | None = None) -> dict[str, Any]:
        return self._conn.call("close_gripper", steps) if arm is None else self._conn.call("close_gripper", steps, arm=arm)

    def go_home(self, arm: str = "both", max_steps: int = 120) -> dict[str, Any]:
        return self._conn.call("go_home", arm=arm, max_steps=int(max_steps))

    def wait(self, steps: int = 5) -> dict[str, Any]:
        return self._conn.call("wait", steps)

    def step_raw(self, action: Sequence[float]) -> dict[str, Any]:
        return self._conn.call("step_raw", [float(x) for x in action])

    # Franka station only
    def move_pose(self, pose: Sequence[float], max_steps: int = 400) -> dict[str, Any]:
        return self._conn.call("move_pose", [float(x) for x in pose], max_steps=int(max_steps))

    def move_joints(self, q: Sequence[float], max_steps: int = 400) -> dict[str, Any]:
        return self._conn.call("move_joints", [float(x) for x in q], max_steps=int(max_steps))

    def home(self) -> dict[str, Any]:
        return self._conn.call("home")

    def set_camera_pose(self, camera: str, pos: Sequence[float], rot: Any) -> dict[str, Any]:
        return self._conn.call("set_camera_pose", camera, [float(x) for x in pos], np.asarray(rot, dtype=float).reshape(3, 3).tolist())

    def fit_camera_pose(self, camera: str, uv: Sequence[Sequence[float]], xyz: Sequence[Sequence[float]],
                        guess: dict[str, Any] | None = None) -> dict[str, Any]:
        """Camera pose from >= 4 pixel <-> world point pairs, with this camera's intrinsics (computed here, no motion)."""
        from ..franka.geom import fit_pose
        c = self.observe()["cameras"][camera]["calib"]
        return fit_pose(c, uv, xyz, guess)

    def pixel_to_world(self, camera: str, u: float, v: float) -> np.ndarray:
        cam = self.observe()["cameras"][camera]
        return pixel_to_world_from_maps(cam["calib"], cam["depth"], u, v)

    def pixel_to_plane(self, camera: str, u: float, v: float, z: float) -> list[float]:
        """SE3 station: world point where the ray through pixel (u, v) of the camera's current frame meets the plane at height z."""
        from ..se3.geom import ray_plane
        c = self.observe()["cameras"][camera]["calib"]
        if c.get("pos") is None:
            raise ValueError(f"the {camera} camera's pose is unknown: set it with robot.set_camera_pose")
        return ray_plane(c, u, v, z)

    def world_to_pixel(self, camera: str, xyz: Sequence[float]) -> tuple[float, float, float]:
        cam = self.observe()["cameras"][camera]
        return world_to_pixel(cam["calib"], xyz)

    # admin only (the evaluator connects with the admin key)
    def _admin(self, method: str, *args: Any, **kwargs: Any) -> Any:
        return self._conn.call(method, *args, **kwargs)

    def close(self) -> None:
        self._conn.close()
