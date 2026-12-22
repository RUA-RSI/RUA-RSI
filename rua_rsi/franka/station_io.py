"""The real Franka station for RUA-RSI: the only file the station side needs to adapt.

RUA-RSI drives the robot through a ``StationIO`` with six methods (below). ``RsiStationIO`` implements them on the
station's ``rsi.Robot`` / ``rsi.Gripper`` wrapper as described in the station brief (DROID server over zerorpc,
polymetis). Edit the marked lines if your wrapper's names differ, then check it without moving the robot:

    python -m rua_rsi.franka.run_real check --io station:rua_rsi.franka.station_io:RsiStationIO

and run one live trial with:

    python -m rua_rsi.franka.run_real trial --handover tasks/cube_bowl \\
        --io station:rua_rsi.franka.station_io:RsiStationIO --backend codex --auth subscription

Conventions RUA-RSI expects (those of the brief):
- ``ee_pose``: the flange (fr3_link8) pose in the robot base frame, [x, y, z, rx, ry, rz], metres and extrinsic XYZ Euler
  angles in radians (SciPy "xyz"); +x forward, +y left, +z up, the table top at z = 0.
- ``gripper``: 0 = open .. 1 = closed.
- ``images()``: RGB uint8 arrays, the same resolution and intrinsics as in ``assets/station.json`` (1920x1080 as the task
  frames, or set ``image_width`` / ``native`` there to what you stream).
"""

from __future__ import annotations

import os
import time
from typing import Any, Sequence

import numpy as np


class RsiStationIO:
    def __init__(self) -> None:
        import rsi   # the station's wrapper; adapt here if it is created differently

        self.robot = rsi.Robot()                       # ADAPT: e.g. rsi.Robot(host=os.environ["FRANKA_NUC"])
        self.grip = getattr(self.robot, "gripper", None) or rsi.Gripper()

    # -- state -----------------------------------------------------------------------------------------------
    def read(self) -> dict[str, Any]:
        s = self.robot.state()                         # ADAPT the keys below to what state() returns
        return {"q": [float(x) for x in s["joint_positions"]],
                "ee_pose": [float(x) for x in s["ee_pose"]],
                "gripper": float(s["gripper_position"])}

    # -- motion (all blocking) ---------------------------------------------------------------------------------
    def move_pose(self, pose: Sequence[float]) -> dict[str, Any]:
        try:
            self.robot.move_pose([float(x) for x in pose])
        except Exception as exc:   # the server rejects poses below the table floor or out of reach
            return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        return {"ok": True}

    def move_joints(self, q: Sequence[float]) -> dict[str, Any]:
        self.robot.move_joints([float(x) for x in q])
        return {"ok": True}

    def gripper(self, close: bool) -> dict[str, Any]:
        (self.grip.close if close else self.grip.open)()
        time.sleep(float(os.environ.get("RUA_RSI_FRANKA_GRIP_S", "1.0")))   # non-blocking on the station: wait for it
        return {"ok": True}

    def wait(self, seconds: float) -> None:
        time.sleep(float(seconds))

    # -- cameras -----------------------------------------------------------------------------------------------
    def images(self) -> dict[str, np.ndarray]:
        obs = self.robot.observe()                     # ADAPT: the two camera images (RGB, HxWx3 uint8)
        return {"side": np.asarray(obs["side_rgb"]), "wrist": np.asarray(obs["wrist_rgb"])}

    def close(self) -> None:
        for x in (self.robot, self.grip):
            c = getattr(x, "close", None)
            if c:
                try:
                    c()
                except Exception:  # noqa: BLE001
                    pass
