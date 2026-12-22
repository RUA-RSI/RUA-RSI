"""The real SE3 station (through ``robot_real.SE3Robot``) behind the RUA-RSI reality server, for the live stage.

Configured by environment variables (set by ``run_real``):
  RUA_RSI_SE3_IO         "station:<module>:<class>" (SE3's StationIO) or "sim:<scene.xml>:<frames dir>" (a test stand-in)
  RUA_RSI_SE3_TOPCALIB   the overhead camera's calibration (json, as in frames/topdown_t0_calib.json)
  RUA_RSI_SE3_TASK       task.json (task, instruction, max_steps)
  RUA_RSI_SE3_LOG        command log (jsonl)
Success on the real robot is scored by the operator, not here.
"""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
from typing import Any, Sequence

from . import station
from .robot_real import SE3Robot, SimIO


def make_io(spec: str) -> Any:
    kind, _, rest = spec.partition(":")
    if kind == "sim":  # sim:<scene.xml>:<frames dir>[:<success.py>[:<perturb seed>]]
        parts = rest.split(":")
        return SimIO(parts[0], parts[1], int(parts[3]) if len(parts) > 3 and parts[3] else None, parts[2] if len(parts) > 2 and parts[2] else None)
    if kind == "twin":  # twin:<task>[:<frames dir>] -- evaluator-only stand-in built from the whole recording
        from .hidden.twin_io import TwinIO
        parts = rest.split(":")
        return TwinIO(parts[0], 0, parts[1] if len(parts) > 1 else None)
    if kind == "remote":  # remote:<host>:<port>:<key file> -- the station served by station_link on the station PC
        from .station_link import RemoteIO
        host, port, key = rest.split(":", 2)
        return RemoteIO(host, int(port), key)
    if kind == "station":
        mod, _, cls = rest.partition(":")
        return getattr(importlib.import_module(mod), cls)()
    raise ValueError(f"RUA_RSI_SE3_IO must be sim:<scene>:<frames> or station:<module>:<class>, got {spec!r}")


class SE3StationReality:
    def __init__(self) -> None:
        self.task = json.loads(Path(os.environ["RUA_RSI_SE3_TASK"]).read_text())
        top = json.loads(Path(os.environ["RUA_RSI_SE3_TOPCALIB"]).read_text())
        self.robot = SE3Robot(make_io(os.environ["RUA_RSI_SE3_IO"]), top, int(self.task["max_steps"]),
                              log_path=os.environ.get("RUA_RSI_SE3_LOG"))
        self.instruction = self.task["instruction"]

    # robot API (agent key)
    def observe(self) -> dict[str, Any]: return self.robot.observe()
    def state(self) -> dict[str, Any]:
        s = self.robot.state(); s["gripper_command"] = s["right"]["gripper_command"]; return s
    def move_to(self, xyz: Sequence[float], yaw: float | None = None, max_steps: int = 200, tol: float = 0.006, arm: str = "right",
                tilt: float | None = None) -> dict[str, Any]:
        return self.robot.move_to(xyz, yaw, max_steps, tol, arm, tilt)
    def move_both(self, left_xyz: Sequence[float], right_xyz: Sequence[float], left_yaw: float | None = None, right_yaw: float | None = None,
                  max_steps: int = 200, tol: float = 0.006, left_tilt: float | None = None, right_tilt: float | None = None) -> dict[str, Any]:
        return self.robot.move_both(left_xyz, right_xyz, left_yaw, right_yaw, max_steps, tol, left_tilt, right_tilt)
    def move_delta(self, dxyz: Sequence[float], arm: str = "right", **kw: Any) -> dict[str, Any]: return self.robot.move_delta(dxyz, arm=arm, **kw)
    def gripper(self, close: bool, steps: int = 12, arm: str = "right", width: float | None = None) -> dict[str, Any]:
        return self.robot.gripper(close, steps, arm, width)
    def open_gripper(self, steps: int = 12, arm: str = "right", width: float | None = None) -> dict[str, Any]:
        return self.robot.open_gripper(steps, arm, width)
    def close_gripper(self, steps: int = 12, arm: str = "right") -> dict[str, Any]: return self.robot.close_gripper(steps, arm)
    def wait(self, steps: int = 5) -> dict[str, Any]: return self.robot.wait(steps)
    def go_home(self, arm: str = "both", max_steps: int = 120) -> dict[str, Any]: return self.robot.go_home(arm, max_steps)
    def step_raw(self, action: Sequence[float]) -> dict[str, Any]: return self.robot.step_raw(action)

    # evaluator (admin key)
    def success_info(self) -> dict[str, Any]:
        io = self.robot.io
        if getattr(io, "judged", False):  # dry run in a world: its success.py judged every step
            f = io.first_success_step
            out = {"success_any_step": f is not None, "first_success_step": f, "success_at_end": None,
                   "check_error": io.check_error, "note": "dry run, judged by the world's success.py"}
            if hasattr(io, "details"):
                out.update(io.details(), note="dry run on the twin, judged by its check")
            return out
        return {"success_any_step": None, "first_success_step": None, "success_at_end": None, "note": "scored by the operator"}
    def success(self) -> bool: return bool(self.success_info()["success_any_step"])
    def save_video(self, path: str | Path, fps: int = 5) -> str | None:
        if not self.robot.frames:
            return None
        import imageio.v2 as imageio
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(path, self.robot.frames, fps=fps)
        return str(path)
    def debug_ground_truth(self) -> dict[str, Any]: return {}
    def debug_object_boxes(self) -> dict[str, Any]: return {}
    def goal_info(self) -> dict[str, Any]: return {"task": self.task["task"], "instruction": self.instruction}
    def info(self) -> dict[str, Any]:
        return {"suite": "se3_station", "task_id": self.task["task"], "task_name": self.task["task"], "init_index": 0, "seed": 0,
                "instruction": self.instruction, "max_steps": self.robot.max_steps, "img_hw": [station.H, station.W],
                "benchmark": "se3_station"}
    def close(self) -> None:
        if self.robot.log:
            self.robot.log.close()
