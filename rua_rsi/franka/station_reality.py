"""The Franka station (real, or a simulated stand-in) behind the RUA-RSI reality server, for the live stage.

Configured by environment variables (set by ``rua_rsi.franka.run_real``):
  RUA_RSI_FRANKA_IO       "station:<module>:<Class>"  the real station (a StationIO, see station_io.py)
                           "sim:<folder>[:<perturb seed>]"  a stand-in: the agent-built world in <folder> (scene.xml,
                           cameras.json, success.py), e.g. a hand-over task folder (a dry run of the whole path)
  RUA_RSI_FRANKA_TASK     task.json (task, instruction, max_steps)
  RUA_RSI_FRANKA_STATION  the station config (default: the packaged one)
  RUA_RSI_FRANKA_LOG      command log (jsonl)
Success on the real robot is scored by the operator, not here.
"""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
from typing import Any, Sequence

from . import station


def make_station_io(spec: str) -> Any:
    kind, _, rest = spec.partition(":")
    if kind != "station":
        raise ValueError(f"expected station:<module>:<Class>, got {spec!r}")
    mod, _, cls = rest.partition(":")
    return getattr(importlib.import_module(mod), cls)()


class FrankaStationReality:
    def __init__(self) -> None:
        from .robot import FrankaRobot

        self.task = json.loads(Path(os.environ["RUA_RSI_FRANKA_TASK"]).read_text())
        self.instruction = self.task["instruction"]
        cfg = station.load_config()
        spec = os.environ["RUA_RSI_FRANKA_IO"]
        log = os.environ.get("RUA_RSI_FRANKA_LOG")
        self.sim = None
        self.check = None
        self.first_success_step = None
        self.last_check: bool | None = None
        if spec.startswith("sim:"):
            from .world import WorldView, _load, make_world

            parts = spec[4:].split(":")
            d = Path(parts[0]).resolve()
            seed = int(parts[1]) if len(parts) > 1 and parts[1] else None
            self.robot, self.sim = make_world(d / "scene.xml", json.loads((d / "cameras.json").read_text()),
                                              int(self.task["max_steps"]), seed, cfg)
            if log:
                self.robot.log = open(log, "a")
            if (d / "success.py").exists():
                self.check = _load(d / "success.py", "standin_success").check
                view = WorldView(self.sim)

                def on_step(s: Any) -> None:
                    try:
                        self.last_check = bool(self.check(view))
                        if self.last_check and self.first_success_step is None:
                            self.first_success_step = s.steps
                    except Exception:  # noqa: BLE001
                        self.last_check = None
                self.sim.on_step = on_step
        else:
            self.robot = FrankaRobot(make_station_io(spec), cfg, int(self.task["max_steps"]), log_path=log, real=True)

    # robot API (agent key)
    def observe(self) -> dict[str, Any]: return self.robot.observe()
    def state(self) -> dict[str, Any]: return self.robot.state()
    def move_to(self, xyz: Sequence[float], yaw: float | None = None, max_steps: int = 200, tol: float = 0.006,
                segment_m: float | None = None, **_: Any) -> dict[str, Any]:
        return self.robot.move_to(xyz, yaw, max_steps, tol, segment_m)
    def move_delta(self, dxyz: Sequence[float], **kw: Any) -> dict[str, Any]: return self.robot.move_delta(dxyz, **kw)
    def move_pose(self, pose: Sequence[float], max_steps: int = 400) -> dict[str, Any]: return self.robot.move_pose(pose, max_steps)
    def move_joints(self, q: Sequence[float], max_steps: int = 400) -> dict[str, Any]: return self.robot.move_joints(q, max_steps)
    def go_home(self, *a: Any, **kw: Any) -> dict[str, Any]: return self.robot.go_home()
    def home(self, *a: Any, **kw: Any) -> dict[str, Any]: return self.robot.go_home()
    def gripper(self, close: bool, steps: int = 16, **_: Any) -> dict[str, Any]: return self.robot.gripper(close, steps)
    def open_gripper(self, steps: int = 16, **_: Any) -> dict[str, Any]: return self.robot.open_gripper(steps)
    def close_gripper(self, steps: int = 16, **_: Any) -> dict[str, Any]: return self.robot.close_gripper(steps)
    def wait(self, steps: int = 5, **_: Any) -> dict[str, Any]: return self.robot.wait(steps)
    def set_camera_pose(self, camera: str, pos: Sequence[float], rot: Any) -> dict[str, Any]:
        return self.robot.set_camera_pose(camera, pos, rot)
    def step_raw(self, *a: Any, **kw: Any) -> dict[str, Any]:
        raise ValueError("step_raw is not available on the Franka station; use move_to / move_pose / move_joints")
    def info_public(self) -> dict[str, Any]:
        return {"instruction": self.instruction, "max_steps": int(self.task["max_steps"])}

    # evaluator (admin key)
    def info(self) -> dict[str, Any]:
        return {"benchmark": "franka_station", "task": self.task.get("task"), "instruction": self.instruction,
                "max_steps": int(self.task["max_steps"]), "stand_in": self.sim is not None}
    def success(self) -> bool:
        return bool(self.last_check)
    def success_info(self) -> dict[str, Any]:
        if self.sim is None:
            return {"success": None, "note": "real robot: the operator scores the episode"}
        if self.check is not None:
            from .world import WorldView
            try:
                self.last_check = bool(self.check(WorldView(self.sim)))
            except Exception as exc:  # noqa: BLE001
                return {"success": None, "error": str(exc)}
        return {"success": bool(self.last_check), "success_any_step": self.first_success_step is not None,
                "first_success_step": self.first_success_step}
    def save_video(self, path: str, fps: int = 10) -> str | None:
        return self.sim.save_video(path, fps) if self.sim is not None else None
    def debug_ground_truth(self) -> dict[str, Any]:
        if self.sim is None:
            return {}
        from .world import WorldView
        v = WorldView(self.sim)
        return {n[len("scene_"):]: [round(x, 4) for x in v.body_pos(n)] for n in v.body_names() if n.startswith("scene_")}
    def debug_object_boxes(self) -> dict[str, Any]: return {}
    def goal_info(self) -> dict[str, Any]: return {}
    def max_info(self) -> dict[str, Any]: return {}
    def close(self) -> None:
        close = getattr(self.robot.io, "close", None)
        if close:
            close()
