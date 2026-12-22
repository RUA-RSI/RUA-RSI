"""SE3 station twin as hidden "reality" for RUA-RSI (benchmark ``se3``): images, depth, calibration and
proprioception go to the agent; the scene, the task check and object poses stay here (evaluator only)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .. import station
from . import tasks
from ..sim import BudgetExceeded, SE3Sim


class SE3Reality:
    def __init__(self, task: str = "press_number", seed: int = 0, img_hw: int = 360, max_steps: int | None = None,
                 record_every: int = 2) -> None:
        self.task = tasks.make(task, seed)
        self.task_name, self.seed, self.img_hw = task, int(seed), img_hw
        self.sim = SE3Sim(self.task.add_objects, max_steps=int(max_steps or self.task.max_steps), record_every=record_every,
                          on_step=self.task.update, depth_noise=0.004, seed=seed)
        self.task.bind(self.sim)
        self.instruction = self.task.instruction
        self.max_steps = self.sim.max_steps

    # agent API (the server maps BudgetExceeded to a budget error)
    def observe(self) -> dict[str, Any]: return self.sim.observe()
    def state(self) -> dict[str, Any]:
        st = self.sim.state(); st["gripper_command"] = st["right"]["gripper_command"]; return st
    def move_to(self, xyz: Sequence[float], yaw: float | None = None, max_steps: int = 200, tol: float = 0.006,
                arm: str = "right", tilt: float | None = None) -> dict[str, Any]:
        return self.sim.move_to(xyz, yaw, max_steps, tol, arm, tilt)
    def move_both(self, left_xyz: Sequence[float], right_xyz: Sequence[float], left_yaw: float | None = None,
                  right_yaw: float | None = None, max_steps: int = 200, tol: float = 0.006, left_tilt: float | None = None,
                  right_tilt: float | None = None) -> dict[str, Any]:
        return self.sim.move_both(left_xyz, right_xyz, left_yaw, right_yaw, max_steps, tol, left_tilt, right_tilt)
    def move_delta(self, dxyz: Sequence[float], arm: str = "right", **kw: Any) -> dict[str, Any]:
        return self.sim.move_delta(dxyz, arm=arm, **kw)
    def gripper(self, close: bool, steps: int = 12, arm: str = "right", width: float | None = None) -> dict[str, Any]:
        return self.sim.gripper(close, steps, arm, width)
    def open_gripper(self, steps: int = 12, arm: str = "right", width: float | None = None) -> dict[str, Any]:
        return self.sim.open_gripper(steps, arm, width)
    def close_gripper(self, steps: int = 12, arm: str = "right") -> dict[str, Any]: return self.sim.close_gripper(steps, arm)
    def wait(self, steps: int = 5) -> dict[str, Any]: return self.sim.wait(steps)
    def go_home(self, arm: str = "both", max_steps: int = 120) -> dict[str, Any]: return self.sim.go_home(arm, max_steps)
    def step_raw(self, action: Sequence[float]) -> dict[str, Any]: return self.sim.step_raw(action)

    # evaluator only
    def success(self) -> bool: return self.task.success()
    def success_info(self) -> dict[str, Any]:
        return {"success_any_step": self.task.success(), "first_success_step": self.task.first_success_step,
                "success_at_end": self.task.success(), **self.task.details()}
    def save_video(self, path: str | Path, fps: int | None = None) -> str | None:
        Path(path).parent.mkdir(parents=True, exist_ok=True); return self.sim.save_video(str(path), fps)
    def debug_ground_truth(self) -> dict[str, Any]: return self.task.ground_truth()
    def debug_object_boxes(self) -> dict[str, Any]: return {}
    def goal_info(self) -> dict[str, Any]:
        return {"task": self.task_name, "seed": self.seed, "instruction": self.instruction, **self.task.details()}
    def info(self) -> dict[str, Any]:
        return {"suite": "se3", "task_id": self.task_name, "task_name": self.task_name, "init_index": 0, "seed": self.seed,
                "instruction": self.instruction, "max_steps": self.max_steps, "img_hw": [station.H, station.W], "benchmark": "se3"}
    def close(self) -> None: self.sim.close()
