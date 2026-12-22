"""A reality server backed by an agent-built world: the meta-harness RSI's simulator for live episodes (10-20).

The live agent's interface is the same as on the real scene (``rua_rsi.harness.real_step`` over the reality socket),
but the scene is one of the agent's own worlds: ``world.xml`` built from a training scene's first frames, scored by
the ``success.py`` written for it. No benchmark simulator, asset or ground truth is involved.

A sim task is a folder:
    world.xml (+ assets/)   the world
    success.py              check(sim) -> bool, the success contract
    goal.json               target / destination bodies (for scene changes during the episode)
    task.json               {"instruction": ..., "max_steps": ..., "img_hw": ...}

The episode seed sets the domain randomization: seed 0 is the nominal world; seed s > 0 shifts every free object by
1-2 cm and moves the target (even s) or the destination (odd s) by 3-6 cm when the gripper first comes within
12-20 cm of it; s % 3 == 1 adds image and depth noise and s % 3 == 2 changes the light level once the episode is under
way (both after the first frames). Seeds >= 100 are the hard tier: shifts of 2-4 cm, the target or destination moved by
6-10 cm when the gripper comes within 10-18 cm, stronger noise and light changes, and for s % 3 == 0 the fixed camera
is bumped (2-4 cm and 2-4 degrees of yaw) after the first frames.
"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from .. import settings


def _load(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


class SimReality:
    """The env object ``reality.server.serve`` drives, for a sim task folder."""

    N_FIRST = 3  # the first frames the orchestrator records (2 waits) before the agent acts

    def __init__(self, task_dir: str | Path, seed: int = 0, img_hw: int | None = None, max_steps: int | None = None) -> None:
        for k, v in settings.sim_profile().items():  # the same practice-robot physics as the world tools
            os.environ.setdefault(k, str(v))
        from ..world.sim_robot import SimRobot

        self.dir = Path(task_dir).resolve()
        self.meta = json.loads((self.dir / "task.json").read_text())
        self.seed = int(seed)
        hw = int(img_hw or self.meta.get("img_hw") or 512)
        self.max_steps = int(max_steps or self.meta.get("max_steps") or 400)
        self.sim = SimRobot(self.dir / "world.xml", img_hw=hw, max_steps=self.max_steps, render=True)
        self.img_hw = hw
        self._check = _load(self.dir / "success.py", f"sim_check_{os.getpid()}").check
        self.randomization: dict[str, Any] = {"seed": self.seed}
        rng = np.random.default_rng(7000 + self.seed)
        self.hard = self.seed >= 100
        if self.seed > 0:
            self.randomization["tier"] = "hard" if self.hard else "normal"
            self.randomization["shift"] = self.sim.perturb(self.seed, *((0.02, 0.04) if self.hard else (0.01, 0.02)))
            tb, db = self._goal_bodies()
            body = (tb if self.seed % 2 == 0 else db) or tb or db
            if body:
                ang, r = rng.uniform(0, 2 * np.pi), (rng.uniform(0.06, 0.10) if self.hard else rng.uniform(0.03, 0.06))
                trig = rng.uniform(0.10, 0.18) if self.hard else rng.uniform(0.12, 0.20)
                try:
                    self.sim.set_move_during(body, [r * np.cos(ang), r * np.sin(ang)], float(trig))
                    self.randomization["move_during"] = {"body": body, "shift_xy": [round(r * np.cos(ang), 4), round(r * np.sin(ang), 4)]}
                except ValueError as exc:
                    self.randomization["move_during"] = {"error": str(exc)}
        self._obs_mode = ({0: "camera", 1: "noise", 2: "light"} if self.hard else {1: "noise", 2: "light"}).get(self.seed % 3) if self.seed > 0 else None
        self._light = float(rng.choice([rng.uniform(0.4, 0.6), rng.uniform(1.6, 1.9)]) if self.hard
                            else rng.choice([rng.uniform(0.55, 0.75), rng.uniform(1.3, 1.5)]))
        self._noise = (18.0, 0.008) if self.hard else (10.0, 0.004)
        self._cam_bump = None
        if self._obs_mode == "camera":
            a2, d = rng.uniform(0, 2 * np.pi), rng.uniform(0.02, 0.04)
            self._cam_bump = {"dpos": [d * np.cos(a2), d * np.sin(a2), rng.uniform(-0.01, 0.01)],
                              "yaw_deg": float(rng.choice([-1, 1]) * rng.uniform(2, 4)), "done": False}
        self._rng = np.random.default_rng(9000 + self.seed)
        if self._obs_mode:
            self.randomization["observation"] = {"noise": "noise", "light": f"light x{self._light:.2f}", "camera": f"camera bump {self._cam_bump}"}[self._obs_mode]
        self.success_steps: list[int] = []
        self._evaluate()

    # ------------------------------------------------------------------ helpers
    def _goal_bodies(self) -> tuple[str | None, str | None]:
        try:
            g = json.loads((self.dir / "goal.json").read_text())
        except (OSError, ValueError):
            return None, None
        names = set(self.sim.body_names())

        def pick(d: Any) -> str | None:
            b = d.get("body") if isinstance(d, dict) else None
            return b if b in names else None

        t = g.get("targets") or []
        return (pick(t[0]) if t else None), pick(g.get("destination"))

    def _evaluate(self) -> bool:
        try:
            ok = bool(self._check(self.sim))
        except Exception:  # noqa: BLE001  (a check that crashes counts as not satisfied)
            ok = False
        if ok:
            self.success_steps.append(self.sim.steps)
        self._last_ok = ok
        return ok

    def _act(self, name: str, *a: Any, **k: Any) -> Any:
        from ..reality.libero_env import StepBudgetExceeded
        from ..world.sim_robot import SimBudgetExceeded

        self._maybe_bump_camera()
        try:
            out = getattr(self.sim, name)(*a, **k)
        except SimBudgetExceeded as exc:
            self._evaluate()
            raise StepBudgetExceeded(str(exc)) from None
        self._evaluate()
        return out

    def _maybe_bump_camera(self) -> None:
        b = self._cam_bump
        if not b or b["done"] or self.sim.steps < self.N_FIRST:
            return
        m = self.sim.model
        try:
            cid = m.camera("agentview").id
        except KeyError:
            b["done"] = True
            return
        m.cam_pos[cid] += np.asarray(b["dpos"])
        th = np.deg2rad(b["yaw_deg"]) / 2  # rotate the camera about the world z axis (left-multiply its orientation)
        qz = np.array([np.cos(th), 0.0, 0.0, np.sin(th)])
        q = m.cam_quat[cid].copy()
        w1, x1, y1, z1 = qz
        w2, x2, y2, z2 = q
        m.cam_quat[cid] = [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                           w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]
        self.sim.mj.mj_forward(m, self.sim.data)
        b["done"] = True

    # ------------------------------------------------------------------ robot API (agent key)
    def observe(self) -> dict[str, Any]:
        obs = self.sim.observe()
        if self._obs_mode in ("noise", "light") and self.sim.steps > self.N_FIRST:
            for cam in obs["cameras"].values():
                rgb = cam["rgb"].astype(np.float32)
                if self._obs_mode == "light":
                    rgb = rgb * self._light
                elif self._obs_mode == "noise":
                    rgb = rgb + self._rng.normal(0, self._noise[0], rgb.shape)
                    cam["depth"] = (cam["depth"] + self._rng.normal(0, self._noise[1], cam["depth"].shape)).astype(np.float32)
                cam["rgb"] = np.clip(rgb, 0, 255).astype(np.uint8)
        return obs

    def state(self) -> dict[str, Any]:
        return self.sim.state()

    def move_to(self, *a: Any, **k: Any) -> Any:
        return self._act("move_to", *a, **k)

    def move_delta(self, *a: Any, **k: Any) -> Any:
        return self._act("move_delta", *a, **k)

    def open_gripper(self, *a: Any, **k: Any) -> Any:
        return self._act("open_gripper", *a, **k)

    def close_gripper(self, *a: Any, **k: Any) -> Any:
        return self._act("close_gripper", *a, **k)

    def wait(self, *a: Any, **k: Any) -> Any:
        return self._act("wait", *a, **k)

    def gripper(self, closed: bool = True, steps: int = 15) -> Any:
        return self._act("close_gripper" if closed else "open_gripper", steps)

    # ------------------------------------------------------------------ evaluator (admin key)
    def info(self) -> dict[str, Any]:
        return {"instruction": self.meta.get("instruction", ""), "max_steps": self.max_steps, "img_hw": self.img_hw,
                "benchmark": "sim", "task_dir": self.dir.name, "randomization": self.randomization}

    def success(self) -> bool:
        return bool(self.success_steps)

    def success_info(self) -> dict[str, Any]:
        return {"success_any_step": bool(self.success_steps), "success_at_end": bool(self._evaluate()),
                "first_success_step": self.success_steps[0] if self.success_steps else None}

    def debug_ground_truth(self) -> dict[str, list[float]]:
        return {n: np.round(self.sim.body_pos(n), 4).tolist() for n in self.sim.object_bodies()}

    def debug_object_boxes(self) -> dict[str, Any]:
        return {}

    def goal_info(self) -> dict[str, Any]:
        tb, db = self._goal_bodies()
        return {"target": tb, "destination": db, "sim": True}

    def save_video(self, path: str) -> str | None:
        try:
            return self.sim.save_video(path)
        except Exception:  # noqa: BLE001
            return None

    def max_info(self) -> dict[str, Any]:
        return {}

    def close(self) -> None:
        pass
