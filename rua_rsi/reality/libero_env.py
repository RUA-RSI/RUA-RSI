"""LIBERO as hidden "reality".

Only images, depth, camera calibration and the robot's own proprioception leave this module.
Object poses and the task predicate stay inside; ``success()`` is for the evaluator only.

LIBERO quirks handled here: init states are torch pickles (need ``weights_only=False`` on
torch>=2.6); robosuite renders bottom-up, so frames are flipped; depth is converted to metres;
object observations are stripped at the boundary.
"""

from __future__ import annotations

import contextlib
import json
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..perception import make_calib

CAMERAS = {"agentview": "agentview", "wrist": "robot0_eye_in_hand"}
GRIP_OPEN, GRIP_CLOSE = -1.0, 1.0
POS_SCALE = 0.05  # robosuite OSC_POSE: action 1.0 == 5 cm position goal offset
ROT_SCALE = 0.5   # action 1.0 == 0.5 rad orientation goal offset
SUITE_MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}


@contextlib.contextmanager
def _torch_full_load():
    import torch

    original = torch.load

    def _full(*args: Any, **kwargs: Any) -> Any:
        kwargs.setdefault("weights_only", False)
        return original(*args, **kwargs)

    torch.load = _full
    try:
        yield
    finally:
        torch.load = original


def _quat_xyzw_to_mat(q: Sequence[float]) -> np.ndarray:
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )




class LiberoReality:
    """One LIBERO task instance with image-only primitives."""

    def __init__(
        self,
        suite: str = "libero_object",
        task_id: int = 0,
        init_index: int = 0,
        img_hw: int = 256,
        seed: int = 0,
        max_steps: int | None = None,
        settle_steps: int = 10,
        record_every: int = 2,
    ) -> None:
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])
        # robosuite asserts MUJOCO_EGL_DEVICE_ID is one of the ids listed in CUDA_VISIBLE_DEVICES.
        visible = [d.strip() for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
        if visible and os.environ.get("MUJOCO_EGL_DEVICE_ID") not in visible:
            os.environ["MUJOCO_EGL_DEVICE_ID"] = visible[0]
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv

        bench = benchmark.get_benchmark_dict()[suite]()
        task = bench.get_task(task_id)
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        with _torch_full_load():
            init_states = bench.get_task_init_states(task_id)
        self.suite, self.task_id, self.init_index = suite, task_id, init_index
        self.task_name = task.name
        self.instruction = task.language  # LIBERO: derived from the bddl file name
        self.img_hw = img_hw
        family = next((k for k in sorted(SUITE_MAX_STEPS, key=len, reverse=True) if suite == k or suite.startswith(k + "_")), None)
        self.max_steps = max_steps or SUITE_MAX_STEPS.get(family, 400)
        self.env = OffScreenRenderEnv(
            bddl_file_name=bddl,
            camera_heights=img_hw,
            camera_widths=img_hw,
            camera_depths=True,
            camera_names=list(CAMERAS.values()),
            # robosuite ends an episode at its horizon (1000 steps, settle steps included); a baseline that runs past
            # it (rua_rsi/baselines/showharness.py, extended budget) raises it
            horizon=int(os.environ.get("RUA_RSI_ENV_HORIZON", "1000")),
        )
        self.env.seed(seed)
        self.env.reset()
        self._obs = self.env.set_init_state(init_states[init_index % len(init_states)])
        if suite not in SUITE_MAX_STEPS or os.environ.get("RUA_RSI_BENCHMARK") == "libero_plus":
            # LIBERO-PRO keeps the original file names but rewrites the bddl (:language ...) for task and
            # language perturbations; the goal predicate matches the bddl text, not the file name.
            # LIBERO-Plus encodes perturbations in the task name (..._view_0_0_100_2_4_initstate_0), so its
            # file-name-derived language carries those suffixes; the bddl text is the instruction.
            pp = getattr(self.env.env, "parsed_problem", {}) or {}
            lang = pp.get("language_instruction") or pp.get("language")
            if isinstance(lang, (list, tuple)):
                lang = " ".join(str(w) for w in lang)
            if lang:
                lang = " ".join(str(lang).split()).strip()
                self.instruction = lang[:1].lower() + lang[1:]
        self.steps = 0
        self.first_success_step: int | None = None
        self.record_every = record_every
        self.frames: list[np.ndarray] = []
        self._gripper_cmd = GRIP_OPEN
        self._hold_pos: np.ndarray | None = None
        # LIBERO evaluations wait ~10 steps for objects to settle; these do not count against the budget.
        for _ in range(settle_steps):
            self._obs, _, _, _ = self.env.step(self._hold_action())
        self._record()

    # ------------------------------------------------------------------ internals
    @property
    def sim(self) -> Any:
        return self.env.env.sim

    def _hold_action(self) -> np.ndarray:
        """Keep the gripper command and servo back to the last commanded position (OSC drifts at 0)."""
        a = np.zeros(7)
        a[6] = self._gripper_cmd
        if self._hold_pos is not None:
            err = self._hold_pos - np.asarray(self._obs["robot0_eef_pos"], dtype=float)
            a[:3] = np.clip(err / POS_SCALE, -1.0, 1.0)
        return a

    def _step(self, action: Sequence[float]) -> None:
        if self.steps >= self.max_steps:
            raise StepBudgetExceeded(f"step budget of {self.max_steps} exhausted")
        self._obs, _, done, _ = self.env.step(np.asarray(action, dtype=np.float64))
        self.steps += 1
        # LIBERO's step() returns done = goal predicates hold now; its evaluation counts the first such step.
        if done and self.first_success_step is None:
            self.first_success_step = self.steps
        if self.steps % self.record_every == 0:
            self._record()

    def _record(self) -> None:
        img = self._obs.get("agentview_image")
        if img is not None:
            self.frames.append(np.ascontiguousarray(img[::-1]).copy())

    def _depth_m(self, raw: np.ndarray) -> np.ndarray:
        m = self.sim.model
        extent = m.stat.extent
        near, far = m.vis.map.znear * extent, m.vis.map.zfar * extent
        d = np.asarray(raw, dtype=np.float64).squeeze()
        return near / (1.0 - d * (1.0 - near / far))

    def _calib(self, mj_name: str) -> dict[str, Any]:
        m, d = self.sim.model, self.sim.data
        cid = m.camera_name2id(mj_name)
        return make_calib(self.img_hw, self.img_hw, float(m.cam_fovy[cid]), d.cam_xpos[cid], d.cam_xmat[cid].reshape(3, 3))

    # ------------------------------------------------------------------ agent-visible API
    def state(self) -> dict[str, Any]:
        o = self._obs
        q = np.asarray(o["robot0_gripper_qpos"], dtype=float)
        return {
            "eef_pos": [float(x) for x in o["robot0_eef_pos"]],
            "eef_quat_xyzw": [float(x) for x in o["robot0_eef_quat"]],
            "gripper_opening_m": float(abs(q[0]) + abs(q[1])),
            "gripper_command": "closed" if self._gripper_cmd > 0 else "open",
            "steps_used": self.steps,
            "steps_left": self.max_steps - self.steps,
        }

    def observe(self) -> dict[str, Any]:
        """Upright RGB (uint8), metric depth (float32) and calibration for each camera, plus state."""
        out: dict[str, Any] = {"state": self.state(), "cameras": {}}
        for alias, mj in CAMERAS.items():
            rgb = np.ascontiguousarray(self._obs[f"{mj}_image"][::-1]).copy()
            depth = self._depth_m(self._obs[f"{mj}_depth"])[::-1].astype(np.float32).copy()
            out["cameras"][alias] = {"rgb": rgb, "depth": depth, "calib": self._calib(mj)}
        return out

    def move_to(
        self,
        xyz: Sequence[float],
        yaw: float | None = None,
        max_steps: int = 120,
        tol: float = 0.006,
    ) -> dict[str, Any]:
        """Servo the end effector to a world position (and optional absolute yaw, radians)."""
        target = np.asarray(xyz, dtype=float)
        self._hold_pos = target
        yaw_target = None if yaw is None else float(yaw)
        reached = False
        for _ in range(int(max_steps)):
            pos = np.asarray(self._obs["robot0_eef_pos"], dtype=float)
            err = target - pos
            a = self._hold_action()
            a[:3] = np.clip(err / POS_SCALE, -1.0, 1.0)
            yaw_err = 0.0
            if yaw_target is not None:
                cur = _quat_xyzw_to_mat(self._obs["robot0_eef_quat"])
                yaw_now = float(np.arctan2(cur[1, 0], cur[0, 0]))
                yaw_err = float((yaw_target - yaw_now + np.pi) % (2 * np.pi) - np.pi)
                a[5] = np.clip(yaw_err / ROT_SCALE, -1.0, 1.0)
            if np.linalg.norm(err) < tol and abs(yaw_err) < 0.05:
                reached = True
                break
            self._step(a)
        return {"reached": reached, "eef_pos": self.state()["eef_pos"], "steps_used": self.steps}

    def move_delta(self, dxyz: Sequence[float], **kw: Any) -> dict[str, Any]:
        pos = np.asarray(self._obs["robot0_eef_pos"], dtype=float)
        return self.move_to(pos + np.asarray(dxyz, dtype=float), **kw)

    def gripper(self, close: bool, steps: int = 15) -> dict[str, Any]:
        self._gripper_cmd = GRIP_CLOSE if close else GRIP_OPEN
        for _ in range(int(steps)):
            self._step(self._hold_action())
        return self.state()

    def open_gripper(self, steps: int = 15) -> dict[str, Any]:
        return self.gripper(False, steps)

    def close_gripper(self, steps: int = 15) -> dict[str, Any]:
        return self.gripper(True, steps)

    def wait(self, steps: int = 5) -> dict[str, Any]:
        for _ in range(int(steps)):
            self._step(self._hold_action())
        return self.state()

    def step_raw(self, action: Sequence[float]) -> dict[str, Any]:
        """One low-level OSC_POSE step: [dx, dy, dz, droll, dpitch, dyaw, gripper] in [-1, 1]."""
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        self._gripper_cmd = GRIP_CLOSE if a[6] > 0 else GRIP_OPEN
        self._hold_pos = None  # low-level control: the caller owns the position
        self._step(a)
        return self.state()

    # ------------------------------------------------------------------ evaluator only
    def success(self) -> bool:
        return bool(self.env.check_success())

    def success_info(self) -> dict[str, Any]:
        """LIBERO protocol: success if the goal held at any step within the budget; plus the stricter end state."""
        return {"success_any_step": self.first_success_step is not None, "first_success_step": self.first_success_step,
                "success_at_end": self.success()}

    def save_video(self, path: str | Path, fps: int = 20) -> str | None:
        if not self.frames:
            return None
        import imageio.v2 as imageio

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(path, self.frames, fps=fps // max(1, self.record_every) or 1)
        return str(path)

    def debug_ground_truth(self) -> dict[str, Any]:
        """Privileged object positions (for logging world-building error; never shown to the agent)."""
        out = {}
        for name, body_id in getattr(self.env.env, "obj_body_id", {}).items():
            out[name] = [float(x) for x in self.sim.data.body_xpos[body_id]]
        return out

    def debug_object_boxes(self) -> dict[str, Any]:
        """Privileged world-frame bounding box of every object (all geoms of its body subtree): evaluator only."""
        try:
            m = getattr(self.sim.model, "_model", self.sim.model)
            d = getattr(self.sim.data, "_data", self.sim.data)
            parent = np.asarray(m.body_parentid)
            out = {}
            for name, root in getattr(self.env.env, "obj_body_id", {}).items():
                lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
                for g in range(m.ngeom):
                    b = int(m.geom_bodyid[g])
                    while b not in (0, root):
                        b = int(parent[b])
                    if b != root:
                        continue
                    c, h = np.asarray(m.geom_aabb[g][:3]), np.asarray(m.geom_aabb[g][3:])
                    corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h + c
                    w = corners @ np.asarray(d.geom_xmat[g]).reshape(3, 3).T + np.asarray(d.geom_xpos[g])
                    lo, hi = np.minimum(lo, w.min(0)), np.maximum(hi, w.max(0))
                if np.all(np.isfinite(lo)):
                    out[name] = {"min": lo.tolist(), "max": hi.tolist(), "size": (hi - lo).tolist()}
            return out
        except Exception as exc:  # noqa: BLE001
            return {"error": f"{type(exc).__name__}: {exc}"}

    def goal_info(self) -> dict[str, Any]:
        """The task's goal predicates and objects of interest (evaluator only)."""
        inner = self.env.env
        return {
            "goal_state": [list(g) for g in inner.parsed_problem.get("goal_state", [])],
            "obj_of_interest": list(getattr(inner, "obj_of_interest", []) or []),
        }

    def info(self) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "task_id": self.task_id,
            "task_name": self.task_name,
            "init_index": self.init_index,
            "instruction": self.instruction,
            "max_steps": self.max_steps,
            "img_hw": self.img_hw,
        }

    def close(self) -> None:
        with contextlib.suppress(Exception):
            self.env.close()


class StepBudgetExceeded(RuntimeError):
    pass


def save_observation(obs: dict[str, Any], out_dir: str | Path, tag: str) -> dict[str, str]:
    """Write RGB PNG, depth NPY and calibration JSON for each camera; returns written paths."""
    from PIL import Image

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, str] = {}
    for alias, cam in obs["cameras"].items():
        rgb_p = out_dir / f"{alias}_{tag}.png"
        Image.fromarray(cam["rgb"]).save(rgb_p)
        np.save(out_dir / f"{alias}_{tag}_depth.npy", cam["depth"])
        (out_dir / f"{alias}_{tag}_calib.json").write_text(json.dumps(cam["calib"], indent=1))
        written[alias] = str(rgb_p)
    (out_dir / f"state_{tag}.json").write_text(json.dumps(obs["state"], indent=1))
    return written
