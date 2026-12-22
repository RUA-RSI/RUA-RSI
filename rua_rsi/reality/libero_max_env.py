"""LIBERO-MAX as hidden reality: a LIBERO-Plus / LIBERO-PRO scene with one frozen online event.

LIBERO-MAX (arXiv 2609.36518, github.com/liberomax/LIBERO-MAX) pairs a Base episode with a Dynamic one that gets one
event mid-execution. Every Lite case triggers ``on_proximity``: the first real step after the 10 settle steps at which
the gripper is within ``distance_m`` (0.18 m) of the trigger entity (pre-grasp). The change (move the target or the
receptacle, insert an obstacle or distractors, shift the camera, switch lighting / visual theme, start sensor noise)
is applied with LIBERO-MAX's own MuJoCo backend and runtime, using the stored case parameters (nothing re-sampled).

The agent is never told about the event; it can only see it through the cameras (and the calibration, which follows
a shifted camera). arm="control" is the Base episode (the trigger is still detected and logged, nothing changes).
Success is LIBERO's goal predicate, as in the benchmark. Image events (noise, lighting, theme, and the PRO substrate's
own pixel perturbations) apply to RGB only, as in LIBERO-MAX; depth is the simulator's.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .libero_env import CAMERAS, SUITE_MAX_STEPS, LiberoReality, StepBudgetExceeded, _torch_full_load

CASES_DIR = Path(__file__).resolve().parents[2] / "benchmarks" / "v1"
CASES_FILE = CASES_DIR / "libero_max100.json"
WARMUP = 10  # LIBERO-MAX: policy steps start after 10 settle steps (CosmosInterventionEnv.warmup_steps)


def load_case(index: int, cases_file: str | os.PathLike | None = None, case_id: str | None = None) -> dict[str, Any]:
    """Entry ``index`` of a case file: ``cases_file``, else $RUA_RSI_LIBERO_MAX_CASES, else the file that holds ``case_id``.

    The same index is another scene in another file, so a scene set names its cases: with ``case_id`` the entry must be
    that case. Without one (a single hand-typed run) the default file is benchmarks/v1/libero_max100.json."""
    named = cases_file or os.environ.get("RUA_RSI_LIBERO_MAX_CASES")
    if case_id and not named:
        for f in sorted(CASES_DIR.glob("libero_max*.json")):
            hit = next((e for e in json.loads(f.read_text()) if e["case_id"] == case_id), None)
            if hit is not None:
                return hit
        raise ValueError(f"LIBERO-MAX case {case_id!r} is in no file of {CASES_DIR}; set RUA_RSI_LIBERO_MAX_CASES to its case file")
    entries = json.loads(Path(named or CASES_FILE).read_text())
    if not 0 <= int(index) < len(entries):
        raise ValueError(f"LIBERO-MAX case {index} does not exist: {named or CASES_FILE} has {len(entries)} cases")
    entry = entries[int(index)]
    if case_id and entry["case_id"] != case_id:
        raise ValueError(f"LIBERO-MAX case mismatch: the scene is {case_id!r}, but entry {index} of {named} is {entry['case_id']!r}. "
                         "Point RUA_RSI_LIBERO_MAX_CASES to the file the scenes come from, or unset it")
    return entry


class LiberoMaxReality(LiberoReality):
    """One LIBERO-MAX case (an entry of a case file, see ``load_case``) on the image-only robot API."""

    def __init__(self, index: int, arm: str = "intervention", img_hw: int = 256, max_steps: int | None = None,
                 settle_steps: int = WARMUP, record_every: int = 2, case_id: str | None = None) -> None:
        if arm not in ("intervention", "control"):
            raise ValueError("arm must be intervention (Dynamic) or control (Base)")
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])
        visible = [d.strip() for d in os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",") if d.strip()]
        if visible and os.environ.get("MUJOCO_EGL_DEVICE_ID") not in visible:
            os.environ["MUJOCO_EGL_DEVICE_ID"] = visible[0]
        if not hasattr(np, "float_"):  # LIBERO-Plus / PRO assets still use the NumPy 1 alias
            np.float_ = np.float64
        max_src = os.environ.get("RUA_RSI_LIBERO_MAX_ROOT", str(Path(__file__).resolve().parents[3] / "LIBERO-MAX"))
        sys.path.insert(0, str(Path(max_src) / "src"))
        from libero.libero import benchmark, get_libero_path
        from libero.libero.envs import OffScreenRenderEnv
        from libero_max.libero_backend import LiberoMujocoBackend
        from libero_max.pro_runtime import wrap_case_env
        from libero_max.runtime import InterventionRuntime, TriggerContext
        from libero_max.substrate import load_case_task

        entry = load_case(index, case_id=case_id)
        case = entry["case"]
        self.case, self.case_id, self.arm = case, case["case_id"], arm
        self.event_type = case["scenario"]["change_type"]
        suite = case["task_suite_name"]
        with _torch_full_load():
            task, init_states = load_case_task(case, benchmark, {})
        bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        self.suite, self.task_id, self.init_index = suite, int(index), int(case["init_state_index"])
        self.task_name = case.get("task_name", task.name)
        self.img_hw = img_hw
        self.max_steps = max_steps or SUITE_MAX_STEPS[suite]
        env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=img_hw, camera_widths=img_hw, camera_depths=True,
                                 camera_names=list(CAMERAS.values()),
                                 horizon=int(os.environ.get("RUA_RSI_ENV_HORIZON", "1000")))  # see libero_env.py
        seed = int(case["policy_seed"])
        env.seed(seed)
        self.env = wrap_case_env(env, case)  # PRO cases: the substrate's static config + per-step pixel transform
        self._reset_with_retry(seed)
        self._obs = self.env.set_init_state(init_states[self.init_index])
        self.backend = LiberoMujocoBackend(self.env)
        self.runtime = InterventionRuntime(case["scenario"], self.backend)
        self._TriggerContext = TriggerContext
        # instruction: the bddl text (LIBERO-Plus file names carry perturbation suffixes; PRO keeps it in the variant)
        lang = (case.get("substrate_variant") or {}).get("language")
        if not lang:
            pp = getattr(self.env.env, "parsed_problem", {}) or {}
            lang = pp.get("language_instruction") or pp.get("language") or task.language
            if isinstance(lang, (list, tuple)):
                lang = " ".join(str(w) for w in lang)
        lang = " ".join(str(lang).split()).strip()
        self.instruction = lang[:1].lower() + lang[1:]
        self.runtime.reset(self.instruction)
        self.runtime.apply_setup()
        self.env_steps = 0          # every env step since set_init_state (settle steps included)
        self.trigger: dict[str, Any] | None = None
        self.events: list[dict[str, Any]] = []
        self.steps = 0
        self.first_success_step: int | None = None
        self.first_success_after_event = False
        self.record_every = record_every
        self.frames: list[np.ndarray] = []
        self._gripper_cmd = -1.0
        self._hold_pos: np.ndarray | None = None
        for _ in range(settle_steps):
            self._env_step(self._hold_action())
        self._record()

    def _reset_with_retry(self, seed: int) -> None:
        for attempt in range(1, 11):  # LIBERO-MAX retries placement-sampler exhaustion during reset
            try:
                self.env.reset()
                break
            except Exception as exc:  # noqa: BLE001
                if "Cannot place all objects" not in str(exc) or attempt == 10:
                    raise
                self.env.seed(seed + attempt)
        self.env.seed(seed)

    # ------------------------------------------------------------------ the event
    def _env_step(self, action: Any) -> bool:
        obs, _, done, _ = self.env.step(np.asarray(action, dtype=np.float64))
        if self.runtime.applied:
            obs = self.backend.transform_observation(obs)
        self.env_steps += 1
        policy_step = max(0, self.env_steps - WARMUP)
        trig = self.case["scenario"]["trigger"]
        if trig["type"] == "on_proximity" and policy_step > 0 and not done:
            dist = self.backend.distance_to_entity(obs, trig["value"])
            if dist <= trig["distance_m"]:
                if self.trigger is None:
                    self.trigger = {"entity": trig["value"], "threshold_m": trig["distance_m"], "distance_m": dist,
                                    "policy_step": policy_step, "robot_steps_used": self.steps}
                if self.arm == "intervention":
                    ev = self.runtime.maybe_apply(self._TriggerContext(step=policy_step, max_steps=self.max_steps,
                                                                       events=frozenset({"proximity:%s" % trig["value"]})))
                    if ev is not None:
                        obs = self.backend.refresh_observation()
                        self.events.append({"policy_step": policy_step, "robot_steps_used": self.steps,
                                            "change_type": self.event_type, "trigger_distance_m": dist,
                                            "backend_result": ev.get("backend_result")})
        elif trig["type"] != "on_proximity":
            raise NotImplementedError(f"trigger {trig['type']!r} (Lite uses on_proximity only)")
        self._obs = obs
        return bool(done)

    def _step(self, action: Any) -> None:
        if self.steps >= self.max_steps:
            raise StepBudgetExceeded(f"step budget of {self.max_steps} exhausted")
        done = self._env_step(action)
        self.steps += 1
        if done and self.first_success_step is None:
            self.first_success_step = self.steps
            self.first_success_after_event = bool(self.events)
        if self.steps % self.record_every == 0:
            self._record()

    # ------------------------------------------------------------------ evaluator only
    def max_info(self) -> dict[str, Any]:
        return {"case_id": self.case_id, "event": self.event_type, "arm": self.arm,
                "source": "pro" if self.case.get("substrate_variant") else "plus",
                "trigger_reached": self.trigger is not None, "trigger": self.trigger,
                "event_applied": bool(self.events), "events": json.loads(json.dumps(self.events, default=str)),
                "success_after_event": self.first_success_after_event}

    def info(self) -> dict[str, Any]:
        out = super().info()
        out.update(benchmark="libero_max", case_id=self.case_id)
        return out
