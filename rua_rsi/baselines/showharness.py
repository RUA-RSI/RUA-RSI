"""Show-Harness (Chen et al., arXiv 2609.10522, github.com/showlab/Show-Harness) as a baseline on RUA-RSI's scenes.

What runs is Show-Harness's own zero-shot stack, unchanged: its runner (``core.runners.real.RealEpisodeRunner``),
its interpreter (``FrankaAtomicController``: one semantic action unit -> one Cartesian setpoint), its prompts and its
plugins, assembled by its own ``core.launch`` functions. The paper's default zero-shot plugin set is used (their
``configs/robot_franka.yaml``: subtask planning, proprioception, failure recovery, adaptive step, action chunking,
action history, multi-view guidance), minus the two plugins that only exist for hardware (``smooth``: a min-jerk
setpoint ramp for the physical arm; ``dagger``: a human keyboard override).

Only the robot side is new, and it is RUA-RSI's: the scene is the same reality server every RUA-RSI method uses
(same scene, same init state, same LIBERO-MAX event, same step budget, same success check), reached through two thin
shims:

* ``LiberoSimRobot`` stands in for the Polymetis robot the interpreter commands. ``update_desired_ee_pose`` servos the
  gripper to the setpoint (``move_to``), ``control_gripper`` closes or opens it (15 steps, as for every method).
* ``LiberoSession`` returns the observation dict the runner reads. Each view is oriented so that the directions in
  their zero-shot prompt (``prompts/controller.txt``) hold on screen: on the agentview MV_FWD moves the gripper down
  the image and MV_RIGHT to the right; on the wrist view (fingertips at the top) MV_FWD brings what is at the bottom
  toward the fingers and MV_RIGHT brings what is on the right. Measured (``probe``): their LIBERO camera contract
  (``configs/robot_libero.yaml``: agentview rotated 180 deg, wrist native) is mirrored left-right against those
  directions on LIBERO's cameras (MV_RIGHT = world +y moves the gripper LEFT on the rotated agentview), so both views
  are shown un-mirrored: the agentview upright as RUA-RSI's agents see it, the wrist rotated 180 deg from RUA-RSI's
  frame. The controller sees 256 px frames, the planner the 512 px ones (their real sessions: 256 + an HD render).

Site calibration, as their real rigs do it: the Z safety floor is the table height (from the scene, 8 mm above the
lowest object bottom) and the empty-grasp width is measured on LIBERO's Panda gripper.

Scoring is RUA-RSI's: LIBERO's protocol (the goal holds at some step within the budget). The scene runs with
``--budget-mult`` times the standard budget (at most 985 steps: LIBERO's robosuite env itself ends an episode at
1000) so one run gives both numbers: success within the standard budget (the number comparable with Direct and
RUA-RSI) and within the larger one (the 2-4 cm action units move the arm more slowly than a written policy does). The episode stops as soon as the goal holds, or when Show-Harness ends it (DONE on
the last subtask, its decision cap, its per-subtask cap), or the larger budget runs out.

Run
  python -m rua_rsi.baselines.showharness probe --set benchmarks/v1/libero_pro_test160.json --index 0
  python -m rua_rsi.baselines.showharness batch --set benchmarks/v1/libero_max100c.json --profile opus_bedrock \
      --out runs/sh_opus_maxc --gpus 0-7 --per-gpu 3
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SH_ROOT = Path(os.environ.get("SHOW_HARNESS_ROOT", str(REPO_ROOT.parent / "Show-Harness"))).resolve()
CFG = REPO_ROOT / "configs" / "baselines" / "showharness_libero_zs.yaml"
PRIM = REPO_ROOT / "configs" / "baselines" / "showharness_primitives_libero.yaml"
FLOOR_ABOVE_LOWEST_M = 0.008
# LIBERO's robosuite env ends every episode at 1000 steps (its horizon, settle steps included): the extended budget
# stops below that
ENV_HORIZON_CAP = 985


def _sh_path() -> None:
    if str(SH_ROOT) not in sys.path:
        sys.path.insert(0, str(SH_ROOT))
    try:
        import zerorpc  # noqa: F401  (imported by Show-Harness's Franka session module; unused here)
    except ImportError:
        import types

        sys.modules["zerorpc"] = types.ModuleType("zerorpc")


class EpisodeEnded(Exception):
    """Raised from inside the robot shim to end the episode (goal reached, budget, wall clock)."""


def standard_budget(sc: dict[str, Any]) -> int:
    """The step budget RUA-RSI's reality uses for this scene when max_steps is not set."""
    from rua_rsi.reality.libero_env import SUITE_MAX_STEPS

    suite = sc["suite"]
    if sc.get("benchmark") == "libero_max":
        from rua_rsi.reality.libero_max_env import load_case

        entry = load_case(int(sc["task"]), sc.get("max_cases"))
        if sc.get("case_id") and entry.get("case_id") != sc["case_id"]:
            raise RuntimeError(f"LIBERO-MAX case mismatch: {sc['name']} expects {sc['case_id']}, got {entry.get('case_id')}")
        return int(SUITE_MAX_STEPS[entry["case"]["task_suite_name"]])
    fam = next((k for k in sorted(SUITE_MAX_STEPS, key=len, reverse=True) if suite == k or suite.startswith(k + "_")), None)
    return int(SUITE_MAX_STEPS.get(fam, 400))


def _resize(img: np.ndarray, hw: int) -> np.ndarray:
    if img.shape[0] == hw:
        return np.ascontiguousarray(img)
    from PIL import Image

    return np.asarray(Image.fromarray(np.ascontiguousarray(img)).resize((hw, hw), Image.BILINEAR))


class LiberoSimRobot:
    """The robot FrankaAtomicController commands, on an RUA-RSI reality server (agent key for motion)."""

    def __init__(self, agent: Any, admin: Any, deadline: float, move_steps: int = 30, tol: float = 0.004,
                 gripper_steps: int = 15) -> None:
        self.agent, self.admin, self.deadline = agent, admin, deadline
        self.move_steps, self.tol, self.gripper_steps = move_steps, tol, gripper_steps
        self._last_target: np.ndarray | None = None
        self.n_moves = self.n_gripper = 0

    def _call(self, fn: Any, *a: Any, **kw: Any) -> Any:
        from rua_rsi.reality.client import BudgetExceeded

        if time.time() > self.deadline:
            raise EpisodeEnded("wall_clock")
        try:
            out = fn(*a, **kw)
        except BudgetExceeded as exc:
            raise EpisodeEnded("step_budget") from exc
        except Exception as exc:  # noqa: BLE001
            if "terminated episode" in str(exc):  # the env's own horizon
                raise EpisodeEnded("env_horizon") from exc
            raise
        if self.admin._admin("success_info").get("first_success_step") is not None:
            raise EpisodeEnded("goal_reached")
        return out

    def get_ee_pose(self) -> np.ndarray:
        s = self.agent.state()
        return np.asarray(list(s["eef_pos"]) + list(s["eef_quat_xyzw"]), dtype=float)

    def get_gripper_position(self) -> np.ndarray:
        return np.asarray([float(self.agent.state()["gripper_opening_m"])])

    def update_desired_ee_pose(self, pose: Any) -> None:
        target = np.asarray(pose, dtype=float)[:3]
        # the interpreter re-commands the same setpoint while it settles: once reached, that costs no steps
        same = self._last_target is not None and np.linalg.norm(target - self._last_target) < 1e-6
        self._last_target = target.copy()
        self.n_moves += 0 if same else 1
        self._call(self.agent.move_to, target.tolist(), yaw=None, max_steps=4 if same else self.move_steps, tol=self.tol)

    def control_gripper(self, close: bool) -> None:
        self.n_gripper += 1
        fn = self.agent.close_gripper if close else self.agent.open_gripper
        self._call(fn, self.gripper_steps)


class _SessionConfig:
    start_impedance = False


class LiberoSession:
    """The observation side of a Show-Harness session (FrankaSession's interface), from RUA-RSI's cameras."""

    def __init__(self, robot: LiberoSimRobot, ctrl_hw: int = 256) -> None:
        self.robot, self.ctrl_hw, self.config = robot, ctrl_hw, _SessionConfig()

    @staticmethod
    def frames(obs: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        # RUA-RSI's frames are the raw render flipped vertically (raw[::-1]): the true upright image. Agentview: as is
        # (+x down the image, +y to the right). Wrist: rotated 180 deg (= raw mirrored left-right): fingertips at the
        # top, +x moves the scene up, +y moves it left. See the module docstring and probe().
        av = np.ascontiguousarray(obs["cameras"]["agentview"]["rgb"])
        wr = np.ascontiguousarray(obs["cameras"]["wrist"]["rgb"][::-1, ::-1])
        return av, wr

    def get_observation(self) -> dict[str, Any]:
        obs = self.robot.agent.observe()
        av, wr = self.frames(obs)
        s = obs["state"]
        return {"agentview": _resize(av, self.ctrl_hw), "wrist": _resize(wr, self.ctrl_hw),
                "agentview_hd": av, "wrist_hd": wr,
                "ee_pose": np.asarray(list(s["eef_pos"]) + list(s["eef_quat_xyzw"]), dtype=float),
                "gripper_width": float(s["gripper_opening_m"])}

    def connect(self) -> None:
        pass

    def close(self) -> None:
        pass


def _sh_args(profile: str) -> argparse.Namespace:
    return argparse.Namespace(task=None, gripper_color=None, fine_step_m=None, max_steps=None, loop_period_s=None,
                              log_dir=None, vlm_url=None, vlm_backend=profile, model=None, z_floor_name=None,
                              no_z_floor=False, z_floor_m=None, z_floor=False, mock_robot=False, debug=False,
                              primitives_config=None, begin_pose=None)


def table_floor(admin: Any) -> float | None:
    boxes = admin._admin("debug_object_boxes")
    lows = [b["min"][2] for b in boxes.values() if isinstance(b, dict) and "min" in b]
    return (min(lows) + FLOOR_ABOVE_LOWEST_M) if lows else None


def run_episode(sc: dict[str, Any], profile: str, run_dir: Path, budget_mult: float = 3.0, img_hw: int = 512,
                wall_min: float = 60.0, cfg_path: Path = CFG, prim_path: Path = PRIM, budget_steps: int | None = None,
                sh_max_steps: int | None = None) -> dict[str, Any]:
    """One scene. ``budget_steps`` (absolute) replaces ``budget_mult``; past LIBERO's 1000-step env horizon the
    reality's env is built with a longer one. ``sh_max_steps`` replaces Show-Harness's decision cap (200)."""
    _sh_path()
    from core.config import load_yaml
    from core.launch import REAL_TASK_ID, build_config, make_controller, make_runner, run_variant
    from core.prompting.prompt_loader import load_prompt_dir
    from core.record.episode_logger import EpisodeLogger
    from core.ui.live_view import LiveView

    from rua_rsi.baselines.vlm_clients import make_client
    from rua_rsi.loop import TaskSpec, _start_server
    from rua_rsi.reality.client import RobotClient

    run_dir.mkdir(parents=True, exist_ok=True)
    if sc.get("max_cases"):  # a LIBERO-MAX scene is an index into its set's case file (the reality server reads this)
        os.environ["RUA_RSI_LIBERO_MAX_CASES"] = str(sc["max_cases"])
    std = standard_budget(sc)
    budget = int(budget_steps) if budget_steps else min(int(round(std * budget_mult)), ENV_HORIZON_CAP)
    if budget > ENV_HORIZON_CAP:  # rua_rsi/reality/libero_env.py reads this when it builds the env
        os.environ["RUA_RSI_ENV_HORIZON"] = str(budget + 50)
    task = TaskSpec(suite=sc["suite"], task_id=int(sc["task"]), init_index=int(sc.get("init", 0)), seed=int(sc.get("seed", 0)),
                    img_hw=img_hw, max_steps=budget, n_frames=3, benchmark=sc.get("benchmark", "libero"))
    out: dict[str, Any] = {"scene": sc, "profile": profile, "standard_budget": std, "budget": task.max_steps,
                           "method": "show_harness_zero_shot", "show_harness_commit": _sh_commit()}
    t0 = time.time()
    proc, sock, agent_key, admin_key, _keys = _start_server(task, run_dir)
    admin = RobotClient(sock, admin_key, role="admin")
    agent = RobotClient(sock, agent_key)
    client = None
    try:
        info = admin._admin("info")
        out["instruction"] = info["instruction"]
        for _ in range(task.n_frames - 1):  # parity with the other methods: the first frames were taken one step apart
            admin.wait(1)
        floor = table_floor(admin)
        robot_cfg = load_yaml(cfg_path)
        robot_cfg["task"] = info["instruction"]
        robot_cfg["vlm_backend"] = profile
        robot_cfg["log_dir"] = str((run_dir / "show_harness").resolve())
        if sh_max_steps:
            robot_cfg["max_steps"] = int(sh_max_steps)
        out["sh_max_steps"] = int(robot_cfg.get("max_steps", 200))
        if floor is not None:
            robot_cfg["z_floor_m"] = float(floor)
        else:  # no table height: no floor (capturing one at the start pose would forbid every descent)
            robot_cfg["enable_z_floor"] = False
        args = _sh_args(profile)
        cfg = build_config(args, robot_cfg)
        cfg["hardware"] = "franka"
        out["z_floor_m"] = cfg.get("z_floor_m")
        out["vlm"] = {k: v for k, v in cfg["vlm"].items() if k not in ("api_key",)}
        prim_cfg = load_yaml(prim_path)
        client = make_client(cfg["vlm"])
        robot = LiberoSimRobot(agent, admin, deadline=t0 + wall_min * 60.0,
                               move_steps=int(cfg.get("sim_move_steps", 30)), tol=float(cfg.get("sim_move_tol_m", 0.004)),
                               gripper_steps=int(cfg.get("sim_gripper_steps", 15)))
        session = LiberoSession(robot, ctrl_hw=int(cfg.get("camera_resolution", 256)))
        controller = make_controller(cfg, prim_cfg, session, args, "franka")
        controller.sync_from_robot()
        controller.verbose = False
        logger = EpisodeLogger(Path(cfg["log_dir"]), REAL_TASK_ID, variant=run_variant(cfg["vlm"]),
                               video_fps=float((cfg.get("v0") or {}).get("video_fps", 2.0)))
        logger.write_metadata({"task": cfg["task"], "robot_config": cfg, "primitives_config": prim_cfg,
                               "control_mode": "sim-rua_rsi", "z_floor_m": controller.z_floor_m})
        runner = make_runner(cfg=cfg, prompts_cfg=load_prompt_dir(SH_ROOT / "prompts"), client=client, session=session,
                             controller=controller, logger=logger, debug=False, viewer=LiveView(enabled=False),
                             video_ref_plugin=None, dagger_plugin=None)
        try:
            res = runner.run()
            out.update(end="show_harness", sh_success=bool(res.success), sh_end_reason=res.end_reason, decisions=res.steps)
        except EpisodeEnded as exc:
            out.update(end=str(exc))
        out["sh_run_dir"] = str(logger.run_dir)
        out["robot_moves"], out["robot_gripper_actions"] = robot.n_moves, robot.n_gripper
    except Exception as exc:  # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["traceback"] = traceback.format_exc()[-4000:]
    finally:
        try:
            si = admin._admin("success_info")
            fs = si.get("first_success_step")
            out["first_success_step"] = fs
            out["success"] = fs is not None and fs <= std            # comparable with Direct / RUA-RSI
            out["success_extended"] = fs is not None                 # within budget_mult x the budget
            out["success_at_end"] = bool(si.get("success_at_end"))
            out["steps_used"] = admin.state()["steps_used"]
            if task.benchmark == "libero_max":
                out["libero_max"] = admin._admin("max_info")
            out["video"] = admin._admin("save_video", str((run_dir / "reality.mp4").resolve()))
        except Exception as exc:  # noqa: BLE001
            out["eval_error"] = f"{type(exc).__name__}: {exc}"
        out["usage"] = getattr(getattr(client, "meter", None), "usage", None)
        out["wall_s"] = round(time.time() - t0, 1)
        try:
            admin._admin("shutdown")
            admin.close()
            agent.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
        (run_dir / "result.json").write_text(json.dumps(out, indent=1, default=str))
    return out


def _sh_commit() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(SH_ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                              timeout=10).stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


# ------------------------------------------------------------------------------------------------ probe
def probe(sc: dict[str, Any], run_dir: Path, img_hw: int = 512) -> dict[str, Any]:
    """Calibration check, no VLM: which way MV_* moves on each frame, gripper widths, steps per unit, the floor.

    Expected with the views LiberoSession shows: agentview_eef_shift x+ -> +v (down), y+ -> +u (right);
    wrist_scene_shift x+ -> -v (the scene moves up toward the fingertips), y+ -> -u (the scene moves left)."""
    from rua_rsi.loop import TaskSpec, _start_server
    from rua_rsi.reality.client import RobotClient

    run_dir.mkdir(parents=True, exist_ok=True)
    if sc.get("max_cases"):
        os.environ["RUA_RSI_LIBERO_MAX_CASES"] = str(sc["max_cases"])
    task = TaskSpec(suite=sc["suite"], task_id=int(sc["task"]), init_index=int(sc.get("init", 0)),
                    seed=int(sc.get("seed", 0)), img_hw=img_hw, max_steps=2000, benchmark=sc.get("benchmark", "libero"))
    proc, sock, agent_key, admin_key, _ = _start_server(task, run_dir)
    admin, agent = RobotClient(sock, admin_key, role="admin"), RobotClient(sock, agent_key)
    out: dict[str, Any] = {"scene": sc}
    try:
        out["floor_m"] = table_floor(admin)
        s0 = agent.state()
        out["eef0"], out["open_width_m"] = s0["eef_pos"], s0["gripper_opening_m"]
        agent.move_delta([0, 0, 0.08], max_steps=80)
        base = LiberoSession.frames(agent.observe())
        for name, d in (("x+", [0.04, 0, 0]), ("y+", [0, 0.04, 0])):
            st = agent.state()["steps_used"]
            agent.move_delta(d, max_steps=60, tol=0.004)
            av, wr = LiberoSession.frames(agent.observe())
            out[f"steps_per_4cm_{name}"] = agent.state()["steps_used"] - st
            out[f"agentview_eef_shift_px_{name}"] = _eef_shift(admin, agent, d)
            out[f"wrist_scene_shift_px_{name}"] = _phase_shift(base[1], wr)
            agent.move_delta([-v for v in d], max_steps=60, tol=0.004)
        agent.close_gripper(15)
        out["closed_empty_width_m"] = agent.state()["gripper_opening_m"]
        agent.open_gripper(15)
        out["reopened_width_m"] = agent.state()["gripper_opening_m"]
        from PIL import Image

        av, wr = LiberoSession.frames(agent.observe())
        Image.fromarray(av).save(run_dir / "probe_agentview.png")
        Image.fromarray(wr).save(run_dir / "probe_wrist.png")
    finally:
        try:
            admin._admin("shutdown")
        except Exception:  # noqa: BLE001
            pass
        proc.wait(timeout=60)
    (run_dir / "probe.json").write_text(json.dumps(out, indent=1, default=str))
    return out


def _eef_shift(admin: Any, agent: Any, d: list[float]) -> list[float]:
    """Where the gripper moved on the Show-Harness agentview frame (pixels, +u right, +v down)."""
    from rua_rsi.perception import world_to_pixel

    obs = agent.observe()
    cal = obs["cameras"]["agentview"]["calib"]
    p1 = np.asarray(obs["state"]["eef_pos"])
    p0 = p1 - np.asarray(d)
    (u0, v0, _), (u1, v1, _) = world_to_pixel(cal, p0), world_to_pixel(cal, p1)
    # the agentview shown to Show-Harness is RUA-RSI's own frame, for which the calibration holds
    return [round(u1 - u0, 1), round(v1 - v0, 1)]


def _phase_shift(a: np.ndarray, b: np.ndarray) -> list[float]:
    """Global image translation from a to b (pixels, +u right, +v down): how the scene moved in the wrist view."""
    ga, gb = a.mean(axis=2), b.mean(axis=2)
    fa, fb = np.fft.fft2(ga - ga.mean()), np.fft.fft2(gb - gb.mean())
    r = fb * np.conj(fa)
    r /= np.abs(r) + 1e-9
    c = np.fft.ifft2(r).real
    dv, du = np.unravel_index(int(np.argmax(c)), c.shape)
    h, w = c.shape
    dv = dv - h if dv > h // 2 else dv
    du = du - w if du > w // 2 else du
    return [float(du), float(dv)]


# ------------------------------------------------------------------------------------------------ batch
def load_scenes(set_file: str) -> list[dict[str, Any]]:
    from rua_rsi.batch import scenario_name

    p = Path(set_file)
    p = p if p.is_absolute() else REPO_ROOT / p
    scenes = []
    for x in json.loads(p.read_text()):
        sc = {"benchmark": x.get("benchmark", "libero"), "suite": x["suite"], "task": x["task"], "init": x.get("init", 0)}
        if "seed" in x:
            sc["seed"] = x["seed"]
        sc["name"] = scenario_name(sc)
        sc["set"] = p.stem
        if sc["benchmark"] == "libero_max":  # "task" indexes this file's cases (RUA-RSI's batches set the same file)
            sc["max_cases"] = str(p.resolve())
            sc["case_id"] = x.get("case_id")
        scenes.append(sc)
    return scenes


def _gpus(text: str) -> list[str]:
    out: list[str] = []
    for part in text.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += [str(i) for i in range(int(a), int(b) + 1)]
        elif part.strip():
            out.append(part.strip())
    return out


def batch(set_files: list[str], profile: str, out: Path, gpus: list[str], per_gpu: int, budget_mult: float,
          wall_min: float, first: int | None = None, only: set[str] | None = None, budget_steps: int | None = None,
          sh_max_steps: int | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    scenes = [s for f in set_files for s in load_scenes(f)[:first]]
    if only:
        scenes = [s for s in scenes if s["name"] in only]
    for s in scenes:  # one folder per set: LIBERO-MAX scene names repeat across the 100b / 100c case files
        s["key"] = f"{s['set']}/{s['name']}"
    todo = [s for s in scenes if not (out / s["key"] / "result.json").exists()]
    print(f"[sh-batch] {profile}: {len(scenes)} scenes, {len(todo)} to run, {len(gpus) * per_gpu} at a time", flush=True)
    slots = [g for g in gpus for _ in range(per_gpu)]
    running: dict[str, tuple[subprocess.Popen, str, float]] = {}
    free = list(slots)
    # several Gemini keys (one per line): spread the episodes over them (the key itself is never logged)
    kf = os.environ.get("SH_GEMINI_KEYS_FILE")
    gkeys = [k.strip() for k in Path(kf).read_text().splitlines() if k.strip() and not k.startswith("#")] if kf else []
    n_started = 0
    while todo or running:
        while todo and free:
            sc = todo.pop(0)
            g = free.pop(0)
            d = out / sc["key"]
            d.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, MUJOCO_EGL_DEVICE_ID=g)
            if gkeys:
                env["GEMINI_API_KEY"] = gkeys[n_started % len(gkeys)]
            n_started += 1
            cmd = [sys.executable, "-m", "rua_rsi.baselines.showharness", "episode", "--scene-json", json.dumps(sc),
                   "--profile", profile, "--out", str(d), "--budget-mult", str(budget_mult), "--wall-min", str(wall_min)]
            if budget_steps:
                cmd += ["--budget-steps", str(budget_steps)]
            if sh_max_steps:
                cmd += ["--sh-max-steps", str(sh_max_steps)]
            log = open(d / "episode.log", "w")
            running[sc["key"]] = (subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=REPO_ROOT, env=env), g, time.time())
        time.sleep(5)
        for name, (p, g, ts) in list(running.items()):
            if p.poll() is None and time.time() - ts < (wall_min + 15) * 60:
                continue
            if p.poll() is None:
                p.kill()
            running.pop(name)
            free.append(g)
            r = out / name / "result.json"
            row = json.loads(r.read_text()) if r.exists() else {"scene": {"name": name}, "error": "no result"}
            sc_row = row.get("scene") or {}
            with open(out / "results.jsonl", "a") as f:
                f.write(json.dumps({"key": name, "set": sc_row.get("set"), "name": sc_row.get("name"),
                                    "case_id": sc_row.get("case_id"), "first_success_step": row.get("first_success_step"),
                                    "standard_budget": row.get("standard_budget"),
                                    "success": row.get("success"), "success_extended": row.get("success_extended"),
                                    "end": row.get("end"), "error": row.get("error"), "steps_used": row.get("steps_used"),
                                    "usage": row.get("usage"), "wall_s": row.get("wall_s")}) + "\n")
            done = [json.loads(l) for l in open(out / "results.jsonl")]
            ok = sum(bool(d.get("success")) for d in done)
            print(f"[sh-batch] {name}: success={row.get('success')} ext={row.get('success_extended')} end={row.get('end')} "
                  f"err={str(row.get('error'))[:80]} | {ok}/{len(done)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("episode")
    e.add_argument("--scene-json", required=True)
    e.add_argument("--profile", required=True)
    e.add_argument("--out", required=True)
    e.add_argument("--budget-mult", type=float, default=3.0)
    e.add_argument("--wall-min", type=float, default=60.0)
    e.add_argument("--budget-steps", type=int, default=None)
    e.add_argument("--sh-max-steps", type=int, default=None)
    p = sub.add_parser("probe")
    p.add_argument("--set", required=True)
    p.add_argument("--index", type=int, default=0)
    p.add_argument("--out", default="runs/sh_probe")
    b = sub.add_parser("batch")
    b.add_argument("--set", nargs="+", required=True)
    b.add_argument("--profile", required=True)
    b.add_argument("--out", required=True)
    b.add_argument("--gpus", default="0")
    b.add_argument("--per-gpu", type=int, default=2)
    b.add_argument("--budget-mult", type=float, default=3.0)
    b.add_argument("--wall-min", type=float, default=60.0)
    b.add_argument("--first", type=int, default=None)
    b.add_argument("--only", default=None, help="comma-separated scene names")
    b.add_argument("--budget-steps", type=int, default=None, help="absolute step budget (replaces --budget-mult)")
    b.add_argument("--sh-max-steps", type=int, default=None, help="Show-Harness decision cap (default 200)")
    a = ap.parse_args()
    if a.cmd == "episode":
        sc = json.loads(a.scene_json)
        r = run_episode(sc, a.profile, Path(a.out), a.budget_mult, wall_min=a.wall_min, budget_steps=a.budget_steps,
                        sh_max_steps=a.sh_max_steps)
        print(json.dumps({k: r.get(k) for k in ("success", "success_extended", "end", "first_success_step", "steps_used",
                                                 "usage", "error")}, default=str))
    elif a.cmd == "probe":
        sc = load_scenes(a.set)[a.index]
        print(json.dumps(probe(sc, Path(a.out) / sc["name"]), indent=1, default=str))
    else:
        batch(a.set, a.profile, Path(a.out), _gpus(a.gpus), a.per_gpu, a.budget_mult, a.wall_min, a.first,
              set(a.only.split(",")) if a.only else None, a.budget_steps, a.sh_max_steps)


if __name__ == "__main__":
    main()
