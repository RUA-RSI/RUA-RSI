"""XPolicyLab policy ``RUA_RSI``: one RoboDojo episode driven by an RUA-RSI agent outside this process.

For each episode: save the first frames (every camera: RGB, depth, calibration; the robot state) into
``<run_root>/<task>_L<layout>/frames``, write ``ready.json``, wait for the WSL driver to write ``go.json`` (and, for the
direct method, ``policy.py``), run the policy against :class:`RoboDojoRobot`, hold until RoboDojo ends the episode, and
write ``result.json``. RoboDojo itself decides success (its reward check at every step) and the step limit.
"""

from __future__ import annotations

import ast
import json
import os
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from .robot import RoboDojoRobot, StepBudgetExceeded

ALLOWED_IMPORTS = {"numpy", "math"}
N_FRAMES = 3


def _save(obs: dict[str, Any], out: Path, tag: str) -> None:
    from PIL import Image

    out.mkdir(parents=True, exist_ok=True)
    for alias, cam in obs["cameras"].items():
        Image.fromarray(cam["rgb"]).save(out / f"{alias}_{tag}.png")
        if cam["depth"] is not None:
            np.save(out / f"{alias}_{tag}_depth.npy", cam["depth"])
        (out / f"{alias}_{tag}_calib.json").write_text(json.dumps(cam["calib"], indent=1))
    (out / f"state_{tag}.json").write_text(json.dumps(obs["state"], indent=1))


def _plain(v: Any) -> Any:
    if hasattr(v, "detach"):
        v = v.detach().cpu().numpy()
    if isinstance(v, np.ndarray):
        return np.round(v.astype(float), 5).tolist()
    return v


def ground_truth(task_env: Any) -> dict[str, Any]:
    """Every scene instance's world pose and oriented bounding box at t0 (for scoring worlds only: written under the
    episode's ``private/``, which never reaches an agent's workspace)."""
    lm = task_env.scene_manager.layout_manager
    labels: dict[str, Any] = {}
    for recs in lm.object_records_by_type.values():
        for rec in recs.layout_records_by_env[0]:
            if rec.get("inst_name"):
                labels[rec["inst_name"]] = rec.get("label")
    out: dict[str, Any] = {"env_origin": _plain(lm.scene_manager.env_origins[0]), "objects": {}}
    for inst, kind in lm.instance_type_by_env[0].items():
        if kind not in ("rigid", "articulation", "geometry", "garment", "dynamic"):
            continue
        rec: dict[str, Any] = {"type": kind, "label": labels.get(inst)}
        try:
            pos, rot = lm.get_instance_pose(0, inst_name=inst, relative=False)
            rec["pos"], rec["quat_wxyz"] = _plain(pos), _plain(rot)
        except Exception as exc:  # noqa: BLE001
            rec["pose_error"] = f"{type(exc).__name__}: {exc}"
        try:
            rec["bbox_vertices"] = _plain(lm.get_instance_bbox_vertices(inst, 0))
        except Exception as exc:  # noqa: BLE001
            rec["bbox_error"] = f"{type(exc).__name__}: {exc}"
        try:
            rec["description"] = lm.get_label_descriptions(0, inst_name=inst)
        except Exception:  # noqa: BLE001
            pass
        out["objects"][inst] = rec
    return out


def check_policy(src: str) -> list[str]:
    problems = []
    try:
        tree = ast.parse(src)
    except SyntaxError as exc:
        return [f"syntax error: {exc}"]
    for node in ast.walk(tree):
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else (
            [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
        for n in names:
            if n.split(".")[0] not in ALLOWED_IMPORTS:
                problems.append(f"import not allowed: {n} (only numpy and math)")
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) in {"__import__", "exec", "eval", "open", "compile"}:
            problems.append(f"call not allowed: {node.func.id}")  # type: ignore[attr-defined]
        if isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            problems.append(f"dunder attribute not allowed: {node.attr}")
    if not any(isinstance(n, ast.FunctionDef) and n.name == "run" for n in tree.body):
        problems.append("policy.py must define run(robot)")
    return problems


class _RobotView:
    """What the policy holds: the public API only (no TASK_ENV, no manager)."""

    _PUBLIC = ("observe", "state", "move_to", "move_both", "move_delta", "gripper", "open_gripper", "close_gripper",
               "wait", "step_raw", "go_home", "pixel_to_world", "world_to_pixel")

    def __init__(self, robot: RoboDojoRobot) -> None:
        for name in self._PUBLIC:
            object.__setattr__(self, name, getattr(robot, name))

    def __setattr__(self, *a: Any) -> None:
        raise AttributeError("read-only")


LIVE_METHODS = {"observe", "state", "move_to", "move_delta", "move_both", "gripper", "open_gripper", "close_gripper",
                "wait", "step_raw", "go_home"}


def _json_default(v: Any) -> Any:
    if hasattr(v, "detach") or isinstance(v, np.ndarray):
        return _plain(v)
    if isinstance(v, np.generic):
        return v.item()
    return str(v)


def _write_atomic(path: Path, obj: Any) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, default=_json_default))
    os.replace(tmp, path)


def serve_live(robot: RoboDojoRobot, ep: Path, minutes: float) -> dict[str, Any]:
    """The live modes (online, rsi stage 2): run the robot calls the WSL bridge (``rua_rsi.robodojo.bridge``) hands in
    as ``rpc/req_<n>.json``, one at a time, and answer each with ``rpc/resp_<n>.json``. ``observe`` writes its images
    under ``rpc/obs_<n>/`` and answers with their names. Ends at ``rpc/end.json`` or after ``minutes``."""
    from PIL import Image

    rpc = ep / "rpc"
    rpc.mkdir(exist_ok=True)
    t_end = time.time() + minutes * 60
    n_calls, n_budget = 0, 0
    while time.time() < t_end and not (rpc / "end.json").exists():
        reqs = sorted(p for p in rpc.glob("req_*.json") if not (rpc / p.name.replace("req_", "resp_")).exists())
        if not reqs:
            time.sleep(0.02)
            continue
        req_p = reqs[0]
        resp_p = rpc / req_p.name.replace("req_", "resp_")
        try:
            req = json.loads(req_p.read_text())
        except ValueError:
            time.sleep(0.02)  # not fully written yet
            continue
        method, args, kwargs = req.get("method"), req.get("args") or [], req.get("kwargs") or {}
        n_calls += 1
        try:
            if method not in LIVE_METHODS:
                raise ValueError(f"method {method!r} is not available")
            if method == "observe":
                obs = robot.observe()
                d = rpc / f"obs_{req_p.stem[4:]}"
                d.mkdir(exist_ok=True)
                cams = {}
                for alias, cam in obs["cameras"].items():
                    Image.fromarray(cam["rgb"]).save(d / f"{alias}.png")
                    if cam["depth"] is not None:
                        np.save(d / f"{alias}_depth.npy", cam["depth"])
                    cams[alias] = {"rgb": f"{d.name}/{alias}.png",
                                   "depth": f"{d.name}/{alias}_depth.npy" if cam["depth"] is not None else None,
                                   "calib": cam["calib"]}
                result: Any = {"cameras": cams, "state": obs["state"]}
            else:
                result = getattr(robot, method)(*args, **kwargs)
            resp = {"ok": True, "result": result}
        except StepBudgetExceeded as exc:
            n_budget += 1
            resp = {"ok": False, "error": str(exc), "kind": "budget"}
        except Exception as exc:  # noqa: BLE001
            resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc(limit=4)[-1500:]}
        _write_atomic(resp_p, resp)
    return {"calls": n_calls, "budget_errors": n_budget, "ended_by": "end.json" if (rpc / "end.json").exists() else "time"}


def _wait_for(path: Path, minutes: float) -> bool:
    t_end = time.time() + minutes * 60
    while time.time() < t_end:
        if path.exists():
            time.sleep(1.0)  # let the writer finish
            return True
        time.sleep(2.0)
    return False


def eval_one_episode(TASK_ENV: Any, model_client: Any) -> None:  # noqa: N803 (RoboDojo's name)
    root = Path(os.environ["RUA_RSI_RD_RUN_ROOT"])
    layout = int(TASK_ENV.env_seeds[0])
    ep = root / f"{TASK_ENV.task_name}_L{layout}"
    ep.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {"task": TASK_ENV.task_name, "layout": layout, "layout_set": TASK_ENV.eval_seed,
                              "step_lim": int(TASK_ENV.step_lim), "timings": {}}
    t0 = time.time()
    robot = RoboDojoRobot(TASK_ENV)
    obs0 = robot.observe()
    instruction = TASK_ENV.get_obs().get("instruction") or getattr(TASK_ENV, "instruction", "")
    if isinstance(instruction, (list, tuple)):
        instruction = instruction[0] if instruction else ""
    result["instruction"] = instruction
    _save(obs0, ep / "frames", "t0")
    try:
        gt = ground_truth(TASK_ENV)
    except Exception as exc:  # noqa: BLE001
        gt = {"error": f"{type(exc).__name__}: {exc}"}
    (ep / "private").mkdir(exist_ok=True)
    (ep / "private" / "ground_truth_t0.json").write_text(json.dumps(gt, indent=1, default=str))
    for k in range(1, N_FRAMES):
        robot.wait(1)
        _save(robot.observe(), ep / "frames", f"t{k}")
    (ep / "ready.json").write_text(json.dumps({"task": TASK_ENV.task_name, "layout": layout, "instruction": instruction,
                                               "max_steps": robot.steps_left(), "step_lim": int(TASK_ENV.step_lim),
                                               "cameras": sorted(obs0["cameras"]), "time": time.time()}, indent=1))
    result["timings"]["frames_s"] = round(time.time() - t0, 1)
    if os.environ.get("RUA_RSI_RD_CAPTURE_ONLY") == "1":  # frames and ground truth only (for world building)
        result.update({"capture_only": True, "success": False, "steps_used": robot.steps_used()})
        (ep / "result.json").write_text(json.dumps(result, indent=1, default=str))
        return
    go = ep / "go.json"
    ok = _wait_for(go, float(os.environ.get("RUA_RSI_RD_WAIT_MIN", "60")))
    result["timings"]["wait_s"] = round(time.time() - t0 - result["timings"]["frames_s"], 1)
    order = json.loads(go.read_text()) if ok else {"mode": "timeout"}
    result["go"] = order
    t1 = time.time()
    if order.get("mode") == "live":
        start = robot.steps_used()
        result["live"] = serve_live(robot, ep, float(order.get("minutes", os.environ.get("RUA_RSI_RD_LIVE_MIN", "60"))))
        result["policy_steps"] = robot.steps_used() - start
    if order.get("mode") == "policy" and (ep / "policy.py").exists():
        src = (ep / "policy.py").read_text(encoding="utf-8")
        problems = check_policy(src)
        result["policy_check"] = problems
        if not problems:
            start = robot.steps_used()
            robot.deadline = time.time() + 60 * float(os.environ.get("RUA_RSI_RD_POLICY_MAX_MIN", "30"))
            robot.max_idle_calls = 3000
            try:
                ns: dict[str, Any] = {"__name__": "policy"}
                exec(compile(src, str(ep / "policy.py"), "exec"), ns)  # noqa: S102 (checked above)
                ns["run"](_RobotView(robot))
                result["policy_result"] = "returned"
            except StepBudgetExceeded as exc:
                result["policy_result"] = f"budget: {exc}"
            except Exception as exc:  # noqa: BLE001
                result["policy_result"] = f"error: {type(exc).__name__}: {exc}"
                result["policy_traceback"] = traceback.format_exc()[-3000:]
            result["policy_steps"] = robot.steps_used() - start
    if order.get("mode") == "calib" and (ep / "calib.py").exists():
        # our own calibration program (rua_rsi.robodojo.calib, copied here by the operator; never an agent's code)
        ns_c: dict[str, Any] = {"__name__": "rua_rsi_calib"}
        try:
            exec(compile((ep / "calib.py").read_text(encoding="utf-8"), str(ep / "calib.py"), "exec"), ns_c)  # noqa: S102
            result["calib"] = ns_c["run_real"](robot, TASK_ENV, ep)
        except Exception as exc:  # noqa: BLE001
            result["calib"] = {"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()[-3000:]}
    robot.deadline, robot.max_idle_calls = None, None   # the hold below steps until RoboDojo ends the episode
    result["timings"]["execute_s"] = round(time.time() - t1, 1)
    result["success_during_policy"] = bool(TASK_ENV.end_flag[0] and TASK_ENV.success[0])
    # hold still until RoboDojo ends the episode (success, or its step limit), as a policy that stops would
    while not TASK_ENV.is_episode_end():
        try:
            robot.wait(1)
        except StepBudgetExceeded:
            break
    result["success"] = bool(TASK_ENV.success[0])
    result["steps_used"] = robot.steps_used()
    result["timings"]["total_s"] = round(time.time() - t0, 1)
    (ep / "result.json").write_text(json.dumps(result, indent=1, default=str))


def eval_one_episode_batch(TASK_ENV: Any, model_client: Any) -> None:  # noqa: N803
    eval_one_episode(TASK_ENV, model_client)
