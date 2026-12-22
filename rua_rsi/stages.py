"""The RUA-RSI loop as separate stages, each runnable and evaluable on its own.

    observe      reality -> scene/          first frames, depth, calibration, instruction (+ private ground truth)
    build-world  scene/  -> build/          an agent builds world.xml and goal.json from the frames      [eval: world]
    practice     scene/ + build/ -> practice/   an agent writes policy.py and practises it in that world [eval: in-world]
    execute      scene/ + practice/ -> execute/ policy.py runs once on reality                           [eval: success]
    pipeline     all four in order; each agent stage may use a different backend / model

    rua-rsi observe --benchmark libero_plus --suite libero_spatial --task 349 --out runs/x/scene
    rua-rsi build-world --scene runs/x/scene --backend local --model Qwen/Qwen3.8-27B --endpoint http://localhost:8002/v1 --out runs/x/build
    rua-rsi eval-world --scene runs/x/scene --world runs/x/build          # any world folder, e.g. hand-made or `auto`
    rua-rsi practice --scene runs/x/scene --world runs/x/build --backend claude --out runs/x/practice
    rua-rsi execute --scene runs/x/scene --policy runs/x/practice --out runs/x/execute
    rua-rsi pipeline --benchmark libero_plus --suite libero_spatial --task 349 --backend local ... --out runs/x

``rua-rsi run`` (one agent session that builds, practises and writes the policy) is unchanged; the stages
exist so that world building can be measured and improved on its own, and stages can be mixed (a world from
one agent, a policy from another, a policy executed again on reality).

The scene folder keeps the evaluator's ground truth under ``scene/private/``; it is never copied into an agent's
workspace, and agents run in the same sandbox as in ``run``.
"""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from . import metrics
from .backends import get_backend
from .harness.workspace import first_frame_images, prepare_workspace, prompt_text
from .loop import REPO_ROOT, AgentSpec, TaskSpec, _start_server, audit_agent_log, execute_and_evaluate
from .reality.client import RobotClient
from .reality.libero_env import save_observation
from .sandbox import SandboxSpec

WORLD_FILES = ("world.xml", "goal.json", "notes.md", "assets", "build_world.py", "make_world.py")


def _shutdown(admin: RobotClient, proc: subprocess.Popen) -> None:
    try:
        admin._admin("shutdown")
        admin.close()
    except Exception:  # noqa: BLE001
        pass
    try:
        proc.wait(timeout=60)
    except subprocess.TimeoutExpired:
        proc.kill()


def _write(p: Path, obj: Any) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=1, default=str))


# ------------------------------------------------------------------------------------------------- observe
def observe(task: TaskSpec, out: Path) -> Path:
    """Start reality, record the first frames (and the evaluator's ground truth), stop. Returns the scene dir."""
    out = Path(out).resolve()
    (out / "private").mkdir(parents=True, exist_ok=True)
    proc, sock, _k, admin_key, _keys = _start_server(task, out / "private")
    admin = RobotClient(sock, admin_key, role="admin")
    try:
        info = admin._admin("info")
        for k in range(task.n_frames):
            if k:
                admin.wait(1)
            save_observation(admin.observe(), out / "frames", f"t{k}")
        steps_left = admin.state()["steps_left"]
        _write(out / "private" / "ground_truth_t0.json", admin._admin("debug_ground_truth"))
        _write(out / "private" / "object_boxes_t0.json", admin._admin("debug_object_boxes"))
        _write(out / "private" / "goal_info.json", admin._admin("goal_info"))
        _write(out / "private" / "info.json", info)
    finally:
        _shutdown(admin, proc)
    shutil.rmtree(out / "private" / "keys", ignore_errors=True)
    _write(out / "scene.json", {"task": task.__dict__, "instruction": info["instruction"], "max_steps": info["max_steps"],
                                "steps_left": steps_left})
    return out


def load_scene(scene: Path) -> dict[str, Any]:
    scene = Path(scene).resolve()
    s = json.loads((scene / "scene.json").read_text())
    s["task"] = TaskSpec(**{k: v for k, v in s["task"].items() if k in TaskSpec.__dataclass_fields__})
    priv = scene / "private"
    for name in ("ground_truth_t0", "object_boxes_t0", "goal_info", "info"):
        p = priv / f"{name}.json"
        s[name] = json.loads(p.read_text()) if p.exists() else {}
    s["dir"] = scene
    return s


# --------------------------------------------------------------------------------------------- agent stage
def _render(name: str, scene: dict[str, Any], minutes: int) -> str:
    text = prompt_text(name)
    for key, val in {"instruction": scene["instruction"], "max_steps": scene["steps_left"], "minutes": minutes}.items():
        text = text.replace("{" + key + "}", str(val))
    return text


def _agent_session(agent: AgentSpec, ws: Path, run_dir: Path, prompt: str, gate_budget: int | None = None) -> dict[str, Any]:
    kw: dict[str, Any] = {"auth": agent.auth, "model": agent.model, "timeout_s": agent.timeout_min * 60, "effort": agent.reasoning_effort}
    if agent.backend == "local":
        kw["endpoint"] = agent.extra.get("endpoint")
    backend = get_backend(agent.backend, **kw)
    sandbox = SandboxSpec.default() if agent.sandbox else None
    backend.build_env(sandboxed=sandbox is not None)
    images = first_frame_images(ws) if agent.backend in ("codex", "local") else []
    gate, gate_log = None, []
    if agent.practice_gate and gate_budget:
        prefix = sandbox.prefix(ws) if sandbox is not None else []

        def gate() -> str | None:
            gate_log.append(metrics.practice_gate(ws, prefix, gate_budget))
            return gate_log[-1]
    t0 = time.time()
    ares = backend.run(prompt, ws, images=images, log_path=run_dir / "agent_events.jsonl", meta_dir=run_dir / "agent", sandbox=sandbox,
                       followup=gate)
    t1 = time.time()
    return {"agent": {**agent.__dict__, "model": backend.model}, "agent_result": ares.to_json(), "practice_gate": gate_log,
            "timings": {"agent_s": round(t1 - t0 - ares.backoff_s, 1), "agent_backoff_s": ares.backoff_s},
            "timeline": metrics.timeline(ws, t0, t1),
            "audit_hits": audit_agent_log([run_dir / "agent_events.jsonl"], [str(ws), str(run_dir), "/workspace"]),
            "sandbox": sandbox}


def _workspace(scene: dict[str, Any], run_dir: Path, library: Path | None) -> Path:
    ws = run_dir / "workspace"
    prepare_workspace(ws, library)
    shutil.copytree(scene["dir"] / "frames", ws / "frames", dirs_exist_ok=True)
    return ws


def build_world(scene_dir: Path, agent: AgentSpec, out: Path, library: Path | None = None) -> dict[str, Any]:
    """Stage 1: the agent identifies the target and builds a world of the scene (no policy). Evaluated against ground truth."""
    scene = load_scene(scene_dir)
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    ws = _workspace(scene, out, library)
    prompt = _render("build_world.md", scene, max(5, int(agent.timeout_min * 0.8)))
    res = _agent_session(agent, ws, out, prompt)
    sandbox = res.pop("sandbox")
    res["stage"] = "build_world"
    res["world_eval"] = evaluate_world(scene_dir, ws, sandbox)
    res["goal_eval"] = metrics.eval_goal(metrics.load_goal(ws), scene["ground_truth_t0"], scene["goal_info"])
    _write(out / "result.json", res)
    return res


def practice(scene_dir: Path, world_dir: Path, agent: AgentSpec, out: Path, library: Path | None = None) -> dict[str, Any]:
    """Stage 2: given a world (and goal.json), the agent writes policy.py and practises it there."""
    scene = load_scene(scene_dir)
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    ws = _workspace(scene, out, library)
    src = Path(world_dir).resolve()
    src = src / "workspace" if (src / "workspace" / "world.xml").exists() else src
    for name in WORLD_FILES:
        p = src / name
        if p.is_dir():
            shutil.copytree(p, ws / name, dirs_exist_ok=True)
        elif p.exists():
            shutil.copy(p, ws / name)
    prompt = _render("practice.md", scene, max(5, int(agent.timeout_min * 0.8)))
    res = _agent_session(agent, ws, out, prompt, gate_budget=int(scene["steps_left"]))
    sandbox = res.pop("sandbox")
    res["stage"] = "practice"
    prefix = sandbox.prefix(ws) if sandbox is not None else []
    res["practice_eval"] = metrics.eval_practice(ws, prefix, agent.n_perturb)
    _write(out / "result.json", res)
    return res


def execute(scene_dir: Path, policy_dir: Path, out: Path, sandboxed: bool = True, max_steps: int | None = None) -> dict[str, Any]:
    """Stage 3: run policy.py once on reality, from the same state the frames were taken in."""
    scene = load_scene(scene_dir)
    task: TaskSpec = scene["task"]
    if max_steps:
        task.max_steps = max_steps
    out = Path(out).resolve()
    ws = out / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    src = Path(policy_dir).resolve()
    src = src / "workspace" if (src / "workspace" / "policy.py").exists() else src
    if (src / "policy.py").exists():
        shutil.copy(src / "policy.py", ws / "policy.py")
    if (src / "library").is_dir():
        shutil.copytree(src / "library", ws / "library", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    proc, sock, _k, admin_key, keys = _start_server(task, out)
    admin = RobotClient(sock, admin_key, role="admin")
    try:
        for k in range(task.n_frames):  # same pre-policy steps as when the frames were recorded
            if k:
                admin.wait(1)
        res = {"stage": "execute", "task": task.__dict__, "policy": str(src / "policy.py")}
        res.update(execute_and_evaluate(admin, sock, keys, ws, out, SandboxSpec.default() if sandboxed else None))
    finally:
        _shutdown(admin, proc)
    shutil.rmtree(out / "keys", ignore_errors=True)
    _write(out / "result.json", res)
    return res


def pipeline(task: TaskSpec, agents: dict[str, AgentSpec], out: Path, library: Path | None = None) -> dict[str, Any]:
    """observe -> build_world -> practice -> execute. ``agents`` has keys "build" and "practice"."""
    out = Path(out).resolve()
    t0 = time.time()
    scene = observe(task, out / "scene")
    b = build_world(scene, agents["build"], out / "build", library)
    p = practice(scene, out / "build", agents["practice"], out / "practice", library)
    e = execute(scene, out / "practice", out / "execute")
    summary = {"stage": "pipeline", "task": task.__dict__, "success": e.get("success"), "success_at_end": e.get("success_at_end"),
               "status": e.get("status"), "steps_used": e.get("steps_used"), "world_eval": b.get("world_eval"),
               "goal_eval": b.get("goal_eval"), "practice_eval": p.get("practice_eval"),
               "agents": {k: v.__dict__ for k, v in agents.items()},
               "timings": {"build_agent_s": b["timings"]["agent_s"], "practice_agent_s": p["timings"]["agent_s"],
                           "total_s": round(time.time() - t0, 1)},
               "usage": {"build": b["agent_result"].get("usage"), "practice": p["agent_result"].get("usage")}}
    _write(out / "result.json", summary)
    return summary


# ------------------------------------------------------------------------------------------------ world eval
EVAL_WORLD_SCRIPT = r"""
import json, sys
import numpy as np
from pathlib import Path
from rua_rsi.world.sim_robot import SimRobot
from rua_rsi.world.practice import compare
ws = Path(sys.argv[1]); out = {}
calib = json.loads((ws / "frames" / "agentview_t0_calib.json").read_text())
sim = SimRobot(str(ws / "world.xml"), img_hw=int(calib.get("height", 256)), render=True)
out["compare"] = compare(sim, ws / "frames", ws / ".eval_world")
# does the world hold still? free bodies should not move when nothing touches them
names = list(sim.object_bodies())
p0 = {n: np.array(sim.body_pos(n)) for n in names}
sim.wait(40)
out["settle_drift_cm"] = {n: round(float(np.linalg.norm(np.array(sim.body_pos(n)) - p0[n])) * 100, 2) for n in names}
print(json.dumps(out))
"""


def _image_metrics(real: np.ndarray, mine: np.ndarray, mask: np.ndarray | None) -> dict[str, float]:
    from skimage.metrics import structural_similarity

    r, m = real.astype(np.float64) / 255, mine.astype(np.float64) / 255
    mse = float(np.mean((r - m) ** 2))
    out = {"psnr_db": round(10 * np.log10(1 / max(mse, 1e-10)), 2),
           "ssim": round(float(structural_similarity(r, m, channel_axis=2, data_range=1.0)), 4)}
    if mask is not None and mask.any():
        out["object_region_abs_diff"] = round(float(np.abs(r - m)[mask].mean()), 4)
    return out


def evaluate_world(scene_dir: Path, world_ws: Path, sandbox: SandboxSpec | None = None) -> dict[str, Any]:
    """How close is a world to the real scene? Positions, sizes, depth, appearance and stability."""
    from PIL import Image

    scene = load_scene(scene_dir)
    ws = Path(world_ws).resolve()
    ws = ws / "workspace" if (ws / "workspace" / "world.xml").exists() else ws
    if not (ws / "world.xml").exists():
        return {"world_file": False}
    if not (ws / "frames").exists():
        shutil.copytree(scene["dir"] / "frames", ws / "frames")
    goal = metrics.load_goal(ws)
    out = metrics.eval_world(ws / "world.xml", scene["ground_truth_t0"], scene["goal_info"], goal)
    # sizes: matched world body's extent vs the true object's box
    try:
        out["size_errors_cm"] = _size_errors(ws / "world.xml", out.get("matched") or [], scene["object_boxes_t0"])
    except Exception as exc:  # noqa: BLE001
        out["size_error"] = f"{type(exc).__name__}: {exc}"
    prefix = sandbox.prefix(ws) if sandbox is not None else []
    inner = "/workspace" if prefix else str(ws)
    (ws / ".eval_world").mkdir(exist_ok=True)
    try:
        p = subprocess.run(prefix + [sys.executable, "-c", EVAL_WORLD_SCRIPT, inner], cwd=ws, capture_output=True, text=True, timeout=300)
        rep = json.loads(p.stdout.strip().splitlines()[-1]) if p.returncode == 0 and p.stdout.strip() else {"error": p.stderr[-800:]}
    except (subprocess.TimeoutExpired, json.JSONDecodeError) as exc:
        rep = {"error": f"{type(exc).__name__}"}
    av = (rep.get("compare") or {}).get("agentview") or {}
    out.update({k: av.get(k) for k in ("depth_mae_m", "depth_median_m", "depth_p90_m", "rgb_mean_abs_diff")})
    out["settle_drift_cm"] = rep.get("settle_drift_cm")
    if rep.get("error"):
        out["render_error"] = rep["error"]
    cmp_png = ws / ".eval_world" / "compare_agentview.png"
    if cmp_png.exists():
        im = np.asarray(Image.open(cmp_png).convert("RGB"))
        w = im.shape[1] // 3
        real, mine = im[:, :w], im[:, w:2 * w]
        depth = np.load(ws / "frames" / "agentview_t0_depth.npy")
        mask = None
        try:  # object pixels: real points more than 1 cm above the table plane
            from .perception import point_cloud
            from .world.init import estimate_table

            calib = json.loads((ws / "frames" / "agentview_t0_calib.json").read_text())
            pts = point_cloud(calib, depth, stride=1).reshape(depth.shape[0], depth.shape[1], 3)
            mask = pts[..., 2] > estimate_table(calib, depth)["top_z"] + 0.01
            if mask.shape != real.shape[:2]:
                mask = None
        except Exception:  # noqa: BLE001
            mask = None
        out["appearance"] = _image_metrics(real, mine, mask)
        shutil.copy(cmp_png, ws / "eval_compare_agentview.png")
    return out


def _size_errors(world_xml: Path, matched: list[dict[str, Any]], boxes: dict[str, Any]) -> dict[str, Any]:
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(world_xml))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    out = {}
    for mt in matched:
        b = model.body(mt["world"]).id
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for g in range(model.ngeom):
            gb = int(model.geom_bodyid[g])
            while gb not in (0, b):
                gb = int(model.body_parentid[gb])
            if gb != b:
                continue
            c, h = model.geom_aabb[g][:3], model.geom_aabb[g][3:]
            corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * h + c
            w = corners @ data.geom_xmat[g].reshape(3, 3).T + data.geom_xpos[g]
            lo, hi = np.minimum(lo, w.min(0)), np.maximum(hi, w.max(0))
        true = (boxes or {}).get(mt["true"], {}).get("size")
        if true and np.all(np.isfinite(lo)):
            mine = hi - lo
            # footprint is compared orientation-free (sorted x/y extents), height directly
            fx, tx = sorted(mine[:2]), sorted(true[:2])
            out[mt["true"]] = {"footprint_err_cm": round(float(np.mean(np.abs(np.array(fx) - np.array(tx)))) * 100, 2),
                               "height_err_cm": round(float(abs(mine[2] - true[2])) * 100, 2)}
    if out:
        out["_mean_footprint_err_cm"] = round(float(np.mean([v["footprint_err_cm"] for v in out.values()])), 2)
        out["_mean_height_err_cm"] = round(float(np.mean([v["height_err_cm"] for k, v in out.items() if not k.startswith("_")])), 2)
    return out
