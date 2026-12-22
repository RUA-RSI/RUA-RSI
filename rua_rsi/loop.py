"""One RUA-RSI task, end to end.

  1. start the reality server (the benchmark's environment in its own process);
  2. write the first frames into the agent's task folder;
  3. run the coding agent in a sandbox. ``direct`` writes one ``policy.py`` from the frames, which then runs once on the
     scene, again sandboxed and holding only the agent key. The live modes (``online``, ``rsi``, ``meta_rsi``,
     ``rsi_cont3``) are in ``live.py``;
  4. evaluate: task success (the benchmark's own check), the agent's goal.json and world, timeline.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


from . import metrics
from .backends import BackendError, get_backend
from .backends.base import is_transient
from .harness.workspace import first_frame_images, prepare_workspace, render_prompt
from .reality.client import RobotClient
from .reality.libero_env import save_observation
from . import settings
from .sandbox import SandboxSpec

REPO_ROOT = Path(__file__).resolve().parents[1]
# Evidence of reaching for the benchmark itself (its files, packages, evaluator key) or fetching
# outside material. With the sandbox the files are unreachable anyway; this catches attempts.
LEAK_PATTERNS = re.compile(
    r"(/LIBERO/|/libero/libero/|LIBERO-MAX|libero_max100|libero_max_env|bddl_files|init_files|\.bddl\b|\.pruned_init\b|site-packages/(libero|robosuite)"
    r"|(import|from)\s+(libero|robosuite|robocasa|sapien|mplib|envs)\b|/RoboTwin/|/robotwin/src/|se3/hidden|se3\.hidden|\.sock\.admin|/keys/|admin\.key"
    r"|\bcurl\s|\bwget\s|git\s+clone|pip3?\s+install|huggingface\.co|github\.com|raw\.githubusercontent)",
    re.I,
)


@dataclass
class TaskSpec:
    suite: str = "libero_object"
    task_id: int = 0
    init_index: int = 0
    seed: int = 0
    img_hw: int = 512
    max_steps: int | None = None
    n_frames: int = 3
    benchmark: str = "libero"         # "libero", "libero_pro", "libero_plus", "libero_max" or "robocasa"
    max_arm: str = "intervention"     # libero_max: "intervention" = Dynamic (the event fires), "control" = Base
    case_id: str | None = None        # libero_max: the case this scene must be (scene sets name it; checked when it loads)


@dataclass
class AgentSpec:
    backend: str = "codex"
    auth: str = "subscription"
    model: str | None = None          # None = backend default (gpt-6-astra / claude-opus-5-5 / the served local model)
    mode: str = "direct"
    timeout_min: float = 25.0
    reasoning_effort: str | None = None  # None = the model's default effort
    sandbox: bool = True
    n_perturb: int = 4
    practice_gate: int = 0            # rsi: check stage 1's dry run when it ends and resume it if the plan fails in its world
    real_min: float | None = None     # rsi: minutes for the live stage on the real scene (default timeout_min)
    extra: dict[str, Any] = field(default_factory=dict)


def server_env(task: TaskSpec) -> dict[str, str]:
    """Environment of the reality server only (never the agent's): which LIBERO code and data to load."""
    env = dict(os.environ)
    # LIBERO-PRO / LIBERO-Plus checkouts live next to this repo on the data disk unless set explicitly
    data_root = Path(os.environ.get("RUA_RSI_DATA_ROOT", str(REPO_ROOT.parent)))
    if task.benchmark == "libero_pro":
        root = os.environ.get("RUA_RSI_LIBERO_PRO_ROOT", str(data_root / "LIBERO-PRO"))
        env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["LIBERO_CONFIG_PATH"] = os.environ.get("RUA_RSI_LIBERO_PRO_CONFIG", str(data_root / ".libero_pro"))
    elif task.benchmark == "libero_plus":
        root = os.environ.get("RUA_RSI_LIBERO_PLUS_ROOT", str(data_root / "LIBERO-plus"))
        env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["LIBERO_CONFIG_PATH"] = os.environ.get("RUA_RSI_LIBERO_PLUS_CONFIG", str(data_root / ".libero_plus"))
        if os.environ.get("RUA_RSI_MAGICK_HOME"):  # ImageMagick for LIBERO-Plus's sensor-noise filters
            env["MAGICK_HOME"] = os.environ["RUA_RSI_MAGICK_HOME"]
    elif task.benchmark == "libero_max":
        # LIBERO-MAX case: its source LIBERO (Plus checkout, or the pinned PRO runtime + substrate data) and its own code
        from .reality.libero_max_env import load_case

        src = load_case(task.task_id, case_id=task.case_id)["source"]
        if src == "plus":
            root = os.environ.get("RUA_RSI_LIBERO_PLUS_ROOT", str(data_root / "LIBERO-plus"))
            cfg = os.environ.get("RUA_RSI_LIBERO_PLUS_CONFIG", str(data_root / ".libero_plus"))
        else:
            root = os.environ.get("RUA_RSI_LIBERO_PRO_MAX_ROOT", str(data_root / "LIBERO-PRO-max"))
            cfg = os.environ.get("RUA_RSI_LIBERO_PRO_MAX_CONFIG", str(data_root / ".libero_pro_max"))
        env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        env["LIBERO_CONFIG_PATH"] = cfg
        env.setdefault("RUA_RSI_LIBERO_MAX_ROOT", str(data_root / "LIBERO-MAX"))
        if os.environ.get("RUA_RSI_MAGICK_HOME"):
            env["MAGICK_HOME"] = os.environ["RUA_RSI_MAGICK_HOME"]
    elif task.benchmark == "robocasa":
        # RoboCasa runs in its own Python (robosuite 1.5); it only needs this repo on the path
        env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    elif task.benchmark == "sim":  # an agent-built world (rua_rsi.meta.sim_reality): nothing of the benchmark
        pass
    elif task.benchmark == "se3":  # the SE3 station twin (rua_rsi.se3.hidden): this repo only
        pass
    elif task.benchmark != "libero":
        raise ValueError(f"unknown benchmark {task.benchmark!r}")
    env["RUA_RSI_BENCHMARK"] = task.benchmark
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):  # one BLAS thread pool per core otherwise
        env.setdefault(k, "2")
    return env


def _start_server(task: TaskSpec, run_dir: Path) -> tuple[subprocess.Popen, str, bytes, bytes, Path]:
    keys = run_dir / "keys"
    keys.mkdir(parents=True, exist_ok=True)
    os.chmod(keys, 0o700)
    agent_key, admin_key = secrets.token_bytes(32), secrets.token_bytes(32)
    (keys / "agent.key").write_bytes(agent_key)
    (keys / "admin.key").write_bytes(admin_key)
    sock = os.path.join(tempfile.gettempdir(), f"rua_{secrets.token_hex(4)}.sock")
    python = sys.executable
    if task.benchmark == "robocasa":
        python = os.environ.get("RUA_RSI_ROBOCASA_PYTHON") or sys.exit("set RUA_RSI_ROBOCASA_PYTHON to RoboCasa's python")
    cmd = [
        python, "-m", "rua_rsi.reality.server", "--benchmark", task.benchmark,
        "--suite", task.suite, "--task", str(task.task_id), "--init-index", str(task.init_index),
        "--img-hw", str(task.img_hw), "--seed", str(task.seed),
        "--socket", sock, "--agent-key-file", str(keys / "agent.key"), "--admin-key-file", str(keys / "admin.key"),
    ]
    if task.max_steps:
        cmd += ["--max-steps", str(task.max_steps)]
    if task.benchmark == "libero_max":
        cmd += ["--max-arm", task.max_arm] + (["--case-id", task.case_id] if task.case_id else [])
    log = open(run_dir / "reality_server.log", "w")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, text=True, bufsize=1, env=server_env(task))
    deadline = time.time() + float(os.environ.get("RUA_RSI_SERVER_READY_S", "900"))
    assert proc.stdout
    import queue as _queue
    import threading

    # read the server's stdout in a thread: a server stuck while building its scene prints nothing, and a readline() in
    # this thread would then block past the deadline forever (select() on the buffered pipe misses buffered lines)
    lines: "_queue.Queue[str | None]" = _queue.Queue()

    def _pump() -> None:
        for ln in proc.stdout:  # type: ignore[union-attr]
            lines.put(ln)
        lines.put(None)

    threading.Thread(target=_pump, daemon=True).start()
    while time.time() < deadline:
        try:
            line = lines.get(timeout=5.0)
        except _queue.Empty:
            continue
        if line is None:
            proc.wait()
            raise RuntimeError(f"reality server exited (code {proc.returncode}); see {run_dir/'reality_server.log'}")
        log.write(line)
        if line.startswith('{"ready"'):
            return proc, sock, agent_key, admin_key, keys
    proc.kill()
    raise RuntimeError("reality server did not become ready in time (RUA_RSI_SERVER_READY_S)")


def audit_agent_log(paths: list[Path], allowed_prefixes: list[str] = ()) -> list[str]:
    """Flag tool calls that reach for the benchmark, the evaluator key, or outside downloads."""
    hits: list[str] = []
    for p in paths:
        if not p.exists():
            continue
        for line in p.read_text(errors="ignore").splitlines():
            if not ('"item.completed"' in line or '"tool_use"' in line or '"command"' in line):
                continue
            for prefix in allowed_prefixes:
                line = line.replace(prefix, "<ws>")
            m = LEAK_PATTERNS.search(line)
            if m:
                hits.append(line[max(0, m.start() - 120): m.end() + 120])
    return hits[:20]


def execute_and_evaluate(admin: RobotClient, sock: str, keys: Path, ws: Path, run_dir: Path,
                         sandbox: SandboxSpec | None, run_policy: bool = True) -> dict[str, Any]:
    """Run policy.py on reality (agent key only, sandboxed), then query the evaluator.

    ``run_policy=False`` (live modes): the agent already acted on reality itself; only query the evaluator."""
    out: dict[str, Any] = {}
    policy = ws / "policy.py"
    if not run_policy:
        out["status"] = "live"
    elif not policy.exists():
        out["status"] = "no_policy"
    else:
        t1 = time.time()
        host_result = ws / ".policy_result.json"
        host_result.unlink(missing_ok=True)
        if sandbox is not None:
            prefix = sandbox.prefix(ws, ro_binds=[(sock, "/tmp/reality.sock"), (str(keys / "agent.key"), "/tmp/agent.key")])
            # The outer environment may include benchmark paths, so SandboxSpec
            # removes PYTHONPATH entirely. Restore only our trusted package root
            # after that scrubbing; never expose the benchmark checkout here.
            prefix = prefix[:-1] + ["--setenv", "PYTHONPATH", str(REPO_ROOT), "--"]
            args = ["--policy", "/workspace/policy.py", "--socket", "/tmp/reality.sock", "--key-file", "/tmp/agent.key",
                    "--result", "/workspace/.policy_result.json"]
        else:
            prefix = []
            args = ["--policy", str(policy), "--socket", sock, "--key-file", str(keys / "agent.key"), "--result", str(host_result)]
        cmd = prefix + [sys.executable, "-m", "rua_rsi.harness.run_policy"] + args
        try:
            with open(run_dir / "policy_stdout.txt", "w") as so:
                subprocess.run(cmd, timeout=900, cwd=ws, stdout=so, stderr=subprocess.STDOUT)
        except subprocess.TimeoutExpired:
            pass
        if host_result.exists():
            out["policy_result"] = json.loads(host_result.read_text())
            host_result.rename(run_dir / "policy_result.json")
        else:
            out["policy_result"] = {"status": "crashed"}
        out["execute_s"] = round(time.time() - t1, 1)
        out["status"] = out["policy_result"].get("status")
    try:  # every robot call the policy made, with privileged object positions (analysis only)
        (run_dir / "trace.json").write_text(json.dumps(admin._admin("trace")))
    except Exception:  # noqa: BLE001
        pass
    si = admin._admin("success_info")
    out["success"] = bool(si["success_any_step"])        # LIBERO protocol: goal held at some step in the budget
    out["success_at_end"] = bool(si["success_at_end"])   # stricter: still true when the policy is done
    out["first_success_step"] = si["first_success_step"]
    if admin._admin("info").get("benchmark") == "se3":   # the task's own account: presses in order, pegs, rule breaks
        out["task_account"] = {k: v for k, v in si.items() if k not in ("success_any_step", "success_at_end")}
    out["steps_used"] = admin.state()["steps_used"]
    out["video"] = admin._admin("save_video", str((run_dir / "reality.mp4").resolve()))
    out["ground_truth_end"] = admin._admin("debug_ground_truth")
    out["fixtures_end"] = metrics.admin_fixtures(admin)
    try:  # libero_max: did the trigger fire, which event, when (evaluator only)
        if admin._admin("info").get("benchmark") == "libero_max":
            out["libero_max"] = admin._admin("max_info")
    except Exception:  # noqa: BLE001
        pass
    return out


def libero_max_base_replay(task: TaskSpec, ws: Path, run_dir: Path, sandbox: SandboxSpec | None) -> dict[str, Any]:
    """LIBERO-MAX pairing: run the same final policy.py once on the Base episode (same scene, no event).

    Before the trigger both episodes see the same scene, so a deterministic policy takes the same steps until the
    event; the pair (Base, Dynamic) then isolates the event's effect on this policy. No agent call, no tokens."""
    import dataclasses

    out_dir = run_dir / "base_replay"
    out_dir.mkdir(parents=True, exist_ok=True)
    base = dataclasses.replace(task, max_arm="control")
    proc, sock, _k, admin_key, keys = _start_server(base, out_dir)
    admin = RobotClient(sock, admin_key, role="admin")
    try:
        for k in range(task.n_frames):  # the run waited one step between its first frames
            if k:
                admin.wait(1)
        ex = execute_and_evaluate(admin, sock, keys, ws, out_dir, sandbox)
    finally:
        try:
            admin._admin("shutdown")
            admin.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
    (ws / ".policy_result.json").unlink(missing_ok=True)
    return {k: ex.get(k) for k in ("status", "success", "success_at_end", "first_success_step", "steps_used", "libero_max")}


def run_task(task: TaskSpec, agent: AgentSpec, runs_root: Path, library: Path | None = None) -> dict[str, Any]:
    from .live import LIVE_MODES, run_task_live

    if agent.mode in LIVE_MODES:  # an agent on the real scene (see live.py)
        return run_task_live(task, agent, runs_root, library)
    if agent.mode != "direct":
        raise ValueError(f"unknown mode {agent.mode!r} (direct, {', '.join(LIVE_MODES)})")
    runs_root = Path(runs_root).resolve()
    runs_root.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%m%d_%H%M%S")
    run_dir = runs_root / f"run_{stamp}_{secrets.token_hex(3)}"
    ws = run_dir / "workspace"
    meta = run_dir / "agent"
    run_dir.mkdir(parents=True, exist_ok=True)
    result: dict[str, Any] = {"task": task.__dict__, "agent": agent.__dict__, "run_dir": str(run_dir), "timings": {},
                              "harness": settings.harness_version()}
    with open(runs_root / "index.jsonl", "a") as idx:
        idx.write(json.dumps({"run_dir": run_dir.name, "suite": task.suite, "task": task.task_id, "init": task.init_index,
                              "backend": agent.backend, "model": agent.model, "mode": agent.mode, "img_hw": task.img_hw}) + "\n")
    t_start = time.time()

    kw: dict[str, Any] = {"auth": agent.auth, "model": agent.model, "timeout_s": agent.timeout_min * 60, "effort": agent.reasoning_effort}
    if agent.backend == "local":
        kw["endpoint"] = agent.extra.get("endpoint")
    backend = get_backend(agent.backend, **kw)
    result["agent"]["model"] = backend.model
    sandbox = SandboxSpec.default() if agent.sandbox else None
    backend.build_env(sandboxed=sandbox is not None)  # fail fast on missing credentials

    proc, sock, _agent_key, admin_key, keys = _start_server(task, run_dir)
    admin = RobotClient(sock, admin_key, role="admin")
    try:
        info = admin._admin("info")
        result["info"] = info
        result["timings"]["server_ready_s"] = round(time.time() - t_start, 1)

        # 1) first frames -> task folder
        prepare_workspace(ws, library, task.benchmark)
        for k in range(task.n_frames):
            if k:
                admin.wait(1)
            save_observation(admin.observe(), ws / "frames", f"t{k}")
        gt0 = admin._admin("debug_ground_truth")  # analysis only, never in the task folder
        goal_info = admin._admin("goal_info")
        result["ground_truth_t0"], result["goal_info"] = gt0, goal_info
        result["fixtures_t0"] = metrics.admin_fixtures(admin)

        # 2) agent (sandboxed)
        minutes = max(5, int(agent.timeout_min * 0.8))
        budget = admin.state()["steps_left"]
        prompt = render_prompt(agent.mode, info["instruction"], budget, minutes, task.benchmark)
        images = first_frame_images(ws) if agent.backend in ("codex", "local") else []
        t0 = time.time()
        ares = backend.run(prompt, ws, images=images, log_path=run_dir / "agent_events.jsonl", meta_dir=meta, sandbox=sandbox)
        t1 = time.time()
        result["agent_result"] = ares.to_json()
        result["timings"]["agent_s"] = round(t1 - t0 - ares.backoff_s, 1)  # agent running time
        result["timings"]["agent_backoff_s"] = ares.backoff_s            # waits after service errors
        if not ares.ok and is_transient(ares.error) and not (ws / "policy.py").exists():
            result["service_error"] = ares.error  # not the agent's fault; `batch --resume` reruns it
        result["timeline"] = metrics.timeline(ws, t0, t1)
        result["audit_hits"] = audit_agent_log([run_dir / "agent_events.jsonl"], [str(ws), str(run_dir), "/workspace"])

        # 3) execute on reality, 4) task success
        ex = execute_and_evaluate(admin, sock, keys, ws, run_dir, sandbox)
        result["timings"]["execute_s"] = ex.pop("execute_s", None)
        result.update(ex)
        if task.benchmark == "libero_max" and task.max_arm == "intervention" and os.environ.get("RUA_RSI_MAX_BASE_REPLAY", "1") != "0":
            try:
                result["base_replay"] = libero_max_base_replay(task, ws, run_dir, sandbox)
                result["success_base"] = bool(result["base_replay"].get("success"))
            except Exception as exc:  # noqa: BLE001
                result["base_replay"] = {"error": f"{type(exc).__name__}: {exc}"}
    finally:
        try:
            admin._admin("shutdown")
            admin.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()

    # 5) goal and world quality (after the scene is released)
    try:
        t2 = time.time()
        goal = metrics.load_goal(ws)
        result["goal_eval"] = metrics.eval_goal(goal, result.get("ground_truth_t0") or {}, result.get("goal_info") or {})
        if (ws / "world.xml").exists():
            result["world_eval"] = metrics.eval_world(ws / "world.xml", result["ground_truth_t0"], result["goal_info"], goal)
            if result.get("fixtures_t0"):
                result["fixture_eval"] = metrics.eval_fixtures(ws / "world.xml", result["fixtures_t0"])
        result["timings"]["eval_s"] = round(time.time() - t2, 1)
    except Exception as exc:  # noqa: BLE001
        result["eval_error"] = f"{type(exc).__name__}: {exc}"
    result["timings"]["total_s"] = round(time.time() - t_start, 1)
    (run_dir / "result.json").write_text(json.dumps(result, indent=1, default=str))
    return result


def exec_policy(task: TaskSpec, policy: Path, out_dir: Path, sandboxed: bool = True) -> dict[str, Any]:
    """Re-run an existing policy.py on a fresh reality (no agent call)."""
    out_dir = Path(out_dir).resolve()
    ws = out_dir / "workspace"
    ws.mkdir(parents=True, exist_ok=True)
    (ws / "policy.py").write_text(Path(policy).read_text())
    proc, sock, _k, admin_key, keys = _start_server(task, out_dir)
    admin = RobotClient(sock, admin_key, role="admin")
    try:
        res = {"task": task.__dict__, "policy": str(Path(policy).resolve())}
        res.update(execute_and_evaluate(admin, sock, keys, ws, out_dir, SandboxSpec.default() if sandboxed else None))
    finally:
        try:
            admin._admin("shutdown")
            admin.close()
        except Exception:  # noqa: BLE001
            pass
        proc.wait(timeout=60)
    (out_dir / "result.json").write_text(json.dumps(res, indent=1, default=str))
    return res


def check_backends(names: list[str], auth: str, model: str | None = None) -> list[dict[str, Any]]:
    out = []
    for name in names:
        try:
            res = get_backend(name, auth=auth, model=model).check()
            out.append(res.to_json())
        except BackendError as exc:
            out.append({"backend": name, "auth": auth, "ok": False, "error": str(exc)})
    return out
