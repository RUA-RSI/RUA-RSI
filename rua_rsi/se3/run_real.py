"""One live trial on the SE3 station with a hand-over harness (RUA-RSI v2 stage 2).

    python -m rua_rsi.se3.run_real --handover tasks/press_number --io station:se3_station_io:StationIO \\
        --out trials/press_number_01 --backend claude --auth bedrock --model us.anthropic.claude-opus-5-5 --minutes 45

A live agent reads ``harness.md`` and runs short scripts on the robot through the reality socket (sandboxed: it sees only
the trial folder and the robot API), looking at the three cameras after each. Everything it does is logged in the trial
folder: its reasoning (``agent_events.jsonl``), every script (``workspace/real/steps/``), the frames after each script
(``workspace/real/``), every joint command (``commands.jsonl``) and a video of the three cameras (cameras.mp4). The operator scores the trial:
    python -m rua_rsi.se3.run_real score --trial trials/press_number_01 --success yes --notes "..."
``--io sim:<scene.xml>:<frames>`` runs the same trial against an agent-built world instead of the station (a dry run).
"""

from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HANDOVER_FILES = ("harness.md", "contract.md", "goal.json", "notes.md", "scene.xml", "success.py", "test_plan.py", "task.json")


def start_server(env: dict, run_dir: Path) -> tuple[subprocess.Popen, str, Path]:
    keys = run_dir / "keys"; keys.mkdir(parents=True, exist_ok=True); os.chmod(keys, 0o700)
    (keys / "agent.key").write_bytes(secrets.token_bytes(32)); (keys / "admin.key").write_bytes(secrets.token_bytes(32))
    sock = os.path.join(tempfile.gettempdir(), f"wrsi_se3_{secrets.token_hex(4)}.sock")
    cmd = [sys.executable, "-m", "rua_rsi.reality.server", "--benchmark", "se3_station", "--suite", "station", "--socket", sock,
           "--agent-key-file", str(keys / "agent.key"), "--admin-key-file", str(keys / "admin.key")]
    log = open(run_dir / "server.log", "w")
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, text=True, env=env)
    t0 = time.time()
    while time.time() - t0 < 300:
        line = proc.stdout.readline()
        if not line:
            if proc.poll() is not None:
                raise RuntimeError(f"station server exited; see {run_dir / 'server.log'}")
            continue
        if line.startswith('{"ready"'):
            import threading

            def _drain(f=proc.stdout, out=log):   # keep reading the server's stdout so its prints never fill the pipe
                for x in f:
                    try:
                        out.write(x); out.flush()
                    except Exception:  # noqa: BLE001
                        pass
            threading.Thread(target=_drain, daemon=True).start()
            return proc, sock, keys
    proc.kill()
    raise RuntimeError("station server did not start")


def sandbox_works() -> bool:
    """bubblewrap is installed and this kernel lets an unprivileged user start it (Ubuntu 24.04's AppArmor may not)."""
    if not shutil.which("bwrap"):
        return False
    try:
        r = subprocess.run(["bwrap", "--ro-bind", "/", "/", "--dev", "/dev", "--proc", "/proc", "--unshare-pid", "true"],
                           capture_output=True, timeout=20)
        return r.returncode == 0
    except Exception:  # noqa: BLE001
        return False


def trial(a: argparse.Namespace) -> None:
    from ..backends import get_backend
    from ..harness.workspace import prompt_text, write_py_wrapper
    from ..reality.client import RobotClient
    from ..reality.libero_env import save_observation
    from ..sandbox import SandboxSpec

    ho, run_dir = Path(a.handover).resolve(), Path(a.out).resolve()
    ws, meta = run_dir / "workspace", run_dir / "agent"
    run_dir.mkdir(parents=True, exist_ok=True); ws.mkdir(exist_ok=True)
    task = json.loads((ho / "task.json").read_text())
    if a.scale_budget and a.speed and a.speed < 1:   # slower motions use more control steps for the same moves
        task["max_steps"] = int(round(task["max_steps"] / a.speed))
        task["budget_note"] = f"max_steps scaled by 1/speed for speed {a.speed}"
    if getattr(a, "instruction", None):   # e.g. the instruction the SE3 station sent for this episode
        task["instruction"], task["instruction_source"] = a.instruction, "station"
    online = bool(getattr(a, "online", False))   # baseline: a live agent with no hand-over (only the task, frames, API)
    for f in () if online else HANDOVER_FILES:
        if (ho / f).exists():
            shutil.copy(ho / f, ws / f)
    (run_dir / "task.json").write_text(json.dumps(task, indent=1)); (ws / "task.json").write_text(json.dumps(task, indent=1))
    if not online:
        shutil.copytree(ho / "library", ws / "library", dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copytree(ho / "frames", ws / "frames", dirs_exist_ok=True)
    (ws / "robot_api.md").write_text(prompt_text("robot_api_se3real.md"))
    write_py_wrapper(ws)
    env = dict(os.environ, RUA_RSI_SE3_IO=a.io, RUA_RSI_SE3_TASK=str(run_dir / "task.json"),
               RUA_RSI_SE3_TOPCALIB=str(Path(a.topdown_calib).resolve() if a.topdown_calib else ho / "frames" / "topdown_t0_calib.json"),
               RUA_RSI_SE3_LOG=str(run_dir / "commands.jsonl"), RUA_RSI_BENCHMARK="se3_station")
    if a.speed:
        env["RUA_RSI_SE3_SPEED"] = str(a.speed)
    proc, sock, keys = start_server(env, run_dir)
    admin = RobotClient(sock, (keys / "admin.key").read_bytes(), role="admin")
    t0 = time.time()
    try:
        save_observation(admin.observe(), ws / "real", "start")      # the cameras right before the first script
        text = prompt_text(a.prompt or ("online_se3real.md" if online else "rsi_real_se3real.md"))
        for k, v in {"instruction": task["instruction"], "max_steps": task["max_steps"], "minutes": max(5, int(a.minutes * 0.8))}.items():
            text = text.replace("{" + k + "}", str(v))
        kw = {"auth": a.auth, "model": a.model, "timeout_s": a.minutes * 60, "effort": None}
        if a.backend == "local":
            kw["endpoint"] = a.endpoint
        works = sandbox_works()
        if a.sandbox == "on" and not works:
            raise SystemExit("--sandbox on: bubblewrap is missing or cannot run here; install it (apt install bubblewrap) "
                             "or use --sandbox off")
        use_sb = a.sandbox == "on" or (a.sandbox == "auto" and works)
        if a.sandbox == "auto" and not works:
            print("[run_real] bubblewrap is not usable here: the agent runs without the outer sandbox, in its workspace",
                  file=sys.stderr)
        if a.backend == "codex":   # inside our sandbox Codex's own one is redundant (and fails on some kernels)
            kw["sandbox"] = os.environ.get("RUA_RSI_CODEX_SANDBOX") or ("danger-full-access" if use_sb else "workspace-write")
        b = get_backend(a.backend, **kw)
        if a.backend == "codex":
            b.extra_args = list(getattr(b, "extra_args", []) or []) + ["-c", "sandbox_workspace_write.network_access=true"]
        if use_sb:
            sb = SandboxSpec.default()
            import dataclasses
            sb = dataclasses.replace(sb, extra_ro=[(sock, "/tmp/reality.sock"), (str(keys / "agent.key"), "/tmp/agent.key")])
        else:   # the agent's scripts find the robot through this file (see rua_rsi.harness.real_step)
            sb = None
            (ws / ".reality.json").write_text(json.dumps({"socket": sock, "key_file": str(keys / "agent.key")}))
        b.build_env(sandboxed=use_sb)
        res = b.run(text, ws, log_path=run_dir / "agent_events.jsonl", meta_dir=meta, sandbox=sb)
        st = admin.state()
        steps = [json.loads(l) for l in (ws / "real" / "log.jsonl").read_text().splitlines()] if (ws / "real" / "log.jsonl").exists() else []
        out = {"task": task["task"], "mode": "online (live agent, no hand-over)" if online else "trial (live agent with the hand-over)",
               "handover": None if online else str(ho), "io": a.io, "backend": a.backend, "model": b.model, "minutes_limit": a.minutes,
               "steps_used": st["steps_used"], "budget": task["max_steps"], "scripts": len(steps),
               "script_status": {s: sum(1 for x in steps if x.get("status") == s) for s in {x.get("status") for x in steps}},
               "wall_s": round(time.time() - t0, 1), "agent_result": res.to_json(), "sandbox": use_sb,
               "success": admin._admin("success_info") if a.io.startswith(("sim:", "twin:")) else None,
               "video": admin._admin("save_video", str(run_dir / "cameras.mp4"))}
        (run_dir / "trial.json").write_text(json.dumps(out, indent=1, default=str))
        print(json.dumps({k: out[k] for k in ("task", "steps_used", "scripts", "script_status", "wall_s")}, default=str))
    finally:
        try:
            admin._admin("shutdown"); admin.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()


def scripted(a: argparse.Namespace) -> None:
    """No LLM while the robot moves: run one program's ``run(robot)`` once through the adapter.

    Without ``--policy`` it runs the hand-over's ``test_plan.py`` (its scripted dry run): a smoke test of the adapter, the
    station and the skills, not the RUA-RSI method (that is ``trial``, where a live agent follows the harness and adapts
    to the cameras). With ``--policy`` it runs that file instead, e.g. the Direct baseline's ``policy.py``
    (``rua_rsi.se3.direct_real``); then only the hand-over's ``task.json`` and ``frames/`` are copied next to it."""
    import contextlib
    import importlib.util
    import io as _io
    import signal
    import traceback

    from ..reality.libero_env import save_observation
    from .robot_real import SE3Robot
    from .station_reality import make_io

    ho, run_dir = Path(a.handover).resolve(), Path(a.out).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    ws = run_dir / "workspace"
    policy = Path(a.policy).resolve() if getattr(a, "policy", None) else None
    if policy is None:
        shutil.copytree(ho, ws, dirs_exist_ok=True, ignore=shutil.ignore_patterns("*.mp4", "__pycache__"))
        prog, mode = ws / "test_plan.py", "scripted test_plan (smoke test)"
    else:
        ws.mkdir(parents=True, exist_ok=True)
        shutil.copy(ho / "task.json", ws / "task.json")
        shutil.copytree(ho / "frames", ws / "frames", dirs_exist_ok=True)
        prog, mode = ws / "policy.py", f"policy run once, nobody changing it ({policy})"
        shutil.copy(policy, prog)
    task = json.loads((ho / "task.json").read_text())
    if getattr(a, "scale_budget", False) and a.speed and a.speed < 1:   # as in trial
        task["max_steps"] = int(round(task["max_steps"] / a.speed))
        task["budget_note"] = f"max_steps scaled by 1/speed for speed {a.speed}"
    (run_dir / "task.json").write_text(json.dumps(task, indent=1))
    top = json.loads((Path(a.topdown_calib) if a.topdown_calib else ho / "frames" / "topdown_t0_calib.json").read_text())
    io = make_io(a.io)
    robot = SE3Robot(io, top, int(task["max_steps"]), log_path=run_dir / "commands.jsonl", speed=a.speed)
    real = run_dir / "real"
    with contextlib.suppress(Exception):
        save_observation(robot.observe(), real, "start")
    cwd = os.getcwd(); os.chdir(ws); sys.path.insert(0, str(ws))
    limit_s = float(getattr(a, "run_minutes", 0) or 0) * 60

    class ProgramTimeout(BaseException):   # not an Exception: the program's or the adapter's `except Exception` cannot swallow it
        pass

    def _timeout(signum, frame):  # noqa: ANN001, ARG001
        signal.alarm(5)   # if something still swallows it, ask again
        raise ProgramTimeout(f"the program ran longer than {limit_s / 60:.1f} minutes")

    t0, status, err, buf = time.time(), "finished", None, _io.StringIO()
    old = signal.signal(signal.SIGALRM, _timeout) if limit_s > 0 else None
    if limit_s > 0:
        signal.alarm(int(limit_s))
    try:
        spec = importlib.util.spec_from_file_location("scripted_program", prog)
        mod = importlib.util.module_from_spec(spec)
        with contextlib.redirect_stdout(buf):
            spec.loader.exec_module(mod)  # type: ignore[union-attr]
            mod.run(robot)
    except BaseException as exc:  # noqa: BLE001 - the program's own errors, the budget, the time limit
        if isinstance(exc, KeyboardInterrupt):
            status = "interrupted"
        else:
            status = "error"
        err = traceback.format_exc(limit=4)
    finally:
        if limit_s > 0:
            signal.alarm(0); signal.signal(signal.SIGALRM, old)
        os.chdir(cwd)
        try:
            save_observation(robot.observe(), real, "end")
        except Exception:  # noqa: BLE001 - e.g. a link left mid-call by the time limit: look once more over a new connection
            with contextlib.suppress(Exception):
                getattr(io, "close", lambda: None)()
                io2 = make_io(a.io)
                save_observation(SE3Robot(io2, top, 1).observe(), real, "end")
                getattr(io2, "close", lambda: None)()
        with contextlib.suppress(Exception):
            if robot.frames:
                import imageio.v2 as imageio
                imageio.mimsave(run_dir / "cameras.mp4", robot.frames, fps=5)
    out = {"task": task["task"], "mode": mode, "io": a.io, "status": status, "error": err, "steps_used": robot.steps,
           "budget": task["max_steps"], "wall_s": round(time.time() - t0, 1), "printed": buf.getvalue()[-4000:]}
    if getattr(io, "judged", False):
        out["success_in_stand_in"] = io.first_success_step is not None
    (run_dir / "scripted.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: out[k] for k in ("task", "status", "steps_used", "wall_s")}))
    close = getattr(io, "close", None)
    if close:
        close()


def score(a: argparse.Namespace) -> None:
    p = Path(a.trial) / "trial.json"; t = json.loads(p.read_text())
    t["success"] = a.success.lower() in ("yes", "y", "true", "1"); t["operator_notes"] = a.notes
    p.write_text(json.dumps(t, indent=1)); print(json.dumps({"task": t["task"], "success": t["success"]}))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m rua_rsi.se3.run_real")
    sub = ap.add_subparsers(dest="cmd")
    t = sub.add_parser("trial")
    for x in (t, ap):
        x.add_argument("--handover"); x.add_argument("--io"); x.add_argument("--out"); x.add_argument("--topdown-calib")
        x.add_argument("--backend", default="claude"); x.add_argument("--auth", default="bedrock")
        x.add_argument("--model", default="us.anthropic.claude-opus-5-5"); x.add_argument("--endpoint")
        x.add_argument("--minutes", type=float, default=45)
        x.add_argument("--instruction", default=None, help="the instruction to give the agent instead of the hand-over's (the station's, for an SE3 SDK episode)")
        x.add_argument("--speed", type=float, default=None, help="speed factor 0.05-1 (default 1; start a new station at 0.5)")
        x.add_argument("--sandbox", choices=("auto", "on", "off"), default="auto",
                       help="run the agent inside bubblewrap (auto: when it works on this machine; Linux only)")
        x.add_argument("--scale-budget", action="store_true", help="with --speed < 1, divide the task's max_steps by the speed "
                       "(at 0.5 the hand-overs used about 1.6x the steps of full speed)")
        x.add_argument("--prompt", default=None, help="stage-2 prompt (default rsi_real_se3real.md; meta_real_se3real.md for a "
                       "general harness, RUA-RSI v3)")
        x.add_argument("--online", action="store_true", help="baseline: a live agent with no hand-over (only task.json and "
                       "frames/ are copied; prompt online_se3real.md)")
    s = sub.add_parser("score"); s.add_argument("--trial", required=True); s.add_argument("--success", required=True); s.add_argument("--notes", default="")
    c = sub.add_parser("scripted", help="run one program's run(robot) once, no LLM: --policy, or the hand-over's test_plan.py")
    c.add_argument("--handover", required=True); c.add_argument("--io", required=True); c.add_argument("--out", required=True)
    c.add_argument("--topdown-calib"); c.add_argument("--speed", type=float, default=None)
    c.add_argument("--policy", default=None, help="a file with run(robot), e.g. the Direct baseline's policy.py")
    c.add_argument("--scale-budget", action="store_true")
    c.add_argument("--minutes", dest="run_minutes", type=float, default=0, help="stop the program after this long (0: no limit)")
    for k in ("--backend", "--auth", "--model", "--endpoint", "--instruction", "--sandbox", "--prompt"):   # as trial; unused
        c.add_argument(k, default=None)
    c.add_argument("--online", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "egl")   # headless rendering of simulated stand-ins (sim:, twin:)
    {"score": score, "scripted": scripted}.get(a.cmd, trial)(a)


if __name__ == "__main__":
    main()
