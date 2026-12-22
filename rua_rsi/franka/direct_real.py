"""Direct baseline on the Franka station: one program written once from the first frames, run once on the robot.

    # both steps, as ``./run_trial.sh <task> direct`` does: write the program (no robot), then run it once on the robot
    python -m rua_rsi.franka.direct_real trial --handover tasks/cube_bowl --io station:station_io:RsiStationIO \\
        --out trials/direct_cube_bowl_<time> --backend codex --auth subscription --minutes 20
    # step 1 alone (no robot): an agent writes policy.py
    python -m rua_rsi.franka.direct_real write --handover tasks/cube_bowl --out direct/cube_bowl_<time>
    # step 2 alone: run a written program once
    python -m rua_rsi.franka.run_real scripted --handover tasks/cube_bowl --io station:... --policy <dir>/workspace/policy.py

The agent sees only the instruction, the first frames of the two cameras (the frames RUA-RSI's stage 1 started from),
their intrinsics and the robot API. It has no world, no practice and no robot. The rule for ``policy.py`` is the same as
for Direct on LIBERO and on the SE3 station: it defines ``run(robot)`` and imports only numpy and math. On the robot the
program runs once and nobody changes it while it runs. A trial whose agent wrote no usable program is a failed trial: it
is recorded (``scripted.json``, ``status: no_program``) and the robot does not move.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

from ..se3.direct_real import check_policy


def write(a: argparse.Namespace) -> dict[str, Any]:
    """The Direct agent writes ``policy.py`` into ``<out>/workspace`` from the task's first frames. No robot, no world."""
    from ..backends import get_backend
    from . import station
    from ..harness.workspace import prompt_text, write_py_wrapper
    from ..sandbox import SandboxSpec
    from ..se3.run_real import sandbox_works

    ho, run_dir = Path(a.handover).resolve(), Path(a.out).resolve()
    ws, meta = run_dir / "workspace", run_dir / "agent"
    if ws.exists() and any(ws.iterdir()):
        raise SystemExit(f"{ws} is not empty; use a new --out")
    ws.mkdir(parents=True, exist_ok=True)
    task = json.loads((ho / "task.json").read_text())
    if getattr(a, "instruction", None):
        task["instruction"], task["instruction_source"] = a.instruction, "given on the command line"
    (ws / "task.json").write_text(json.dumps(task, indent=1))
    shutil.copytree(ho / "frames", ws / "frames")
    (ws / "robot_api.md").write_text(prompt_text(station.prompt_name("robot_api_franka.md")))
    write_py_wrapper(ws)
    text = prompt_text(getattr(a, "prompt", None) or station.prompt_name("direct_franka.md"))
    for k, v in {"instruction": task["instruction"], "max_steps": task["max_steps"], "minutes": max(5, int(a.minutes * 0.8))}.items():
        text = text.replace("{" + k + "}", str(v))
    (run_dir / "prompt.md").write_text(text)
    kw: dict[str, Any] = {"auth": a.auth, "model": a.model, "timeout_s": a.minutes * 60, "effort": None}
    if a.backend == "local":
        kw["endpoint"] = a.endpoint
    works = sandbox_works()
    if a.sandbox == "on" and not works:
        raise SystemExit("--sandbox on: bubblewrap is missing or cannot run here (apt install bubblewrap), or use --sandbox off")
    use_sb = a.sandbox == "on" or (a.sandbox == "auto" and works)
    if a.backend == "codex":
        # as in run_real.trial: where bubblewrap cannot create namespaces, Codex's own sandbox cannot either
        own_fails = sys.platform.startswith("linux") and shutil.which("bwrap") is not None and not works
        kw["sandbox"] = os.environ.get("RUA_RSI_CODEX_SANDBOX") or ("danger-full-access" if (use_sb or own_fails) else "workspace-write")
    b = get_backend(a.backend, **kw)
    b.build_env(sandboxed=use_sb)
    images = [ws / "frames" / f"{c}_t0.png" for c in ("side", "wrist")] if a.backend in ("codex", "local") else []
    t0 = time.time()
    res = b.run(text, ws, images=images, log_path=run_dir / "agent_events.jsonl", meta_dir=meta,
                sandbox=SandboxSpec.default() if use_sb else None)
    chk = check_policy(ws / "policy.py")
    out = {"task": task["task"], "mode": "direct (one program from the first frames, no world, no practice, no robot)",
           "frames": str(ho / "frames"), "backend": a.backend, "model": b.model, "budget": task["max_steps"],
           "minutes_limit": a.minutes, "wall_s": round(time.time() - t0, 1), "policy": str(ws / "policy.py"),
           "policy_check": chk, "agent_result": res.to_json()}
    (run_dir / "direct.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: out[k] for k in ("task", "model", "wall_s", "policy_check")}, default=str))
    if not chk["ok"]:
        print(f"[direct] policy.py is not usable as written: {chk}", file=sys.stderr)
    return out


def trial(a: argparse.Namespace) -> None:
    """One Direct trial: write the program into ``<out>/direct``, then run it once through ``--io`` (the trial is ``<out>``)."""
    from .run_real import scripted

    run_dir = Path(a.out or f"trials/direct_{Path(a.handover).name}_{time.strftime('%m%d_%H%M%S')}").resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    w = argparse.Namespace(**{**vars(a), "out": str(run_dir / "direct")})
    d = write(w)
    if not d["policy_check"]["ok"]:
        rec = {"task": d["task"], "mode": "direct", "program": d["policy"], "io": a.io, "status": "no_program",
               "error": f"the agent wrote no usable policy.py: {d['policy_check']}", "steps_used": 0, "success": False,
               "note": "a Direct trial whose agent wrote no usable program counts as a failure; the robot did not move"}
        (run_dir / "scripted.json").write_text(json.dumps(rec, indent=1, default=str))
        print(json.dumps(rec, indent=1, default=str))
        sys.exit(2)
    if not a.yes and sys.stdin.isatty():
        print(f"\n[direct] The program is written: {d['policy']}\n"
              "[direct] Check that the scene is set up as in the photo and the arm is free to move.\n"
              "[direct] Press Enter to run it once on the robot (Ctrl-C to stop here; then score this trial `no`).")
        input()
    s = argparse.Namespace(cmd="scripted", handover=a.handover, io=a.io, out=str(run_dir), instruction=a.instruction,
                           policy=d["policy"], bare=True)
    scripted(s)
    p = run_dir / "scripted.json"
    if p.exists():   # keep the writing step's summary with the trial
        rec = json.loads(p.read_text())
        rec["mode"] = "direct"
        rec["direct"] = {k: d[k] for k in ("backend", "model", "minutes_limit", "wall_s", "policy_check")}
        p.write_text(json.dumps(rec, indent=1, default=str))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m rua_rsi.franka.direct_real")
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write", help="the Direct agent writes policy.py from the first frames (no robot, no world)")
    t = sub.add_parser("trial", help="write the program, then run it once through --io")
    for x in (w, t):
        x.add_argument("--handover", required=True, help="tasks/<task>: only task.json and frames/ are given to the agent")
        x.add_argument("--out", required=(x is w))
        x.add_argument("--backend", default="codex", choices=("codex", "claude", "local"))
        x.add_argument("--auth", default="subscription", choices=("subscription", "api_key", "bedrock"))
        x.add_argument("--model", default=None, help="default: gpt-6-astra (codex; openai.gpt-6-astra on Bedrock), claude-opus-5-5 (claude)")
        x.add_argument("--endpoint")
        x.add_argument("--minutes", type=float, default=20, help="the agent's time to write the program (LIBERO's Direct: 20)")
        x.add_argument("--instruction", default=None)
        x.add_argument("--prompt", default=None)
        x.add_argument("--sandbox", choices=("auto", "on", "off"), default="auto")
    t.add_argument("--io", required=True, help="station:<module>:<Class> (the robot) or sim:<folder>[:<seed>] (a stand-in)")
    t.add_argument("--yes", action="store_true", help="run on the robot without asking for Enter after writing")
    c = sub.add_parser("check", help="check a policy.py (run(robot), numpy / math only)")
    c.add_argument("policy")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        print(json.dumps(check_policy(Path(a.policy))))
        return
    if a.model is None:
        a.model = {"codex": "openai.gpt-6-astra" if a.auth == "bedrock" else "gpt-6-astra",
                   "claude": "us.anthropic.claude-opus-5-5" if a.auth == "bedrock" else "claude-opus-5-5"}.get(a.backend)
    if sys.platform.startswith("linux"):
        os.environ.setdefault("MUJOCO_GL", "egl")
    write(a) if a.cmd == "write" else trial(a)


if __name__ == "__main__":
    main()
