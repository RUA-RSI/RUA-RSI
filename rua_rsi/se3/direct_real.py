"""Direct baseline on the SE3 station: one program written once from the first frames, run once on the robot.

    python -m rua_rsi.se3.direct_real write --handover v2/tasks/press_number --out direct/press_number_astra \\
        --backend codex --auth subscription --model gpt-6-astra --minutes 20 --speed 0.5 --scale-budget

An agent sees only the instruction, the recording's first frames (the same frames RUA-RSI's stage 1 built its world from),
their calibration and the robot API. It has no world, no practice and no robot: it writes ``policy.py`` with
``run(robot)``. On the station the program then runs once with nobody changing it (``run_se3.sh`` with
``POLICY=<out>/workspace/policy.py``, i.e. ``se3sdk trial --policy``, which calls ``run_real scripted --policy``).
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import sys
import time
from pathlib import Path

from .run_real import sandbox_works

ALLOWED_IMPORTS = {"numpy", "math"}


def check_policy(path: Path) -> dict:
    """``run(robot)`` is defined and only numpy / math are imported (the same rule as LIBERO's Direct)."""
    if not path.exists():
        return {"ok": False, "why": "no policy.py"}
    try:
        tree = ast.parse(path.read_text())
    except SyntaxError as exc:
        return {"ok": False, "why": f"syntax error: {exc}"}
    bad = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            bad += [n.name for n in node.names if n.name.split(".")[0] not in ALLOWED_IMPORTS]
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                bad.append(node.module or ".")
    has_run = any(isinstance(n, ast.FunctionDef) and n.name == "run" for n in tree.body)
    return {"ok": has_run and not bad, "has_run": has_run, "bad_imports": bad, "lines": len(path.read_text().splitlines())}


def write(a: argparse.Namespace) -> None:
    from ..backends import get_backend
    from ..harness.workspace import prompt_text, write_py_wrapper
    from ..sandbox import SandboxSpec

    ho, run_dir = Path(a.handover).resolve(), Path(a.out).resolve()
    ws, meta = run_dir / "workspace", run_dir / "agent"
    if ws.exists() and any(ws.iterdir()):
        raise SystemExit(f"{ws} is not empty; use a new --out")
    ws.mkdir(parents=True, exist_ok=True)
    task = json.loads((ho / "task.json").read_text())
    if a.scale_budget and a.speed and a.speed < 1:   # the same budget as the RUA-RSI trials at this speed
        task["max_steps"] = int(round(task["max_steps"] / a.speed))
        task["budget_note"] = f"max_steps scaled by 1/speed for speed {a.speed}"
    if a.instruction:
        task["instruction"] = a.instruction
    (ws / "task.json").write_text(json.dumps(task, indent=1))
    shutil.copytree(ho / "frames", ws / "frames")
    (ws / "robot_api.md").write_text(prompt_text("robot_api_se3real.md"))
    write_py_wrapper(ws)
    text = prompt_text("direct_se3real.md")
    for k, v in {"instruction": task["instruction"], "max_steps": task["max_steps"], "minutes": max(5, int(a.minutes * 0.8))}.items():
        text = text.replace("{" + k + "}", str(v))
    kw = {"auth": a.auth, "model": a.model, "timeout_s": a.minutes * 60, "effort": None}
    if a.backend == "local":
        kw["endpoint"] = a.endpoint
    use_sb = a.sandbox == "on" or (a.sandbox == "auto" and sandbox_works())
    if a.backend == "codex":
        kw["sandbox"] = os.environ.get("RUA_RSI_CODEX_SANDBOX") or ("danger-full-access" if use_sb else "workspace-write")
    b = get_backend(a.backend, **kw)
    b.build_env(sandboxed=use_sb)
    t0 = time.time()
    res = b.run(text, ws, log_path=run_dir / "agent_events.jsonl", meta_dir=meta, sandbox=SandboxSpec.default() if use_sb else None)
    chk = check_policy(ws / "policy.py")
    out = {"task": task["task"], "mode": "direct (one program from the first frames, no world, no practice)",
           "handover_frames": str(ho / "frames"), "backend": a.backend, "model": b.model, "budget": task["max_steps"],
           "minutes_limit": a.minutes, "wall_s": round(time.time() - t0, 1), "policy": str(ws / "policy.py"),
           "policy_check": chk, "agent_result": res.to_json()}
    (run_dir / "direct.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps({k: out[k] for k in ("task", "model", "wall_s", "policy_check")}, default=str))
    if not chk["ok"]:
        print(f"[direct] policy.py is not usable as written: {chk}", file=sys.stderr)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m rua_rsi.se3.direct_real")
    sub = ap.add_subparsers(dest="cmd", required=True)
    w = sub.add_parser("write", help="the Direct agent writes policy.py from the first frames (no robot, no world)")
    w.add_argument("--handover", required=True, help="v2/tasks/<task>: only task.json and frames/ are used")
    w.add_argument("--out", required=True)
    w.add_argument("--backend", default="codex"); w.add_argument("--auth", default="subscription")
    w.add_argument("--model", default="gpt-6-astra"); w.add_argument("--endpoint")
    w.add_argument("--minutes", type=float, default=20, help="the agent's time (LIBERO's Direct: 20 minutes)")
    w.add_argument("--instruction", default=None, help="instead of the hand-over's instruction")
    w.add_argument("--speed", type=float, default=None); w.add_argument("--scale-budget", action="store_true")
    w.add_argument("--sandbox", choices=("auto", "on", "off"), default="auto")
    c = sub.add_parser("check", help="check a policy.py (run(robot), numpy / math only)"); c.add_argument("policy")
    a = ap.parse_args(argv)
    if a.cmd == "write":
        write(a)
    else:
        print(json.dumps(check_policy(Path(a.policy))))


if __name__ == "__main__":
    main()
