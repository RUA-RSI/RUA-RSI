"""One step of agent code on the live real scene (modes ``rsi`` and ``online``).

    ./py -m rua_rsi.harness.real_step step.py        # run step.py with ``robot`` bound to the real robot

The script runs top-level with ``robot`` (the real robot's API), ``np`` and ``math`` defined; modules under ``skills/``
and ``library/skills/`` can be imported. Every robot call is part of the one real episode: steps used here are gone, there
is no reset. After the script, the current camera frames are written to ``real/`` (``<camera>_s<k>.png``, ``_depth.npy``,
``_calib.json``) and a summary is printed: what the script printed, the error if it raised, and the robot state.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from .run_policy import check_policy_source

REAL_DIR = "real"


def source_problems(src: str) -> list[str]:
    return [p for p in check_policy_source(src) if "must define run" not in p]


def skill_problems(ws: Path) -> list[str]:
    out = []
    for d in ("library/skills",):
        for f in sorted((ws / d).glob("**/*.py")) if (ws / d).is_dir() else []:
            out += [f"{f.relative_to(ws)}: {p}" for p in source_problems(f.read_text(errors="ignore"))]
    return out


def save_frames(obs: dict, out: Path, tag: str) -> list[str]:
    from PIL import Image

    out.mkdir(parents=True, exist_ok=True)
    names = []
    for alias, cam in (obs.get("cameras") or {}).items():
        Image.fromarray(np.asarray(cam["rgb"], dtype=np.uint8)).save(out / f"{alias}_{tag}.png")
        np.save(out / f"{alias}_{tag}_depth.npy", np.asarray(cam["depth"], dtype=np.float32))
        (out / f"{alias}_{tag}_calib.json").write_text(json.dumps(cam["calib"], indent=1))
        names.append(f"{REAL_DIR}/{alias}_{tag}.png")
    return names


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("script")
    ap.add_argument("--socket", default=None)
    ap.add_argument("--key-file", default=None)
    a = ap.parse_args(argv)
    ws = Path.cwd()
    # inside the sandbox the robot is at /tmp/reality.sock; without it run_real writes the real paths to .reality.json
    link = json.loads((ws / ".reality.json").read_text()) if (ws / ".reality.json").exists() else {}
    a.socket = a.socket or link.get("socket") or "/tmp/reality.sock"
    a.key_file = a.key_file or link.get("key_file") or "/tmp/agent.key"
    out = ws / REAL_DIR
    (out / "steps").mkdir(parents=True, exist_ok=True)
    k = len(list((out / "steps").glob("step_*.py")))
    src = Path(a.script).read_text()
    (out / "steps" / f"step_{k:03d}.py").write_text(src)
    summary: dict = {"step": k, "script": a.script}
    problems = source_problems(src) + skill_problems(ws)
    if problems:
        summary.update(status="rejected", problems=problems)
        print(json.dumps(summary, indent=1))
        return
    if not Path(a.socket).exists():
        summary.update(status="no_real_robot", note="the real robot is not connected in this stage")
        print(json.dumps(summary, indent=1))
        return
    from ..reality.client import BudgetExceeded, RobotClient

    robot = RobotClient(a.socket, Path(a.key_file).read_bytes())
    sys.path.insert(0, str(ws))
    ns = {"robot": robot, "np": np, "math": math, "__name__": "__real_step__"}
    buf = io.StringIO()
    t0 = time.time()
    try:
        before = robot.state().get("steps_used")
        with contextlib.redirect_stdout(buf):
            exec(compile(src, str(Path(a.script).name), "exec"), ns)  # noqa: S102 - the agent's own code, sandboxed
        summary["status"] = "finished"
    except BudgetExceeded as exc:
        summary.update(status="budget_exhausted", error=str(exc), note="the step budget is used up: the episode is over")
    except Exception as exc:  # noqa: BLE001
        summary.update(status="error", error=f"{type(exc).__name__}: {exc}", trace=traceback.format_exc(limit=5)[-2500:])
    summary["wall_s"] = round(time.time() - t0, 1)
    printed = buf.getvalue()
    summary["printed"] = printed[-4000:]
    try:
        st = robot.state()
        summary["steps_this_call"] = (st.get("steps_used") or 0) - (before or 0)
        summary["state"] = st
        summary["frames"] = save_frames(robot.observe(), out, f"s{k}")
    except Exception as exc:  # noqa: BLE001
        summary["state_error"] = f"{type(exc).__name__}: {exc}"
    with open(out / "log.jsonl", "a") as f:
        f.write(json.dumps({kk: v for kk, v in summary.items() if kk != "printed"} | {"printed_tail": printed[-500:]}, default=str) + "\n")
    print(json.dumps(summary, indent=1, default=str))
    try:
        robot.close()
    except Exception:  # noqa: BLE001
        pass


if __name__ == "__main__":
    main()
