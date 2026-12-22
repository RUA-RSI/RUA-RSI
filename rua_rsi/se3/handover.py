"""Assemble the hand-over for the SE3 station from the chosen stage-1 runs (evaluator side).

    python -m rua_rsi.se3.handover --pick press_number=<run dir>,hanoi=<run dir> --select sel/summary.json \\
        --task-root real_inputs --out real_robot/se3

Layout:
    README.md                     how to run (written separately)
    robot_api.md                  the robot API the harness and skills use
    tasks/<task>/                 one folder per task, the input of ``run_real --handover``
        harness.md                the procedure for the real episode
        library/skills/*.py       the functions it calls
        contract.md, goal.json    what stage 1 found in the first frames and how success is checked
        scene.xml, success.py     the agent's own world of the scene and its success check
        test_plan.py              the scripted dry run of the harness (also a smoke test on the station)
        task.json, frames/        the instruction, the step budget and the first frames + calibration it worked from
        practice.mp4, compare_*   the dry run in the agent's world; its renders next to the real frames
        provenance.json           which run, model, time and how it scored in selection
    code/rua_rsi/                 the RUA-RSI package (adapter, reality server, live runner), without evaluator-only parts
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

TASK_FILES = ("harness.md", "contract.md", "goal.json", "notes.md", "scene.xml", "success.py", "test_plan.py", "practice.mp4",
              "compare_topdown.png", "compare_wrist_left.png", "compare_wrist_right.png")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m rua_rsi.se3.handover")
    ap.add_argument("--pick", required=True); ap.add_argument("--select"); ap.add_argument("--task-root", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--code", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    sel = json.loads(Path(a.select).read_text()) if a.select else {}
    pkg = Path(__file__).resolve().parent.parent
    shutil.copy(pkg / "harness" / "prompts" / "robot_api_se3real.md", out / "robot_api.md")
    for item in a.pick.split(","):
        task, run = item.split("=", 1); run = Path(run); ws = run / "workspace"
        dst = out / "tasks" / task
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True)
        for f in TASK_FILES:
            if (ws / f).exists():
                shutil.copy(ws / f, dst / f)
        for f in list(ws.glob("*.md")) + list(ws.glob("*.json")):   # notes the harness may point to (practice_results.md ...)
            if f.name != "robot_api.md" and not (dst / f.name).exists():
                shutil.copy(f, dst / f.name)
        if not (dst / "practice.mp4").exists() and (ws / "eval_practice.mp4").exists():
            shutil.copy(ws / "eval_practice.mp4", dst / "practice.mp4")   # the selection's dry run in the agent's world
        shutil.copytree(ws / "library", dst / "library", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        # the first frames as given to stage 1, plus any images the agent saved next to them (crops it refers to)
        shutil.copytree(Path(a.task_root) / task / "frames", dst / "frames")
        for f in (ws / "frames").glob("*.png"):
            if not (dst / "frames" / f.name).exists():
                shutil.copy(f, dst / "frames" / f.name)
        shutil.copy(Path(a.task_root) / task / "task.json", dst / "task.json")
        res = json.loads((run / "result.json").read_text())
        key = run.name + "@" + run.parent.name
        prov = {"run": key, "backend": res.get("backend"), "model": res.get("model"), "minutes_limit": res.get("minutes"),
                "own_world_successes": res.get("own_world_successes"), "practice": res.get("practice"),
                "selection": sel.get(key), "stage": "RUA-RSI v2 stage 1: world built from the first real frames only (no depth); "
                "harness and skills developed and tested in that world"}
        (dst / "provenance.json").write_text(json.dumps(prov, indent=1, default=str))
        print(f"[handover] {task}: {key}")
    if a.code:
        dst = out / "code" / "rua_rsi"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(pkg, dst, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "hidden", "top_calib.json"))
        for f in ("pyproject.toml",):
            if (pkg.parent / f).exists():
                shutil.copy(pkg.parent / f, out / "code" / f)
        print(f"[handover] code -> {dst}")


if __name__ == "__main__":
    main()
