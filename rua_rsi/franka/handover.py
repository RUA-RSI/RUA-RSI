"""Assemble the hand-over for the Franka station from chosen stage-1 runs.

    python -m rua_rsi.franka.handover --pick cube_bowl=<run dir>,cube_order=<run dir> --out handover_franka

Layout of ``--out``:
    tasks/<task>/                one folder per task: the input of ``run_real trial --handover``
        harness.md               the procedure for the real episode (stage 2)
        library/skills/*.py      the functions it calls
        cameras.json             stage 1's estimate of the side camera's pose (the harness calibrates it on the robot)
        contract.md, goal.json   what stage 1 found in the first frames and how success is judged
        scene.xml, success.py    the agent-built simulated world of the scene and its success check (kept: a stand-in
                                 for dry runs, ``--io sim:tasks/<task>``)
        test_plan.py             the scripted dry run of the harness
        task.json, frames/       the instruction, the step budget and the first frames it worked from
        practice.mp4, compare_*  the dry run in the agent's world; its render next to the real frame
        provenance.json          which run, model, and how it did in its own world and in the others' worlds
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

TASK_FILES = ("harness.md", "contract.md", "goal.json", "notes.md", "scene.xml", "success.py", "test_plan.py", "task.json",
              "cameras.json", "practice.mp4", "eval_practice.mp4", "compare_side.png", "compare_side_overlay.png",
              "compare_wrist.png", "CHANGES.md")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m rua_rsi.franka.handover")
    ap.add_argument("--pick", required=True, help="task=<run dir>,...")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cross", help="cross.json of the stage-1 root (for provenance)")
    a = ap.parse_args(argv)
    out = Path(a.out)
    cross = json.loads(Path(a.cross).read_text()) if a.cross else {}
    for item in a.pick.split(","):
        task, run = item.split("=", 1)
        run = Path(run).resolve(); ws = run / "workspace"
        dst = out / "tasks" / task
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True)
        for f in TASK_FILES:
            if (ws / f).exists():
                shutil.copy(ws / f, dst / f)
        for f in list(ws.glob("*.md")) + list(ws.glob("*.json")):   # notes the harness may refer to
            if not (dst / f.name).exists() and f.name not in ("robot_api.md",):
                shutil.copy(f, dst / f.name)
        shutil.copytree(ws / "frames", dst / "frames")
        shutil.copytree(ws / "library", dst / "library", ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        res = json.loads((run / "result.json").read_text())
        cells = [c for c in cross.get(task, []) if c.get("plan") == run.name]
        prov = {"run": run.name, "task": task, "model": res.get("model"), "backend": res.get("backend"),
                "stage1_minutes": res.get("minutes"), "own_world": res.get("practice"),
                "cross_worlds": {"successes": sum(1 for c in cells if c.get("success")), "of": len(cells)} if cells else None}
        (dst / "provenance.json").write_text(json.dumps(prov, indent=1, default=str))
        print(json.dumps({"task": task, "from": run.name, "own_world": res.get("own_world_successes"),
                          "cross": prov["cross_worlds"]}))


if __name__ == "__main__":
    main()
