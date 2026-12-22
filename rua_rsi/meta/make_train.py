"""Build sim training tasks for the meta-harness from agent-built worlds of earlier runs (10-20).

    python -m rua_rsi.meta.make_train --out meta_train/max12 --runs <batch dir>/*/run_*/ --n 12

A source run qualifies if its workspace has world.xml, success.py and goal.json naming bodies that exist, the world loads
with the practice robot, the success check runs and is false at the start (no ground truth is used). Picks are spread
over suites in the order given. Writes <out>/<task>/{world.xml, assets/, success.py, goal.json, task.json, frames/}.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path


def qualify(run: Path) -> tuple[bool, str]:
    ws = run / "workspace"
    for f in ("world.xml", "success.py", "goal.json"):
        if not (ws / f).exists():
            return False, f"no {f}"
    try:
        r = json.loads((run / "result.json").read_text())
    except (OSError, ValueError):
        return False, "no result.json"
    return True, r["info"]["instruction"]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--n", type=int, default=12)
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    from .sim_reality import SimReality

    by_suite: dict[str, list[Path]] = {}
    for r in a.runs:
        run = Path(r)
        ok, why = qualify(run)
        if not ok:
            continue
        res = json.loads((run / "result.json").read_text())
        by_suite.setdefault(res["task"]["suite"], []).append(run)
    order = []
    while any(by_suite.values()) and len(order) < 4 * a.n:  # round robin over suites
        for s in sorted(by_suite):
            if by_suite[s]:
                order.append(by_suite[s].pop(0))
    picked = 0
    for run in order:
        if picked >= a.n:
            break
        res = json.loads((run / "result.json").read_text())
        t = res["task"]
        name = f"{t['suite']}_t{t['task_id']}_i{t.get('init_index', 0)}".replace("libero_", "")
        dst = out / name
        if dst.exists():
            shutil.rmtree(dst)
        ws = run / "workspace"
        dst.mkdir()
        for f in ("world.xml", "success.py", "goal.json"):
            shutil.copy(ws / f, dst / f)
        if (ws / "assets").is_dir():
            shutil.copytree(ws / "assets", dst / "assets")
        info = res["info"]
        (dst / "task.json").write_text(json.dumps({"instruction": info["instruction"], "max_steps": info.get("max_steps"),
                                                   "img_hw": res["task"].get("img_hw", 512), "source": run.parent.name}, indent=1))
        try:
            env = SimReality(dst, 0)
            start_ok = env.success_info()["success_any_step"]
            tb, db = env._goal_bodies()
            frames = dst / "frames"
            from ..reality.libero_env import save_observation

            for k in range(3):
                if k:
                    env.wait(1)
                save_observation(env.observe(), frames, f"t{k}")
        except Exception as exc:  # noqa: BLE001
            print(f"skip {name}: {type(exc).__name__}: {exc}")
            shutil.rmtree(dst)
            continue
        if start_ok or not tb:
            print(f"skip {name}: success at the start={start_ok}, target body={tb}")
            shutil.rmtree(dst)
            continue
        picked += 1
        print(f"ok {name}: {info['instruction']!r} target={tb} destination={db}")
    print(f"{picked} tasks in {out}")


if __name__ == "__main__":
    main()
