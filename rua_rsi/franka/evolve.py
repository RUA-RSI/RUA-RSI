"""RUA-RSI stage 1 for the Franka station, from the first real frames of a task (no robot).

    python -m rua_rsi.franka.evolve prep --src drive/cube_bowl --out tasks/cube_bowl --task cube_bowl --instruction-file inst.txt
    python -m rua_rsi.franka.evolve one --task-dir tasks/cube_bowl --out runs/cube_bowl_opus_r0 --backend claude --auth bedrock \\
        --model us.anthropic.claude-opus-5-5 --minutes 50
    python -m rua_rsi.franka.evolve batch --tasks tasks/cube_bowl,tasks/cube_order \\
        --agents "claude|bedrock|us.anthropic.claude-opus-5-5|6,codex|bedrock|openai.gpt-6-astra|6" --gpus 0-7 --jobs 24 --out ROOT
    python -m rua_rsi.franka.evolve cross --root ROOT --task-root tasks   # every run's test_plan in every other run's world

A task dir holds ``frames/`` (``side_t0.png``, ``wrist_t0.png``, full-size copies, intrinsics) and ``task.json``.
Each run's workspace ends with ``harness.md``, ``library/skills/``, ``cameras.json``, ``scene.xml``, ``success.py``,
``contract.md``, ``goal.json`` and ``test_plan.py``; ``result.json`` has the dry runs in its own world (as built and
three perturbed copies).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from . import station

PROMPT, API = "rsi_evolve_franka.md", "robot_api_franka.md"
OUTPUTS = ("harness.md", "contract.md", "success.py", "scene.xml", "test_plan.py", "goal.json", "cameras.json")


def prep(a: argparse.Namespace) -> None:
    """A task dir from the station's recording folder (``side_rgb.png``, ``wrist_rgb.png``)."""
    from PIL import Image

    cfg = station.load_config()
    src, out = Path(a.src), Path(a.out)
    cams = json.loads((src / "cameras.json").read_text()) if (src / "cameras.json").exists() else {}
    fr = out / "frames"; fr.mkdir(parents=True, exist_ok=True)
    for cam in station.CAMERAS:
        im = Image.open(src / f"{cam}_rgb.png").convert("RGB")
        k = station.intrinsics(cfg, cam)
        n = cfg["cameras"][cam]["native"]
        if im.size != (n["width"], n["height"]):
            raise SystemExit(f"{cam}: image is {im.size}, the station config's intrinsics are for {n['width']}x{n['height']}")
        im.save(fr / f"{cam}_t0_full.png")
        im.resize((k["width"], k["height"]), Image.LANCZOS).save(fr / f"{cam}_t0.png")
        pos = rot = None
        source = "intrinsics: factory calibration of this camera; pose not provided"
        if cam == "side" and cfg["cameras"]["side"].get("pose") is not None:
            pos, rot = station.pose_pos(cfg["cameras"]["side"]["pose"]), station.pose_rot(cfg["cameras"]["side"]["pose"])
            source = "intrinsics: factory calibration; pose: " + str(cfg["cameras"]["side"].get("pose_source", "station config"))
        if cam == "wrist" and cams.get("wrist", {}).get("T_base_cam_opencv_at_capture"):
            T = [[float(x) for x in r] for r in cams["wrist"]["T_base_cam_opencv_at_capture"]]
            pos = [T[0][3], T[1][3], T[2][3]]
            rot = [[T[i][0], -T[i][1], -T[i][2]] for i in range(3)]   # OpenCV -> MuJoCo: negate the y and z columns
            source = "intrinsics: factory calibration; pose: at capture = flange pose x measured hand-eye mount"
        c = station.calib(cfg, cam, pos, rot, source)
        (fr / f"{cam}_t0_calib.json").write_text(json.dumps(c, indent=1))
        full = dict(c, **{k2: n[k2] for k2 in ("width", "height", "fx", "fy", "cx", "cy")})
        (fr / f"{cam}_t0_full_calib.json").write_text(json.dumps(full, indent=1))
    if (src / "robot_state.json").exists():
        shutil.copy(src / "robot_state.json", fr / "robot_state_t0.json")
    inst = Path(a.instruction_file).read_text().strip() if a.instruction_file else a.instruction
    task = {"task": a.task, "instruction": inst, "max_steps": int(a.max_steps),
            "source": f"first frames of the station's recording {src.name}"}
    (out / "task.json").write_text(json.dumps(task, indent=1))
    print(json.dumps(task, indent=1))


def prepare(ws: Path, task_dir: Path) -> None:
    from ..harness.workspace import prompt_text, write_py_wrapper

    ws.mkdir(parents=True, exist_ok=True)
    shutil.copytree(task_dir / "frames", ws / "frames", dirs_exist_ok=True)
    shutil.copy(task_dir / "task.json", ws / "task.json")
    (ws / "robot_api.md").write_text(prompt_text(station.prompt_name(API)))
    write_py_wrapper(ws)
    (ws / "library" / "skills").mkdir(parents=True, exist_ok=True)
    (ws / "library" / "__init__.py").touch()
    (ws / "library" / "skills" / "__init__.py").touch()


def _last_json(text: str) -> dict[str, Any] | None:
    lines = text.splitlines()
    for i in range(len(lines) - 1, -1, -1):
        if lines[i] == "{":
            try:
                return json.loads("\n".join(lines[i:]))
            except ValueError:
                return None
    return None


def practice(ws: Path, budget: int, seeds: tuple[int | None, ...] = (None, 1, 2, 3), scene: str = "scene.xml",
             policy: str = "test_plan.py", check: str = "success.py", video: bool = True, timeout: int = 1200) -> list[dict[str, Any]]:
    """Dry runs in a world, sandboxed (it is the agent's code), as built and perturbed."""
    from ..sandbox import SandboxSpec

    sb = SandboxSpec.default()
    out = []
    for s in seeds:
        cmd = ["./py", "-m", "rua_rsi.franka.world", "--scene", scene, "--policy", policy, "--check", check, "--max-steps", str(budget)]
        if s is not None:
            cmd += ["--perturb-seed", str(s)]
        elif video:
            cmd += ["--video", "eval_practice.mp4"]
        row: dict[str, Any] = {"perturb_seed": s}
        try:
            p = subprocess.run(sb.prefix(ws) + cmd, capture_output=True, text=True, timeout=timeout)
            rep = _last_json(p.stdout) or {}
            row.update(success=bool(rep.get("success")), success_any_step=rep.get("success_any_step"),
                       steps_used=rep.get("steps_used"), policy=(rep.get("policy") or {}).get("status"),
                       error=(rep.get("policy") or {}).get("error") or rep.get("error") or rep.get("check_error"))
        except subprocess.TimeoutExpired:
            row.update(success=False, error="timeout")
        out.append(row)
    return out


def outputs(ws: Path) -> dict[str, Any]:
    sk = sorted(str(p.relative_to(ws)) for p in (ws / "library" / "skills").glob("*.py") if p.name != "__init__.py")
    h = ws / "harness.md"
    return {**{f: (ws / f).exists() for f in OUTPUTS}, "skills": sk,
            "harness_lines": len(h.read_text(errors="ignore").splitlines()) if h.exists() else 0}


def run_one(a: argparse.Namespace) -> dict[str, Any]:
    from ..backends import get_backend
    from ..harness.workspace import prompt_text
    from ..sandbox import SandboxSpec

    task_dir, run_dir = Path(a.task_dir).resolve(), Path(a.out).resolve()
    task = json.loads((task_dir / "task.json").read_text())
    ws, meta = run_dir / "workspace", run_dir / "agent"
    run_dir.mkdir(parents=True, exist_ok=True)
    prepare(ws, task_dir)
    text = prompt_text(getattr(a, "prompt", None) or station.prompt_name(PROMPT))
    if getattr(a, "seed_library", None):   # stage 1 seeded with a general harness (RUA-RSI-Meta)
        seed = Path(a.seed_library).resolve()
        shutil.copy(seed / "harness.md", ws / "library" / "general_harness.md")
        for f in (seed / "library" / "skills").glob("*.py"):
            if f.name != "__init__.py":
                shutil.copy(f, ws / "library" / "skills" / f.name)
        old = "- `library/`: notes and skills from earlier work (may be empty). Your skills go in `library/skills/`."
        new = ("- `library/`: a general harness, `library/general_harness.md`, and its skills in `library/skills/`, developed "
               "earlier. Start from them: reuse what fits this task, fix what does not, and write this task's own `harness.md`.")
        text = text.replace(old, new, 1)
    for k, v in {"instruction": task["instruction"], "max_steps": task["max_steps"], "minutes": max(5, int(a.minutes * 0.8))}.items():
        text = text.replace("{" + k + "}", str(v))
    (run_dir / "prompt.md").write_text(text)
    kw: dict[str, Any] = {"auth": a.auth, "model": a.model, "timeout_s": a.minutes * 60, "effort": None}
    if a.backend == "local":
        kw["endpoint"] = a.endpoint
    if a.backend == "codex" and os.environ.get("RUA_RSI_CODEX_SANDBOX"):
        kw["sandbox"] = os.environ["RUA_RSI_CODEX_SANDBOX"]
    b = get_backend(a.backend, **kw)
    sandbox = SandboxSpec.default()
    b.build_env(sandboxed=True)
    images = [ws / "frames" / f"{c}_t0.png" for c in station.CAMERAS] if a.backend in ("codex", "local") else []
    t0 = time.time()
    res = b.run(text, ws, images=images, log_path=run_dir / "agent_events.jsonl", meta_dir=meta, sandbox=sandbox)
    result: dict[str, Any] = {"task": task["task"], "backend": a.backend, "model": b.model, "minutes": a.minutes,
                              "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
                              "agent_result": res.to_json(), "wall_s": round(time.time() - t0, 1), "outputs": outputs(ws)}
    if all((ws / f).exists() for f in ("scene.xml", "test_plan.py", "success.py", "cameras.json")):
        result["practice"] = practice(ws, int(task["max_steps"]))
        result["own_world_successes"] = sum(1 for r in result["practice"] if r.get("success"))
    (run_dir / "result.json").write_text(json.dumps(result, indent=1, default=str))
    return result


_lock = threading.Lock()


def batch(a: argparse.Namespace) -> None:
    from ..batch import parse_gpus

    gpus = parse_gpus(a.gpus)
    root = Path(a.out).resolve(); root.mkdir(parents=True, exist_ok=True)
    jobs = []
    for t in a.tasks.split(","):
        td = Path(t).resolve(); tname = json.loads((td / "task.json").read_text())["task"]
        for spec in a.agents.split(","):
            parts = spec.split("|")
            backend, auth, model, reps = parts[0], parts[1], parts[2], int(parts[3])
            minutes = float(parts[4]) if len(parts) > 4 else a.minutes
            tag = {"claude": "opus", "codex": "astra", "local": "gemini"}.get(backend, backend)
            for r in range(reps):
                name = f"{tname}_{tag}_{a.prefix}{r}"
                if (root / name / "result.json").exists():
                    continue
                jobs.append((name, td, backend, auth, model, minutes))
    # interleave tasks and models so a partial batch still covers all of them
    jobs.sort(key=lambda j: (int(j[0].rsplit(a.prefix, 1)[-1]), j[0]))
    print(f"[franka] {len(jobs)} jobs", flush=True)
    counter = [0]

    def go(j: tuple) -> None:
        name, td, backend, auth, model, minutes = j
        with _lock:
            g = gpus[counter[0] % len(gpus)]; counter[0] += 1
            time.sleep(a.gap)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, MUJOCO_EGL_DEVICE_ID=g)
        cmd = [sys.executable, "-m", "rua_rsi.franka.evolve", "one", "--task-dir", str(td), "--out", str(root / name),
               "--backend", backend, "--auth", auth, "--model", model, "--minutes", str(minutes)]
        if a.seed_library:
            cmd += ["--seed-library", a.seed_library]
        (root / name).mkdir(parents=True, exist_ok=True)
        print(f"[franka] start {name} on GPU {g}", flush=True)
        t0 = time.time()
        with open(root / name / "stdout.log", "w") as f:
            try:
                subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=minutes * 60 * 2 + 2400)
            except subprocess.TimeoutExpired:
                pass
        r = json.loads((root / name / "result.json").read_text()) if (root / name / "result.json").exists() else {}
        print(f"[franka] done  {name}: own-world {r.get('own_world_successes')}/4, harness {r.get('outputs', {}).get('harness.md')}, "
              f"{round((time.time() - t0) / 60, 1)} min", flush=True)

    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        list(ex.map(go, jobs))
    print("[franka] all done", flush=True)


def cross(a: argparse.Namespace) -> None:
    """Every run's test_plan.py (with its skills and cameras.json) in every other run's world of the same task, judged by
    that world's success.py, with that world's side camera perturbed (seed 1): independently built worlds stand in for
    the real scene's uncertainty."""
    root = Path(a.root).resolve()
    runs = [p for p in sorted(root.iterdir()) if (p / "result.json").exists()
            and all((p / "workspace" / f).exists() for f in ("scene.xml", "test_plan.py", "success.py", "cameras.json"))]
    by_task: dict[str, list[Path]] = {}
    for p in runs:
        by_task.setdefault(json.loads((p / "result.json").read_text())["task"], []).append(p)
    out: dict[str, Any] = {}
    for task, rs in by_task.items():
        budget = json.loads((Path(a.task_root) / task / "task.json").read_text())["max_steps"]

        def one(pair: tuple[Path, Path]) -> dict[str, Any]:
            plan, world = pair
            tmp = root / "_cross" / f"{plan.name}__in__{world.name}"
            if (tmp / "cell.json").exists():
                return json.loads((tmp / "cell.json").read_text())
            if tmp.exists():
                shutil.rmtree(tmp)
            shutil.copytree(world / "workspace", tmp, ignore=shutil.ignore_patterns("*.mp4", "real", "__pycache__"), symlinks=True)
            shutil.rmtree(tmp / "library", ignore_errors=True)
            shutil.copytree(plan / "workspace" / "library", tmp / "library", ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copy(plan / "workspace" / "test_plan.py", tmp / "plan_under_test.py")
            r = practice(tmp, int(budget), seeds=(1,), policy="plan_under_test.py", video=False)[0]
            cell = {"plan": plan.name, "world": world.name, **r}
            (tmp / "cell.json").write_text(json.dumps(cell))
            return cell

        pairs = [(p, w) for p in rs for w in rs if p != w]
        with ThreadPoolExecutor(max_workers=a.jobs) as ex:
            cells = list(ex.map(one, pairs))
        out[task] = cells
        for p in rs:
            ok = [c for c in cells if c["plan"] == p.name]
            print(f"{task} {p.name}: cross {sum(1 for c in ok if c.get('success'))}/{len(ok)}", flush=True)
    (root / "cross.json").write_text(json.dumps(out, indent=1, default=str))


NOOP = "def run(robot):\n    return None\n"


def layouts(a: argparse.Namespace) -> None:
    """Every run's dry run in every run's layouts of the same task: each world's ``scene.xml`` and up to ``--variants``
    other layouts its agent wrote (``scene*.xml``), judged by that world's success check with its side camera perturbed
    (seed 1). For tasks whose scene changes between episodes, the agents' own layouts stand in for the episodes the robot
    will see. A layout that already holds the goal before any motion (a no-op policy succeeds) is not counted."""
    runs: list[Path] = []
    for r in a.root.split(","):
        root = Path(r).resolve()
        runs += [p for p in sorted(root.iterdir()) if (p / "result.json").exists()
                 and all((p / "workspace" / f).exists() for f in ("scene.xml", "test_plan.py", "success.py", "cameras.json"))]
    out_root = Path(a.out).resolve(); out_root.mkdir(parents=True, exist_ok=True)
    by_task: dict[str, list[Path]] = {}
    for p in runs:
        by_task.setdefault(json.loads((p / "result.json").read_text())["task"], []).append(p)

    def scenes(world: Path) -> list[str]:
        extra = sorted(f.name for f in (world / "workspace").glob("scene*.xml") if f.name != "scene.xml")
        return ["scene.xml"] + extra[: a.variants]

    def cell(plan: Path | None, world: Path, scene: str, budget: int) -> dict[str, Any]:
        tag = "noop" if plan is None else plan.name
        tmp = out_root / "cells" / f"{tag}__in__{world.name}__{scene[:-4]}"
        if (tmp / "cell.json").exists():
            return json.loads((tmp / "cell.json").read_text())
        if tmp.exists():
            shutil.rmtree(tmp)
        shutil.copytree(world / "workspace", tmp, ignore=shutil.ignore_patterns("*.mp4", "real", "__pycache__"), symlinks=True)
        if plan is None:
            (tmp / "plan_under_test.py").write_text(NOOP)
            seeds: tuple[int | None, ...] = (None,)
        else:
            shutil.rmtree(tmp / "library", ignore_errors=True)
            shutil.copytree(plan / "workspace" / "library", tmp / "library", ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copy(plan / "workspace" / "test_plan.py", tmp / "plan_under_test.py")
            seeds = (1,)
        r = practice(tmp, budget, seeds=seeds, scene=scene, policy="plan_under_test.py", video=False)[0]
        c = {"plan": tag, "world": world.name, "scene": scene, **r}
        (tmp / "cell.json").write_text(json.dumps(c))
        for f in list(tmp.iterdir()):      # keep only the verdict
            if f.name != "cell.json":
                shutil.rmtree(f) if f.is_dir() and not f.is_symlink() else f.unlink()
        return c

    report: dict[str, Any] = {}
    only = set(a.tasks.split(",")) if a.tasks else None
    for task, rs in by_task.items():
        if only and task not in only:
            continue
        budget = int(json.loads((Path(a.task_root) / task / "task.json").read_text())["max_steps"])
        lay = [(w, sc) for w in rs for sc in scenes(w)]
        with ThreadPoolExecutor(max_workers=a.jobs) as ex:
            noop = list(ex.map(lambda ws: cell(None, ws[0], ws[1], budget), lay))
        valid = [(w, sc) for (w, sc), c in zip(lay, noop) if not c.get("success") and not c.get("error")]
        trivial = [f"{w.name}/{sc}" for (w, sc), c in zip(lay, noop) if c.get("success")]
        broken = [f"{w.name}/{sc}: {str(c.get('error'))[:80]}" for (w, sc), c in zip(lay, noop) if c.get("error")]
        pairs = [(p, w, sc) for p in rs for (w, sc) in valid]
        with ThreadPoolExecutor(max_workers=a.jobs) as ex:
            cells = list(ex.map(lambda x: cell(x[0], x[1], x[2], budget), pairs))
        rows = []
        for p in rs:
            own = [c for c in cells if c["plan"] == p.name and c["world"] == p.name]
            oth = [c for c in cells if c["plan"] == p.name and c["world"] != p.name]
            rows.append({"run": p.name, "own_layouts": [sum(1 for c in own if c.get("success")), len(own)],
                         "other_layouts": [sum(1 for c in oth if c.get("success")), len(oth)]})
        rows.sort(key=lambda r: (-(r["own_layouts"][0] + r["other_layouts"][0]), -r["own_layouts"][0], r["run"]))
        report[task] = {"layouts": len(valid), "trivial": trivial, "broken": broken, "runs": rows, "cells": cells}
        for r in rows:
            print(f"{task} {r['run']}: own layouts {r['own_layouts'][0]}/{r['own_layouts'][1]}, "
                  f"other layouts {r['other_layouts'][0]}/{r['other_layouts'][1]}", flush=True)
    name = "layouts.json" if not only else "layouts_" + "_".join(sorted(only)) + ".json"
    (out_root / name).write_text(json.dumps(report, indent=1, default=str))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m rua_rsi.franka.evolve")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("--src", required=True); p.add_argument("--out", required=True); p.add_argument("--task", required=True)
    p.add_argument("--instruction"); p.add_argument("--instruction-file"); p.add_argument("--max-steps", type=int, default=12000)
    o = sub.add_parser("one")
    o.add_argument("--task-dir", required=True); o.add_argument("--out", required=True)
    o.add_argument("--backend", default="claude"); o.add_argument("--auth", default="bedrock"); o.add_argument("--model")
    o.add_argument("--endpoint"); o.add_argument("--minutes", type=float, default=50); o.add_argument("--prompt")
    b = sub.add_parser("batch")
    b.add_argument("--tasks", required=True); b.add_argument("--agents", required=True, help="backend|auth|model|reps[|minutes],...")
    b.add_argument("--gpus", default="0-7"); b.add_argument("--jobs", type=int, default=24); b.add_argument("--out", required=True)
    b.add_argument("--minutes", type=float, default=50); b.add_argument("--gap", type=float, default=4.0); b.add_argument("--prefix", default="r")
    for x in (o, b):
        x.add_argument("--seed-library", help="a harness folder (harness.md + library/skills) to start from (RUA-RSI-Meta)")
    c = sub.add_parser("cross")
    c.add_argument("--root", required=True); c.add_argument("--task-root", required=True); c.add_argument("--jobs", type=int, default=16)
    lo = sub.add_parser("layouts")
    lo.add_argument("--root", required=True, help="one or more stage-1 roots, comma separated")
    lo.add_argument("--task-root", required=True); lo.add_argument("--out", required=True)
    lo.add_argument("--variants", type=int, default=3); lo.add_argument("--jobs", type=int, default=24)
    lo.add_argument("--tasks", help="only these tasks (comma separated)")
    a = ap.parse_args(argv)
    {"prep": prep, "one": run_one, "batch": batch, "cross": cross, "layouts": layouts}[a.cmd](a)


if __name__ == "__main__":
    main()
