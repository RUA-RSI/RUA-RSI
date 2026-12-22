"""Meta-harness RSI (10-20): the agent evolves its own general harness + skills in simulation; the result goes to real.

Three levels:
  * the meta-harness (ours, fixed): the simulator APIs (agent-built worlds, scripted practice, randomized live
    episodes behind the real robot's interface, renders), their tools, the evolution protocol (``prompts/meta_proposer.md``);
  * the harness (the agent's, evolving): ``harness.md`` + ``library/skills/``, a version per proposal, kept with its
    scores and full episode records in ``<out>/store`` (``rua_rsi.meta.store``);
  * the real run: a live agent on the real scene with a frozen version (mode ``meta_real``).

Protocol (Meta-Harness, with the controls that keep self-evolution honest):
  * the proposer reads the whole store: every version's code, scores and raw episode records (agent events, scripts,
    outputs, camera frames) plus the world's privileged state over the episode and a milestone summary;
  * three splits: training tasks (the proposer sees their records and worlds, not their success checks), validation tasks
    (never shown to the proposer; versions are selected on them) and the real test sets (locked, used once at the end);
  * a critic (a different model) flags task-specific content in each change and the proposer must remove or generalize
    it; changes are limited in size; every other iteration one proposal is a pruning pass;
  * parents: one proposal starts from the best version on validation, the other from an archive sample weighted by
    validation score and by how few children a version already has (DGM);
  * every change carries a prediction (which training episodes it should fix), checked after evaluation (AHE).

    python -m rua_rsi.meta.evolve --out runs/meta_opus --train meta_train/mix24_train --val meta_train/mix24_val \
        --iterations 5 --candidates 2 --seeds 101,102 --backend claude --model claude-opus-5-5 --gpus 0-7 --jobs 12
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
import random
import shutil
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from . import store as st

SEED_HARNESS = """# Harness

(No harness yet: this is the starting point. Work out how to do the task from the cameras and the robot API.)
"""
SEED_CHANGES = "v0: the seed, an empty harness and no skills.\n"
_gpu_lock = threading.Lock()
_gpu_next = [0]


def _gpu(gpus: list[str]) -> str:
    """Round robin over the GPUs, skipping those too full to start on (RUA_RSI_GPU_MEM_CAP_MB, see batch._gpus_full)."""
    from ..batch import _gpus_full

    while True:
        with _gpu_lock:
            full = _gpus_full()
            for _ in range(len(gpus)):
                g = gpus[_gpu_next[0] % len(gpus)]
                _gpu_next[0] += 1
                if g not in full:
                    return g
        time.sleep(30)


def _wait_pause(backend: str, auth: str = "subscription") -> None:
    pause = os.environ.get("RUA_RSI_PAUSE_FILE")
    while backend == "claude" and auth != "bedrock" and pause and os.path.exists(pause):
        time.sleep(60)


def link_copy(src: Path, dst: Path, ignore: Any = None) -> None:
    """Copy a tree with hard links (same disk): cheap, and the copy can be read in the sandbox."""
    def cp(s: str, d: str) -> None:
        try:
            os.link(s, d)
        except OSError:
            shutil.copy2(s, d)
    shutil.copytree(src, dst, copy_function=cp, ignore=ignore, dirs_exist_ok=True, symlinks=False)


# ------------------------------------------------------------------------------------------------ evaluation
def sim_tasks(d: Path | str | None) -> list[Path]:
    return sorted(p for p in Path(d).iterdir() if (p / "task.json").exists()) if d else []


def run_episode_se3real(a: argparse.Namespace, version: Path, task: Path, seed: int, dest: Path, split: str) -> dict[str, Any]:
    """One live episode with a harness version in an agent-built world of a real station scene (benchmark se3real): the
    world stands in for the real robot behind the same adapter and reality socket (``rua_rsi.se3.run_real``), and the
    world's own success.py judges it. ``task`` holds task.json, frames/ (the real first frames) and world/."""
    runs = Path(a.out).resolve() / "episodes" / split / version.name / f"{task.name}_s{seed}"
    runs.mkdir(parents=True, exist_ok=True)
    ho = runs / "handover"
    if ho.exists():
        shutil.rmtree(ho)
    ho.mkdir()
    shutil.copy(version / "harness.md", ho / "harness.md")
    shutil.copytree(version / "library", ho / "library", ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(task / "task.json", ho / "task.json")
    shutil.copytree(task / "frames", ho / "frames")
    w = (task / "world").resolve()
    io = f"sim:{w / 'scene.xml'}:{(task / 'frames').resolve()}:{w / 'success.py'}:{seed}"
    trial = runs / "trial"
    cmd = [sys.executable, "-m", "rua_rsi.se3.run_real", "trial", "--handover", str(ho), "--io", io, "--out", str(trial),
           "--backend", a.backend, "--auth", "none" if a.backend == "local" else a.auth, "--minutes", str(a.live_min),
           "--prompt", "meta_real_se3real.md"]
    if a.model:
        cmd += ["--model", a.model]
    if a.endpoint:
        cmd += ["--endpoint", a.endpoint]
    t: dict[str, Any] = {}
    for attempt in range(3):
        if trial.exists():
            shutil.rmtree(trial)
        _wait_pause(a.backend, a.auth)
        g = _gpu(a.gpus)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, MUJOCO_EGL_DEVICE_ID="0")
        with open(runs / f"stdout_{attempt}.log", "w") as log_f:
            try:
                subprocess.run(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, timeout=a.live_min * 60 * 2 + 900)
            except subprocess.TimeoutExpired:
                pass
        t = json.loads((trial / "trial.json").read_text()) if (trial / "trial.json").exists() else {}
        err = str((t.get("agent_result") or {}).get("error") or "")
        from ..backends.base import is_transient
        if t and not (is_transient(err) and not t.get("scripts")):
            break
    dest.mkdir(parents=True, exist_ok=True)
    s = t.get("success") or {}
    tj = json.loads((task / "task.json").read_text())
    row = {"task": task.name, "seed": seed, "success": bool(s.get("success_any_step")), "success_at_end": None,
           "steps_used": t.get("steps_used"), "budget": tj.get("max_steps"), "real_steps": t.get("scripts"),
           "status": "live" if t.get("scripts") else ("no_result" if not t else "no_real_step"),
           "instruction": tj.get("instruction"), "world": str(task.name), "check_error": s.get("check_error"),
           "agent_s": t.get("wall_s"), "agent_error": (t.get("agent_result") or {}).get("error"),
           "cost_usd": (t.get("agent_result") or {}).get("cost_usd")}
    ws = trial / "workspace"
    if (ws / "real").is_dir():
        shutil.copytree(ws / "real", dest / "real", ignore=shutil.ignore_patterns("*.npy"), dirs_exist_ok=True)
    for src, name in ((ws / "notes.md", "notes.md"), (ws / "goal.json", "goal.json"), (trial / "agent" / "prompt.md", "prompt.md"),
                      (trial / "agent_events.jsonl", "agent_events.jsonl")):
        if src.exists():
            shutil.copy(src, dest / name)
    fm = (t.get("agent_result") or {}).get("final_message")
    if fm:
        (dest / "final.md").write_text(fm)
    (dest / "result.json").write_text(json.dumps(row, indent=1, default=str))
    return row


def run_episode(a: argparse.Namespace, version: Path, task: Path, seed: int, dest: Path, split: str) -> dict[str, Any]:
    if (dest / "result.json").exists():
        return json.loads((dest / "result.json").read_text())
    if getattr(a, "benchmark", "sim") == "se3real":
        return run_episode_se3real(a, version, task, seed, dest, split)
    runs = Path(a.out).resolve() / "episodes" / split / version.name / f"{task.name}_s{seed}"
    runs.mkdir(parents=True, exist_ok=True)
    task_arg, extra_env = "0", {}
    if getattr(a, "benchmark", "sim") in ("libero", "robocasa"):   # a development scene of a public benchmark, live in its own simulator
        tj = json.loads((task / "task.json").read_text())
        if tj.get("benchmark") == "robocasa" and "seed" in tj:   # RoboCasa: the scene is (task, seed); one fixed seed per scene
            seed = int(tj["seed"])
        bench = ["--benchmark", tj["benchmark"], "--suite", tj["suite"], "--init", str(tj.get("init", 0)), "--img-hw", "512"]
        task_arg = str(tj["task"])
        if tj.get("cases"):   # LIBERO-MAX: the case file that gives this scene its event
            cases = Path(tj["cases"])   # as written, or relative to this repository
            extra_env["RUA_RSI_LIBERO_MAX_CASES"] = str((cases if cases.exists() else Path(__file__).parents[2] / cases).resolve())
    elif getattr(a, "benchmark", "sim") == "se3":   # the SE3 station twin: the task by name, the layout by seed
        bench = ["--benchmark", "se3", "--suite", json.loads((task / "task.json").read_text())["task"], "--img-hw", "360"]
    else:
        bench = ["--benchmark", "sim", "--suite", str(task.resolve())]
    cmd = [sys.executable, "-m", "rua_rsi.cli", "run", *bench, "--task", task_arg,
           "--seed", str(seed), "--mode", "meta_real", "--library", str((version / "library").resolve()),
           "--backend", a.backend, "--auth", "none" if a.backend == "local" else a.auth, "--timeout-min", str(a.live_min),
           "--runs-root", str(runs)]
    if a.model:
        cmd += ["--model", a.model]
    if a.endpoint:
        cmd += ["--endpoint", a.endpoint]
    res: list[Path] = []
    r: dict[str, Any] = {}
    for attempt in range(3):
        _wait_pause(a.backend, a.auth)
        g = _gpu(a.gpus)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, MUJOCO_EGL_DEVICE_ID=g, **extra_env)
        with open(runs / f"stdout_{attempt}.log", "w") as log_f:
            try:
                subprocess.run(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT, timeout=a.live_min * 60 * 2 + 900)
            except subprocess.TimeoutExpired:
                pass
        res = sorted(runs.glob("run_*/result.json"), key=lambda p: p.stat().st_mtime)
        r = json.loads(res[-1].read_text()) if res else {}
        if r and not r.get("service_error"):
            break
    return record_episode(r, res[-1].parent if res else None, dest, task, seed)


def milestones(trace: list[dict[str, Any]], goal: dict[str, Any]) -> dict[str, Any]:
    """What the world's privileged state says happened (the agent never sees it): closest approach of the gripper to the
    target, whether the target was lifted while the gripper was closed, and where target and destination ended."""
    tb = ((goal.get("targets") or [{}])[0] or {}).get("body")
    db = (goal.get("destination") or {}).get("body") if isinstance(goal.get("destination"), dict) else None
    rows = [e for e in trace if isinstance(e.get("objects"), dict) and tb in e["objects"]]
    if not tb or not rows:
        return {"note": "no privileged trace for the target"}
    import math

    t0 = rows[0]["objects"][tb]
    out: dict[str, Any] = {"target": tb, "destination": db, "target_start": t0}
    dmin, first_close, lifted, lift_step = 9.0, None, 0.0, None
    for e in rows:
        p, eef = e["objects"][tb], e.get("eef_after") or [0, 0, 0]
        d = math.dist(p[:2], eef[:2])
        if d < dmin:
            dmin = d
        if d < 0.03 and first_close is None:
            first_close = e.get("steps_after")
        dz = p[2] - t0[2]
        if dz > lifted:
            lifted = dz
            if dz > 0.03 and lift_step is None and e.get("gripper_command") == "closed":
                lift_step = e.get("steps_after")
    last = rows[-1]["objects"]
    out.update(closest_gripper_target_xy_m=round(dmin, 3), first_within_3cm_step=first_close,
               max_target_rise_m=round(lifted, 3), lifted_while_closed_step=lift_step, target_end=last.get(tb))
    if db and db in last:
        out["destination_end"] = last[db]
        out["target_destination_end_xy_m"] = round(math.dist(last[tb][:2], last[db][:2]), 3)
        out["target_above_destination_end_m"] = round(last[tb][2] - last[db][2], 3)
    moved = [k for k in last if k in rows[0]["objects"] and math.dist(last[k][:2], rows[0]["objects"][k][:2]) > 0.02]
    out["objects_moved_over_2cm"] = moved
    return out


def record_episode(r: dict[str, Any], run_dir: Path | None, dest: Path, task: Path, seed: int) -> dict[str, Any]:
    """Copy what the proposer needs from one episode (no depth maps, no keys), with the world's privileged state."""
    dest.mkdir(parents=True, exist_ok=True)
    info = r.get("info") or {}
    row = {"task": task.name, "seed": seed, "success": bool(r.get("success")), "success_at_end": bool(r.get("success_at_end")),
           "steps_used": r.get("steps_used"), "budget": info.get("max_steps"), "real_steps": r.get("real_steps"),
           "status": r.get("status") or ("no_result" if not r else None), "service_error": r.get("service_error"),
           "instruction": info.get("instruction"), "randomization": info.get("randomization"),
           "agent_s": (r.get("timings") or {}).get("agent_s"), "agent_error": (r.get("agent_result") or {}).get("error")}
    if r.get("task_account"):
        row["task_account"] = r["task_account"]
    if run_dir is not None:
        ws = run_dir / "workspace"
        if (ws / "real").is_dir():
            shutil.copytree(ws / "real", dest / "real", ignore=shutil.ignore_patterns("*.npy"), dirs_exist_ok=True)
        for src, name in ((ws / "notes.md", "notes.md"), (ws / "goal.json", "goal.json"), (ws / ".last_message.txt", "final.md"),
                          (run_dir / "agent" / "prompt.md", "prompt.md"), (run_dir / "agent_events.jsonl", "agent_events.jsonl")):
            if src.exists():
                shutil.copy(src, dest / name)
        try:
            trace = json.loads((run_dir / "trace.json").read_text())
            slim = [{k: e.get(k) for k in ("method", "args", "kwargs", "ok", "steps_after", "eef_after", "gripper_command",
                                            "gripper_opening_m", "objects")} for e in trace]
            (dest / "privileged_trace.json").write_text(json.dumps(slim))
            goal = json.loads((task / "goal.json").read_text())
            row["milestones"] = milestones(trace, goal)
        except (OSError, ValueError):
            pass
    (dest / "result.json").write_text(json.dumps(row, indent=1, default=str))
    return row


def evaluate(a: argparse.Namespace, versions: list[Path], pool: ThreadPoolExecutor) -> None:
    """Training episodes go to <store>/v<k>/eval (the proposer reads them); validation episodes to <out>/val/v<k> (hidden)."""
    out = Path(a.out).resolve()
    jobs = []
    for v in versions:
        jobs += [(v, t, s, v / "eval" / f"{t.name}_s{s}", "train") for t in sim_tasks(a.train) for s in a.seeds]
        jobs += [(v, t, s, out / "val" / v.name / "eval" / f"{t.name}_s{s}", "val") for t in sim_tasks(a.val)
                 for s in (getattr(a, "val_seeds", None) or a.seeds)]
    futs = [(pool.submit(run_episode, a, v, t, s, d, split), v, split) for v, t, s, d, split in jobs]
    rows: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for f, v, split in futs:
        try:
            rows.setdefault((v.name, split), []).append(f.result())
        except Exception as exc:  # noqa: BLE001
            rows.setdefault((v.name, split), []).append({"task": "?", "seed": -1, "success": False, "status": f"error: {exc}"})
    for v in versions:
        for split, path in (("train", v / "score.json"), ("val", out / "val" / v.name / "score.json")):
            eps = sorted(rows.get((v.name, split), []), key=lambda e: (e["task"], e["seed"]))
            if not eps:
                continue
            n_ok = sum(bool(e.get("success")) for e in eps)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"n": len(eps), "success": n_ok, "rate": n_ok / max(1, len(eps)), "episodes": eps}, indent=1))
        check_predictions(v)
        log(a, f"{v.name}: train {st.score(v).get('success')}/{st.score(v).get('n')}  val {val_score(a, v).get('success')}/{val_score(a, v).get('n')}")


def val_score(a: argparse.Namespace, v: Path) -> dict[str, Any]:
    p = Path(a.out).resolve() / "val" / v.name / "score.json"
    return json.loads(p.read_text()) if p.exists() else {}


def select_best(a: argparse.Namespace) -> Path:
    """Best on validation (ties: training score, then the later version); training score alone without a validation set."""
    store = Path(a.out).resolve() / "store"
    cands = [v for v in st.versions(store) if st.score(v)]
    key = (lambda v: (val_score(a, v).get("rate", -1), st.score(v).get("rate", -1), int(v.name[1:]))) if a.val else \
          (lambda v: (st.score(v).get("rate", -1), int(v.name[1:])))
    return max(cands, key=key)


def sample_parent(a: argparse.Namespace, rng: random.Random) -> Path:
    """DGM-style archive sampling: weight = (validation or training rate + 0.05) / (1 + children)."""
    store = Path(a.out).resolve() / "store"
    cands = [v for v in st.versions(store) if st.score(v)]
    kids: dict[str, int] = {}
    for v in st.versions(store):
        m = json.loads((v / "meta.json").read_text()) if (v / "meta.json").exists() else {}
        if m.get("parent"):
            kids[m["parent"]] = kids.get(m["parent"], 0) + 1
    w = [((val_score(a, v) if a.val else st.score(v)).get("rate", 0) + 0.05) / (1 + kids.get(v.name, 0)) for v in cands]
    return rng.choices(cands, weights=w, k=1)[0]


def check_predictions(v: Path) -> None:
    """AHE-style: compare the parent -> v change's predictions with what the evaluation showed."""
    p = v / "predictions.json"
    if not p.exists():
        return
    try:
        preds = json.loads(p.read_text())
    except ValueError:
        return
    ok = {f"{e['task']}_s{e['seed']}": bool(e.get("success")) for e in st.score(v).get("episodes", [])}
    out = []
    for pr in preds if isinstance(preds, list) else []:
        eps = [e for e in (pr.get("fixes") or []) if isinstance(e, str)]
        hit = [e for e in eps if ok.get(e)]
        out.append({"change": str(pr.get("change", ""))[:200], "predicted_fixed": eps, "now_successful": hit,
                    "held": f"{len(hit)}/{len(eps)}"})
    (v / "prediction_check.json").write_text(json.dumps(out, indent=1))


def validate(cand: Path, py: str) -> list[str]:
    from ..harness.run_policy import check_policy_source
    from ..metrics import unknown_robot_calls

    probs = []
    h = cand / "harness.md"
    if not h.exists() or len(h.read_text(errors="ignore").strip()) < 20:
        probs.append("harness.md is missing or empty")
    elif len(h.read_text(errors="ignore").splitlines()) > 400:
        probs.append(f"harness.md has {len(h.read_text(errors='ignore').splitlines())} lines; the limit is 400")
    skills = sorted((cand / "library" / "skills").glob("**/*.py")) if (cand / "library" / "skills").is_dir() else []
    for f in skills:
        src = f.read_text(errors="ignore")
        rel = f.relative_to(cand)
        probs += [f"{rel}: {p}" for p in check_policy_source(src) if "must define run" not in p]
        probs += [f"{rel}: calls robot.{n}, which the robot does not have" for n in unknown_robot_calls(f)]
    mods = [".".join(f.relative_to(cand).with_suffix("").parts) for f in skills if f.name != "__init__.py"]
    if mods:
        code = "import importlib,sys\nfor m in sys.argv[1:]:\n    importlib.import_module(m)\n"
        p = subprocess.run([py, "-c", code] + mods, cwd=cand, capture_output=True, text=True, timeout=120)
        if p.returncode:
            probs.append("importing the skills failed:\n" + (p.stderr or p.stdout)[-1500:])
    return probs


def version_files(v: Path) -> dict[str, str]:
    out = {"harness.md": (v / "harness.md").read_text(errors="ignore") if (v / "harness.md").exists() else ""}
    for f in sorted((v / "library" / "skills").glob("**/*.py")) if (v / "library" / "skills").is_dir() else []:
        out[str(f.relative_to(v))] = f.read_text(errors="ignore")
    return out


def change(parent: Path, cand: Path) -> tuple[str, int, int, int]:
    """Unified diff parent -> candidate, number of changed lines, and the sizes (lines) of both."""
    fa, fb = version_files(parent), version_files(cand)
    diff, n = [], 0
    for k in sorted(set(fa) | set(fb)):
        d = list(difflib.unified_diff(fa.get(k, "").splitlines(), fb.get(k, "").splitlines(), f"{parent.name}/{k}", f"candidate/{k}", lineterm=""))
        diff += d
        n += sum(1 for x in d if x[:1] in "+-" and not x.startswith(("+++", "---")))
    size = lambda f: sum(len(t.splitlines()) for t in f.values())  # noqa: E731
    return "\n".join(diff), n, size(fa), size(fb)


PRUNE_NOTE = """
## This proposal is a pruning pass
Make the harness and the skills **shorter and simpler** without losing what the successful episodes relied on: remove rules
and code that the records show did not help, merge duplicates, turn task-specific items into general ones or drop them,
and simplify long procedures. The result must be at most 85% of `{parent}`'s size (lines of `harness.md` plus skills) and
must not add new behaviour.
"""


def propose(a: argparse.Namespace, k: int, parent: Path, prune: bool = False) -> Path | None:
    from ..backends import get_backend
    from ..harness.workspace import prepare_workspace, prompt_text
    from ..sandbox import SandboxSpec
    from .critic import critique

    out = Path(a.out).resolve()
    pdir = out / "proposals" / f"p{k:03d}"
    ws = pdir / "workspace"
    if ws.exists():
        shutil.rmtree(ws)
    se3real = getattr(a, "benchmark", "sim") == "se3real"
    se3 = getattr(a, "benchmark", "sim") in ("se3", "se3real")
    prepare_workspace(ws, None, "se3" if se3 else "libero")  # robot_api.md and ./py (the library folder is unused here)
    if se3real:   # the real station: RGB only, the station's controller in every world
        (ws / "robot_api.md").write_text(prompt_text("robot_api_se3real.md"))
        pyw = ws / "py"; pyw.write_text(pyw.read_text().replace("exec ", "export RUA_RSI_SE3_CTRL=station\nexec ", 1))
    shutil.rmtree(ws / "library", ignore_errors=True)
    if not se3:
        (ws / "world_tools.md").write_text(prompt_text("world_tools.md"))
    if not se3 and (Path(__file__).parent.parent / "harness" / "prompts" / "sim_tools.md").exists():
        (ws / "sim_tools.md").write_text(prompt_text("sim_tools.md"))
    link_copy(out / "store", ws / "store")
    link_copy(Path(a.train).resolve(), ws / "train")
    for f in list((ws / "train").glob("*/success.py")) + list((ws / "train").glob("*/world/success.py")):
        f.unlink()   # the proposer sees the goal, not the checker
    shutil.copytree(parent, ws / "candidate", ignore=shutil.ignore_patterns("eval", "eval_stage1", "score*.json", "meta.json",
                                                                             "prediction*.json", "__pycache__"))
    (ws / "candidate" / "CHANGES.md").write_text(f"(started as a copy of {parent.name}: describe your changes here)\n")
    (ws / "candidate" / "predictions.json").write_text("[]\n")
    nv = len(st.versions(out / "store"))
    prompt = prompt_text(os.environ.get("RUA_RSI_META_PROPOSER_PROMPT")   # e.g. a held-out-task variant
                         or ("meta_proposer_se3real.md" if se3real else "meta_proposer_se3.md" if se3 else "meta_proposer.md"))
    if prune:
        prompt = prompt.replace("## What you have", PRUNE_NOTE + "\n## What you have", 1)
    for key, val in {"minutes": max(5, int(a.proposer_min * 0.8)), "live_minutes": a.live_min, "parent": parent.name,
                     "n_versions": nv, "n_train": len(sim_tasks(a.train)), "seeds": ",".join(map(str, a.seeds)),
                     "max_change": a.max_change}.items():
        prompt = prompt.replace("{" + key + "}", str(val))
    kw: dict[str, Any] = {"auth": "none" if a.backend == "local" else a.auth, "model": a.model,
                          "timeout_s": a.proposer_min * 60, "effort": None}
    if a.backend == "local":
        kw["endpoint"] = a.endpoint
    backend = get_backend(a.backend, **kw)
    sandbox = SandboxSpec.default()
    state: dict[str, Any] = {"n": 0, "critic": []}
    cand = ws / "candidate"

    def followup() -> str | None:
        if state["n"] >= 2:
            return None
        probs = validate(cand, str(ws / "py"))
        diff, n_changed, s_par, s_cand = change(parent, cand)
        notes = []
        if n_changed > a.max_change and not prune:
            notes.append(f"Your change touches {n_changed} lines (limit {a.max_change}). Keep the changes the records support "
                         "best and drop the rest.")
        if prune and s_cand > 0.85 * s_par:
            notes.append(f"A pruning pass must end at most 85% of {parent.name}'s size: it is {s_cand} lines against {s_par}.")
        if state["n"] == 0 and diff and a.critic:
            c = critique(diff)
            state["critic"].append(c)
            if not c["ok"]:
                log(a, f"WARNING p{k:03d}: the critic call failed ({c['error']}); this change goes on without its review")
            if c.get("flags"):
                notes.append("A reviewer flagged these additions as specific to the training tasks (not general). Remove them or "
                             "state them generally (by object category or procedure), or keep one only if you can say in "
                             "CHANGES.md why it holds for unseen tasks:\n" + "\n".join(f'- "{f["quote"]}": {f.get("why", "")}' for f in c["flags"]))
        if not (probs or notes):
            return None
        state["n"] += 1
        return "Before this version is evaluated:\n\n" + "\n\n".join(notes + (["Problems found by the harness check:\n- " + "\n- ".join(probs[:20])] if probs else []))

    _wait_pause(a.backend, a.auth)
    res = backend.run(prompt, ws, log_path=pdir / "agent_events.jsonl", meta_dir=pdir / "agent", sandbox=sandbox, followup=followup)
    (pdir / "agent_result.json").write_text(json.dumps(res.to_json(), indent=1, default=str))
    (pdir / "critic.json").write_text(json.dumps(state["critic"], indent=1))
    critic, flags = critic_status(a.critic, state["critic"]), sum(len(c.get("flags", [])) for c in state["critic"])
    probs = validate(cand, str(ws / "py"))
    if probs:
        log(a, f"p{k:03d} (parent {parent.name}): invalid, not evaluated: {probs[:3]}")
        (pdir / "invalid.json").write_text(json.dumps(probs, indent=1))
        return None
    diff, n_changed, s_par, s_cand = change(parent, cand)
    with _gpu_lock:
        v = out / "store" / f"v{len(st.versions(out / 'store'))}"
        v.mkdir(parents=True)
    for name in ("harness.md", "CHANGES.md", "predictions.json"):
        if (cand / name).exists():
            shutil.copy(cand / name, v / name)
    shutil.copytree(cand / "library", v / "library", ignore=shutil.ignore_patterns("__pycache__"))
    (v / "meta.json").write_text(json.dumps({"parent": parent.name, "proposal": pdir.name, "kind": "prune" if prune else "improve",
                                             "agent_ok": res.ok, "changed_lines": n_changed, "size_lines": s_cand,
                                             "parent_size_lines": s_par, "critic": critic, "critic_flags": flags}, indent=1))
    log(a, f"p{k:03d} ({'prune' if prune else 'improve'}, parent {parent.name}) -> {v.name}: {n_changed} lines changed, "
           f"size {s_par} -> {s_cand}, critic {critic}, {flags} flags")
    return v


def critic_status(on: bool, calls: list[dict[str, Any]]) -> str:
    """What a version's meta.json says about its review: off (--no-critic), not_called (no change to review), ok or failed."""
    if not on:
        return "off"
    return "not_called" if not calls else "ok" if all(c["ok"] for c in calls) else "failed"


def log(a: argparse.Namespace, msg: str) -> None:
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(Path(a.out) / "evolve.log", "a") as f:
        f.write(line + "\n")


def main(argv: list[str] | None = None) -> None:
    from ..batch import parse_gpus

    ap = argparse.ArgumentParser(prog="python -m rua_rsi.meta.evolve")
    ap.add_argument("--out", required=True)
    ap.add_argument("--train", required=True, help="folder of sim tasks the proposer learns from (rua_rsi.meta.make_train)")
    ap.add_argument("--val", help="folder of sim tasks for selecting versions, never shown to the proposer")
    ap.add_argument("--iterations", type=int, default=5)
    ap.add_argument("--candidates", type=int, default=2, help="proposals per iteration (in parallel, same store snapshot)")
    ap.add_argument("--seeds", default="1,2", help="randomization seeds per task in each evaluation")
    ap.add_argument("--val-seeds", default="", help="seeds for the validation tasks (default: --seeds)")
    ap.add_argument("--benchmark", default="sim", choices=("sim", "se3", "se3real", "libero", "robocasa"),
                    help="sim: agent-built worlds; se3: the SE3 station twin; se3real: worlds built from the real first frames")
    ap.add_argument("--seed-from", default="", help="a harness version folder (harness.md + library/) to start v0 from")
    ap.add_argument("--backend", default="claude")
    ap.add_argument("--auth", default="subscription")
    ap.add_argument("--model")
    ap.add_argument("--endpoint")
    ap.add_argument("--gpus", default="0")
    ap.add_argument("--jobs", type=int, default=8, help="live episodes at the same time")
    ap.add_argument("--live-min", type=float, default=20.0)
    ap.add_argument("--proposer-min", type=float, default=45.0)
    ap.add_argument("--max-change", type=int, default=250, help="changed lines (harness + skills) allowed per improving proposal")
    ap.add_argument("--no-critic", dest="critic", action="store_false",
                    help="do not let a second model review the changes (the critic needs $RUA_RSI_CRITIC_API_KEY or a key file)")
    ap.add_argument("--no-prune", dest="prune", action="store_false")
    ap.add_argument("--only-eval", default="", help="comma list: of the unscored versions found at the start, evaluate only these "
                    "(a new stage seeded with copies of an earlier store; the others stay unscored and are not candidates)")
    a = ap.parse_args(argv)
    a.seeds = [int(x) for x in str(a.seeds).split(",") if x.strip()]
    a.val_seeds = [int(x) for x in str(a.val_seeds).split(",") if x.strip()]
    a.gpus = parse_gpus(a.gpus)
    if a.critic:
        from .critic import has_key

        if not has_key():
            ap.error("the critic has no API key: set RUA_RSI_CRITIC_API_KEY (or RUA_RSI_CRITIC_API_KEY_FILE), "
                     "or pass --no-critic to evolve without it")
    out = Path(a.out).resolve()
    (out / "store").mkdir(parents=True, exist_ok=True)
    log(a, f"start: train={a.train} ({len(sim_tasks(a.train))}) val={a.val} ({len(sim_tasks(a.val))}) seeds={a.seeds} "
           f"backend={a.backend} model={a.model} critic={a.critic} prune={a.prune} max_change={a.max_change}")
    pool = ThreadPoolExecutor(max_workers=a.jobs)
    rng = random.Random(20261020)
    v0 = out / "store" / "v0"
    if not v0.exists() and a.seed_from:   # start from an earlier general harness (e.g. evolved on LIBERO)
        src = Path(a.seed_from)
        v0.mkdir(parents=True)
        shutil.copy(src / "harness.md", v0 / "harness.md")
        shutil.copytree(src / "library", v0 / "library", ignore=shutil.ignore_patterns("__pycache__"))
        (v0 / "library" / "skills").mkdir(parents=True, exist_ok=True)
        (v0 / "library" / "__init__.py").touch(); (v0 / "library" / "skills" / "__init__.py").touch()
        (v0 / "CHANGES.md").write_text(f"v0: copied from {src} (a harness evolved earlier, on other tasks).\n")
        (v0 / "meta.json").write_text(json.dumps({"parent": None, "note": f"seed from {src}"}))
    if not v0.exists():
        (v0 / "library" / "skills").mkdir(parents=True)
        (v0 / "library" / "__init__.py").touch()
        (v0 / "library" / "skills" / "__init__.py").touch()
        (v0 / "harness.md").write_text(SEED_HARNESS)
        (v0 / "CHANGES.md").write_text(SEED_CHANGES)
        (v0 / "meta.json").write_text(json.dumps({"parent": None, "note": "seed"}))
    todo = [v for v in st.versions(out / "store") if not (v / "score.json").exists()
            and (not a.only_eval or v.name in a.only_eval.split(","))]
    if todo:
        evaluate(a, todo, pool)
    k0 = len(list((out / "proposals").glob("p*"))) if (out / "proposals").exists() else 0
    for it in range(a.iterations):
        best = select_best(a)
        jobs = [(best, False)]
        for j in range(1, a.candidates):
            big = sum(len(t.splitlines()) for t in version_files(best).values()) >= 30  # nothing to prune in the seed
            jobs.append((best, True) if (a.prune and j == 1 and it % 2 == 1 and big) else (sample_parent(a, rng), False))
        log(a, f"iteration {it + 1}/{a.iterations}: best {best.name} (val {val_score(a, best).get('success')}/{val_score(a, best).get('n')}, "
               f"train {st.score(best).get('success')}/{st.score(best).get('n')}); proposals: "
               + ", ".join(f"{'prune' if pr else 'improve'} from {p.name}" for p, pr in jobs))
        with ThreadPoolExecutor(max_workers=len(jobs)) as pp:
            new = [v for v in pp.map(lambda jp: propose(a, k0 + it * a.candidates + jp[0], jp[1][0], jp[1][1]), enumerate(jobs)) if v]
        if new:
            evaluate(a, new, pool)
    b = select_best(a)
    log(a, f"done: best {b.name} (val {val_score(a, b).get('success')}/{val_score(a, b).get('n')}, train {st.score(b).get('success')}/{st.score(b).get('n')})")
    (out / "best.txt").write_text(b.name + "\n")


if __name__ == "__main__":
    main()
