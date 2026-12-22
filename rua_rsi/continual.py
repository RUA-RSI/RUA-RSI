"""RUA-RSI-Continuous: RUA-RSI run on a sequence of tasks, each task starting from what the earlier ones left.

Plain RUA-RSI starts every test scene from the same empty library: stage 1 builds a world of the scene, develops
``harness.md`` and skills in it, and stage 2 acts live with them. RUA-RSI-Continuous runs the scenes of a benchmark one
after another and passes a *general layer* from each task to the next:

- ``general_harness.md``: the general procedure (phases, checks, repairs, step budgeting) across the tasks so far;
- ``library/skills/``: reusable skills, each tested in an earlier world;
- ``library/lessons.md``: short lessons, from stage 1 (what failed in the world and what fixed it) and from the live
  stage (``real_lessons.md``: what the real scene showed that the harness did not expect).

Stage 1 of task k starts from version k-1 (``mode rsi_cont3`` in ``live.py``): it instantiates the general harness for
its scene, tests it in its own world, stops testing once the dry runs pass, and before ending improves the general layer
for the next task. No ground truth is used: what passes on is what the agents wrote, checked only in their own worlds and
by their own view of the real cameras. The general layer of task k is kept only if stage 1 ended normally, its skills
compile and its general harness stays within a size limit; otherwise version k-1 passes on unchanged.

    python -m rua_rsi.cli chain --spec-json chain_spec.json --out runs/<batch>   (spec: mode rsi_cont3, start, scenarios)

``start`` is a harness version folder (``harness.md`` + ``library/``), e.g. the Meta Harness ``meta/frozen/libero_opus_v9``;
without it the chain starts from ``library/`` and an empty general harness.
Versions go to ``<out>/_chains/<chain>/state_v<k>``, one line per task to ``chain.jsonl``; a restarted chain continues
after its last logged task.
"""

from __future__ import annotations

import json
import py_compile
import re
import shutil
import time
from pathlib import Path
from typing import Any

from .loop import REPO_ROOT, AgentSpec, TaskSpec, run_task

EMPTY_GENERAL = """# General harness

Empty: no task of this sequence has been done yet. Write it at the end of your task (see your instructions): the general
procedure and the checks and repairs that will help the next task, which will be a different one.
"""
MAX_GENERAL_CHARS = 25_000      # a general harness above this is not passed on (the agents are asked for ~12,000)
MAX_LESSONS = 60                # lines kept in lessons.md (the oldest go first)
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", "*.npy", "*.mp4", "*.png", "*.jpg")


def _init_state(dst: Path, start: Path | None) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    if start is not None:
        shutil.copy(start / "harness.md", dst / "harness.md")
        shutil.copytree(start / "library", dst / "library", ignore=SKIP)
    else:
        (dst / "harness.md").write_text(EMPTY_GENERAL)
        shutil.copytree(REPO_ROOT / "library", dst / "library", ignore=SKIP)
    (dst / "library" / "skills").mkdir(parents=True, exist_ok=True)
    if not (dst / "library" / "lessons.md").exists():
        (dst / "library" / "lessons.md").write_text("# Lessons from earlier tasks (newest last)\n")
    (dst / "meta.json").write_text(json.dumps({"tasks_done": 0, "start": str(start) if start else "empty"}, indent=1))


def _skills_compile(lib: Path) -> list[str]:
    bad = []
    for p in sorted([*(lib / "skills").glob("**/*.py"), *(lib / "world").glob("**/*.py")]):
        try:
            py_compile.compile(str(p), doraise=True, cfile=str(p) + ".compiled_check")
        except py_compile.PyCompileError as exc:
            bad.append(f"{p.name}: {exc.msg.strip()[:200]}")
        finally:
            Path(str(p) + ".compiled_check").unlink(missing_ok=True)
    return bad


def _cap_lessons(path: Path) -> int:
    lines = path.read_text(errors="ignore").splitlines() if path.exists() else []
    head = [l for l in lines[:1] if l.startswith("#")]
    body = [l for l in lines[len(head):] if l.strip()]
    if len(body) > MAX_LESSONS:
        body = body[-MAX_LESSONS:]
    path.write_text("\n".join(head + body) + "\n")
    return len(body)


def practice_runs(log: Path) -> int:
    """How many dry runs stage 1 started (tool calls of rua_rsi.world.practice with a policy): its rounds of testing."""
    if not log.exists():
        return 0
    n = 0
    for line in log.read_text(errors="ignore").splitlines():
        if "world.practice" in line and "--policy" in line and re.search(r'"(tool_use|command_execution|function_call)"', line):
            n += 1
    return n


def tool_calls(log: Path) -> int:
    """Tool calls of a stage (from the agent's event log)."""
    if not log.exists():
        return 0
    return len(re.findall(r'"type":\s*"tool_use"', log.read_text(errors="ignore")))


RECENT = 5   # tasks whose stage-1 time the next task is shown


def history_note(meta: dict[str, Any]) -> str:
    """What task k is shown of the earlier tasks' efficiency (time, tool calls, dry runs): no outcome, no ground truth."""
    rec = meta.get("recent") or []
    if not rec:
        return ""
    parts = "; ".join(f"task {r['k']}: {r['min']:.0f} min, {r['calls']} tool calls, {r['dry_runs']} dry runs" for r in rec)
    return f"\nStage 1 of the last tasks took: {parts}.\n"


def update_state(prev: Path, nxt: Path, ws: Path, res: dict[str, Any], k: int, instruction: str) -> dict[str, Any]:
    """Version k from task k's workspace, or version k-1 unchanged when the task's general layer is not usable."""
    if nxt.exists():
        shutil.rmtree(nxt)
    why = None
    gh = ws / "general_harness.md"
    if res.get("service_error"):
        why = "service error in stage 1"
    elif not gh.exists() or not gh.read_text(errors="ignore").strip():
        why = "no general_harness.md"
    elif len(gh.read_text(errors="ignore")) > MAX_GENERAL_CHARS:
        why = f"general_harness.md over {MAX_GENERAL_CHARS} characters"
    elif not (ws / "library").is_dir():
        why = "no library"
    else:
        bad = _skills_compile(ws / "library")
        if bad:
            why = "skills do not compile: " + "; ".join(bad[:3])
    if why is None:
        nxt.mkdir(parents=True)
        shutil.copy(gh, nxt / "harness.md")
        shutil.copytree(ws / "library", nxt / "library", ignore=SKIP)
    else:
        shutil.copytree(prev, nxt, ignore=SKIP)
    lessons = nxt / "library" / "lessons.md"
    if not lessons.exists():
        lessons.write_text("# Lessons from earlier tasks (newest last)\n")
    rl = ws / "real_lessons.md"
    if rl.exists():   # what the live agent saw on the real scene (its own view; no ground truth)
        short = " ".join(instruction.split())[:60]
        new = [l.strip().lstrip("-*0123456789. ").strip() for l in rl.read_text(errors="ignore").splitlines() if l.strip()]
        new = [l[:300] for l in new if l and not l.startswith("#")][:3]
        with open(lessons, "a") as fh:
            for l in new:
                fh.write(f"- [real, task {k}: {short}] {l}\n")
    n_lessons = _cap_lessons(lessons)
    meta = {"tasks_done": k, "kept_from_task": why is None, "why_not_kept": why}
    (nxt / "meta.json").write_text(json.dumps(meta, indent=1))
    skills = [p for p in (nxt / "library" / "skills").glob("**/*.py") if p.name != "__init__.py"]
    return {"kept": why is None, "why_not_kept": why, "general_harness_chars": len((nxt / "harness.md").read_text(errors="ignore")),
            "n_skill_files": len(skills), "n_lessons": n_lessons, "real_lessons": rl.exists()}


def run_continual(scenarios: list[dict[str, Any]], agent: AgentSpec, out: Path, chain: str,
                  start: Path | None = None) -> dict[str, Any]:
    out = Path(out).resolve()
    cdir = out / "_chains" / chain
    cdir.mkdir(parents=True, exist_ok=True)
    if not (cdir / "state_v0").exists():
        _init_state(cdir / "state_v0", start)
    log_path = cdir / "chain.jsonl"
    done = [json.loads(ln) for ln in log_path.read_text().splitlines()] if log_path.exists() else []
    for k, sc in enumerate(scenarios, start=1):
        if k <= len(done):
            continue
        cur = cdir / f"state_v{k - 1}"
        task = TaskSpec(sc["suite"], int(sc["task"]), int(sc.get("init", 0)), int(sc.get("seed", 0)),
                        img_hw=int(sc.get("img_hw", 512)), max_steps=sc.get("max_steps"), benchmark=sc.get("benchmark", "libero"),
                        case_id=sc.get("case_id"))
        t0 = time.time()
        res: dict[str, Any] = {}
        for attempt in range(3):
            try:
                res = run_task(task, agent, out / sc["name"], library=cur / "library")
            except RuntimeError as exc:   # the scene's simulator failed to start (EGL under GPU contention): retry
                if "reality server" not in str(exc) or attempt == 2:
                    raise
                print(f"[cont] {chain} {k}: {exc}; retrying in 120 s", flush=True)
                time.sleep(120)
                continue
            if not res.get("service_error") or attempt == 2:
                break
            time.sleep(300)
        run_dir = Path(res["run_dir"])
        upd = update_state(cur, cdir / f"state_v{k}", run_dir / "workspace", res, k, (res.get("info") or {}).get("instruction", ""))
        a1, a2 = res.get("agent_result_evolve") or {}, res.get("agent_result") or {}
        tm = res.get("timings") or {}
        calls = tool_calls(run_dir / "agent_events_evolve.jsonl")
        try:   # the efficiency of the last tasks, shown to the next one (live.history_note)
            prev_meta = json.loads((cur / "meta.json").read_text())
            mp = cdir / f"state_v{k}" / "meta.json"
            meta = json.loads(mp.read_text())
            meta["recent"] = (prev_meta.get("recent") or [])[-(RECENT - 1):] + [
                {"k": k, "min": round((tm.get("evolve_s") or 0) / 60, 1), "calls": calls,
                 "dry_runs": practice_runs(run_dir / "agent_events_evolve.jsonl")}]
            mp.write_text(json.dumps(meta, indent=1))
        except (OSError, json.JSONDecodeError):
            pass
        row = {"k": k, "name": sc["name"], "run_dir": str(run_dir), "success": res.get("success"), "status": res.get("status"),
               "evolve_s": tm.get("evolve_s"), "agent_s": tm.get("agent_s"), "cost_evolve_usd": a1.get("cost_usd"),
               "cost_live_usd": a2.get("cost_usd"), "practice_runs": practice_runs(run_dir / "agent_events_evolve.jsonl"),
               "tool_calls_evolve": calls,
               "wall_s": round(time.time() - t0, 1), **upd}
        with open(log_path, "a") as fh:
            fh.write(json.dumps(row) + "\n")
        print(f"[cont] {chain} {k}/{len(scenarios)} {sc['name']}: success={row['success']} evolve={row['evolve_s']}s "
              f"practice_runs={row['practice_runs']} kept={row['kept']}", flush=True)
    rows = [json.loads(ln) for ln in log_path.read_text().splitlines()]
    return {"chain": chain, "tasks": len(rows), "success": sum(bool(r.get("success")) for r in rows)}
