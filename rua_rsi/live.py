"""Modes with an agent on the real scene (10-19): ``online`` and ``rsi``.

    online   the agent controls the real robot live: it runs short scripts on the real scene one at a time
             (``./py -m rua_rsi.harness.real_step step.py``), looks at the cameras after each and decides what to run
             next, within one episode and the usual step budget. No world, no harness, no skills.
    rsi      stage 1 (evolve, no real robot): the agent builds a world of the scene from the first frames and develops
             ``harness.md`` (the procedure for the real episode) and ``library/skills/`` (the functions it calls) in it,
             tested with ``test_plan.py``. It hands over no policy.
             stage 2 (real): a new agent session that holds only those files controls the real robot live, as in
             ``online``, following the harness and using the skills.

Both are scored like every other mode: the goal held at some step of the one real episode (``success``).

    meta_rsi   RUA-RSI-Meta: ``rsi`` whose stage 1 starts from a Meta Harness (``meta/frozen/``).
    meta_real  a live agent with a frozen general harness; used to score Meta Harness versions (``rua_rsi.meta.evolve``).
    rsi_cont3  RUA-RSI-Continuous: ``rsi`` on one task of a sequence (``rua_rsi.continual``). Stage 1 starts from the
               general layer the earlier tasks left (``general_harness.md``, skills and plans in ``library/skills/``, a
               world recipe in ``library/world/``, ``library/lessons.md``), tests it in this scene's world, and improves
               it for the next task. The live agent writes ``real_lessons.md`` (what the real scene showed).
"""

from __future__ import annotations

import dataclasses
import json
import secrets
import subprocess
import time
from collections import Counter
from pathlib import Path
from typing import Any

from . import metrics, settings
from .backends import get_backend
from .backends.base import is_transient
from .harness.workspace import first_frame_images, prepare_workspace, render_prompt
from .reality.client import RobotClient
from .reality.libero_env import save_observation
from .sandbox import SandboxSpec

LIVE_MODES = ("online", "rsi", "meta_rsi", "meta_real", "rsi_cont3")
RSI_MODES = ("rsi", "meta_rsi")   # rsi = RUA-RSI; meta_rsi = RUA-RSI-Meta (stage 1 starts from the Meta Harness)
CONT_MODES = ("rsi_cont3",)       # RUA-RSI-Continuous
STAGED_MODES = RSI_MODES + CONT_MODES   # a stage 1 without the real robot, then a live stage 2
DEFAULT_META_HARNESS = "meta/frozen/libero_opus_v9"   # the Meta Harness of the paper (harness.md + library/)
GENERAL_NOTE = """**You start from a general harness.** `general_harness.md` and the skills in `library/skills/` were developed
earlier, in simulation, across many other tasks and scenes. Read it first and build this task's `harness.md` and skills from
it: keep what applies here, adapt it to this scene, and test it in your world.
"""

CONT_FIRST = """You are the first task of the sequence: `general_harness.md` is empty and the library holds only its README.
Do the task as usual, then write the general layer at the end (the last numbered step below).
"""
REAL_LESSONS_NOTE = """## Before you stop: verify, then leave lessons
Before you stop, check the goal condition of `contract.md` in both cameras of your last frames (the right object, in or
on the right place, released, upright when it matters). If it does not hold and steps are left, repair; a script that
printed "placed" or "held" is not proof.

This task is one of a sequence, and what you learn here helps the next agent. Then write `real_lessons.md` in this
folder: at most 3 lines, each one thing the real scene showed that `harness.md` or the skills did not expect, written so
it helps a different task: **when it applies** (object kind and size, task kind) -> what happened -> what worked. No
positions or coordinates of this scene. Write only what you saw in the cameras and the printed results.

"""
# rsi_cont3: the general layer passes on runnable parts, not only text: a plan per kind of task in library/skills/ (PHASES
# with scene values as parameters) and a world recipe in library/world/ (a scene spec to world.xml). Each task sees how long
# the last tasks took, runs the three dry runs in one parallel command, and checks the target in the wrist camera before
# every grasp.
CONT_NOTE = """**You continue from earlier tasks.** This task is number {k} of a sequence in this benchmark. Each earlier
task was done by an agent like you, and each left what it learned here for the next one:
- `general_harness.md`: the general procedure (phases, checks, repairs, step budgeting) that held across the earlier tasks;
- `library/README.md`: the index of the library, one line per file;
- `library/skills/`: reusable skills and **plans**, one plan per kind of task (pick and place, stacking, drawer, knob,
  ...): a module with `PHASES`, the phases in order, every scene value a parameter;
- `library/world/`: the **world recipe**, a script that turns a scene spec (the objects that matter, as measured: kind,
  position, size, colour) into `world.xml` with the world tools;
- `library/lessons.md`: short lessons from earlier tasks, including what the live agents saw on the real scenes.
{first}{history}
**Two goals, in this order.** (1) Effectiveness: stage 2 must succeed on the real scene. (2) Efficiency: your time and
tokens are measured, and the sequence should get faster as the library grows. The earlier agents spent most of their
time writing again what the library already had. Save that time, never the two steps where they failed most:
**identifying the target** and **checking the goal**. When the library has a plan and the recipe for this kind of task,
aim for about 15 tool calls and 5 minutes; take longer only for what fails or is new.
1. Read `general_harness.md`, `library/README.md` and `library/lessons.md` in one command; open a skill only when you
   use it. Then identify the target and the destination as described below (list every candidate, zoom in, read
   labels), even if the task looks like an earlier one: look-alike objects (sauces, bowls, mugs) were confused before.
2. Write this scene's spec and build the world with the recipe in `library/world/`, then fix only what `--compare`
   shows is wrong. If there is no recipe yet, write one as you build.
3. Use the plan for this kind of task: `test_plan.py` sets this scene's values and runs its `PHASES`. If there is no
   plan for it, write one, general, in `library/skills/`. Treat every inherited strategy (a grasp, a placement, a step
   estimate) as a hypothesis: check in this scene's frames that its conditions hold (the object's size and shape against
   the 8 cm gripper, a container's depth, the clearance). Your world's contacts are more forgiving than the real ones:
   a grasp that barely holds in the world can drop on the real arm.
4. Write `contract.md` and `success.py`, then run the three dry runs in **one** command, in parallel: unshifted,
   `--perturb-seed 1` and `--perturb-seed 2`, each in the background, then `wait` (no `sleep` polling). **If all three
   pass, stop testing at once.** Spend more rounds only on what fails, and after about {soft} minutes without progress,
   hand over what you have.
5. Write `harness.md` for stage 2: the plan's phases with this scene's values; a **target check** right before every
   grasp (the stage-2 agent looks at the object in the wrist camera from above and confirms the evidence in
   `goal.json`: label text, colour, shape, size; if it does not match, it re-identifies the target in the current
   frames before grasping); what to look for if a phase fails on the real arm; and a last **verification** phase: the
   goal condition of `contract.md` checked in both real cameras (which object, where, how far from the destination's
   centre, upright or not), with the repair to run while steps are left. The stage-2 agent must not stop on a phase
   that only printed success.
6. **Improve what you pass on, in at most about 3 minutes.** The next task is a different one, so keep it general. If
   this task taught nothing new, change nothing. Otherwise: save or fix the plan, skill or recipe this task needed
   (parameters, no constants of this scene; a docstring with what it returns and how it fails) and its line in
   `library/README.md`; update the sections of `general_harness.md` this task changed (merge rather than append, keep it
   under about 12,000 characters, never name this scene's objects or positions); add at most 3 lessons to
   `library/lessons.md`, one line each: **when it applies** (object kind and size, task kind) -> symptom -> cause ->
   repair; delete lessons this task showed to be wrong.
"""
assert "{history}" in CONT_NOTE and CONT_NOTE.count("{") == CONT_NOTE.count("}") == 4
CONT_NOTES = {"rsi_cont3": (CONT_NOTE, REAL_LESSONS_NOTE)}


def real_sandbox(sandbox: SandboxSpec, sock: str, keys: Path) -> SandboxSpec:
    """The agent's sandbox plus the real robot: the reality socket and the agent key (never the admin key)."""
    return dataclasses.replace(sandbox, extra_ro=[(sock, "/tmp/reality.sock"), (str(keys / "agent.key"), "/tmp/agent.key")])


def real_log(ws: Path) -> list[dict[str, Any]]:
    p = ws / "real" / "log.jsonl"
    if not p.exists():
        return []
    out = []
    for ln in p.read_text(errors="ignore").splitlines():
        try:
            out.append(json.loads(ln))
        except ValueError:
            pass
    return out


def evolve_outputs(ws: Path) -> dict[str, Any]:
    skills = sorted(str(p.relative_to(ws)) for p in (ws / "library" / "skills").glob("**/*.py") if p.name != "__init__.py") \
        if (ws / "library" / "skills").is_dir() else []
    h = ws / "harness.md"
    return {"harness_md": h.exists(), "harness_chars": len(h.read_text(errors="ignore")) if h.exists() else 0,
            "skills": skills, "test_plan": (ws / "test_plan.py").exists(), "world": (ws / "world.xml").exists(),
            "contract": (ws / "contract.md").exists(), "success_py": (ws / "success.py").exists()}


def _stage(backend: Any, timeout_min: float, prompt: str, ws: Path, run_dir: Path, meta: Path, sandbox: SandboxSpec,
           log_name: str, images: list[Path], followup: Any = None) -> tuple[Any, float, float]:
    backend.timeout_s = timeout_min * 60
    t0 = time.time()
    ares = backend.run(prompt, ws, images=images, log_path=run_dir / log_name, meta_dir=meta, sandbox=sandbox, followup=followup)
    return ares, t0, time.time()



def run_task_live(task: Any, agent: Any, runs_root: Path, library: Path | None = None) -> dict[str, Any]:
    from .loop import REPO_ROOT, _start_server, audit_agent_log, execute_and_evaluate

    if not agent.sandbox:
        raise ValueError(f"mode {agent.mode} needs the sandbox (the real robot is bound into it)")
    runs_root = Path(runs_root).resolve()
    runs_root.mkdir(parents=True, exist_ok=True)
    run_dir = runs_root / f"run_{time.strftime('%m%d_%H%M%S')}_{secrets.token_hex(3)}"
    ws, meta = run_dir / "workspace", run_dir / "agent"
    run_dir.mkdir(parents=True, exist_ok=True)
    real_min = float(agent.real_min or agent.timeout_min)
    result: dict[str, Any] = {"task": task.__dict__, "agent": agent.__dict__, "run_dir": str(run_dir), "timings": {},
                              "harness": settings.harness_version(), "live": True, "sim_timing": settings.sim_timing(),
                              "sim_profile": settings.sim_profile()}
    with open(runs_root / "index.jsonl", "a") as idx:
        idx.write(json.dumps({"run_dir": run_dir.name, "suite": task.suite, "task": task.task_id, "init": task.init_index,
                              "backend": agent.backend, "model": agent.model, "mode": agent.mode, "img_hw": task.img_hw}) + "\n")
    t_start = time.time()
    kw: dict[str, Any] = {"auth": agent.auth, "model": agent.model, "timeout_s": agent.timeout_min * 60, "effort": agent.reasoning_effort}
    if agent.backend == "local":
        kw["endpoint"] = agent.extra.get("endpoint")
    backend = get_backend(agent.backend, **kw)
    result["agent"]["model"] = backend.model
    if agent.backend == "codex":
        # the Codex CLI's own command sandbox blocks socket connections, and the live stages talk to the real robot over a
        # unix socket; the bubblewrap sandbox around the whole CLI still hides the machine
        backend.extra_args = list(getattr(backend, "extra_args", []) or []) + ["-c", "sandbox_workspace_write.network_access=true"]
    sandbox = SandboxSpec.default()
    backend.build_env(sandboxed=True)

    proc, sock, _agent_key, admin_key, keys = _start_server(task, run_dir)
    admin = RobotClient(sock, admin_key, role="admin")
    logs: list[Path] = []
    try:
        info = admin._admin("info")
        result["info"] = info
        result["timings"]["server_ready_s"] = round(time.time() - t_start, 1)
        if agent.mode in ("rsi",) + CONT_MODES and library is None:
            library = REPO_ROOT / "library"   # the starting library (rsi_cont3 outside a chain: the first task of a sequence)
        if agent.mode == "meta_rsi":   # --library may name another meta-harness version (<version>/library)
            library = Path(library) if library is not None else REPO_ROOT / DEFAULT_META_HARNESS / "library"
            if not (library.parent / "harness.md").exists():
                raise ValueError(f"meta_rsi needs a meta-harness version: {library.parent}/harness.md and {library}")
        if agent.mode == "meta_real" and (library is None or not (Path(library).parent / "harness.md").exists()):
            raise ValueError("meta_real needs --library <version>/library with <version>/harness.md (a meta-harness store version)")
        prepare_workspace(ws, library, task.benchmark)
        general = agent.mode in STAGED_MODES and library is not None and (Path(library).parent / "harness.md").exists()
        if general:  # rsi from a meta-harness version: the general harness evolved across tasks is stage 1's starting point
            import shutil

            shutil.copy(Path(library).parent / "harness.md", ws / "general_harness.md")
            result["general_harness"] = str(Path(library).parent)
        cont_k, cont_history = 1, ""
        if agent.mode in CONT_MODES:   # one task of an RUA-RSI-Continuous sequence (rua_rsi.continual)
            from .continual import EMPTY_GENERAL, history_note

            if not (ws / "general_harness.md").exists():
                (ws / "general_harness.md").write_text(EMPTY_GENERAL)
            if not (ws / "library" / "lessons.md").exists():
                (ws / "library" / "lessons.md").write_text("# Lessons from earlier tasks (newest last)\n")
            mp = Path(library).parent / "meta.json"
            cont_meta = json.loads(mp.read_text()) if mp.exists() else {}
            cont_k = 1 + int(cont_meta.get("tasks_done", 0))
            cont_history = history_note(cont_meta)
            result["continual"] = {"task_index": cont_k, "state": str(Path(library).parent)}
        if agent.mode == "meta_real":  # the general harness evolved in simulation (rua_rsi.meta.evolve)
            import shutil

            shutil.copy(Path(library).parent / "harness.md", ws / "harness.md")
            result["harness_version_dir"] = str(Path(library).parent)
        (ws / "library" / "skills").mkdir(parents=True, exist_ok=True)
        (ws / "library" / "skills" / "__init__.py").touch()
        (ws / "library" / "__init__.py").touch()
        for k in range(task.n_frames):
            if k:
                admin.wait(1)
            save_observation(admin.observe(), ws / "frames", f"t{k}")
        result["ground_truth_t0"], result["goal_info"] = admin._admin("debug_ground_truth"), admin._admin("goal_info")
        result["fixtures_t0"] = metrics.admin_fixtures(admin)
        budget = admin.state()["steps_left"]
        images = first_frame_images(ws) if agent.backend in ("codex", "local") else []
        live_sb = real_sandbox(sandbox, sock, keys)
        run_real = True

        if agent.mode in STAGED_MODES:  # stage 1: evolve harness + skills in the agent's world (no real robot in the sandbox)
            prompt = render_prompt("rsi_evolve", info["instruction"], budget, max(5, int(agent.timeout_min * 0.8)), task.benchmark,
                                   real_minutes=max(5, int(real_min * 0.8)))
            if agent.mode in CONT_MODES:
                empty = (ws / "general_harness.md").read_text(errors="ignore").strip().startswith("# General harness\n\nEmpty")
                note = CONT_NOTES[agent.mode][0].format(k=cont_k, first=CONT_FIRST if empty else "", history=cont_history,
                                                        soft=max(5, int(agent.timeout_min * 0.5)))
                prompt = prompt.replace("## Files in this folder", note + "\n## Files in this folder", 1)
            elif general:
                prompt = prompt.replace("## Files in this folder", GENERAL_NOTE + "\n## Files in this folder", 1)
            gate = None
            if getattr(agent, "practice_gate", 0):
                # each time stage 1 finishes, its dry run (test_plan.py, its success.py) is checked and it is resumed
                # while at least 10 minutes of its time are left (at most practice_gate times): until the plan passes in
                # its own world, then to keep testing it against what that world only guesses
                t_start, gates = time.time(), result.setdefault("stage1_gate", [])

                def gate() -> str | None:
                    left = agent.timeout_min * 60 - (time.time() - t_start)
                    msg, summary = metrics.stage1_gate(ws, sandbox.prefix(ws) if sandbox is not None else [], budget)
                    resumed = bool(msg) and left >= 600 and sum(g["resumed"] for g in gates) < agent.practice_gate
                    gates.append({**summary, "elapsed_s": round(time.time() - t_start, 1), "resumed": resumed})
                    return msg + f" About {int(left // 60)} minutes of stage 1 are left." if resumed else None
            ares, t0, t1 = _stage(backend, agent.timeout_min, prompt, ws, run_dir, meta / "evolve", sandbox, "agent_events_evolve.jsonl",
                                  images, followup=gate)
            logs.append(run_dir / "agent_events_evolve.jsonl")
            result["agent_result_evolve"] = ares.to_json()
            result["timings"]["evolve_s"] = round(t1 - t0 - ares.backoff_s, 1)
            result["timings"]["evolve_backoff_s"] = ares.backoff_s
            result["timeline_evolve"] = metrics.timeline(ws, t0, t1)
            result["evolve_outputs"] = evolve_outputs(ws)
            if not ares.ok and is_transient(ares.error) and not (ws / "harness.md").exists():
                result["service_error"] = ares.error  # `batch --resume` reruns it; the real episode is untouched
                run_real = False
            prompt = render_prompt("rsi_real", info["instruction"], budget, max(5, int(real_min * 0.8)), task.benchmark)
            if agent.mode in CONT_MODES:
                prompt = prompt.replace("## Rules", CONT_NOTES[agent.mode][1] + "## Rules", 1)
            stage_min, stage_meta = real_min, meta / "real"
        else:  # online, or meta_real (online with the evolved general harness)
            prompt = render_prompt(agent.mode, info["instruction"], budget, max(5, int(agent.timeout_min * 0.8)), task.benchmark)
            stage_min, stage_meta = agent.timeout_min, meta

        if run_real:  # the live stage: the agent on the real scene
            ares, t0, t1 = _stage(backend, stage_min, prompt, ws, run_dir, stage_meta, live_sb, "agent_events.jsonl", images)
            logs.append(run_dir / "agent_events.jsonl")
            result["agent_result"] = ares.to_json()
            result["timings"]["agent_s"] = round(t1 - t0 - ares.backoff_s, 1)
            result["timings"]["agent_backoff_s"] = ares.backoff_s
            steps = real_log(ws)
            result["real_steps"] = len(steps)
            result["real_step_status"] = dict(Counter(s.get("status") for s in steps))
            result["timeline"] = metrics.timeline(ws, t0, t1)
            if not ares.ok and is_transient(ares.error) and not steps and admin.state()["steps_used"] <= task.n_frames:
                result["service_error"] = ares.error  # nothing happened on the real scene yet
        result["audit_hits"] = audit_agent_log(logs, [str(ws), str(run_dir), "/workspace"])
        ex = execute_and_evaluate(admin, sock, keys, ws, run_dir, live_sb, run_policy=False)
        ex.pop("execute_s", None)
        result.update(ex)
        result["status"] = "live" if result.get("real_steps") else ("service_error" if result.get("service_error") else "no_real_step")
        result["steps_budget"] = budget
    finally:
        try:
            admin._admin("shutdown")
            admin.close()
        except Exception:  # noqa: BLE001
            pass
        try:
            proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            proc.kill()
    try:
        goal = metrics.load_goal(ws)
        result["goal_eval"] = metrics.eval_goal(goal, result.get("ground_truth_t0") or {}, result.get("goal_info") or {})
        if (ws / "world.xml").exists():
            result["world_eval"] = metrics.eval_world(ws / "world.xml", result["ground_truth_t0"], result["goal_info"], goal)
            if result.get("fixtures_t0"):
                result["fixture_eval"] = metrics.eval_fixtures(ws / "world.xml", result["fixtures_t0"])
    except Exception as exc:  # noqa: BLE001
        result["eval_error"] = f"{type(exc).__name__}: {exc}"
    result["timings"]["total_s"] = round(time.time() - t_start, 1)
    (run_dir / "result.json").write_text(json.dumps(result, indent=1, default=str))
    return result
