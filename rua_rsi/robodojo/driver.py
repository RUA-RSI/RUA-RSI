"""The WSL side of RoboDojo runs: an RUA-RSI agent for every episode the Windows process (``win_main.py``) opens.

The Windows process saves an episode's first frames and ``ready.json`` under the run root and waits for ``go.json``.
Only files cross between the two systems. Three methods, as in ``rua_rsi.loop`` / ``rua_rsi.live``:

    direct   the agent writes ``policy.py`` from the first frames; it is copied back with ``go.json`` and run once.
    online   the agent controls the real robot live (``./py -m rua_rsi.harness.real_step``): ``go.json`` puts the
             episode in live mode and ``rua_rsi.robodojo.bridge`` carries each robot call to Isaac as a file.
    rsi      RUA-RSI: stage 1 (no real robot) builds a world of the scene, which must pass ``rua_rsi.world.fidelity``,
             and develops ``harness.md`` and ``library/skills/`` in it (the world's robot uses the RoboDojo profile of
             ``rua_rsi.world.twin_robot``); stage 2 is a live session on the real robot, as ``online``, that follows
             them. The Windows episode waits through stage 1 (start it with a long enough ``wait_min``).

RoboDojo itself decides success (its reward check at every step) and the step limit.

    python -m rua_rsi.robodojo.driver --run-root $RUA_RSI_RD_WIN/runs/rd_online \\
        --out ~/project/rua_rsi/runs/rd_online --backend claude --auth subscription --mode online --timeout-min 40
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any

from ..backends import get_backend
from ..backends.base import is_transient
from ..harness.workspace import first_frame_images, prepare_workspace, render_prompt
from ..live import real_log, real_sandbox
from ..loop import REPO_ROOT, audit_agent_log
from ..sandbox import SandboxSpec
from .bridge import Bridge
from .build_worlds import fidelity_in_sandbox

BENCHMARK = "robodojo"
PLANNER_GPU = "0"   # cuRobo for the practice world's arms (RUA_RSI_PLANNER_GPU: an index or a UUID)
FIELDS = ["episode", "task", "layout", "mode", "success", "steps_used", "step_lim", "policy_result", "policy_check",
          "real_steps", "real_step_status", "evolve_s", "fidelity", "agent_s", "agent_ok", "agent_error", "cost_usd",
          "audit_hits", "recipe", "instruction"]

ROBODOJO_FACTS = """## Facts about the real robot (two ARX X5 arms)
- **Your world's robot is RoboDojo's robot.** `practice` and `fidelity` put RoboDojo's two ARX X5 arms into your world
  themselves (written to `world_x5.xml`, rebuilt from your `world.xml` whenever it changes): RoboDojo's arm model and
  collision shapes (every link can hit the table, objects and the other arm), its joint drives and control step, its
  gripper (kp, force, how the command is limited), and RoboDojo's own motion planner, driven by the same robot class
  that drives the real arms. Checked against RoboDojo itself: the same calls plan or fail alike and take the same steps,
  the gripper points agree within a millimetre in free moves, and a grasped, lifted and placed block and a pushed block
  end within a few millimetres of where they end in RoboDojo. So a move that finds no path, an arm that cannot reach,
  a link that sweeps an object over, or a grasp that cannot close in your world happens on the real scene too. Do not
  model the robot (the floating grippers `init` writes are placeholders the tools replace); `step_raw` works.
- **What can still differ is your scene**: object sizes, shapes, masses and friction are your estimates. RoboDojo's
  rigid objects mostly weigh 0.05-0.5 kg and use friction 0.6 (static) / 1.5 (sliding); the table 0.8; the robot 0.5.
  Fixtures (the things that never move: stands, cushions, pads, holders, slots) default to friction 0 and bounciness
  (restitution) 0.5, and PhysX averages the two surfaces of a contact: an object lying on a fixture turns and slides
  easily under the fingers and can pop off its edge when pushed. Contact events like that (a flick, a bounce) are the
  least repeatable part of any simulation: prefer grasps to pushes near fixtures.
- **The gripper reading** (`gripper_reading`) is what RoboDojo reports: the gripper's last command after RoboDojo
  limits it to 20% of the finger travel from where the fingers are, on the 0..1 scale (1 = open). Closed on an object
  of width w (m) it reads about (w / 2 - 0.0008) / 0.054 (0.08 for 1 cm, 0.17 for 2 cm, 0.44 for 5 cm, measured in
  RoboDojo); closed on nothing, or on something thin (a coin, a card), it reads about 0 -- so it cannot tell a thin
  object from an empty grip: look with the wrist camera or check that the object moved with the gripper.
- **Steps.** A move costs about one step per 0.05 rad of its largest joint's travel (7 cm ~ 15-25 steps; each arm's
  first move about 40, as it turns the gripper from pointing forward to pointing down), exactly as on the real arms.
- **Start pose.** The arms start pointing forward. Tasks that want the arms back where they started are checked on the
  start pose, orientation included: finish with `robot.go_home(arm="both")`.
- A `move_to` can stop a few millimetres short and report `reached: False`; treat that as a warning, not a failed
  phase. A move blocked by something (an object, the table) stops short by more: check `error_m`.
"""
STRICT_WORLD = ("Fix the world until the objects that matter line up. Then run `./py -m rua_rsi.world.fidelity --world "
                "world.xml`: practise only in a world that prints PASS (every object present, placed, sized and coloured "
                "as in the photo; `fidelity_overlay.png` shows what is missing, misplaced or wrong). The tools add "
                "RoboDojo's arms to your world themselves (`world_x5.xml`); do not model them.")


STAGE1_GATE = """Your world does not pass the acceptance test yet. `./py -m rua_rsi.world.fidelity --world world.xml`
reports:
{fails}
(see `fidelity_overlay.png`). Stage 2 relies on what you tested in this world, so it has to be the scene the cameras
saw. Fix the world until `fidelity` prints PASS, then run your `test_plan.py` practice again in the fixed world and
update `harness.md` and the skills with what changes."""


def _rate_fix(text: str) -> str:
    return text.replace("control steps (20 per second)", "control steps (25 per second)")


def task_recipe(task: str, recipes: Path) -> str | None:
    """RoboDojo's wiki entry for the task (capability, description, scoring), as the GPT_6_Astra_Direct_EEF baseline
    appends it to its goal by default. Many instructions leave out parts of the success check (e.g. the arms back at
    their start pose), which the scoring row states."""
    p = recipes / f"{task}.md"
    return p.read_text(encoding="utf-8").strip() if p.is_file() else None


def robodojo_prompt(mode: str, ready: dict[str, Any], minutes: int, recipe: str | None, **extra: Any) -> str:
    text = _rate_fix(render_prompt(mode, ready["instruction"], ready["max_steps"], minutes, BENCHMARK, **extra))
    if mode == "rsi_evolve":
        text = re.sub(r"## Facts about the real arm\n.*?(?=\n## )", ROBODOJO_FACTS.rstrip(), text, count=1, flags=re.S)
        text = text.replace("Fix the world until the objects that matter line up.", STRICT_WORLD, 1)
    if recipe:
        text += ("\n\n## Task description (RoboDojo's wiki entry for this task; also in `task_recipe.md`)\n"
                 "The instruction above is authoritative for this layout; the scoring table says what RoboDojo checks.\n\n"
                 + recipe + "\n")
    return text


def _workspace(ep: Path, run_dir: Path, library: Path | None, recipe: str | None) -> Path:
    ws = run_dir / "workspace"
    prepare_workspace(ws, library, BENCHMARK)
    shutil.copytree(ep / "frames", ws / "frames")
    if recipe:
        (ws / "task_recipe.md").write_text(recipe + "\n")
    py = ws / "py"   # the practice world's robot is RoboDojo's arm pair (rua_rsi.robodojo.sim_arm), whose moves
    # RoboDojo's cuRobo planner plans on a GPU (this python must be the rua_rsi_arm env: torch, warp 1.8, cuRobo); its
    # compiled kernels are copied in so a practice run does not compile them again; rendering stays on the CPU
    gpu = os.environ.get("RUA_RSI_PLANNER_GPU") or os.environ.get("RUA_RSI_RD_GPU") or PLANNER_GPU
    warp = Path.home() / ".cache" / "warp" / "1.8.1"
    if warp.is_dir():
        shutil.copytree(warp, ws / ".warp_cache", dirs_exist_ok=True)
    py.write_text(py.read_text().replace('exec "', "export RUA_RSI_TWIN_PROFILE=robodojo GALLIUM_DRIVER=llvmpipe "
                                         f"CUDA_VISIBLE_DEVICES={gpu} WARP_CACHE_PATH=/workspace/.warp_cache\nexec \"", 1))
    for d in ("library/skills",):
        (ws / d).mkdir(parents=True, exist_ok=True)
        (ws / d / "__init__.py").touch()
    (ws / "library" / "__init__.py").touch()
    return ws


def _session(a: argparse.Namespace, prompt: str, ws: Path, run_dir: Path, tag: str, minutes: float,
             sandbox: SandboxSpec | None, followup: Any = None) -> tuple[Any, float, Any]:
    backend = get_backend(a.backend, auth=a.auth, model=a.model, timeout_s=minutes * 60, effort=a.effort)
    backend.build_env(sandboxed=sandbox is not None)
    images = first_frame_images(ws) if a.backend in ("codex", "local") else []
    t0 = time.time()
    ares = backend.run(prompt, ws, images=images, log_path=run_dir / f"agent_events{tag}.jsonl",
                       meta_dir=run_dir / f"agent{tag}", sandbox=sandbox, followup=followup)
    (run_dir / f"agent_result{tag}.json").write_text(json.dumps(ares.to_json(), indent=1, default=str))
    return ares, round(time.time() - t0 - ares.backoff_s, 1), backend


def stage1(ep: Path, run_dir: Path, a: argparse.Namespace) -> dict[str, Any]:
    """rsi stage 1 (no real robot): world, ``harness.md`` and skills from the episode's first frames. It needs only the
    frames, so it can run ahead of the live episode (``--stage1-only``): RoboDojo's layouts are fixed, and every run of
    a layout starts from the same scene. Writes ``stage1.json`` next to the workspace."""
    ready = json.loads((ep / "ready.json").read_text())
    recipe = None if a.no_recipe else task_recipe(ready["task"], Path(a.recipes))
    ws = _workspace(ep, run_dir, REPO_ROOT / "library", recipe)
    real_min = a.real_min or a.timeout_min
    prompt = robodojo_prompt("rsi_evolve", ready, max(5, int(a.timeout_min * 0.8)), recipe,
                             real_minutes=max(5, int(real_min * 0.8)))
    (run_dir / "prompt_evolve.md").write_text(prompt)
    sandbox = SandboxSpec.default()
    gates: list[dict[str, Any]] = []

    def gate() -> str | None:
        """The world must pass the acceptance test before stage 1 may end (as build_worlds --prompt strict)."""
        if len(gates) >= a.fidelity_rounds or not (ws / "world.xml").exists():
            return None
        f = fidelity_in_sandbox(ws, sandbox)
        gates.append({k: f.get(k) for k in ("verdict", "fails", "error")} | {"time": time.time()})
        if f.get("verdict") != "FAIL":
            return None
        return STAGE1_GATE.format(fails="\n".join(f"- {x}" for x in f["fails"][:20]))

    ares, secs, _ = _session(a, prompt, ws, run_dir, "_evolve", a.timeout_min, sandbox,
                             followup=gate if a.fidelity_rounds else None)
    info: dict[str, Any] = {"evolve_s": secs, "evolve_ok": ares.ok, "evolve_error": ares.error, "fidelity_gates": gates,
                            "evolve_cost_usd": float(getattr(ares, "cost_usd", None) or 0.0), "frames_from": str(ep),
                            "evolve_outputs": {k: (ws / k).exists() for k in ("harness.md", "test_plan.py", "contract.md",
                                                                               "world.xml", "success.py")}}
    if (ws / "world.xml").exists():   # the world as handed over
        info["fidelity"] = fidelity_in_sandbox(ws, sandbox).get("verdict")
    (run_dir / "stage1.json").write_text(json.dumps(info, indent=1, default=str))
    return info


def run_agent(ep: Path, out: Path, a: argparse.Namespace) -> dict[str, Any]:
    """One episode. Writes ``go.json`` itself (direct: after the policy; live modes: when the live stage starts)."""
    ready = json.loads((ep / "ready.json").read_text())
    run_dir = out / ep.name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    run_dir.mkdir(parents=True)
    recipe = None if a.no_recipe else task_recipe(ready["task"], Path(a.recipes))
    ws = run_dir / "workspace"
    sandbox = SandboxSpec.default() if not a.no_sandbox else None
    row: dict[str, Any] = {"recipe": bool(recipe)}
    logs, cost = [], 0.0

    if a.mode == "direct":
        ws = _workspace(ep, run_dir, None, recipe)
        prompt = robodojo_prompt("direct", ready, max(5, int(a.timeout_min * 0.8)), recipe)
        (run_dir / "prompt.md").write_text(prompt)
        ares, secs, backend = _session(a, prompt, ws, run_dir, "", a.timeout_min, sandbox)
        logs.append(run_dir / "agent_events.jsonl")
        pol = ws / "policy.py"
        if pol.exists():
            shutil.copy(pol, ep / "policy.py")
        (ep / "go.json").write_text(json.dumps({"mode": "policy" if pol.exists() else "none", "time": time.time()}))
    else:
        if sandbox is None:
            raise SystemExit("the live modes need the sandbox (the real robot is bound into it)")
        real_min = a.real_min or a.timeout_min
        if a.mode == "rsi":   # stage 1: world, harness.md and skills; no real robot in the sandbox
            prepared = Path(a.stage1_from).expanduser() / ep.name if a.stage1_from else None
            if prepared is not None and a.stage1_wait_root and (Path(a.stage1_wait_root).expanduser() / ep.name).exists():
                # the --stage1-only run has this episode queued: wait for it rather than evolve it twice
                while not (prepared / "stage1.json").exists():
                    time.sleep(30)
            if prepared is not None and (prepared / "stage1.json").exists():   # run ahead with --stage1-only
                shutil.copytree(prepared, run_dir, dirs_exist_ok=True, symlinks=True)
                info = json.loads((prepared / "stage1.json").read_text())
                row["stage1_from"] = str(prepared)
            else:
                info = stage1(ep, run_dir, a)
            logs.append(run_dir / "agent_events_evolve.jsonl")
            row.update({k: info.get(k) for k in ("evolve_s", "fidelity", "evolve_outputs")})
            cost += float(info.get("evolve_cost_usd") or 0.0)
            prompt = robodojo_prompt("rsi_real", ready, max(5, int(real_min * 0.8)), recipe)
        else:
            ws = _workspace(ep, run_dir, None, recipe)
            prompt = robodojo_prompt("online", ready, max(5, int(real_min * 0.8)), recipe)
        (run_dir / "prompt.md").write_text(prompt)
        # the live stage: the bridge on a unix socket, bound into the sandbox with the agent key
        keys = run_dir / "keys"
        keys.mkdir()
        key = secrets.token_bytes(32)
        (keys / "agent.key").write_bytes(key)
        sock = run_dir / "real.sock"
        bridge = Bridge(ep, sock, key, {"instruction": ready["instruction"], "max_steps": ready["max_steps"],
                                        "img_hw": 480}, run_dir / "real_trace.jsonl")
        bridge.start()
        (ep / "go.json").write_text(json.dumps({"mode": "live", "minutes": real_min + 15, "time": time.time()}))
        try:
            ares, secs, backend = _session(a, prompt, ws, run_dir, "", real_min, real_sandbox(sandbox, str(sock), keys))
        finally:
            bridge.stop()
        logs.append(run_dir / "agent_events.jsonl")
        steps = real_log(ws)
        row["real_steps"] = len(steps)
        row["real_step_status"] = json.dumps(dict(Counter(s.get("status") for s in steps)))
    cost += float(getattr(ares, "cost_usd", None) or 0.0)
    row.update({"agent_s": secs, "agent_ok": ares.ok, "agent_error": ares.error, "cost_usd": round(cost, 4),
                "model": backend.model,
                "audit_hits": len(audit_agent_log(logs, [str(ws), str(run_dir), "/workspace"]))})
    if not ares.ok and is_transient(ares.error):
        row["service_error"] = ares.error
    hit = next((m for f in logs if f.exists() for m in [LIMIT_RE.search(f.read_text(errors="ignore")[-20000:])] if m), None)
    if hit and not ares.ok:
        row["agent_error"] = f"credential: {hit.group(0)}; {row.get('agent_error') or ''}"   # to be redone
    return row


def wait_for_api(host: str = "api.anthropic.com", every_s: float = 30.0, max_h: float = 12.0) -> None:
    """Do not start an agent while this machine cannot reach the model API (a session would fail at once and the
    episode would be lost): wait until the API's name resolves and a TCP connection opens."""
    import socket

    t_end, said = time.time() + max_h * 3600, False
    while time.time() < t_end:
        try:
            socket.create_connection((host, 443), timeout=10).close()
            if said:
                print(f"[driver] {host} reachable again", flush=True)
            return
        except OSError as exc:
            if not said:
                print(f"[driver] cannot reach {host} ({exc}); waiting", flush=True)
                said = True
            time.sleep(every_s)


LIMIT_RE = re.compile(r"usage limit|hit your limit|limit reached|Not logged in|Invalid API key|OAuth token has expired|"
                      r"authentication_error", re.I)
_cred_ok: dict[str, float] = {}   # credential -> when it last answered


def _credentials() -> list[tuple[str, str]]:
    """``RUA_RSI_TOKENS`` ("file:line file:line ..."): the Claude credentials to use, in order of preference."""
    out = []
    for spec in os.environ.get("RUA_RSI_TOKENS", "").split():
        f, _, line = spec.partition(":")
        try:
            tok = Path(f).expanduser().read_text().splitlines()[int(line or 1) - 1].strip()
        except (OSError, IndexError, ValueError):
            continue
        if tok:
            out.append((spec, tok))
    return out


def _answers(tok: str) -> bool:
    """A one-word session with this credential (its own empty config): False when it is refused or out of quota."""
    env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
    with tempfile.TemporaryDirectory() as home:
        env.update(CLAUDE_CODE_OAUTH_TOKEN=tok, CLAUDE_CONFIG_DIR=home)
        try:
            r = subprocess.run([shutil.which("claude") or str(Path.home() / ".local/bin/claude"), "-p",
                                "reply with the single word ok"], env=env, capture_output=True, text=True, timeout=180)
        except (OSError, subprocess.TimeoutExpired):
            return False
    return r.returncode == 0 and "ok" in r.stdout.lower() and not LIMIT_RE.search(r.stdout + r.stderr)


def pick_credential() -> None:
    """Before a session: export the first credential of ``RUA_RSI_TOKENS`` that still answers (checked at most every
    10 minutes while it works); when none does, wait and try again. A session never starts on a refused credential,
    so an episode is not lost to an exhausted one. No-op without ``RUA_RSI_TOKENS``."""
    said = False
    while True:
        creds = _credentials()
        if not creds:
            return
        for spec, tok in creds:
            if time.time() - _cred_ok.get(tok, 0) < 600 or _answers(tok):
                _cred_ok[tok] = time.time()
                if os.environ.get("CLAUDE_CODE_OAUTH_TOKEN") != tok:
                    print(f"[driver] credential {spec}", flush=True)
                os.environ["CLAUDE_CODE_OAUTH_TOKEN"] = tok
                return
            _cred_ok.pop(tok, None)
        if not said:
            print("[driver] no credential answers; waiting", flush=True)
            said = True
        time.sleep(900)


QUOTA_RE = re.compile(r'"rate_limit_info":\{[^{}]*"unifiedWindows":\{"seven_day":\{"utilization":([0-9.]+),"resetsAt":([0-9]+)')


def weekly_usage(runs_root: Path) -> tuple[float, float] | None:
    """The subscription's seven-day utilization and reset time, from the newest rate-limit event Claude Code wrote into
    any agent log under ``runs_root`` (logs touched in the last 6 hours)."""
    best: tuple[float, float, float] | None = None   # (file mtime, utilization, resets_at)
    cutoff = time.time() - 6 * 3600
    for f in runs_root.glob("*/*/agent_events*.jsonl"):
        try:
            mt = f.stat().st_mtime
        except OSError:
            continue
        if mt < cutoff or (best is not None and mt <= best[0]):
            continue
        hits = QUOTA_RE.findall(f.read_text(errors="ignore"))
        if hits:
            best = (mt, float(hits[-1][0]), float(hits[-1][1]))
    return (best[1], best[2]) if best else None


def wait_for_quota(runs_root: Path, limit: float) -> None:
    """Start no new agent session while the subscription's weekly usage is at ``limit`` or above (the account keeps
    the rest for other work): wait until the window resets. Sessions already running finish."""
    said = False
    while limit < 1.0:
        u = weekly_usage(runs_root)
        if u is None or u[0] < limit or time.time() > u[1] + 300:
            if said:
                print(f"[driver] weekly usage below {limit:.0%} (or reset); going on", flush=True)
            return
        if not said:
            print(f"[driver] weekly usage {u[0]:.0%} >= {limit:.0%}: pausing until "
                  f"{time.strftime('%m-%d %H:%M', time.localtime(u[1]))}", flush=True)
            said = True
        time.sleep(300)


def run_stage1_only(root: Path, out: Path, a: argparse.Namespace) -> None:
    from concurrent.futures import ThreadPoolExecutor

    started: set[str] = set()
    futures = []
    # an episode the rsi run already reached evolves there; evolving it here too would only spend quota twice
    taken = lambda ep: bool(a.skip_in) and (Path(a.skip_in).expanduser() / ep.name).exists()
    last_new = time.time()
    with ThreadPoolExecutor(max(1, a.parallel)) as pool:
        while time.time() - last_new < a.idle_exit_min * 60 or any(not f.done() for f in futures):
            for ep in sorted(root.glob("*_L*")):
                if ep.name in started or not (ep / "ready.json").exists() or (out / ep.name / "stage1.json").exists():
                    continue
                if taken(ep):
                    continue
                started.add(ep.name)
                last_new = time.time()
                run_dir = out / ep.name

                def job(ep: Path = ep, run_dir: Path = run_dir) -> None:
                    # the pool queues every episode at once, so the quota check belongs here, when a session starts
                    wait_for_quota(out.parent, a.max_weekly)
                    pick_credential()
                    if taken(ep):   # the rsi run may have got there during the pause
                        return
                    shutil.rmtree(run_dir, ignore_errors=True)
                    run_dir.mkdir(parents=True)
                    print(f"[stage1] {ep.name}: started", flush=True)
                    try:
                        info = stage1(ep, run_dir, a)
                        err = str(info.get("evolve_error"))
                        if ("authenticate" in err and info["evolve_s"] < 60) or (not info["evolve_ok"] and LIMIT_RE.search(err)):
                            # the API refused the session before it began (e.g. a Cloudflare 403): leave the episode
                            # for a later pass instead of recording an empty stage 1, and give the API a break
                            print(f"[stage1] {ep.name}: {info['evolve_error'][:80]}; retrying later", flush=True)
                            shutil.rmtree(run_dir, ignore_errors=True)
                            time.sleep(600)
                            started.discard(ep.name)
                            return
                        print(f"[stage1] {ep.name}: {info['evolve_s']} s, fidelity {info.get('fidelity')}, "
                              f"outputs {info['evolve_outputs']}", flush=True)
                    except Exception as exc:  # noqa: BLE001
                        print(f"[stage1] {ep.name}: failed: {type(exc).__name__}: {exc}", flush=True)

                futures.append(pool.submit(job))
            time.sleep(10)
    print("[stage1] idle, exiting", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m rua_rsi.robodojo.driver")
    ap.add_argument("--run-root", required=True, help="the Windows run root as seen from WSL ($RUA_RSI_RD_WIN/runs/<name>)")
    ap.add_argument("--out", required=True, help="where workspaces, agent logs and runs.csv go (WSL side)")
    ap.add_argument("--mode", default="direct", choices=("direct", "online", "rsi"))
    ap.add_argument("--backend", default="claude")
    ap.add_argument("--auth", default="subscription")
    ap.add_argument("--model")
    ap.add_argument("--effort")
    ap.add_argument("--timeout-min", type=float, default=20.0, help="direct / online: the session; rsi: stage 1")
    ap.add_argument("--real-min", type=float, help="rsi: minutes for the live stage 2 (default --timeout-min)")
    ap.add_argument("--idle-exit-min", type=float, default=30.0, help="stop after this long with no new episode")
    ap.add_argument("--no-sandbox", action="store_true")
    ap.add_argument("--recipes", default=os.path.join(os.environ.get("RUA_RSI_RD_WIN", "rua_rsi_win"), "RoboDojo/XPolicyLab/policy/GPT_6_Astra_Direct_EEF/inspect/recipes"),
                    help="RoboDojo's per-task wiki entries (appended to the prompt, as the Astra baseline does)")
    ap.add_argument("--no-recipe", action="store_true", help="instruction only (ablation)")
    ap.add_argument("--stage1-only", action="store_true",
                    help="rsi: run stage 1 for every episode under --run-root that has frames (no go.json, no Isaac)")
    ap.add_argument("--stage1-from", help="rsi: take stage 1 from this --stage1-only output when it has the episode")
    ap.add_argument("--stage1-wait-root", help="rsi: an episode that has frames here (the --stage1-only run's "
                    "--run-root) waits for its stage 1 in --stage1-from instead of evolving it inline")
    ap.add_argument("--parallel", type=int, default=1, help="--stage1-only: sessions at once")
    ap.add_argument("--skip-in", help="--stage1-only: skip episodes that already have a folder here (the rsi run's --out)")
    ap.add_argument("--max-weekly", type=float, default=0.85,
                    help="start no new agent session while the subscription's weekly usage is at or above this")
    ap.add_argument("--fidelity-rounds", type=int, default=3,
                    help="rsi stage 1: send the agent back while its world fails rua_rsi.world.fidelity (0 = no gate)")
    a = ap.parse_args()
    root, out = Path(a.run_root), Path(a.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    if a.stage1_only:
        run_stage1_only(root, out, a)
        return
    rows_path = out / "runs.csv"
    last_new = time.time()
    while time.time() - last_new < a.idle_exit_min * 60:
        skip = set(os.environ.get("RUA_RSI_SKIP_EPS", "").split())   # episodes already run in another run root
        todo = sorted(ep for ep in root.glob("*_L*") if (ep / "ready.json").exists() and not (ep / "go.json").exists()
                      and ep.name not in skip)
        if not todo:
            time.sleep(5)
            continue
        for ep in todo:
            last_new = time.time()
            wait_for_api()
            wait_for_quota(out.parent, a.max_weekly)
            pick_credential()
            print(f"[driver] {ep.name}: agent ({a.backend} {a.model or 'default'}, {a.mode})", flush=True)
            try:
                row = run_agent(ep, out, a)
            except Exception as exc:  # noqa: BLE001
                row = {"agent_ok": False, "agent_error": f"{type(exc).__name__}: {exc}"}
            if not (ep / "go.json").exists():   # the session failed before handing over
                (ep / "go.json").write_text(json.dumps({"mode": "none", "time": time.time()}))
            if (ep / "rpc").is_dir() and not (ep / "rpc" / "end.json").exists():
                (ep / "rpc" / "end.json").write_text(json.dumps({"time": time.time()}))
            while not (ep / "result.json").exists():
                time.sleep(5)
            res = json.loads((ep / "result.json").read_text())
            (out / ep.name).mkdir(parents=True, exist_ok=True)
            shutil.copy(ep / "result.json", out / ep.name / "result.json")
            row.update({"episode": ep.name, "task": res.get("task"), "layout": res.get("layout"), "mode": a.mode,
                        "success": res.get("success"), "steps_used": res.get("steps_used"), "step_lim": res.get("step_lim"),
                        "policy_result": res.get("policy_result") or json.dumps(res.get("live")),
                        "policy_check": "; ".join(res.get("policy_check") or []), "instruction": res.get("instruction")})
            new = not rows_path.exists()
            with open(rows_path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
                if new:
                    w.writeheader()
                w.writerow(row)
            print(f"[driver] {ep.name}: success={res.get('success')} steps={res.get('steps_used')}/{res.get('step_lim')} "
                  f"real_steps={row.get('real_steps')} {row.get('agent_error') or ''}", flush=True)
            last_new = time.time()
    print("[driver] idle, exiting", flush=True)


if __name__ == "__main__":
    main()
