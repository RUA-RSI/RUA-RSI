"""Choose the hand-over for the real station from many stage-1 runs (evaluator side; agents never see this).

Every run's dry run (``test_plan.py``, which calls its harness's skills) is executed through the real-robot adapter
(``robot_real.SE3Robot``: the controller, IK, joint-rate limits and safety checks that will drive the station), in
  own    its own world, unperturbed and with perturb seeds 1-3, judged by its own success.py
  cross  every other run's world of the same task (built independently from the same first frames), judged by that world's
         success.py
  twin   the hand-built twin of the recorded scene (built from the whole recording: evaluator only), judged by its
         RoboDojo-style check
    python -m rua_rsi.se3.select_real run --roots R1,R2 --task-root real_inputs --out sel --jobs 32 --gpus 0,...,7
    python -m rua_rsi.se3.select_real one --plan WS --world WS2 --judge own|twin:<task> --seed N --task-json T
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

NEEDED = ("harness.md", "test_plan.py", "scene.xml", "success.py")
def COPY_IGNORE(d: str, names: list[str]) -> set[str]:
    """Skip videos, arrays, caches and run-private folders (``_cross`` ...), but keep ``__init__.py``: without it the plan's
    ``library`` would be a namespace package and lose to another world's ``library`` package later on sys.path.

    Generated diagnostic folders sometimes link back to ``library`` or ``frames``. They are not frozen plan inputs;
    following them can recurse through the workspace or fail on dangling links before evaluation even starts.
    """
    return {n for n in names if n.endswith((".mp4", ".npy")) or n in ("__pycache__", "real")
            or (n.startswith("_") and not n.endswith(".py")) or (Path(d) / n).is_symlink()}


def _execution_options(a: argparse.Namespace) -> dict:
    speed = float(getattr(a, "speed", 1.0))
    seconds = getattr(a, "seconds_per_command", None)
    if not math.isfinite(speed) or not 0 < speed <= 1:
        raise ValueError("--speed must be finite and in (0, 1]")
    if seconds is not None and (not math.isfinite(float(seconds)) or float(seconds) <= 0):
        raise ValueError("--seconds-per-command must be finite and positive")
    semantics = getattr(a, "success_semantics", "any_step_v1")
    if semantics not in ("any_step_v1", "final_state_v2"):
        raise ValueError("unknown success semantics")
    return {"speed": speed, "scale_budget": bool(getattr(a, "scale_budget", False)),
            "seconds_per_command": None if seconds is None else float(seconds), "success_semantics": semantics}


def _success_outcome(io, status: str, semantics: str) -> dict:
    """Keep historical any-step success distinct from the checker at the final executed step."""
    any_step = io.first_success_step is not None
    terminal = getattr(io, "last_check_result", None)
    last_step = getattr(io, "last_check_step", None)
    checked_terminal = (semantics == "final_state_v2" and terminal is not None and last_step is not None
                        and last_step == getattr(getattr(io, "sim", None), "steps", None))
    final = bool(terminal) if checked_terminal else None
    strict = final is True and status == "finished" and not io.check_error
    return {"success": strict if semantics == "final_state_v2" else any_step,
            "success_any_step": any_step, "terminal_check_success": final,
            "final_success": strict if checked_terminal else None,
            "final_checker_report": {"success": final, "step": last_step,
                                     "available": checked_terminal,
                                     "basis": "last executed-step checker result; no extra checker update"}}


def _scaled_budget(budget: int, options: dict) -> int:
    return int(round(budget / options["speed"])) if options["scale_budget"] and options["speed"] < 1 else budget


class CommandMetrics:
    """Commanded-target finite differences at nominal dt, not measured hardware speed or jerk.

    Acceleration needs two velocity intervals and jerk needs three; no initial-rest assumption is invented.
    Tracking is sampled from the simulated joint state after each completed command.
    """

    def __init__(self, io, seconds_per_command: float | None = None) -> None:
        self.io, self.seconds_per_command = io, seconds_per_command
        self.send = io.command
        state = io.read()
        self.previous = {a: [float(x) for x in s["q"]] for a, s in state.items()}
        self.velocity = self.acceleration = None
        self.count = self.completed = 0
        self.nominal_s = self.tracking_max_rad = 0.0
        self.max_velocity = self.max_acceleration = self.max_jerk = 0.0

    @staticmethod
    def _max_abs(values: dict[str, list[float]]) -> float:
        return max((abs(v) for row in values.values() for v in row), default=0.0)

    def command(self, targets: dict, duration_s: float) -> None:
        dt = float(duration_s)
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("command duration must be finite and positive")
        current = {a: [float(x) for x in s["q"]] for a, s in targets.items()}
        velocity = {a: [(x - p) / dt for x, p in zip(q, self.previous[a])] for a, q in current.items()}
        self.max_velocity = max(self.max_velocity, self._max_abs(velocity))
        acceleration = None
        if self.velocity is not None:
            acceleration = {a: [(v - p) / dt for v, p in zip(row, self.velocity[a])] for a, row in velocity.items()}
            self.max_acceleration = max(self.max_acceleration, self._max_abs(acceleration))
            if self.acceleration is not None:
                jerk = {a: [(v - p) / dt for v, p in zip(row, self.acceleration[a])] for a, row in acceleration.items()}
                self.max_jerk = max(self.max_jerk, self._max_abs(jerk))
        self.previous.update(current)
        self.velocity, self.acceleration = velocity, acceleration
        self.count += 1
        self.nominal_s += dt
        self.send(targets, duration_s)
        self.completed += 1
        state = self.io.read()
        self.tracking_max_rad = max(self.tracking_max_rad, self._max_abs({
            a: [x - q for x, q in zip(target, state[a]["q"])] for a, target in current.items()}))

    def report(self) -> dict:
        return {"control_command_count": self.count, "completed_control_command_count": self.completed,
                "nominal_sim_action_s": round(self.nominal_s, 6),
                "estimated_relay_action_s": None if self.seconds_per_command is None else round(self.count * self.seconds_per_command, 6),
                "tracking_max_rad": round(self.tracking_max_rad, 6),
                "tracking_source": "simulated joint state after each completed command",
                "target_motion_proxy": {"basis": "commanded joint targets / nominal command dt; not measured hardware motion",
                                        "max_velocity_rad_s": round(self.max_velocity, 6),
                                        "max_acceleration_rad_s2": round(self.max_acceleration, 6),
                                        "max_jerk_rad_s3": round(self.max_jerk, 6)}}


_EVALUATOR_ENTRY = ("import argparse,json,sys; from rua_rsi.se3.select_real import _evaluate_one; "
                    "_evaluate_one(argparse.Namespace(**json.loads(sys.argv[1])))")


def _sandboxed_evaluation(a: argparse.Namespace, *, timeout: int = 900,
                          env_overrides: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    """Only the isolated child imports or executes generated plans and success checks."""
    from ..sandbox import SandboxSpec

    options = _execution_options(a)
    plan, world = Path(a.plan).resolve(), Path(a.world or a.plan).resolve()
    task_json = Path(a.task_json).resolve()
    package = Path(__file__).resolve().parents[1]
    sb = SandboxSpec.default()
    if not sb.available():
        raise RuntimeError("selector requires usable bubblewrap; generated plans are never evaluated without a sandbox")
    # No agent CLI or its configuration is needed by a frozen plan. Retain only the evaluator's runtime and package.
    sb.expose_ro = list(dict.fromkeys((str(Path(sys.prefix).resolve()),
                                      str(Path(sys.executable).resolve().parent.parent), str(package))))
    binds = [(str(p), str(p)) for p in dict.fromkeys((plan, world, task_json.parent))]
    if a.judge.startswith("twin:"):
        hidden = package / "se3" / "hidden"
        binds.append((str(hidden), str(hidden)))  # evaluator-side twin module/assets, hidden from stage-1 agents
    payload = {"plan": str(plan), "world": str(world), "judge": a.judge, "seed": a.seed,
               "task_json": str(task_json), **options}
    # A whitelist is safer than trying to enumerate every provider's credential variable.
    keep = {"PATH", "LANG", "LC_ALL", "LC_CTYPE", "TZ", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES",
            "MUJOCO_EGL_DEVICE_ID", "MUJOCO_GL", "PYOPENGL_PLATFORM", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS", "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES"}
    env = {k: v for k, v in os.environ.items() if k in keep}
    env.update({k: v for k, v in (env_overrides or {}).items() if k in keep})
    env.update(PYTHONPATH=str(package.parent), PYTHONDONTWRITEBYTECODE="1", XDG_CACHE_HOME="/tmp/.cache",
               NUMBA_CACHE_DIR="/tmp/.numba")
    with tempfile.TemporaryDirectory(prefix="wrsi_selector_sandbox_") as tmp:
        prefix = sb.prefix(Path(tmp), ro_binds=binds)
        # Offline policy evaluation never needs network access. Re-set PYTHONPATH after default benchmark scrubbing.
        prefix = prefix[:1] + ["--unshare-net"] + prefix[1:-1] + ["--setenv", "PYTHONPATH", env["PYTHONPATH"], "--"]
        return subprocess.run(prefix + [sys.executable, "-c", _EVALUATOR_ENTRY, json.dumps(payload)],
                              capture_output=True, text=True, timeout=timeout, env=env)


def one(a: argparse.Namespace) -> None:
    try:
        pr = _sandboxed_evaluation(a, timeout=getattr(a, "timeout", 900))
    except subprocess.TimeoutExpired:
        print("RESULT " + json.dumps({"status": "timeout", "success": False, **_execution_options(a)}))
        return
    if pr.stdout:
        print(pr.stdout, end="" if pr.stdout.endswith("\n") else "\n")
    if pr.returncode:
        raise RuntimeError(f"sandboxed selector failed ({pr.returncode}): {pr.stderr[-1200:]}")


def _evaluate_one(a: argparse.Namespace) -> None:
    from .robot_real import SE3Robot, SimIO

    plan, world = Path(a.plan).resolve(), Path(a.world or a.plan).resolve()
    task = json.loads(Path(a.task_json).read_text())
    seed = None if a.seed in (None, "none", "") else int(a.seed)
    if a.judge.startswith("twin:"):
        from .hidden.twin_io import TwinIO
        io = TwinIO(a.judge[5:], 0, world / "frames")
    else:
        io = SimIO(world / "scene.xml", world / "frames", seed, world / "success.py",
                   track_final_success=getattr(a, "success_semantics", "any_step_v1") == "final_state_v2")
    options = _execution_options(a)
    budget = _scaled_budget(int(task["max_steps"]), options)
    robot = SE3Robot(io, json.loads((plan / "frames" / "topdown_t0_calib.json").read_text()), budget, speed=options["speed"])
    metrics = CommandMetrics(io, options["seconds_per_command"])
    io.command = metrics.command
    tmp = Path(tempfile.mkdtemp(prefix="wrsi_sel_"))
    shutil.copytree(plan, tmp / "ws", ignore=COPY_IGNORE)
    os.chdir(tmp / "ws")
    sys.path = [str(tmp / "ws")] + [x for x in sys.path if Path(x).resolve() not in (plan, world)]
    for m in [m for m in sys.modules if m == "library" or m.startswith("library.")]:
        del sys.modules[m]
    t0, status, err = time.perf_counter(), "finished", None
    import contextlib, io as _io
    buf = _io.StringIO()
    try:
        spec = importlib.util.spec_from_file_location("agent_test_plan", tmp / "ws" / "test_plan.py")
        mod = importlib.util.module_from_spec(spec)
        with contextlib.redirect_stdout(buf):
            spec.loader.exec_module(mod)  # type: ignore[union-attr]
            mod.run(robot)
    except Exception:  # noqa: BLE001
        status, err = "error", traceback.format_exc(limit=3)[-1200:]
    det = io.details() if hasattr(io, "details") else {}
    policy_wall_s = time.perf_counter() - t0
    model = getattr(getattr(io, "sim", None), "model", None)
    out = {"plan": str(plan), "world": str(world), "judge": a.judge, "seed": seed, "status": status, "error": err,
           "steps": robot.steps, "budget": budget, "original_budget": int(task["max_steps"]), **options,
           **metrics.report(), "policy_wall_s": round(policy_wall_s, 4),
           "sim_model_counts": {k: int(getattr(model, k)) for k in ("nq", "nv", "nbody", "ngeom") if hasattr(model, k)},
           **_success_outcome(io, status, options["success_semantics"]),
           "first_success_step": io.first_success_step, "check_error": io.check_error,
           "details": {k: det[k] for k in ("presses", "failed", "moves", "violation", "on_peg", "target_peg") if k in det}, "wall_s": round(policy_wall_s, 1),
           "stdout_tail": buf.getvalue()[-600:]}
    shutil.rmtree(tmp, ignore_errors=True)
    print("RESULT " + json.dumps(out, default=str))


def run(a: argparse.Namespace) -> None:
    from ..sandbox import SandboxSpec

    options = _execution_options(a)
    if not SandboxSpec.default().available():
        raise RuntimeError("selector requires bubblewrap; refusing unsandboxed execution of generated plans")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    runs: dict[str, list[Path]] = {}
    for root in a.roots.split(","):
        for d in sorted(Path(root).iterdir()):
            ws = d / "workspace"
            if d.name.startswith("_") or not (d / "result.json").exists() or not all((ws / f).exists() for f in NEEDED):
                continue
            if a.only and not d.name.startswith(a.only):
                continue
            task = json.loads((d / "result.json").read_text()).get("task") or ("hanoi" if d.name.startswith("hanoi") else "press_number")
            runs.setdefault(task, []).append(d)
    jobs = []
    for task, ds in runs.items():
        tj = str(Path(a.task_root) / task / "task.json")
        for p in ds:
            for s in ("none", "1", "2", "3"):
                jobs.append(("own", task, p, p, "own", s, tj))
            jobs.append(("twin", task, p, p, f"twin:{task}", "none", tj))
            for w in ([] if a.no_cross else ds):
                if w != p:
                    jobs.append(("cross", task, p, w, "own", "none", tj))
    gpus = [g for g in a.gpus.split(",") if g]
    done_file = out / "results.jsonl"
    seen = set()
    if done_file.exists():
        for ln in done_file.read_text().splitlines():
            r = json.loads(ln)
            previous = {"speed": float(r.get("speed", 1.0)), "scale_budget": bool(r.get("scale_budget", False)),
                        "seconds_per_command": r.get("seconds_per_command"),
                        "success_semantics": r.get("success_semantics", "any_step_v1")}
            if previous != options:
                raise ValueError("existing selector results use different speed/budget/timing options; choose a new --out")
            seen.add((r["kind"], r["plan_run"], r["world_run"], str(r["seed"]) if r["seed"] is not None else "none"))
    jobs = [j for j in jobs if (j[0], j[2].name + "@" + j[2].parent.name, j[3].name + "@" + j[3].parent.name, j[5]) not in seen]
    print(f"[select] {sum(len(v) for v in runs.values())} runs, {len(jobs)} jobs", flush=True)
    lock = __import__("threading").Lock()

    def work(i_job):
        i, (kind, task, p, w, judge, seed, tj) = i_job
        env = {}
        if gpus:
            g = gpus[i % len(gpus)]; env.update(CUDA_VISIBLE_DEVICES=g, MUJOCO_EGL_DEVICE_ID="0", MUJOCO_GL="egl")
        case = argparse.Namespace(plan=str(p / "workspace"), world=str(w / "workspace"), judge=judge, seed=seed,
                                  task_json=tj, **options)
        try:
            pr = _sandboxed_evaluation(case, timeout=a.timeout, env_overrides=env)
            line = [l for l in pr.stdout.splitlines() if l.startswith("RESULT ")]
            r = json.loads(line[-1][7:]) if line and pr.returncode == 0 else {
                "status": "crash", "error": pr.stderr[-800:] or "sandboxed evaluator returned no result", "success": False}
        except subprocess.TimeoutExpired:
            r = {"status": "timeout", "success": False}
        r.update(options)
        r.update(kind=kind, task=task, plan_run=p.name + "@" + p.parent.name, world_run=w.name + "@" + w.parent.name,
                 seed=None if seed == "none" else int(seed))
        with lock:
            with open(done_file, "a") as f:
                f.write(json.dumps(r, default=str) + "\n")
        return r

    with ThreadPoolExecutor(a.jobs) as ex:
        for k, r in enumerate(ex.map(work, enumerate(jobs))):
            if (k + 1) % 50 == 0:
                print(f"[select] {k + 1}/{len(jobs)}", flush=True)
    done_file.touch(exist_ok=True)
    summarize(done_file, out / "summary.json")


def summarize(results: Path, dest: Path) -> dict:
    rows = [json.loads(l) for l in results.read_text().splitlines()]
    tab: dict[str, dict] = {}
    for r in rows:
        t = tab.setdefault(r["plan_run"], {"task": r["task"], "own": [0, 0], "cross": [0, 0], "twin": None, "steps": [],
                                           "world_hosted": [0, 0]})
        if r["kind"] == "twin":
            d = r.get("details") or {}
            t["twin"] = {"success": r["success"], "steps": r.get("steps"), "details": d, "status": r.get("status"),
                         "error": (r.get("error") or "").strip().splitlines()[-1:] }
            if "moves" in d:   # Hanoi progress in the twin: pieces placed on a new peg, and how many end on the target
                t["twin"]["n_moves"] = len(d["moves"])
                t["twin"]["on_target"] = sum(1 for v in (d.get("on_peg") or {}).values() if v == d.get("target_peg"))
        else:
            t[r["kind"]][0] += int(bool(r["success"])); t[r["kind"]][1] += 1
            if r["success"]:
                t["steps"].append(r.get("steps"))
    for r in rows:  # how many other plans succeed in this run's world (a world nobody else can solve may be wrong)
        if r["kind"] == "cross" and r["world_run"] in tab:
            w = tab[r["world_run"]]["world_hosted"]; w[0] += int(bool(r["success"])); w[1] += 1
    for k, t in tab.items():
        t["score"] = round((t["own"][0] / max(1, t["own"][1])) * 0.25 + (t["cross"][0] / max(1, t["cross"][1])) * 0.5
                           + (0.25 if t["twin"] and t["twin"]["success"] else 0.0), 3)
        t["median_steps"] = sorted(t["steps"])[len(t["steps"]) // 2] if t["steps"] else None
        del t["steps"]
    dest.write_text(json.dumps(tab, indent=1))
    for task in sorted({t["task"] for t in tab.values()}):
        print(f"== {task}")
        for k, t in sorted(((k, t) for k, t in tab.items() if t["task"] == task), key=lambda kt: -kt[1]["score"]):
            print(f"{k:42s} score {t['score']:.2f}  own {t['own'][0]}/{t['own'][1]}  cross {t['cross'][0]}/{t['cross'][1]}  "
                  f"twin {(t['twin'] or {}).get('success')}  hosted {t['world_hosted'][0]}/{t['world_hosted'][1]}  steps {t['median_steps']}"
                  + (f"  twin_moves {t['twin'].get('n_moves')} on_target {t['twin'].get('on_target')}" if t["twin"] and "n_moves" in t["twin"] else ""))
    return tab


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m rua_rsi.se3.select_real")
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("one")
    o.add_argument("--plan", required=True); o.add_argument("--world"); o.add_argument("--judge", default="own")
    o.add_argument("--seed", default="none"); o.add_argument("--task-json", required=True)
    o.add_argument("--timeout", type=int, default=900, help="wall-clock limit for the isolated evaluator")
    r = sub.add_parser("run")
    r.add_argument("--roots", required=True); r.add_argument("--task-root", required=True); r.add_argument("--out", required=True)
    r.add_argument("--jobs", type=int, default=24); r.add_argument("--gpus", default=""); r.add_argument("--timeout", type=int, default=900)
    r.add_argument("--no-cross", action="store_true", help="skip the cross-world matrix (own world + twin only)")
    r.add_argument("--only", default="", help="only runs whose name starts with this (e.g. hanoi)")
    for parser in (o, r):
        parser.add_argument("--speed", type=float, default=1.0, help="adapter speed factor in (0, 1], as on the station")
        parser.add_argument("--scale-budget", action="store_true", help="with speed < 1, divide max_steps by speed")
        parser.add_argument("--seconds-per-command", type=float, default=None,
                            help="optional relay-time estimate per command; no estimate is made unless supplied")
        parser.add_argument("--success-semantics", choices=("any_step_v1", "final_state_v2"), default="any_step_v1",
                            help="versioned final-state checker requirement; v1 preserves historical accounting")
    s = sub.add_parser("summary"); s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "one":
        one(a)
    elif a.cmd == "run":
        run(a)
    else:
        summarize(Path(a.out) / "results.jsonl", Path(a.out) / "summary.json")


if __name__ == "__main__":
    main()
