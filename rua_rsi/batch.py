"""Run many RUA-RSI tasks in parallel, one benchmark env per GPU slot.

The agents run remotely (Claude / Codex over the network); the GPUs only render the benchmark and
the agents' own worlds. Each job gets ``CUDA_VISIBLE_DEVICES=<gpu>`` and ``MUJOCO_EGL_DEVICE_ID=<gpu>``.

    rua-rsi batch --spec configs/examples/four_methods_libero_max.yaml --gpus 0-7 --jobs-per-gpu 2
    rua-rsi batch --spec ... --out <same dir> --resume   # keep finished jobs, rerun the rest

Spec (YAML):
    name: four_methods
    defaults: {img_hw: 512, backend: claude, auth: bedrock, model: us.anthropic.claude-opus-5-5}
    limits: {claude: 8}                    # max concurrent jobs per backend (optional)
    start_gap_s: {claude: 4}               # min seconds between two starts of one backend (optional)
    scenario_sets:
      max: [{file: benchmarks/v1/libero_max100c.json}]
    jobs:                                  # every arm runs on every scene of its set
      - {arm: direct, set: max, mode: direct, timeout_min: 20}
      - {arm: rsi, set: max, mode: rsi, timeout_min: 40, real_min: 30}
    chains:                                # RUA-RSI-Continuous: one chain per set, its scenes in order
      - {name: cont, arm: cont, set: max, mode: rsi_cont3, timeout_min: 40, real_min: 30}
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

RUN_KEYS = ("benchmark", "suite", "task", "init", "seed", "max_steps", "img_hw", "backend", "auth", "model", "effort", "mode",
            "timeout_min", "library", "n_perturb", "endpoint", "practice_gate", "real_min", "case_id")


def parse_gpus(text: str) -> list[str]:
    out: list[str] = []
    for part in str(text).split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out += [str(i) for i in range(int(a), int(b) + 1)]
        elif part:
            out.append(part)
    return out


def _as_list(v: Any) -> list[int]:
    if isinstance(v, str):
        return [int(x) for x in parse_gpus(v)]
    return [int(x) for x in (v if isinstance(v, list) else [v])]


SHORT = {"libero_spatial": "spatial", "libero_object": "object", "libero_goal": "goal", "libero_10": "long"}


def scenario_name(sc: dict[str, Any]) -> str:
    suite = str(sc["suite"])
    fam = next((k for k in sorted(SHORT, key=len, reverse=True) if suite == k or suite.startswith(k + "_")), suite)
    rest = suite[len(fam):].lstrip("_")
    pre = {"libero_pro": "pro", "libero_plus": "plus", "robocasa": "rc", "libero_max": "max", "se3": "se3"}.get(sc.get("benchmark"), "lib")
    if sc.get("benchmark") == "se3":   # one task per suite; the layout is the seed
        return f"se3_{suite}_s{sc.get('seed', 0)}"
    return "_".join(x for x in (pre, SHORT.get(fam, fam), rest, f"t{sc['task']}") if x) + (f"_i{sc['init']}" if int(sc.get("init", 0)) else "")


def expand_sets(spec: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """scenario_sets: {name: [{benchmark, suite, tasks, inits?}, ...]} -> ordered scenario lists.
    An entry {file: benchmarks/v1/<set>.json} adds a fixed scene list (scripts/fixed_sets.py), optionally narrowed by
    `suites: [...]` and `first: N` (the first N scenes of the file)."""
    out = {}
    for name, entries in (spec.get("scenario_sets") or {}).items():
        lst = []
        for e in entries:
            if "file" in e:
                p = Path(e["file"])
                p = p if p.is_absolute() else Path(__file__).resolve().parents[1] / p
                scenes = json.loads(p.read_text())
                if e.get("suites"):
                    scenes = [x for x in scenes if x["suite"] in e["suites"]]
                for x in scenes[: e.get("first")]:
                    sc = {"benchmark": x.get("benchmark", "libero"), "suite": x["suite"], "task": x["task"], "init": x.get("init", 0)}
                    sc.update({k: x[k] for k in ("seed", "case_id") if k in x})
                    sc["name"] = scenario_name(sc)
                    lst.append(sc)
                continue
            for t in _as_list(e.get("tasks", "0-9")):
                for i in _as_list(e.get("inits", [0])):
                    sc = {"benchmark": e.get("benchmark", "libero"), "suite": e["suite"], "task": t, "init": i}
                    sc["name"] = scenario_name(sc)
                    lst.append(sc)
        out[name] = lst
    return out


def expand_jobs(spec: dict[str, Any]) -> list[dict[str, Any]]:
    defaults = spec.get("defaults", {})
    sets = expand_sets(spec)
    jobs = []
    for c in spec.get("chains") or []:
        base = {"auth": "subscription", **defaults, **c}
        scen = [{**sc, "name": f'{sc["name"]}_{c["arm"]}'} for sc in sets[c["set"]]]
        jobs.append({**base, "mode": c.get("mode", "rsi_cont3"), "chain_scenarios": scen})
    set_jobs = []
    set_order = list(sets)
    for a_idx, j in enumerate(spec.get("jobs") or []):
        if "set" not in j:
            continue
        for s_idx, sc in enumerate(sets[j["set"]]):
            job = {"auth": "subscription", **defaults, **{k: v for k, v in j.items() if k not in ("set", "arm")},
                   "benchmark": sc["benchmark"], "suite": sc["suite"], "task": sc["task"], "init": sc["init"],
                   **{k: sc[k] for k in ("seed", "case_id") if k in sc}}
            job["name"] = f'{sc["name"]}_{j["arm"]}'
            set_jobs.append(((set_order.index(j["set"]), s_idx, a_idx), job))
    # scenario-major: every arm of a scenario before the next scenario, sets in the order listed
    jobs += [jb for _, jb in sorted(set_jobs, key=lambda x: x[0])]
    plain = [j for j in (spec.get("jobs") or []) if "set" not in j]
    spec = {**spec, "jobs": plain}
    for j in spec["jobs"]:
        base = {"auth": "subscription", **defaults, **j}
        tasks = base.pop("tasks", None)
        inits = base.pop("inits", None)
        for t in (_as_list(tasks) if tasks is not None else [base.get("task")]):
            for i in (_as_list(inits) if inits is not None else [base.get("init")]):
                job = dict(base)
                name = job["name"]
                if tasks is not None:
                    job["task"], name = t, f"{name}_t{t}"
                if inits is not None:
                    job["init"], name = i, f"{name}_i{i}"
                job["name"] = name
                jobs.append(job)
    if spec.get("order") == "scene" and not any("chain_scenarios" in j for j in jobs):
        # run every arm of one scene before the next scene, so a partial batch still has complete comparisons
        suites = list(dict.fromkeys(j.get("suite") for j in jobs))
        jobs.sort(key=lambda j: (suites.index(j.get("suite")), j.get("task") or 0, j.get("init") or 0))
    names = [j["name"] for j in jobs]
    if len(set(names)) != len(names):
        raise ValueError(f"job names must be unique: {names}")
    outputs: set[str] = set()
    for job in jobs:
        for scene in job.get("chain_scenarios", [job]):
            if scene["name"] in outputs:
                raise ValueError(f"scene output names must be unique: {scene['name']}")
            outputs.add(scene["name"])
    return jobs


def chain_argv(job: dict[str, Any], out: Path) -> list[str]:
    cdir = out / "_chains" / job["name"]
    cdir.mkdir(parents=True, exist_ok=True)
    spec = {k: job.get(k) for k in ("backend", "auth", "model", "effort", "timeout_min", "n_perturb", "practice_gate",
                                    "endpoint", "mode", "start", "real_min") if job.get(k) is not None}
    spec.update(chain=job["name"], scenarios=[{**sc, "img_hw": job.get("img_hw", 512)} for sc in job["chain_scenarios"]])
    (cdir / "chain_spec.json").write_text(json.dumps(spec, indent=1))
    return [sys.executable, "-m", "rua_rsi.cli", "chain", "--spec-json", str(cdir / "chain_spec.json"), "--out", str(out)]


def chain_done(job: dict[str, Any], out: Path) -> bool:
    log = out / "_chains" / job["name"] / "chain.jsonl"
    return log.exists() and len(log.read_text().splitlines()) >= len(job["chain_scenarios"])


def job_argv(job: dict[str, Any], runs_root: Path) -> list[str]:
    argv = [sys.executable, "-m", "rua_rsi.cli", "run", "--runs-root", str(runs_root)]
    flag = {"img_hw": "--img-hw", "max_steps": "--max-steps", "timeout_min": "--timeout-min", "n_perturb": "--n-perturb"}
    for key in RUN_KEYS:
        if job.get(key) is not None:
            argv += [flag.get(key, f"--{key.replace('_', '-')}"), str(job[key])]
    if job.get("no_sandbox"):
        argv.append("--no-sandbox")
    return argv


def moved_objects(result: dict[str, Any], thresh: float = 0.02) -> list[str]:
    a, b = result.get("ground_truth_t0") or {}, result.get("ground_truth_end") or {}
    moved = []
    for name, p in a.items():
        q = b.get(name)
        if q is not None and sum((x - y) ** 2 for x, y in zip(p, q)) ** 0.5 > thresh:
            moved.append(name)
    return moved


def _audit(result: dict[str, Any]) -> int:
    from .loop import audit_agent_log

    run_dir = Path(result.get("run_dir") or ".")
    return len(audit_agent_log([run_dir / f"agent_events{x}.jsonl" for x in ("_evolve", "")], [str(run_dir / "workspace"), str(run_dir), "/workspace"]))


def _canonical_result(job_dir: Path) -> tuple[Path, dict[str, Any]] | None:
    pointer = job_dir / "canonical_result.json"
    if pointer.exists() or pointer.is_symlink():
        try:
            if pointer.is_symlink():
                raise ValueError("pointer must not be a symlink")
            relative = json.loads(pointer.read_text())["path"]
            if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
                raise ValueError("path must be a nonempty relative string")
            target = (job_dir / relative).resolve()
            if not target.is_relative_to(job_dir.resolve()) or not target.is_file():
                raise ValueError("target is missing or outside this job")
            result = json.loads(target.read_text())
            if not isinstance(result, dict):
                raise ValueError("target must contain a result object")
            return target, result
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"invalid canonical result pointer: {pointer}") from exc
    return None


def latest_result(job_dir: Path) -> dict[str, Any] | None:
    canonical = _canonical_result(job_dir)
    if canonical is not None:
        return canonical[1]
    results = sorted(job_dir.rglob("result.json"), key=lambda p: p.stat().st_mtime) if job_dir.exists() else []
    return json.loads(results[-1].read_text()) if results else None


def needs_rerun(job_dir: Path) -> bool:
    """No result yet (never ran, or killed), or the agent was stopped by the service (rate limit etc.)."""
    r = latest_result(job_dir)
    if r is None:
        return True
    if (job_dir / "canonical_result.json").exists():
        return False  # an explicit reconciled attempt is frozen; do not buy another model attempt
    from .backends.base import is_transient

    ar = r.get("agent_result") or {}
    return bool(r.get("service_error")) or (r.get("status") == "no_policy" and not ar.get("ok") and is_transient(ar.get("error")))


def _tokens_in(usage: dict[str, Any]) -> int | None:
    return sum(usage.get(k) or 0 for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")) or None


def world_timeline(result: dict[str, Any]) -> dict[str, Any]:
    """The tool timeline of the stage that builds the world: stage 1 of RUA-RSI, else the run's only stage."""
    return result.get("timeline_evolve") or result.get("timeline") or {}


def last_known(values: list | None) -> Any:
    """The last value that is known (e.g. the result of the last dry run)."""
    return next((v for v in reversed(values or []) if v is not None), None)


def summarize(job: dict[str, Any], job_dir: Path, returncode: int | None, wall_s: float) -> dict[str, Any]:
    """One row of summary.json. ``agent_*``, ``*_tokens`` and ``cost_usd`` are the live stage (the only stage of Direct and
    Online), ``evolve_*`` is stage 1, the rehearsal, and ``cost_total_usd`` is both. The world and dry-run fields come from
    the stage that built the world."""
    return _summary_row(job, latest_result(job_dir), returncode, wall_s)


def _summary_row(job: dict[str, Any], r: dict[str, Any] | None, returncode: int | None,
                 wall_s: float | None) -> dict[str, Any]:
    row: dict[str, Any] = {k: job.get(k) for k in ("name", "backend", "mode", "img_hw", "benchmark", "suite", "task", "init")}
    row.update(gpu=job.get("_gpu"), returncode=returncode, wall_s=round(wall_s, 1) if wall_s is not None else None)
    if r is None:
        row["status"] = "no_result"
        return row
    ar, ev = r.get("agent_result") or {}, r.get("agent_result_evolve") or {}
    usage, usage_ev = ar.get("usage") or {}, ev.get("usage") or {}
    costs = [x["cost_usd"] for x in (ev, ar) if x.get("cost_usd") is not None]
    ge, we, tl = r.get("goal_eval") or {}, r.get("world_eval") or {}, world_timeline(r)
    row.update(
        model=(r.get("agent") or {}).get("model") or job.get("model"),
        status=r.get("status"),
        success=r.get("success"),
        moved=moved_objects(r),
        target_correct=ge.get("target_correct"),
        destination_correct=ge.get("destination_correct"),
        world_coverage=we.get("coverage"),
        world_xy_err_m=we.get("mean_xy_err_m"),
        world_target_modeled=we.get("true_target_modeled"),
        world_goal_correct=we.get("world_goal_correct"),
        world_depth_mae_m=last_known(tl.get("compare_depth_mae_m")),
        rehearsed_ok=last_known(tl.get("practice_success")),
        steps_used=r.get("steps_used"),
        instruction=(r.get("info") or {}).get("instruction"),
        evolve_s=(r.get("timings") or {}).get("evolve_s"),
        evolve_backoff_s=(r.get("timings") or {}).get("evolve_backoff_s"),
        agent_ok=ar.get("ok"),
        agent_s=(r.get("timings") or {}).get("agent_s"),
        agent_backoff_s=(r.get("timings") or {}).get("agent_backoff_s"),
        total_s=(r.get("timings") or {}).get("total_s"),
        service_error=r.get("service_error"),
        plan_used_percent=usage.get("plan_used_percent"),
        first_world_s=tl.get("first_world_init_s"),
        n_compare=tl.get("n_compare"),
        n_practice=tl.get("n_practice"),
        evolve_input_tokens=_tokens_in(usage_ev),
        evolve_output_tokens=usage_ev.get("output_tokens"),
        evolve_cost_usd=ev.get("cost_usd"),
        input_tokens=_tokens_in(usage),
        output_tokens=usage.get("output_tokens"),
        cost_usd=ar.get("cost_usd"),
        cost_total_usd=round(sum(costs), 6) if costs else None,
        audit_hits=_audit(r),
        agent_error=ar.get("error"),
        eval_error=r.get("eval_error"),
        run_dir=r.get("run_dir"),
    )
    return row


def _chain_rows(job: dict[str, Any], out: Path, previous: dict[str, dict[str, Any]], start: int = 0) -> list[dict[str, Any]]:
    """Only entries appended by run_continual are complete, including after a worker error."""
    log = out / "_chains" / job["name"] / "chain.jsonl"
    rows: list[dict[str, Any]] = []
    if not log.exists():
        return rows
    scenes = job["chain_scenarios"]
    for k, line in enumerate(log.read_text().splitlines()[start:], start + 1):
        event = json.loads(line)
        if k > len(scenes) or event["k"] != k or event["name"] != scenes[k - 1]["name"]:
            raise ValueError(f"unexpected scene at {log}:{k}")
        scene = {**job, "img_hw": job.get("img_hw", 512), **scenes[k - 1]}
        name, run = scene["name"], Path(event["run_dir"])
        prev = previous.get(name, {})
        if "_gpu" not in scene and prev.get("run_dir") == event["run_dir"]:
            scene["_gpu"] = prev.get("gpu")
        # A copied batch may have moved. An unlogged retry may have a newer mtime.
        job_dir = out / name
        recorded = (job_dir / run.name / "result.json").resolve()
        if not run.name or not recorded.is_relative_to(job_dir.resolve()):
            raise ValueError(f"invalid chain run directory: {run}")
        wall_s = event["wall_s"]
        canonical = _canonical_result(job_dir)
        if canonical is None:
            result = json.loads(recorded.read_text()) if recorded.is_file() else None
        else:
            target, result = canonical
            if target != recorded:
                scene["_gpu"], wall_s = None, None
        row = _summary_row(scene, result, None, wall_s)
        if result is None:
            # Preserve the logged verdict if the detailed result has been removed.
            costs = [event[key] for key in ("cost_evolve_usd", "cost_live_usd") if event.get(key) is not None]
            row.update(run_dir=str(run), model=scene.get("model"), success=event.get("success"),
                       evolve_s=event.get("evolve_s"), agent_s=event.get("agent_s"),
                       evolve_cost_usd=event.get("cost_evolve_usd"), cost_usd=event.get("cost_live_usd"),
                       cost_total_usd=round(sum(costs), 6) if costs else None)
        rows.append(row)
    return rows


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, bool):
        return "Y" if v else "n"
    if isinstance(v, float):
        return f"{v:.3g}"
    if isinstance(v, list):
        return ", ".join(map(str, v)) or "-"
    return str(v)


def _rate(rows: list[dict[str, Any]], key: str) -> str:
    vals = [r.get(key) for r in rows if r.get(key) is not None]
    if not vals:
        return "-"
    if all(isinstance(v, bool) for v in vals):
        return f"{sum(vals)}/{len(vals)}"
    return f"{sum(vals) / len(vals):.3g}"


def write_report(rows: list[dict[str, Any]], out: Path, spec_name: str) -> None:
    (out / "summary.json").write_text(json.dumps(rows, indent=1, default=str))
    cols = [("job", "name"), ("model", "model"), ("mode", "mode"), ("success", "success"), ("target ok", "target_correct"),
            ("dest ok", "destination_correct"), ("moved", "moved"), ("world cover", "world_coverage"),
            ("world xy err m", "world_xy_err_m"), ("world target ok", "world_goal_correct"), ("depth mae m", "world_depth_mae_m"),
            ("1st world s", "first_world_s"), ("#dry runs", "n_practice"), ("last dry run ok", "rehearsed_ok"),
            ("stage 1 s", "evolve_s"), ("live s", "agent_s"), ("live wait s", "agent_backoff_s"), ("total s", "total_s"),
            ("total $", "cost_total_usd"), ("steps", "steps_used"), ("audit", "audit_hits"), ("status", "status")]
    lines = [f"# {spec_name}", "", "| " + " | ".join(c for c, _ in cols) + " |", "|" + " --- |" * len(cols)]
    for r in rows:
        lines.append("| " + " | ".join(_fmt(r.get(k)) for _, k in cols) + " |")
    groups: dict[tuple, list] = defaultdict(list)
    for r in rows:
        groups[(r.get("model"), r.get("mode"))].append(r)
    lines += ["", "## By model and mode", "",
              "| model | mode | runs | success | target ok | world target ok | world cover | last dry run ok | mean stage 1 s | "
              "mean live s | mean total $ |", "|" + " --- |" * 11]
    for (m, mode), rs in sorted(groups.items(), key=lambda x: (str(x[0][0]), str(x[0][1]))):
        lines.append(f"| {m} | {mode} | {len(rs)} | {_rate(rs, 'success')} | {_rate(rs, 'target_correct')} | "
                     f"{_rate(rs, 'world_goal_correct')} | {_rate(rs, 'world_coverage')} | {_rate(rs, 'rehearsed_ok')} | "
                     f"{_rate(rs, 'evolve_s')} | {_rate(rs, 'agent_s')} | {_rate(rs, 'cost_total_usd')} |")
    ok = sum(1 for r in rows if r.get("success"))
    lines += ["", f"{ok}/{len(rows)} succeeded."]
    (out / "summary.md").write_text("\n".join(lines) + "\n")


_GPU_MEM: dict[str, Any] = {"t": 0.0, "full": set()}


def _gpus_full() -> set[str]:
    """GPUs too full to start a job on (10-20): memory.used + 1.5 GB above RUA_RSI_GPU_MEM_CAP_MB (GPUs are shared with
    other projects). Checked at most every 20 s; off when the variable is unset."""
    cap = os.environ.get("RUA_RSI_GPU_MEM_CAP_MB")
    if not cap:
        return set()
    if time.time() - _GPU_MEM["t"] > 20:
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=20).stdout
            _GPU_MEM["full"] = {l.split(",")[0].strip() for l in out.strip().splitlines() if int(l.split(",")[1]) + 1500 > int(cap)}
        except Exception:  # noqa: BLE001
            _GPU_MEM["full"] = set()
        _GPU_MEM["t"] = time.time()
    return _GPU_MEM["full"]


def run_batch(spec_path: Path, gpus: list[str], out: Path | None = None, jobs_per_gpu: int = 1, poll_s: float = 5.0,
              resume: bool = False) -> list[dict[str, Any]]:
    spec = yaml.safe_load(Path(spec_path).read_text())
    name = spec.get("name", Path(spec_path).stem)
    limits: dict[str, int] = spec.get("limits", {}) or {}
    gaps: dict[str, float] = spec.get("start_gap_s", {}) or {}
    out = Path(out or Path("runs") / f"batch_{name}_{time.strftime('%m%d_%H%M%S')}").resolve()
    queue = expand_jobs(spec)
    out.mkdir(parents=True, exist_ok=True)
    order = {sc["name"]: i for i, j in enumerate(queue) for sc in j.get("chain_scenarios", [j])}
    capacity = {g: jobs_per_gpu for g in gpus}
    running: dict[str, tuple[subprocess.Popen, dict[str, Any], float, Any]] = {}
    rows: list[dict[str, Any]] = []
    last_start: dict[str, float] = defaultdict(float)
    prev: dict[str, dict[str, Any]] = {}
    if resume and (out / "summary.json").exists():
        prev = {r["name"]: r for r in json.loads((out / "summary.json").read_text())}
    for job in queue:
        if "chain_scenarios" in job:  # run_continual always skips its recorded prefix
            finished = _chain_rows(job, out, prev)
            job["_reported"] = len(finished)
            rows.extend(finished)
    (out / "spec.yaml").write_text(Path(spec_path).read_text())
    if resume:
        keep, retired = [], 0
        for job in queue:
            if "chain_scenarios" in job:  # chains resume themselves after their last finished scenario
                if not chain_done(job, out):
                    keep.append(job)
                continue
            jd = out / job["name"]
            if jd.exists() and not needs_rerun(jd):
                p = prev.get(job["name"], {})
                job["_gpu"] = p.get("gpu")
                rows.append(summarize(job, jd, p.get("returncode"), p.get("wall_s") or 0.0))
                continue
            if jd.exists():  # keep the failed attempt for the record, out of the way
                dest = out / "_retired" / f"{job['name']}_{time.strftime('%m%d_%H%M%S')}"
                dest.parent.mkdir(exist_ok=True)
                jd.rename(dest)
                retired += 1
            keep.append(job)
        print(f"[batch] resume: {len(rows)} finished jobs kept, {retired} retired, {len(keep)} to run", flush=True)
        queue = keep
    print(f"[batch] {len(queue)} jobs on GPUs {gpus} (x{jobs_per_gpu}, limits {limits}, gaps {gaps}) -> {out}", flush=True)
    while queue or running:
        load = defaultdict(int)
        per_backend = defaultdict(int)
        for _, j, _, _ in running.values():
            load[j["_gpu"]] += 1
            per_backend[j["backend"]] += 1
        for job in list(queue):
            free = [g for g in gpus if load[g] < capacity[g] and g not in _gpus_full()]
            if not free:
                break
            if per_backend[job["backend"]] >= limits.get(job["backend"], 10**6):
                continue
            pause = os.environ.get("RUA_RSI_PAUSE_FILE")
            if job["backend"] == "claude" and job.get("auth") != "bedrock" and pause and os.path.exists(pause):
                continue  # the subscription's five-hour window is nearly used up (guard_5h.py): start nothing new
            if time.time() - last_start[job["backend"]] < float(gaps.get(job["backend"], 0)):
                continue
            last_start[job["backend"]] = time.time()
            gpu = min(free, key=lambda g: load[g])
            queue.remove(job)
            job["_gpu"] = gpu
            load[gpu] += 1
            per_backend[job["backend"]] += 1
            is_chain = "chain_scenarios" in job
            job_dir = out / "_chains" / job["name"] if is_chain else out / job["name"]
            job_dir.mkdir(parents=True, exist_ok=True)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, MUJOCO_EGL_DEVICE_ID=gpu)
            log = open(job_dir / "stdout.log", "a" if is_chain else "w")
            argv = chain_argv(job, out) if is_chain else job_argv(job, job_dir)
            proc = subprocess.Popen(argv, env=env, stdout=log, stderr=subprocess.STDOUT)
            running[job["name"]] = (proc, job, time.time(), log)
            print(f"[batch] start {job['name']} on GPU {gpu}", flush=True)
        for jname, (proc, job, t0, log) in list(running.items()):
            if proc.poll() is not None:
                log.close()
                if "chain_scenarios" in job:
                    del running[jname]
                    completed = _chain_rows(job, out, {}, job["_reported"])
                    rows.extend(completed)
                    n = job["_reported"] + len(completed)
                    print(f"[batch] done  chain {jname}: {n}/{len(job['chain_scenarios'])} scenarios, rc={proc.returncode}", flush=True)
                    write_report(sorted(rows, key=lambda r: order.get(r["name"], 0)), out, name)
                    continue
                row = summarize(job, out / jname, proc.returncode, time.time() - t0)
                rows.append(row)
                del running[jname]
                print(f"[batch] done  {jname}: success={row.get('success')} target_ok={row.get('target_correct')} "
                      f"moved={row.get('moved')} status={row.get('status')}", flush=True)
                write_report(sorted(rows, key=lambda r: order.get(r["name"], 0)), out, name)
        time.sleep(poll_s)
    rows.sort(key=lambda r: order.get(r["name"], 0))
    write_report(rows, out, name)
    print((out / "summary.md").read_text(), flush=True)
    return rows


def rebuild_report(out: Path) -> list[dict[str, Any]]:
    """Recompute summary.json/summary.md for a finished batch directory."""
    out = Path(out)
    spec = yaml.safe_load((out / "spec.yaml").read_text())
    prev = {r["name"]: r for r in json.loads((out / "summary.json").read_text())} if (out / "summary.json").exists() else {}
    rows = []
    for job in expand_jobs(spec):
        if "chain_scenarios" in job:
            rows.extend(_chain_rows(job, out, prev))
            continue
        p = prev.get(job["name"], {})
        job["_gpu"] = p.get("gpu")
        rows.append(summarize(job, out / job["name"], p.get("returncode"), p.get("wall_s") or 0.0))
    write_report(rows, out, spec.get("name", out.name))
    return rows
