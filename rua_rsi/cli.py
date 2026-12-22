"""Command line.

    rua-rsi check-backends --backend all --auth subscription
    rua-rsi run --benchmark libero_max --suite libero_10 --task 0 --backend claude --auth bedrock --mode rsi
    rua-rsi batch --spec configs/smoke/libero_bedrock.yaml --gpus 0-3 --out runs/smoke

Modes: direct (a program written once), online (a live agent), rsi (RUA-RSI), meta_rsi (RUA-RSI-Meta), rsi_cont3
(RUA-RSI-Continuous, one task of a chain), meta_real (a live agent with a frozen general harness).
The world tools are also available one stage at a time (see rua_rsi/stages.py): observe, build-world, eval-world,
practice, execute, pipeline.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .loop import REPO_ROOT, AgentSpec, TaskSpec, check_backends, exec_policy, run_task

BENCHMARKS = ["libero", "libero_pro", "libero_plus", "libero_max", "robocasa", "sim", "se3", "se3_station", "franka_station"]
MODES = ["direct", "online", "rsi", "meta_rsi", "meta_real", "rsi_cont3"]
CASE_HELP = "libero_max: the case_id the scene must be (scene sets pass it; --task is then checked against it)"


def task_id(text: str) -> int | str:
    """A LIBERO task index, or a task name (RoboCasa)."""
    return int(text) if str(text).lstrip("-").isdigit() else str(text)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="rua-rsi")
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("check-backends", help="one tiny call per backend to prove the CLI + credentials work")
    c.add_argument("--backend", default="all", choices=["all", "claude", "codex"])
    c.add_argument("--auth", default="subscription", choices=["subscription", "api_key", "bedrock"])
    c.add_argument("--model")

    r = sub.add_parser("run", help="run one task")
    r.add_argument("--suite", default="libero_object")
    r.add_argument("--task", type=task_id, default=0)
    r.add_argument("--init", type=int, default=0)
    r.add_argument("--seed", type=int, default=0)
    r.add_argument("--max-steps", type=int)
    r.add_argument("--img-hw", type=int, default=512, help="camera resolution (square)")
    r.add_argument("--case-id", help=CASE_HELP)
    r.add_argument("--backend", default="codex", choices=["claude", "codex", "local"])
    r.add_argument("--auth", default="subscription", choices=["subscription", "api_key", "bedrock", "none"])
    r.add_argument("--model", help="default: gpt-6-astra (codex; openai.gpt-6-astra on Bedrock), claude-opus-5-5 (claude); for local, the served model id")
    r.add_argument("--endpoint", help="local backend: OpenAI-compatible URL of the model server, e.g. http://localhost:8001/v1")
    r.add_argument("--effort", help="reasoning effort (default: the model's own default)")
    r.add_argument("--no-sandbox", action="store_true", help="run the agent without bubblewrap isolation")
    r.add_argument("--n-perturb", type=int, default=4, help="shifted copies of the agent's world to test a plan in")
    r.add_argument("--practice-gate", type=int, default=0,
                   help="rsi: when stage 1 ends, run its dry run (test_plan.py, its success.py) and resume it while the plan "
                        "fails in its world (0 = off, k = at most k times)")
    r.add_argument("--mode", default="direct", choices=MODES)
    r.add_argument("--benchmark", default="libero", choices=BENCHMARKS)
    r.add_argument("--timeout-min", type=float, default=25.0)
    r.add_argument("--real-min", type=float, help="rsi: minutes for the live stage on the real scene (default: --timeout-min)")
    r.add_argument("--runs-root", default="runs")
    r.add_argument("--library", help="library to copy into the workspace (meta_rsi: <harness>/library of a Meta Harness, "
                                     "default meta/frozen/libero_opus_v9/library)")

    e = sub.add_parser("exec-policy", help="run an existing policy.py on a fresh scene (no agent)")
    e.add_argument("--policy", required=True)
    e.add_argument("--suite", default="libero_object")
    e.add_argument("--task", type=int, default=0)
    e.add_argument("--init", type=int, default=0)
    e.add_argument("--seed", type=int, default=0)
    e.add_argument("--out", required=True)
    e.add_argument("--img-hw", type=int, default=512)

    def agent_args(x: argparse.ArgumentParser) -> None:
        x.add_argument("--backend", default="codex", choices=["claude", "codex", "local"])
        x.add_argument("--auth", default="subscription", choices=["subscription", "api_key", "bedrock", "none"])
        x.add_argument("--model")
        x.add_argument("--endpoint")
        x.add_argument("--effort")
        x.add_argument("--timeout-min", type=float, default=30.0)
        x.add_argument("--no-sandbox", action="store_true")
        x.add_argument("--n-perturb", type=int, default=4)
        x.add_argument("--practice-gate", type=int, default=0)
        x.add_argument("--library", help="library dir to copy into the workspace (default: none)")

    def task_args(x: argparse.ArgumentParser) -> None:
        x.add_argument("--benchmark", default="libero", choices=BENCHMARKS)
        x.add_argument("--suite", default="libero_object")
        x.add_argument("--task", type=task_id, default=0)
        x.add_argument("--init", type=int, default=0)
        x.add_argument("--seed", type=int, default=0)
        x.add_argument("--max-steps", type=int)
        x.add_argument("--img-hw", type=int, default=512)
        x.add_argument("--case-id", help=CASE_HELP)

    so = sub.add_parser("observe", help="stage 0: record the first frames of a scene (+ private ground truth)")
    task_args(so)
    so.add_argument("--out", required=True)
    sb = sub.add_parser("build-world", help="stage 1: an agent builds world.xml + goal.json from a scene's frames")
    sb.add_argument("--scene", required=True)
    sb.add_argument("--out", required=True)
    agent_args(sb)
    se = sub.add_parser("eval-world", help="score a world folder against a scene's ground truth")
    se.add_argument("--scene", required=True)
    se.add_argument("--world", required=True, help="folder with world.xml (e.g. a build-world output)")
    sp = sub.add_parser("practice", help="stage 2: an agent writes policy.py and practises it in a given world")
    sp.add_argument("--scene", required=True)
    sp.add_argument("--world", required=True)
    sp.add_argument("--out", required=True)
    agent_args(sp)
    sx = sub.add_parser("execute", help="stage 3: run a policy once on the real scene")
    sx.add_argument("--scene", required=True)
    sx.add_argument("--policy", required=True, help="folder with policy.py (e.g. a practice output)")
    sx.add_argument("--out", required=True)
    sx.add_argument("--max-steps", type=int, help="override the step budget (e.g. to test whether more steps help)")
    spl = sub.add_parser("pipeline", help="observe -> build-world -> practice -> execute")
    task_args(spl)
    agent_args(spl)
    spl.add_argument("--out", required=True)
    spl.add_argument("--practice-backend", help="use a different agent for practice (default: same as build)")
    spl.add_argument("--practice-model")
    spl.add_argument("--practice-endpoint")

    sub.add_parser("sandbox-check", help="show what an agent can see inside the sandbox")
    ch = sub.add_parser("chain", help="RUA-RSI-Continuous: run scenarios in order, passing the general layer on")
    ch.add_argument("--spec-json", required=True, help="JSON with chain, backend, auth, model, effort, timeout_min, scenarios")
    ch.add_argument("--out", required=True)

    b = sub.add_parser("batch", help="run a spec of jobs in parallel, one benchmark env per GPU")
    b.add_argument("--spec", required=True)
    b.add_argument("--gpus", default="0", help="e.g. 0-7 or 0,2,5")
    b.add_argument("--jobs-per-gpu", type=int, default=1)
    b.add_argument("--resume", action="store_true", help="with --out of an earlier batch: keep finished jobs, rerun the rest")
    b.add_argument("--out", help="batch output dir (default runs/batch_<name>_<time>)")

    br = sub.add_parser("batch-report", help="recompute summary.md for a finished batch dir")
    br.add_argument("--dir", required=True)

    a = ap.parse_args(argv)

    def agent_of(x: argparse.Namespace, mode: str, backend: str | None = None, model: str | None = None, endpoint: str | None = None) -> AgentSpec:
        b = backend or x.backend
        e = endpoint or getattr(x, "endpoint", None)
        return AgentSpec(b, "none" if b == "local" else x.auth, model or x.model, mode, x.timeout_min, getattr(x, "effort", None),
                         sandbox=not x.no_sandbox, n_perturb=x.n_perturb, practice_gate=getattr(x, "practice_gate", 0),
                         extra={"endpoint": e} if e else {})

    def task_of(x: argparse.Namespace) -> TaskSpec:
        return TaskSpec(x.suite, x.task, x.init, x.seed, img_hw=x.img_hw, max_steps=x.max_steps, benchmark=x.benchmark, case_id=x.case_id)

    if a.cmd in ("observe", "build-world", "eval-world", "practice", "execute", "pipeline"):
        from . import stages

        if a.cmd == "observe":
            print(stages.observe(task_of(a), Path(a.out)))
        elif a.cmd == "build-world":
            res = stages.build_world(Path(a.scene), agent_of(a, "build_world"), Path(a.out), Path(a.library) if a.library else None)
            print(json.dumps({k: res.get(k) for k in ("world_eval", "goal_eval", "timings")}, indent=1, default=str))
        elif a.cmd == "eval-world":
            print(json.dumps(stages.evaluate_world(Path(a.scene), Path(a.world)), indent=1, default=str))
        elif a.cmd == "practice":
            res = stages.practice(Path(a.scene), Path(a.world), agent_of(a, "practice"), Path(a.out), Path(a.library) if a.library else None)
            print(json.dumps({k: res.get(k) for k in ("practice_eval", "timings")}, indent=1, default=str))
        elif a.cmd == "execute":
            res = stages.execute(Path(a.scene), Path(a.policy), Path(a.out), max_steps=a.max_steps)
            print(json.dumps({k: res.get(k) for k in ("status", "success", "success_at_end", "steps_used")}, indent=1, default=str))
        else:
            build = agent_of(a, "build_world")
            prac = agent_of(a, "practice", a.practice_backend, a.practice_model, a.practice_endpoint) if a.practice_backend or a.practice_model else agent_of(a, "practice")
            res = stages.pipeline(task_of(a), {"build": build, "practice": prac}, Path(a.out), Path(a.library) if a.library else None)
            print(json.dumps(res, indent=1, default=str))
        return
    if a.cmd == "sandbox-check":
        from .sandbox import check

        print(check())
        return
    if a.cmd == "batch-report":
        from .batch import rebuild_report

        rebuild_report(Path(a.dir))
        print((Path(a.dir) / "summary.md").read_text())
        return
    if a.cmd == "chain":
        from .continual import run_continual

        cs = json.loads(Path(a.spec_json).read_text())
        if cs.get("mode", "rsi_cont3") != "rsi_cont3":
            raise SystemExit("chain runs RUA-RSI-Continuous (mode rsi_cont3)")
        agent = AgentSpec(cs["backend"], "none" if cs["backend"] == "local" else cs.get("auth", "subscription"), cs.get("model"),
                          "rsi_cont3", float(cs.get("timeout_min", 40)), cs.get("effort"), sandbox=True,
                          real_min=float(cs["real_min"]) if cs.get("real_min") else None,
                          extra={"endpoint": cs["endpoint"]} if cs.get("endpoint") else {})
        start = cs.get("start")
        start_p = (Path(start) if Path(start).is_absolute() else REPO_ROOT / start) if start else None
        print(json.dumps(run_continual(cs["scenarios"], agent, Path(a.out), cs["chain"], start_p), indent=1, default=str))
        return
    if a.cmd == "batch":
        from .batch import parse_gpus, run_batch

        run_batch(Path(a.spec), parse_gpus(a.gpus), Path(a.out) if a.out else None, a.jobs_per_gpu, resume=a.resume)
        return
    if a.cmd == "exec-policy":
        res = exec_policy(TaskSpec(a.suite, a.task, a.init, a.seed, img_hw=a.img_hw), Path(a.policy), Path(a.out))
        print(json.dumps({k: res.get(k) for k in ("status", "success", "steps_used", "video", "policy_result")}, indent=1, default=str))
        return
    if a.cmd == "check-backends":
        names = ["claude", "codex"] if a.backend == "all" else [a.backend]
        print(json.dumps(check_backends(names, a.auth, a.model), indent=1))
        return
    res = run_task(
        TaskSpec(a.suite, a.task, a.init, a.seed, img_hw=a.img_hw, max_steps=a.max_steps, benchmark=a.benchmark, case_id=a.case_id),
        AgentSpec(a.backend, "none" if a.backend == "local" else a.auth, a.model, a.mode, a.timeout_min, a.effort,
                  sandbox=not a.no_sandbox, n_perturb=a.n_perturb, practice_gate=getattr(a, "practice_gate", 0), real_min=getattr(a, "real_min", None),
                       extra={"endpoint": a.endpoint} if a.endpoint else {}),
        Path(a.runs_root),
        Path(a.library) if a.library else None,
    )
    summary = {k: res.get(k) for k in ("status", "success", "steps_used", "run_dir", "timings", "goal_eval", "world_eval", "practice_eval", "timeline")}
    ar = res.get("agent_result") or {}
    summary["agent"] = {k: ar.get(k) for k in ("ok", "wall_s", "cost_usd", "usage", "error")}
    summary["audit_hits"] = len(res.get("audit_hits") or [])
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
