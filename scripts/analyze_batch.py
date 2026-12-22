"""Paper-style summary of a finished batch: per model x mode, per task, and a failure breakdown.

    python scripts/analyze_batch.py runs/batch_matrix_object_1014_0414   # writes analysis.md / analysis.json

Success follows LIBERO's protocol: the goal predicate held at some step within the step budget
(from replay.json when the run was replayed, see scripts/replay_batch.py). "strict" also requires
it to still hold when the policy is done.

Failure kinds (every run gets exactly one):
  success         the goal predicate held at some step
  wrong_target    the agent's goal.json points at another object (or there is no goal.json)
  wrong_object    goal.json is right, but the robot moved a different object
  execution       right target, right object (or nothing) moved, but it did not end in the basket
  no_policy       the agent ended without a policy (or the policy crashed before acting)
"""

from __future__ import annotations

import json
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

from rua_rsi.batch import latest_result, moved_objects
from rua_rsi.metrics import goal_objects

TASKS = {}  # task id -> short instruction, filled from results


def scores(r: dict) -> tuple[bool | None, bool, str]:
    """(LIBERO success, strict success, where the numbers come from)."""
    rp = Path(r.get("run_dir") or ".") / "replay.json"
    rep = json.loads(rp.read_text()) if rp.exists() else None
    if rep and rep.get("replay_matches"):
        return bool(rep.get("success_any_step")), bool(rep.get("success_at_end")), "replay"
    if "success_at_end" in r:
        return bool(r.get("success")), bool(r.get("success_at_end")), "run"
    end = bool(r.get("success"))
    return (end or None) if rep is None else end, end, "end_only" if rep is None else "replay_mismatch"


def kind(r: dict, success: bool | None) -> str:
    if success:
        return "success"
    if r.get("status") != "finished":
        return "no_policy"
    ge = r.get("goal_eval") or {}
    if ge.get("target_correct") is not True:
        return "wrong_target"
    truth = goal_objects(r.get("goal_info") or {}, r.get("ground_truth_t0") or {})["targets"]
    moved = [m for m in moved_objects(r) if not m.startswith("basket")]
    if moved and not set(moved) & set(truth):
        return "wrong_object"
    return "execution"


def load(out: Path) -> list[dict]:
    rows = []
    for d in sorted(p for p in out.iterdir() if p.is_dir() and not p.name.startswith("_")):
        r = latest_result(d)
        if r is None:
            continue
        name = d.name
        model = "Opus 5.5" if name.startswith("opus") else "GPT-6 Astra"
        mode = "world" if "_world_" in name else "direct"
        t = r.get("task") or {}
        ge, we, pe, tl, tm = (r.get(k) or {} for k in ("goal_eval", "world_eval", "practice_eval", "timeline", "timings"))
        TASKS[t.get("task_id")] = (r.get("info") or {}).get("instruction")
        succ, strict, src = scores(r)
        rows.append(dict(
            job=name, model=model, mode=mode, task=t.get("task_id"), init=t.get("init_index"),
            success=succ, success_strict=strict, score_source=src, kind=kind(r, succ),
            target_correct=ge.get("target_correct"), destination_correct=ge.get("destination_correct"),
            world_coverage=we.get("coverage"), world_xy_err_mm=None if we.get("mean_xy_err_m") is None else 1000 * we["mean_xy_err_m"],
            world_target_modeled=we.get("true_target_modeled"), world_goal_correct=we.get("world_goal_correct"),
            depth_mae_cm=None if pe.get("depth_mae_m") is None else 100 * pe["depth_mae_m"],
            depth_median_cm=None if pe.get("depth_median_m") is None else 100 * pe["depth_median_m"],
            in_world_nominal=pe.get("in_world_nominal"), in_world_rate=pe.get("in_world_rate"),
            agent_s=tm.get("agent_s"), wait_s=tm.get("agent_backoff_s") or 0.0, total_s=tm.get("total_s"),
            first_world_s=tl.get("first_world_init_s"), n_compare=tl.get("n_compare"), n_practice=tl.get("n_practice"),
            practice_failed_once=(any(x is False for x in tl.get("practice_success") or []) if tl.get("n_practice") else None),
            output_tokens=((r.get("agent_result") or {}).get("usage") or {}).get("output_tokens"),
        ))
    return rows


def frac(vals: list) -> str:
    v = [x for x in vals if x is not None]
    return f"{sum(bool(x) for x in v)}/{len(v)}" if v else "-"


def mean(vals: list, nd: int = 1) -> str:
    v = [float(x) for x in vals if x is not None]
    return f"{st.mean(v):.{nd}f}" if v else "-"


def med(vals: list, nd: int = 0) -> str:
    v = [float(x) for x in vals if x is not None]
    return f"{st.median(v):.{nd}f}" if v else "-"


def main() -> None:
    out = Path(sys.argv[1])
    rows = load(out)
    groups: dict[tuple, list] = defaultdict(list)
    for r in rows:
        groups[(r["model"], r["mode"])].append(r)
    keys = sorted(groups, key=lambda k: (k[0] != "Opus 5.5", k[1] != "direct"))
    src = defaultdict(int)
    for r in rows:
        src[r["score_source"]] += 1
    L = [f"# {out.name}: {len(rows)} runs", "", "Scored by: " + ", ".join(f"{k} {v}" for k, v in sorted(src.items())), ""]
    L += ["## Main table", "",
          "| model | mode | runs | success (LIBERO) | success (strict) | target ok | dest ok | mean agent s | median agent s | mean total s |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for k in keys:
        g = groups[k]
        L.append(f"| {k[0]} | {k[1]} | {len(g)} | {frac([r['success'] for r in g])} | {frac([r['success_strict'] for r in g])} | "
                 f"{frac([r['target_correct'] for r in g])} | "
                 f"{frac([r['destination_correct'] for r in g])} | {mean([r['agent_s'] for r in g])} | {med([r['agent_s'] for r in g])} | "
                 f"{mean([r['total_s'] for r in g])} |")
    L += ["", "## World quality (world mode only)", "",
          "| model | world built | objects matched (coverage) | xy error mm | target modelled | target in world = true target | "
          "depth MAE cm | depth median cm | in-world success (as built) | in-world rate (as built + 4 shifted) | 1st world s | #compare | #practice | "
          "a practice run failed |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for k in keys:
        if k[1] != "world":
            continue
        g = groups[k]
        built = [r for r in g if r["world_coverage"] is not None]
        L.append(f"| {k[0]} | {len(built)}/{len(g)} | {mean([r['world_coverage'] for r in built], 2)} | {mean([r['world_xy_err_mm'] for r in built])} | "
                 f"{frac([r['world_target_modeled'] for r in built])} | {frac([r['world_goal_correct'] for r in built])} | "
                 f"{mean([r['depth_mae_cm'] for r in built])} | {mean([r['depth_median_cm'] for r in built])} | "
                 f"{frac([r['in_world_nominal'] for r in built])} | {mean([r['in_world_rate'] for r in built], 2)} | "
                 f"{mean([r['first_world_s'] for r in built])} | {mean([r['n_compare'] for r in built])} | {mean([r['n_practice'] for r in built])} | "
                 f"{frac([r['practice_failed_once'] for r in built])} |")
    L += ["", "## Where runs fail", "", "| model | mode | success | wrong target | wrong object | execution | no policy |",
          "| --- | --- | --- | --- | --- | --- | --- |"]
    for k in keys:
        g = groups[k]
        c = defaultdict(int)
        for r in g:
            c[r["kind"]] += 1
        L.append(f"| {k[0]} | {k[1]} | {c['success']} | {c['wrong_target']} | {c['wrong_object']} | {c['execution']} | {c['no_policy']} |")
    L += ["", "## In its own world vs reality (world mode)", "",
          "| model | in-world ok & real ok | in-world ok & real fail | in-world fail & real ok | in-world fail & real fail |",
          "| --- | --- | --- | --- | --- |"]
    for k in keys:
        if k[1] != "world":
            continue
        g = [r for r in groups[k] if r["in_world_nominal"] is not None]
        cell = lambda a, b: sum(1 for r in g if bool(r["in_world_nominal"]) == a and bool(r["success"]) == b)  # noqa: E731
        L.append(f"| {k[0]} | {cell(True, True)} | {cell(True, False)} | {cell(False, True)} | {cell(False, False)} |")
    L += ["", "## Success per task (out of 3 layouts)", "",
          "| task | " + " | ".join(f"{m} {mode}" for m, mode in keys) + " |", "| --- |" + " --- |" * len(keys)]
    for t in sorted(TASKS):
        cells = []
        for k in keys:
            g = [r for r in groups[k] if r["task"] == t]
            cells.append(f"{sum(bool(r['success']) for r in g)}/{len(g)}")
        L.append(f"| {t}: {TASKS[t]} | " + " | ".join(cells) + " |")
    L += ["", "## Every run", "",
          "| job | success | strict | kind | target ok | world target ok | coverage | in-world rate | agent s | wait s | total s | scored by |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    f = lambda v: "-" if v is None else ("Y" if v is True else "n" if v is False else (f"{v:.3g}" if isinstance(v, float) else str(v)))  # noqa: E731
    for r in rows:
        L.append(f"| {r['job']} | {f(r['success'])} | {f(r['success_strict'])} | {r['kind']} | {f(r['target_correct'])} | "
                 f"{f(r['world_goal_correct'])} | {f(r['world_coverage'])} | {f(r['in_world_rate'])} | {f(r['agent_s'])} | "
                 f"{f(r['wait_s'])} | {f(r['total_s'])} | {r['score_source']} |")
    (out / "analysis.md").write_text("\n".join(L) + "\n")
    (out / "analysis.json").write_text(json.dumps(rows, indent=1))
    print("\n".join(L[: L.index("## Every run")]))


if __name__ == "__main__":
    main()
