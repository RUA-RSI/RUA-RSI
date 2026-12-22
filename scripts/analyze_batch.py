"""Summary of a finished batch: success by method, suite and task, the agents' worlds, time and cost, and where runs fail.

    python scripts/analyze_batch.py runs/heldout_max100c_opus   # writes analysis.md and analysis.json there

The method and the model come from each run's own result.json. Success is the benchmark's: the goal held at some step within
the step budget. "Held at the end" also asks for the goal to hold when the run ends.

Failure kinds (every run gets exactly one):
  success        the goal held at some step
  service_error  the model service stopped before the agent did anything (`rua-rsi batch --resume` reruns it)
  no_action      the robot never moved: no usable policy (Direct), or no step on the scene (the live methods)
  wrong_target   the agent's goal.json names another object
  wrong_object   the robot moved another object, and not the target
  execution      the right object (or nothing) moved, and the goal was not reached
"""

from __future__ import annotations

import json
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from rua_rsi.batch import last_known, latest_result, moved_objects, scenario_name, world_timeline
from rua_rsi.metrics import goal_objects

METHODS = {"direct": "Direct", "online": "Online", "rsi": "RUA-RSI", "meta_rsi": "RUA-RSI-Meta",
           "rsi_cont3": "RUA-RSI-Continuous", "meta_real": "Meta Harness, live stage only"}
KINDS = ["success", "wrong_target", "wrong_object", "execution", "no_action", "service_error"]


def short_model(name: str | None) -> str:
    """us.anthropic.claude-opus-5-5 -> claude-opus-5-5"""
    return re.sub(r"^((us|eu|apac|global)\.)?(anthropic|openai)\.", "", str(name or "?"))


def kind(r: dict[str, Any]) -> str:
    if r.get("success"):
        return "success"
    if r.get("service_error"):
        return "service_error"
    if (r.get("steps_used") or 0) <= int((r.get("task") or {}).get("n_frames") or 3):  # only the wait between the first frames
        return "no_action"
    if (r.get("goal_eval") or {}).get("target_correct") is False:
        return "wrong_target"
    truth = goal_objects(r.get("goal_info") or {}, r.get("ground_truth_t0") or {})
    moved = set(moved_objects(r)) - set(truth["destinations"])
    return "wrong_object" if moved and not moved & set(truth["targets"]) else "execution"


def load(out: Path) -> list[dict[str, Any]]:
    rows = []
    for d in sorted(p for p in out.iterdir() if p.is_dir() and not p.name.startswith("_")):
        r = latest_result(d)
        if r is None:
            continue
        t, agent = r.get("task") or {}, r.get("agent") or {}
        scene = scenario_name({"benchmark": t.get("benchmark"), "suite": t.get("suite"), "task": t.get("task_id"),
                               "init": t.get("init_index") or 0, "seed": t.get("seed") or 0})
        ge, we, tm, tl = r.get("goal_eval") or {}, r.get("world_eval") or {}, r.get("timings") or {}, world_timeline(r)
        costs = [c for c in ((r.get(k) or {}).get("cost_usd") for k in ("agent_result_evolve", "agent_result")) if c is not None]
        rows.append(dict(
            job=d.name, arm=d.name[len(scene) + 1:] if d.name.startswith(scene + "_") else "",
            method=METHODS.get(agent.get("mode"), str(agent.get("mode"))), model=short_model(agent.get("model")),
            benchmark=t.get("benchmark"), suite=t.get("suite"), task=t.get("task_id"), init=t.get("init_index"),
            instruction=(r.get("info") or {}).get("instruction"),
            success=bool(r.get("success")), success_at_end=r.get("success_at_end"), kind=kind(r), steps=r.get("steps_used"),
            target_correct=ge.get("target_correct"), destination_correct=ge.get("destination_correct"),
            world_built=bool(we.get("world_file")), world_coverage=we.get("coverage"), world_target_modeled=we.get("true_target_modeled"),
            world_goal_correct=we.get("world_goal_correct"),
            world_xy_err_mm=None if we.get("mean_xy_err_m") is None else 1000 * we["mean_xy_err_m"],
            first_world_s=tl.get("first_world_init_s"), n_compare=tl.get("n_compare"), n_practice=tl.get("n_practice"),
            rehearsed_ok=last_known(tl.get("practice_success")),
            stage1_s=tm.get("evolve_s"), live_s=tm.get("agent_s"), total_s=tm.get("total_s"),
            cost_usd=round(sum(costs), 4) if costs else None,
        ))
    return rows


def frac(vals: list) -> str:
    v = [x for x in vals if x is not None]
    return f"{sum(bool(x) for x in v)}/{len(v)}" if v else "-"


def mean(vals: list, nd: int = 1, scale: float = 1.0) -> str:
    v = [float(x) for x in vals if x is not None]
    return f"{st.mean(v) * scale:.{nd}f}" if v else "-"


def table(head: list[str], body: list[list[Any]]) -> list[str]:
    fmt = lambda v: "-" if v is None else "Y" if v is True else "n" if v is False else f"{v:.3g}" if isinstance(v, float) else str(v)  # noqa: E731
    return ["| " + " | ".join(head) + " |", "|" + " --- |" * len(head)] + ["| " + " | ".join(map(fmt, r)) + " |" for r in body] + [""]


def report(name: str, rows: list[dict[str, Any]]) -> list[str]:
    groups: dict[tuple, list] = defaultdict(list)
    for r in rows:
        groups[(r["method"], r["model"], r["arm"])].append(r)
    order = list(METHODS.values())
    keys = sorted(groups, key=lambda k: (k[1], order.index(k[0]) if k[0] in order else len(order), k[2]))
    col = lambda g, k: [r[k] for r in g]  # noqa: E731
    dup = Counter(k[:2] for k in keys)   # name the arm only where the method and the model do not tell two arms apart
    label = {k: k[0] + (f", {k[1]}" if len({x[1] for x in keys}) > 1 else "") + (f" ({k[2]})" if dup[k[:2]] > 1 else "") for k in keys}

    out = [f"# {name}: {len(rows)} runs", "", "## Success", ""]
    out += table(["method", "model", "arm", "runs", "success", "held at the end", "target ok", "destination ok", "stage 1 min",
                  "live min", "total min", "total $"],
                 [[*k, len(g), frac(col(g, "success")), frac(col(g, "success_at_end")), frac(col(g, "target_correct")),
                   frac(col(g, "destination_correct")), mean(col(g, "stage1_s"), 1, 1 / 60), mean(col(g, "live_s"), 1, 1 / 60),
                   mean(col(g, "total_s"), 1, 1 / 60), mean(col(g, "cost_usd"), 2)] for k, g in ((k, groups[k]) for k in keys)])
    out += ["## Where runs end", ""] + table(["method", *(x.replace("_", " ") for x in KINDS)],
                                             [[label[k], *(col(groups[k], "kind").count(x) for x in KINDS)] for k in keys])
    built = {k: [r for r in groups[k] if r["world_built"]] for k in keys}
    if any(built.values()):
        out += ["## The agents' worlds", ""]
        out += table(["method", "worlds", "objects matched", "xy error mm", "target modelled", "goal right in the world", "first world s",
                      "comparisons", "dry runs", "last dry run ok"],
                     [[label[k], f"{len(g)}/{len(groups[k])}", mean(col(g, "world_coverage"), 2), mean(col(g, "world_xy_err_mm")),
                       frac(col(g, "world_target_modeled")), frac(col(g, "world_goal_correct")), mean(col(g, "first_world_s"), 0),
                       mean(col(g, "n_compare")), mean(col(g, "n_practice")), frac(col(g, "rehearsed_ok"))]
                      for k, g in built.items() if g])
        cell = lambda g, a, b: sum(1 for r in g if r["rehearsed_ok"] is a and r["success"] is b)  # noqa: E731
        out += ["## The last dry run against the real scene", ""]
        out += table(["method", "dry run ok, scene ok", "dry run ok, scene failed", "dry run failed, scene ok", "both failed"],
                     [[label[k], *(cell(g, a, b) for a in (True, False) for b in (True, False))] for k, g in built.items() if g])
    for title, field in (("suite", lambda r: (r["benchmark"], r["suite"])), ("task", lambda r: (r["benchmark"], r["suite"], r["task"]))):
        items = list(dict.fromkeys(field(r) for r in rows))
        if len(items) < 2:
            continue
        text = {field(r): r["instruction"] for r in rows}
        name_of = lambda i: " ".join(map(str, i)) + (f": {text[i]}" if title == "task" else "")  # noqa: E731
        out += [f"## Success by {title}", ""]
        out += table([title, *(label[k] for k in keys)],
                     [[name_of(i), *(frac([r["success"] for r in groups[k] if field(r) == i]) for k in keys)] for i in items])
    cols = ["job", "success", "success_at_end", "kind", "target_correct", "world_goal_correct", "world_coverage", "rehearsed_ok",
            "steps", "stage1_s", "live_s", "total_s", "cost_usd"]
    out += ["## Every run", ""] + table([c.replace("_", " ") for c in cols], [[r[c] for c in cols] for r in rows])
    return out


def main() -> None:
    out = Path(sys.argv[1])
    rows = load(out)
    if not rows:
        sys.exit(f"no finished runs in {out}")
    lines = report(out.name, rows)
    (out / "analysis.md").write_text("\n".join(lines))
    (out / "analysis.json").write_text(json.dumps(rows, indent=1, default=str))
    print("\n".join(lines[: lines.index("## Every run")]))


if __name__ == "__main__":
    main()
