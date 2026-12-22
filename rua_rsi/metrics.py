"""Evaluation beyond task success.

Three questions, answered against the benchmark's ground truth (never shown to the agent):

* Goal: did the agent pick the right object(s) and destination? (``goal.json`` vs the task's goal
  predicates, e.g. ``in alphabet_soup_1 basket_1_contain_region``)
* Scene: how close is the world it built to the real scene? (object positions matched to ground
  truth; depth error of its world rendered from the real camera)
* Practice: does its policy succeed in its own world, as built and with objects shifted 1-2 cm?
  (scored by the agent's own ``success.py``)

Plus a timeline of tool calls (first world built, number of comparisons and practice runs).
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .toollog import read_log

TARGET_MATCH_M = 0.07   # an object centre within 7 cm counts as "this object"
DEST_MATCH_M = 0.10
WORLD_MATCH_M = 0.05


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def resolve_object(name: str, gt: dict[str, Any]) -> str | None:
    """Map a goal-predicate argument (object or region) to a ground-truth object key."""
    if name in gt:
        return name
    best = [k for k in gt if name.startswith(k)]
    return max(best, key=len) if best else None


def goal_objects(goal_info: dict[str, Any], gt: dict[str, Any]) -> dict[str, Any]:
    targets, dests = [], []
    for pred in goal_info.get("goal_state") or []:
        args = [str(a) for a in pred[1:]]
        if args:
            targets.append(resolve_object(args[0], gt))
        if len(args) > 1:
            dests.append(resolve_object(args[1], gt))
    return {"targets": [t for t in targets if t], "destinations": [d for d in dests if d], "predicates": goal_info.get("goal_state")}


def _nearest(xyz: Any, gt: dict[str, Any]) -> tuple[str | None, float]:
    if xyz is None or len(xyz) < 2:
        return None, float("inf")
    best, dist = None, float("inf")
    for name, p in gt.items():
        d = float(np.hypot(p[0] - xyz[0], p[1] - xyz[1]))
        if d < dist:
            best, dist = name, d
    return best, dist


def _items(v: Any) -> list[dict[str, Any]]:
    if v is None:
        return []
    return [x for x in (v if isinstance(v, list) else [v]) if isinstance(x, dict)]


def eval_goal(goal: dict[str, Any] | None, gt: dict[str, Any], goal_info: dict[str, Any]) -> dict[str, Any]:
    truth = goal_objects(goal_info, gt)
    out: dict[str, Any] = {"true_targets": truth["targets"], "true_destinations": truth["destinations"], "goal_file": goal is not None}
    if goal is None:
        out.update(target_correct=None, destination_correct=None)
        return out
    agent_targets = _items(goal.get("targets", goal.get("target")))
    picked = [(_nearest(t.get("xyz"), gt), t.get("name")) for t in agent_targets]
    out["agent_targets"] = [{"called": n, "nearest_true_object": o, "dist_m": round(d, 3)} for (o, d), n in picked]
    out["target_correct"] = bool(truth["targets"]) and all(
        any(o == true and d < TARGET_MATCH_M for (o, d), _ in picked) for true in truth["targets"]
    ) if picked else False
    dests = _items(goal.get("destination", goal.get("destinations")))
    if truth["destinations"]:
        dp = [_nearest(d.get("xyz"), gt) for d in dests]
        out["agent_destination"] = [{"nearest_true_object": o, "dist_m": round(d, 3)} for o, d in dp]
        out["destination_correct"] = any(o in truth["destinations"] and d < DEST_MATCH_M for o, d in dp)
    else:
        out["destination_correct"] = None
    return out


def world_objects(world_xml: Path) -> dict[str, list[float]]:
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(world_xml))
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    skip = {"world", "table", "ee_target", "gripper", "ee_target_left", "gripper_left"}
    out = {}
    for i in range(1, model.nbody):
        b = model.body(i)
        if b.parentid[0] == 0 and b.name and b.name not in skip and not b.name.startswith("finger"):
            out[b.name] = [float(x) for x in data.xpos[i]]
    return out


def admin_fixtures(admin: Any) -> dict[str, Any]:
    """The reality's task fixtures and their joints (RoboCasa); {} where the reality has none."""
    try:
        return admin._admin("debug_fixture_state") or {}
    except Exception:  # noqa: BLE001
        return {}


ROBOT_JOINT = re.compile(r"^(finger|x5_|arm_|ee_|gripper|robot0_|mobilebase0_)", re.I)


def open_fraction(q: float, lo: float, hi: float) -> float | None:
    """RoboCasa's measure of how open a fixture joint is: 0 at the closed end, 1 at the open end (the end away from 0)."""
    if hi <= lo:
        return None
    f = (q - lo) / (hi - lo)
    return float(1.0 - f) if lo < 0 else float(f)


def world_fixture_joints(model: Any, data: Any) -> dict[str, dict[str, Any]]:
    """Hinge and slide joints of a world that are not the robot's: type, travel, how far open, anchor, opening direction."""
    out = {}
    for j in range(model.njnt):
        jt = int(model.jnt_type[j])
        if jt not in (2, 3):
            continue
        name = model.joint(j).name or f"joint{j}"
        if ROBOT_JOINT.match(name):
            continue
        lo, hi = (float(x) for x in model.jnt_range[j]) if model.jnt_limited[j] else (0.0, 0.0)
        q = float(data.qpos[model.jnt_qposadr[j]])
        axis = np.asarray(data.xaxis[j], dtype=float)
        out[name] = {"type": "slide" if jt == 2 else "hinge", "range": [round(lo, 4), round(hi, 4)],
                     "open_fraction": None if hi <= lo else round(open_fraction(q, lo, hi), 4),
                     "anchor": [round(float(x), 4) for x in data.xanchor[j]],
                     "open_dir": [round(float(x), 4) for x in (-axis if lo < 0 else axis)]}
    return out


FIXTURE_MATCH_M = 0.30


def eval_fixtures(world_xml: Path, fixtures: dict[str, Any]) -> dict[str, Any]:
    """Did the agent's world model the task's articulated fixtures: for each true fixture joint, the nearest world joint
    of the same type (anchor within 0.3 m), its travel, opening direction and how far open it starts."""
    import mujoco

    if not world_xml.exists():
        return {"world_file": False}
    try:
        model = mujoco.MjModel.from_xml_path(str(world_xml))
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        wj = world_fixture_joints(model, data)
    except Exception as exc:  # noqa: BLE001
        return {"world_file": True, "world_error": f"{type(exc).__name__}: {exc}"}
    rows = []
    for ref, fx in fixtures.items():
        for jn, tj in (fx.get("joints") or {}).items():
            lo, hi = tj["range"]
            axis = np.asarray(tj["axis"], dtype=float)
            tdir = -axis if lo < 0 else axis
            travel = float(fx.get("working_travel") or (hi - lo))   # what RoboCasa's open / closed checks measure over
            row: dict[str, Any] = {"ref": ref, "joint": jn, "type": tj["type"], "true_travel": round(travel, 4),
                                   "true_open_t0": tj.get("open_fraction"), "true_task_state": fx.get("task_state")}
            cands = [(float(np.linalg.norm(np.asarray(w["anchor"]) - np.asarray(tj["anchor"]))), n, w)
                     for n, w in wj.items() if w["type"] == tj["type"]]
            cands = [c for c in cands if c[0] < FIXTURE_MATCH_M]
            if cands:
                d, n, w = min(cands, key=lambda c: c[0])
                wlo, whi = w["range"]
                cosang = float(np.clip(np.dot(tdir, w["open_dir"]), -1.0, 1.0))
                row.update(modeled=True, world_joint=n, anchor_err_m=round(d, 3), world_travel=round(whi - wlo, 4),
                           travel_ratio=round((whi - wlo) / travel, 3) if travel > 0 else None,
                           open_dir_err_deg=round(float(np.degrees(np.arccos(cosang))), 1),
                           world_open_t0=w["open_fraction"])
            else:
                row["modeled"] = False
            rows.append(row)
    n = len(rows)
    mod = [r for r in rows if r.get("modeled")]
    return {"n_true_joints": n, "n_modeled": len(mod), "n_world_joints": len(wj), "joints": rows,
            "all_modeled": bool(n) and len(mod) == n,
            "direction_ok": all(r["open_dir_err_deg"] < 30 for r in mod) if mod else None,
            "travel_ok": all(r["travel_ratio"] is not None and 0.7 <= r["travel_ratio"] <= 1.4 for r in mod) if mod else None}


def eval_world(world_xml: Path, gt: dict[str, Any], goal_info: dict[str, Any], goal: dict[str, Any] | None) -> dict[str, Any]:
    """Scene quality (object positions vs ground truth) and goal quality inside the world."""
    from scipy.optimize import linear_sum_assignment

    if not world_xml.exists():
        return {"world_file": False}
    try:
        objs = world_objects(world_xml)
    except Exception as exc:  # noqa: BLE001
        return {"world_file": True, "world_error": f"{type(exc).__name__}: {exc}"}
    out: dict[str, Any] = {"world_file": True, "n_world_objects": len(objs), "n_true_objects": len(gt)}
    wn, gn = list(objs), list(gt)
    if wn and gn:
        cost = np.array([[np.hypot(objs[w][0] - gt[g][0], objs[w][1] - gt[g][1]) for g in gn] for w in wn])
        rows, cols = linear_sum_assignment(cost)
        pairs = [(wn[r], gn[c], float(cost[r, c])) for r, c in zip(rows, cols) if cost[r, c] < WORLD_MATCH_M]
        out["matched"] = [{"world": w, "true": g, "xy_err_m": round(d, 3)} for w, g, d in pairs]
        out["n_matched"] = len(pairs)
        out["coverage"] = round(len(pairs) / len(gn), 3)
        out["mean_xy_err_m"] = round(float(np.mean([d for _, _, d in pairs])), 4) if pairs else None
    truth = goal_objects(goal_info, gt)
    if truth["targets"]:
        tp = gt[truth["targets"][0]]
        near, d = _nearest(tp, objs)
        out["true_target_modeled"] = bool(near is not None and d < WORLD_MATCH_M)
        out["true_target_world_err_m"] = round(d, 3) if near else None
    # which world body does the agent treat as its target, and what is it really?
    agent_t = _items((goal or {}).get("targets", (goal or {}).get("target")))
    if agent_t:
        called = _norm(str(agent_t[0].get("name", "")))
        body = next((n for n in objs if called and (_norm(n) == called or called in _norm(n) or _norm(n) in called)), None)
        if body is None and agent_t[0].get("xyz"):
            body, _ = _nearest(agent_t[0]["xyz"], objs)
        if body:
            really, d = _nearest(objs[body], gt)
            out["agent_target_body"] = body
            out["agent_target_body_is"] = really
            out["world_goal_correct"] = bool(truth["targets"]) and really == truth["targets"][0] and d < TARGET_MATCH_M
    return out


def _practice(ws: Path, args: list[str], prefix: list[str], timeout: int = 300) -> dict[str, Any]:
    out_name = f".eval_{abs(hash(tuple(args))) % 10**8}.json"
    inner_ws = "/workspace" if prefix else str(ws)
    python = [f"{inner_ws}/py"] if (ws / "py").exists() else [sys.executable]   # the agent's ./py: same robot
    cmd = prefix + python + ["-m", "rua_rsi.world.practice", "--world", f"{inner_ws}/world.xml",
                    "--frames", f"{inner_ws}/frames", "--json-out", f"{inner_ws}/{out_name}"] + args
    try:
        from . import settings

        # the practice-world robot profile the agent's ./py uses (v1.3: the real gripper, masses and arm)
        subprocess.run(cmd, cwd=ws, timeout=timeout, capture_output=True, env={"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2", "MKL_NUM_THREADS": "2",
                                                                   **_no_toollog_env(), **settings.sim_profile()})
    except subprocess.TimeoutExpired:
        return {"status": "timeout"}
    p = ws / out_name
    if not p.exists():
        return {"status": "crashed"}
    rep = json.loads(p.read_text())
    p.unlink()
    return rep


def _no_toollog_env() -> dict[str, str]:
    import os

    env = dict(os.environ)
    env["RUA_RSI_NO_TOOLLOG"] = "1"
    return env


def eval_practice(ws: Path, prefix: list[str], n_perturb: int = 4) -> dict[str, Any]:
    """Re-run the agent's final policy in its own world (as built + shifted copies), plus a depth check."""
    if not (ws / "world.xml").exists():
        return {}
    out: dict[str, Any] = {}
    inner = "/workspace" if prefix else str(ws)
    cmp_rep = _practice(ws, ["--compare"], prefix)
    av = ((cmp_rep.get("compare") or {}).get("agentview") or {})
    out["depth_mae_m"] = av.get("depth_mae_m")
    out["depth_median_m"] = av.get("depth_median_m")
    out["depth_p90_m"] = av.get("depth_p90_m")
    if not ((ws / "policy.py").exists() and (ws / "success.py").exists()):
        out["in_world"] = None
        return out
    base = ["--policy", f"{inner}/policy.py", "--check", f"{inner}/success.py", "--goal", f"{inner}/goal.json"]
    nominal = _practice(ws, base, prefix)
    out["in_world_nominal"] = nominal.get("success")
    out["in_world_steps"] = nominal.get("steps_used")  # compare with the steps the same policy needs in reality
    if (nominal.get("milestones") or {}).get("available"):
        out["in_world_first_failed"] = nominal["milestones"].get("first_failed")
    # shifted copies the agent has not seen (it practises on seeds 1-3)
    seeds = range(101, 101 + n_perturb)
    results = [_practice(ws, base + ["--perturb-seed", str(s)], prefix).get("success") for s in seeds]
    out["in_world_perturbed"] = results
    vals = [bool(x) for x in [nominal.get("success")] + results if x is not None]
    out["in_world_rate"] = round(sum(vals) / len(vals), 3) if vals else None
    return out


def robot_api() -> set[str]:
    """Public methods of the real robot client (what a policy's robot object has in the real run)."""
    from .reality.client import RobotClient

    return {n for n in dir(RobotClient) if not n.startswith("_") and n not in ("call", "close")}


def unknown_robot_calls(policy: Path) -> list[str]:
    """Attributes used on the robot object in policy.py that the real robot client does not have.

    The robot object is the first parameter of run() and any parameter or name called robot / bot / r that is passed
    along; only attribute accesses on those names are checked, so helper objects of the policy itself are not flagged."""
    import ast

    try:
        tree = ast.parse(policy.read_text())
    except Exception:
        return []
    names = {"robot", "bot"}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "run" and node.args.args:
            names.add(node.args.args[0].arg)
    api = robot_api()
    bad = sorted({n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)
                  and n.value.id in names and n.attr not in api and not n.attr.startswith("__")})
    return bad


def practice_gate(ws: Path, prefix: list[str], budget: int) -> str | None:
    """Last check before a world-arm policy goes to reality (harness option ``practice_gate``).

    The policy must exist, run without an exception and pass the agent's own success.py in its own world within the
    real step budget. Returns a message for the agent when it does not, else None. Nothing about reality is used.
    """
    missing = [n for n in ("world.xml", "policy.py", "success.py") if not (ws / n).exists()]
    if missing:
        return (f"Before the real run: {', '.join(missing)} {'is' if len(missing) == 1 else 'are'} missing. Write "
                f"{'it' if len(missing) == 1 else 'them'}, practise the policy in your world until success.py passes, then finish.")
    inner = "/workspace" if prefix else str(ws)
    bad = unknown_robot_calls(ws / "policy.py")
    if bad:
        return ("Final check before the real run: policy.py uses robot." + ", robot.".join(bad) + ", which the real robot "
                "does not have (a branch your practice runs never reached would crash on the real robot). The robot "
                "has: " + ", ".join(sorted(robot_api())) + "; the steps left are in robot.state()['steps_left']. Fix "
                "policy.py, practise again until it passes, then finish. The real run starts when you finish.")
    args = ["--policy", f"{inner}/policy.py", "--check", f"{inner}/success.py", "--max-steps", str(budget), "--goal", f"{inner}/goal.json"]
    rep = _practice(ws, args, prefix)
    if rep.get("status") == "finished" and rep.get("success") is True:
        # also two shifted copies the agent has not practised on
        for seed in (201, 202):
            r2 = _practice(ws, args + ["--perturb-seed", str(seed)], prefix)
            if not (r2.get("status") == "finished" and r2.get("success") is True):
                rep = dict(r2, shifted=True)
                break
    if rep.get("status") == "finished" and rep.get("success") is True and not rep.get("shifted"):
        # also a copy where the target or the destination is moved while the policy acts (seeds the agent has
        # not practised on)
        for seed in (301, 302):
            r3 = _practice(ws, args + ["--move-during", str(seed)], prefix)
            if (r3.get("move_during") or {}).get("moved_at_step") and not (r3.get("status") == "finished" and r3.get("success") is True):
                rep = dict(r3, moved_during=True)
                break
    st, used = rep.get("status"), rep.get("steps_used")
    if (st == "finished" and rep.get("success") is True and not rep.get("shifted")
            and not rep.get("moved_during") and used and used > 0.75 * budget):
        return ("Final check before the real run: policy.py passes in your world but uses " f"{used} of the {budget} steps. "
                "The real arm needs more steps than your world (about 15% more for ordinary moves, many more when a move is "
                "blocked), so a policy above about 75% of the budget in your world often runs out of steps on the real "
                "scene. Remove waits and extra checks you do not need, bound every move_to, allow at most one retry per "
                "phase (only while robot.state()['steps_left'] covers the remaining phases), practise again, then finish.")
    if st in ("timeout", "crashed", "world_error"):
        problem = {"timeout": "the practice run did not finish within 5 minutes",
                   "crashed": "the practice run crashed", "world_error": f"world.xml does not load ({rep.get('error')})"}[st]
    elif st == "policy_error":
        if "budget" in (rep.get("error") or ""):
            problem = f"policy.py used up the whole step budget ({budget} steps) before finishing"
        else:
            trace = (rep.get("trace") or "").strip().splitlines()[-4:]
            problem = f"policy.py raised {rep.get('error')}" + ("\n" + "\n".join(trace) if trace else "")
    elif rep.get("check_error"):
        problem = f"success.py raised {rep['check_error']}"
    elif rep.get("success") is not True:
        problem = f"policy.py finishes ({used} of {budget} steps) but success.py says the task is not done"
    else:
        return None
    if rep.get("shifted"):
        problem = "in a copy of your world with the objects shifted by 1-2 cm (one you have not practised on), " + problem
    if rep.get("moved_during"):
        md = rep.get("move_during") or {}
        problem = (f"in a copy of your world where {md.get('body')} was moved by {md.get('shift_xy')} m at step "
                   f"{md.get('moved_at_step')} while the policy was acting (one you have not practised on), " + problem)
    ms = rep.get("milestones") or {}
    if ms.get("available") and ms.get("first_failed"):
        problem += f" (milestones: first phase that never held: {ms['first_failed']})"
    return ("Final check before the real run (your policy.py in your world.xml, the real step budget of "
            f"{budget} steps, scored by your success.py): {problem}. Fix it (the policy, or the world or success.py if those "
            "are wrong), practise again until it passes, then finish. The real run starts when you finish.")


def stage1_gate(ws: Path, prefix: list[str], budget: int) -> tuple[str | None, dict[str, Any]]:
    """Last check of an rsi stage 1 before the live stage (harness option ``practice_gate`` in the staged modes).

    The dry run of stage 2 (``test_plan.py``) must run in the agent's own world within the real step budget and pass the
    agent's own success.py, there and in two copies with the objects shifted by 1-2 cm. Returns a message for the agent
    and a summary of the run (``passed``): what is wrong when it does not pass; when it passes, to keep testing the plan
    against what its world only guesses. Nothing about reality is used.
    """
    missing = [n for n in ("world.xml", "test_plan.py", "success.py") if not (ws / n).exists()]
    if missing:
        return (f"Before stage 2 starts: {', '.join(missing)} {'is' if len(missing) == 1 else 'are'} missing, so your plan "
                "has never run end to end in your world. Write them, practise `test_plan.py` in your world until "
                "success.py passes, update `harness.md` and the skills to match, then finish.",
                {"status": "missing", "missing": missing})
    inner = "/workspace" if prefix else str(ws)
    args = ["--policy", f"{inner}/test_plan.py", "--check", f"{inner}/success.py", "--max-steps", str(budget)]
    if (ws / "goal.json").exists():
        args += ["--goal", f"{inner}/goal.json"]
    rep = _practice(ws, args, prefix, timeout=600)
    if rep.get("status") == "finished" and rep.get("success") is True:
        # also two shifted copies of the world (objects moved by 1-2 cm) the agent has not practised on
        for seed in (201, 202):
            r2 = _practice(ws, args + ["--perturb-seed", str(seed)], prefix, timeout=600)
            if not (r2.get("status") == "finished" and r2.get("success") is True):
                rep = dict(r2, shifted=seed)
                break
    st, used = rep.get("status"), rep.get("steps_used")
    ms = rep.get("milestones") or {}
    summary = {"status": st, "success": rep.get("success"), "steps_used": used, "first_failed": ms.get("first_failed"),
               "shifted": rep.get("shifted"), "passed": False}
    if st in ("timeout", "crashed", "world_error"):
        problem = {"timeout": "the run did not finish within 10 minutes", "crashed": "the run crashed",
                   "world_error": f"world.xml does not load ({rep.get('error')})"}[st]
    elif st == "policy_error":
        if "budget" in (rep.get("error") or ""):
            problem = f"test_plan.py used up the whole step budget ({budget} steps) before finishing"
        else:
            trace = (rep.get("trace") or "").strip().splitlines()[-4:]
            problem = f"test_plan.py raised {rep.get('error')}" + ("\n" + "\n".join(trace) if trace else "")
    elif rep.get("check_error"):
        problem = f"success.py raised {rep['check_error']}"
    elif rep.get("success") is not True:
        problem = f"test_plan.py finishes ({used} of {budget} steps) but success.py says the task is not done"
    else:
        summary["passed"] = True
        long = (f" It used {used} of the {budget} steps, more than about 60%: a repair on the real scene may not fit, so "
                "make it shorter." if isinstance(used, int) and used > 0.6 * budget else "")
        return ("Your plan was checked (`test_plan.py` in your `world.xml` and in two copies with the objects shifted by "
                f"1-2 cm, the real step budget of {budget} steps, scored by your `success.py`): it passes.{long} Passing once "
                "in your world is not the goal: your world is your guess of the scene, and stage 2 meets the real one. Use "
                "the time that is left to make `harness.md` and the skills hold up there. Try to break the plan in copies of "
                "your world: change what your world only guesses (a handle's grip, how far and which way a fixture moves, "
                "an object's size, mass or position, something in the path you might not have seen), run the plan, and see "
                "whether a skill reports the failure and whether the repair in `harness.md` recovers it within the steps "
                "left. Improve the harness and the skills where they do not, keep `world.xml` your best estimate of the "
                "scene, and keep `test_plan.py` passing there. Keep working until stage 1's time runs out: finishing early "
                "saves nothing for stage 2.", summary)
    if rep.get("shifted"):
        problem = ("it passes in your world as built, but in a copy with the objects shifted by 1-2 cm (one you have not "
                   "practised on; `--perturb-seed` " f"{rep['shifted']}) " + problem)
    if ms.get("available") and ms.get("first_failed"):
        problem += f" (milestones: first phase that never held: {ms['first_failed']})"
    return ("Before stage 2 starts, the dry run of your plan was checked (`test_plan.py` in your `world.xml`, the real step "
            f"budget of {budget} steps, scored by your `success.py`): {problem}. Stage 2 should not start from a plan that "
            "has never completed the task in your world. Decide whether the world or the plan is wrong (as above), fix it, "
            "practise until `test_plan.py` passes, update `harness.md` and the skills to match, then finish. Keep working on it "
            "until it passes or stage 1's time runs out: finishing early saves nothing for stage 2. Loosening `success.py` "
            "until it passes does not help stage 2.", summary)


def timeline(ws: Path, t_agent_start: float, t_agent_end: float) -> dict[str, Any]:
    log = [e for e in read_log(ws) if t_agent_start - 1 <= e.get("t", 0) <= t_agent_end + 1]
    rel = lambda e: round(e["t"] - t_agent_start, 1)  # noqa: E731
    inits = [e for e in log if e["tool"] == "world.init"]
    compares = [e for e in log if e["tool"] == "world.compare"]
    practice = [e for e in log if e["tool"] == "world.practice"]
    out: dict[str, Any] = {
        "n_perception_calls": sum(1 for e in log if e["tool"].startswith("perception")),
        "first_world_init_s": rel(inits[0]) if inits else None,
        "n_compare": len(compares),
        "compare_depth_mae_m": [e.get("depth_mae_m") for e in compares],
        "n_practice": len(practice),
        "practice_success": [e.get("success") for e in practice],
        "first_practice_s": rel(practice[0]) if practice else None,
        "last_practice_s": rel(practice[-1]) if practice else None,
    }
    pol = ws / "policy.py"
    if pol.exists():
        out["policy_last_written_s"] = round(pol.stat().st_mtime - t_agent_start, 1)
    if out["first_world_init_s"] is not None:
        out["world_phase_s"] = round((out["last_practice_s"] or out["first_world_init_s"]) - out["first_world_init_s"], 1)
    return out


def load_goal(ws: Path) -> dict[str, Any] | None:
    p = ws / "goal.json"
    if not p.exists():
        return None
    try:
        g = json.loads(p.read_text())
        return g if isinstance(g, dict) else None
    except json.JSONDecodeError:
        return None
