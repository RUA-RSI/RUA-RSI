"""Practise in the agent's own world.

    # compare the world with the real first frame (no policy):
    python -m rua_rsi.world.practice --world world.xml --compare
    # run a policy and a success check in the world:
    python -m rua_rsi.world.practice --world world.xml --policy policy.py --check success.py --video practice.mp4

Prints one JSON report. Everything here happens in the agent's world only.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np


def _load(path: Path, name: str) -> Any:
    sys.path.insert(0, str(path.parent.resolve()))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def _goal_bodies(goal_path: Path, sim: Any) -> tuple[str | None, str | None]:
    """Target and destination body names from goal.json ("body" fields, else the name if it is a body)."""
    try:
        g = json.loads(goal_path.read_text())
    except (OSError, json.JSONDecodeError):
        return None, None
    names = set(sim.body_names())

    def pick(d: Any) -> str | None:
        if not isinstance(d, dict):
            return None
        for k in ("body", "name"):
            v = d.get(k)
            if isinstance(v, str) and v in names:
                return v
        return None

    tg = g.get("targets") or []
    return (pick(tg[0]) if tg else None), pick(g.get("destination"))


def _body_radius(sim: Any, name: str) -> float:
    """Horizontal radius of a body (its geoms and its children's), from the geoms' bounding boxes; 0.04 if unknown."""
    try:
        m, d = sim.model, sim.data
        bid = m.body(name).id
        ids = {bid} | {i for i in range(m.nbody) if m.body_parentid[i] == bid and i != 0}
        c = d.xpos[bid][:2]
        r = 0.0
        for g in range(m.ngeom):
            if m.geom_bodyid[g] in ids and m.geom_contype[g] | m.geom_conaffinity[g]:
                half = float(np.max(np.abs(m.geom_aabb[g][3:5]))) if hasattr(m, "geom_aabb") else float(m.geom_rbound[g])
                r = max(r, float(np.linalg.norm(d.geom_xpos[g][:2] - c)) + min(half, float(m.geom_rbound[g])))
        return r if r > 0 else 0.04
    except Exception:  # noqa: BLE001
        return 0.04


def _robot_api() -> list[str]:
    from ..reality.client import RobotClient

    return sorted(n for n in dir(RobotClient) if not n.startswith("_") and n not in ("call", "close"))


def _fixture_joints(sim: Any) -> dict[str, Any]:
    """The world's hinge / slide joints that are not the robot's (doors, drawers, knobs), with how far open they are."""
    if not hasattr(sim, "model"):
        return {}
    from ..metrics import world_fixture_joints

    try:
        return world_fixture_joints(sim.model, sim.data)
    except Exception:  # noqa: BLE001
        return {}


def public_robot(sim: Any) -> Any:
    """What a policy receives in the world (10-19): only the methods of the real robot's API, under the real client's
    class name, so a policy cannot read or change the practice robot's internals (model, data, profile) and so cannot
    behave differently in the world than on the real robot."""
    def wrap(m: Any) -> Any:
        def call(*a: Any, **k: Any) -> Any:
            return m(*a, **k)
        call.__name__ = getattr(m, "__name__", "call")
        return call

    api = {n: wrap(getattr(sim, n)) for n in _robot_api() if hasattr(sim, n)}

    class RobotClient:
        __slots__ = ()

        def __getattr__(self, name: str) -> Any:
            if name in api:
                return api[name]
            raise AttributeError(f"'RobotClient' object has no attribute '{name}'")

        def __repr__(self) -> str:
            return "<RobotClient>"

    return RobotClient()


class StepRecorder:
    """Records, at every control step, the gripper and the goal bodies, for the milestone trace."""

    def __init__(self, sim: Any, target: str | None, dest: str | None) -> None:
        self.sim, self.target, self.dest, self.rows = sim, target, dest, []
        inner = sim._control_step

        def step() -> None:
            inner()
            tp = sim.body_pos(target) if target else None
            if hasattr(sim, "arm_states"):  # two arms: follow the gripper nearer the target
                arms = list(sim.arm_states().values())
                eef, closed, opening = min(arms, key=lambda s: float(np.linalg.norm(s[0] - tp)) if tp is not None else 0.0)
            else:
                st = sim.state()
                eef, closed, opening = np.asarray(st["eef_pos"]), st["gripper_command"] == "closed", st["gripper_opening_m"]
            self.rows.append((np.asarray(eef), closed, opening, tp, sim.body_pos(dest) if dest else None))
        sim._control_step = step


def milestones(rec: StepRecorder, success: bool | None, budget: int) -> dict[str, Any]:
    """The phases of a pick / place (or push / open) task, each checked from the world's state in order:
    reached -> grasped -> moved -> lifted -> over_destination -> released -> success. Returns each milestone with the
    first step it held (or None) and the first one that never held."""
    if rec.target is None:
        return {"available": False, "why": "goal.json has no target body of this world (add \"body\": \"<body name>\")"}
    if not rec.rows:
        return {"available": False, "why": "the policy made no control step"}
    eef = np.array([r[0] for r in rec.rows])
    closed = np.array([r[1] for r in rec.rows])
    opening = np.array([r[2] for r in rec.rows])
    tgt = np.array([r[3] for r in rec.rows])
    start = tgt[0]
    dist = np.linalg.norm(eef - tgt, axis=1)
    moved = np.linalg.norm(tgt[:, :2] - start[:2], axis=1)
    lift = tgt[:, 2] - start[2]
    near = min(max(_body_radius(rec.sim, rec.target) + 0.02, 0.06), 0.12)  # wide objects are held at the rim
    carried = closed & (opening > 0.004) & (lift > 0.02)                   # off the table while the gripper is closed
    holding = closed & (opening > 0.004) & ((dist < near) | carried)

    def first(mask: np.ndarray) -> int | None:
        idx = np.flatnonzero(mask)
        return int(idx[0]) + 1 if idx.size else None

    grasp_step = first(holding)
    if carried.any():  # the grasp began where the closed run that carried the object began
        k = int(np.flatnonzero(carried)[0])
        while k > 0 and closed[k - 1]:
            k -= 1
        grasp_step = min(grasp_step or k + 1, k + 1)
    reach_step = first(dist < near)
    if grasp_step is not None:
        reach_step = min(reach_step or grasp_step, grasp_step)
    m: dict[str, Any] = {
        "reached": {"step": reach_step, "closest_cm": round(float(dist.min()) * 100, 1), "near_cm": round(near * 100, 1)},
        "grasped": {"step": grasp_step},
        "moved": {"step": first(moved > 0.02), "max_cm": round(float(moved.max()) * 100, 1)},
        "lifted": {"step": first(lift > 0.03), "max_cm": round(float(lift.max()) * 100, 1)},
    }
    if rec.dest is not None:
        dst = np.array([r[4] for r in rec.rows])
        dxy = np.linalg.norm(tgt[:, :2] - dst[:, :2], axis=1)
        m["over_destination"] = {"step": first(dxy < 0.04), "closest_cm": round(float(dxy.min()) * 100, 1),
                                 "end_cm": round(float(dxy[-1]) * 100, 1)}
    end_open = not bool(closed[-1])
    m["released"] = {"step": len(rec.rows) if end_open else None}
    m["success"] = {"step": len(rec.rows) if success else None}
    order = [k for k in ("reached", "grasped", "moved", "lifted", "over_destination", "released", "success") if k in m]
    first_failed = next((k for k in order if m[k]["step"] is None), None)
    return {"available": True, "target": rec.target, "destination": rec.dest, "steps_used": len(rec.rows), "budget": budget,
            "first_failed": first_failed, **m}


# The real robot's base relative to the gripper's starting point, the same in every LIBERO scene (measured: 0.443-0.464 m
# behind along -x, 0.25-0.28 m below).
BASE_FROM_START = np.array([-0.452, 0.0, -0.262])


def reach_warnings(sim: Any, frames: Path) -> dict[str, Any]:
    """move_to goals near the edge of the real arm's reach. Calibrated on 11k real move_to calls of the
    benchmark v1 runs (max_steps >= 40): goals within 10 cm of the base's height (near the table) stop more than 3 cm short
    in 24-28% of calls when 0.65-0.75 m from the base horizontally, against about 10% closer in."""
    try:
        eef0 = np.asarray(json.loads((frames / "state_t0.json").read_text())["eef_pos"], dtype=float)
    except (OSError, KeyError, ValueError, TypeError):
        return {"available": False, "why": "frames/state_t0.json not found"}
    base = eef0 + BASE_FROM_START
    out, seen = [], set()
    for g in getattr(sim, "move_targets", []):
        g = np.asarray(g, dtype=float)
        rh, hz = float(np.linalg.norm(g[:2] - base[:2])), float(g[2] - base[2])
        if (rh > 0.65 and hz < 0.10) or rh > 0.80:
            key = tuple(np.round(g, 2))
            if key not in seen:
                seen.add(key)
                out.append({"goal": np.round(g, 3).tolist(), "from_base_horizontal_m": round(rh, 3),
                            "above_base_m": round(hz, 3)})
    note = ("" if not out else
            f"{len(out)} move_to goal(s) are far from the robot base near table height; on the real arm such moves often stop "
            "several cm short (your world's gripper has no arm and always arrives): grasp on the side nearer the base, "
            "keep the path high and descend last.")
    return {"available": True, "base_xyz": np.round(base, 3).tolist(), "far_goals": out[:12], "note": note}


def bounded_moves(sim: Any) -> dict[str, Any]:
    """move_to calls whose max_steps leaves a blocked move room to waste many steps. On the real arm a
    blocked move_to (contact, a fixture, the hand on a rim) keeps servoing until max_steps: in benchmark v1 such calls
    took 16% of all real steps with direct policies (median max_steps 40) and 30% with plain v1.1 policies (default 120)."""
    calls = getattr(sim, "move_calls", [])
    loose = []
    for c in calls:
        cap = max(15, int(round(2 * max(6, 4 + 64 * c["distance_m"]))))
        if c["max_steps"] > cap + 10:
            loose.append({**c, "suggested_max_steps": cap})
    note = ("" if not loose else
            f"{len(loose)} of {len(calls)} move_to calls allow far more steps than the move needs; if one is blocked on the real "
            "arm it uses all of them. Pass max_steps of about 2 x (6 + 64 x distance in m), at least 15.")
    return {"available": True, "n_move_to": len(calls), "loose": loose[:12],
            "steps_at_risk": int(sum(c["max_steps"] - c["suggested_max_steps"] for c in loose)), "note": note}


def transport_clearance(rec: "StepRecorder | None") -> dict[str, Any]:
    """How high the target was carried while it moved sideways."""
    if rec is None or rec.target is None or not rec.rows:
        return {"available": False}
    tgt = np.array([r[3] for r in rec.rows])
    closed = np.array([r[1] for r in rec.rows])
    lift = tgt[:, 2] - tgt[0, 2]
    v = np.r_[0.0, np.linalg.norm(np.diff(tgt[:, :2], axis=0), axis=1)]
    sideways = closed & (lift > 0.02) & (v > 0.002)          # carried and moving sideways
    if not sideways.any():
        return {"available": True, "carried_sideways": False}
    low = float(lift[sideways].min())
    travel_low = float(v[sideways & (lift < 0.08)].sum())
    note = ("" if travel_low < 0.03 else
            f"the object moved {100 * travel_low:.0f} cm sideways while less than 8 cm above where it started: on the real arm "
            "lift at least 10 cm above the table and anything near the path before moving sideways.")
    return {"available": True, "carried_sideways": True, "min_lift_while_moving_cm": round(100 * low, 1),
            "sideways_travel_below_8cm_cm": round(100 * travel_low, 1), "note": note}


def compare(sim: Any, frames: Path, out_dir: Path, tag: str = "t0") -> dict[str, Any]:
    from PIL import Image

    report: dict[str, Any] = {}
    obs = sim.observe()
    for cam, data in obs["cameras"].items():
        real_p = frames / f"{cam}_{tag}.png"
        if not real_p.exists():
            continue
        real = np.asarray(Image.open(real_p).convert("RGB"))
        mine = data["rgb"]
        if mine.shape != real.shape:
            mine = np.asarray(Image.fromarray(mine).resize(real.shape[1::-1]))
        diff = np.abs(real.astype(int) - mine.astype(int)).astype(np.uint8)
        Image.fromarray(np.concatenate([real, mine, diff], axis=1)).save(out_dir / f"compare_{cam}.png")
        entry: dict[str, Any] = {"image": str(out_dir / f"compare_{cam}.png"), "rgb_mean_abs_diff": float(diff.mean())}
        real_d_p = frames / f"{cam}_{tag}_depth.npy"
        if real_d_p.exists():
            # depth of what the physics uses (photo meshes from rua_rsi.world.appearance can look right even when the
            # collision primitives under them are off, so they are left out of this check)
            rd, md = np.load(real_d_p), sim._render(cam, collision=True)[1]
            if md.shape != rd.shape:  # nearest-neighbour resample to the real grid
                ys = (np.arange(rd.shape[0]) * md.shape[0] / rd.shape[0]).astype(int)
                xs = (np.arange(rd.shape[1]) * md.shape[1] / rd.shape[1]).astype(int)
                md = md[np.ix_(ys, xs)]
            ok = np.isfinite(rd) & np.isfinite(md) & (rd < 5) & (md < 5)
            err = np.abs(rd[ok] - md[ok])
            entry.update(depth_mae_m=float(err.mean()), depth_median_m=float(np.median(err)), depth_p90_m=float(np.percentile(err, 90)))
            dvis = np.clip(np.abs(rd - md) / 0.1, 0, 1)
            Image.fromarray((dvis * 255).astype(np.uint8)).save(out_dir / f"compare_{cam}_depth_err.png")
            entry["depth_error_image"] = str(out_dir / f"compare_{cam}_depth_err.png") + " (white = >=10 cm off)"
        report[cam] = entry
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m rua_rsi.world.practice")
    ap.add_argument("--world", default="world.xml")
    ap.add_argument("--policy")
    ap.add_argument("--check")
    ap.add_argument("--video")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--frames", default="frames")
    ap.add_argument("--max-steps", type=int, default=400)
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--perturb-seed", type=int, help="shift free objects by 1-2 cm before running (robustness)")
    ap.add_argument("--move-during", type=int, metavar="SEED",
                    help="the scene changes while the policy acts: when the gripper first comes within 12-20 cm of the "
                         "target (even seeds) or the destination (odd seeds), that object is moved by 3-6 cm")
    ap.add_argument("--strict", type=int, metavar="SEED",
                    help="less forgiving contacts, as on the real arm: objects' friction x0.5-0.7 and mass x1.3-1.6, "
                         "finger pads' friction x0.6 (a grasp that only barely holds drops)")
    ap.add_argument("--json-out", help="also write the report to this file")
    ap.add_argument("--goal", default="goal.json", help="goal.json with target / destination body names (milestone trace)")
    a = ap.parse_args(argv)

    from .sim_robot import SimRobot

    from .twin_robot import TwinSimRobot, is_twin_world

    report: dict[str, Any] = {"world": a.world}
    from ..robodojo.sim_arm import world_with_arms

    try:  # RoboDojo: the world with RoboDojo's own two arms in it (world_x5.xml), which the policy drives
        with_arms = world_with_arms(a.world, a.frames)
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "world_error", "error": f"adding the robot arms: {type(exc).__name__}: {exc}"}, indent=1))
        sys.exit(1)
    if str(with_arms) != str(Path(a.world).resolve()):
        a.world = str(with_arms)
        report["world_with_robot"] = Path(a.world).name
    img_hw, img_w = 256, None
    calib_p = Path(a.frames) / "agentview_t0_calib.json"
    if calib_p.exists():  # render the world at the real cameras' resolution
        cal = json.loads(calib_p.read_text())
        img_hw, img_w = int(cal.get("height", 256)), int(cal.get("width", cal.get("height", 256)))
    try:
        from ..robodojo.sim_arm import X5SimRobot, is_x5_world
        from .pandaomron import OmronSimRobot, wants_pandaomron

        if wants_pandaomron():  # RoboCasa: its PandaOmron, driven by robosuite as RoboCasa drives it
            sim = OmronSimRobot(a.world, img_hw=img_hw, img_w=img_w, max_steps=a.max_steps, render=not a.no_render)
            report["robot"] = "PandaOmron (the real robot's model and controller)"
            contacts = sim.robot_contacts()
            if contacts:
                report["robot_touches_world_at_start"] = contacts[:8]
        elif is_x5_world(a.world):  # RoboDojo: its two ARX X5 arms, driven as RoboDojo drives them
            sim = X5SimRobot(a.world, img_hw=img_hw, img_w=img_w, max_steps=a.max_steps, render=not a.no_render)
            report["robot"] = "two ARX X5 arms (RoboDojo's model, drives and planner)"
        elif is_twin_world(a.world):  # two-arm scene
            sim = TwinSimRobot(a.world, img_hw=img_hw, img_w=img_w, max_steps=a.max_steps, render=not a.no_render)
            report["robot"] = "two arms"
        else:
            sim = SimRobot(a.world, img_hw=img_hw, max_steps=a.max_steps, render=not a.no_render)
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"status": "world_error", "error": f"{type(exc).__name__}: {exc}"}, indent=1))
        sys.exit(1)
    if a.compare:
        try:
            report["compare"] = compare(sim, Path(a.frames), Path(a.world).parent)
        except Exception as exc:  # noqa: BLE001
            report["compare_error"] = f"{type(exc).__name__}: {exc}"
    if a.perturb_seed is not None:
        report["perturbation"] = sim.perturb(a.perturb_seed)
    if getattr(a, "strict", None) is not None:
        if hasattr(sim, "strict"):
            report["strict"] = sim.strict(a.strict)
        else:
            report["strict"] = {"error": "not available for this world"}
    objects = sim.object_bodies()
    report["objects_start"] = {n: np.round(sim.body_pos(n), 4).tolist() for n in objects}
    fixtures_start = _fixture_joints(sim)
    if fixtures_start:   # doors, drawers, knobs: how far open (RoboCasa's measure: 0 closed .. 1 fully open)
        report["fixtures_start"] = {n: j["open_fraction"] for n, j in fixtures_start.items()}
    rec = None
    if a.policy:
        tb, db = _goal_bodies(Path(a.goal), sim)
        if a.move_during is not None:
            rng = np.random.default_rng(1000 + a.move_during)
            body = (tb if a.move_during % 2 == 0 else db) or tb or db
            if body:
                ang, r = rng.uniform(0, 2 * np.pi), rng.uniform(0.03, 0.06)
                try:
                    sim.set_move_during(body, [r * np.cos(ang), r * np.sin(ang)], float(rng.uniform(0.12, 0.20)))
                    report["move_during"] = {"body": body, "shift_xy": [round(r * np.cos(ang), 4), round(r * np.sin(ang), 4)]}
                except ValueError as exc:  # a fixed body (e.g. a cabinet) cannot be moved
                    report["move_during"] = {"error": str(exc)}
            else:
                report["move_during"] = {"error": "goal.json names no target or destination body"}
        rec = StepRecorder(sim, tb, db)
        try:
            pol = _load(Path(a.policy), "practice_policy")
            pol.run(public_robot(sim))
            report["status"] = "finished"
        except Exception as exc:  # noqa: BLE001
            report["status"] = "policy_error"
            report["error"] = f"{type(exc).__name__}: {exc}"
            report["trace"] = traceback.format_exc(limit=4)
        report["steps_used"] = sim.steps
        report["objects_end"] = {n: np.round(sim.body_pos(n), 4).tolist() for n in objects}
        report["eef_end"] = np.round(sim.state()["eef_pos"], 4).tolist()
        if fixtures_start:
            report["fixtures_end"] = {n: j["open_fraction"] for n, j in _fixture_joints(sim).items()}
        if isinstance(report.get("move_during"), dict) and "body" in report["move_during"]:
            report["move_during"]["moved_at_step"] = (sim._move_during or {}).get("step")  # None: never came close
    if a.check:
        try:
            report["success"] = bool(_load(Path(a.check), "practice_check").check(sim))
        except Exception as exc:  # noqa: BLE001
            report["check_error"] = f"{type(exc).__name__}: {exc}"
    if rec is not None:
        report["milestones"] = milestones(rec, report.get("success"), a.max_steps)
        if hasattr(sim, "arm_states"):
            calls = getattr(sim, "move_calls", [])
            unplanned = [c for c in calls if not c.get("planned", True)]
            report["reach"] = {"n_move": len(calls), "not_planned": unplanned[:12],
                               "note": "" if not unplanned else (f"{len(unplanned)} of {len(calls)} moves found no path "
                                       "(planned: False, the arm did not move); the real arms behave the same.")}
        else:
            report["reach_warnings"] = reach_warnings(sim, Path(a.frames))
            report["transport_clearance"] = transport_clearance(rec)
        if not hasattr(sim, "arm_states"):
            report["bounded_moves"] = bounded_moves(sim)
    if a.video:
        report["video"] = sim.save_video(a.video)
    from ..toollog import log_tool

    cmp = (report.get("compare") or {}).get("agentview") or {}
    log_tool("world.practice" if a.policy else "world.compare", world=a.world, status=report.get("status"),
             success=report.get("success"), depth_mae_m=cmp.get("depth_mae_m"), perturb=a.perturb_seed)
    text = json.dumps(report, indent=1, default=str)
    if hasattr(sim, "arm_states") and getattr(sim, "_renderer", None) is not None:
        try:  # free the GL context now (at interpreter exit EGL is already gone and prints a long traceback)
            sim._renderer.close()
        except Exception:  # noqa: BLE001
            pass
        sim._renderer = None
    if a.json_out:
        Path(a.json_out).write_text(text)
    print(text)


if __name__ == "__main__":
    main()
