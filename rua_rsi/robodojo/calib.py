"""Calibrate the practice world's arms against RoboDojo: one fixed program of robot calls, run in RoboDojo and in a
MuJoCo world built from the same episode's ground truth, recording every control step on both sides.

    # RoboDojo (Windows): an episode of a calibration run whose go.json says {"mode": "calib"} runs ``run_real``
    #   (deploy.py copies nothing of this to an agent: it is ours)
    # WSL: build the twin world from the episode, replay, compare
    python -m rua_rsi.robodojo.calib sim --ep $RUA_RSI_RD_WIN/runs/<run>/<task>_L<k> --out <dir>
    python -m rua_rsi.robodojo.calib compare --ep ... --out <dir>

``program`` uses only the robot API (``RoboDojoRobot``), the same class on both sides, so the two runs send the same
calls; where a call's arguments depend on the scene (where an object is) they come from the episode's ground truth at
t0, the same numbers on both sides.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

# ------------------------------------------------------------------------------------------------- the program


def program(robot: Any, objs: dict[str, dict[str, Any]], mark: Callable[[str], None]) -> None:
    """Arm moves, gripper on air, a grasp-lift-carry-place of the object nearest the right arm, a push with the left arm."""
    rigid = {k: v for k, v in objs.items() if v.get("type") == "rigid"}

    def top(o: dict[str, Any]) -> float:
        return float(max(p[2] for p in o["bbox_world"]))

    def center(o: dict[str, Any]) -> np.ndarray:
        return np.asarray(o["bbox_world"], dtype=float).mean(axis=0)

    mark("first_move")
    robot.move_both([-0.15, -0.15, 0.88], [0.15, -0.15, 0.88], max_steps=80)
    mark("moves")
    robot.move_to([0.22, -0.05, 0.92], yaw=0.6, max_steps=60, arm="right")
    robot.move_to([-0.25, -0.22, 0.84], yaw=-0.4, max_steps=60, arm="left")
    robot.move_delta([0.0, 0.06, -0.03], arm="right", max_steps=40)
    robot.move_to([0.12, -0.20, 0.90], yaw=0.0, max_steps=60, arm="right")
    mark("gripper_air")
    robot.close_gripper(arm="both")
    robot.wait(4)
    robot.open_gripper(arm="both")
    robot.wait(4)
    # grasp: the rigid object whose centre is nearest the right arm's base, gripped at its centre height
    if rigid:
        name = min(rigid, key=lambda k: float(np.linalg.norm(center(rigid[k])[:2] - np.array([0.3, -0.45]))))
        c, h = center(rigid[name]), top(rigid[name])
        mark(f"grasp:{name}")
        robot.move_to([c[0], c[1], h + 0.08], yaw=0.0, max_steps=80, arm="right")
        robot.move_to([c[0], c[1], max(c[2], h - 0.03)], max_steps=40, arm="right")
        robot.close_gripper(arm="right", steps=10)
        robot.wait(5)
        mark("lift")
        robot.move_delta([0.0, 0.0, 0.12], arm="right", max_steps=40)
        robot.wait(10)
        mark("carry")
        robot.move_delta([-0.08, 0.06, 0.0], arm="right", max_steps=40)
        robot.wait(5)
        mark("place")
        robot.move_delta([0.0, 0.0, -0.115], arm="right", max_steps=40)
        robot.open_gripper(arm="right")
        robot.wait(5)
        robot.move_delta([0.0, 0.0, 0.10], arm="right", max_steps=30)
        # push: another rigid object, the nearest to the left arm's base, pushed 6 cm along +y from behind
        rest = {k: v for k, v in rigid.items() if k != name}
        if rest:
            other = min(rest, key=lambda k: float(np.linalg.norm(center(rest[k])[:2] - np.array([-0.3, -0.45]))))
            c2 = center(rest[other])
            ext = np.ptp(np.asarray(rest[other]["bbox_world"])[:, 1])
            z = float(min(p[2] for p in rest[other]["bbox_world"])) + 0.012
            mark(f"push:{other}")
            robot.close_gripper(arm="left")
            robot.move_to([c2[0], c2[1] - ext / 2 - 0.04, z + 0.08], yaw=0.0, max_steps=80, arm="left")
            robot.move_to([c2[0], c2[1] - ext / 2 - 0.04, z], max_steps=40, arm="left")
            robot.move_delta([0.0, 0.10, 0.0], arm="left", max_steps=40)
            robot.wait(5)
            robot.move_delta([0.0, 0.0, 0.10], arm="left", max_steps=30)
    mark("home")
    robot.go_home(arm="both")
    robot.wait(5)
    mark("end")


# ------------------------------------------------------------------------------------------------- recording
class Recorder:
    """Wraps the robot's control step: after every step, the joints, the fingers (where they are), the reported gripper
    values, the flanges, and every object's pose."""

    def __init__(self, robot: Any, fingers: Callable[[], dict[str, list[float]]],
                 objects: Callable[[], dict[str, list[float]]]) -> None:
        self.robot, self.rows, self.label = robot, [], "start"
        self.calls: list[dict[str, Any]] = []
        inner = robot._step
        self._fingers, self._objects = fingers, objects

        def step(data: dict[str, Any]) -> None:
            inner(data)
            self.rows.append(self.snapshot(data))
        robot._step = step

    def snapshot(self, data: dict[str, Any] | None = None) -> dict[str, Any]:
        s = self.robot._raw()["state"]
        row: dict[str, Any] = {"label": self.label, "step": self.robot.steps_used()}
        for a in ("left", "right"):
            row[f"{a}_joints"] = np.asarray(s[f"{a}_arm_joint_state"], dtype=float).reshape(-1)[:6].round(5).tolist()
            row[f"{a}_reading"] = round(float(np.asarray(s[f"{a}_ee_joint_state"]).reshape(-1)[0]), 5)
            row[f"{a}_flange"] = np.asarray(s[f"{a}_ee_pose"], dtype=float).reshape(-1)[:7].round(5).tolist()
            if data is not None:
                row[f"{a}_target"] = np.asarray(data[f"{a}_arm_joint_state"], dtype=float).round(5).tolist()
                row[f"{a}_grip_cmd"] = round(float(np.asarray(data[f"{a}_ee_joint_state"]).reshape(-1)[0]), 5)
        row["fingers"] = self._fingers()
        row["objects"] = self._objects()
        return row

    def mark(self, label: str) -> None:
        self.label = label


def wrap_calls(robot: Any, rec: Recorder) -> None:
    """Record each API call's result too (planned / reached / steps)."""
    for name in ("move_to", "move_both", "move_delta", "gripper", "wait", "go_home"):
        fn = getattr(robot, name)

        def call(*a: Any, _fn: Any = fn, _name: str = name, **k: Any) -> Any:
            s0 = robot.steps_used()
            out = _fn(*a, **k)
            brief = {kk: out[kk] for kk in ("planned", "reached", "error_m", "note") if isinstance(out, dict) and kk in out}
            rec.calls.append({"call": _name, "args": json.loads(json.dumps(a, default=_jsonable)),
                              "kwargs": json.loads(json.dumps(k, default=_jsonable)), "label": rec.label,
                              "steps": robot.steps_used() - s0, **brief})
            return out
        setattr(robot, name, call)


def _jsonable(v: Any) -> Any:
    return v.tolist() if hasattr(v, "tolist") else float(v)


def _plain(v: Any) -> Any:
    if hasattr(v, "detach"):
        v = v.detach().cpu().numpy()
    return np.asarray(v, dtype=float).round(5).tolist()


# ------------------------------------------------------------------------------------------------- RoboDojo side
def run_real(robot: Any, task_env: Any, ep: Path) -> dict[str, Any]:
    """Run ``program`` in RoboDojo (called by deploy.py for go.json {"mode": "calib"}); writes ``calib_real.json``."""
    lm = task_env.scene_manager.layout_manager
    mgr = task_env.robot_manager
    gt = json.loads((ep / "private" / "ground_truth_t0.json").read_text())
    names = [k for k, v in gt["objects"].items() if v.get("type") in ("rigid", "articulation")]
    physics: dict[str, Any] = {"objects": {}, "robot": {}}
    for k in names:   # what RoboDojo set: mass, materials (the agent's world has to guess these)
        o: dict[str, Any] = {}
        try:
            obj = lm.get_scene_object(0, k)
            o["config"] = json.loads(json.dumps(dict(obj.physics_config), default=str))
            o["mass"] = float(np.asarray(obj.get_mass()).reshape(-1)[0])
            pm = obj.physics_material
            o["static_friction"], o["dynamic_friction"] = float(pm.get_static_friction()), float(pm.get_dynamic_friction())
            o["restitution"] = float(pm.get_restitution())
            try:
                o["friction_combine_mode"] = str(pm.get_friction_combine_mode())
            except Exception:  # noqa: BLE001
                pass
        except Exception as exc:  # noqa: BLE001
            o["error"] = f"{type(exc).__name__}: {exc}"
        physics["objects"][k] = o
    for i, r in enumerate(mgr.robot_list):
        art = mgr.robot_key[i]
        info: dict[str, Any] = {"arm_name": r.arm_name}
        for attr in ("joint_stiffness", "joint_damping", "joint_armature", "joint_friction_coeff", "joint_pos_limits",
                     "joint_vel_limits", "joint_effort_limits"):
            try:
                info[attr] = _plain(getattr(art.data, attr)[0])
            except Exception as exc:  # noqa: BLE001
                info[attr] = f"{type(exc).__name__}"
        try:
            info["joint_names"] = list(art.joint_names)
            info["body_names"] = list(art.body_names)
            info["masses"] = _plain(art.root_physx_view.get_masses()[0])
            info["materials"] = _plain(art.root_physx_view.get_material_properties()[0])
        except Exception as exc:  # noqa: BLE001
            info["physx_error"] = f"{type(exc).__name__}: {exc}"
        physics["robot"][r.arm_name] = info
    try:
        physics["sim"] = {"dt": float(task_env.dt), "physics_dt": float(task_env.sim.get_physics_dt())}
    except Exception as exc:  # noqa: BLE001
        physics["sim"] = {"error": str(exc)}

    def fingers() -> dict[str, list[float]]:
        out = {}
        for r in mgr.robot_list:
            out[r.arm_name.split("_")[0]] = _plain(mgr.get_end_effector_real_val(r, env_idx_list=[0])[0])
        return out

    def objects() -> dict[str, list[float]]:
        out = {}
        for k in names:
            pos, rot = lm.get_instance_pose(0, inst_name=k, relative=False)
            out[k] = _plain(pos) + _plain(rot)
        return out

    rec = Recorder(robot, fingers, objects)
    wrap_calls(robot, rec)
    t0 = time.time()
    rec.rows.append(rec.snapshot())
    err = None
    try:
        program(robot, objects_for_program(gt), rec.mark)
    except Exception as exc:  # noqa: BLE001
        import traceback

        err = traceback.format_exc()[-2000:]
    out = {"side": "robodojo", "rows": rec.rows, "calls": rec.calls, "physics": physics, "error": err,
           "wall_s": round(time.time() - t0, 1)}
    (ep / "calib_real.json").write_text(json.dumps(out, default=float))
    return {"rows": len(rec.rows), "error": err}


def objects_for_program(gt: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Each object's type and world-frame bounding box at t0 (the arguments ``program`` derives its targets from)."""
    out = {}
    for k, v in gt["objects"].items():
        if "bbox_vertices" not in v or "pos" not in v:
            continue
        R = _qmat(v["quat_wxyz"])
        bb = np.asarray(v["bbox_vertices"], dtype=float) @ R.T + np.asarray(v["pos"], dtype=float)
        out[k] = {"type": v.get("type"), "bbox_world": bb.round(5).tolist()}
    return out


def _qmat(q: Any) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


# ------------------------------------------------------------------------------------------------- MuJoCo side
TABLE_TOP = 0.765          # where RoboDojo's objects rest (ground truth: cube bottoms at 0.765 m)


def twin_world(ep: Path, out: Path, physics: dict[str, Any] | None, mu: dict[str, float] | None = None) -> Path:
    """A MuJoCo world of the episode from RoboDojo's ground truth (each rigid object a box of its oriented bounding
    box, its mass) with the X5 arms: the robot is the only thing under test."""
    from .sim_arm import PREFIX, add_arms

    gt = json.loads((ep / "private" / "ground_truth_t0.json").read_text())
    objs = objects_for_program(gt)
    mu = mu or {}
    out.mkdir(parents=True, exist_ok=True)
    import shutil

    if (out / "frames").exists():
        shutil.rmtree(out / "frames")
    shutil.copytree(ep / "frames", out / "frames")
    calib = json.loads((ep / "frames" / "agentview_t0_calib.json").read_text())
    R = np.asarray(calib["rot"])
    body = []
    for k, v in gt["objects"].items():
        if k not in objs:
            continue
        bb = np.asarray(v["bbox_vertices"], dtype=float)
        lo, hi = bb.min(0), bb.max(0)
        half, mid = (hi - lo) / 2, (hi + lo) / 2
        q = v["quat_wxyz"]
        mass = ((physics or {}).get("objects", {}).get(k, {}) or {}).get("mass", 0.5)
        free = v.get("type") == "rigid"
        # RoboDojo's fixtures ("geometry") default to friction 0 and restitution 0.5 (scene_manager/objects/geometry.py):
        # with mu["fixture"] their contacts use that friction (priority over the other geom)
        fx = (f' friction="{mu["fixture"]} 0.01 0.001" priority="1"' if (not free and "fixture" in mu) else "")
        body.append(f'<body name="{k}" pos="{" ".join(map(str, v["pos"]))}" quat="{" ".join(map(str, q))}">'
                    + ('<freejoint/>' if free else '')
                    + f'<geom name="{k}_geom" type="box" size="{" ".join(f"{x:.5f}" for x in half)}" '
                      f'pos="{" ".join(f"{x:.5f}" for x in mid)}" mass="{mass if free else 1.0}" rgba="0.8 0.3 0.3 1"{fx}/>'
                    + "</body>")
    xyaxes = " ".join(f"{x:.6f}" for x in list(R[:, 0]) + list(R[:, 1]))
    xml = f"""<mujoco model="calib_twin">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" gravity="0 0 -9.81" cone="elliptic" impratio="10"/>
  <visual><global offwidth="640" offheight="480"/></visual>
  <default><geom condim="{int(mu.get('condim', 4))}" friction="{mu.get('object', 1.0)} 0.01 0.001" solref="0.004 1"/></default>
  <asset/>
  <worldbody>
    <light pos="0 0 2.5" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>
    <body name="table" pos="0 0 {TABLE_TOP - 0.025}"><geom name="table_top" type="box" size="0.8 0.6 0.025" rgba="0.5 0.4 0.3 1" friction="{mu.get('table', 0.8)} 0.01 0.001"/></body>
    <camera name="agentview" pos="{" ".join(map(str, calib["pos"]))}" xyaxes="{xyaxes}" fovy="{calib["fovy_deg"]:.4f}"/>
    {"".join(body)}
  </worldbody>
</mujoco>
"""
    (out / "world.xml").write_text(xml)
    add_arms(out / "world.xml", out / "frames")
    if "robot" in mu:   # the fingers' friction
        import xml.etree.ElementTree as ET

        tree = ET.parse(out / "world.xml")
        for d in tree.getroot().iter("default"):
            if d.get("class") == f"{PREFIX}robot":
                d.find("geom").set("friction", f"{mu['robot']} 0.005 0.0001")
        tree.write(out / "world.xml")
    return out / "world.xml"


def run_sim(ep: Path, out: Path, mu: dict[str, float] | None = None, tag: str = "sim") -> dict[str, Any]:
    from .sim_arm import X5SimRobot

    real_p = ep / "calib_real.json"
    physics = json.loads(real_p.read_text()).get("physics") if real_p.exists() else None
    world = twin_world(ep, out, physics, mu)
    gt = json.loads((ep / "private" / "ground_truth_t0.json").read_text())
    ready = json.loads((ep / "ready.json").read_text())
    robot = X5SimRobot(world, render=False, max_steps=int(ready.get("step_lim", 1000)))
    names = [k for k, v in gt["objects"].items() if v.get("type") in ("rigid", "articulation")]

    def fingers() -> dict[str, list[float]]:
        return {a: [round(float(robot.data.qpos[robot._jadr[a][6]]), 5), round(float(robot.data.qpos[robot._jadr[a][7]]), 5)]
                for a in ("left", "right")}

    def objects() -> dict[str, list[float]]:
        return {k: robot.data.body(k).xpos.round(5).tolist() + robot.data.body(k).xquat.round(5).tolist() for k in names}

    for _ in range(2):   # RoboDojo's episode takes two steps for the first frames before the program starts
        robot.wait(1)
    rec = Recorder(robot, fingers, objects)
    wrap_calls(robot, rec)
    rec.rows.append(rec.snapshot())
    err = None
    t0 = time.time()
    try:
        program(robot, objects_for_program(gt), rec.mark)
    except Exception:  # noqa: BLE001
        import traceback

        err = traceback.format_exc()[-2000:]
    res = {"side": "mujoco", "rows": rec.rows, "calls": rec.calls, "error": err, "mu": mu or {},
           "wall_s": round(time.time() - t0, 1)}
    (out / f"calib_{tag}.json").write_text(json.dumps(res, default=float))
    return {"rows": len(rec.rows), "error": err}


def compare(real: dict[str, Any], sim: dict[str, Any]) -> dict[str, Any]:
    """Per program segment: joint, flange, finger, reported-gripper and object differences, step by step."""
    from .policy.robot import GRASP_OFFSET_M, _q_to_mat

    def gp(f: list[float]) -> np.ndarray:
        f = np.asarray(f)
        return f[:3] + _q_to_mat(f[3:7])[:, 0] * GRASP_OFFSET_M

    rr, ss = real["rows"], sim["rows"]
    n = min(len(rr), len(ss))
    seg: dict[str, dict[str, list[float]]] = {}
    for i in range(n):
        r, s = rr[i], ss[i]
        d = seg.setdefault(r["label"], {"joint_rad": [], "grip_point_mm": [], "finger_mm": [], "reading": [],
                                        "object_mm": [], "same_label": []})
        d["same_label"].append(float(r["label"] == s["label"]))
        for a in ("left", "right"):
            d["joint_rad"].append(float(np.abs(np.subtract(r[f"{a}_joints"], s[f"{a}_joints"])).max()))
            d["grip_point_mm"].append(1000 * float(np.linalg.norm(gp(r[f"{a}_flange"]) - gp(s[f"{a}_flange"]))))
            d["finger_mm"].append(1000 * float(np.abs(np.subtract(r["fingers"][a], s["fingers"][a])).max()))
            d["reading"].append(abs(r[f"{a}_reading"] - s[f"{a}_reading"]))
        for k in r["objects"]:
            if k in s["objects"]:
                d["object_mm"].append(1000 * float(np.linalg.norm(np.subtract(r["objects"][k][:3], s["objects"][k][:3]))))
    out: dict[str, Any] = {"rows": [len(rr), len(ss)], "segments": {}}
    for k, d in seg.items():
        out["segments"][k] = {m: (round(float(np.max(v)), 4) if v else None) for m, v in d.items() if m != "same_label"}
        out["segments"][k]["aligned"] = round(float(np.mean(d["same_label"])), 3)
    out["calls"] = [{"real": {kk: c1.get(kk) for kk in ("call", "label", "steps", "planned", "reached")},
                     "sim": {kk: c2.get(kk) for kk in ("steps", "planned", "reached")}}
                    for c1, c2 in zip(real["calls"], sim["calls"]) if (c1.get("steps"), c1.get("planned"), c1.get("reached")) !=
                    (c2.get("steps"), c2.get("planned"), c2.get("reached"))]
    # final object displacements
    out["objects_end"] = {k: {"real_moved_mm": round(1000 * float(np.linalg.norm(np.subtract(rr[n - 1]["objects"][k][:3], rr[0]["objects"][k][:3]))), 1),
                              "sim_moved_mm": round(1000 * float(np.linalg.norm(np.subtract(ss[n - 1]["objects"][k][:3], ss[0]["objects"][k][:3]))), 1),
                              "end_gap_mm": round(1000 * float(np.linalg.norm(np.subtract(rr[n - 1]["objects"][k][:3], ss[n - 1]["objects"][k][:3]))), 1)}
                          for k in rr[0]["objects"] if k in ss[0]["objects"]}
    return out


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser(prog="python -m rua_rsi.robodojo.calib")
    ap.add_argument("cmd", choices=("sim", "compare"))
    ap.add_argument("--ep", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mu", default="", help="friction overrides, e.g. robot=1.0,object=1.0,table=0.8")
    ap.add_argument("--tag", default="sim")
    a = ap.parse_args()
    ep, out = Path(a.ep), Path(a.out)
    mu = {k: float(v) for k, v in (kv.split("=") for kv in a.mu.split(",") if kv)}
    if a.cmd == "sim":
        print(json.dumps(run_sim(ep, out, mu, a.tag)))
    else:
        real = json.loads((ep / "calib_real.json").read_text())
        sim = json.loads((out / f"calib_{a.tag}.json").read_text())
        print(json.dumps(compare(real, sim), indent=1))


if __name__ == "__main__":
    main()
