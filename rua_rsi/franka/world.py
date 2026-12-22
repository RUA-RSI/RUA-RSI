"""The agent's own world of the Franka station: the real robot model (FR3, Franka Hand with UMI fingertips, wrist camera)
and the side camera at the pose the agent estimated, plus the objects the agent writes in ``scene.xml``. The robot API is
the real one (``rua_rsi.franka.robot.FrankaRobot``), so a skill that runs here runs unchanged on the real robot.

    ./py -m rua_rsi.franka.world --template > scene.xml        # an example scene to start from
    ./py -m rua_rsi.franka.world --scene scene.xml --compare   # render it next to the real first frames
    ./py -m rua_rsi.franka.world --scene scene.xml --policy test_plan.py --check success.py --video practice.mp4
    ./py -m rua_rsi.franka.world --scene scene.xml --policy test_plan.py --check success.py --perturb-seed 1

``cameras.json`` (yours, in this folder) holds your estimates of the camera poses, in the robot base frame:
    {"side": {"pos": [x, y, z], "rot": 3x3}  or  {"eye": [x, y, z], "target": [x, y, z], "roll_deg": 0},
     "wrist_t0": {...same...}            (optional: where the wrist camera was when frames/wrist_t0.png was taken)}
The world renders the side camera there. As on the real station, ``robot.observe()`` does NOT know the side camera's
pose at first (its calib has ``pos``/``rot`` = None): your harness sets it (``robot.set_camera_pose``), and should check it
on the robot (move the gripper to known points, find it in the image, ``robot.fit_camera_pose``). With ``--perturb-seed``
the world's side camera is also moved away from ``cameras.json`` (a few cm and degrees), as the real one will be.

``success.py`` defines ``check(world) -> bool``, called after every control step; ``world`` gives ``body_pos(name)``,
``body_quat(name)``, ``body_names()``, ``joint_q(name)``, ``tcp()``, ``gripper_opening()`` and ``steps``.
Prints one JSON report.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import traceback
from pathlib import Path
from typing import Any

import numpy as np

from . import station


def bowl_xml(name: str, x: float, y: float, r: float = 0.075, h: float = 0.06, rgba: str = "0.9 0.4 0.15 1", n: int = 20) -> str:
    """A bowl as a ring of thin wall boxes on a flat bottom (MuJoCo collides only convex shapes)."""
    walls = []
    seg = 2 * math.pi * r / n * 0.55
    for i in range(n):
        a = 2 * math.pi * i / n
        walls.append(f'<geom type="box" size="0.003 {seg:.4f} {h / 2:.4f}" pos="{r * math.cos(a):.4f} {r * math.sin(a):.4f} {h / 2:.4f}" '
                     f'euler="0 0 {math.degrees(a):.2f}" rgba="{rgba}"/>')   # MuJoCo angles are in degrees by default
    return (f'<body name="{name}" pos="{x} {y} 0">\n      <freejoint/>\n      <geom type="cylinder" size="{r * 0.6:.4f} 0.004" pos="0 0 0.004" '
            f'rgba="{rgba}" mass="0.15"/>\n      ' + "\n      ".join(walls) + "\n    </body>")


TEMPLATE = f"""<mujoco>
  <!-- One body per object, plus the table (nothing else is built in: only the arm and the two cameras). Base frame: the
       robot base is at the origin, x forward, y to the robot's left, z up; the table top is z = 0. Sizes are half-sizes. -->
  <worldbody>
    <body name="table" pos="0.55 0 -0.02">
      <geom type="box" size="0.55 0.75 0.02" rgba="0.86 0.78 0.66 1" friction="0.9 0.005 0.0001"/>
    </body>
    <body name="red_cube" pos="0.50 0.10 0.0125">
      <freejoint/>
      <geom type="box" size="0.0125 0.0125 0.0125" rgba="0.8 0.1 0.1 1" mass="0.02" friction="1 0.01 0.001"/>
    </body>
    <body name="cell_1" pos="0.55 -0.20 0.0005">
      <geom type="box" size="0.05 0.07 0.0005" rgba="0.97 0.97 0.97 1" contype="0" conaffinity="0"/>
    </body>
    {bowl_xml("orange_bowl", 0.45, 0.30)}
  </worldbody>
</mujoco>
"""


def _load(path: Path, name: str) -> Any:
    sys.path.insert(0, str(path.parent.resolve()))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)  # type: ignore[arg-type]
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


class WorldView:
    """What success.py sees: everything in the agent's own world."""

    def __init__(self, sim: Any) -> None:
        self.sim = sim

    def _b(self, name: str) -> str:
        return name if name in self.body_names() else "scene_" + name

    def body_names(self) -> list[str]:
        m = self.sim.model
        return [m.body(i).name for i in range(m.nbody)]

    def joint_names(self) -> list[str]:
        m = self.sim.model
        return [m.joint(i).name for i in range(m.njnt)]

    def body_pos(self, name: str) -> list[float]:
        return [float(x) for x in self.sim.data.body(self._b(name)).xpos]

    def body_quat(self, name: str) -> list[float]:
        return [float(x) for x in self.sim.data.body(self._b(name)).xquat]

    def joint_q(self, name: str) -> float:
        n = name if name in self.joint_names() else "scene_" + name
        return float(self.sim.data.joint(n).qpos[0])

    def tcp(self) -> list[float]:
        return [float(x) for x in self.sim.data.site("tcp").xpos]

    def gripper_opening(self) -> float:
        return float(np.sum(self.sim.data.qpos[self.sim.fadr]))

    @property
    def steps(self) -> int:
        return self.sim.steps


def load_cameras(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise SystemExit(f"{path} is missing: write your estimate of the side camera's pose first (see robot_api.md)")
    return json.loads(path.read_text())


def make_world(scene: Path, cameras: dict[str, Any], max_steps: int, perturb_seed: int | None = None,
               cfg: dict[str, Any] | None = None, record_every: int = 2, real_side_known: bool | None = None) -> tuple[Any, Any]:
    """(robot, sim): the station in the agent's world. The side camera renders at ``cameras["side"]`` (moved a little with
    ``perturb_seed``); the robot reports it only if the station config knows it (as on the real station)."""
    import mujoco

    from .robot import FrankaRobot
    from .sim import FrankaSim, SimIO

    cfg = cfg or station.load_config()
    side = cameras.get("side")
    if side is None:
        raise SystemExit("cameras.json has no 'side' pose")
    side = {"pos": station.pose_pos(side), "rot": station.pose_rot(side).tolist()}
    rng = np.random.default_rng(perturb_seed) if perturb_seed else None
    if rng is not None:   # the real camera is not exactly where you estimated it
        # independent stage-1 estimates of the same camera from one image differ by ~6 cm and a few degrees; a measured
        # pose is off by its calibration error (the station config's side_pose_error)
        er = cfg.get("side_pose_error") or {"sigma_m": 0.025, "clip_m": 0.06, "sigma_deg": 1.5, "clip_deg": 4.0}
        dp = rng.normal(0, er["sigma_m"], 3).clip(-er["clip_m"], er["clip_m"])
        w = rng.normal(0, math.radians(er["sigma_deg"]), 3).clip(-math.radians(er["clip_deg"]), math.radians(er["clip_deg"]))
        from .geom import _rodrigues
        side = {"pos": (np.asarray(side["pos"]) + dp).tolist(), "rot": (_rodrigues(w) @ np.asarray(side["rot"])).tolist()}
    text = scene.read_text()
    extra = ""
    if cameras.get("wrist_t0"):
        wt = cameras["wrist_t0"]
        q = station.mat_to_quat(station.pose_rot(wt))
        p = station.pose_pos(wt)
        extra = f'<camera name="wrist_t0_view" pos="{p[0]} {p[1]} {p[2]}" quat="{q[0]} {q[1]} {q[2]} {q[3]}" fovy="43"/>'
        text = text.replace("<worldbody>", "<worldbody>" + extra, 1)
    sim = FrankaSim(cfg, text, side, cameras.get("t0_joints"), record_every=record_every)
    if rng is not None:
        m, d = sim.model, sim.data
        for i in range(m.nbody):
            b = m.body(i)
            if not b.name.startswith("scene_") or int(m.body_parentid[i]) != 0 or "table" in b.name:
                continue
            dxy = rng.normal(0, 0.012, 2).clip(-0.025, 0.025)
            j = int(m.body_jntadr[i])
            if j >= 0 and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                d.qpos[m.jnt_qposadr[j]:m.jnt_qposadr[j] + 2] += dxy
            else:
                m.body_pos[i][:2] += dxy
        mujoco.mj_forward(m, d)
    known = cfg["cameras"]["side"].get("pose") is not None if real_side_known is None else real_side_known
    robot = FrankaRobot(SimIO(sim), cfg, max_steps, side_pose=side if known else None)
    if known:
        robot.side["source"] = "station config"
    return robot, sim


def compare(sim: Any, cameras: dict[str, Any], frames: Path, out_dir: Path) -> dict[str, Any]:
    from PIL import Image

    rep = {}
    pairs = [("side", "side")]
    if cameras.get("t0_joints"):      # the arm stands at its t0 joints: the wrist camera itself sees the t0 view
        pairs.append(("wrist", "wrist"))
    elif cameras.get("wrist_t0"):     # the scene is attached with the prefix scene_
        pairs.append(("wrist", "scene_wrist_t0_view"))
    for real_cam, sim_cam in pairs:
        p = frames / f"{real_cam}_t0.png"
        if not p.exists():
            continue
        real = np.asarray(Image.open(p).convert("RGB"))
        k = station.intrinsics(sim.cfg, real_cam)
        if sim_cam == "scene_wrist_t0_view":
            r = sim._renderer(k["width"], k["height"]); r.update_scene(sim.data, camera=sim_cam); mine = r.render().copy()
        else:
            mine = sim.render(sim_cam)
        if mine.shape != real.shape:
            mine = np.asarray(Image.fromarray(mine).resize((real.shape[1], real.shape[0])))
        diff = np.abs(real.astype(int) - mine.astype(int)).clip(0, 255).astype(np.uint8)
        Image.fromarray(np.concatenate([real, mine, diff], 1)).save(out_dir / f"compare_{real_cam}.png")
        blend = (0.5 * real.astype(float) + 0.5 * mine.astype(float)).astype(np.uint8)
        Image.fromarray(blend).save(out_dir / f"compare_{real_cam}_overlay.png")
        rep[real_cam] = {"image": f"compare_{real_cam}.png (real | yours | difference)", "overlay": f"compare_{real_cam}_overlay.png",
                         "mean_abs_rgb_diff": round(float(diff.mean()), 1)}
    return rep


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m rua_rsi.franka.world")
    ap.add_argument("--scene")
    ap.add_argument("--cameras", default="cameras.json")
    ap.add_argument("--frames", default="frames")
    ap.add_argument("--template", action="store_true")
    ap.add_argument("--compare", action="store_true")
    ap.add_argument("--policy")
    ap.add_argument("--check")
    ap.add_argument("--video")
    ap.add_argument("--perturb-seed", type=int)
    ap.add_argument("--max-steps", type=int)
    a = ap.parse_args(argv)
    if a.template:
        print(TEMPLATE)
        return
    if not a.scene:
        sys.exit("--scene is required")
    frames = Path(a.frames)
    max_steps = a.max_steps
    if max_steps is None and Path("task.json").exists():
        max_steps = int(json.loads(Path("task.json").read_text()).get("max_steps") or 12000)
    report: dict[str, Any] = {"scene": a.scene}
    try:
        cams = load_cameras(Path(a.cameras))
        robot, sim = make_world(Path(a.scene), cams, max_steps or 12000, a.perturb_seed)
    except SystemExit as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=1)); return
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": f"scene did not load: {type(exc).__name__}: {exc}"}, indent=1))
        return
    view = WorldView(sim)
    report["bodies"] = [n[len("scene_"):] for n in view.body_names() if n.startswith("scene_")]
    if a.compare:
        report["compare"] = compare(sim, cams, frames, Path("."))
    if a.policy:
        check = _load(Path(a.check), "agent_success").check if a.check else None
        state = {"first_success_step": None, "check_error": None, "last": None}

        def on_step(s: Any) -> None:
            if check is None or state["check_error"]:
                return
            try:
                ok = bool(check(view))
                state["last"] = ok
                if ok and state["first_success_step"] is None:
                    state["first_success_step"] = s.steps
            except Exception as exc:  # noqa: BLE001
                state["check_error"] = f"{type(exc).__name__}: {exc}"

        sim.on_step = on_step
        pol = _load(Path(a.policy), "agent_policy")
        try:
            ret = pol.run(robot)
            report["policy"] = {"status": "finished", "returned": ret if isinstance(ret, (dict, list, str, int, float, bool, type(None))) else str(ret)}
        except Exception as exc:  # noqa: BLE001
            report["policy"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc(limit=6)[-2500:]}
        if check is not None and not state["check_error"]:
            try:
                state["last"] = bool(check(view))
            except Exception as exc:  # noqa: BLE001
                state["check_error"] = f"{type(exc).__name__}: {exc}"
        report["steps_used"] = robot.steps
        report["success"] = bool(state["last"])                   # the goal holds at the end
        report["success_any_step"] = state["first_success_step"] is not None
        report["first_success_step"] = state["first_success_step"]
        if state["check_error"]:
            report["check_error"] = state["check_error"]
        if a.video:
            report["video"] = sim.save_video(a.video)
        report["final_state"] = {k: robot.state()[k] for k in ("eef_pos", "gripper_opening_m")}
    report["ok"] = True
    print(json.dumps(report, indent=1, default=str))
    sim.close()


if __name__ == "__main__":
    main()
