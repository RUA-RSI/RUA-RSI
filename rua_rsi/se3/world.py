"""The agent's own world for the SE3 bimanual station: the real station model (both YAM arms, table, the three
cameras at their real poses) plus the objects the agent writes in ``scene.xml``. Same robot API as the real robot.

    ./py -m rua_rsi.se3.world --template > scene.xml          # an example scene file to start from
    ./py -m rua_rsi.se3.world --scene scene.xml --compare     # render it next to the real first frames
    ./py -m rua_rsi.se3.world --scene scene.xml --policy test_plan.py --check success.py --video practice.mp4
    ./py -m rua_rsi.se3.world --scene scene.xml --policy test_plan.py --check success.py --perturb-seed 1

``scene.xml`` is a ``<mujoco>`` document whose ``<worldbody>`` holds one ``<body>`` per object (``<freejoint/>`` for
loose objects; a ``slide`` or ``hinge`` joint with ``stiffness`` for buttons and other spring parts), the table and any
background, and optionally an ``<asset>`` block. Only the two arms and the three cameras (at their calibrated poses,
from ``frames/*_t0_calib.json``) are built in. There is no depth (as on the real station).

``success.py`` defines ``check(world) -> bool``; it is called after every control step (keep counters in module
globals for things that happen over time, such as button presses). ``world`` gives ``body_pos(name)``,
``body_quat(name)``, ``joint_q(name)``, ``body_names()``, ``joint_names()``, ``tcp(arm)`` and ``steps``.
Prints one JSON report.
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

TEMPLATE = """<mujoco>
  <!-- One body per object, and the table and anything around it (nothing else is built in: only the two arms and the
       cameras). The arm bases stand on the table, so its top is about z = 0; world x points away from the arms, the
       left arm's base is at the origin and the right arm's at y = -0.61. Sizes are half-sizes (MuJoCo). -->
  <worldbody>
    <body name="table" pos="0.30 -0.30 -0.02">
      <geom type="box" size="0.40 0.60 0.02" rgba="0.8 0.8 0.78 1" friction="0.9 0.005 0.0001"/>
    </body>
    <body name="red_block" pos="0.40 -0.30 0.02">
      <freejoint/>
      <geom type="box" size="0.02 0.02 0.02" rgba="0.8 0.1 0.1 1" mass="0.03" friction="1 0.01 0.001"/>
    </body>
    <body name="button" pos="0.33 -0.10 0">
      <geom type="cylinder" size="0.04 0.02" pos="0 0 0.02" rgba="0.05 0.05 0.05 1" contype="0" conaffinity="0"/>
      <body name="button_cap">
        <joint name="button_press" type="slide" axis="0 0 1" range="-0.004 0" stiffness="800" damping="3"/>
        <geom type="cylinder" size="0.033 0.008" pos="0 0 0.048" rgba="0.2 0.8 0.3 1" mass="0.03"/>
      </body>
    </body>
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
        self.phys = getattr(sim, "sim", sim)   # the simulator (under the station controller, if one drives it)

    def _b(self, name: str) -> str:
        names = self.body_names()
        return name if name in names else "scene_" + name

    def body_names(self) -> list[str]:
        m = self.phys.model
        return [m.body(i).name for i in range(m.nbody)]

    def joint_names(self) -> list[str]:
        m = self.phys.model
        return [m.joint(i).name for i in range(m.njnt)]

    def body_pos(self, name: str) -> list[float]:
        return [float(x) for x in self.phys.data.body(self._b(name)).xpos]

    def body_quat(self, name: str) -> list[float]:
        return [float(x) for x in self.phys.data.body(self._b(name)).xquat]

    def joint_q(self, name: str) -> float:
        n = name if name in self.joint_names() else "scene_" + name
        return float(self.phys.data.joint(n).qpos[0])

    def tcp(self, arm: str) -> list[float]:
        return [float(x) for x in self.sim.tcp(arm)[0]]

    @property
    def steps(self) -> int:
        return self.sim.steps


def top_from_calib(path: Path) -> dict[str, Any] | None:
    """The overhead camera's pose for the world, from its calibration file (optical frame = camera frame x (1, -1, -1))."""
    if not path.exists():
        return None
    c = json.loads(path.read_text())
    Ropt = np.asarray(c["rot"], dtype=float) @ np.diag([1.0, -1.0, -1.0])
    q = np.zeros(4)
    import mujoco
    mujoco.mju_mat2Quat(q, Ropt.reshape(-1))
    return {"pos": c["pos"], "quat_wxyz_optical": q.tolist(), "fovy": c["fovy_deg"]}


class _DirectIO:
    """StationIO straight onto a world's simulator (one 0.05 s control step per command)."""

    def __init__(self, sim: Any) -> None:
        self.sim = sim
        self.phys = getattr(sim, "sim", sim)   # the simulator (under the station controller, if one drives it)

    def read(self) -> dict[str, Any]:
        from . import station
        s = self.sim
        return {a: {"q": [float(x) for x in s.data.qpos[s.qadr[a]]],
                    "g": float(np.mean(s.data.qpos[s.gadr[a]]) / station.GRIP_MAX)} for a in ("left", "right")}

    def command(self, targets: dict[str, dict[str, Any]], duration_s: float) -> None:
        s = self.sim
        for a in ("left", "right"):
            s.q_cmd[a] = np.asarray(targets[a]["q"], dtype=float); s.g_cmd[a] = float(targets[a]["g"])
        s.control_step()

    def images(self) -> dict[str, np.ndarray]:
        from . import station
        return {c: self.sim.render(c) for c in station.CAMERAS}


def _station_world(sim: Any, top_calib: dict[str, Any], max_steps: int) -> Any:
    """The world driven by the real station's controller (``rua_rsi.se3.robot_real.SE3Robot``): the same IK, joint-rate
    limit, wrist-flip guard, contact (stall) guard and safety envelope as on the station, so a skill that works here meets
    the same motions there."""
    from .robot_real import SE3Robot

    class StationWorld(SE3Robot):
        has_depth = False

        def __init__(self) -> None:
            self.sim = sim
            self._on_step = None
            super().__init__(_DirectIO(sim), top_calib, max_steps, record_every=0)


        @property
        def on_step(self) -> Any:
            return self._on_step

        @on_step.setter
        def on_step(self, fn: Any) -> None:
            self._on_step = fn
            self.sim.on_step = (lambda _s: fn(self)) if fn else None

        def render(self, cam: str) -> np.ndarray:
            return self.sim.render(cam)

        def save_video(self, path: str, fps: int | None = None) -> str | None:
            return self.sim.save_video(path, fps)

        def close(self) -> None:
            self.sim.close()

    return StationWorld()


def make_world(scene: Path, frames: Path | None, max_steps: int, perturb_seed: int | None = None, record_every: int = 2,
               controller: str | None = None) -> Any:
    """The robot (both arms, grippers) and the three cameras at their calibrated poses, plus everything in ``scene.xml``.
    Nothing else: the table, the room and the objects are the agent's. No depth, like the real recordings.
    ``controller``: "station" (the real station's controller, see ``_station_world``) or "raw" (the simulator's own);
    default from ``RUA_RSI_SE3_CTRL``."""
    import os

    from .sim import SE3Sim

    controller = controller or os.environ.get("RUA_RSI_SE3_CTRL", "raw")

    home = None
    if frames is not None and (frames / "state_t0.json").exists():
        st = json.loads((frames / "state_t0.json").read_text())
        home = {a: st[a]["joints"] for a in ("left", "right") if a in st and "joints" in st[a]}
    top = top_from_calib(frames / "topdown_t0_calib.json") if frames is not None else None
    sim = SE3Sim(extra_xml=scene.read_text(), max_steps=max_steps, record_every=record_every, home_q=home,
                 seed=perturb_seed or 0, bare=True, top=top, depth=False)
    if perturb_seed:
        import mujoco

        rng = np.random.default_rng(perturb_seed)
        m, d = sim.model, sim.data
        for i in range(m.nbody):
            b = m.body(i)
            if not b.name.startswith("scene_") or int(m.body_parentid[i]) != 0:
                continue
            dxy = rng.normal(0, 0.012, 2).clip(-0.025, 0.025)
            j = int(m.body_jntadr[i])
            if j >= 0 and m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
                d.qpos[m.jnt_qposadr[j]:m.jnt_qposadr[j] + 2] += dxy
            else:
                m.body_pos[i][:2] += dxy
        mujoco.mj_forward(m, d)
    if controller == "station":
        if frames is None or not (frames / "topdown_t0_calib.json").exists():
            raise ValueError("the station controller needs frames/topdown_t0_calib.json")
        sim.max_steps = 10 ** 9   # the station controller keeps the step budget
        return _station_world(sim, json.loads((frames / "topdown_t0_calib.json").read_text()), max_steps)
    return sim


def compare(sim: Any, frames: Path, out_dir: Path) -> dict[str, Any]:
    from PIL import Image

    rep = {}
    for cam in ("topdown", "wrist_left", "wrist_right"):
        p = frames / f"{cam}_t0.png"
        if not p.exists():
            continue
        real = np.asarray(Image.open(p).convert("RGB"))
        mine = sim.render(cam)
        diff = np.abs(real.astype(int) - mine.astype(int)).clip(0, 255).astype(np.uint8)
        Image.fromarray(np.concatenate([real, mine, diff], 1)).save(out_dir / f"compare_{cam}.png")
        r = {"image": f"compare_{cam}.png", "mean_abs_rgb_diff": round(float(diff.mean()), 1)}
        dp = frames / f"{cam}_t0_depth.npy"
        if dp.exists() and sim.has_depth:
            dr = np.load(dp); dm = sim.depth(cam)
            ok = np.isfinite(dr) & np.isfinite(dm) & (dr > 0) & (dr < 2.0)
            if ok.any():
                err = np.abs(dr - dm)[ok]
                r["depth_err_median_m"] = round(float(np.median(err)), 4)
                r["depth_err_p90_m"] = round(float(np.percentile(err, 90)), 4)
                big = (np.abs(dr - dm) > 0.015) & ok
                Image.fromarray((big * 255).astype(np.uint8)).save(out_dir / f"compare_{cam}_depth_err.png")
                r["depth_err_image"] = f"compare_{cam}_depth_err.png (white: off by more than 1.5 cm)"
        rep[cam] = r
    return rep


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene")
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
    frames = Path(a.frames) if Path(a.frames).exists() else None
    max_steps = a.max_steps
    if max_steps is None and frames is not None and (frames / "state_t0.json").exists():
        max_steps = int(json.loads((frames / "state_t0.json").read_text()).get("steps_left") or 2400)
    report: dict[str, Any] = {"scene": a.scene}
    try:
        sim = make_world(Path(a.scene), frames, max_steps or 2400, a.perturb_seed)
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": f"scene did not load: {type(exc).__name__}: {exc}"}, indent=1))
        return
    report["bodies"] = [n[len("scene_"):] for n in WorldView(sim).body_names() if n.startswith("scene_")]
    if a.compare:
        if frames is None:
            report["compare"] = "no frames folder"
        else:
            report["compare"] = compare(sim, frames, Path("."))
    if a.policy:
        view = WorldView(sim)
        check = None
        if a.check:
            check = _load(Path(a.check), "agent_success").check
        state = {"first_success_step": None, "check_error": None}

        def on_step(s: Any) -> None:
            if check is None or state["check_error"]:
                return
            try:
                if check(view) and state["first_success_step"] is None:
                    state["first_success_step"] = s.steps
            except Exception as exc:  # noqa: BLE001
                state["check_error"] = f"{type(exc).__name__}: {exc}"

        sim.on_step = on_step
        pol = _load(Path(a.policy), "agent_policy")
        try:
            ret = pol.run(sim)
            report["policy"] = {"status": "finished", "returned": ret if isinstance(ret, (dict, list, str, int, float, bool, type(None))) else str(ret)}
        except Exception as exc:  # noqa: BLE001
            report["policy"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc(limit=6)[-2500:]}
        report["steps_used"] = sim.steps
        report["success"] = state["first_success_step"] is not None
        report["first_success_step"] = state["first_success_step"]
        if state["check_error"]:
            report["check_error"] = state["check_error"]
        if a.video:
            report["video"] = sim.save_video(a.video)
        report["final_state"] = {arm: {k: sim.state()[arm][k] for k in ("eef_pos", "gripper_opening")} for arm in ("left", "right")}
    report["ok"] = True
    print(json.dumps(report, indent=1, default=str))
    sim.close()


if __name__ == "__main__":
    main()
