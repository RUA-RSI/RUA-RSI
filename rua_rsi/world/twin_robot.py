"""The agent's own world for two-arm scenes: two floating grippers with the same API as a real two-arm robot
(``arm="left"`` / ``"right"``, ``move_both``).

Required names in the MJCF (``rua_rsi.world.init`` writes them when frames/state_t0.json has two arms):
  right arm: body ``ee_target`` (mocap), body ``gripper`` (welded to it), site ``ee_site`` (the gripper point between the
             fingertips, = the real ``state["right"]["eef_pos"]``), joints / actuators ``finger_left`` / ``finger_right``,
             camera ``wrist``;
  left arm:  the same names with ``_left`` appended (``ee_target_left``, ``gripper_left``, ``ee_site_left``,
             ``finger_left_left`` / ``finger_right_left``), camera ``wrist_left``;
  camera ``agentview`` (the head camera, placed from the real calibration).
Each gripper points down; its fingers slide along the body's x axis, which is world x at yaw 0 (the real arms close
their fingers along world x after turning the gripper down on their first move).

The real arms' reach and timing, measured on the move_to calls of the RoboTwin direct runs (1,317 right-arm calls,
860 distinct goals; scripts in the run notes):
  * a move is planned only when its goal is at most REACH["forward"] m farther forward (+y) than that arm's starting
    gripper position, at most REACH["up"] m above its starting height, at most REACH["inward"] m toward the other arm and
    REACH["outward"] m away from it (this box matches whether the real arm moved for 85% of goals; 90% of the goals inside
    it moved). Otherwise nothing moves and the call costs one control step, as on the real robot (``planned: False``);
  * a planned move costs about STEP_BASE + STEP_PER_M x distance steps (median 14 / 21 / 26 / 35 steps for 2-5 / 5-10 /
    10-20 / 20-30 cm), and each arm's first move about FIRST_MOVE_EXTRA more (it turns the gripper from pointing forward
    to pointing down: median 50 steps for 10-20 cm);
  * a gripper command ramps over min(steps, 13) control steps and costs ``steps``.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from ..perception import make_calib, pixel_to_world_from_maps, world_to_pixel
from .sim_robot import SimBudgetExceeded

ARMS = ("left", "right")
NAMES = {
    "right": {"mocap": "ee_target", "body": "gripper", "site": "ee_site", "fingers": ("finger_left", "finger_right"), "cam": "wrist"},
    "left": {"mocap": "ee_target_left", "body": "gripper_left", "site": "ee_site_left",
             "fingers": ("finger_left_left", "finger_right_left"), "cam": "wrist_left"},
}
CONTROL_DT = 0.06          # RoboTwin: 15 physics steps at 250 Hz per control step
FINGER_OPEN = 0.045        # per finger; fully open about 9 cm between the fingers
STEP_BASE, STEP_PER_M, FIRST_MOVE_EXTRA = 13, 85, 25
REACH = {"forward": 0.20, "up": 0.02, "inward": 0.40, "outward": 0.15}
# RUA_RSI_TWIN_PROFILE=robodojo: the RoboDojo ARX X5 arms (rua_rsi.robodojo.policy.robot). Their moves are planned
# joint paths tracked at <= 0.05 rad per step, so reach is the arm's workspace around its base, not a box around the
# start; timing from the adapter's smoke tests (7 cm ~ 40 steps), approximate. yaw=None keeps the current yaw there.
PROFILE = os.environ.get("RUA_RSI_TWIN_PROFILE", "robotwin")
if PROFILE == "robodojo":
    CONTROL_DT = 0.04      # RoboDojo: 25 control steps per second
    STEP_BASE, STEP_PER_M, FIRST_MOVE_EXTRA = 15, 250, 30
    RD_BASES = {"left": (-0.30, -0.45), "right": (0.30, -0.45)}
    RD_REACH = {"radius": 0.62, "z_min": 0.77, "z_max": 1.25, "y_min": -0.42}
ARM_LEAD = 0.02            # the mocap target may lead the hand by at most 2 cm (a blocked gripper stops instead of pushing)
# tcp frame (x = approach, y = finger closing axis) expressed in the gripper body's frame (fingers along body x, pointing -z)
TCP_IN_BODY = np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])


def is_twin_world(xml_path: str | Path) -> bool:
    try:
        return 'name="gripper_left"' in Path(xml_path).read_text()
    except OSError:
        return False


def _mat_to_quat_wxyz(m: np.ndarray) -> list[float]:
    m = np.asarray(m, dtype=float)
    t = float(np.trace(m))
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    return [float(x) for x in q]


def _slerp(q0: np.ndarray, q1: np.ndarray, f: float) -> np.ndarray:
    q0, q1 = np.asarray(q0, dtype=float), np.asarray(q1, dtype=float)
    d = float(np.dot(q0, q1))
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + f * (q1 - q0)
    else:
        th = math.acos(min(1.0, d))
        q = (math.sin((1 - f) * th) * q0 + math.sin(f * th) * q1) / math.sin(th)
    return q / np.linalg.norm(q)


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


class TwinSimRobot:
    """Two floating grippers in the agent's MuJoCo world; the API of the real two-arm robot."""

    ROBOT_PREFIXES = ("ee_target", "gripper", "finger")

    def __init__(self, xml_path: str | Path, img_hw: int = 256, max_steps: int = 10_000, render: bool = True,
                 img_w: int | None = None) -> None:
        import mujoco

        self.mj = mujoco
        self.xml_path = Path(xml_path)
        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.data = mujoco.MjData(self.model)
        self.img_h, self.img_w = int(img_hw), int(img_w or img_hw)
        self.img_hw = self.img_h
        self.max_steps = max_steps
        self.steps = 0
        self.profile = ({"robot": "two floating grippers (RoboDojo ARX X5)", "timing": "robodojo (approximate)",
                         "reach": dict(RD_REACH)} if PROFILE == "robodojo" else
                        {"robot": "two floating grippers (RoboTwin)", "timing": "robotwin (measured)", "reach": dict(REACH)})
        self.move_targets: list[list[float]] = []
        self.move_calls: list[dict[str, Any]] = []
        self.frames: list[np.ndarray] = []
        self.arm: dict[str, dict[str, Any]] = {}
        for a in ARMS:
            n = NAMES[a]
            self.arm[a] = {"mocap": int(self.model.body(n["mocap"]).mocapid[0]), "body": self.model.body(n["body"]).id,
                           "site": n["site"], "acts": [self.model.actuator(f).id for f in n["fingers"]],
                           "joints": n["fingers"], "cmd": 1.0, "yaw": 0.0, "first_move": True}
        self._renderer = None
        if render:
            os.environ.setdefault("MUJOCO_GL", "egl")
            try:
                self._renderer = mujoco.Renderer(self.model, self.img_h, self.img_w)
            except Exception as exc:  # noqa: BLE001
                if os.environ.get("MUJOCO_GL") == "egl" and os.environ.get("MUJOCO_EGL_DEVICE_ID", "0") != "0":
                    os.environ["MUJOCO_EGL_DEVICE_ID"] = "0"
                    try:
                        self._renderer = mujoco.Renderer(self.model, self.img_h, self.img_w)
                    except Exception as exc2:  # noqa: BLE001
                        print(f"[TwinSimRobot] rendering disabled: {exc2}")
                else:
                    print(f"[TwinSimRobot] rendering disabled: {exc}")
        self._substeps = max(1, int(round(CONTROL_DT / self.model.opt.timestep)))
        mujoco.mj_forward(self.model, self.data)
        self._start = self._start_positions()
        self._set_fingers()
        for _ in range(10):
            self.mj.mj_step(self.model, self.data, nstep=self._substeps)

    # ------------------------------------------------------------------ internals
    def _start_positions(self) -> dict[str, np.ndarray]:
        """Each arm's starting gripper position (the reach reference): frames/state_t0.json next to the world, else the
        grippers' positions in the world as built."""
        for f in (self.xml_path.parent / "frames" / "state_t0.json", self.xml_path.parent.parent / "frames" / "state_t0.json"):
            if f.exists():
                try:
                    st = json.loads(f.read_text())
                    return {a: np.asarray(st[a]["eef_pos"], dtype=float) for a in ARMS}
                except (KeyError, ValueError, TypeError):
                    break
        return {a: self._site(a).copy() for a in ARMS}

    def _site(self, a: str) -> np.ndarray:
        return self.data.site(self.arm[a]["site"]).xpos

    def _set_fingers(self) -> None:
        for a in ARMS:
            for act in self.arm[a]["acts"]:
                self.data.ctrl[act] = self.arm[a]["cmd"] * FINGER_OPEN

    def _control_step(self) -> None:
        if self.steps >= self.max_steps:
            raise SimBudgetExceeded(f"step budget of {self.max_steps} exhausted")
        self._set_fingers()
        for a in ARMS:  # compliant arm: the target never leads the hand by more than ARM_LEAD
            hand = self.data.xpos[self.arm[a]["body"]].copy()
            m = self.arm[a]["mocap"]
            lead = self.data.mocap_pos[m] - hand
            n = float(np.linalg.norm(lead))
            if n > ARM_LEAD:
                self.data.mocap_pos[m] = hand + lead / n * ARM_LEAD
        self.mj.mj_step(self.model, self.data, nstep=self._substeps)
        self.steps += 1
        if self._renderer is not None and self.steps % 2 == 0:
            self.frames.append(self._render("agentview")[0])

    def _set_yaw(self, a: str, yaw: float) -> None:
        self.arm[a]["yaw"] = float(yaw)
        self.data.mocap_quat[self.arm[a]["mocap"]] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]

    def _yaw_now(self, a: str) -> float:
        r = self.data.xmat[self.arm[a]["body"]].reshape(3, 3)
        return float(math.atan2(r[1, 0], r[0, 0]))

    def reachable(self, a: str, xyz: Sequence[float]) -> tuple[bool, str]:
        """The measured reach box of the real arm (module docstring)."""
        if PROFILE == "robodojo":
            g = np.asarray(xyz, dtype=float)
            bx, by = RD_BASES[a]
            why = []
            if math.hypot(g[0] - bx, g[1] - by) > RD_REACH["radius"]:
                why.append(f"{100 * math.hypot(g[0] - bx, g[1] - by):.0f} cm from the arm's base "
                           f"(max {100 * RD_REACH['radius']:.0f})")
            if not RD_REACH["z_min"] <= g[2] <= RD_REACH["z_max"]:
                why.append(f"height {g[2]:.2f} m outside {RD_REACH['z_min']}..{RD_REACH['z_max']}")
            if g[1] < RD_REACH["y_min"]:
                why.append("behind the arm's base")
            return (not why), "; ".join(why)
        g, s = np.asarray(xyz, dtype=float), self._start[a]
        inward = (s[0] - g[0]) if a == "right" else (g[0] - s[0])
        why = []
        if g[1] - s[1] > REACH["forward"]:
            why.append(f"{100 * (g[1] - s[1]):.0f} cm forward of the arm's start (max {100 * REACH['forward']:.0f})")
        if g[2] - s[2] > REACH["up"]:
            why.append(f"{100 * (g[2] - s[2]):.0f} cm above the arm's start height (max {100 * REACH['up']:.0f})")
        if inward > REACH["inward"]:
            why.append(f"{100 * inward:.0f} cm toward the other arm (max {100 * REACH['inward']:.0f})")
        if -inward > REACH["outward"]:
            why.append(f"{-100 * inward:.0f} cm outward (max {100 * REACH['outward']:.0f})")
        return (not why), "; ".join(why)

    def _render(self, cam: str, collision: bool = False) -> tuple[np.ndarray, np.ndarray]:
        import mujoco

        r = self._renderer
        rgb_opt, depth_opt = mujoco.MjvOption(), mujoco.MjvOption()
        rgb_opt.geomgroup[4] = 1
        depth_opt.geomgroup[4] = 0
        if collision:
            for opt in (rgb_opt, depth_opt):
                opt.geomgroup[1], opt.geomgroup[3], opt.geomgroup[4] = 0, 1, 0
        photo = not collision and self._has_photo()
        if photo:
            m = self.model
            saved = (m.light_active.copy(), m.vis.headlight.active, m.vis.headlight.ambient.copy(), m.vis.headlight.diffuse.copy())
            m.light_active[:] = 0
            m.vis.headlight.active = 1
            m.vis.headlight.ambient[:] = 0.05
            m.vis.headlight.diffuse[:] = 0.1
        r.update_scene(self.data, camera=cam, scene_option=rgb_opt)
        rgb = r.render().copy()
        if photo:
            m.light_active[:], m.vis.headlight.active = saved[0], saved[1]
            m.vis.headlight.ambient[:], m.vis.headlight.diffuse[:] = saved[2], saved[3]
        r.enable_depth_rendering()
        r.update_scene(self.data, camera=cam, scene_option=depth_opt)
        depth = r.render().copy().astype(np.float32)
        r.disable_depth_rendering()
        return rgb, depth

    def _has_photo(self) -> bool:
        if not hasattr(self, "_photo"):
            self._photo = any((self.model.material(i).name or "").startswith("photo_") for i in range(self.model.nmat))
        return self._photo

    def _calib(self, cam: str) -> dict[str, Any]:
        c = self.model.camera(cam)
        return make_calib(self.img_w, self.img_h, float(c.fovy[0]), self.data.cam(cam).xpos, self.data.cam(cam).xmat.reshape(3, 3))

    def _opening(self, a: str) -> float:
        return float(sum(abs(float(self.data.joint(j).qpos[0])) for j in self.arm[a]["joints"]))

    # ------------------------------------------------------------------ robot API (same as the real two-arm robot)
    def arm_states(self) -> dict[str, tuple[np.ndarray, bool, float]]:
        """Per arm: (gripper point, gripper commanded closed, finger opening) -- for the practice milestone trace."""
        return {a: (self._site(a).copy(), self.arm[a]["cmd"] < 0.5, self._opening(a)) for a in ARMS}

    def state(self) -> dict[str, Any]:
        out: dict[str, Any] = {"steps_used": self.steps, "steps_left": self.max_steps - self.steps}
        for a in ARMS:
            rot = self.data.xmat[self.arm[a]["body"]].reshape(3, 3) @ TCP_IN_BODY
            out[a] = {"eef_pos": [float(x) for x in self._site(a)], "eef_quat_wxyz": _mat_to_quat_wxyz(rot),
                      "yaw": self._yaw_now(a), "gripper_command": "closed" if self.arm[a]["cmd"] < 0.5 else "open",
                      "gripper_opening": self._opening(a), "gripper_target": float(self.arm[a]["cmd"]),
                      "gripper_drive": float(self.arm[a]["cmd"])}
        out.update({k: out["right"][k] for k in ("eef_pos", "gripper_command")})
        out["gripper_opening_m"] = out["right"]["gripper_opening"]
        return out

    def observe(self) -> dict[str, Any]:
        if self._renderer is None:
            raise RuntimeError("rendering is unavailable in this process (no GL); use body_pos() instead")
        cams = {}
        for alias in ("agentview", "wrist", "wrist_left"):
            try:
                self.model.camera(alias)
            except KeyError:
                continue
            rgb, depth = self._render(alias)
            cams[alias] = {"rgb": rgb, "depth": depth, "calib": self._calib(alias)}
        return {"state": self.state(), "cameras": cams}

    def move_to(self, xyz: Sequence[float], yaw: float | None = None, max_steps: int = 120, tol: float = 0.006,
                arm: str = "right") -> dict[str, Any]:
        """Move one arm's gripper point to ``xyz`` (straight line, gripper pointing down; ``yaw`` about world z relative
        to the start direction, None = 0, as on the real arms)."""
        if arm not in ARMS:
            raise ValueError("arm must be 'left' or 'right'")
        return self._move({arm: (xyz, yaw)}, int(max_steps), float(tol))[arm]

    def move_both(self, left_xyz: Sequence[float], right_xyz: Sequence[float], left_yaw: float | None = None,
                  right_yaw: float | None = None, max_steps: int = 120, tol: float = 0.006) -> dict[str, Any]:
        return self._move({"left": (left_xyz, left_yaw), "right": (right_xyz, right_yaw)}, int(max_steps), float(tol))

    def _move(self, goals: dict[str, tuple[Sequence[float], float | None]], max_steps: int, tol: float) -> dict[str, Any]:
        plans: dict[str, dict[str, Any]] = {}
        planned: dict[str, bool] = {}
        for a, (xyz, yaw) in goals.items():
            g = np.asarray(xyz, dtype=float).reshape(3)
            cur = self._site(a).copy()
            d = float(np.linalg.norm(g - cur))
            ok, why = self.reachable(a, g)
            planned[a] = ok
            n = int(round(STEP_BASE + STEP_PER_M * d)) + (FIRST_MOVE_EXTRA if self.arm[a]["first_move"] else 0)
            self.move_targets.append([float(x) for x in g])
            self.move_calls.append({"arm": a, "goal": [round(float(x), 3) for x in g], "max_steps": int(max_steps),
                                    "distance_m": round(d, 3), "planned": ok, **({"why": why} if why else {})})
            if ok:
                m = self.arm[a]["mocap"]
                offset = cur - self.data.mocap_pos[m]
                y1 = (self.arm[a]["yaw"] if PROFILE == "robodojo" else 0.0) if yaw is None else float(yaw)
                plans[a] = {"start": self.data.mocap_pos[m].copy(), "goal": g - offset, "n": max(1, n),
                            "q0": self.data.mocap_quat[m].copy(), "q1": np.array([math.cos(y1 / 2), 0.0, 0.0, math.sin(y1 / 2)]),
                            "yaw": y1}
                self.arm[a]["first_move"] = False
        n = min(max([p["n"] for p in plans.values()] or [1]), max(1, max_steps))
        for k in range(n):
            for a, p in plans.items():
                f = min(1.0, (k + 1) / p["n"])
                self.data.mocap_pos[self.arm[a]["mocap"]] = p["start"] + f * (p["goal"] - p["start"])
                self.data.mocap_quat[self.arm[a]["mocap"]] = _slerp(p["q0"], p["q1"], f)
                self.arm[a]["yaw"] = p["yaw"]
            self._control_step()
        for _ in range(2):  # the real joint drives lag the path by a few millimetres at its end
            errs = [float(np.linalg.norm(self._site(a) - np.asarray(goals[a][0], dtype=float))) for a in plans]
            if not errs or max(errs) < tol or self.steps >= self.max_steps:
                break
            self._control_step()
        out: dict[str, Any] = {}
        for a, (xyz, _yaw) in goals.items():
            pos = self._site(a)
            err = float(np.linalg.norm(pos - np.asarray(xyz, dtype=float)))
            out[a] = {"reached": bool(planned[a] and err < max(tol, 0.008)), "planned": planned[a],
                      "eef_pos": [float(x) for x in pos], "error_m": round(err, 4), "steps_used": self.steps}
        return out

    def move_delta(self, dxyz: Sequence[float], arm: str = "right", **kw: Any) -> dict[str, Any]:
        kw.setdefault("yaw", self._yaw_now(arm))
        return self.move_to(self._site(arm) + np.asarray(dxyz, dtype=float), arm=arm, **kw)

    def gripper(self, close: bool, steps: int = 15, arm: str = "right") -> dict[str, Any]:
        arms = ARMS if arm == "both" else (arm,)
        if any(a not in ARMS for a in arms):
            raise ValueError("arm must be 'left', 'right' or 'both'")
        target = 0.0 if close else 1.0
        start = {a: self.arm[a]["cmd"] for a in arms}
        n = max(1, int(steps))
        for k in range(n):
            for a in arms:
                self.arm[a]["cmd"] = start[a] + (target - start[a]) * min(1.0, (k + 1) / max(1, min(n, 13)))
            self._control_step()
        return self.state()

    def open_gripper(self, steps: int = 15, arm: str = "right") -> dict[str, Any]:
        return self.gripper(False, steps, arm)

    def close_gripper(self, steps: int = 15, arm: str = "right") -> dict[str, Any]:
        return self.gripper(True, steps, arm)

    def wait(self, steps: int = 5) -> dict[str, Any]:
        for _ in range(int(steps)):
            self._control_step()
        return self.state()

    def go_home(self, arm: str = "both", max_steps: int = 120) -> dict[str, Any]:
        """RoboDojo: back to the start positions (the real arms also turn their grippers back to pointing forward,
        which this world's floating grippers do not show)."""
        if PROFILE != "robodojo":
            raise RuntimeError("go_home is not available on this robot")
        arms = ARMS if arm == "both" else (arm,)
        out = self._move({a: ([float(x) for x in self._start[a]], 0.0) for a in arms}, int(max_steps), 0.006)
        for a in arms:
            self.arm[a]["first_move"] = True  # pointing forward again: the next move turns the gripper down again
        return {"reached": all(out[a]["reached"] for a in arms), "steps_used": self.steps, "state": self.state()}

    def step_raw(self, action: Sequence[float]) -> dict[str, Any]:
        raise RuntimeError("step_raw (joint targets) is not available in the practice world: its grippers have no arm "
                           "joints. Use move_to / move_both / move_delta and the gripper calls.")

    def pixel_to_world(self, camera: str, u: float, v: float) -> np.ndarray:
        cam = self.observe()["cameras"][camera]
        return pixel_to_world_from_maps(cam["calib"], cam["depth"], u, v)

    def world_to_pixel(self, camera: str, xyz: Sequence[float]) -> tuple[float, float, float]:
        return world_to_pixel(self._calib(camera), xyz)

    def instruction(self) -> str:
        return os.environ.get("RUA_RSI_INSTRUCTION", "")

    # ------------------------------------------------------------------ evaluation helpers (own world only)
    def _is_robot(self, name: str) -> bool:
        return name in ("world", "table") or name.startswith(self.ROBOT_PREFIXES)

    def object_bodies(self) -> list[str]:
        return [self.model.body(i).name for i in range(1, self.model.nbody)
                if self.model.body(i).parentid[0] == 0 and self.model.body(i).name and not self._is_robot(self.model.body(i).name)]

    def perturb(self, seed: int, lo: float = 0.01, hi: float = 0.02) -> dict[str, list[float]]:
        rng = np.random.default_rng(seed)
        shifts = {}
        for j in range(self.model.njnt):
            if self.model.jnt_type[j] != self.mj.mjtJoint.mjJNT_FREE:
                continue
            body = self.model.body(self.model.jnt_bodyid[j]).name
            if self._is_robot(body):
                continue
            ang, r = rng.uniform(0, 2 * np.pi), rng.uniform(lo, hi)
            adr = self.model.jnt_qposadr[j]
            self.data.qpos[adr:adr + 2] += [r * np.cos(ang), r * np.sin(ang)]
            shifts[body] = [round(r * np.cos(ang), 4), round(r * np.sin(ang), 4)]
        self.mj.mj_forward(self.model, self.data)
        for _ in range(5):
            self.mj.mj_step(self.model, self.data, nstep=self._substeps)
        return shifts

    def body_names(self) -> list[str]:
        return [self.model.body(i).name for i in range(self.model.nbody)]

    def body_pos(self, name: str) -> np.ndarray:
        return self.data.body(name).xpos.copy()

    def save_video(self, path: str | Path, fps: int = 8) -> str | None:
        if not self.frames:
            return None
        import imageio.v2 as imageio

        imageio.mimsave(str(path), self.frames, fps=fps)
        return str(path)
