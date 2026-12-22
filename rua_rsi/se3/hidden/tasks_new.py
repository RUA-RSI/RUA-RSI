"""Held-out twins of the four 10-22 recordings (evaluator only; agents never see these).

Object poses come from the recordings' first overhead frame through the overhead camera fitted on seven robot and button
points (the twin's camera), cross-checked against the wrist cameras, and from the tool point at the operator's grasps.
Sizes are estimates. Success follows each RoboDojo task's reward code, adapted to the station's objects:

cover_blocks (task-13, RoboDojo ``cover_blocks``): cover the blocks one by one from left (+y) to right, then uncover in the
    order green, dark blue, cyan; cups upside down at every stage; then both arms home.
hang_mugs (task-05, ``hang_mugs``): every mug hangs by its handle on a peg of the rack (lifted, handle within 4.5 cm of a
    peg's support point, at rest, grippers open); then both arms home.
pack_toys (task-03, ``pack_objects_into_box``): car, hammer, shoe and toothbrush inside the box, each with its front end
    pointing +y within 60 deg, the box not turned by more than 40 deg; grippers open; arms home.
plug_charger (task-20, ``plug_in_charger``): both prongs at least 12 mm deep in one socket's slots, charger upright within
    15 deg, released; arms home.
"""

from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np

from .. import station
from .tasks import Task


def _ring_wedges(rib: float, rob: float, rit: float, rot: float, h: float, n: int) -> list[list[float]]:
    """n convex pieces of a tapered tube: inner/outer radius at the bottom (z=0) and at the top (z=h)."""
    out = []
    for j in range(n):
        t0, t1 = 2 * math.pi * j / n, 2 * math.pi * (j + 1) / n
        v = []
        for z, ri, ro in ((0.0, rib, rob), (h, rit, rot)):
            for t in (t0, t1):
                v += [[ri * math.cos(t), ri * math.sin(t), z], [ro * math.cos(t), ro * math.sin(t), z]]
        out.append(np.asarray(v).ravel().tolist())
    return out


def _quat_z(yaw: float) -> list[float]:
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def _box(b: Any, size: list[float], pos: list[float], rgba: list[float], name: str | None = None, mass: float | None = None,
         friction: list[float] | None = None, quat: list[float] | None = None, visible: bool = True) -> Any:
    g = b.add_geom(); g.type = mujoco.mjtGeom.mjGEOM_BOX; g.size = size; g.pos = pos; g.rgba = rgba
    if name: g.name = name
    if mass is not None: g.mass = mass
    if friction is not None: g.friction = friction
    if quat is not None: g.quat = quat
    return g


class _Home:
    def bind(self, sim: Any) -> None:
        self.sim = sim
        self._tcp0 = {a: sim.tcp(a) for a in station.ARMS}

    def _home_ok(self, sim: Any) -> bool:
        for a in station.ARMS:
            p, R = sim.tcp(a); p0, R0 = self._tcp0[a]
            ang = math.degrees(math.acos(float(np.clip((np.trace(R0.T @ R) - 1) / 2, -1, 1))))
            if np.linalg.norm(p - p0) > 0.15 or ang > 20:
                return False
        return True

    def _released(self, sim: Any) -> bool:
        return all(float(sim.g_cmd[a]) > 0.5 for a in station.ARMS)


class CoverBlocks(_Home, Task):
    name = "cover_blocks"
    max_steps = 2400
    BLOCKS = {"blue": ((0.535, 0.012), [0.06, 0.16, 0.55, 1]), "cyan": ((0.546, -0.266), [0.10, 0.62, 0.78, 1]),
              "green": ((0.528, -0.550), [0.45, 0.62, 0.22, 1])}
    CUPS = [(0.364, 0.009), (0.386, -0.268), (0.353, -0.538)]
    H, RB, RT, WALL = 0.095, 0.040, 0.031, 0.002
    ORDER_UNCOVER = ["green", "blue", "cyan"]

    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        self.instruction = ("Cover the blocks with the cups one at a time from left to right, keeping every cup upside down, then uncover "
                            "them in the order green, dark blue, cyan, and bring both arms back to their start pose.")
        self.stage = 0
        self.first_success_step: int | None = None
        self.history: list[tuple[int, list[str]]] = []
        self._last: tuple[str, ...] | None = None

    def add_objects(self, s: Any) -> None:
        for c, ((x, y), rgba) in self.BLOCKS.items():
            b = s.worldbody.add_body(); b.name = f"block_{c}"; b.pos = [x, y, 0.0125]
            b.add_freejoint().name = f"block_{c}_free"
            _box(b, [0.0125] * 3, [0, 0, 0], rgba, name=f"block_{c}_g", mass=0.02, friction=[1.0, 0.01, 0.001])
        for k, (x, y) in enumerate(self.CUPS):
            b = s.worldbody.add_body(); b.name = f"cup{k}"; b.pos = [x, y, 0.0005]
            b.add_freejoint().name = f"cup{k}_free"
            for j, verts in enumerate(_ring_wedges(self.RB - self.WALL, self.RB, self.RT - self.WALL, self.RT, self.H, 14)):
                mm = s.add_mesh(); mm.name = f"cup{k}_w{j}"; mm.uservert = verts
                g = b.add_geom(); g.type = mujoco.mjtGeom.mjGEOM_MESH; g.meshname = mm.name; g.rgba = [0.98, 0.88, 0.25, 1]
                g.density = 900.0; g.friction = [1.0, 0.01, 0.001]; g.condim = 4
            g = b.add_geom(); g.type = mujoco.mjtGeom.mjGEOM_CYLINDER; g.size = [self.RT, 0.0015, 0]; g.pos = [0, 0, self.H - 0.0015]
            g.rgba = [0.98, 0.88, 0.25, 1]; g.density = 900.0

    def _upside_down(self, sim: Any, k: int) -> bool:
        R = sim.data.body(f"cup{k}").xmat.reshape(3, 3)
        return math.degrees(math.acos(float(np.clip(R[2, 2], -1, 1)))) < 10.0

    def covered(self, sim: Any) -> dict[str, bool]:
        out = {}
        for c in self.BLOCKS:
            p = sim.data.body(f"block_{c}").xpos
            out[c] = False
            for k in range(3):
                q = sim.data.body(f"cup{k}").xpos
                if np.linalg.norm(p[:2] - q[:2]) < self.RB - 0.008 and q[2] < 0.012 and self._upside_down(sim, k):
                    out[c] = True
        return out

    def _targets(self) -> list[set[str]]:
        lr = sorted(self.BLOCKS, key=lambda c: -self.BLOCKS[c][0][1])     # left (+y) to right
        seq = [set(lr[:1]), set(lr[:2]), set(lr)]
        rem = set(lr)
        for c in self.ORDER_UNCOVER:
            rem = rem - {c}; seq.append(set(rem))
        return seq

    def update(self, sim: Any) -> None:
        if sim.steps % 5:
            return
        cov = self.covered(sim); now = tuple(sorted(c for c, v in cov.items() if v))
        if now != self._last:
            self.history.append((int(sim.steps), list(now))); self._last = now
        seq = self._targets()
        ups = all(self._upside_down(sim, k) for k in range(3))
        if self.stage < len(seq) and set(now) == seq[self.stage] and ups:
            self.stage += 1
        if self.first_success_step is None and self.stage == len(seq) and self._home_ok(sim):
            self.first_success_step = int(sim.steps)

    def success(self) -> bool:
        return self.first_success_step is not None

    def details(self) -> dict[str, Any]:
        return {"stage": self.stage, "stages": [sorted(s) for s in self._targets()], "coverage_history": self.history[-30:],
                "first_success_step": self.first_success_step}

    def ground_truth(self) -> dict[str, Any]:
        sim = self.sim
        out = {f"block_{c}": [float(x) for x in sim.data.body(f"block_{c}").xpos] for c in self.BLOCKS}
        out.update({f"cup{k}": [float(x) for x in sim.data.body(f"cup{k}").xpos] for k in range(3)})
        return out


class HangMugs(_Home, Task):
    name = "hang_mugs"
    max_steps = 3600
    RACK = (0.257, -0.273)
    MUGS = {"mug_small": ((0.187, -0.131), 0.036, 0.080, 0.0, [0.78, 0.52, 0.45, 1]),
            "mug_beige": ((0.324, -0.443), 0.036, 0.090, -0.83, [0.90, 0.85, 0.72, 1])}
    PEGS = [(math.radians(a), z) for a, z in ((0, 0.20), (90, 0.23), (180, 0.20), (270, 0.23))]
    PEG_LEN, PEG_UP = 0.085, math.radians(30)

    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        self.instruction = "Hang all the mugs on the mug rack, then bring both arms back to their start pose."
        self.first_success_step: int | None = None
        self._z0: dict[str, float] = {}
        self.hung_steps: dict[str, int | None] = {}

    def add_objects(self, s: Any) -> None:
        wood = [0.80, 0.63, 0.43, 1]
        r = s.worldbody.add_body(); r.name = "rack"; r.pos = [*self.RACK, 0]
        g = r.add_geom(); g.type = mujoco.mjtGeom.mjGEOM_CYLINDER; g.size = [0.075, 0.009, 0]; g.pos = [0, 0, 0.009]; g.rgba = wood
        g = r.add_geom(); g.type = mujoco.mjtGeom.mjGEOM_CYLINDER; g.size = [0.011, 0.15, 0]; g.pos = [0, 0, 0.168]; g.rgba = wood
        g.name = "rack_post"
        for k, (a, z) in enumerate(self.PEGS):
            d = np.array([math.cos(a) * math.cos(self.PEG_UP), math.sin(a) * math.cos(self.PEG_UP), math.sin(self.PEG_UP)])
            p0 = np.array([0, 0, z]) + 0.011 * np.array([math.cos(a), math.sin(a), 0]); p1 = p0 + self.PEG_LEN * d
            g = r.add_geom(); g.type = mujoco.mjtGeom.mjGEOM_CAPSULE; g.size = [0.0055, 0, 0]; g.fromto = [*p0, *p1]
            g.rgba = wood; g.name = f"peg{k}"; g.friction = [0.6, 0.01, 0.001]
        for name, ((x, y), rad, h, yaw, rgba) in self.MUGS.items():
            b = s.worldbody.add_body(); b.name = name; b.pos = [x, y, 0.0005]; b.quat = _quat_z(yaw)
            b.add_freejoint().name = f"{name}_free"
            for j, verts in enumerate(_ring_wedges(rad - 0.004, rad, rad - 0.004, rad, h, 14)):
                mm = s.add_mesh(); mm.name = f"{name}_w{j}"; mm.uservert = verts
                g = b.add_geom(); g.type = mujoco.mjtGeom.mjGEOM_MESH; g.meshname = mm.name; g.rgba = rgba; g.density = 1800.0
                g.friction = [1.0, 0.01, 0.001]; g.condim = 4
            g = b.add_geom(); g.type = mujoco.mjtGeom.mjGEOM_CYLINDER; g.size = [rad, 0.003, 0]; g.pos = [0, 0, 0.003]; g.rgba = rgba
            g.density = 1800.0
            # handle: a half ring of capsules in the x-z plane, outside the wall on +x
            cx, cz, rr = rad + 0.010, 0.55 * h, 0.024
            pts = [(cx + rr * math.cos(t), cz + rr * math.sin(t)) for t in np.linspace(-math.pi / 2, math.pi / 2, 7)]
            for j in range(len(pts) - 1):
                g = b.add_geom(); g.type = mujoco.mjtGeom.mjGEOM_CAPSULE; g.size = [0.0045, 0, 0]
                g.fromto = [pts[j][0], 0, pts[j][1], pts[j + 1][0], 0, pts[j + 1][1]]; g.rgba = rgba; g.density = 1800.0
                g.name = f"{name}_handle{j}"
            site = b.add_site(); site.name = f"{name}_handle_pt"; site.pos = [cx + 0.5 * rr, 0, cz]

    def bind(self, sim: Any) -> None:
        super().bind(sim)
        self._z0 = {m: float(sim.data.body(m).xpos[2]) for m in self.MUGS}

    def _support_points(self, sim: Any) -> list[np.ndarray]:
        out = []
        base = np.array([*self.RACK, 0])
        for a, z in self.PEGS:
            d = np.array([math.cos(a) * math.cos(self.PEG_UP), math.sin(a) * math.cos(self.PEG_UP), math.sin(self.PEG_UP)])
            out.append(base + np.array([0, 0, z]) + 0.011 * np.array([math.cos(a), math.sin(a), 0]) + 0.6 * self.PEG_LEN * d)
        return out

    def hung(self, sim: Any) -> dict[str, bool]:
        sp = self._support_points(sim); out = {}
        for m in self.MUGS:
            z = float(sim.data.body(m).xpos[2]); h = sim.data.site(f"{m}_handle_pt").xpos
            v = float(np.linalg.norm(sim.data.joint(f"{m}_free").qvel[:3]))
            out[m] = bool(z > self._z0[m] + 0.045 and min(np.linalg.norm(h - p) for p in sp) < 0.045 and v < 0.05)
        return out

    def update(self, sim: Any) -> None:
        if sim.steps % 5:
            return
        hg = self.hung(sim)
        for m, v in hg.items():
            if v and self.hung_steps.get(m) is None:
                self.hung_steps[m] = int(sim.steps)
        if self.first_success_step is None and all(hg.values()) and self._released(sim) and self._home_ok(sim):
            self.first_success_step = int(sim.steps)

    def success(self) -> bool:
        return self.first_success_step is not None

    def details(self) -> dict[str, Any]:
        return {"hung_now": self.hung(self.sim) if hasattr(self, "sim") else {}, "first_hung_step": self.hung_steps,
                "first_success_step": self.first_success_step}

    def ground_truth(self) -> dict[str, Any]:
        sim = self.sim
        out = {m: [float(x) for x in sim.data.body(m).xpos] for m in self.MUGS}
        out["rack"] = [*self.RACK, 0.0]
        return out


class PackToys(_Home, Task):
    name = "pack_toys"
    max_steps = 4800
    CORNERS = np.array([[0.438, 0.034], [0.297, -0.375], [0.607, -0.473], [0.757, -0.071]])   # FL, FR, BR, BL (table plane)
    BOX_H = 0.15
    # name: (centre xy, yaw of the front end, half sizes / capsule, rgba, mass)
    OBJ = {"car": ((0.378, 0.050), math.radians(9.0)), "hammer": ((0.560, -0.755), math.radians(58.9)),
           "shoe": ((0.395, -0.548), math.radians(5.9)), "toothbrush": ((0.371, -0.747), math.radians(-10.8))}

    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        self.instruction = ("Put the toy car, the hammer, the shoe and the toothbrush into the box, each with its front end pointing "
                            "left, then bring both arms back to their start pose.")
        self.first_success_step: int | None = None

    def _box_frame(self) -> tuple[np.ndarray, float, float, float]:
        c = self.CORNERS
        ctr = c.mean(0); u = c[1] - c[0]; L = float(np.linalg.norm(u)); W = float(np.linalg.norm(c[3] - c[0]))
        return ctr, math.atan2(u[1], u[0]), L, W

    def add_objects(self, s: Any) -> None:
        ctr, yaw, L, W = self._box_frame()
        cb = [0.70, 0.53, 0.36, 1]
        b = s.worldbody.add_body(); b.name = "box"; b.pos = [*ctr, 0.0]; b.quat = _quat_z(yaw)
        b.add_freejoint().name = "box_free"
        t, H = 0.004, self.BOX_H
        _box(b, [L / 2, W / 2, 0.0015], [0, 0, 0.0015], cb, name="box_floor", mass=0.15)
        _box(b, [L / 2, t / 2, H / 2], [0, -W / 2, H / 2], cb, name="box_wall_front", mass=0.06)
        _box(b, [L / 2, t / 2, H / 2], [0, W / 2, H / 2], cb, name="box_wall_back", mass=0.06)
        _box(b, [t / 2, W / 2, H / 2], [-L / 2, 0, H / 2], cb, name="box_wall_a", mass=0.05)
        _box(b, [t / 2, W / 2, H / 2], [L / 2, 0, H / 2], cb, name="box_wall_b", mass=0.05)
        # objects: local +x is the front end
        spec = {
            "car": [("box", [0.060, 0.026, 0.017], [0, 0, 0.017], [0.98, 0.55, 0.08, 1], 0.12)],
            "hammer": [("capsule", [0.013, 0.125], [-0.03, 0, 0.014], [0.85, 0.12, 0.08, 1], 0.20),
                       ("box", [0.013, 0.055, 0.013], [0.11, 0, 0.014], [0.35, 0.35, 0.37, 1], 0.25)],
            "shoe": [("box", [0.130, 0.042, 0.040], [0, 0, 0.040], [0.86, 0.08, 0.10, 1], 0.28)],
            "toothbrush": [("capsule", [0.012, 0.090], [0, 0, 0.012], [0.82, 0.88, 0.95, 1], 0.12)],
        }
        for name, ((x, y), fy) in self.OBJ.items():
            ob = s.worldbody.add_body(); ob.name = name; ob.pos = [x, y, 0.0005]; ob.quat = _quat_z(fy)
            ob.add_freejoint().name = f"{name}_free"
            for kind, size, pos, rgba, mass in spec[name]:
                g = ob.add_geom(); g.rgba = rgba; g.mass = mass; g.friction = [1.0, 0.01, 0.001]; g.condim = 4
                if kind == "box":
                    g.type = mujoco.mjtGeom.mjGEOM_BOX; g.size = size; g.pos = pos
                else:
                    g.type = mujoco.mjtGeom.mjGEOM_CAPSULE; g.size = [size[0], size[1], 0]; g.pos = pos
                    g.quat = [math.cos(math.pi / 4), 0, math.sin(math.pi / 4), 0]   # capsule along local x

    def bind(self, sim: Any) -> None:
        super().bind(sim)
        self._box_yaw0 = self._yaw(sim, "box")

    def _yaw(self, sim: Any, body: str) -> float:
        R = sim.data.body(body).xmat.reshape(3, 3)
        return math.atan2(R[1, 0], R[0, 0])

    def inside(self, sim: Any) -> dict[str, dict[str, Any]]:
        bx = sim.data.body("box"); R = bx.xmat.reshape(3, 3); p0 = bx.xpos
        _c, _y, L, W = self._box_frame(); out = {}
        for name in self.OBJ:
            p = sim.data.body(name).xpos; q = R.T @ (p - p0)
            Rb = sim.data.body(name).xmat.reshape(3, 3); f = Rb[:2, 0]
            ang = math.degrees(math.acos(float(np.clip(f[1] / max(np.linalg.norm(f), 1e-9), -1, 1))))   # front vs +y
            ok_in = abs(q[0]) < L / 2 - 0.005 and abs(q[1]) < W / 2 - 0.005 and -0.01 < q[2] < self.BOX_H + 0.02
            out[name] = {"in_box": bool(ok_in), "front_vs_left_deg": round(ang, 1), "ok": bool(ok_in and ang < 60)}
        return out

    def update(self, sim: Any) -> None:
        if sim.steps % 5:
            return
        ins = self.inside(sim)
        d = abs((self._yaw(sim, "box") - self._box_yaw0 + math.pi) % (2 * math.pi) - math.pi)
        if self.first_success_step is None and all(v["ok"] for v in ins.values()) and math.degrees(d) < 40 \
                and self._released(sim) and self._home_ok(sim):
            self.first_success_step = int(sim.steps)

    def success(self) -> bool:
        return self.first_success_step is not None

    def details(self) -> dict[str, Any]:
        return {"objects": self.inside(self.sim) if hasattr(self, "sim") else {}, "first_success_step": self.first_success_step}

    def ground_truth(self) -> dict[str, Any]:
        sim = self.sim
        return {n: [float(x) for x in sim.data.body(n).xpos] for n in list(self.OBJ) + ["box"]}


class PlugCharger(_Home, Task):
    name = "plug_charger"
    max_steps = 3600
    L_END, R_END = np.array([0.352, -0.082]), np.array([0.441, -0.360])
    TOP, WIDTH = 0.035, 0.045
    SOCKETS = [0.085, 0.120, 0.155, 0.190, 0.225, 0.260]    # along the strip from the switch end (m)
    SLOT_U, SLOT_W, PRONG_GAP = 0.0025, 0.0055, 0.0127      # slot half-size along / across the strip; blade spacing
    CHARGER = (0.293, -0.393)

    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        self.instruction = "Plug the charger into the power strip, then bring both arms back to their start pose."
        self.first_success_step: int | None = None
        self.best_depth = 0.0

    def _frame(self) -> tuple[np.ndarray, float, float]:
        u = self.R_END - self.L_END
        return self.L_END, math.atan2(u[1], u[0]), float(np.linalg.norm(u))

    def add_objects(self, s: Any) -> None:
        o, yaw, L = self._frame()
        white = [0.94, 0.94, 0.92, 1]
        b = s.worldbody.add_body(); b.name = "strip"; b.pos = [*o, 0.0]; b.quat = _quat_z(yaw)
        b.add_freejoint().name = "strip_free"
        top, w, pt = self.TOP, self.WIDTH, 0.004
        base_h = top - pt - 0.022       # cavity of 22 mm under the top plate
        _box(b, [L / 2, w / 2, base_h / 2], [L / 2, 0, base_h / 2], white, name="strip_base", mass=0.25)
        for side in (-1, 1):            # side walls up to the plate
            _box(b, [L / 2, 0.003, 0.011], [L / 2, side * (w / 2 - 0.003), base_h + 0.011], white, mass=0.02)
        _box(b, [0.003, w / 2, 0.011], [0.003, 0, base_h + 0.011], white, mass=0.01)
        _box(b, [0.003, w / 2, 0.011], [L - 0.003, 0, base_h + 0.011], white, mass=0.01)
        zc = top - pt / 2
        # top plate with two slots per socket
        edges = [0.0]
        for sk in self.SOCKETS:
            edges += [sk - 0.015, sk + 0.015]
        edges.append(L)
        for a0, a1 in zip(edges[0::2], edges[1::2]):
            if a1 > a0:
                _box(b, [(a1 - a0) / 2, w / 2, pt / 2], [(a0 + a1) / 2, 0, zc], white, mass=0.005)
        su, sw, gap = self.SLOT_U, self.SLOT_W, self.PRONG_GAP / 2
        for k, sk in enumerate(self.SOCKETS):
            for side in (-1, 1):
                _box(b, [0.015, (w / 2 - sw) / 2, pt / 2], [sk, side * (sw + (w / 2 - sw) / 2), zc], white, mass=0.002)
            for a0, a1 in ((sk - 0.015, sk - gap - su), (sk - gap + su, sk + gap - su), (sk + gap + su, sk + 0.015)):
                _box(b, [(a1 - a0) / 2, sw, pt / 2], [(a0 + a1) / 2, 0, zc], white, mass=0.001)
            for side in (-1, 1):        # dark slot marks (visual)
                g = _box(b, [su, sw, 0.0002], [sk + side * gap, 0, base_h + 0.0005], [0.15, 0.15, 0.15, 1])
                g.contype = 0; g.conaffinity = 0
        g = _box(b, [0.008, 0.010, 0.002], [0.025, 0, top + 0.002], [0.75, 0.05, 0.05, 1], name="strip_switch")
        # charger: 30 mm cube, two blades on its -z face; lying with the blades pointing +x (USB-C port facing the arms)
        c = s.worldbody.add_body(); c.name = "charger"; c.pos = [*self.CHARGER, 0.0155]
        c.quat = [math.cos(-math.pi / 4), 0, math.sin(-math.pi / 4), 0]
        c.add_freejoint().name = "charger_free"
        _box(c, [0.015, 0.015, 0.015], [0, 0, 0], [0.97, 0.97, 0.96, 1], name="charger_body", mass=0.06, friction=[1.0, 0.01, 0.001])
        for side in (-1, 1):
            _box(c, [0.00075, 0.00315, 0.008], [side * gap, 0, -0.015 - 0.008], [0.75, 0.75, 0.72, 1], name=f"blade{side}",
                 mass=0.003, friction=[0.4, 0.01, 0.001])
            st = c.add_site(); st.name = f"blade_tip{side}"; st.pos = [side * gap, 0, -0.031]
        g = _box(c, [0.004, 0.0012, 0.0002], [0, 0, 0.0151], [0.2, 0.2, 0.2, 1]); g.contype = 0; g.conaffinity = 0   # port mark

    def depth(self, sim: Any) -> tuple[float, int | None]:
        sb = sim.data.body("strip"); R = sb.xmat.reshape(3, 3); p0 = sb.xpos
        Rc = sim.data.body("charger").xmat.reshape(3, 3)
        upright = math.degrees(math.acos(float(np.clip(Rc[2, 2], -1, 1)))) < 15     # charger +z (port face) up = blades down
        best, which = 0.0, None
        for k, sk in enumerate(self.SOCKETS):
            ds = []
            for side in (-1, 1):
                tip = R.T @ (sim.data.site(f"blade_tip{side}").xpos - p0)
                inu = min(abs(tip[0] - (sk - self.PRONG_GAP / 2)), abs(tip[0] - (sk + self.PRONG_GAP / 2))) < self.SLOT_U + 0.0005
                inw = abs(tip[1]) < self.SLOT_W + 0.0005
                ds.append((self.TOP - tip[2]) if (inu and inw) else 0.0)
            d = min(ds)
            if upright and d > best:
                best, which = d, k
        return best, which

    def update(self, sim: Any) -> None:
        if sim.steps % 5:
            return
        d, k = self.depth(sim)
        self.best_depth = max(self.best_depth, d)
        if self.first_success_step is None and d >= 0.012 and self._released(sim) and self._home_ok(sim):
            self.first_success_step = int(sim.steps)

    def success(self) -> bool:
        return self.first_success_step is not None

    def details(self) -> dict[str, Any]:
        d, k = self.depth(self.sim) if hasattr(self, "sim") else (0.0, None)
        return {"depth_m": round(d, 4), "socket": k, "best_depth_m": round(self.best_depth, 4), "first_success_step": self.first_success_step}

    def ground_truth(self) -> dict[str, Any]:
        sim = self.sim
        return {n: [float(x) for x in sim.data.body(n).xpos] for n in ("strip", "charger")}


NEW_TASKS = {"cover_blocks": CoverBlocks, "hang_mugs": HangMugs, "pack_toys": PackToys, "plug_charger": PlugCharger}
