"""Camera geometry for the Franka station (RGB only: no depth in the frames).

    ./py -m rua_rsi.franka.geom plane --calib cal.json --u 480 --v 300 --z 0.0          # pixel ray meets the plane z
    ./py -m rua_rsi.franka.geom project --calib cal.json --xyz 0.5 0.1 0.02            # world point -> pixel
    ./py -m rua_rsi.franka.geom triangulate --calib a.json --uv 400 300 --calib2 b.json --uv2 500 260
    ./py -m rua_rsi.franka.geom lookat --eye 1.2 0 0.8 --target 0.5 0 0 [--roll-deg 0]  # rotation of a camera looking at a point
    ./py -m rua_rsi.franka.geom fit-pose --camera side --points pts.json [--guess cameras.json]
        camera pose from >= 4 pixel <-> world correspondences (pts.json: [{"uv": [u, v], "xyz": [x, y, z]}, ...])

A calibration file holds the intrinsics (``fx fy cx cy width height``) and, when known, ``pos`` and ``rot`` (base-from-
camera, MuJoCo convention: the camera looks along -z, +y is image up). ``frames/<camera>_t0_calib.json`` has the
intrinsics; the poses are what you estimate (``cameras.json``).
"""

from __future__ import annotations

import argparse
import json
import math
from typing import Any, Sequence

import numpy as np

from ..se3.geom import ray_plane, triangulate
from . import station


def _project(intr: dict[str, float], pos: np.ndarray, R: np.ndarray, X: np.ndarray) -> np.ndarray:
    pc = (X - pos) @ R            # camera coordinates (rows)
    d = -pc[:, 2]
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    u = intr["cx"] + intr["fx"] * pc[:, 0] / d
    v = intr["cy"] - intr["fy"] * pc[:, 1] / d
    return np.stack([u, v], axis=1), d


def _rodrigues(w: np.ndarray) -> np.ndarray:
    th = float(np.linalg.norm(w))
    if th < 1e-12:
        return np.eye(3)
    k = w / th
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def fit_pose(intr: dict[str, float], uv: Sequence[Sequence[float]], xyz: Sequence[Sequence[float]],
             guess: dict[str, Any] | None = None, iters: int = 60) -> dict[str, Any]:
    """Camera pose (pos, rot in MuJoCo convention) that best projects the world points ``xyz`` onto the pixels ``uv``.
    Needs >= 4 points, not all on one line; more points spread over the image give a better pose. Returns the pose and
    the reprojection error in pixels (rms and worst point)."""
    U = np.asarray(uv, dtype=float).reshape(-1, 2)
    X = np.asarray(xyz, dtype=float).reshape(-1, 3)
    if len(U) < 4:
        raise ValueError("fit_pose needs at least 4 point pairs")
    c = X.mean(axis=0)
    inits = []
    if guess and guess.get("pos") is not None:
        inits.append((np.asarray(station.pose_pos(guess)), station.pose_rot(guess)))
    for el in (35.0, 60.0, 80.0):
        for az in range(0, 360, 30):
            for dist in (0.8, 1.4):
                a, e = math.radians(az), math.radians(el)
                eye = c + dist * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
                for roll in (0.0, 90.0, 180.0, 270.0):
                    inits.append((eye, station.look_at(eye, c, roll)))
    best = None
    for pos0, R0 in inits:
        pos, R = pos0.copy(), R0.copy()
        lam = 1e-2
        uvp, d = _project(intr, pos, R, X)
        if np.any(d <= 0):
            continue
        err = float(np.sum((uvp - U) ** 2))
        for _ in range(iters):
            # numerical Jacobian over 3 translation + 3 rotation (left-multiplied small rotation)
            J = np.zeros((2 * len(U), 6))
            base = (uvp - U).reshape(-1)
            for k in range(6):
                dp, dw = np.zeros(3), np.zeros(3)
                (dp if k < 3 else dw)[k % 3] = 1e-5
                u2, _ = _project(intr, pos + dp, _rodrigues(dw) @ R, X)
                J[:, k] = ((u2 - U).reshape(-1) - base) / 1e-5
            H = J.T @ J
            step = -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), J.T @ base)
            pos2, R2 = pos + step[:3], _rodrigues(step[3:]) @ R
            u2, d2 = _project(intr, pos2, R2, X)
            e2 = float(np.sum((u2 - U) ** 2)) if np.all(d2 > 0) else float("inf")
            if e2 < err:
                pos, R, uvp, err, lam = pos2, R2, u2, e2, max(lam / 3, 1e-7)
                if np.linalg.norm(step) < 1e-9:
                    break
            else:
                lam *= 5
                if lam > 1e6:
                    break
        if best is None or err < best[0]:
            best = (err, pos, R, uvp)
        if guess is None and best[0] / len(U) < 0.25:   # good enough (sub-pixel)
            break
    if best is None:
        raise ValueError("no camera pose sees all the points in front of it")
    err, pos, R, uvp = best
    res = np.linalg.norm(uvp - U, axis=1)
    u_, _, vt = np.linalg.svd(R)
    R = u_ @ vt
    return {"pos": [round(float(x), 5) for x in pos], "rot": [[round(float(x), 6) for x in row] for row in R],
            "rms_px": round(float(np.sqrt(np.mean(res ** 2))), 2), "max_px": round(float(res.max()), 2), "n_points": int(len(U)),
            "per_point_px": [round(float(x), 2) for x in res]}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m rua_rsi.franka.geom")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plane"); p.add_argument("--calib", required=True); p.add_argument("--u", type=float, required=True)
    p.add_argument("--v", type=float, required=True); p.add_argument("--z", type=float, default=0.0)
    t = sub.add_parser("triangulate"); t.add_argument("--calib", required=True); t.add_argument("--uv", type=float, nargs=2, required=True)
    t.add_argument("--calib2", required=True); t.add_argument("--uv2", type=float, nargs=2, required=True)
    j = sub.add_parser("project"); j.add_argument("--calib", required=True); j.add_argument("--xyz", type=float, nargs=3, required=True)
    la = sub.add_parser("lookat"); la.add_argument("--eye", type=float, nargs=3, required=True)
    la.add_argument("--target", type=float, nargs=3, required=True); la.add_argument("--roll-deg", type=float, default=0.0)
    f = sub.add_parser("fit-pose"); f.add_argument("--camera", default="side"); f.add_argument("--points", required=True)
    f.add_argument("--guess"); f.add_argument("--calib", help="intrinsics file (default: the station's for --camera)")
    a = ap.parse_args(argv)
    load = lambda fn: json.load(open(fn))
    if a.cmd == "plane":
        print(json.dumps({"xyz": [round(x, 4) for x in ray_plane(load(a.calib), a.u, a.v, a.z)]}))
    elif a.cmd == "triangulate":
        print(json.dumps(triangulate(load(a.calib), a.uv, load(a.calib2), a.uv2)))
    elif a.cmd == "project":
        from ..perception import world_to_pixel
        u, v, d = world_to_pixel(load(a.calib), a.xyz)
        print(json.dumps({"u": round(u, 1), "v": round(v, 1), "dist_m": round(d, 4)}))
    elif a.cmd == "lookat":
        print(json.dumps({"pos": a.eye, "rot": station.look_at(a.eye, a.target, a.roll_deg).round(6).tolist()}))
    else:
        intr = load(a.calib) if a.calib else station.intrinsics(station.load_config(), a.camera)
        pts = load(a.points)
        guess = None
        if a.guess:
            g = load(a.guess)
            guess = g.get(a.camera, g) if isinstance(g, dict) else None
        print(json.dumps(fit_pose(intr, [p["uv"] for p in pts], [p["xyz"] for p in pts], guess), indent=1))


if __name__ == "__main__":
    main()
