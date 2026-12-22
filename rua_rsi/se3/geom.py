"""Camera geometry without depth, for the SE3 station (the recordings have RGB only).

    ./py -m rua_rsi.se3.geom plane --calib frames/topdown_t0_calib.json --u 320 --v 250 --z 0.06
        world point where the pixel's ray meets the horizontal plane z = 0.06 (e.g. the top of an object of known height)
    ./py -m rua_rsi.se3.geom triangulate --calib frames/topdown_t0_calib.json --uv 227 248 \\
        --calib2 frames/wrist_left_t0_calib.json --uv2 310 280
        3-D point closest to both pixels' rays, and how far apart the rays pass (a large gap = not the same point)
    ./py -m rua_rsi.se3.geom project --calib frames/wrist_left_t0_calib.json --xyz 0.33 -0.01 0.06
        pixel (u, v) and distance of a world point

Calibration files follow rua_rsi.perception: upright image, u = column, v = row; rot is world-from-camera in MuJoCo's
convention (the camera looks along its -z, +y up).
"""

from __future__ import annotations

import argparse
import json
from typing import Any, Sequence

import numpy as np


def ray(calib: dict[str, Any], u: float, v: float) -> tuple[np.ndarray, np.ndarray]:
    """Origin and unit direction (world frame) of the ray through pixel (u, v)."""
    x = (u - calib["cx"]) / calib["fx"]
    y = -(v - calib["cy"]) / calib["fy"]
    d = np.asarray(calib["rot"], dtype=float) @ np.array([x, y, -1.0])
    return np.asarray(calib["pos"], dtype=float), d / np.linalg.norm(d)


def ray_plane(calib: dict[str, Any], u: float, v: float, z: float) -> list[float]:
    o, d = ray(calib, u, v)
    if abs(d[2]) < 1e-9:
        raise ValueError("the ray is parallel to the plane")
    s = (float(z) - o[2]) / d[2]
    if s <= 0:
        raise ValueError("the plane is behind the camera")
    return [float(x) for x in o + s * d]


def triangulate(c1: dict[str, Any], uv1: Sequence[float], c2: dict[str, Any], uv2: Sequence[float]) -> dict[str, Any]:
    o1, d1 = ray(c1, *uv1); o2, d2 = ray(c2, *uv2)
    w0 = o1 - o2; a, b, c = d1 @ d1, d1 @ d2, d2 @ d2; d, e = d1 @ w0, d2 @ w0
    den = a * c - b * b
    if abs(den) < 1e-12:
        raise ValueError("the rays are parallel")
    s, t = (b * e - c * d) / den, (a * e - b * d) / den
    p1, p2 = o1 + s * d1, o2 + t * d2
    return {"xyz": [float(x) for x in (p1 + p2) / 2], "ray_gap_m": round(float(np.linalg.norm(p1 - p2)), 4),
            "dist_cam1_m": round(float(s), 3), "dist_cam2_m": round(float(t), 3)}


def project(calib: dict[str, Any], xyz: Sequence[float]) -> dict[str, float]:
    from ..perception import world_to_pixel
    u, v, dist = world_to_pixel(calib, xyz)
    return {"u": round(u, 1), "v": round(v, 1), "dist_m": round(dist, 4)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m rua_rsi.se3.geom")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plane"); p.add_argument("--calib", required=True); p.add_argument("--u", type=float, required=True)
    p.add_argument("--v", type=float, required=True); p.add_argument("--z", type=float, default=0.0)
    t = sub.add_parser("triangulate"); t.add_argument("--calib", required=True); t.add_argument("--uv", type=float, nargs=2, required=True)
    t.add_argument("--calib2", required=True); t.add_argument("--uv2", type=float, nargs=2, required=True)
    j = sub.add_parser("project"); j.add_argument("--calib", required=True); j.add_argument("--xyz", type=float, nargs=3, required=True)
    a = ap.parse_args(argv)
    load = lambda f: json.load(open(f))
    if a.cmd == "plane":
        print(json.dumps({"xyz": [round(x, 4) for x in ray_plane(load(a.calib), a.u, a.v, a.z)]}))
    elif a.cmd == "triangulate":
        print(json.dumps(triangulate(load(a.calib), a.uv, load(a.calib2), a.uv2)))
    else:
        print(json.dumps(project(load(a.calib), a.xyz)))


if __name__ == "__main__":
    main()
