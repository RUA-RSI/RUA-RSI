"""Camera geometry shared by the real benchmark, the agent's own world, and the agent's scripts.

Conventions (all images are stored UPRIGHT, row 0 at the top):
  * pixel ``(u, v)``: ``u`` = column (to the right), ``v`` = row (downward).
  * calibration dict: ``width``, ``height``, ``fovy_deg``, ``fx``, ``fy``, ``cx``, ``cy``,
    ``pos`` (camera position in world, metres) and ``rot`` (3x3 world-from-camera rotation in the
    MuJoCo camera convention: camera looks along its -z axis, +y is image-up, +x is image-right).
  * depth maps are metric distance along the optical axis (metres), same pixel grid as the RGB.

Command line (usable by the agent inside its workspace)::

    python -m rua_rsi.perception pixel-to-world --depth frames/agentview_t0_depth.npy \
        --calib frames/agentview_t0_calib.json --u 120 --v 140
    python -m rua_rsi.perception world-to-pixel --calib frames/agentview_t0_calib.json --xyz 0.1 0.0 0.9
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np


def intrinsics(width: int, height: int, fovy_deg: float) -> dict[str, float]:
    f = 0.5 * height / math.tan(math.radians(fovy_deg) / 2.0)
    return {"fx": f, "fy": f, "cx": (width - 1) / 2.0, "cy": (height - 1) / 2.0}


def make_calib(width: int, height: int, fovy_deg: float, pos: Sequence[float], rot: Any) -> dict[str, Any]:
    calib = {"width": int(width), "height": int(height), "fovy_deg": float(fovy_deg)}
    calib.update(intrinsics(width, height, fovy_deg))
    calib["pos"] = [float(x) for x in np.asarray(pos).reshape(3)]
    calib["rot"] = np.asarray(rot, dtype=float).reshape(3, 3).tolist()
    calib["convention"] = (
        "upright image, u=column right, v=row down; rot is world-from-camera (MuJoCo: camera looks "
        "along -z, +y up); depth = metres along the optical axis"
    )
    return calib


def pixel_to_world(calib: dict[str, Any], u: float, v: float, depth_m: float) -> np.ndarray:
    """Back-project an upright pixel with metric depth to a world point."""
    x = (u - calib["cx"]) / calib["fx"]
    y = -(v - calib["cy"]) / calib["fy"]
    p_cam = np.array([x * depth_m, y * depth_m, -depth_m])
    return np.asarray(calib["pos"]) + np.asarray(calib["rot"]) @ p_cam


def world_to_pixel(calib: dict[str, Any], xyz: Sequence[float]) -> tuple[float, float, float]:
    """Project a world point; returns (u, v, depth). depth <= 0 means behind the camera."""
    p_cam = np.asarray(calib["rot"]).T @ (np.asarray(xyz, dtype=float) - np.asarray(calib["pos"]))
    depth = -p_cam[2]
    if depth <= 1e-9:
        return float("nan"), float("nan"), float(depth)
    u = calib["cx"] + calib["fx"] * p_cam[0] / depth
    v = calib["cy"] - calib["fy"] * p_cam[1] / depth
    return float(u), float(v), float(depth)


def depth_at(depth: np.ndarray, u: float, v: float, window: int = 2) -> float:
    """Median depth in a small window (robust to edges and holes)."""
    h, w = depth.shape[:2]
    ui, vi = int(round(u)), int(round(v))
    patch = depth[max(0, vi - window): min(h, vi + window + 1), max(0, ui - window): min(w, ui + window + 1)]
    vals = patch[np.isfinite(patch) & (patch > 0)]
    if vals.size == 0:
        raise ValueError(f"no valid depth near pixel ({u}, {v})")
    return float(np.median(vals))


def pixel_to_world_from_maps(calib: dict[str, Any], depth: np.ndarray, u: float, v: float, window: int = 2) -> np.ndarray:
    return pixel_to_world(calib, u, v, depth_at(depth, u, v, window))


def point_cloud(calib: dict[str, Any], depth: np.ndarray, stride: int = 4) -> np.ndarray:
    """(N, 3) world points for every ``stride``-th pixel with valid depth.

    Accepts ``(calib, depth)`` or ``(depth, calib)``: in round 1 several agents tried the second order first.
    """
    if isinstance(calib, np.ndarray) and isinstance(depth, dict):
        calib, depth = depth, calib
    depth = np.asarray(depth).squeeze()
    h, w = depth.shape[:2]
    vs, us = np.mgrid[0:h:stride, 0:w:stride]
    d = depth[vs, us]
    ok = np.isfinite(d) & (d > 0)
    us, vs, d = us[ok], vs[ok], d[ok]
    x = (us - calib["cx"]) / calib["fx"] * d
    y = -(vs - calib["cy"]) / calib["fy"] * d
    p_cam = np.stack([x, y, -d], axis=1)
    return p_cam @ np.asarray(calib["rot"]).T + np.asarray(calib["pos"])


def _main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="python -m rua_rsi.perception")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("pixel-to-world", help="pixel (u=column, v=row) + depth map -> world xyz")
    a.add_argument("--depth", required=True)
    a.add_argument("--calib", required=True)
    a.add_argument("--u", type=float, required=True)
    a.add_argument("--v", type=float, required=True)
    a.add_argument("--window", type=int, default=2)
    b = sub.add_parser("world-to-pixel", help="world xyz -> pixel (u, v) and depth")
    b.add_argument("--calib", required=True)
    b.add_argument("--xyz", type=float, nargs=3, required=True)
    args = ap.parse_args(argv)
    calib = json.loads(Path(args.calib).read_text())
    from .toollog import log_tool

    log_tool("perception:" + args.cmd)
    if args.cmd == "pixel-to-world":
        depth = np.load(args.depth)
        p = pixel_to_world_from_maps(calib, depth, args.u, args.v, args.window)
        print(json.dumps({"xyz": [round(float(x), 4) for x in p]}))
    else:
        u, v, d = world_to_pixel(calib, args.xyz)
        print(json.dumps({"u": round(u, 1), "v": round(v, 1), "depth": round(d, 4)}))


if __name__ == "__main__":
    _main()
