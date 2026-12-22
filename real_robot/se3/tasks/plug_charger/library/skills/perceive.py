"""Perception helpers: wrist-camera re-measurement with pixel_to_plane (no depth)."""
import math
import numpy as np
from library.skills.motion import safe_move, radial_angle


def look_at(robot, target_xyz, arm, height=0.20, back=0.12, yaw=None):
    """Move `arm` so its wrist camera looks down at target_xyz from about `height` above it and `back` metres
    behind it (towards the arm's base; the wrist camera looks ahead of the fingers). Ends at rest.

    Returns {'move': ..., 'pixel': (u, v, dist) of the target in that wrist camera, 'in_view': bool}.
    Fails if the pose is out of reach (move reached False / planned False): try smaller back or height.
    """
    a = radial_angle(arm, target_xyz)
    p = np.array(target_xyz, dtype=float)
    pos = p + np.array([-back * math.cos(a), -back * math.sin(a), height])
    pos[2] = p[2] + height
    mv = safe_move(robot, pos, arm=arm, yaw=yaw, tilt=0.26)
    cam = "wrist_" + arm
    u, v, d = robot.world_to_pixel(cam, [float(x) for x in target_xyz])
    return {"move": mv, "pixel": (float(u), float(v), float(d)),
            "in_view": bool(0 <= u < 640 and 0 <= v < 360 and d > 0)}


def pixel_xyz(robot, camera, u, v, z):
    """World point of pixel (u, v) of `camera`'s current frame on the plane at height z."""
    return [float(c) for c in robot.pixel_to_plane(camera, float(u), float(v), float(z))]


def bright_blob(robot, camera, u0, v0, radius=40, z=0.0, thresh=None):
    """Find the brightest/whitest compact blob near pixel (u0, v0) in `camera` (from a fresh robot.observe()).

    Whiteness = min(R,G,B) (white plastic is bright in all channels; the beige table is lower in blue).
    Returns {'uv': (u, v) centroid, 'n_px', 'bbox', 'xyz': pixel_to_plane at height z} or {'uv': None} if
    nothing stands out. It can lock onto the power strip or glare: always confirm by eye in the image.
    """
    obs = robot.observe()
    rgb = np.asarray(obs["cameras"][camera]["rgb"]).astype(float)
    H, W = rgb.shape[:2]
    u0, v0 = int(u0), int(v0)
    ua, ub = max(0, u0 - radius), min(W, u0 + radius)
    va, vb = max(0, v0 - radius), min(H, v0 + radius)
    win = rgb[va:vb, ua:ub]
    w = win.min(axis=2)
    if thresh is None:
        thresh = np.median(w) + max(18.0, 2.5 * np.std(w))
    m = w > thresh
    if m.sum() < 6:
        return {"uv": None, "n_px": int(m.sum())}
    vv, uu = np.nonzero(m)
    uc, vc = float(uu.mean() + ua), float(vv.mean() + va)
    out = {"uv": (uc, vc), "n_px": int(m.sum()),
           "bbox": (int(uu.min() + ua), int(vv.min() + va), int(uu.max() + ua), int(vv.max() + va))}
    out["xyz"] = pixel_xyz(robot, camera, uc, vc, z)
    return out
