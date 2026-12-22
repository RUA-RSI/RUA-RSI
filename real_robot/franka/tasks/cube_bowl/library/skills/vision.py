"""Colour segmentation, blobs and camera geometry (numpy only).

Colour classes are defined by simple chromaticity ratios measured on the real side-camera frame
(table ~ (152,146,138), red cube ~ (135,27,25), orange-red bowl ~ (127,55,37), yellow cube ~ (166,145,57),
orange-yellow bowl ~ (151,104,55), dark-green cube ~ (12,55,42), teal bowl ~ (12,75,82),
finger pads (bright green) ~ (4,82,37), finger mounts (yellow) ~ (120,103,4)).
"""
import math
import numpy as np


def _feat(rgb):
    f = rgb.astype(np.float32)
    R, G, B = f[..., 0] + 1.0, f[..., 1] + 1.0, f[..., 2] + 1.0
    mx = np.maximum(np.maximum(R, G), B)
    mn = np.minimum(np.minimum(R, G), B)
    sat = (mx - mn) / mx
    return R, G, B, sat


def class_masks(rgb):
    """Boolean masks (HxW) for every colour class.

    Returns dict with keys: red, orange_red, yellow, orange_yellow, dark_green, teal, finger_green, finger_yellow.
    Cubes and bowls of similar hue are told apart by G/R (red cube < 0.27 < orange-red bowl, plus B/R < 0.28; the shaded bowl interior is close, so cubes are
    found by blob size and erosion) and
    (yellow cube G/R > 0.8 > orange-yellow bowl), dark-green cube (G/B 1.1..1.8) vs teal (G/B < 1.08) vs finger (G/B > 1.8).
    Blob size separates cubes from bowls afterwards.
    """
    R, G, B, sat = _feat(rgb)
    gr, br, gb = G / R, B / R, G / B
    m = {}
    warm = (sat > 0.45) & (R > 60) & (R >= G) & (R > B)
    m["red"] = warm & (gr < 0.27) & (br < 0.28)
    m["orange_red"] = warm & (gr >= 0.27) & (gr < 0.58) & (br < 0.45)
    m["orange_yellow"] = warm & (gr >= 0.58) & (gr < 0.79) & (br < 0.55)
    m["yellow"] = warm & (gr >= 0.79) & (br >= 0.15) & (br < 0.6)
    m["finger_yellow"] = (sat > 0.6) & (R > 60) & (gr >= 0.7) & (br < 0.15)
    cool = (sat > 0.4) & (G > R * 2.0) & (G > 25)
    m["dark_green"] = cool & (gb >= 1.08) & (gb < 1.8) & (G < 110)
    m["teal"] = cool & (gb < 1.08) & (B > 1.5 * R)
    m["finger_green"] = cool & (gb >= 1.8)
    return m


def components(mask, min_area=30, max_area=None):
    """Connected components (4-neighbour) of a boolean mask.

    Returns a list of dicts {area, u, v (centroid), us, vs (pixel arrays), bbox (u0,v0,u1,v1)}, largest first.
    """
    H, W = mask.shape
    lab = np.zeros(mask.shape, np.int32)
    ys, xs = np.nonzero(mask)
    out = []
    cur = 0
    for y0, x0 in zip(ys.tolist(), xs.tolist()):
        if lab[y0, x0]:
            continue
        cur += 1
        stack = [(y0, x0)]
        lab[y0, x0] = cur
        py, px = [], []
        while stack:
            y, x = stack.pop()
            py.append(y)
            px.append(x)
            if y > 0 and mask[y - 1, x] and not lab[y - 1, x]:
                lab[y - 1, x] = cur; stack.append((y - 1, x))
            if y < H - 1 and mask[y + 1, x] and not lab[y + 1, x]:
                lab[y + 1, x] = cur; stack.append((y + 1, x))
            if x > 0 and mask[y, x - 1] and not lab[y, x - 1]:
                lab[y, x - 1] = cur; stack.append((y, x - 1))
            if x < W - 1 and mask[y, x + 1] and not lab[y, x + 1]:
                lab[y, x + 1] = cur; stack.append((y, x + 1))
        a = len(py)
        if a < min_area or (max_area is not None and a > max_area):
            continue
        us = np.array(px, float)
        vs = np.array(py, float)
        out.append({"area": a, "u": float(us.mean()), "v": float(vs.mean()), "us": us, "vs": vs,
                    "bbox": (int(us.min()), int(vs.min()), int(us.max()), int(vs.max()))})
    out.sort(key=lambda c: -c["area"])
    return out


def erode(mask, r=1):
    """Binary erosion with a (2r+1) square (removes thin edge pixels)."""
    m = mask.copy()
    for _ in range(r):
        n = m.copy()
        n[1:, :] &= m[:-1, :]
        n[:-1, :] &= m[1:, :]
        n[:, 1:] &= m[:, :-1]
        n[:, :-1] &= m[:, 1:]
        m = n
    return m


def ray_plane(calib, u, v, z):
    """Base-frame point(s) where pixel ray(s) (u, v arrays ok) of a posed camera meet plane z. None if no pose."""
    if calib.get("pos") is None:
        return None
    pos = np.asarray(calib["pos"], float)
    R = np.asarray(calib["rot"], float)
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    d = np.stack([(u - calib["cx"]) / calib["fx"], -(v - calib["cy"]) / calib["fy"], -np.ones_like(u)], -1)
    d = d @ R.T
    s = (z - pos[2]) / d[..., 2]
    return pos + s[..., None] * d


def project(calib, xyz):
    """Pixel (u, v) of base-frame point xyz in a posed camera."""
    pos = np.asarray(calib["pos"], float)
    R = np.asarray(calib["rot"], float)
    c = R.T @ (np.asarray(xyz, float) - pos)
    return (calib["cx"] + calib["fx"] * c[0] / -c[2], calib["cy"] - calib["fy"] * c[1] / -c[2])


def square_yaw(px, py):
    """Orientation (rad, in [-pi/4, pi/4)) of a square-ish point cloud in the table plane, by minimum-area box."""
    px = np.asarray(px, float) - np.mean(px)
    py = np.asarray(py, float) - np.mean(py)
    best = (1e9, 0.0)
    for deg in range(-45, 45, 2):
        a = math.radians(deg)
        c, s = math.cos(a), math.sin(a)
        xr = c * px + s * py
        yr = -s * px + c * py
        area = (xr.max() - xr.min()) * (yr.max() - yr.min())
        if area < best[0]:
            best = (area, a)
    return best[1]
