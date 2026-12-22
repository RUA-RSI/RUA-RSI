"""Small image / geometry helpers (numpy only). No robot motion here."""
import math
import numpy as np


def rgb_int(img):
    return np.asarray(img).astype(np.int32)


def red_mask(img):
    """Pixels of a saturated red object (the die). Excludes orange/yellow/pink, which have more green."""
    a = rgb_int(img)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return (r > 120) & (r > 2.2 * g) & (r > 2.2 * b) & (g < 110)


def green_mask(img):
    """Pixels of the green fin-ray fingertips. Teal (g~b) is excluded."""
    a = rgb_int(img)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return (g > r + 30) & (g > b + 30) & (g > 60)


def table_mask(img):
    """Light, low-saturation pixels (the wooden table top)."""
    a = rgb_int(img)
    mx, mn = a.max(axis=2), a.min(axis=2)
    return (mx > 150) & ((mx - mn) < 70)


def components(mask, min_px=30, step=2):
    """Connected components (4-neighbour) of a boolean mask, computed on a `step`-downsampled grid.
    Returns a list of dicts {n, u, v, us, vs} (us/vs full-resolution pixel coordinates), largest first."""
    m = np.asarray(mask)[::step, ::step]
    H, W = m.shape
    lab = np.zeros((H, W), np.int32)
    out = []
    cur = 0
    ys, xs = np.nonzero(m)
    for y0, x0 in zip(ys, xs):
        if lab[y0, x0]:
            continue
        cur += 1
        stack = [(y0, x0)]
        lab[y0, x0] = cur
        pv, pu = [], []
        while stack:
            y, x = stack.pop()
            pv.append(y); pu.append(x)
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= yy < H and 0 <= xx < W and m[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = cur
                    stack.append((yy, xx))
        if len(pv) * step * step >= min_px:
            us = np.array(pu) * step; vs = np.array(pv) * step
            out.append({"n": len(pv) * step * step, "u": float(us.mean()), "v": float(vs.mean()), "us": us, "vs": vs})
    out.sort(key=lambda c: -c["n"])
    return out


def ray(calib, u, v):
    """Base-frame camera origin and unit ray direction through pixel (u, v) (MuJoCo convention: looks along -z, +y up)."""
    R = np.array(calib["rot"], float)
    d_cam = np.array([(u - calib["cx"]) / calib["fx"], -(v - calib["cy"]) / calib["fy"], -1.0])
    d = R @ d_cam
    return np.array(calib["pos"], float), d / np.linalg.norm(d)


def plane_points(calib, us, vs, z):
    """Intersect the rays of many pixels with the plane at height z. Returns an (N, 2) array of x, y."""
    R = np.array(calib["rot"], float)
    p = np.array(calib["pos"], float)
    d = np.stack([(np.asarray(us) - calib["cx"]) / calib["fx"], -(np.asarray(vs) - calib["cy"]) / calib["fy"],
                  -np.ones(len(us))], axis=1) @ R.T
    t = (z - p[2]) / d[:, 2]
    return p[:2] + d[:, :2] * t[:, None]


def square_yaw(xy):
    """Rotation (rad, in [0, pi/2)) of the minimum-area bounding square of 2-D points, and its side lengths."""
    xy = np.asarray(xy, float)
    best = None
    for k in range(90):
        a = math.radians(k)
        c, s = math.cos(a), math.sin(a)
        p = xy @ np.array([[c, -s], [s, c]])
        ext = p.max(0) - p.min(0)
        area = ext[0] * ext[1]
        if best is None or area < best[0]:
            best = (area, a, ext)
    return best[1], best[2]


def euler_to_R(rx, ry, rz):
    """Extrinsic xyz Euler (= R = Rz Ry Rx) to a rotation matrix."""
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def R_to_euler(R):
    """Inverse of euler_to_R."""
    R = np.asarray(R, float)
    ry = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    rx = math.atan2(R[2, 1], R[2, 2])
    rz = math.atan2(R[1, 0], R[0, 0])
    return rx, ry, rz
