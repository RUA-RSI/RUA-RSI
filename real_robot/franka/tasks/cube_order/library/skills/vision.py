"""Pixel-level helpers (numpy only): colour classes, camera projection from an observe() calib, blobs.

Colour rule (read from the real side frame): purple cubes are dark with hue ~245-260 and red/blue ratio ~0.6;
blue cubes have hue ~215 and red/blue ~0.15. So in the blue-violet hue range, r > 0.35*b means purple.
"""
import math
import numpy as np

COLOURS = ("red", "yellow", "green", "blue", "purple")


def hsv(rgb):
    """rgb HxWx3 uint8 -> (hue deg 0..360, sat 0..1, val 0..255) float arrays."""
    a = rgb.astype(np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    mx = a.max(-1)
    mn = a.min(-1)
    d = mx - mn + 1e-6
    h = np.where(mx == r, (60 * (g - b) / d) % 360,
                 np.where(mx == g, 60 * (b - r) / d + 120, 60 * (r - g) / d + 240))
    s = (mx - mn) / (mx + 1e-6)
    return h, s, mx


def colour_masks(rgb):
    """Dict colour -> boolean mask of pixels of that cube colour. Paper, table, shadows and grey/black parts are excluded."""
    a = rgb.astype(np.float32)
    r, b = a[..., 0], a[..., 2]
    h, s, v = hsv(rgb)
    bluish = (h >= 190) & (h < 320)
    return {
        "red": ((h < 18) | (h > 335)) & (s > 0.5) & (v > 50),
        "yellow": (h >= 35) & (h < 72) & (s > 0.45) & (v > 80),
        "green": (h >= 80) & (h < 175) & (s > 0.3) & (v > 25),
        "blue": bluish & (s > 0.5) & (r <= 0.35 * b) & (v > 25),
        "purple": bluish & (s > 0.25) & (r > 0.35 * b) & (v > 15) & (v < 105),  # bluish paper is brighter (v ~130)
    }


def classify_region(rgb, mask):
    """Colour class whose mask covers most pixels of `mask`. Returns (colour or None, count, counts dict)."""
    m = colour_masks(rgb)
    counts = {c: int((m[c] & mask).sum()) for c in COLOURS}
    best = max(counts, key=counts.get)
    return (best if counts[best] > 0 else None), counts[best], counts


def ray_plane(calib, u, v, z):
    """Base-frame point where the ray of pixel (u, v) meets plane z, from an observe() calib (needs pos/rot).
    u, v may be arrays. Returns array (..., 3)."""
    R = np.asarray(calib["rot"], float)
    p = np.asarray(calib["pos"], float)
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    d = np.stack([(u - calib["cx"]) / calib["fx"], -(v - calib["cy"]) / calib["fy"], -np.ones_like(u)], -1) @ R.T
    t = (z - p[2]) / d[..., 2]
    return p + t[..., None] * d


def project(calib, xyz):
    """Base-frame points (..., 3) -> pixels (..., 2) with an observe() calib (needs pos/rot)."""
    R = np.asarray(calib["rot"], float)
    p = np.asarray(calib["pos"], float)
    q = (np.asarray(xyz, float) - p) @ R  # camera frame (MuJoCo: looks along -z)
    zc = -q[..., 2]
    return np.stack([calib["cx"] + calib["fx"] * q[..., 0] / zc, calib["cy"] - calib["fy"] * q[..., 1] / zc], -1)


def label(mask):
    """4-connected component labelling (numpy only). Returns (labels int array, n)."""
    H, W = mask.shape
    lab = np.zeros((H, W), np.int32)
    n = 0
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys, xs):
        if lab[y0, x0]:
            continue
        n += 1
        stack = [(y0, x0)]
        lab[y0, x0] = n
        while stack:
            y, x = stack.pop()
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= yy < H and 0 <= xx < W and mask[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = n
                    stack.append((yy, xx))
    return lab, n


def largest_blob(mask, min_px=10):
    """Mask of the largest connected component (or None if smaller than min_px)."""
    if mask.sum() < min_px:
        return None
    lab, n = label(mask)
    sizes = np.bincount(lab.ravel())[1:]
    k = int(np.argmax(sizes)) + 1
    if sizes[k - 1] < min_px:
        return None
    return lab == k


def erode(mask, it=1):
    m = mask.copy()
    for _ in range(it):
        m = m & np.roll(m, 1, 0) & np.roll(m, -1, 0) & np.roll(m, 1, 1) & np.roll(m, -1, 1)
    return m


def square_yaw(xy):
    """Yaw (rad, in [-pi/4, pi/4)) of a square from 2D points of its footprint: the rotation whose bounding box is
    smallest. Returns (yaw, side_estimate_m)."""
    xy = np.asarray(xy, float)
    xy = xy - xy.mean(0)
    best = (1e9, 0.0, 0.0)
    for deg in np.arange(-45, 45, 1.0):
        a = math.radians(deg)
        c, s = math.cos(a), math.sin(a)
        p = xy @ np.array([[c, -s], [s, c]])
        w = np.percentile(p[:, 0], 97) - np.percentile(p[:, 0], 3)
        h = np.percentile(p[:, 1], 97) - np.percentile(p[:, 1], 3)
        if w * h < best[0]:
            best = (w * h, a, 0.5 * (w + h))
    return best[1], best[2]
