"""Image helpers (numpy only). All images are HxWx3 uint8 RGB from robot.observe(); u = column, v = row."""
import math
import numpy as np


def green_mask(rgb, ratio=1.6, min_g=50):
    """Saturated green (the UMI fingertip pads): g > ratio * r and g > ratio * b. Pale greens (the napa cabbage,
    g/b ~ 1.3) are excluded. Returns HxW bool."""
    a = rgb.astype(np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    return (g > min_g) & (g > ratio * r) & (g > ratio * b)


def changed_mask(rgb_a, rgb_b, thr=40):
    """Pixels whose summed absolute RGB difference exceeds thr."""
    return np.abs(rgb_a.astype(np.int16) - rgb_b.astype(np.int16)).sum(axis=2) > thr


def dilate(mask, r=1):
    """Binary dilation with a (2r+1)^2 square."""
    out = mask.copy()
    h, w = mask.shape
    for dv in range(-r, r + 1):
        for du in range(-r, r + 1):
            if dv == 0 and du == 0:
                continue
            sh = np.zeros_like(mask)
            sh[max(dv, 0):h + min(dv, 0), max(du, 0):w + min(du, 0)] = \
                mask[max(-dv, 0):h + min(-dv, 0), max(-du, 0):w + min(-du, 0)]
            out |= sh
    return out


def disk(shape, uv, r):
    """HxW bool disk of radius r pixels around (u, v)."""
    vv, uu = np.mgrid[0:shape[0], 0:shape[1]]
    return (uu - uv[0]) ** 2 + (vv - uv[1]) ** 2 <= r * r


def grow_region(mask, seed_uv, max_iter=400, max_radius=None):
    """Connected component of `mask` containing (or nearest to) seed pixel (u, v), limited to max_radius pixels around
    the seed if given (stops leaking into a touching neighbour of similar colour). Returns HxW bool (may be empty)."""
    if max_radius is not None:
        mask = mask & disk(mask.shape, seed_uv, max_radius)
    h, w = mask.shape
    u, v = int(round(seed_uv[0])), int(round(seed_uv[1]))
    u, v = min(max(u, 0), w - 1), min(max(v, 0), h - 1)
    if not mask[v, u]:
        vs, us = np.nonzero(mask)
        if len(us) == 0:
            return np.zeros_like(mask)
        k = np.argmin((us - u) ** 2 + (vs - v) ** 2)
        if (us[k] - u) ** 2 + (vs[k] - v) ** 2 > 25 ** 2:
            return np.zeros_like(mask)
        u, v = us[k], vs[k]
    reg = np.zeros_like(mask)
    reg[v, u] = True
    for _ in range(max_iter):
        nxt = dilate(reg, 2) & mask
        if nxt.sum() == reg.sum():
            break
        reg = nxt
    return reg


def color_distance_mask(rgb, ref_rgb, tol=45):
    """Pixels whose RGB is within Euclidean distance tol of ref_rgb (normalised for brightness a little)."""
    a = rgb.astype(np.float32)
    ref = np.asarray(ref_rgb, np.float32)
    # chromaticity distance + brightness distance (brightness weighted less: shading on round toys)
    s = a.sum(axis=2, keepdims=True) + 1.0
    chrom = a / s * 255.0
    rs = ref.sum() + 1.0
    rchrom = ref / rs * 255.0
    dc = np.sqrt(((chrom - rchrom) ** 2).sum(axis=2))
    db = np.abs(s[..., 0] - rs) / 3.0
    return (dc + 0.1 * db) < tol


def seed_color(rgb, u, v, r=3):
    """Median RGB of the (2r+1)^2 patch around (u, v)."""
    h, w = rgb.shape[:2]
    u, v = int(round(u)), int(round(v))
    p = rgb[max(v - r, 0):min(v + r + 1, h), max(u - r, 0):min(u + r + 1, w)].reshape(-1, 3)
    return np.median(p, axis=0)


def blob_stats(mask):
    """Pixel statistics of a bool mask: {'n', 'u', 'v' (centroid), 'umin','umax','vmin','vmax'} or None if empty."""
    vs, us = np.nonzero(mask)
    if len(us) == 0:
        return None
    return {"n": int(len(us)), "u": float(us.mean()), "v": float(vs.mean()),
            "umin": int(us.min()), "umax": int(us.max()), "vmin": int(vs.min()), "vmax": int(vs.max())}
