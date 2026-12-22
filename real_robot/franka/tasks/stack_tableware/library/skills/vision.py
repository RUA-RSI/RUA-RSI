"""Pure-numpy image helpers: colour masks, connected blobs, gripper detection by image difference."""
import math
import numpy as np


def hsv(rgb):
    """rgb uint8 HxWx3 -> (h in degrees 0..360, s 0..1, v 0..1) float arrays."""
    x = rgb.astype(np.float32) / 255.0
    mx = x.max(-1); mn = x.min(-1); d = mx - mn + 1e-6
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60.0
    s = np.where(mx > 0, (mx - mn) / (mx + 1e-6), 0)
    return h, s, mx


def colour_name(rgb_mean):
    """Rough colour name of a mean RGB: teal, orange, yellow, white, green, other."""
    h, s, v = hsv(np.array(rgb_mean, dtype=np.uint8).reshape(1, 1, 3))
    h, s, v = float(h[0, 0]), float(s[0, 0]), float(v[0, 0])
    if s < 0.22:
        return "white/grey"
    if 165 <= h <= 215:
        return "teal"
    if 70 <= h < 165:
        return "green"
    if h < 22 or h >= 330:
        return "orange/red"
    if h < 50:
        return "yellow/amber"
    return "other"


def blobs(mask, min_area=80, step=2):
    """Connected components (4-neighbour) of a boolean mask, computed on a grid subsampled by `step`.

    Returns a list of dicts sorted by area: area_px (full-res estimate), centroid [u, v], bbox [u0, v0, u1, v1],
    top [u, v] (smallest v), bottom [u, v] (largest v), left, right, pixels (N x 2 array of [u, v])."""
    m = mask[::step, ::step]
    H, W = m.shape
    lab = np.zeros((H, W), np.int32)
    out = []
    cur = 0
    ys, xs = np.nonzero(m)
    for y0, x0 in zip(ys, xs):
        if lab[y0, x0]:
            continue
        cur += 1
        stack = [(y0, x0)]; lab[y0, x0] = cur; pts = []
        while stack:
            y, x = stack.pop(); pts.append((x, y))
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= yy < H and 0 <= xx < W and m[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = cur; stack.append((yy, xx))
        p = np.array(pts, float) * step
        if len(p) * step * step < min_area:
            continue
        u, v = p[:, 0], p[:, 1]
        out.append({"area_px": int(len(p) * step * step), "centroid": [float(u.mean()), float(v.mean())],
                    "bbox": [float(u.min()), float(v.min()), float(u.max()), float(v.max())],
                    "top": p[v.argmin()].tolist(), "bottom": [float(np.median(u[v >= v.max() - step])), float(v.max())],
                    "left": p[u.argmin()].tolist(), "right": p[u.argmax()].tolist(), "pixels": p})
    out.sort(key=lambda b: -b["area_px"])
    return out


def coloured_mask(rgb, s_min=0.30, v_min=0.12):
    """Pixels clearly more saturated than the light table (teal, orange, yellow tableware). White/grey objects are
    NOT found by this mask: they look like the table; find them by eye and pass their pixels."""
    h, s, v = hsv(rgb)
    return (s > s_min) & (v > v_min)


def gripper_pixel(rgb_before, rgb_after, diff_min=40, region=None):
    """Where the fingertips appeared between two images of the same fixed camera.

    Pixels that changed (sum |diff| > diff_min) AND are green (fin-ray pads) or yellow (mounts) in `rgb_after`.
    Returns {"uv": [u, v] = midway between the two fingertips at their lowest image row (the tip ends), "n", "centroid"}.
    Fails (uv None / small n) if the fingers are hidden or did not move."""
    d = np.abs(rgb_after.astype(int) - rgb_before.astype(int)).sum(-1) > diff_min
    h, s, v = hsv(rgb_after)
    green = (h > 70) & (h < 165) & (s > 0.30) & (v > 0.15)
    m = d & green
    if region is not None:
        u0, v0, u1, v1 = region
        r = np.zeros_like(m); r[int(v0):int(v1), int(u0):int(u1)] = True; m &= r
    bl = blobs(m, min_area=20, step=1)
    if not bl:
        return {"uv": None, "n": 0, "lowest": None}
    keep = [b for b in bl if b["area_px"] >= 60][:4]       # the two fingers (maybe split by occluders)
    p = np.concatenate([b["pixels"] for b in keep])
    # The two fingertips: in a band of rows above the lowest green row, split the pixels by the largest gap in u
    # (at yaw = pi/2 the fingers stand side by side in the side image, tips pointing down).
    out = {"n": int(len(p)), "centroid": [float(p[:, 0].mean()), float(p[:, 1].mean())], "uv": None, "two_fingers": False}
    vmax = p[:, 1].max()
    for band in (12, 25, 45):
        q = p[p[:, 1] >= vmax - band]
        us = np.sort(np.unique(q[:, 0]))
        gaps = np.diff(us)
        if len(gaps) and gaps.max() >= 8:
            cut = us[gaps.argmax()]
            tips = []
            for f in (q[q[:, 0] <= cut], q[q[:, 0] > cut]):
                vm = f[:, 1].max()
                tips.append([float(f[f[:, 1] >= vm - 2, 0].mean()), float(vm)])
            if abs(tips[0][1] - tips[1][1]) < 20:
                out.update({"uv": [(tips[0][0] + tips[1][0]) / 2, (tips[0][1] + tips[1][1]) / 2],
                            "two_fingers": True, "tips": tips})
                break
    return out
