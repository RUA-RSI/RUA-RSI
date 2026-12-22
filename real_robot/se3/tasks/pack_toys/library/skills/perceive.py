"""Perception without depth: colour masks in a camera image, rays onto a horizontal plane.

All functions take the `robot` handle; images and calibration come from `robot.observe()` (never from files).
"""
import math
import numpy as np


def _ray_plane(calib, u, v, z):
    """Vectorised pixel -> world point on plane height z, from a calib dict (world-from-camera rot, cam looks -z)."""
    u = np.asarray(u, float)
    v = np.asarray(v, float)
    d = np.stack([(u - calib["cx"]) / calib["fx"], -(v - calib["cy"]) / calib["fy"], -np.ones_like(u)], -1)
    R = np.asarray(calib["rot"], float)
    w = d @ R.T
    o = np.asarray(calib["pos"], float)
    t = (z - o[2]) / w[..., 2]
    return o + t[..., None] * w


def _hsv(rgb):
    x = rgb.astype(float) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx = x.max(-1)
    mn = x.min(-1)
    d = mx - mn + 1e-9
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60.0
    s = np.where(mx > 0, d / (mx + 1e-9), 0)
    return h, s, mx


def color_mask(rgb, kind):
    """Boolean mask of pixels of a colour class.

    kind: 'red' (shoe, hammer handle), 'orange' (toy car), 'lightblue' (toothbrush), 'dark' (black rubber grip),
    'cardboard' (box). Thresholds are loose; always check the returned pixel count / centroid against the image.
    """
    h, s, v = _hsv(rgb)
    if kind == "red":
        return ((h < 12) | (h > 340)) & (s > 0.55) & (v > 0.30)
    if kind == "orange":
        return (h >= 18) & (h < 45) & (s > 0.55) & (v > 0.45)
    if kind == "lightblue":
        return (h > 180) & (h < 215) & (s > 0.25) & (v > 0.55)
    if kind == "dark":
        return (v < 0.25)
    if kind == "cardboard":
        return (h > 20) & (h < 45) & (s > 0.2) & (s < 0.55) & (v > 0.35)
    raise ValueError("unknown colour kind %r" % kind)


def measure_blob(robot, camera, kind, z, roi=None, min_pixels=40):
    """Find the largest blob of colour `kind` in `camera` (optionally inside roi=(u0,v0,u1,v1)) and measure it.

    Every blob pixel is projected onto the horizontal plane at height `z` (the height of the visible top of the
    object, metres). Returns dict: ok, n_pixels, centroid_px (u,v), xyz (world centroid on plane z), axis_angle
    (rad, world direction of the long axis, in (-pi/2, pi/2]), length_m / width_m (extent along / across the axis),
    end_a / end_b (world xy of the two ends of the long axis; end_a is the end with larger x), extent_px.
    Fails (ok False) when fewer than min_pixels match: wrong colour, object out of view or occluded by the fingers.
    A wrong `z` scales the result toward / away from the camera; the wrist cameras are exact, the topdown is not.
    """
    obs = robot.observe()
    cam = obs["cameras"][camera]
    rgb = cam["rgb"]
    m = color_mask(rgb, kind)
    if roi is not None:
        u0, v0, u1, v1 = [int(a) for a in roi]
        keep = np.zeros_like(m)
        keep[max(v0, 0):v1, max(u0, 0):u1] = True
        m = m & keep
    vv, uu = np.nonzero(m)
    out = {"ok": False, "n_pixels": int(len(uu)), "camera": camera, "kind": kind}
    if len(uu) < min_pixels:
        return out
    # keep the largest connected-ish cluster: crude 2-pass on a coarse grid
    uu, vv = _largest_cluster(uu, vv, m.shape)
    if len(uu) < min_pixels:
        out["n_pixels"] = int(len(uu))
        return out
    P = _ray_plane(cam["calib"], uu, vv, z)[:, :2]
    c = P.mean(0)
    C = np.cov((P - c).T)
    w, V = np.linalg.eigh(C)
    ax = V[:, 1]
    proj = (P - c) @ ax
    perp = (P - c) @ np.array([-ax[1], ax[0]])
    lo, hi = np.percentile(proj, 1), np.percentile(proj, 99)
    ea = c + ax * hi
    eb = c + ax * lo
    if ea[0] < eb[0]:
        ea, eb = eb, ea
    ang = math.atan2(ax[1], ax[0])
    if ang > math.pi / 2:
        ang -= math.pi
    if ang <= -math.pi / 2:
        ang += math.pi
    out.update({
        "ok": True, "n_pixels": int(len(uu)),
        "centroid_px": [float(uu.mean()), float(vv.mean())],
        "bbox_px": [int(uu.min()), int(vv.min()), int(uu.max()), int(vv.max())],
        "xyz": [float(c[0]), float(c[1]), float(z)],
        "center_xy_extent": [float((c + ax * (hi + lo) / 2)[0]), float((c + ax * (hi + lo) / 2)[1])],
        "axis_angle": float(ang),
        "length_m": float(hi - lo),
        "width_m": float(np.percentile(perp, 99) - np.percentile(perp, 1)),
        "end_a": [float(ea[0]), float(ea[1])],
        "end_b": [float(eb[0]), float(eb[1])],
    })
    return out


def _largest_cluster(uu, vv, shape, cell=6):
    gu, gv = uu // cell, vv // cell
    H, W = shape[0] // cell + 1, shape[1] // cell + 1
    occ = np.zeros((H, W), bool)
    occ[gv, gu] = True
    lab = -np.ones((H, W), int)
    best, best_n, k = -1, 0, 0
    counts = {}
    for i in range(H):
        for j in range(W):
            if occ[i, j] and lab[i, j] < 0:
                stack = [(i, j)]
                lab[i, j] = k
                n = 0
                while stack:
                    a, b = stack.pop()
                    n += 1
                    for da in (-1, 0, 1):
                        for db in (-1, 0, 1):
                            x, y = a + da, b + db
                            if 0 <= x < H and 0 <= y < W and occ[x, y] and lab[x, y] < 0:
                                lab[x, y] = k
                                stack.append((x, y))
                counts[k] = n
                if n > best_n:
                    best, best_n = k, n
                k += 1
    sel = lab[gv, gu] == best
    return uu[sel], vv[sel]


def pixel_world(robot, camera, u, v, z):
    """World point (list) where pixel (u, v) of `camera`'s current frame meets plane z. Thin wrapper on the API."""
    return [float(a) for a in robot.pixel_to_plane(camera, u, v, z)]


def in_view(robot, camera, xyz, margin=30):
    """(u, v, visible) of world point xyz in the current frame of `camera`; visible if inside the image by margin."""
    u, v, d = robot.world_to_pixel(camera, xyz)
    ok = d > 0 and margin <= u <= 640 - margin and margin <= v <= 360 - margin
    return float(u), float(v), bool(ok)
