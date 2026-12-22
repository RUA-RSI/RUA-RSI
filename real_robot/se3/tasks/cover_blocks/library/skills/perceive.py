"""Colour-blob perception on RGB images (no depth) for the cups-and-blocks task.

Uses only robot.observe(), robot.pixel_to_plane and robot.world_to_pixel.
"""
import math
import numpy as np


def color_mask(rgb, color):
    """Boolean mask of pixels of a named colour.

    color: 'yellow' (cups), 'dark_blue', 'cyan' (light blue), 'green', 'blue_any' (dark_blue or cyan).
    Thresholds were set on the real frames; dark blue vs cyan is separated by hue (cyan is greener).
    """
    a = rgb.astype(np.int32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    if color == "yellow":
        return ((r + g) / 2 - b > 45) & (r > 120) & (g > 110)
    if color == "green":
        return (g >= r - 3) & (g > b + 15) & (r + g + b < 380) & (r < 150) & (g > 45)
    blue = (b > r + 40) & (b > g + 5) & (r + g + b < 420)
    if color == "blue_any":
        return blue
    # hue split: g/b ratio. cyan ~0.8-0.9 in the real frames, dark blue ~0.68
    ratio = g / np.maximum(b, 1)
    if color == "cyan":
        return blue & (ratio >= 0.76)
    if color == "dark_blue":
        return blue & (ratio < 0.76)
    raise ValueError("unknown colour " + str(color))


def _components(mask, min_px):
    """Simple 4-connected components (pure numpy/python flood fill on a downsampled grid)."""
    H, W = mask.shape
    seen = np.zeros_like(mask, dtype=bool)
    comps = []
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys, xs):
        if seen[y0, x0]:
            continue
        stack = [(y0, x0)]
        seen[y0, x0] = True
        pts = []
        while stack:
            y, x = stack.pop()
            pts.append((y, x))
            for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                yy, xx = y + dy, x + dx
                if 0 <= yy < H and 0 <= xx < W and mask[yy, xx] and not seen[yy, xx]:
                    seen[yy, xx] = True
                    stack.append((yy, xx))
        if len(pts) >= min_px:
            p = np.array(pts)
            comps.append({"u": float(p[:, 1].mean()), "v": float(p[:, 0].mean()), "n": len(pts),
                          "umin": int(p[:, 1].min()), "umax": int(p[:, 1].max()),
                          "vmin": int(p[:, 0].min()), "vmax": int(p[:, 0].max()), "pts": p})
    return comps


def find_blob(rgb, color, near_uv=None, radius=120, min_px=12, exclude_bottom=0):
    """Find the colour blob nearest to near_uv (or the largest one).

    Returns dict {u, v, n, umin, umax, vmin, vmax} or None if no blob of at least min_px pixels.
    exclude_bottom: ignore the last rows (gripper fingers / held cup).
    """
    m = color_mask(rgb, color)
    H, W = m.shape
    if exclude_bottom:
        m[H - exclude_bottom:, :] = False
    if near_uv is not None:
        uu, vv = np.meshgrid(np.arange(W), np.arange(H))
        m &= (uu - near_uv[0]) ** 2 + (vv - near_uv[1]) ** 2 <= radius ** 2
    comps = _components(m, min_px)
    if not comps:
        return None
    if near_uv is not None:
        comps.sort(key=lambda c: (c["u"] - near_uv[0]) ** 2 + (c["v"] - near_uv[1]) ** 2)
    else:
        comps.sort(key=lambda c: -c["n"])
    return comps[0]


def locate(robot, camera, color, z, guess_xyz=None, radius=120, min_px=12, exclude_bottom=0):
    """Locate a coloured object in one camera's current frame, as a world point on the plane at height z.

    camera: 'topdown', 'wrist_left' or 'wrist_right'. z: the height of the visible part (block centre ~ size/2,
    cup top = cup height). guess_xyz: expected position (searches near its projection).
    Returns {"ok", "xyz", "uv", "n", "camera"}; ok False if the blob was not found (out of view, occluded,
    colour thresholds wrong under the real light).
    """
    robot.observe()
    near = None
    if guess_xyz is not None:
        u, v, d = robot.world_to_pixel(camera, list(guess_xyz))
        near = (u, v)
    obs = robot.observe()
    rgb = obs["cameras"][camera]["rgb"]
    blob = find_blob(rgb, color, near_uv=near, radius=radius, min_px=min_px, exclude_bottom=exclude_bottom)
    if blob is None:
        return {"ok": False, "xyz": None, "uv": None, "n": 0, "camera": camera, "expected_uv": near}
    p = robot.pixel_to_plane(camera, blob["u"], blob["v"], z)
    return {"ok": True, "xyz": [float(p[0]), float(p[1]), float(z)], "uv": [blob["u"], blob["v"]],
            "n": blob["n"], "camera": camera, "expected_uv": near, "bbox": [blob["umin"], blob["umax"], blob["vmin"], blob["vmax"]]}


def locate_disk(robot, camera, color, z, r_top, guess_xyz=None, radius=200, min_px=40, exclude_bottom=0, n_samples=240):
    """Locate the centre of a horizontal disk of radius r_top at height z (the closed top of an upside-down cup).

    The blob's centroid is biased towards the camera, because the cup's side wall is seen too and its pixels map
    (on the plane z) towards the camera. So: map blob pixels to the plane z, take the lateral centre as the mean
    across the viewing direction, and the centre along the viewing direction as the far edge (98th percentile)
    minus r_top. Seen from straight above this equals the centroid.
    Returns like locate(), plus "centroid_xyz" (the plain centroid estimate, for comparison).
    """
    obs = robot.observe()
    near = None
    if guess_xyz is not None:
        u, v, d = robot.world_to_pixel(camera, list(guess_xyz))
        near = (u, v)
    rgb = obs["cameras"][camera]["rgb"]
    blob = find_blob(rgb, color, near_uv=near, radius=radius, min_px=min_px, exclude_bottom=exclude_bottom)
    if blob is None:
        return {"ok": False, "xyz": None, "uv": None, "n": 0, "camera": camera, "expected_uv": near}
    pts = blob["pts"]
    idx = np.linspace(0, len(pts) - 1, min(n_samples, len(pts))).astype(int)
    W = np.array([robot.pixel_to_plane(camera, float(pts[i, 1]), float(pts[i, 0]), z)[:2] for i in idx])
    cam = np.array(obs["cameras"][camera]["calib"]["pos"][:2])
    c0 = robot.pixel_to_plane(camera, blob["u"], blob["v"], z)
    d = np.array(c0[:2]) - cam
    nd = np.linalg.norm(d)
    if nd < 0.03:                     # looking almost straight down: centroid is fine
        cx, cy = float(c0[0]), float(c0[1])
    else:
        d = d / nd
        lat = np.array([-d[1], d[0]])
        along = (W - cam) @ d
        lats = (W - cam) @ lat
        a = float(np.percentile(along, 98)) - r_top
        l = float((np.percentile(lats, 98) + np.percentile(lats, 2)) / 2)
        pc = cam + a * d + l * lat
        cx, cy = float(pc[0]), float(pc[1])
    return {"ok": True, "xyz": [cx, cy, float(z)], "uv": [blob["u"], blob["v"]], "n": blob["n"], "camera": camera,
            "expected_uv": near, "centroid_xyz": [float(c0[0]), float(c0[1]), float(z)],
            "bbox": [blob["umin"], blob["umax"], blob["vmin"], blob["vmax"]]}


def blob_near_pixel(robot, camera, color, uv, radius=20, min_px=6):
    """Is a `color` blob seen within `radius` px of pixel uv in `camera`'s current frame?
    Use with the topdown camera and the block's pixel there (topdown_t0: dark blue (229,206), cyan (306,202),
    green (383,205)) to check covered (expect False) / uncovered (expect True) without trusting the topdown pose.
    Returns {"seen", "uv", "n"}. An arm or a lifted cup between camera and block also gives False."""
    rgb = robot.observe()["cameras"][camera]["rgb"]
    b = find_blob(rgb, color, near_uv=uv, radius=radius, min_px=min_px)
    if b is None:
        return {"seen": False, "uv": None, "n": 0}
    return {"seen": True, "uv": [round(b["u"], 1), round(b["v"], 1)], "n": b["n"]}


def block_seen(robot, arm, color, block_xyz, td_uv=None, td_radius=25, wrist_radius=60, min_px=6):
    """Is the block of `color` visible right now (= uncovered)? Looks in `arm`'s wrist camera near the block's
    known position and, if td_uv is given, in the topdown camera near that pixel. Costs no steps.
    Returns {"wrist": bool or None (block out of the wrist view), "wrist_uv", "topdown": bool or None, "topdown_uv"}.
    The arm itself can hide a block from the topdown camera (it looks from behind the arms), so trust the wrist
    answer when the arm hovers near the block, and the topdown one when the arms are home."""
    cam = "wrist_" + arm
    out = {"wrist": None, "wrist_uv": None, "topdown": None, "topdown_uv": None}
    u, v, d = robot.world_to_pixel(cam, list(block_xyz))
    if 0 <= u < 640 and 0 <= v < 360 and d > 0:
        r = locate(robot, cam, color, block_xyz[2], guess_xyz=block_xyz, radius=wrist_radius, min_px=min_px)
        out["wrist"] = r["ok"]
        out["wrist_uv"] = r["uv"]
        out["wrist_expected_uv"] = [round(u, 1), round(v, 1)]
    if td_uv is not None:
        t = blob_near_pixel(robot, "topdown", color, td_uv, radius=td_radius, min_px=min_px)
        out["topdown"] = t["seen"]
        out["topdown_uv"] = t["uv"]
    return out
