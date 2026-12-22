"""Measure the cells and the cubes in the side camera (needs a calibrated side pose)."""
import numpy as np
from library.skills import vision


def paper_mask(rgb):
    """White/bluish-white paper: blue >= red - 3, fairly bright, low saturation (the wooden table has red > blue + 15)."""
    a = rgb.astype(np.float32)
    h, s, v = vision.hsv(rgb)
    return (a[..., 2] >= a[..., 0] - 3) & (v > 90) & (s < 0.35)


def locate_cells(robot, n_cells=6, min_px=1500, x_range=(0.25, 0.80)):
    """Find the marked cells (white paper rectangles) in the side image. Arm must be out of the way (e.g. home).

    Returns {"ok", "cells": [{"xy", "size_xy", "corners_px", "px"}...] sorted left to right in the side image
    (= increasing base y), "n_found"}. Each cell's centre/size come from its 4 extreme corner pixels intersected with
    z = 0. Fails if papers touch each other (merged blob), are occluded by the arm, or lighting makes paper look like
    the table (then n_found != n_cells).
    """
    obs = robot.observe()
    rgb = obs["cameras"]["side"]["rgb"]
    cal = obs["cameras"]["side"]["calib"]
    m = vision.erode(paper_mask(rgb), 2)
    lab, n = vision.label(m)
    cells = []
    for k in range(1, n + 1):
        ys, xs = np.nonzero(lab == k)
        if len(ys) < min_px:
            continue
        s, d = xs + ys, xs - ys
        corners = [(xs[s.argmin()], ys[s.argmin()]), (xs[d.argmax()], ys[d.argmax()]),
                   (xs[s.argmax()], ys[s.argmax()]), (xs[d.argmin()], ys[d.argmin()])]
        w = vision.ray_plane(cal, [c[0] for c in corners], [c[1] for c in corners], 0.0)
        c = w.mean(0)
        if not (x_range[0] < c[0] < x_range[1]):
            continue
        sx = 0.5 * (abs(w[3, 0] - w[0, 0]) + abs(w[2, 0] - w[1, 0]))
        sy = 0.5 * (abs(w[1, 1] - w[0, 1]) + abs(w[2, 1] - w[3, 1]))
        cells.append({"xy": [round(float(c[0]), 4), round(float(c[1]), 4)], "size_xy": [round(float(sx), 3), round(float(sy), 3)],
                      "corners_px": [[int(a), int(b)] for a, b in corners], "px": [float(xs.mean()), float(ys.mean())]})
    if len(cells) > 2:  # drop blobs whose size is unlike the others (white things at the image edge, not cells)
        med = np.median([c["size_xy"][0] * c["size_xy"][1] for c in cells])
        cells = [c for c in cells if 0.6 * med < c["size_xy"][0] * c["size_xy"][1] < 1.6 * med]
    cells.sort(key=lambda c: c["px"][0])  # left to right in the side image (the task's order)
    return {"ok": len(cells) == n_cells, "n_found": len(cells), "cells": cells}


def cubes_in_cells(robot, cells, cube_size, min_px=40):
    """Which cube colour is on each cell, and where. Uses one side image (arm out of the way).

    `cells`: list of {"xy", "size_xy"} (from locate_cells). For each cell, looks at the pixels inside the cell's
    projected rectangle (grown by half a cube up the image, since a cube's top shows above its footprint), keeps the
    pixels of the cube colours, takes the largest colour blob, and puts its centroid at z = cube_size/2.
    Returns {"occupancy": [colour or None per cell], "cubes": {colour: {"cell", "xyz", "px", "n_px", "yaw"}},
    "counts": per-cell colour pixel counts, "outside": colours seen on the table outside every cell}.
    A cube on a cell edge shows as a small count or a centroid near the rectangle edge: check "edge_m".
    """
    obs = robot.observe()
    rgb = obs["cameras"]["side"]["rgb"]
    cal = obs["cameras"]["side"]["calib"]
    masks = vision.colour_masks(rgb)
    H, W = rgb.shape[:2]
    vv, uu = np.mgrid[0:H, 0:W]
    occ, cubes, counts = [], {}, []
    claimed = np.zeros((H, W), bool)
    for i, c in enumerate(cells):
        cx, cy = c["xy"]
        hx, hy = c["size_xy"][0] / 2 + 0.01, c["size_xy"][1] / 2 + 0.005
        poly = vision.project(cal, [[cx - hx, cy - hy, 0], [cx - hx, cy + hy, 0], [cx + hx, cy + hy, 0], [cx + hx, cy - hy, 0],
                                    [cx - hx, cy - hy, cube_size], [cx - hx, cy + hy, cube_size]])
        u0, u1 = poly[:, 0].min(), poly[:, 0].max()
        v0, v1 = poly[:, 1].min(), poly[:, 1].max()
        roi = (uu >= u0) & (uu <= u1) & (vv >= v0) & (vv <= v1)
        claimed |= roi
        cnt = {k: int((masks[k] & roi).sum()) for k in masks}
        counts.append(cnt)
        best = max(cnt, key=cnt.get)
        if cnt[best] < min_px:
            occ.append(None)
            continue
        blob = vision.largest_blob(masks[best] & roi, min_px)
        ys, xs = np.nonzero(blob)
        p = vision.ray_plane(cal, xs.mean(), ys.mean(), cube_size / 2)
        top = vision.ray_plane(cal, xs, ys, cube_size)
        yaw, _ = vision.square_yaw(top[:, :2])
        edge = min(hx - 0.01 - abs(p[0] - cx), hy - 0.005 - abs(p[1] - cy))
        occ.append(best)
        cubes[best] = {"cell": i, "xyz": [round(float(p[0]), 4), round(float(p[1]), 4), round(cube_size / 2, 4)],
                       "px": [round(float(xs.mean()), 1), round(float(ys.mean()), 1)], "n_px": int(len(xs)),
                       "yaw_side": round(float(yaw), 3), "edge_m": round(float(edge), 4)}
    outside = [k for k in masks if int((masks[k] & ~claimed & (vv > 40)).sum()) > 3 * min_px]
    return {"occupancy": occ, "cubes": cubes, "counts": counts, "outside": outside}
