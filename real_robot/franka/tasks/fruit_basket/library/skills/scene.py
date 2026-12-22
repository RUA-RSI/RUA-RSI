"""Find the six toys (fruits / vegetables) in the side image by colour class. numpy only.

Colour classes (chromaticity, robust to shading), checked on the real side_t0 photo:
  banana   saturated yellow: r, g high, b < 0.22 g      (real ~ (185,145,0))
  corn     pale cream yellow: g/r 0.7-0.95, b 0.25-0.6 g (real ~ (179,147,65))
  redor    orange or mango red: g < 0.55 r, b < 0.35 r   (orange ~ (164,72,17), mango red end ~ (161,66,23))
  eggplant dark purple: r+g+b < 130, b >= g             (real ~ (24,21,39))
  cabbage  pale green: g > 1.25 r, g > 1.1 b, not the saturated pad green
The orange and the mango have the same red-orange colour: they are told apart by the colour GRADIENT (the mango goes
red -> yellow, 'mango_score' high; the orange is uniform, low). If they touch they form one 'redor' blob: the blob is
split in two (2-means) first. ALWAYS confirm the result by eye in the side image.
"""
import math
import numpy as np
from library.skills.vision import green_mask, dilate


def class_masks(rgb):
    """Dict class -> HxW bool mask (see module docstring)."""
    a = rgb.astype(np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    s = r + g + b
    pad = dilate(green_mask(rgb), 2)
    m = {}
    m["banana"] = (r > 110) & (g > 0.6 * r) & (g < 1.05 * r) & (b < 0.22 * g)
    m["corn"] = (r > 120) & (g > 0.7 * r) & (g < 0.95 * r) & (b > 0.25 * g) & (b < 0.6 * g)
    m["redor"] = (r > 100) & (g < 0.55 * r) & (b < 0.35 * r)
    m["eggplant"] = (s < 130) & (b >= g) & (r >= 0.6 * g) & (b < 2.2 * np.maximum(r, 1))
    m["cabbage"] = (g > 90) & (g > 1.25 * r) & (g > 1.1 * b) & ~pad
    return m


def _components(mask, min_px):
    """Connected components (4-neighbour flood fill on a subsampled grid would be faster; images are small)."""
    h, w = mask.shape
    lab = np.zeros((h, w), np.int32)
    comps = []
    vs, us = np.nonzero(mask)
    cur = 0
    for v0, u0 in zip(vs, us):
        if lab[v0, u0]:
            continue
        cur += 1
        stack = [(v0, u0)]
        lab[v0, u0] = cur
        pix = []
        while stack:
            v, u = stack.pop()
            pix.append((v, u))
            for dv, du in ((1, 0), (-1, 0), (0, 1), (0, -1), (2, 0), (-2, 0), (0, 2), (0, -2)):
                vv, uu = v + dv, u + du
                if 0 <= vv < h and 0 <= uu < w and mask[vv, uu] and not lab[vv, uu]:
                    lab[vv, uu] = cur
                    stack.append((vv, uu))
        if len(pix) >= min_px:
            comps.append(np.array(pix))
    return comps


def _shape(robot, pix, z):
    k = np.linspace(0, len(pix) - 1, min(len(pix), 400)).astype(int)
    P = np.array([robot.pixel_to_plane("side", float(u), float(v), z)[:2] for v, u in pix[k]])
    c = P.mean(axis=0)
    d = P - c
    w, V = np.linalg.eigh(d.T @ d / max(len(d) - 1, 1))
    L = float(np.percentile(d @ V[:, 1], 98) - np.percentile(d @ V[:, 1], 2))
    W = float(np.percentile(d @ V[:, 0], 98) - np.percentile(d @ V[:, 0], 2))
    return c, L, W, math.atan2(V[1, 1], V[0, 1])


def find_toys(robot, region_xy, region_r, z=0.04, min_px=60):
    """Find candidate blobs of each toy class inside the circle (region_xy, region_r) (base frame, at height z).

    Uses robot.observe()'s side image. For each class returns the largest blob: {'pixel' [u, v] (a seed for
    locate_object / transfer_object: the blob pixel nearest its centroid), 'xy', 'length_m', 'width_m', 'n_px'}.
    'orange' and 'mango' come from the red-orange class (see module docstring). Missing classes are absent.
    Returns {'toys': {name: ...}, 'counts': {class: n blobs}}.
    Fails if: lighting shifts colours out of the thresholds (check 'counts'), toys hidden under others, orange/mango
    mixed up when they touch: look at the image and pass your own seed if the result disagrees with what you see.
    """
    obs = robot.observe()
    rgb = obs["cameras"]["side"]["rgb"]
    cu, cv, _ = robot.world_to_pixel("side", [region_xy[0], region_xy[1], z])
    edge = robot.world_to_pixel("side", [region_xy[0], region_xy[1] + region_r, z])
    rpx = abs(edge[0] - cu) * 1.05
    h, w = rgb.shape[:2]
    vv, uu = np.mgrid[0:h, 0:w]
    roi = (uu - cu) ** 2 + (vv - cv) ** 2 <= rpx * rpx
    masks = class_masks(rgb)
    toys, counts = {}, {}
    for cls, m in masks.items():
        comps = _components(m & roi, min_px)
        counts[cls] = len(comps)
        if not comps:
            continue
        comps.sort(key=len, reverse=True)
        if cls != "redor":
            pix = comps[0]
            c, L, W, ly = _shape(robot, pix, z)
            toys[cls] = _entry(pix, c, L, W, ly)
            continue
        # red-orange: orange and mango
        parts = [p for p in comps[:2]]
        if len(parts) == 1 or len(parts[1]) < 0.25 * len(parts[0]):
            p = parts[0]
            c, L, W, ly = _shape(robot, p, z)
            if L > 0.10 and len(p) > 2.0 * min_px:   # merged: split in two by 2-means along the long axis
                parts = _split2(p)
            else:
                parts = [p]
        ents = []
        for p in parts:
            c, L, W, ly = _shape(robot, p, z)
            e = _entry(p, c, L, W, ly)
            e["mango_score"] = _mango_score(rgb, p)
            ents.append(e)
        if len(ents) == 1:
            e = ents[0]
            toys["orange" if e["mango_score"] < 0.17 and e["length_m"] < 0.085 else "mango"] = e
        else:
            ents.sort(key=lambda e: e["mango_score"])
            toys["orange"], toys["mango"] = ents[0], ents[1]
    return {"toys": toys, "counts": counts}


def _mango_score(rgb, pix):
    """Colour-gradient score of a red-orange blob: std of g/r inside it + the fraction of red->yellow transition
    pixels within 8 px of it. The mango (red -> yellow gradient) scores ~0.2-0.3, the uniform orange ~0.07-0.12
    (real side_t0 photo)."""
    a = rgb.astype(np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    q = g / np.maximum(r, 1.0)
    vs, us = pix[:, 0], pix[:, 1]
    m = np.zeros(rgb.shape[:2], bool)
    m[vs, us] = True
    near = dilate(m, 8) & ~m
    trans = near & (r > 110) & (q > 0.55) & (q < 0.75) & (b < 0.35 * g)
    return round(float(np.std(q[vs, us]) + 0.5 * trans.sum() / max(len(pix), 1)), 3)


def _split2(pix):
    p = pix.astype(float)
    a, b = p[np.argmin(p[:, 1])], p[np.argmax(p[:, 1])]
    d = p - p.mean(axis=0)
    w, V = np.linalg.eigh(d.T @ d)
    t = d @ V[:, 1]
    a, b = p[t.argmin()], p[t.argmax()]
    for _ in range(10):
        lab = ((p - a) ** 2).sum(1) > ((p - b) ** 2).sum(1)
        if lab.all() or (~lab).all():
            break
        a, b = p[~lab].mean(0), p[lab].mean(0)
    return [pix[~lab], pix[lab]]


def _entry(pix, c, L, W, ly):
    cv_, cu_ = pix[:, 0].mean(), pix[:, 1].mean()
    k = np.argmin((pix[:, 0] - cv_) ** 2 + (pix[:, 1] - cu_) ** 2)
    return {"pixel": [int(pix[k, 1]), int(pix[k, 0])], "xy": [round(float(c[0]), 4), round(float(c[1]), 4)],
            "length_m": round(L, 3), "width_m": round(W, 3), "long_yaw": round(ly, 3), "n_px": int(len(pix))}
