"""Image helpers (numpy only): pixel <-> base-frame geometry from an observe() calib, colour masks,
connected components, pen blobs.

All functions take images/calibs that come from robot.observe(); none read files.
"""
import math
import numpy as np


# ---------------------------------------------------------------- geometry
def pix2plane(calib, u, v, z):
    """Vectorised ray/plane intersection. calib: an observe() calib dict (fx fy cx cy pos rot, MuJoCo
    convention: camera looks along -z, +y is image up). u, v arrays of pixels. Returns (N,3) base points."""
    u = np.asarray(u, float).ravel()
    v = np.asarray(v, float).ravel()
    R = np.asarray(calib["rot"], float)
    P = np.asarray(calib["pos"], float)
    d = np.stack([(u - calib["cx"]) / calib["fx"], -(v - calib["cy"]) / calib["fy"], -np.ones_like(u)], 1) @ R.T
    t = (z - P[2]) / d[:, 2]
    return P[None, :] + t[:, None] * d


def project(calib, xyz):
    """Base points (N,3) -> pixels (N,2) [u, v]."""
    X = np.atleast_2d(np.asarray(xyz, float))
    R = np.asarray(calib["rot"], float)
    P = np.asarray(calib["pos"], float)
    pc = (X - P) @ R
    return np.stack([calib["cx"] + calib["fx"] * pc[:, 0] / -pc[:, 2],
                     calib["cy"] - calib["fy"] * pc[:, 1] / -pc[:, 2]], 1)


def box_pixel_mask(calib, shape, xmin, xmax, ymin, ymax, zmin=0.0, zmax=0.0, margin_px=4):
    """Boolean image mask of the convex hull of a base-frame box projected into the image."""
    corners = [[x, y, z] for x in (xmin, xmax) for y in (ymin, ymax) for z in (zmin, zmax)]
    pts = project(calib, corners)
    hull = _convex_hull(pts)
    H, W = shape[:2]
    vv, uu = np.mgrid[0:H, 0:W]
    inside = np.ones((H, W), bool)
    n = len(hull)
    cx, cy = hull.mean(0)
    for i in range(n):
        a, b = hull[i], hull[(i + 1) % n]
        e = b - a
        nrm = np.array([e[1], -e[0]]) / (np.linalg.norm(e) + 1e-9)
        if np.dot([cx - a[0], cy - a[1]], nrm) < 0:
            nrm = -nrm
        inside &= ((uu - a[0]) * nrm[0] + (vv - a[1]) * nrm[1]) >= -margin_px
    return inside


def _convex_hull(pts):
    pts = sorted(map(tuple, np.asarray(pts, float)))
    if len(pts) <= 2:
        return np.array(pts)

    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])
    lower, upper = [], []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    return np.array(lower[:-1] + upper[:-1])


# ---------------------------------------------------------------- masks
def pen_mask(rgb, dark_max=80, white_bmr=15, white_b=130, chroma_thr=0.05):
    """Pixels that look like a whiteboard marker on the table: very dark (caps, labels), bluish-white
    (barrels: blue clearly above red), or a colour whose chromaticity differs from the table's (median of
    the image; shadows keep the table's chromaticity, so they are not included). Returns bool (H,W)."""
    a = rgb.astype(np.int32)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    white = ((B - R) > white_bmr) & (B > white_b)
    dark = a.max(-1) < dark_max
    s = a.sum(-1, keepdims=True) + 1
    ch = a / s
    tab = np.median(ch.reshape(-1, 3)[::7], 0)
    colour = (np.abs(ch - tab).sum(-1) > chroma_thr) & (a.max(-1) > 40)
    return white | dark | colour


def green_pad_mask(rgb):
    """Green fingertip pads/fin-rays: green clearly above both red and blue (marker caps are dark
    blue-green: their blue is close to their green, so they are rejected)."""
    a = rgb.astype(np.int32)
    R, G, B = a[..., 0], a[..., 1], a[..., 2]
    return (G > 50) & (G * 10 > R * 16) & (G * 10 > B * 16)


def dilate(m, r=1):
    out = m.copy()
    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            out |= np.roll(np.roll(m, dy, 0), dx, 1)
    return out


def components(mask, min_area=30):
    """4-connected components by label propagation. Returns list of (vs, us) index arrays, largest first."""
    H, W = mask.shape
    INF = H * W + 1
    lab = np.where(mask, np.arange(H * W).reshape(H, W), INF)
    for _ in range(2000):
        prev = lab
        m = lab.copy()
        m[1:, :] = np.minimum(m[1:, :], lab[:-1, :])
        m[:-1, :] = np.minimum(m[:-1, :], lab[1:, :])
        m[:, 1:] = np.minimum(m[:, 1:], lab[:, :-1])
        m[:, :-1] = np.minimum(m[:, :-1], lab[:, 1:])
        m = np.where(mask, m, INF)
        # pointer jumping
        flat = m.ravel()
        ok = flat < INF
        f2 = flat.copy()
        f2[ok] = flat[flat[ok]]
        lab = np.minimum(m, f2.reshape(H, W))
        if np.array_equal(lab, prev):
            break
    ls = lab[mask]
    vs, us = np.nonzero(mask)
    uniq, inv, cnt = np.unique(ls, return_inverse=True, return_counts=True)
    order = np.argsort(-cnt)
    out = []
    for k in order:
        if cnt[k] < min_area:
            break
        sel = inv == k
        out.append((vs[sel], us[sel]))
    return out


def blob_to_pen(calib, vs, us, z_top):
    """Map a blob's pixels to the plane z_top and fit a line: center, axis angle, length, width."""
    P = pix2plane(calib, us, vs, z_top)[:, :2]
    c = P.mean(0)
    C = np.cov((P - c).T)
    w, V = np.linalg.eigh(C)
    ax = V[:, 1]
    s = (P - c) @ ax
    t = (P - c) @ V[:, 0]
    lo, hi = np.percentile(s, 1), np.percentile(s, 99)
    c = c + ax * (lo + hi) / 2
    ang = math.atan2(ax[1], ax[0])
    ang = (ang + math.pi / 2) % math.pi - math.pi / 2   # axis direction in [-pi/2, pi/2)
    return {"xy": [float(c[0]), float(c[1])], "axis": float(ang), "length": float(hi - lo),
            "width": float(np.percentile(t, 97) - np.percentile(t, 3)), "n_px": int(len(us))}


def pen_blob_score(rgb, vs, us):
    """Fractions of a blob's pixels that look like a marker barrel (bright white: bluish-white or bright
    neutral) and like a cap/label (very dark or strongly saturated). A marker has both (>= 0.12 each);
    arm shadows have neither, yellow tape has no barrel."""
    px = rgb[vs, us].astype(np.int32)
    mx, mn = px.max(-1), px.min(-1)
    bright = (((px[:, 2] - px[:, 0]) > 15) & (px[:, 2] > 130)) | ((mn > 150) & ((mx - mn) < 45))
    cap = (mx < 80) | ((mx - mn) > 70)
    return float(bright.mean()), float(cap.mean())


def find_pens(rgb, calib, z_top=0.012, exclude=None, roi=None, len_range=(0.08, 0.18),
              max_width=0.032, min_area=40, min_frac=0.12):
    """Find marker-like blobs. exclude: bool mask of pixels to ignore (holder, fingers, robot).
    roi: (xmin, xmax, ymin, ymax) base-frame region the blob centre must be in.
    A blob must be pen-long, narrower than max_width and contain both barrel and cap pixels
    (pen_blob_score >= min_frac each), which rejects shadows and tape.
    Returns list of pen dicts (xy, axis, length, width, n_px, uv, score) sorted by size."""
    m0 = pen_mask(rgb)
    m = m0.copy()
    if exclude is not None:
        m &= ~exclude
    m = dilate(m, 1)
    if exclude is not None:
        m &= ~exclude
    a = rgb.astype(np.int32)
    mx, mn = a.max(-1), a.min(-1)
    # strong pen pixels only (no table, no shadow): very dark, saturated, bluish-white or near-pure white
    strong = m0 & ((mx < 80) | ((mx - mn) > 70) | (((a[..., 2] - a[..., 0]) > 15) & (a[..., 2] > 130)) | (mn >= 240))
    pens = []

    def accept(vs, us, second):
        p = blob_to_pen(calib, vs, us, z_top)
        if roi is not None:
            x, y = p["xy"]
            if not (roi[0] <= x <= roi[1] and roi[2] <= y <= roi[3]):
                return
        if not (len_range[0] <= p["length"] <= len_range[1]) or p["width"] > max_width:
            if not second and p["length"] > len_range[0]:
                # too long / wide: maybe a pen merged with a shadow; split it again on strong pen pixels only
                sub = np.zeros_like(m)
                sub[vs, us] = True
                for vs2, us2 in components(dilate(sub & strong, 1) & sub, min_area):
                    accept(vs2, us2, True)
            return
        b, c = pen_blob_score(rgb, vs, us)
        if b < min_frac or c < min_frac:
            return
        p["uv"] = [float(us.mean()), float(vs.mean())]
        p["score"] = [round(b, 2), round(c, 2)]
        pens.append(p)

    for vs, us in components(m, min_area):
        accept(vs, us, False)
    return pens
