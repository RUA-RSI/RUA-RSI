"""Measure objects from the depth cameras (no RGB needed).

All results are in the world frame (metres). Every function calls robot.observe(),
which costs no steps, so re-measure as often as you like.

Main entry points:
  scan(robot, xlim, ylim)            -> list of blobs (things standing above the local surface)
  measure(robot, xy, radius)         -> the blob at/near xy: centre, top, size, axis, grasp yaw
  describe(m)                        -> one-line string for printing
"""
import math
import numpy as np

CELL = 0.01  # height-map cell size (m)


def cloud(cam):
    """(H, W, 3) world points and a validity mask for one camera dict from robot.observe()."""
    depth = np.asarray(cam["depth"], dtype=float).squeeze()
    c = cam["calib"]
    h, w = depth.shape[:2]
    vs, us = np.mgrid[0:h, 0:w]
    x = (us - c["cx"]) / c["fx"] * depth
    y = -(vs - c["cy"]) / c["fy"] * depth
    pc = np.stack([x, y, -depth], axis=-1) @ np.asarray(c["rot"]).T + np.asarray(c["pos"])
    ok = np.isfinite(depth) & (depth > 0.02) & (depth < 5.0)
    return pc, ok


def points(robot, cams=("wrist", "agentview"), drop_gripper=True, z_max=None, exclude=None):
    """(N, 3) world points from the given cameras, without the gripper's own fingers.

    exclude: list of ((x, y), r) discs whose points are dropped (e.g. a neighbour)."""
    obs = robot.observe()
    eef = np.asarray(obs["state"]["eef_pos"], dtype=float)
    out = []
    for name in cams:
        if name not in obs["cameras"]:
            continue
        pc, ok = cloud(obs["cameras"][name])
        p = pc[ok]
        if drop_gripper:
            d = np.hypot(p[:, 0] - eef[0], p[:, 1] - eef[1])
            p = p[~((d < 0.14) & (p[:, 2] > eef[2] - 0.02))]
        if z_max is not None:
            p = p[p[:, 2] < z_max]
        for (cx, cy), cr in (exclude or []):
            p = p[np.hypot(p[:, 0] - cx, p[:, 1] - cy) > cr]
        out.append(p)
    return np.concatenate(out, 0) if out else np.zeros((0, 3))


def _height_map(p, xlim, ylim):
    nx = max(1, int(math.ceil((xlim[1] - xlim[0]) / CELL)))
    ny = max(1, int(math.ceil((ylim[1] - ylim[0]) / CELL)))
    sel = (p[:, 0] >= xlim[0]) & (p[:, 0] < xlim[1]) & (p[:, 1] >= ylim[0]) & (p[:, 1] < ylim[1])
    p = p[sel]
    ix = np.clip(((p[:, 0] - xlim[0]) / CELL).astype(int), 0, nx - 1)
    iy = np.clip(((p[:, 1] - ylim[0]) / CELL).astype(int), 0, ny - 1)
    hm = np.full((nx, ny), -np.inf)
    np.maximum.at(hm, (ix, iy), p[:, 2])
    hm[np.isinf(hm)] = np.nan
    return hm, p, ix, iy


def surface_z(zs):
    """Most common height (the supporting surface) among cell heights."""
    zs = zs[np.isfinite(zs)]
    if zs.size == 0:
        return float("nan")
    lo = np.percentile(zs, 2)
    bins = np.arange(lo - 0.005, lo + 0.6, 0.005)
    hist, edges = np.histogram(zs, bins=bins)
    k = int(np.argmax(hist))
    sel = zs[(zs >= edges[k]) & (zs < edges[k + 1])]
    return float(np.median(sel))


def _components(mask):
    nx, ny = mask.shape
    lab = np.zeros(mask.shape, dtype=int)
    n = 0
    for i in range(nx):
        for j in range(ny):
            if mask[i, j] and lab[i, j] == 0:
                n += 1
                stack = [(i, j)]
                lab[i, j] = n
                while stack:
                    a, b = stack.pop()
                    for da in (-1, 0, 1):
                        for db in (-1, 0, 1):
                            c, d = a + da, b + db
                            if 0 <= c < nx and 0 <= d < ny and mask[c, d] and lab[c, d] == 0:
                                lab[c, d] = n
                                stack.append((c, d))
    return lab, n


def _blob_stats(p, support):
    xy = p[:, :2]
    z = p[:, 2]
    c0 = np.median(xy, 0)
    cov = np.cov((xy - c0).T) if len(xy) > 3 else np.eye(2)
    w, v = np.linalg.eigh(cov)
    major = v[:, 1]
    minor = v[:, 0]
    a = (xy - c0) @ major
    b = (xy - c0) @ minor
    a0, a1 = np.percentile(a, [2, 98])
    b0, b1 = np.percentile(b, [2, 98])
    centre = c0 + major * (a0 + a1) / 2 + minor * (b0 + b1) / 2
    top = float(np.percentile(z, 98))
    # yaw that makes the finger closing direction (-sin yaw, cos yaw) lie along the minor axis
    yaw = math.atan2(-minor[0], minor[1])
    while yaw > math.pi / 2:
        yaw -= math.pi
    while yaw < -math.pi / 2:
        yaw += math.pi
    return {
        "centre": [round(float(centre[0]), 4), round(float(centre[1]), 4)],
        "top_z": round(top, 4),
        "support_z": round(float(support), 4),
        "height": round(top - support, 4),
        "length": round(float(a1 - a0), 4),   # along the major axis
        "width": round(float(b1 - b0), 4),    # along the minor axis (what the fingers must span)
        "x_extent": [round(float(np.percentile(xy[:, 0], 2)), 4), round(float(np.percentile(xy[:, 0], 98)), 4)],
        "y_extent": [round(float(np.percentile(xy[:, 1], 2)), 4), round(float(np.percentile(xy[:, 1], 98)), 4)],
        "major_axis": [round(float(major[0]), 3), round(float(major[1]), 3)],
        "grasp_yaw": round(yaw, 3),
        "n_points": int(len(p)),
    }


def scan(robot, xlim, ylim, cams=("wrist", "agentview"), min_height=0.012, min_cells=4,
         support=None, z_max=None, exclude=None):
    """Find everything standing above the main surface in the box xlim x ylim.

    Returns blobs sorted by size: dicts as in measure(). Touching objects merge into one blob.
    """
    p = points(robot, cams, z_max=z_max, exclude=exclude)
    hm, p, ix, iy = _height_map(p, xlim, ylim)
    s = surface_z(hm.ravel()) if support is None else support
    mask = np.nan_to_num(hm, nan=-1e9) > s + min_height
    lab, n = _components(mask)
    blobs = []
    for k in range(1, n + 1):
        cells = lab == k
        if cells.sum() < min_cells:
            continue
        sel = cells[ix, iy] & (p[:, 2] > s + min_height * 0.5)
        if sel.sum() < 5:
            continue
        b = _blob_stats(p[sel], s)
        b["cells"] = int(cells.sum())
        blobs.append(b)
    blobs.sort(key=lambda b: -b["cells"])
    return blobs


def measure(robot, xy, radius=0.08, cams=("wrist", "agentview"), min_height=0.012,
            support=None, z_max=None, exclude=None, _split=True):
    """Measure the object at/near xy (the blob containing xy, else the nearest one).

    radius: half-size of the search box; make it a bit larger than the object.
    support: the height of the surface it stands on (auto: most common height in the box).
    z_max: ignore points above this height (e.g. the bottom of an object you are holding).
    exclude: list of ((x, y), r) discs to ignore (neighbours touching the object).
    If xy is on a LOW object (plate, tray) touching a taller one (a bowl beside it), the taller
    one is removed automatically and the low one is returned (note "low part").
    Returns None if nothing is found. Keys: centre [x, y], top_z, support_z, height,
    length/width (m, along/across the major axis), x_extent, y_extent, major_axis,
    grasp_yaw (yaw for move_to that puts the fingers across the narrow side).
    """
    r = radius + 0.05
    blobs = scan(robot, (xy[0] - r, xy[0] + r), (xy[1] - r, xy[1] + r), cams, min_height,
                 support=support, z_max=z_max, exclude=exclude)
    if not blobs:
        return None

    def dist(b):
        x0, x1 = b["x_extent"]
        y0, y1 = b["y_extent"]
        inside = x0 <= xy[0] <= x1 and y0 <= xy[1] <= y1
        return (0 if inside else 1, math.hypot(b["centre"][0] - xy[0], b["centre"][1] - xy[1]))

    blobs = [b for b in blobs if math.hypot(b["centre"][0] - xy[0], b["centre"][1] - xy[1]) < radius + 0.03]
    if not blobs:
        return None
    best = min(blobs, key=dist)
    if best["length"] > 1.75 * radius and _split and best["height"] > 2.5 * min_height:
        # probably merged with a lower neighbour: segment again at half its height
        m2 = measure(robot, xy, radius, cams, 0.5 * best["height"], best["support_z"], z_max, exclude,
                     _split=False)
        if m2 is not None and not _covers(m2, xy, 0.01):
            # xy is not on the tall part: the caller wants the low object it is merged with
            ex = list(exclude or []) + [(m2["centre"], 0.5 * max(m2["length"], m2["width"]) + 0.012)]
            m3 = measure(robot, xy, radius, cams, min_height, best["support_z"], z_max, ex, _split=False)
            if m3 is not None and _covers(m3, xy, 0.02):
                m3["note"] = "low part, taller neighbour at (%.3f, %.3f) removed" % tuple(m2["centre"])
                m3["neighbour"] = m2
                return m3
        if m2 is not None:
            m2["support_z"] = best["support_z"]
            m2["height"] = round(m2["top_z"] - best["support_z"], 4)
            m2["note"] = "split from a larger blob"
            return m2
    return best


def _covers(m, xy, margin):
    x0, x1 = m["x_extent"]
    y0, y1 = m["y_extent"]
    return x0 - margin <= xy[0] <= x1 + margin and y0 - margin <= xy[1] <= y1 + margin


def describe(m):
    if m is None:
        return "nothing found"
    return ("centre=(%.3f, %.3f) top=%.3f support=%.3f h=%.3f len=%.3f wid=%.3f x=[%.3f,%.3f] y=[%.3f,%.3f] yaw=%.2f"
            % (m["centre"][0], m["centre"][1], m["top_z"], m["support_z"], m["height"], m["length"], m["width"],
               m["x_extent"][0], m["x_extent"][1], m["y_extent"][0], m["y_extent"][1], m["grasp_yaw"])
            + ("  [%s]" % m["note"] if m.get("note") else ""))
