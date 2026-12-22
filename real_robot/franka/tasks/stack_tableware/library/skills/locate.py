"""Find and measure bowls and cups with the calibrated cameras (no depth).

Geometry used (side camera looks down at ~70 deg from the far side of the table, robot at the image top):
- the lowest image point of an upright object (largest v) is its base edge nearest the camera, at z = 0;
- its base centre is that point moved by the base radius horizontally away from the camera;
- the highest image point (smallest v) is the top edge farthest from the camera, at the object's top height.
"""
import math
import numpy as np
from library.skills.vision import blobs, coloured_mask, colour_name, hsv
from library.skills.common import SAFE_Z


def _cam_xy(robot, cam="side"):
    return np.array(robot.observe()["cameras"][cam]["calib"]["pos"], float)


def scan_side(robot, min_area=600, v_min=0):
    """Coloured objects (teal / orange / yellow ...) in the current side image.

    Returns {"objects": [{"colour", "area_px", "centroid", "bbox", "top", "bottom", "left", "right",
    "base_front_xy" (bottom pixel on the table plane)}], "note"}. White/grey cups and bowls are NOT detected
    (they look like the table): read their pixels from the image yourself. Touching objects of the same colour
    merge into one blob (check bbox sizes: a bowl is ~150-170 px wide, a cup ~70-80 px wide at 960x540)."""
    obs = robot.observe()
    rgb = obs["cameras"]["side"]["rgb"]
    h, s, v = hsv(rgb)
    m = coloured_mask(rgb) & ~((h > 70) & (h < 165))      # drop the green fingertips
    m[:v_min] = False
    res = []
    for b in blobs(m, min_area=min_area):
        px = b["pixels"].astype(int)
        mean = rgb[px[:, 1], px[:, 0]].mean(0)
        bf = robot.pixel_to_plane("side", b["bottom"][0], b["bottom"][1], 0.0)
        res.append({"colour": colour_name(mean), "rgb": [round(float(c)) for c in mean], "area_px": b["area_px"],
                    "centroid": [round(c, 1) for c in b["centroid"]], "bbox": [round(c, 1) for c in b["bbox"]],
                    "top": b["top"], "bottom": b["bottom"], "left": b["left"], "right": b["right"],
                    "base_front_xy": [round(float(c), 4) for c in bf[:2]]})
    return {"objects": res, "note": "white/grey objects are not in this list"}


def _down_dir(robot, u, v, z):
    """Unit table-plane direction in which the image row v increases at pixel (u, v) on the plane z."""
    a = np.array(robot.pixel_to_plane("side", u, v, z), float)
    b = np.array(robot.pixel_to_plane("side", u, v + 5, z), float)
    d = b[:2] - a[:2]
    return d / np.linalg.norm(d)


def cup_from_side(robot, top_uv, bottom_uv, r_base=0.042, r_top=0.030):
    """Base centre and top height of an upside-down cup (or cup stack) from two side-image pixels.

    top_uv: highest image point of the cup (edge of its top disc, smallest v); bottom_uv: lowest image point (its
    base rim on the table, largest v). The circle point that is lowest in the image lies along the direction in which
    v grows on that plane, so the base centre is the bottom point moved back by r_base along it; the top height is
    the height at which the top point, moved forward by r_top, lies above the same centre.
    Returns {"xy", "top_h", "fit_err_m", "base_front"}. xy ~1-2 cm (side calibration, pixel picking); the height is
    poor (+-3 cm): use nominal heights. Refine xy with wrist_refine before grasping."""
    bf = np.array(robot.pixel_to_plane("side", bottom_uv[0], bottom_uv[1], 0.0), float)
    c = bf[:2] - r_base * _down_dir(robot, bottom_uv[0], bottom_uv[1], 0.0)
    best, bh = 1e9, 0.0
    for hh in np.arange(0.02, 0.35, 0.002):
        p = np.array(robot.pixel_to_plane("side", top_uv[0], top_uv[1], float(hh)), float)
        e = np.linalg.norm(p[:2] + r_top * _down_dir(robot, top_uv[0], top_uv[1], float(hh)) - c)
        if e < best:
            best, bh = e, float(hh)
    return {"xy": [float(c[0]), float(c[1])], "top_h": round(bh, 3), "fit_err_m": round(float(best), 4),
            "base_front": bf[:2].tolist()}


def bowl_from_side(robot, left_uv, right_uv, rim_h=0.065):
    """Rim centre and rim diameter of a bowl (or bowl stack) from the leftmost and rightmost image points of its
    rim, assuming the rim height rim_h (single bowl ~0.065 m; add ~0.012 per extra nested bowl).
    Returns {"xy", "rim_d", "rim_h"}. A wrong rim_h moves xy by ~0.4 x the height error, mostly along x."""
    a = np.array(robot.pixel_to_plane("side", left_uv[0], left_uv[1], rim_h), float)
    b = np.array(robot.pixel_to_plane("side", right_uv[0], right_uv[1], rim_h), float)
    c = (a + b) / 2
    return {"xy": [float(c[0]), float(c[1])], "rim_d": float(np.linalg.norm(a[:2] - b[:2])), "rim_h": rim_h}


def wrist_mask(rgb):
    """Object pixels in a wrist image: far from the table colour, excluding the green fingers and dark hand parts
    at the image bottom."""
    h, s, v = hsv(rgb)
    H, W = s.shape
    top = rgb[: H // 3].reshape(-1, 3).astype(float)
    table = np.median(top, 0)
    dist = np.abs(rgb.astype(float) - table).sum(-1)
    m = (s > 0.35) & ~((h > 70) & (h < 165) & (s > 0.25)) & (v > 0.15)
    return m


def wrist_refine(robot, xy, z_ref, height_above=0.22, yaw=None, max_shift=0.05, min_area=400):
    """Look at an object from above with the wrist camera and return its refined xy.

    Moves the tool point to (xy, z_ref + height_above) (z_ref = the object's top height), observes, finds the
    blob nearest to where xy should appear, and back-projects the blob's centre to the plane z = z_ref.
    For a bowl use z_ref = rim height (the blob centre is the rim centre); for an upside-down cup the silhouette from
    above is dominated by its base rim, use z_ref = 0 for the base centre.
    Only saturated colours are segmented (teal/orange/yellow); for a WHITE object read its centre pixel in the
    wrist image yourself and use robot.pixel_to_plane("wrist", u, v, z_ref).
    Returns {"xy", "shift_m", "found", "blob_area", "uv"}; found False (or shift > max_shift) means it did not see
    the object: keep the side estimate and look at the wrist image yourself. Ends at rest above the object."""
    z = min(z_ref + height_above, 0.6)
    robot.move_to([xy[0], xy[1], z], yaw=yaw, max_steps=250, segment_m=0.08)
    # the wrist camera looks obliquely: shift the hand so the object is near the image centre
    c = robot.pixel_to_plane("wrist", 480, 300, z_ref)
    robot.move_to([2 * xy[0] - c[0], 2 * xy[1] - c[1], z], max_steps=150)
    robot.wait(3)
    obs = robot.observe()
    rgb = obs["cameras"]["wrist"]["rgb"]
    exp = robot.world_to_pixel("wrist", [xy[0], xy[1], z_ref])
    bl = blobs(wrist_mask(rgb), min_area=min_area)
    out = {"found": False, "xy": list(xy), "shift_m": 0.0, "expected_uv": [float(exp[0]), float(exp[1])]}
    if not bl:
        return out
    best = min(bl, key=lambda b: np.hypot(b["centroid"][0] - exp[0], b["centroid"][1] - exp[1]))
    bb = best["bbox"]
    cu, cv = (bb[0] + bb[2]) / 2, (bb[1] + bb[3]) / 2   # bbox centre: robust to fingers cutting the blob
    p = robot.pixel_to_plane("wrist", cu, cv, z_ref)
    shift = float(np.hypot(p[0] - xy[0], p[1] - xy[1]))
    out.update({"uv": [cu, cv], "blob_area": best["area_px"], "blob_bbox": bb, "shift_m": shift,
                "found": shift <= max_shift})
    if shift <= max_shift:
        out["xy"] = [float(p[0]), float(p[1])]
    return out
