"""Locate cubes and bowls in the (calibrated) side camera."""
import math
import numpy as np
from library.skills import vision

# colour class of each cube colour and of its bowl (mask keys from vision.class_masks)
CUBE_CLASSES = ("red", "yellow", "dark_green")
BOWL_OF = {"red": ("red", "orange_red"), "yellow": ("orange_yellow",), "dark_green": ("teal",)}
BOWL_NAME = {"red": "orange_red_bowl", "yellow": "orange_yellow_bowl", "dark_green": "teal_bowl"}


def _metric_area(calib, comp, z):
    """Area (m^2) on plane z covered by the blob's pixels (local Jacobian at the centroid)."""
    u, v = comp["u"], comp["v"]
    p = vision.ray_plane(calib, [u, u + 1, u], [v, v, v + 1], z)
    a = p[1] - p[0]
    b = p[2] - p[0]
    return comp["area"] * abs(a[0] * b[1] - a[1] * b[0])


def _gripper_pixels(calib, state):
    e = np.asarray(state["eef_pos"], float)
    return [vision.project(calib, e + [0, 0, dz]) for dz in (0.0, 0.05, 0.10, 0.15, 0.20, 0.30)]


def locate_scene(robot, cube_size=0.025, bowl_height=0.07, gripper_clear_px=45, verbose=True):
    """Find every cube (red / yellow / dark_green) and the three bowls in the side camera.

    Needs the side camera pose to be set (calibration phase). Cube centres come from the silhouette centroid
    projected on the plane z = cube_size/2 (a cube's silhouette is ~centrally symmetric about its centre);
    bowl centres from the bounding-box centre of the bowl's colour blob projected on z = bowl_height/2.
    Blobs close to the gripper's image (fingers are green/yellow) are dropped.

    Returns {"cubes": [{"colour", "xyz", "yaw", "pixel", "area_ratio", "in_bowl"}],
             "bowls": {"orange_red_bowl": {"xyz", "pixel", "radius_m"}, ...}, "counts": {colour: n},
             "warnings": [...]}.
    Fails (warning, missing entry) when a bowl blob is not found, when a cube touches another blob of the same
    colour (two cubes merged -> area_ratio ~2), or when the camera pose is wrong (positions off: check visually).
    """
    obs = robot.observe()
    cam = obs["cameras"]["side"]
    calib = cam["calib"]
    if calib.get("pos") is None:
        raise RuntimeError("side camera pose not set: run the calibration phase first")
    masks = vision.class_masks(cam["rgb"])
    warn = []
    gpix = _gripper_pixels(calib, obs["state"])

    bowls = {}
    for colour in CUBE_CLASSES:
        name = BOWL_NAME[colour]
        m = np.zeros_like(masks["teal"])
        for k in BOWL_OF[colour]:
            m |= masks[k]
        comps = vision.components(vision.erode(m, 1), min_area=400)
        best = None
        for c in comps:
            if _metric_area(calib, c, bowl_height) > 0.004:
                best = c
                break
        if best is None:
            warn.append("bowl %s not found" % name)
            continue
        u0, v0, u1, v1 = best["bbox"]
        uc, vc = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
        p = vision.ray_plane(calib, uc, vc, bowl_height / 2)
        pl = vision.ray_plane(calib, [u0, u1], [vc, vc], bowl_height)
        radius = 0.5 * float(np.linalg.norm(pl[1] - pl[0]))
        bowls[name] = {"xyz": [float(p[0]), float(p[1]), 0.0], "pixel": [uc, vc], "radius_m": radius}

    cubes = []
    for colour in CUBE_CLASSES:
        comps = vision.components(vision.erode(masks[colour], 1), min_area=25)
        for c in comps:
            ar = _metric_area(calib, c, cube_size / 2) / (cube_size ** 2)
            if ar < 0.35:
                continue
            if colour == "red" and ar > 6.0:
                continue  # dark part of the orange-red bowl
            if min(math.hypot(c["u"] - gu, c["v"] - gv) for gu, gv in gpix) < gripper_clear_px:
                warn.append("%s blob at (%.0f,%.0f) next to the gripper ignored" % (colour, c["u"], c["v"]))
                continue
            p = vision.ray_plane(calib, c["u"], c["v"], cube_size / 2)
            pts = vision.ray_plane(calib, c["us"], c["vs"], cube_size / 2)
            yaw = vision.square_yaw(pts[:, 0], pts[:, 1])
            in_bowl = None
            for bn, b in bowls.items():
                if math.hypot(p[0] - b["xyz"][0], p[1] - b["xyz"][1]) < b["radius_m"]:
                    in_bowl = bn
            if ar > 3.0:
                warn.append("%s blob at (%.0f,%.0f) is %.1fx a cube: two cubes touching?" % (colour, c["u"], c["v"], ar))
            cubes.append({"colour": colour, "xyz": [float(p[0]), float(p[1]), cube_size / 2], "yaw": float(yaw),
                          "pixel": [round(c["u"], 1), round(c["v"], 1)], "area_ratio": round(float(ar), 2),
                          "in_bowl": in_bowl})
    counts = {c: sum(1 for k in cubes if k["colour"] == c) for c in CUBE_CLASSES}
    res = {"cubes": cubes, "bowls": bowls, "counts": counts, "warnings": warn}
    if verbose:
        for name, b in bowls.items():
            print("bowl %-20s xyz=(%.3f, %.3f) r=%.3f px=(%.0f,%.0f)" % (name, b["xyz"][0], b["xyz"][1], b["radius_m"], *b["pixel"]))
        for k in cubes:
            print("cube %-10s xyz=(%.3f, %.3f, %.3f) yaw=%+.2f px=(%.0f,%.0f) area=%.2f in_bowl=%s" % (
                k["colour"], *k["xyz"], k["yaw"], *k["pixel"], k["area_ratio"], k["in_bowl"]))
        print("counts", counts, "warnings", warn)
    return res


def cubes_to_move(scene):
    """Cubes not yet in the bowl of their colour, nearest-to-robot first (smallest x)."""
    todo = [c for c in scene["cubes"] if c["in_bowl"] != BOWL_NAME[c["colour"]]]
    todo.sort(key=lambda c: c["xyz"][0])
    return todo
