"""Locate objects from the calibrated side camera and refine with the wrist camera (no depth: known heights)."""
import math
import numpy as np
from library.skills.manip import travel
from library.skills.vision import (color_distance_mask, seed_color, grow_region, blob_stats, green_mask, dilate)


def wrap_yaw(a):
    """Map an angle to [-pi/2, pi/2) (a grasp yaw and yaw+pi are the same)."""
    return (a + math.pi / 2) % math.pi - math.pi / 2


def _blob_world(robot, cam, mask, z):
    vs, us = np.nonzero(mask)
    if len(us) > 1500:
        k = np.linspace(0, len(us) - 1, 1500).astype(int)
        us, vs = us[k], vs[k]
    P = np.array([robot.pixel_to_plane(cam, float(u), float(v), z) for u, v in zip(us, vs)])
    c = P[:, :2].mean(axis=0)
    d = P[:, :2] - c
    cov = d.T @ d / max(len(d) - 1, 1)
    w, V = np.linalg.eigh(cov)
    ax = V[:, 1]
    long_yaw = math.atan2(ax[1], ax[0])
    proj_l = d @ ax
    proj_w = d @ V[:, 0]
    length = float(np.percentile(proj_l, 98) - np.percentile(proj_l, 2))
    width = float(np.percentile(proj_w, 98) - np.percentile(proj_w, 2))
    return c, long_yaw, length, width


def locate_object(robot, u, v, z_mid, tol=25, ref_rgb=None, camera="side", exclude_green_pads=True, max_radius_px=60):
    """Segment the object around side-image pixel (u, v) by colour and measure it on the plane z = z_mid.

    u, v: a pixel on the object in the CURRENT side image (960x540). z_mid: assumed height (m, base frame) of the
    object's visible surface centre (e.g. basket floor + half the object's thickness). ref_rgb: colour to match
    (default: median colour at the seed). tol: colour tolerance (smaller = tighter). max_radius_px: the blob is cut
    to this radius around the seed (60 px ~ 6 cm in the side image: give a seed near the toy's middle; for the
    banana/corn (long) use 90).
    Returns {'xyz' [x, y, z_mid], 'long_yaw', 'grasp_yaw' (fingers close across the long axis), 'length_m',
             'width_m', 'n_px', 'pixel' [u, v] centroid, 'ref_rgb', 'bbox'} or {'error': ...}.
    Fails if: the colour leaks into a neighbour of similar colour (length/width too big: lower tol, check bbox),
    the object is partly hidden (centroid biased, length too short), wrong z_mid (xy shifts ~0.45 * dz along x).
    """
    obs = robot.observe()
    rgb = obs["cameras"][camera]["rgb"]
    ref = seed_color(rgb, u, v) if ref_rgb is None else np.asarray(ref_rgb, float)
    m = color_distance_mask(rgb, ref, tol)
    if exclude_green_pads:
        m &= ~dilate(green_mask(rgb), 2)
    reg = grow_region(m, (u, v), max_radius=max_radius_px)
    st = blob_stats(reg)
    if st is None or st["n"] < 30:
        return {"error": "no blob at seed", "ref_rgb": ref.round().tolist(), "n_px": 0 if st is None else st["n"]}
    c, ly, L, W = _blob_world(robot, camera, reg, z_mid)
    return {"xyz": [float(c[0]), float(c[1]), float(z_mid)], "long_yaw": round(wrap_yaw(ly), 3),
            "grasp_yaw": round(wrap_yaw(ly + math.pi / 2), 3), "length_m": round(L, 3), "width_m": round(W, 3),
            "n_px": st["n"], "pixel": [round(st["u"], 1), round(st["v"], 1)], "ref_rgb": ref.round().tolist(),
            "bbox": [st["umin"], st["vmin"], st["umax"], st["vmax"]]}


def wrist_refine(robot, xyz, ref_rgb, z_mid, yaw=None, hover=0.20, tol=25, max_radius_px=130):
    """Hover the tool point `hover` m above xyz (fingers along `yaw`), segment the object (colour ref_rgb) in the wrist
    image nearest to where xyz projects, and re-measure it on the plane z = z_mid. Robot stays hovering.
    Returns {'xyz', 'grasp_yaw', 'long_yaw', 'length_m', 'width_m', 'shift_m' (refined - given, xy), 'pixel',
             'expected_pixel', 'n_px'} or {'error', 'expected_pixel'}.
    Fails if: the object is not in the wrist view (hover lower/higher or move), a similar colour nearby is chosen
    (check 'pixel' vs 'expected_pixel' and the wrist image), green pads masked out a green object (cabbage).
    """
    tgt = [xyz[0], xyz[1], max(z_mid + hover, 0.25)]
    travel(robot, tgt, yaw=yaw, safe_z=tgt[2])
    robot.wait(3)
    obs = robot.observe()
    rgb = obs["cameras"]["wrist"]["rgb"]
    eu, ev, _ = robot.world_to_pixel("wrist", [xyz[0], xyz[1], z_mid])
    m = color_distance_mask(rgb, np.asarray(ref_rgb, float), tol) & ~dilate(green_mask(rgb), 3)
    reg = grow_region(m, (eu, ev), max_radius=max_radius_px)
    if reg.sum() < 50:
        # search a wider window around the expected pixel
        h, w = m.shape
        vs, us = np.nonzero(m)
        if len(us):
            k = np.argmin((us - eu) ** 2 + (vs - ev) ** 2)
            if (us[k] - eu) ** 2 + (vs[k] - ev) ** 2 < 120 ** 2:
                reg = grow_region(m, (us[k], vs[k]), max_radius=max_radius_px)
    st = blob_stats(reg)
    if st is None or st["n"] < 50:
        return {"error": "object not found in wrist image", "expected_pixel": [round(eu), round(ev)]}
    c, ly, L, W = _blob_world(robot, "wrist", reg, z_mid)
    return {"xyz": [float(c[0]), float(c[1]), float(z_mid)], "grasp_yaw": round(wrap_yaw(ly + math.pi / 2), 3),
            "long_yaw": round(wrap_yaw(ly), 3), "length_m": round(L, 3), "width_m": round(W, 3),
            "shift_m": [round(float(c[0] - xyz[0]), 4), round(float(c[1] - xyz[1]), 4)],
            "pixel": [round(st["u"]), round(st["v"])], "expected_pixel": [round(eu), round(ev)], "n_px": st["n"]}


def _pixel_ray(robot, cam, u, v):
    a = np.array(robot.pixel_to_plane(cam, float(u), float(v), 0.0))
    b = np.array(robot.pixel_to_plane(cam, float(u), float(v), 0.10))
    d = b - a
    return a, d / np.linalg.norm(d)


def triangulate(rays):
    """Least-squares point closest to a list of (point, unit direction) rays. Returns (xyz, rms distance in m)."""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for p, d in rays:
        M = np.eye(3) - np.outer(d, d)
        A += M
        b += M @ p
    X = np.linalg.solve(A, b)
    res = [np.linalg.norm((np.eye(3) - np.outer(d, d)) @ (X - p)) for p, d in rays]
    return X, float(np.sqrt(np.mean(np.square(res))))


def wrist_view_tcp(robot, target_xyz, pixel=(480, 300), cam_above=0.33, min_tcp_z=0.22):
    """Tool position (same yaw as now, pointing down) from which the wrist camera sees target_xyz at `pixel`, with the
    camera cam_above m above the target. Uses the current wrist calibration (the camera moves rigidly with the tool).
    The wrist camera looks obliquely (an object straight below the tool is at/above the image top edge), so look from
    an offset. Returns [x, y, z]."""
    st = robot.state()
    cal = robot.observe()["cameras"]["wrist"]["calib"]
    R, cpos = np.asarray(cal["rot"], float), np.asarray(cal["pos"], float)
    off = cpos - np.asarray(st["eef_pos"], float)
    d = R @ np.array([(pixel[0] - cal["cx"]) / cal["fx"], -(pixel[1] - cal["cy"]) / cal["fy"], -1.0])
    t = cam_above / -d[2]
    cam = np.asarray(target_xyz, float) - t * d
    tcp = cam - off
    tcp[2] = max(tcp[2], min_tcp_z)
    return [float(c) for c in tcp]


def wrist_measure_3d(robot, xyz, ref_rgb, z_guess, yaw=None, views=((400, 110), (560, 230)), tol=25,
                     max_radius_px=110):
    """Measure an object's visible-surface centre in 3D (incl. its HEIGHT) from two wrist views in which the guess
    point appears at the pixels `views` (camera ~0.33 m above it). The default pixels lie in the gap between the two
    fingers (the fingers hide the lower left and lower right of the wrist image). The object is segmented by colour ref_rgb
    nearest to where (xyz[0], xyz[1], z_guess) projects. Robot ends hovering at the second view.
    Returns {'xyz' (triangulated), 'ray_gap_m' (rays' rms distance: > 0.01 = the two views saw different things),
             'pixels'} or {'error'}.
    Fails if: object not segmented in one view (hidden by a neighbour or by the fingers), similar colour nearby.
    """
    rays, pix = [], []
    guess = [xyz[0], xyz[1], z_guess]
    cur = robot.state()["eef_pos"]
    if yaw is not None:
        robot.move_to([cur[0], cur[1], max(cur[2], 0.25)], yaw=yaw)
    for pu, pv in views:
        tgt = wrist_view_tcp(robot, guess, pixel=(pu, pv))
        travel(robot, tgt, safe_z=max(tgt[2], 0.25))
        robot.wait(3)
        rgb = robot.observe()["cameras"]["wrist"]["rgb"]
        eu, ev, _ = robot.world_to_pixel("wrist", guess)
        m = color_distance_mask(rgb, np.asarray(ref_rgb, float), tol) & ~dilate(green_mask(rgb), 3)
        reg = grow_region(m, (eu, ev), max_radius=max_radius_px)
        st = blob_stats(reg)
        if st is None or st["n"] < 50:
            vs, us = np.nonzero(m)
            if len(us):
                k = np.argmin((us - eu) ** 2 + (vs - ev) ** 2)
                if (us[k] - eu) ** 2 + (vs[k] - ev) ** 2 < 120 ** 2:
                    reg = grow_region(m, (us[k], vs[k]), max_radius=max_radius_px)
                    st = blob_stats(reg)
        if st is None or st["n"] < 50:
            return {"error": "not found in wrist view u=%d" % pu, "expected_pixel": [round(eu), round(ev)]}
        pix.append([round(st["u"]), round(st["v"]), st["n"]])
        rays.append(_pixel_ray(robot, "wrist", st["u"], st["v"]))
    X, gap = triangulate(rays)
    return {"xyz": [round(float(c), 4) for c in X], "ray_gap_m": round(gap, 4), "pixels": pix}
