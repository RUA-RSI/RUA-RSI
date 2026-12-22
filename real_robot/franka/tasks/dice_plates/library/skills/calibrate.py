"""Camera check: find the gripper in the side image at known tool positions and refit the side camera pose."""
import math
import numpy as np
from library.skills.vision import green_mask, rgb_int, components

# all >= 0.15 high: >= 6 cm above a 6-plate stack (~8 cm) or the 8 cm die wherever they stand
DEFAULT_POINTS = [(0.50, -0.22, 0.17), (0.50, 0.22, 0.17), (0.55, 0.0, 0.15), (0.68, -0.25, 0.16),
                  (0.68, 0.25, 0.16), (0.60, -0.08, 0.24), (0.50, 0.10, 0.22), (0.72, 0.02, 0.20)]


def find_fingertip(img, base_img, diff_thresh=60):
    """Lowest point of the green fingertips that appeared since `base_img` (closed gripper pointing down).
    Returns (u, v, n_pixels) or None if no green change was found."""
    diff = np.abs(rgb_int(img) - rgb_int(base_img)).sum(axis=2) > diff_thresh
    m = diff & green_mask(img)
    comps = components(m, min_px=20, step=1)
    if not comps:
        return None
    c = comps[0]
    # merge components close to the largest one (the two fingers can be split)
    us = [c["us"]]; vs = [c["vs"]]
    for o in comps[1:]:
        if abs(o["u"] - c["u"]) < 60 and abs(o["v"] - c["v"]) < 80:
            us.append(o["us"]); vs.append(o["vs"])
    us = np.concatenate(us); vs = np.concatenate(vs)
    vt = np.percentile(vs, 99)
    sel = vs >= vt - 5
    return float(us[sel].mean()), float(vt), int(len(us))


def camera_check(robot, points=None, yaw=math.pi / 2, apply=True, tip_below_tcp_m=0.0, max_rms_px=6.0):
    """Move the closed gripper (pointing down) to known tool positions, find the fingertips in the side image
    (difference to an image taken before the moves) and compare with robot.world_to_pixel.
    If the mean error is above ~3 px, refit the side camera pose from all points (fit_camera_pose) and,
    if apply and the fit rms <= max_rms_px, set it with set_camera_pose.
    points: list of (x, y, z) tool positions, clear of objects (z >= 0.10 above anything below).
    tip_below_tcp_m: how far the lowest fingertip pixel is below the tool point (0: TCP measured by touching the table).
    Returns {"before_px": [...per point errors...], "mean_before_px", "fit": {...} or None, "applied": bool,
             "after_px": [...], "pairs": [(u, v, x, y, z)], "missed": [points with no detection]}.
    If the first fit's rms > max_rms_px and >= 6 points, the worst point is dropped ("dropped") and the fit redone.
    Fails: few detections (gripper hidden or out of view) -> no fit; fit rms large -> not applied.
    Ends at home with the gripper open."""
    pts = list(points or DEFAULT_POINTS)
    robot.go_home()
    base = robot.observe()["cameras"]["side"]["rgb"].copy()
    robot.close_gripper()
    uv, xyz, before, missed = [], [], [], []
    for p in pts:
        r = robot.move_to(list(p), yaw=yaw)
        robot.wait(3)
        o = robot.observe()
        e = o["state"]["eef_pos"]
        tip = [e[0], e[1], e[2] - tip_below_tcp_m]
        f = find_fingertip(o["cameras"]["side"]["rgb"], base)
        pu, pv, _ = robot.world_to_pixel("side", tip)
        if f is None or not (5 < pu < 955 and 5 < pv < 535):
            missed.append(list(p)); continue
        uv.append([f[0], f[1]]); xyz.append(tip)
        before.append([round(f[0] - pu, 1), round(f[1] - pv, 1)])
    robot.go_home()
    out = {"before_px": before, "pairs": [[*a, *b] for a, b in zip(uv, xyz)], "missed": missed,
           "mean_before_px": round(float(np.mean([math.hypot(*d) for d in before])), 1) if before else None,
           "fit": None, "applied": False, "after_px": None}
    if len(uv) >= 5 and out["mean_before_px"] > 3.0:
        cal = robot.observe()["cameras"]["side"]["calib"]
        fit = robot.fit_camera_pose("side", uv, xyz, guess={"pos": cal["pos"], "rot": cal["rot"]})
        out["fit"] = {"pos": [round(float(x), 4) for x in fit["pos"]], "rms_px": round(float(fit["rms_px"]), 2),
                      "max_px": round(float(fit["max_px"]), 2),
                      "shift_m": round(float(np.linalg.norm(np.array(fit["pos"]) - np.array(cal["pos"]))), 4)}
        if fit["rms_px"] > max_rms_px and len(uv) >= 6:   # one outlier (a bad detection): drop the worst, refit
            w = int(np.argmax(fit["per_point_px"]))
            out["dropped"] = [uv[w], xyz[w]]
            uv = uv[:w] + uv[w + 1:]; xyz = xyz[:w] + xyz[w + 1:]
            fit = robot.fit_camera_pose("side", uv, xyz, guess={"pos": cal["pos"], "rot": cal["rot"]})
            out["fit"].update({"pos": [round(float(x), 4) for x in fit["pos"]], "rms_px": round(float(fit["rms_px"]), 2),
                               "max_px": round(float(fit["max_px"]), 2),
                               "shift_m": round(float(np.linalg.norm(np.array(fit["pos"]) - np.array(cal["pos"]))), 4)})
        if apply and fit["rms_px"] <= max_rms_px:
            robot.set_camera_pose("side", fit["pos"], fit["rot"])
            out["applied"] = True
            after = []
            for (u, v), p in zip(uv, xyz):
                pu, pv, _ = robot.world_to_pixel("side", p)
                after.append([round(u - pu, 1), round(v - pv, 1)])
            out["after_px"] = after
    return out
