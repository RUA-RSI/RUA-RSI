"""Side-camera check: move the tool point to known positions, find the green fingertips in the side image, compare with
robot.world_to_pixel, and refit the side camera pose if the error is large."""
import math
import numpy as np
from library.skills.vision import green_mask, changed_mask, centroid

# in front of the cup row (cups at x ~0.46-0.49, top z ~0.10): x >= 0.58 keeps the fingers 5+ cm clear of the cups
DEFAULT_POINTS = [(0.60, -0.30, 0.12), (0.60, 0.30, 0.12), (0.72, -0.20, 0.08), (0.72, 0.20, 0.08),
                  (0.66, 0.0, 0.20), (0.62, 0.10, 0.06), (0.70, -0.05, 0.14), (0.58, -0.12, 0.18)]
# low points: the fingertip ends are then the lowest green in the image, never hidden by the hand
LOW_POINTS = [(0.60, -0.30, 0.03), (0.60, 0.30, 0.03), (0.75, -0.25, 0.03), (0.75, 0.25, 0.03),
              (0.68, 0.0, 0.03), (0.62, 0.12, 0.08), (0.72, -0.08, 0.12), (0.64, -0.15, 0.06)]
TRAVEL_Z = 0.22


def finger_bottom(mask, roi=None, min_px=40, band_px=4):
    """(u, v, n): midpoint of the lowest parts of the two fingers in a mask of green fingertip pixels (the mask is
    split at its median column into a left and a right finger; for each, the mean u and 98th-percentile v of the pixels
    within band_px of its bottom). Assumes the fingers close along image u (yaw = pi/2 for the side camera).
    None if fewer than min_px pixels or one finger is missing."""
    m = mask
    u0 = v0 = 0
    if roi is not None:
        u0, v0, u1, v1 = [int(round(x)) for x in roi]
        u0, v0 = max(u0, 0), max(v0, 0)
        m = mask[v0:max(v1, v0 + 1), u0:max(u1, u0 + 1)]
    vs, us = np.nonzero(m)
    if len(us) < min_px:
        return None
    split = np.median(us)
    ends = []
    for sel in (us < split, us >= split):
        if sel.sum() < min_px // 4:
            return None
        vb = float(np.percentile(vs[sel], 98))
        band = sel & (vs >= vb - band_px)
        ends.append((float(us[band].mean()), vb))
    return (ends[0][0] + ends[1][0]) / 2 + u0, (ends[0][1] + ends[1][1]) / 2 + v0, int(len(us))


def camera_check(robot, points=LOW_POINTS, yaw=math.pi / 2, pad_dz=-0.015, feature="bottom", refit_px=6.0,
                 max_rms_px=6.0, apply=True, go_home_first=True):
    """Moves the tool point to each of `points` (base frame, clear of all objects: keep z >= 0.16 near cups), finds the
    green fingertips (a finger whose black pad faces the camera can hide its green: u can be off by 10-40 px) in the side image (green pixels that changed versus a reference image taken at home, where the
    gripper is out of the side view) and compares their lowest part (feature="bottom": the fingertip ends, taken to be
    pad_dz below the tool point) or their centroid (feature="centroid": biased 2-5 cm above the tool point and varying
    with the view, do not refit from it) with world_to_pixel(tool point + (0, 0, pad_dz)).
    If the mean error is above `refit_px` and >= 4 points were found, fits the side pose (robot.fit_camera_pose) and,
    if the fit rms is below `max_rms_px` and `apply`, sets it. Ends at home.
    Returns {"n_found", "err_before_px" (per point), "mean_err_px", "mean_offset_uv" (detected - predicted),
             "fit": {...} or None, "applied": bool, "err_after_px" (per point, with the new pose), "points": [...]}.
    Fails: fingertips not found (occluded, lighting: n_found small), fit rms large (wrong detections: inspect images)."""
    if go_home_first:
        robot.go_home()
    ref = robot.observe()["cameras"]["side"]["rgb"]
    uv, xyz, rec = [], [], []
    for p in points:
        robot.move_to([p[0], p[1], max(p[2], TRAVEL_Z)], yaw=yaw, max_steps=250)
        r = robot.move_to(list(p), yaw=yaw, max_steps=250)
        robot.wait(3)
        img = robot.observe()["cameras"]["side"]["rgb"]
        tcp = robot.state()["eef_pos"]
        target = [tcp[0], tcp[1], tcp[2] + pad_dz]
        pu, pv, _ = robot.world_to_pixel("side", target)
        m = green_mask(img) & changed_mask(img, ref)
        detector = finger_bottom if feature == "bottom" else centroid
        c = detector(m, roi=(pu - 120, pv - 160, pu + 120, pv + 120), min_px=40)
        if c is None:
            c = detector(m, min_px=40)
        entry = {"target": [round(t, 4) for t in target], "pred_uv": [round(pu, 1), round(pv, 1)], "reached": r.get("reached")}
        if c is not None:
            entry["found_uv"] = [round(c[0], 1), round(c[1], 1)]
            entry["n_px"] = c[2]
            uv.append([c[0], c[1]])
            xyz.append(target)
        rec.append(entry)
        robot.move_to([p[0], p[1], max(p[2], TRAVEL_Z)], yaw=yaw, max_steps=250)
    robot.go_home()
    out = {"n_found": len(uv), "points": rec, "fit": None, "applied": False}
    if not uv:
        out["mean_err_px"] = None
        return out
    pred = np.array([robot.world_to_pixel("side", x)[:2] for x in xyz])
    det = np.array(uv)
    err = np.linalg.norm(det - pred, axis=1)
    out["err_before_px"] = [round(float(e), 1) for e in err]
    out["mean_err_px"] = round(float(err.mean()), 1)
    out["mean_offset_uv"] = [round(float(x), 1) for x in (det - pred).mean(axis=0)]
    if len(uv) >= 4 and err.mean() > refit_px:
        cal = robot.observe()["cameras"]["side"]["calib"]
        guess = {"pos": cal["pos"], "rot": cal["rot"]} if cal.get("pos") is not None else None
        fit = robot.fit_camera_pose("side", uv, xyz, guess=guess)
        out["fit"] = {"rms_px": round(float(fit["rms_px"]), 2), "max_px": round(float(fit["max_px"]), 2),
                      "pos": [round(float(x), 4) for x in fit["pos"]]}
        if apply and fit["rms_px"] < max_rms_px:
            robot.set_camera_pose("side", fit["pos"], fit["rot"])
            out["applied"] = True
            out["fit"]["rot"] = [[float(x) for x in row] for row in np.asarray(fit["rot"])]
            pred2 = np.array([robot.world_to_pixel("side", x)[:2] for x in xyz])
            out["err_after_px"] = [round(float(e), 1) for e in np.linalg.norm(det - pred2, axis=1)]
            c0 = np.asarray(cal["pos"], float) if cal.get("pos") is not None else None
            if c0 is not None:
                out["pos_change_m"] = round(float(np.linalg.norm(np.asarray(fit["pos"], float) - c0)), 4)
    return out
