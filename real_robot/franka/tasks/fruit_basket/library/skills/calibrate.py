"""Side-camera check / refinement by showing the gripper to the camera at known tool positions."""
import math
import numpy as np
from library.skills.manip import travel
from library.skills.vision import green_mask, changed_mask, dilate, blob_stats

# Where the visible green pad pixels sit relative to the tool point, as a base-frame offset (the pads extend above the
# tool point). Measured in the world with the station's own hand model and a known camera (see harness.md).
# Feature: the lowest 15 % (largest v) of the newly-appeared green pixels with the gripper CLOSED and yaw = 0 (the
# fingertip seen below the hand). Measured in the world (station hand model, exact camera): it sits at
# tool point + PAD_OFFSET, median residual ~3 px over the default points.
PAD_OFFSET = (-0.02, 0.0, 0.0125)

# Points must be far enough from the camera (x <= ~0.62) that the fingertip shows below the hand, and low enough to be
# in the image (top edge). Over the EMPTY colander (y < 0) and the gap (y ~ 0) >= 0.16 m; over the FULL right bowl
# (y > 0.05) >= 0.25 m: a toy pile reaches ~0.12 m and a hand at 0.15-0.16 m knocked the corn out of the bowl in
# the world test. Visited in this order with straight segmented moves.
DEFAULT_POINTS = [
    (0.50, -0.28, 0.16), (0.56, -0.20, 0.17), (0.62, -0.30, 0.18), (0.58, -0.12, 0.22),
    (0.52, 0.0, 0.18), (0.47, 0.12, 0.25), (0.60, 0.14, 0.28), (0.50, 0.26, 0.25),
    (0.62, 0.30, 0.27),
]


def detect_gripper(rgb_now, rgb_prev, min_px=25):
    """Green fingertip pixels that are new in rgb_now relative to rgb_prev (the gripper moved there).
    Returns blob_stats dict (centroid 'u','v', pixel count 'n') or None if fewer than min_px pixels."""
    gn = green_mask(rgb_now)
    gp = dilate(green_mask(rgb_prev), 2)
    m = gn & ~gp & changed_mask(rgb_now, rgb_prev)
    st = blob_stats(m)
    if st is None or st["n"] < min_px:
        return None
    vs, us = np.nonzero(m)
    k = vs >= np.percentile(vs, 85)
    st["u"], st["v"] = float(us[k].mean()), float(vs[k].mean())
    return st


def calibrate_side(robot, measured_pos=None, measured_rot=None, points=None, yaw=0.0,
                   pad_offset=PAD_OFFSET, refit_px=8.0, apply=True):
    """Check the side camera pose against the gripper and refit it if needed.

    If the robot reports no side pose yet, `measured_pos`/`measured_rot` (base frame, MuJoCo convention) are set first.
    Closes the gripper, moves the tool point (yaw 0) to each of `points` (base frame, >= 0.15 m high, clear of baskets
    and toys), finds the lowest part of the newly-appeared green fingertip in the side image and compares it with
    robot.world_to_pixel(tool + pad_offset). The fingertip-feature model is good to ~3 px (up to ~12 px at the image
    edge), so a median error below ~8 px means the pose is fine (no refit).
    If the median error > refit_px and >= 6 points were seen, fits a new pose (robot.fit_camera_pose) and, if `apply`
    and the fit's rms is lower than the current error, sets it (robot.set_camera_pose). Ends at home.
    Returns {'n_seen', 'err_before_px' (per point), 'median_before_px', 'mean_offset_px' [du,dv], 'refit',
             'fit_rms_px', 'fit_max_px', 'err_after_px', 'pos', 'rot', 'uv', 'xyz', 'steps'}.
    Fails if: green pads not found (occluded, wrong colour thresholds) -> n_seen small; a point unreachable.
    """
    s0 = robot.state()["steps_used"]
    cal = robot.observe()["cameras"]["side"]["calib"]
    if cal.get("pos") is None:
        if measured_pos is None:
            raise ValueError("side camera has no pose; pass measured_pos/measured_rot")
        robot.set_camera_pose("side", list(measured_pos), np.asarray(measured_rot).tolist())
    pts = points or DEFAULT_POINTS
    robot.close_gripper()
    prev = robot.observe()["cameras"]["side"]["rgb"]
    uv, xyz, err, offs = [], [], [], []
    for p in pts:
        r = robot.move_to(list(p), yaw=yaw, segment_m=0.06, max_steps=400)
        robot.wait(3)
        obs = robot.observe()
        rgb = obs["cameras"]["side"]["rgb"]
        st = detect_gripper(rgb, prev)
        prev = rgb
        if st is None:
            continue
        tcp = np.array(robot.state()["eef_pos"])
        X = tcp + np.array(pad_offset)
        pu, pv, _ = robot.world_to_pixel("side", X.tolist())
        uv.append([st["u"], st["v"]])
        xyz.append(X.tolist())
        err.append(float(math.hypot(st["u"] - pu, st["v"] - pv)))
        offs.append([st["u"] - pu, st["v"] - pv])
    out = {"n_seen": len(uv), "err_before_px": [round(e, 1) for e in err],
           "median_before_px": float(np.median(err)) if err else None,
           "mean_offset_px": np.mean(offs, axis=0).round(1).tolist() if offs else None,
           "refit": False, "uv": uv, "xyz": xyz}
    if len(uv) >= 6 and out["median_before_px"] > refit_px:
        cal = robot.observe()["cameras"]["side"]["calib"]
        fit = robot.fit_camera_pose("side", uv, xyz, guess={"pos": cal["pos"], "rot": cal["rot"]})
        per = np.asarray(fit["per_point_px"], float)
        if len(uv) >= 7 and per.max() > 3 * max(float(np.median(per)), 1.0):
            keep = [i for i in range(len(uv)) if i != int(per.argmax())]   # drop one bad detection, refit
            uv, xyz = [uv[i] for i in keep], [xyz[i] for i in keep]
            fit = robot.fit_camera_pose("side", uv, xyz, guess={"pos": cal["pos"], "rot": cal["rot"]})
            out["dropped_point"] = int(per.argmax())
        out["fit_rms_px"], out["fit_max_px"] = fit["rms_px"], fit["max_px"]
        out["pos"] = np.asarray(fit["pos"]).tolist()
        out["rot"] = np.asarray(fit["rot"]).tolist()
        if apply and fit["rms_px"] < out["median_before_px"]:
            robot.set_camera_pose("side", fit["pos"], fit["rot"])
            out["refit"] = True
            e2 = []
            for (u, v), X in zip(uv, xyz):
                pu, pv, _ = robot.world_to_pixel("side", X)
                e2.append(round(math.hypot(u - pu, v - pv), 1))
            out["err_after_px"] = e2
    travel(robot, [0.40, 0.0, 0.30], safe_z=0.30)
    robot.go_home()
    cal = robot.observe()["cameras"]["side"]["calib"]
    out["pos_now"] = np.asarray(cal["pos"]).tolist()
    out["steps"] = robot.state()["steps_used"] - s0
    return out
