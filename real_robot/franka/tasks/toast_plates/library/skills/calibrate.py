"""Side-camera check / refit: move the tool point (gripper CLOSED, fingers pointing down) to known positions,
find the fingertips in the side image by image difference + colour, compare with robot.world_to_pixel, refit."""
import numpy as np
from library.skills.util import mask_color, rest

# Default probe points: above the table, in front of / beside the objects (the plates are random: the probe heights
# keep the closed tips >= 4 cm above a 2 cm plate rim), spread over the image. The side camera does not see the tips
# for x < ~0.5 (the hand hides them).
DEFAULT_POINTS = [
    [0.56, -0.30, 0.07], [0.56, 0.30, 0.07], [0.63, -0.17, 0.06], [0.63, 0.17, 0.06],
    [0.72, -0.30, 0.09], [0.72, 0.30, 0.09], [0.60, -0.08, 0.14], [0.60, 0.10, 0.14],
]


def find_tips_px(rgb_before, rgb_after, pred_uv, radius=80, min_px=30):
    """Find the closed fingertips in `rgb_after` near the predicted pixel: pixels that changed between the two images
    AND are green (pads) or yellow (mounts), within `radius` px of pred_uv. Returns (u, v, n_px): v = lowest such row
    (98th percentile; the tips point down), u = mean column of the finger pixels in the lowest 8 rows.
    Returns None if fewer than min_px finger pixels changed (gripper hidden / out of view)."""
    diff = np.abs(rgb_after.astype(int) - rgb_before.astype(int)).sum(-1) > 60
    fing = mask_color(rgb_after, "green") | mask_color(rgb_after, "yellow")
    m = diff & fing
    H, W = m.shape
    u0, v0 = int(pred_uv[0]), int(pred_uv[1])
    sub = np.zeros_like(m)
    sub[max(0, v0 - radius):min(H, v0 + radius), max(0, u0 - radius):min(W, u0 + radius)] = True
    m = m & sub
    ys, xs = np.nonzero(m)
    if len(ys) < min_px:
        return None
    vlow = float(np.percentile(ys, 98))
    sel = ys >= vlow - 8
    return float(xs[sel].mean()), vlow, int(len(ys))


def _fit(robot, uv, xyz, cal):
    try:
        return robot.fit_camera_pose("side", uv, xyz, guess={"pos": cal["pos"], "rot": cal["rot"]})
    except Exception:
        return robot.fit_camera_pose("side", uv, xyz)


def _robust_fit(robot, uv, xyz, cal, fit, max_drop=2):
    """Leave-one-out outlier removal: while rms > 3 px and >= 6 points, drop the point whose removal lowers the rms
    most (if the new rms is < 0.6 x the old). Returns (fit, indices dropped)."""
    idx = list(range(len(uv)))
    dropped = []
    while len(dropped) < max_drop and len(idx) >= 6 and float(fit.get("rms_px", 99)) > 3.0:
        best = None
        for j in idx:
            k = [i for i in idx if i != j]
            f = _fit(robot, [uv[i] for i in k], [xyz[i] for i in k], cal)
            if best is None or f["rms_px"] < best[1]["rms_px"]:
                best = (j, f)
        if best[1]["rms_px"] < 0.6 * float(fit["rms_px"]):
            idx.remove(best[0])
            dropped.append(best[0])
            fit = best[1]
        else:
            break
    return fit, dropped


def camera_check(robot, points=None, yaw=0.0, refit=True, max_err_px=4.0, tip_offset_m=(0.010, 0.0, 0.0)):
    """Close the gripper, park the arm out of view (tool (0.36, 0, 0.45)), take a reference side image, then move the
    tool point to each probe point (yaw 0) and find the closed tips (find_tips_px). Compares with
    robot.world_to_pixel(tool point + tip_offset_m) (the lowest visible tip pixel at yaw 0 is the front finger's outer
    bottom edge, ~1 cm toward +x of the tool point: world-checked on the station's hand model). If the mean error > max_err_px and >= 5 points were found, fits a
    new side pose (robot.fit_camera_pose, guess = current pose) and APPLIES it only if its rms is < 0.5 x the old mean
    error and < 6 px (so a bad detection cannot make things worse).
    Ends with the gripper OPEN at (0.40, 0, 0.40), at rest.
    Returns {"per_point": [(xyz, pred_uv, found_uv, err_px)], "n_found", "mean_err_px", "mean_offset_uv",
    "offset_std_px", "refit": {"rms_px", "max_px", "dpos_m", "applied"} or None, "after_err_px"}.
    Fails: tips hidden (n_found < 5: no refit; look at the side images yourself); a detection on a plate/other green
    object (one point's error far from the others: drop it and refit by hand with robot.fit_camera_pose)."""
    pts = points or DEFAULT_POINTS
    robot.close_gripper()
    robot.move_to([0.36, 0.0, 0.45], yaw=yaw, max_steps=300)
    rest(robot)
    base = robot.observe()["cameras"]["side"]["rgb"].copy()
    res, uv, xyz = [], [], []
    off = np.array(tip_offset_m, float)
    for p in pts:
        robot.move_to([p[0], p[1], max(p[2], 0.14)], yaw=yaw, max_steps=250)
        robot.move_to(p, yaw=yaw, max_steps=150)
        rest(robot)
        obs = robot.observe()
        tp = np.array(robot.state()["eef_pos"], float)
        pred = robot.world_to_pixel("side", list(tp + off))
        f = find_tips_px(base, obs["cameras"]["side"]["rgb"], pred[:2])
        if f is None:
            res.append((list(np.round(tp, 4)), [round(pred[0], 1), round(pred[1], 1)], None, None))
            continue
        e = float(np.hypot(f[0] - pred[0], f[1] - pred[1]))
        res.append((list(np.round(tp, 4)), [round(pred[0], 1), round(pred[1], 1)], [round(f[0], 1), round(f[1], 1)],
                    round(e, 1)))
        uv.append([f[0], f[1]])
        xyz.append(list(tp + off))
    errs = [r[3] for r in res if r[3] is not None]
    offs = [(r[2][0] - r[1][0], r[2][1] - r[1][1]) for r in res if r[3] is not None]
    out = {"per_point": res, "n_found": len(errs),
           "mean_err_px": round(float(np.mean(errs)), 1) if errs else None,
           "mean_offset_uv": [round(float(np.mean([o[0] for o in offs])), 1),
                              round(float(np.mean([o[1] for o in offs])), 1)] if offs else None,
           "offset_std_px": [round(float(v), 1) for v in np.array(offs).std(0)] if offs else None,
           "refit": None, "after_err_px": None}
    if refit and len(errs) >= 5 and out["mean_err_px"] > max_err_px:
        cal = robot.observe()["cameras"]["side"]["calib"]
        fit = _fit(robot, uv, xyz, cal)
        fit, dropped = _robust_fit(robot, uv, xyz, cal, fit)
        if dropped:
            out["dropped_points"] = dropped
        rms = float(fit.get("rms_px", 99))
        out["refit"] = {"rms_px": round(rms, 2), "max_px": round(float(fit.get("max_px", 99)), 2),
                        "dpos_m": [round(float(v), 4) for v in np.array(fit["pos"]) - np.array(cal["pos"])],
                        "applied": False}
        if rms < 0.5 * out["mean_err_px"] and rms < 6.0:
            robot.set_camera_pose("side", fit["pos"], fit["rot"])
            out["refit"]["applied"] = True
            e2 = []
            for (u, v), q in zip(uv, xyz):
                pp = robot.world_to_pixel("side", q)
                e2.append(float(np.hypot(u - pp[0], v - pp[1])))
            out["after_err_px"] = round(float(np.mean(e2)), 1)
    s = robot.state()
    if s["eef_pos"][2] < 0.25:
        robot.move_delta([0, 0, 0.25 - s["eef_pos"][2]])
    robot.open_gripper()
    robot.move_to([0.40, 0.0, 0.40], yaw=0.0)
    rest(robot)
    return out
