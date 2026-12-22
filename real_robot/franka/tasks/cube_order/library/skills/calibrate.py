"""Side-camera calibration: move the tool point to known positions, find the fingertips in the side image, fit the pose."""
import math
import numpy as np
from library.skills import vision


def find_gripper(ref_rgb, rgb, min_px=30, band_px=10):
    """Find the fingertips in `rgb` by differencing with `ref_rgb` (same camera, arm elsewhere).

    Changed pixels that are saturated green or yellow in `rgb` (the pads and mounts) but were not green/yellow in
    `ref_rgb` (a shaded green or yellow cube is not the gripper) are kept; the fingertips point
    down, so the lowest band (largest v) of each finger's blob is its tip. Returns (u, v, n_fingers): the mean of the
    two fingers' tips (n_fingers 2), or of one (n_fingers 1: biased sideways by half the finger spread), or None. Fails if the gripper is out of view or hidden
    behind the arm, or if another green/yellow object moved between the two images.
    """
    d = np.abs(rgb.astype(np.int16) - ref_rgb.astype(np.int16)).max(-1)
    h, s, v = vision.hsv(rgb)
    col = (s > 0.35) & (v > 50) & (h >= 40) & (h < 175)
    h0, s0, v0 = vision.hsv(ref_rgb)
    was_col = (s0 > 0.3) & (h0 >= 35) & (h0 < 180)  # a green/yellow cube that only got shaded is not the gripper
    m = (d > 35) & col & ~was_col
    m = vision.erode(m, 1)
    lab, n = vision.label(m)
    if n == 0:
        return None
    sizes = np.bincount(lab.ravel())[1:]
    order = np.argsort(-sizes)
    if sizes[order[0]] < min_px:
        return None
    blobs = [lab == order[0] + 1]
    y0, x0 = np.nonzero(blobs[0])
    for k in order[1:4]:
        if sizes[k] < min_px / 3:
            break
        yk, xk = np.nonzero(lab == k + 1)
        # the other finger: beside the first one (similar rows), not too far sideways
        if abs(xk.mean() - x0.mean()) < 200 and abs(yk.mean() - y0.mean()) < 60 and abs(xk.mean() - x0.mean()) > 8:
            blobs.append(lab == k + 1)
            break
    tips = []
    for b in blobs:
        ys, xs = np.nonzero(b)
        vmax = np.percentile(ys, 99)
        sel = ys >= vmax - band_px
        tips.append((float(np.median(xs[sel])), float(np.median(ys[sel]))))
    u = sum(t[0] for t in tips) / len(tips)
    v = sum(t[1] for t in tips) / len(tips)
    return u, v, len(tips)


def calibrate_side(robot, guess_pos, guess_rot, points, yaw=math.pi / 2, dz_range=(0.0, 0.0), dz_step=0.01,
                   park=None, max_steps_per_move=150):
    """Calibrate the side camera's pose. One phase; ends at rest above the last point (then moves to `park` if given).

    Sets the guess, records a reference side image at the current pose, then for each tool-point position in `points`
    (base frame, above the table and clear of objects, spread over the work area and at 2+ heights) moves there,
    finds the fingertips (find_gripper vs the reference image). yaw = pi/2 puts the two fingers left and right of the
    hand in the side view; with yaw = 0 the front finger and the hand hide the other one and pairs the pixel with the commanded tool point.
    The detected pixel is the lowest visible green/yellow finger part, not exactly the tool point. NOTE: a constant
    offset o between that feature and the tool point cannot be seen in the fit (it moves the fitted camera by -o);
    it then shifts table measurements by about -o_xy + 0.4*o_z along x. So dz_range defaults to (0, 0) (no search);
    pass dz_range=(d, d) to assume the feature is d above the tool point. The y (image u) direction is the accurate one.
    Sets the fitted pose with robot.set_camera_pose if it succeeded.

    Detections that stand out from the fit (> 2.5x the median error) are dropped one by one (listed in "dropped"),
    keeping at least 6.
    Returns {"ok", "pos", "rot", "rms_px", "max_px", "per_point_px", "dz", "uv", "xyz", "missing", "dropped",
    "guess_err_px"}.
    guess_err_px: per point, how far the guess put the tool point from where it was seen (big = guess was off).
    Fails (ok False) with fewer than 5 detections or rms_px >= 10. In the world rms was 5-8 px (finger parts partly
    hidden by the hand); > 10 means wrong detections: look at per_point_px and the side image.
    """
    robot.set_camera_pose("side", list(guess_pos), [list(r) for r in guess_rot])
    ref = robot.observe()["cameras"]["side"]["rgb"].copy()
    uv, xyz, missing, guess_err = [], [], [], []
    for p in points:
        r = robot.move_to(list(p), yaw=yaw, max_steps=max_steps_per_move)
        robot.wait(3)
        obs = robot.observe()
        det = find_gripper(ref, obs["cameras"]["side"]["rgb"])
        st = robot.state()
        if det is None or det[2] < 2:
            missing.append(list(p))
            continue
        uv.append([det[0], det[1]])
        xyz.append([float(c) for c in st["eef_pos"]])
        pu, pv, _ = robot.world_to_pixel("side", st["eef_pos"])
        guess_err.append(round(math.hypot(pu - det[0], pv - det[1]), 1))
    out = {"ok": False, "uv": uv, "xyz": xyz, "missing": missing, "guess_err_px": guess_err}
    if len(uv) < 5:
        if park is not None:
            robot.move_to(list(park), yaw=yaw)
        return out
    guess = {"pos": list(guess_pos), "rot": [list(r) for r in guess_rot]}

    def fit(idx, dz):
        pts = [[xyz[k][0], xyz[k][1], xyz[k][2] + dz] for k in idx]
        try:
            return robot.fit_camera_pose("side", [uv[k] for k in idx], pts, guess=guess)
        except Exception:
            return robot.fit_camera_pose("side", [uv[k] for k in idx], pts)

    def best_dz(idx):
        best = None
        for dz in np.arange(dz_range[0], dz_range[1] + 1e-9, dz_step):
            f = fit(idx, dz)
            if best is None or f["rms_px"] < best[1]["rms_px"]:
                best = (float(dz), f)
        return best

    idx = list(range(len(uv)))
    best = best_dz(idx)
    dropped = []
    # drop the worst detections (partly hidden fingers) while they stand out, keeping at least 6 points
    while len(idx) > 6:
        per = list(best[1]["per_point_px"])
        k = int(np.argmax(per))
        if per[k] < max(4.0, 2.5 * float(np.median(per))):
            break
        dropped.append(xyz[idx[k]] + [round(float(per[k]), 1)])
        idx.pop(k)
        best = best_dz(idx)
    out["dropped"] = dropped
    dz, f = best
    robot.set_camera_pose("side", f["pos"], f["rot"])
    if park is not None:
        robot.move_to(list(park), yaw=yaw)
    out.update({"ok": f["rms_px"] < 10.0, "pos": [float(c) for c in f["pos"]], "rot": [[float(c) for c in r] for r in f["rot"]],
                "rms_px": float(f["rms_px"]), "max_px": float(f["max_px"]),
                "per_point_px": [round(float(c), 1) for c in f["per_point_px"]], "dz": round(dz, 3)})
    return out


def grid_points(x_range, y_range, heights, nx=2, ny=3):
    """Calibration targets: an nx * ny grid in x/y at each height, ordered so consecutive points are far apart."""
    pts = []
    for zi, z in enumerate(heights):
        for i in range(nx):
            for j in range(ny):
                x = x_range[0] + (x_range[1] - x_range[0]) * i / max(1, nx - 1)
                jj = j if (i + zi) % 2 == 0 else ny - 1 - j
                y = y_range[0] + (y_range[1] - y_range[0]) * jj / max(1, ny - 1)
                pts.append([round(x, 3), round(y, 3), z])
    return pts
