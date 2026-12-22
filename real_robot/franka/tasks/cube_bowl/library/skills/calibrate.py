"""Side-camera calibration from the gripper's fingertips."""
import math
import numpy as np
from library.skills import vision

DEFAULT_POINTS = [
    [0.42, -0.18, 0.17],
    [0.62, 0.18, 0.16],
    [0.52, 0.00, 0.28],
    [0.64, -0.20, 0.22],
    [0.42, 0.20, 0.24],
    [0.56, 0.06, 0.15],
    [0.48, -0.08, 0.22],
    [0.58, -0.12, 0.16],
]


def find_fingertips(rgb_before, rgb_after, diff_thresh=30, min_area=40):
    """Pixel of the gripper's fingers in rgb_after, using the change from rgb_before.

    Finger-coloured pixels (vision 'finger_green' pads, plus 'finger_yellow' mounts) that changed between the two
    frames are split into two fingers along u (2-means; with yaw = pi/2 the fingers are side by side in the image).
    u = midpoint of the two fingers' mean u (the tool point is midway between the fingers);
    v = mean over the two fingers of their lowest visible rows (fingers point down; lower = larger v).
    If the finger ends are hidden (by the hand / wrist camera), v is biased upward: the calibration absorbs a constant
    bias as `tip_below_tcp`, see calibrate_side_camera.
    Returns {"uv", "tips", "n_px", "two_fingers", "sep_px"} or None when < min_area changed finger pixels.
    """
    a = rgb_after.astype(np.int16)
    b = rgb_before.astype(np.int16)
    changed = np.abs(a - b).sum(-1) > diff_thresh
    cm = vision.class_masks(rgb_after)
    m = (cm["finger_green"] | cm["finger_yellow"]) & changed
    comps = vision.components(m, min_area=15)
    if not comps:
        return None
    big = comps[0]
    keep = [c for c in comps if math.hypot(c["u"] - big["u"], c["v"] - big["v"]) < 260 and c["area"] > 0.1 * big["area"]]
    us = np.concatenate([c["us"] for c in keep])
    vs = np.concatenate([c["vs"] for c in keep])
    if len(us) < min_area:
        return None
    c1, c2 = np.percentile(us, 10), np.percentile(us, 90)
    for _ in range(10):
        lab = np.abs(us - c1) > np.abs(us - c2)
        if lab.all() or (~lab).all():
            break
        c1, c2 = us[~lab].mean(), us[lab].mean()
    groups = [g for g in (~lab, lab) if g.sum() >= 10]
    tips = []
    for g in groups:
        gv = vs[g]
        lo = gv >= np.percentile(gv, 95)
        tips.append([float(us[g].mean()), float(gv[lo].mean())])
    uv = np.mean(np.array(tips), axis=0)
    sep = abs(tips[0][0] - tips[-1][0])
    return {"uv": [float(uv[0]), float(uv[1])], "tips": tips, "n_px": int(len(us)),
            "two_fingers": len(tips) == 2 and sep > 8, "sep_px": float(sep)}


def calibrate_side_camera(robot, guess_pos, guess_rot, points=None, yaw=math.pi / 2, tip_below_tcp=0.03,
                          max_rms_px=15.0, verbose=True):
    """Calibrate the side camera: set the guess, visit points with the gripper, fit, set the fitted pose.

    The tool point is moved (pointing down, fingers closing along `yaw`, pi/2 = across the image) to each of
    `points` (base frame, must be clear of all objects: z >= 0.15 over bowls). At each, the side image is compared
    with the previous one and the point between the fingertips is found (find_fingertips). The 3D point used is
    the reached eef_pos minus tip_below_tcp in z (the lowest visible finger pixels are ~3 cm below the tool
    point in the world model; a wrong value shifts the fitted camera, ~0.4 x the error on table positions).
    Pairs are fitted with robot.fit_camera_pose (guess = the pose set), up to 2 worst points are dropped if > 2.5x the median error, and the result is set with robot.set_camera_pose if rms_px <= max_rms_px.

    Returns {"ok", "pos", "rot", "rms_px", "max_px", "per_point_px", "pairs": [(uv, xyz)], "missed": [points],
             "steps"}. Fails (ok False) when fewer than 4 points are seen or rms is too large: the guess is kept.
    """
    points = points or DEFAULT_POINTS
    s0 = robot.state()["steps_used"]
    robot.set_camera_pose("side", guess_pos, guess_rot)
    robot.open_gripper()
    prev = robot.observe()["cameras"]["side"]["rgb"]
    uv, xyz, missed, info = [], [], [], []
    for p in points:
        r = robot.move_to(p, yaw=yaw, max_steps=250)
        robot.wait(3)
        obs = robot.observe()
        img = obs["cameras"]["side"]["rgb"]
        e = obs["state"]["eef_pos"]
        t = find_fingertips(prev, img)
        prev = img
        if t is None or not r.get("reached", True):
            missed.append(p)
            if verbose:
                print("point", p, "not seen" if t is None else "not reached", r.get("error_m"))
            continue
        uv.append(t["uv"])
        xyz.append([e[0], e[1], e[2] - tip_below_tcp])
        info.append(t)
        if verbose:
            print("point %s eef=(%.3f,%.3f,%.3f) tip px=(%.1f,%.1f) fingers=%d" % (p, e[0], e[1], e[2], t["uv"][0], t["uv"][1], len(t["tips"])))
    out = {"ok": False, "pairs": list(zip(uv, xyz)), "missed": missed}
    if len(uv) < 4:
        out["steps"] = robot.state()["steps_used"] - s0
        print("calibration: only %d points seen, keeping the guess" % len(uv))
        return out
    guess = {"pos": list(map(float, guess_pos)), "rot": np.asarray(guess_rot, float).tolist()}
    fit = robot.fit_camera_pose("side", uv, xyz, guess=guess)
    keep = list(range(len(uv)))
    for _ in range(2):   # drop up to 2 outliers (occluded fingertips, wrong blobs)
        per = np.asarray(fit["per_point_px"], float)
        if len(keep) <= 5 or per.max() <= 2.5 * max(np.median(per), 1.0):
            break
        k = int(np.argmax(per))
        if verbose:
            print("dropping outlier point", keep[k], "err %.1f px" % per[k])
        del keep[k]
        fit = robot.fit_camera_pose("side", [uv[i] for i in keep], [xyz[i] for i in keep], guess=guess)
    out["used_points"] = keep
    out.update({k: fit[k] for k in ("pos", "rot", "rms_px", "max_px", "per_point_px")})
    if fit["rms_px"] <= max_rms_px:
        robot.set_camera_pose("side", fit["pos"], fit["rot"])
        out["ok"] = True
    moved = float(np.linalg.norm(np.asarray(fit["pos"]) - np.asarray(guess_pos)))
    out["moved_from_guess_m"] = moved
    out["steps"] = robot.state()["steps_used"] - s0
    if verbose:
        print("fit rms=%.2f px max=%.2f px, camera moved %.3f m from guess, ok=%s" % (fit["rms_px"], fit["max_px"], moved, out["ok"]))
        print("pos", np.round(fit["pos"], 4).tolist())
    return out


def check_calibration(robot, xyz, yaw=math.pi / 2, verbose=True):
    """Move the tool to xyz, find the fingertips, compare with the projection of eef_pos. Returns {"err_px", ...}."""
    before = robot.observe()["cameras"]["side"]["rgb"]
    robot.move_to(xyz, yaw=yaw)
    robot.wait(3)
    obs = robot.observe()
    t = find_fingertips(before, obs["cameras"]["side"]["rgb"])
    pred = robot.world_to_pixel("side", obs["state"]["eef_pos"])
    if t is None:
        return {"err_px": None, "pred": pred}
    err = math.hypot(t["uv"][0] - pred[0], t["uv"][1] - pred[1])
    if verbose:
        print("check: seen (%.1f,%.1f) predicted (%.1f,%.1f) err %.1f px" % (t["uv"][0], t["uv"][1], pred[0], pred[1], err))
    return {"err_px": err, "seen": t["uv"], "pred": pred[:2]}


def refit_from_grasps(robot, cube_pixels, grasp_xyz, guess_pos, guess_rot, cube_size=0.025, max_rms_px=4.0,
                      verbose=True):
    """Refit the side camera from cubes that were grasped: each cube's side-image pixel (seen BEFORE it was picked)
    and the tool position at the successful grasp (the closing centres the cube between the fingers), at height
    cube_size/2. Needs >= 4 grasps spread over the table (planar points). Sets the pose only if rms <= max_rms_px.
    Returns {"ok", "rms_px", "per_point_px", "pos", "rot", "moved_m"}."""
    if len(cube_pixels) < 4:
        return {"ok": False, "reason": "need >= 4 grasps"}
    xyz = [[g[0], g[1], cube_size / 2] for g in grasp_xyz]
    fit = robot.fit_camera_pose("side", [list(p) for p in cube_pixels], xyz,
                                guess={"pos": list(guess_pos), "rot": np.asarray(guess_rot).tolist()})
    out = {"ok": fit["rms_px"] <= max_rms_px, "rms_px": fit["rms_px"], "per_point_px": fit["per_point_px"],
           "pos": fit["pos"], "rot": fit["rot"], "moved_m": float(np.linalg.norm(np.asarray(fit["pos"]) - np.asarray(guess_pos)))}
    if out["ok"]:
        robot.set_camera_pose("side", fit["pos"], fit["rot"])
    if verbose:
        print("refit from %d grasps: rms %.2f px, camera moved %.3f m, set=%s" % (len(xyz), fit["rms_px"], out["moved_m"], out["ok"]))
    return out
