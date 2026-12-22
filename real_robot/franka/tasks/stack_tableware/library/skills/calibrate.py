"""Side-camera check: move the tool point to known positions, find the fingertips in the side image, compare with
robot.world_to_pixel, and refit the side camera pose if the error is consistent."""
import math
import numpy as np
from library.skills.vision import gripper_pixel
from library.skills.common import SAFE_Z

# Default probe points (tool point, base frame). High enough to clear stacks of cups/bowls up to ~0.17 m.
# The side image only sees the tool point at these heights for x >~ 0.55 (the image top is x ~0.5 at z 0.2).
DEFAULT_POINTS = [[0.60, -0.22, 0.20], [0.60, 0.22, 0.20], [0.70, 0.05, 0.18], [0.74, -0.22, 0.16],
                  [0.74, 0.22, 0.16], [0.66, -0.10, 0.23], [0.66, 0.10, 0.23], [0.78, -0.08, 0.20],
                  [0.78, 0.10, 0.20]]
DETECT_BIAS_PX = [0.0, 0.0]
YAW = math.pi / 2       # fingers close along base y: both fingers side by side in the side image


# Base-frame offset of the detected fingertip point (midway between the lowest green fingertip rows, yaw = pi/2) from
# the tool point. The tool point was set by a touch test at the pad tips, so 0 on the real hand. (A world test that
# gave ~(-1, 0, +0.75) cm turned out to be the simulator rendering with the principal point at the image centre.)
TIP_OFFSET = (0.0, 0.0, 0.0)


def camera_check(robot, points=None, refit_px=3.0, bias_px=None, apply=True, tip_dz=0.0,
                 dz_candidates=(0.0,), tip_offset=TIP_OFFSET):
    """Probe the side camera with the gripper.

    For each point: take a side image, move the tool point there (yaw = pi/2, gripper open), take another image,
    and find the fingertips from the difference (changed green pixels). The previous image is the 'before'
    image, so consecutive points must be >= 8 cm apart.
    (A fingertip height offset cannot be told apart from a camera shift by this fit: it is absorbed into the pose,
    giving ~0.4 x offset error on the table, so keep tip_dz right.) One outlier pass drops points whose residual is
    > 2.5x the median (fingertips hidden behind the hand). Applied only if rms < 3.5 px and the camera moves < 5 cm.
    If the mean error exceeds `refit_px` and >= 6 points were found, refit the side pose with
    robot.fit_camera_pose and (if apply) robot.set_camera_pose, then re-measure the residuals with the new pose.
    Ends at the last probe point (at rest, above the table).

    tip_offset: base-frame offset of the detected fingertip point from the tool point (see TIP_OFFSET); tip_dz is
    added to its z (kept for compatibility, default 0).
    Returns {"per_point": [{"xyz", "uv_found", "uv_pred", "err_px"}], "mean_err_px", "mean_offset_px" [du, dv],
             "refit": bool, "fit": {...} or None, "residual_px_after": [...] , "steps_used"}.
    Fails: a point hidden behind the arm or an object (uv_found None, ignored); green objects in the scene
    (none expected); too few points -> no refit (check "refit" and "n_found")."""
    pts = points or DEFAULT_POINTS
    bias = np.array(bias_px if bias_px is not None else DETECT_BIAS_PX, float)
    s0 = robot.state()["steps_used"]
    robot.open_gripper()
    p = robot.state()["eef_pos"]
    robot.move_to([p[0], p[1], max(p[2], SAFE_Z)], yaw=YAW, max_steps=150)
    before = robot.observe()["cameras"]["side"]["rgb"]
    rows = []
    for xyz in pts:
        r = robot.move_to(list(xyz), yaw=YAW, max_steps=250, segment_m=0.1)
        robot.wait(3)
        obs = robot.observe()
        after = obs["cameras"]["side"]["rgb"]
        g = gripper_pixel(before, after)
        before = after
        tip = [float(r["eef_pos"][0]) + tip_offset[0], float(r["eef_pos"][1]) + tip_offset[1],
               float(r["eef_pos"][2]) + tip_offset[2] + tip_dz]
        pred = robot.world_to_pixel("side", tip)
        row = {"xyz": tip, "uv_pred": [float(pred[0]), float(pred[1])],
               "uv_found": None, "err_px": None, "n_green": g["n"]}
        if g["uv"] is not None and g["n"] >= 30:
            uvf = np.array(g["uv"]) - bias
            row["uv_found"] = uvf.tolist()
            row["err_px"] = float(np.linalg.norm(uvf - np.array(row["uv_pred"])))
        rows.append(row)
    good = [r for r in rows if r["uv_found"] is not None]
    out = {"per_point": rows, "n_found": len(good), "refit": False, "fit": None}
    if good:
        off = np.mean([np.array(r["uv_found"]) - np.array(r["uv_pred"]) for r in good], 0)
        out["mean_offset_px"] = off.tolist()
        out["mean_err_px"] = float(np.mean([r["err_px"] for r in good]))
    else:
        out["mean_offset_px"] = None; out["mean_err_px"] = None
    if good and len(good) >= 6 and out["mean_err_px"] > refit_px:
        cal = robot.observe()["cameras"]["side"]["calib"]
        fits = []
        for dz in dz_candidates:
            xyz = [[r["xyz"][0], r["xyz"][1], r["xyz"][2] - tip_dz + dz] for r in good]
            f = robot.fit_camera_pose("side", [r["uv_found"] for r in good], xyz,
                                      guess={"pos": cal["pos"], "rot": cal["rot"]})
            fits.append((float(f["rms_px"]), dz, f, xyz))
        fits.sort(key=lambda t: t[0])
        rms, dz, fit, xyz = fits[0]
        # one outlier pass: a point hidden behind the hand gives a wrong tip; drop points > 2.5x median residual
        res = np.array(fit["per_point_px"], float)
        keep = [k for k in range(len(good)) if res[k] <= max(2.5 * np.median(res), 4.0)]
        if len(keep) >= 6 and len(keep) < len(good):
            good = [good[k] for k in keep]; xyz = [xyz[k] for k in keep]
            fit = robot.fit_camera_pose("side", [r["uv_found"] for r in good], xyz,
                                        guess={"pos": cal["pos"], "rot": cal["rot"]})
            rms = float(fit["rms_px"])
        out["fit"] = {"rms_px": rms, "n_used": len(good), "max_px": float(fit["max_px"]), "tip_dz": dz,
                      "pos": [float(x) for x in fit["pos"]],
                      "shift_m": float(np.linalg.norm(np.array(fit["pos"]) - np.array(cal["pos"]))),
                      "rms_by_tip_dz": [(t[1], round(t[0], 2)) for t in sorted(fits, key=lambda t: t[1])]}
        if apply and rms < 3.5 and out["fit"]["shift_m"] < 0.05:
            robot.set_camera_pose("side", fit["pos"], fit["rot"])
            out["refit"] = True
            out["residual_px_after"] = [round(float(np.linalg.norm(np.array(r["uv_found"]) -
                                        np.array(robot.world_to_pixel("side", p)[:2]))), 2) for r, p in zip(good, xyz)]
    out["steps_used"] = robot.state()["steps_used"] - s0
    return out
