"""Side-camera check / refit: move the closed gripper to known points, find the green fingertip pads in the
side image (difference to a reference image taken with the arm at home), compare to robot.world_to_pixel."""
import math
import numpy as np
from library.skills.vision import green_pad_mask, components
from library.skills.motion import home


# Points the side camera sees well (x >= 0.55: nearer x the arm hides its own hand); z >= 0.10 clears all objects.
# Each point: [x, y, z, du, dv]: (du, dv) = where the bottom of the green fin-rays of the closed fingers (yaw pi/2)
# appears relative to the projected tool point, measured at that point in the world built from the station's hand
# model with the nominal side-camera pose. Points without (du, dv) use PAD_OFFSET_PX.
DEFAULT_POINTS = [[0.62, -0.25, 0.10, -0.3, 10.6], [0.70, 0.00, 0.12, 1.0, 7.8], [0.62, 0.25, 0.10, 1.3, 10.0],
                  [0.55, -0.12, 0.25, 3.3, 21.4], [0.68, 0.15, 0.20, 1.8, 15.1], [0.72, -0.12, 0.15, -1.6, 15.5],
                  [0.58, 0.12, 0.28, -2.0, 23.5]]
PAD_OFFSET_PX = (0.0, 14.0)


def find_gripper_px(rgb, ref_rgb, diff_thr=40):
    """Pixel [u, v] of the fingertip pads: green pixels that changed vs ref_rgb. Uses the largest green
    blob (the two closed pads touch). Returns (uv or None, n_pixels)."""
    d = np.abs(rgb.astype(np.int32) - ref_rgb.astype(np.int32)).sum(-1) > diff_thr
    m = green_pad_mask(rgb) & d
    comps = components(m, min_area=8)
    if not comps:
        return None, 0
    vs, us = comps[0]
    # merge other blobs close to the largest (left/right pad seen separately)
    cu, cv = us.mean(), vs.mean()
    U, V = [us], [vs]
    for vs2, us2 in comps[1:]:
        if abs(us2.mean() - cu) < 40 and abs(vs2.mean() - cv) < 40:
            U.append(us2); V.append(vs2)
    us, vs = np.concatenate(U), np.concatenate(V)
    vb = np.percentile(vs, 97)
    return [float(us[vs >= vb - 3].mean()), float(vb)], int(len(us))


def camera_check(robot, points=None, pad_offset_px=PAD_OFFSET_PX, refit_px=4.0, apply=True, measured_pose=None):
    """Camera check for the side camera (one phase; ends at home, gripper open).

    Goes home, takes a reference side image, closes the gripper, visits each point (tool point,
    base frame, must be clear of objects), finds the bottom of the green fin-rays in the side image,
    subtracts pad_offset_px and compares with robot.world_to_pixel(eef_pos). If the mean error > refit_px and >= 5 points were
    found, fits a new pose (robot.fit_camera_pose) and, if apply and the fit rms is < the old mean error,
    sets it (robot.set_camera_pose).
    Returns {"per_point": [(xyz, found_uv, predicted_uv, err_px)], "mean_err_px", "mean_offset_px",
    "refit": fit dict or None, "applied": bool, "steps"}.
    measured_pose: {"pos", "rot"} set first if the side calib has no pose yet (on the station it is preset).
    Fails: pads not found (n_found < 5: arm out of view, lighting, pads occluded) -> nothing applied.
    """
    pts = points or DEFAULT_POINTS
    s0 = robot.state()["steps_used"]
    cal0 = robot.observe()["cameras"]["side"]["calib"]
    if cal0.get("pos") is None and measured_pose is not None:
        robot.set_camera_pose("side", measured_pose["pos"], measured_pose["rot"])
    home(robot)
    ref = robot.observe()["cameras"]["side"]["rgb"].copy()
    robot.close_gripper()
    rows, uvs, xyzs = [], [], []
    for p in pts:
        off = (p[3], p[4]) if len(p) >= 5 else pad_offset_px
        p = list(p[:3])
        robot.move_to(p, yaw=math.pi / 2, max_steps=200)
        robot.wait(3)
        obs = robot.observe()
        e = np.array(obs["state"]["eef_pos"], float)
        uv, n = find_gripper_px(obs["cameras"]["side"]["rgb"], ref)
        if uv is not None:
            uv = [uv[0] - off[0], uv[1] - off[1]]
        pred = robot.world_to_pixel("side", e.tolist())[:2]
        err = None if uv is None else float(np.hypot(uv[0] - pred[0], uv[1] - pred[1]))
        rows.append((e.round(4).tolist(), uv, [float(pred[0]), float(pred[1])], err))
        if uv is not None:
            uvs.append(uv); xyzs.append(e.tolist())
    errs = [r[3] for r in rows if r[3] is not None]
    offs = [np.array(r[1]) - np.array(r[2]) for r in rows if r[1] is not None]
    mean_err = float(np.mean(errs)) if errs else None
    out = {"per_point": rows, "mean_err_px": mean_err,
           "mean_offset_px": np.mean(offs, 0).round(1).tolist() if offs else None,
           "n_found": len(uvs), "refit": None, "applied": False}
    if mean_err is not None and mean_err > refit_px and len(uvs) >= 5:
        cal = robot.observe()["cameras"]["side"]["calib"]
        fit = robot.fit_camera_pose("side", uvs, xyzs, guess={"pos": cal["pos"], "rot": cal["rot"]})
        out["refit"] = {k: fit[k] for k in ("pos", "rot", "rms_px", "max_px")}
        if apply and fit["rms_px"] < mean_err and fit["rms_px"] < 4.0:
            robot.set_camera_pose("side", fit["pos"], fit["rot"])
            out["applied"] = True
    robot.go_home()
    out["steps"] = robot.state()["steps_used"] - s0
    return out
