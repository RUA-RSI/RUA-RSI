"""Measurement skills using the robot wrist cameras and pixel_to_plane."""

import math
import numpy as np


def _bounded_steps(xyz_from, xyz_to, scale=2.0):
    dist = float(np.linalg.norm(np.asarray(xyz_to, dtype=float) - np.asarray(xyz_from, dtype=float)))
    return max(15, int(math.ceil(scale * (8.0 + 100.0 * dist))))


def _rgb_to_hsv_np(rgb):
    """Vectorized RGB (uint8 HxWx3) to HSV with H in [0, 180], S in [0, 255], V in [0, 255]."""
    arr = rgb.astype(np.float32) / 255.0
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    mask_d = delta > 1e-6
    mask_r = mask_d & (cmax == r)
    mask_g = mask_d & (cmax == g) & (~mask_r)
    mask_b = mask_d & (~mask_r) & (~mask_g)

    h[mask_r] = (60.0 * ((g[mask_r] - b[mask_r]) / delta[mask_r]) + 360.0) % 360.0
    h[mask_g] = 60.0 * ((b[mask_g] - r[mask_g]) / delta[mask_g]) + 120.0
    h[mask_b] = 60.0 * ((r[mask_b] - g[mask_b]) / delta[mask_b]) + 240.0

    s = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)
    v = cmax
    return (h * 0.5), (s * 255.0), (v * 255.0)


def segment_button_cap(rgb, color_name, expected_uv=None, search_radius_px=180):
    """Find the pixel centroid (u, v) and pixel count of a coloured button cap in an RGB image.

    Parameters
    ----------
    rgb : np.ndarray (H, W, 3) uint8
        Upright RGB camera frame from `robot.observe()`.
    color_name : str
        One of `"green"` (left button, light green), `"teal"` (middle button, cyan/teal),
        or `"blue"` (right button, blue).
    expected_uv : tuple(float, float) or None
        Optional expected (u, v) pixel position to restrict the search window.
    search_radius_px : int
        Pixel radius around `expected_uv` when provided.

    Returns
    -------
    dict
        `{"found": bool, "u": float, "v": float, "pixel_count": int, "bbox": [u_min, v_min, u_max, v_max]}`.
    """
    h, s, v = _rgb_to_hsv_np(rgb)
    cname = color_name.lower()
    if cname in ("green", "light_green", "left"):
        mask = (h >= 32.0) & (h <= 76.0) & (s >= 35.0) & (v >= 70.0)
    elif cname in ("teal", "cyan", "middle"):
        mask = (h >= 76.0) & (h <= 96.0) & (s >= 80.0) & (v >= 60.0)
    elif cname in ("blue", "right", "confirm"):
        mask = (h >= 96.0) & (h <= 125.0) & (s >= 80.0) & (v >= 60.0)
    else:
        raise ValueError(f"Unknown button color_name: {color_name}")

    H, W = h.shape
    if expected_uv is not None:
        eu, ev = float(expected_uv[0]), float(expected_uv[1])
        uu, vv = np.meshgrid(np.arange(W), np.arange(H))
        win = ((uu - eu) ** 2 + (vv - ev) ** 2) <= (float(search_radius_px) ** 2)
        mask = mask & win

    ys, xs = np.where(mask)
    if len(xs) < 40:
        return {"found": False, "u": None, "v": None, "pixel_count": int(len(xs)), "bbox": None}

    # Trim outliers using median +/- 2.5 MAD
    med_x = float(np.median(xs))
    med_y = float(np.median(ys))
    dist2 = (xs - med_x) ** 2 + (ys - med_y) ** 2
    r_cut = max(25.0, 2.2 * float(np.sqrt(np.median(dist2) + 1.0)))
    inliers = dist2 <= (r_cut ** 2)
    xs_in = xs[inliers]
    ys_in = ys[inliers]
    if len(xs_in) < 30:
        xs_in, ys_in = xs, ys

    u_c = float(np.mean(xs_in))
    v_c = float(np.mean(ys_in))
    bbox = [int(np.min(xs_in)), int(np.min(ys_in)), int(np.max(xs_in)), int(np.max(ys_in))]
    return {
        "found": True,
        "u": u_c,
        "v": v_c,
        "pixel_count": int(len(xs_in)),
        "bbox": bbox,
    }


def measure_button_with_wrist(
    robot,
    approx_xyz,
    color_name,
    arm="left",
    cap_height_m=0.048,
    hover_height_m=0.19,
    view_x_offset_m=-0.06,
    tilt=0.26,
):
    """Move an arm above a button so its wrist camera clearly sees the cap, and measure its 3D position.

    Because the wrist camera is mounted behind the fingers and looks forward (+x) and down,
    positioning the tool point at `x = approx_x + view_x_offset_m` (about 6 cm behind the button)
    and `z = hover_height_m` (~19 cm high) places the button near the center of the wrist camera image.
    Then `robot.pixel_to_plane(wrist_cam, u, v, cap_height_m)` computes the exact 3D cap centre.

    Parameters
    ----------
    robot : Robot handle
        The station or world robot instance.
    approx_xyz : sequence of 3 floats
        Initial estimate `[x, y, z]` of the button cap centre in world frame (metres).
    color_name : str
        `"green"`, `"teal"`, or `"blue"` to segment the button cap in the wrist image.
    arm : str
        `"left"` or `"right"`.
    cap_height_m : float
        Known height `z` of the top surface of the button cap above the table (default 0.048 m).
    hover_height_m : float
        Tool-point height `z` during wrist-camera measurement (default 0.19 m, ~15-20 cm above button).
    view_x_offset_m : float
        Offset in `x` from `approx_xyz[0]` for the viewing pose (default -0.06 m so the wrist camera looks right at the button).
    tilt : float
        Gripper tilt angle in radians (default 0.26).

    Returns
    -------
    dict
        `{"ok": bool, "xyz": [x, y, z], "uv": [u, v], "pixel_count": int, "camera": str,
          "view_pose": [x, y, z], "move_result": dict, "fallback_used": bool}`.
    """
    approx = np.asarray(approx_xyz, dtype=float)
    state0 = robot.state()
    cur_eef = np.asarray(state0[arm]["eef_pos"], dtype=float)

    view_xyz = [
        float(np.clip(approx[0] + view_x_offset_m, 0.20, 0.42)),
        float(approx[1]),
        float(hover_height_m),
    ]
    # Lift first if currently low to avoid sweeping across buttons
    if cur_eef[2] < 0.12:
        safe_up = [float(cur_eef[0]), float(cur_eef[1]), float(hover_height_m)]
        robot.move_to(safe_up, arm=arm, tilt=tilt, max_steps=_bounded_steps(cur_eef, safe_up))
        cur_eef = np.asarray(robot.state()[arm]["eef_pos"], dtype=float)

    move_res = robot.move_to(
        view_xyz,
        arm=arm,
        tilt=tilt,
        max_steps=_bounded_steps(cur_eef, view_xyz),
    )
    robot.wait(steps=3)

    wrist_cam = "wrist_left" if arm == "left" else "wrist_right"
    obs = robot.observe()
    rgb = obs["cameras"][wrist_cam]["rgb"]

    exp_proj = robot.world_to_pixel(wrist_cam, [float(approx[0]), float(approx[1]), float(cap_height_m)])
    exp_uv = (exp_proj[0], exp_proj[1]) if (0 <= exp_proj[0] < 640 and 0 <= exp_proj[1] < 360) else None

    seg = segment_button_cap(rgb, color_name=color_name, expected_uv=exp_uv, search_radius_px=200)
    if not seg["found"] and exp_uv is not None:
        seg = segment_button_cap(rgb, color_name=color_name, expected_uv=None)

    if seg["found"]:
        measured_xyz = list(robot.pixel_to_plane(wrist_cam, seg["u"], seg["v"], float(cap_height_m)))
        # Sanity check: within 8 cm of approx_xyz in xy
        xy_diff = float(np.linalg.norm(np.asarray(measured_xyz[:2]) - approx[:2]))
        if xy_diff <= 0.08:
            return {
                "ok": True,
                "xyz": [round(float(c), 5) for c in measured_xyz],
                "uv": [round(seg["u"], 1), round(seg["v"], 1)],
                "pixel_count": seg["pixel_count"],
                "bbox": seg["bbox"],
                "camera": wrist_cam,
                "view_pose": view_xyz,
                "move_result": move_res,
                "xy_shift_from_prior_m": round(xy_diff, 4),
                "fallback_used": False,
            }

    return {
        "ok": False,
        "xyz": [round(float(approx[0]), 5), round(float(approx[1]), 5), round(float(cap_height_m), 5)],
        "uv": [seg["u"], seg["v"]] if seg["found"] else None,
        "pixel_count": seg["pixel_count"],
        "bbox": seg.get("bbox"),
        "camera": wrist_cam,
        "view_pose": view_xyz,
        "move_result": move_res,
        "fallback_used": True,
    }
