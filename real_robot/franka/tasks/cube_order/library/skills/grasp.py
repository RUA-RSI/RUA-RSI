"""Wrist inspection, pick, place and one full cube move (one phase each)."""
import math
import numpy as np
from library.skills import vision


def _wrap_yaw(a):
    """Map a grasp yaw to [-pi/2, pi/2) (yaw and yaw+pi are the same grasp)."""
    return (a + math.pi / 2) % math.pi - math.pi / 2


def best_square_yaw(cube_yaw, current_yaw=0.0):
    """Of the 4 equivalent grasp yaws of a square (cube_yaw + k*pi/2), the one closest to current_yaw, in [-pi/2, pi/2).
    Use current_yaw=0: fingers closing roughly along base x, the direction in which the side camera is least accurate
    (the fingers' 8 cm opening tolerates it), with the pads across base y, which the side camera measures best."""
    cands = [_wrap_yaw(cube_yaw + k * math.pi / 2) for k in range(4)]
    return min(cands, key=lambda a: abs(_wrap_yaw(a - current_yaw)))


def wrist_inspect(robot, xyz, colour, cube_size, height=0.20, yaw=None, roi_px=110, min_px=40):
    """Move above `xyz` (tool point at cube top + height), look with the wrist camera, find the `colour` blob.

    Only pixels within roi_px of where the wrist calibration projects `xyz` count (keeps the green fingertip pads
    out). The blob pixels are intersected with z = cube_size (cube top) to give the cube's centre and yaw in the
    base frame. The wrist hand-eye mount is uncalibrated: expect 1-2 cm absolute error, so compare with the side
    estimate rather than trusting it blindly. Ends at rest above the cube.
    Returns {"found", "xyz_wrist", "yaw_wrist", "offset_m" (wrist - given xyz, in x/y), "n_px", "px", "expected_px"}.
    """
    st = robot.state()
    robot.move_to([xyz[0], xyz[1], cube_size + height], yaw=st["yaw"] if yaw is None else yaw)
    robot.wait(3)
    obs = robot.observe()
    rgb = obs["cameras"]["wrist"]["rgb"]
    cal = obs["cameras"]["wrist"]["calib"]
    eu, ev = vision.project(cal, [xyz[0], xyz[1], cube_size / 2])
    H, W = rgb.shape[:2]
    vv, uu = np.mgrid[0:H, 0:W]
    roi = (uu - eu) ** 2 + (vv - ev) ** 2 < roi_px ** 2
    m = vision.colour_masks(rgb)[colour] & roi
    blob = vision.largest_blob(m, min_px)
    out = {"found": False, "expected_px": [round(float(eu), 1), round(float(ev), 1)], "n_px": int(m.sum())}
    if blob is None:
        return out
    ys, xs = np.nonzero(blob)
    top = vision.ray_plane(cal, xs, ys, cube_size)
    c = top.mean(0)
    yaw_c, side = vision.square_yaw(top[:, :2])
    out.update({"found": True, "xyz_wrist": [round(float(c[0]), 4), round(float(c[1]), 4), round(cube_size / 2, 4)],
                "yaw_wrist": round(float(yaw_c), 3), "side_m": round(float(side), 4),
                "offset_m": [round(float(c[0] - xyz[0]), 4), round(float(c[1] - xyz[1]), 4)],
                "n_px": int(len(xs)), "px": [round(float(xs.mean()), 1), round(float(ys.mean()), 1)]})
    return out


def pick(robot, xyz, yaw, cube_size, approach=0.10, grasp_z=None):
    """Grasp a cube at `xyz` (its centre) with the fingers closing along `yaw`; one phase, ends lifted `approach` above.

    Opens, goes above at cube_size + approach, descends vertically to grasp_z (default: cube mid-height, at least
    1.2 cm, to keep the pads off the table), closes, lifts straight up. Returns {"holding", "opening_m", "eef_pos",
    "reached_down"}. holding False = missed (fingers closed fully): the cube is probably still there, pushed a bit.
    """
    gz = max(cube_size / 2, 0.012) if grasp_z is None else grasp_z
    robot.open_gripper()
    robot.move_to([xyz[0], xyz[1], cube_size + approach], yaw=yaw)
    r = robot.move_to([xyz[0], xyz[1], gz], yaw=yaw, max_steps=150)
    g = robot.close_gripper()
    robot.wait(4)
    robot.move_to([xyz[0], xyz[1], cube_size + approach], yaw=yaw)
    st = robot.state()
    holding = bool(g.get("holding_something", False)) if isinstance(g, dict) else bool(g)
    # re-check after the lift: an opening near 0 means it slipped out
    holding = holding and st["gripper_opening_m"] > 0.004
    return {"holding": holding, "opening_m": round(float(st["gripper_opening_m"]), 4),
            "eef_pos": [round(float(c), 4) for c in st["eef_pos"]], "reached_down": bool(r.get("reached", False))}


def place(robot, xyz, cube_size, approach=0.10, release_gap=0.004, yaw=None):
    """Put the held cube down with its centre at `xyz` (x, y used; z from cube_size), open, lift. One phase.

    Moves above at cube_size + approach, descends until the cube bottom is release_gap above the table, opens, lifts
    vertically. Returns {"eef_pos", "reached_down"}.
    """
    st = robot.state()
    y = st["yaw"] if yaw is None else yaw
    robot.move_to([xyz[0], xyz[1], cube_size + approach], yaw=y)
    r = robot.move_to([xyz[0], xyz[1], cube_size / 2 + release_gap], yaw=y, max_steps=150)
    robot.open_gripper()
    robot.wait(4)
    robot.move_to([xyz[0], xyz[1], cube_size + approach], yaw=y)
    st = robot.state()
    return {"eef_pos": [round(float(c), 4) for c in st["eef_pos"]], "reached_down": bool(r.get("reached", False))}


def move_cube(robot, colour, src_xyz, dst_xy, cube_size, side_yaw=None, use_wrist=True, max_wrist_shift=0.015,
              approach=0.10, grasp_z=None, recheck_tol=0.01):
    """One task move: inspect `colour` cube at src_xyz with the wrist camera, pick it, place it at dst_xy, lift.

    The pick position is the side estimate src_xyz, shifted toward the wrist estimate only if the two agree within
    max_wrist_shift. If they disagree ("wrist_disagrees"), it hovers above the wrist estimate and looks again
    ("wrist_recheck"); if the cube is then within recheck_tol of where the wrist saw it, it grasps at the wrist estimate
    ("used_wrist" True), else at the side estimate. Grasp yaw: from the wrist view
    if found, else side_yaw, else 0. If the first grasp misses, it re-inspects and retries once.
    grasp_z: tool-point height for the grasp (default cube mid-height, >= 1.2 cm).
    Ends at rest `approach` above the destination with the gripper open.
    Returns {"ok", "picked", "attempts", "wrist", "grasp_xyz", "grasp_yaw", "wrist_disagrees", "place"}.
    ok False = not holding after 2 attempts (nothing was placed; look at the side image before going on).
    """
    out = {"ok": False, "attempts": 0, "wrist_disagrees": False}
    xyz = list(src_xyz)
    for attempt in range(2):
        out["attempts"] = attempt + 1
        yaw = 0.0 if side_yaw is None else side_yaw
        gx, gy = xyz[0], xyz[1]
        if use_wrist:
            w = wrist_inspect(robot, xyz, colour, cube_size)
            out["wrist"] = w
            if w["found"]:
                yaw = w["yaw_wrist"]
                off = math.hypot(*w["offset_m"])
                if off <= max_wrist_shift:
                    gx, gy = gx + 0.5 * w["offset_m"][0], gy + 0.5 * w["offset_m"][1]
                else:
                    # look again from straight above the wrist estimate: if the cube is then where the wrist said
                    # (offset < recheck_tol), the side estimate was off (dark cube, shadow): grasp at the wrist estimate
                    out["wrist_disagrees"] = True
                    w2 = wrist_inspect(robot, w["xyz_wrist"], colour, cube_size)
                    out["wrist_recheck"] = w2
                    if w2["found"] and math.hypot(*w2["offset_m"]) < recheck_tol:
                        gx, gy = w2["xyz_wrist"][0], w2["xyz_wrist"][1]
                        yaw = w2["yaw_wrist"]
                        out["used_wrist"] = True
        yaw = best_square_yaw(yaw, 0.0)
        out["grasp_xyz"] = [round(gx, 4), round(gy, 4), xyz[2]]
        out["grasp_yaw"] = round(yaw, 3)
        p = pick(robot, [gx, gy, xyz[2]], yaw, cube_size, approach=approach, grasp_z=grasp_z)
        out["pick"] = p
        if p["holding"]:
            break
        robot.open_gripper()
    out["picked"] = bool(out["pick"]["holding"])
    if not out["picked"]:
        return out
    out["place"] = place(robot, [dst_xy[0], dst_xy[1], cube_size / 2], cube_size, approach=approach, yaw=out["grasp_yaw"])
    out["ok"] = True
    return out


def park(robot, xyz=None):
    """Go home (gripper opens) so the side camera sees all cells. Returns robot.state()."""
    robot.go_home()
    return robot.state()
