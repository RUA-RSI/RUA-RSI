"""Place a held cube into a bowl, and finish the episode."""
import math
import numpy as np
from library.skills import vision


def wrist_bowl_centre(robot, bowl_classes, bowl_height=0.07, verbose=True):
    """Bowl centre (x, y) from the wrist camera, the hand being above the bowl (>= 0.2 m).

    bowl_classes: vision.class_masks keys of the bowl colour (orange-red bowl: ("red", "orange_red")).
    Uses the largest blob's bounding-box centre on the plane z = bowl_height/2 (the held cube is masked out by
    taking the largest blob only). Hand-eye errors (1-2 cm) go straight into the result.
    Returns [x, y] or None."""
    obs = robot.observe()
    cam = obs["cameras"]["wrist"]
    masks = vision.class_masks(cam["rgb"])
    m = np.zeros_like(masks["teal"])
    for k in bowl_classes:
        m |= masks[k]
    comps = vision.components(vision.erode(m, 3), min_area=3000)
    if not comps:
        if verbose:
            print("wrist: bowl not found")
        return None
    u0, v0, u1, v1 = comps[0]["bbox"]
    if u0 <= 2 or v0 <= 2 or u1 >= m.shape[1] - 3 or v1 >= m.shape[0] - 3:
        # cut by the image border: the bbox centre is biased, use the pixel centroid instead
        uc, vc = comps[0]["u"], comps[0]["v"]
    else:
        uc, vc = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
    p = vision.ray_plane(cam["calib"], uc, vc, bowl_height / 2)
    return None if p is None else [float(p[0]), float(p[1])]


def place_in_bowl(robot, bowl_xyz, release_z=0.11, travel_z=0.20, bowl_classes=None, slot_offset=(0.0, 0.0),
                  bowl_height=0.07, max_correction=0.15, verbose=True):
    """Carry the held object above bowl_xyz (centre, base frame) at travel_z, go down to release_z, open, go up.

    release_z is the tool-point height at release: keep the cube's bottom above the rim (rim ~0.07 m) so the
    fingers never touch the bowl; the cube then drops a few cm onto the bowl floor near the centre.
    With bowl_classes, the bowl centre is re-measured with the wrist camera from above (wrist_bowl_centre), moving
    over each new estimate until two successive estimates agree within 8 mm (up to 4 looks; an estimate more
    than max_correction from bowl_xyz is ignored and bowl_xyz is used). "wrist_converged" False means the release
    used an unconfirmed centre: look at the side image. slot_offset (dx, dy) is added to the centre for the release.
    Returns {"reached", "eef_at_release", "centre", "wrist_corrections", "wrist_converged", "steps"}. Fails when the bowl centre is wrong
    (cube lands on the rim): check the side image afterwards.
    """
    s0 = robot.state()["steps_used"]
    x, y = float(bowl_xyz[0]), float(bowl_xyz[1])
    hz = max(travel_z, 0.22)
    robot.move_to([x, y, hz])
    corr = []
    converged = None
    if bowl_classes:
        x_side, y_side = x, y
        for it in range(4):
            c = wrist_bowl_centre(robot, bowl_classes, bowl_height, verbose=verbose)
            if c is None:
                break
            d = math.hypot(c[0] - x, c[1] - y)
            corr.append([c[0] - x, c[1] - y])
            if verbose:
                print("wrist bowl centre (%.3f,%.3f), correction %.3f m" % (c[0], c[1], d))
            if d < 0.008:
                converged = True
                break
            if math.hypot(c[0] - x_side, c[1] - y_side) > max_correction:
                if verbose:
                    print("wrist bowl centre %.3f m from the given centre (> %.2f): ignored" % (
                        math.hypot(c[0] - x_side, c[1] - y_side), max_correction))
                x, y = x_side, y_side
                converged = False
                robot.move_to([x, y, hz])
                break
            x, y = c
            robot.move_to([x, y, hz])
        if converged is None:
            converged = False
    x0, y0 = x, y
    x, y = x + slot_offset[0], y + slot_offset[1]
    robot.move_to([x, y, travel_z])
    r = robot.move_to([x, y, release_z])
    robot.open_gripper()
    robot.wait(5)
    robot.move_to([x, y, travel_z])
    st = robot.state()
    out = {"reached": r.get("reached"), "eef_at_release": r.get("eef_pos"), "centre": [x0, y0],
           "wrist_corrections": corr, "wrist_converged": converged, "steps": st["steps_used"] - s0}
    if verbose:
        print("placed above (%.3f,%.3f) release z=%.3f reached=%s steps=%d" % (x, y, release_z, out["reached"], out["steps"]))
    return out


def finish(robot, start_joints=None, verbose=True):
    """Open the gripper, rise, and return to the start posture (start_joints if given, else go_home).

    Returns {"joints_err_rad" (max |q - start|, None without start_joints), "gripper", "eef_pos", "steps"}.
    """
    s0 = robot.state()["steps_used"]
    robot.open_gripper()
    e = robot.state()["eef_pos"]
    if e[2] < 0.2:
        robot.move_to([e[0], e[1], 0.22])
    if start_joints is not None:
        robot.move_joints(list(start_joints))
    else:
        robot.go_home()
    st = robot.state()
    err = None
    if start_joints is not None:
        err = float(np.max(np.abs(np.asarray(st["joints"]) - np.asarray(start_joints))))
    out = {"joints_err_rad": err, "gripper": st["gripper"], "eef_pos": st["eef_pos"], "steps": st["steps_used"] - s0}
    if verbose:
        print("finish:", out)
    return out
