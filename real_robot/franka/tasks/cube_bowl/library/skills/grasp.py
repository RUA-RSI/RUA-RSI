"""Pick a cube (top-down grasp) with an optional wrist-camera centring step."""
import math
import numpy as np
from library.skills import vision


def _wrap_yaw(a):
    """Map to [-pi/2, pi/2) (yaw and yaw+pi are the same grasp)."""
    return (a + math.pi / 2) % math.pi - math.pi / 2


def grasp_yaw(cube_yaw, current_yaw=0.0):
    """Of the two finger directions that close across opposite faces (cube_yaw, cube_yaw+pi/2), the one closest
    to current_yaw, in [-pi/2, pi/2)."""
    best = None
    for c in (cube_yaw, cube_yaw + math.pi / 2):
        c = _wrap_yaw(c)
        d = abs(_wrap_yaw(c - current_yaw))
        if best is None or d < best[0]:
            best = (d, c)
    return best[1]


def wrist_find(robot, colour, xyz_guess, cube_size, search_px=160, ref_uv=None, verbose=True):
    """Find the cube of `colour` nearest to where xyz_guess projects in the wrist image.

    Returns {"xyz" (corrected estimate), "yaw" (cube yaw from the wrist view), "pixel", "pred_pixel", "shift_m"} or
    None if no blob of that colour is near the prediction. The correction is the difference of two wrist
    pixel->plane projections (seen vs predicted). A hand-eye (mount) error does NOT cancel (1-2 cm on the real
    robot); pass ref_uv (where a cube centred under the tool appeared at this hover height, measured by
    measure_wrist_ref) to servo on the image instead: the correction is then seen - ref.
    """
    obs = robot.observe()
    cam = obs["cameras"]["wrist"]
    calib = cam["calib"]
    pred = robot.world_to_pixel("wrist", list(xyz_guess))
    masks = vision.class_masks(cam["rgb"])
    m = masks[colour] & ~masks["finger_green"] & ~masks["finger_yellow"]
    comps = vision.components(vision.erode(m, 2), min_area=150)
    best = None
    for c in comps:
        d = math.hypot(c["u"] - pred[0], c["v"] - pred[1])
        if d < search_px and (best is None or d < best[0]):
            best = (d, c)
    if best is None:
        if verbose:
            print("wrist: no %s blob near predicted (%.0f,%.0f)" % (colour, pred[0], pred[1]))
        return None
    c = best[1]
    ztop = cube_size
    seen = vision.ray_plane(calib, c["u"], c["v"], ztop)
    ref = pred if ref_uv is None else ref_uv
    exp = vision.ray_plane(calib, ref[0], ref[1], ztop)
    if seen is None or exp is None:
        return None
    shift = seen - exp
    new = [xyz_guess[0] + float(shift[0]), xyz_guess[1] + float(shift[1]), xyz_guess[2]]
    pts = vision.ray_plane(calib, c["us"], c["vs"], ztop)
    yaw = vision.square_yaw(pts[:, 0], pts[:, 1])
    if verbose:
        print("wrist: %s seen (%.0f,%.0f) pred (%.0f,%.0f) shift (%.3f,%.3f) m, yaw %+.2f" % (
            colour, c["u"], c["v"], pred[0], pred[1], shift[0], shift[1], yaw))
    return {"xyz": new, "yaw": float(yaw), "pixel": [c["u"], c["v"]], "pred_pixel": list(pred[:2]),
            "shift_m": [float(shift[0]), float(shift[1])], "area_px": c["area"]}


def measure_wrist_ref(robot, colour, cube_size, hover_z, verbose=True):
    """With a cube just grasped (closed on it, tool at grasp height): open, rise straight to hover_z, find the cube in
    the wrist image. The closing centred the cube between the fingers, so that pixel is where a cube under the tool
    appears from hover_z. Leaves the gripper OPEN at hover_z above the cube. Returns ref_uv [u, v] or None."""
    e = robot.state()["eef_pos"]
    robot.open_gripper()
    robot.move_to([e[0], e[1], hover_z])
    obs = robot.observe()
    masks = vision.class_masks(obs["cameras"]["wrist"]["rgb"])
    m = masks[colour] & ~masks["finger_green"] & ~masks["finger_yellow"]
    comps = vision.components(vision.erode(m, 2), min_area=150)
    pred = robot.world_to_pixel("wrist", [e[0], e[1], cube_size / 2])
    best = None
    for c in comps:
        d = math.hypot(c["u"] - pred[0], c["v"] - pred[1])
        if d < 200 and (best is None or d < best[0]):
            best = (d, c)
    if best is None or best[0] > 90:
        if verbose:
            print("wrist ref rejected: cube not within 90 px of the model's prediction")
        return None
    ref = [best[1]["u"], best[1]["v"]]
    if verbose:
        print("wrist ref at hover %.2f: cube seen (%.0f,%.0f), model predicted (%.0f,%.0f)" % (hover_z, ref[0], ref[1], pred[0], pred[1]))
    return ref


def pick(robot, xyz, colour, cube_size=0.025, yaw=0.0, hover_z=0.20, grip_z=None, refine=True,
         max_shift=0.08, wrist_ref_uv=None, measure_ref=False, search_px=220, verbose=True):
    """Pick the cube near `xyz` (base frame, its centre) of `colour` and lift it to hover_z.

    Opens, moves above the cube at hover_z (fingers across two faces), optionally re-centres with the wrist
    camera (up to 2 iterations, each shift <= max_shift), goes down vertically to grip_z (default
    cube_size/2, never below 0.010), closes, and lifts straight up to hover_z.
    measure_ref: after a successful close, measure the wrist reference pixel (measure_wrist_ref, ~60 steps) and
    grasp again; returned as "wrist_ref_uv" - pass it to later picks.
    Returns {"holding", "opening_m", "xyz" (final grasp point), "yaw", "refine": [...], "wrist_ref_uv", "steps"}.
    Fails as: holding False / opening_m ~0 (missed: cube not between the fingers, or the fingers too high);
    opening_m much larger than cube_size (grabbed two cubes or a bowl rim); reason "not_seen_by_wrist" (no blob of
    that colour within search_px of the predicted pixel at hover: the hand does NOT descend; the gripper stays open at
    hover_z).
    """
    s0 = robot.state()["steps_used"]
    gz = max(0.010, cube_size / 2 if grip_z is None else grip_z)
    robot.open_gripper()
    cur = robot.state()["yaw"]
    gy = grasp_yaw(yaw, cur)
    target = [float(xyz[0]), float(xyz[1]), cube_size / 2]
    robot.move_to([target[0], target[1], hover_z], yaw=gy)
    refs = []
    if refine:
        for it in range(3):
            w = wrist_find(robot, colour, target, cube_size, search_px=search_px, ref_uv=wrist_ref_uv, verbose=verbose)
            refs.append(w)
            if w is None:
                if it == 0:
                    # never grasp blind: the cube is not where the side camera says (or it is not a cube)
                    st = robot.state()
                    out = {"holding": False, "holding_at_close": False, "opening_m": st["gripper_opening_m"],
                           "xyz": target, "yaw": gy, "descend": None, "refine": refs, "wrist_ref_uv": None,
                           "reason": "not_seen_by_wrist", "steps": st["steps_used"] - s0}
                    if verbose:
                        print("pick %s: not seen by the wrist camera at hover, NOT descending" % colour)
                    return out
                break
            sh = math.hypot(*w["shift_m"])
            if sh > max_shift:
                if verbose:
                    print("wrist shift %.3f m too large, ignored" % sh)
                break
            target = w["xyz"]
            gy = grasp_yaw(w["yaw"], gy)
            robot.move_to([target[0], target[1], hover_z], yaw=gy)
            if sh < 0.004:
                break
    robot.move_to([target[0], target[1], cube_size + 0.04], yaw=gy)
    r = robot.move_to([target[0], target[1], gz], yaw=gy, max_steps=120)
    g = robot.close_gripper()
    robot.wait(3)
    st = robot.state()
    holding = bool(g.get("holding_something", False)) if isinstance(g, dict) else bool(g)
    ref = None
    if holding and measure_ref:
        ref = measure_wrist_ref(robot, colour, cube_size, hover_z, verbose=verbose)
        robot.move_to([target[0], target[1], cube_size + 0.04], yaw=gy)
        robot.move_to([target[0], target[1], gz], yaw=gy, max_steps=120)
        g = robot.close_gripper()
        robot.wait(3)
        holding = bool(g.get("holding_something", False)) if isinstance(g, dict) else bool(g)
        if not holding:
            ref = None   # the re-grasp failed: do not trust the reference
    robot.move_to([target[0], target[1], hover_z], yaw=gy)
    st2 = robot.state()
    still = st2["gripper_opening_m"] > 0.004
    out = {"reason": None if (holding and still) else "missed", "holding": holding and still, "holding_at_close": holding, "opening_m": st2["gripper_opening_m"],
           "xyz": target, "yaw": gy, "descend": r, "refine": refs, "wrist_ref_uv": ref, "steps": st2["steps_used"] - s0}
    if verbose:
        print("pick %s at (%.3f,%.3f) yaw %+.2f: holding=%s opening=%.3f m steps=%d" % (
            colour, target[0], target[1], gy, out["holding"], out["opening_m"], out["steps"]))
    return out
