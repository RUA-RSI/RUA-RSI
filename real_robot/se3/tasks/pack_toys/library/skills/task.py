"""Task-level helpers for 'put an object into a box lying with its front pointing a given direction'.

An object is described by its centre xy, the world angle of its FRONT direction (front_angle, rad: 0 = +x,
pi/2 = +y = toward the left arm) and a grasp point at `offset` m from the centre along the front direction
(negative = toward the back end).
"""
import math
import numpy as np
from library.skills.motion import pick, rotate_held, place, wrap, move


def grasp_point(center_xy, front_angle, offset, along=False):
    """World xy of the grasp point, and the closing yaw (across the long axis; along it if along=True, e.g. to
    pinch the back wall of a shoe's heel)."""
    f = np.array([math.cos(front_angle), math.sin(front_angle)])
    g = np.asarray(center_xy[:2], float) + offset * f
    return [float(g[0]), float(g[1])], float(wrap(front_angle + (0.0 if along else math.pi / 2)))


def pick_object(robot, arm, center_xy, front_angle, offset, grasp_z, open_width=None, lift_z=0.20, along=False):
    """Phase: grasp the object across its long axis at the grasp point and lift it. Returns pick()'s dict plus
    grasp_xy, grasp_yaw, front_angle. Check: held True and the wrist/topdown camera shows the object between the
    fingers, off the table."""
    g, yaw = grasp_point(center_xy, front_angle, offset, along)
    r = pick(robot, arm, g, yaw, grasp_z, open_width=open_width, lift_z=lift_z)
    r.update({"grasp_xy": g, "grasp_yaw": yaw, "front_angle": float(front_angle)})
    return r


def turn_front_to(robot, arm, front_angle_now, front_angle_goal=math.pi / 2):
    """Phase: rotate the held object about the vertical so its front points to front_angle_goal (default +y).
    The smaller of the two turning directions is used; rotate_held turns in <=45 deg increments so the turn
    really happens in that direction. Returns rotate_held()'s dict plus delta. Check |error| < 0.2."""
    d = wrap(front_angle_goal - front_angle_now)
    r = rotate_held(robot, arm, d)
    r["delta"] = float(d)
    return r


def place_object(robot, arm, target_center_xy, offset, release_z, front_angle_goal=math.pi / 2, carry_z=0.24,
                 retreat_z=0.24, via=None):
    """Phase: carry the held, already turned object so its CENTRE lands at target_center_xy (the grasp point goes
    to centre + offset*front direction), lower to release_z, release, retreat up. Returns place()'s dict plus
    release_xy. Check in the cameras: object inside the box, front toward +y (left)."""
    f = np.array([math.cos(front_angle_goal), math.sin(front_angle_goal)])
    g = np.asarray(target_center_xy[:2], float) + offset * f
    r = place(robot, arm, [float(g[0]), float(g[1])], release_z, carry_z=carry_z, retreat_z=retreat_z, via=via)
    r["release_xy"] = [float(g[0]), float(g[1])]
    return r


def measure_object(robot, arm, est_center_xy, kind, z, prior_front_angle, back=0.05, view_z=0.24, roi=None,
                   min_pixels=40, home_first=True):
    """Phase: bring `arm`'s wrist camera close to the object (gripper `back` m short of it at view_z, i.e. about
    15-25 cm from it) and measure the object's colour blob on the plane at height z (its visible top surface).

    The long-axis direction is ambiguous by pi; it is resolved to the direction closest to prior_front_angle (so
    the prior only needs to be right within +-90 deg). Returns dict: ok, center_xy (middle of the blob's extent
    along the axis), front_angle, length_m, width_m, n_pixels, bbox_px, view (view_point result), camera.
    home_first: go home first (recommended: a wrist left wound up by the previous object stalls the next grasp).
    Default roi excludes the image bottom corners where the fingers are. Fails: ok False (blob too small or not
    found) -> look at the wrist image; move the view (other `back`, view_z) or use the prior estimate.
    """
    from library.skills.motion import view_point
    if home_first:  # resets the wrist to the middle of its range (a wound-up wrist cannot reach some yaws later)
        robot.go_home(arm=arm, max_steps=100)
    vp = view_point(robot, arm, est_center_xy, back=back, z=view_z)
    if roi is None:
        u, v = vp["target_px"]
        roi = (u - 230, v - 170, u + 230, min(v + 170, 300))
    m = measure_blob_safe(robot, "wrist_" + arm, kind, z, roi, min_pixels)
    out = {"ok": bool(m.get("ok")), "view": {"target_px": vp["target_px"], "visible": vp["visible"]},
           "camera": "wrist_" + arm, "n_pixels": m.get("n_pixels", 0)}
    if not m.get("ok"):
        return out
    a = m["axis_angle"]
    if abs(wrap(a - prior_front_angle)) > math.pi / 2:
        a = wrap(a + math.pi)
    out.update({"center_xy": m["center_xy_extent"], "front_angle": float(a), "length_m": m["length_m"],
                "width_m": m["width_m"], "bbox_px": m["bbox_px"], "centroid_px": m["centroid_px"]})
    return out


def measure_blob_safe(robot, camera, kind, z, roi, min_pixels):
    from library.skills.perceive import measure_blob
    try:
        return measure_blob(robot, camera, kind, z, roi=roi, min_pixels=min_pixels)
    except Exception as e:  # keep the phase alive; report
        return {"ok": False, "error": repr(e)}
