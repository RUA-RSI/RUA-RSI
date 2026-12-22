"""Pick and place with re-measuring right before the grasp and right before the release.

  go(robot, xyz, yaw)                          bounded move_to (tol 1 cm, step cap)
  pick(robot, xy, ...)                         hover, re-measure, descend, close, lift, check
  place(robot, xy, surface_z, hold, ...)       carry, hover, re-measure destination, lower, open, retreat
  open_ok(robot)                               opening after close: > 4 mm means something is held

The target or destination may move a few cm when the gripper gets near it, so both pick and
place stop at a hover pose, wait, measure again from the cameras and correct before descending.
"""
import math
import numpy as np
from library.skills.perception import measure, describe

FINGER_LEN = 0.045    # eef must stay above (object top - this) or the hand hits the object top
MAX_OPEN = 0.078      # widest object the fingers can span (m)


def go(robot, xyz, yaw=None, tol=0.01, max_steps=60):
    r = robot.move_to([float(v) for v in xyz], yaw=yaw, max_steps=max_steps, tol=tol)
    return r


def eef(robot):
    return np.asarray(robot.state()["eef_pos"], dtype=float)


def open_ok(robot, min_open=0.004):
    return robot.state()["gripper_opening_m"] > min_open


def lift_to(robot, z, max_steps=40):
    p = eef(robot)
    if p[2] < z - 0.005:
        go(robot, [p[0], p[1], z], max_steps=max_steps)


def travel(robot, xy, z_travel, yaw=None):
    """Up to z_travel, across at z_travel, (never sweeps low through the scene)."""
    lift_to(robot, z_travel)
    return go(robot, [xy[0], xy[1], max(z_travel, eef(robot)[2])], yaw=yaw, max_steps=80, tol=0.015)


def pick(robot, xy, grasp_z=None, yaw="auto", radius=0.07, z_travel=None, hover=0.08,
         remeasure=True, offset=(0.0, 0.0), close_steps=15, lift=0.10, support=None):
    """Grasp the object near xy from above.

    grasp_z: eef height at the grasp. Default: about mid-height, but never deeper than
             top - FINGER_LEN (tall objects are grasped near the top, e.g. a bottle neck).
    yaw:     "auto" = fingers across the measured narrow side; or a number; or None (keep).
    offset:  (dx, dy) of the grasp point from the measured centre, e.g. (0, +r - 0.01)
             to pinch the +y wall of a bowl/mug wider than the gripper (use yaw=0 then).
    Returns a dict: held, opening, grasp (eef xyz), centre (object xy), bottom_below_eef,
    object (the measurement), or raises nothing - check "held".
    """
    m = measure(robot, xy, radius, support=support)
    if m is None:
        print("pick: nothing found near", xy)
        return {"held": False, "object": None}
    print("pick: first measure", describe(m))
    if z_travel is None:
        z_travel = m["top_z"] + hover
    robot.open_gripper(steps=8)

    def plan(m):
        if yaw == "auto":
            # round things: keep the current yaw (rotating costs steps)
            y = m["grasp_yaw"] if m["length"] - m["width"] > 0.012 else None
        else:
            y = yaw
        c = np.asarray(m["centre"], dtype=float)
        gz = grasp_z
        if gz is None:
            gz = max(m["support_z"] + 0.5 * m["height"], m["top_z"] - FINGER_LEN, m["support_z"] + 0.012)
        return y, c, gz

    y, c, gz = plan(m)
    gxy = c + np.asarray(offset)
    travel(robot, gxy, z_travel, yaw=y)
    go(robot, [gxy[0], gxy[1], m["top_z"] + hover], yaw=y, max_steps=40)
    if remeasure:
        robot.wait(3)
        m2 = measure(robot, c, radius, support=support)
        if m2 is not None and m2["length"] > m["length"] + 0.03:
            # merged with a neighbour that the hover view now sees: segment at half height
            m2b = measure(robot, c, radius, min_height=max(0.012, 0.5 * m["height"]), support=m["support_z"])
            print("pick: re-measure looked merged", describe(m2), "-> re-segmented", describe(m2b))
            m2 = m2b if (m2b is not None and m2b["length"] <= m["length"] + 0.03) else None
        if m2 is not None:
            print("pick: re-measure", describe(m2))
            shift = math.hypot(m2["centre"][0] - c[0], m2["centre"][1] - c[1])
            m = m2
            y, c, gz = plan(m)
            gxy = c + np.asarray(offset)
            if shift > 0.006:
                go(robot, [gxy[0], gxy[1], m["top_z"] + hover], yaw=y, max_steps=40)
                m3 = measure(robot, c, radius, support=support)
                if m3 is not None and math.hypot(m3["centre"][0] - c[0], m3["centre"][1] - c[1]) < 0.05:
                    m = m3
                    y, c, gz = plan(m)
                    gxy = c + np.asarray(offset)
    if m["width"] > MAX_OPEN and offset == (0.0, 0.0) and yaw == "auto":
        print("pick: WARNING object %.3f wide > gripper; consider a wall pinch (offset)" % m["width"])
    go(robot, [gxy[0], gxy[1], gz], yaw=y, max_steps=50, tol=0.008)
    robot.close_gripper(steps=close_steps)
    robot.wait(2)
    p = eef(robot)
    lift_to(robot, max(p[2] + lift, z_travel if lift >= 0.1 else p[2] + lift))
    held = open_ok(robot)
    res = {"held": bool(held), "opening": round(robot.state()["gripper_opening_m"], 4),
           "grasp": [round(float(v), 4) for v in p], "centre": [float(c[0]), float(c[1])],
           "yaw": y, "bottom_below_eef": round(float(p[2] - m["support_z"]), 4),
           "top_above_eef": round(float(m["top_z"] - p[2]), 4), "object": m}
    print("pick:", {k: v for k, v in res.items() if k != "object"})
    return res


def place(robot, xy, surface_z, hold, clearance=0.015, z_travel=None, yaw=None,
          remeasure_radius=None, hover=0.06, retreat=0.08, open_steps=10, dest=None):
    """Put the held object so that its centre lands on xy, its bottom `clearance` above surface_z.

    hold: the dict returned by pick() (uses its grasp-to-centre offset and bottom_below_eef).
          You can also pass {"grasp": [x,y,z], "centre": [x,y], "bottom_below_eef": d}.
    surface_z: height of what it is put on (plate surface, rim of a basket + margin, shelf...).
    remeasure_radius: (default with dest=: its radius + 2 cm) re-measure the destination at the hover pose and shift xy by however
          much it moved (the held object is ignored). Use about the destination's radius + 2 cm.
          Without dest, xy is taken as the destination's centre; pass dest= when xy is off-centre.
    z_travel: carry height; must clear every obstacle on the way by > bottom_below_eef.
    dest: the destination's measure() dict; the re-measure then segments it at half its height
          (keeps a low neighbour such as a plate from merging with a bowl), and a re-measure that is
          much smaller than dest (an object already inside it) is rejected. ALWAYS pass dest.
    """
    off = np.asarray(hold["grasp"][:2], dtype=float) - np.asarray(hold["centre"], dtype=float)
    below = float(hold["bottom_below_eef"])
    rel_z = surface_z + below + clearance
    if z_travel is None:
        z_travel = max(eef(robot)[2], rel_z + hover + 0.03)
    tgt = np.asarray(xy, dtype=float)
    travel(robot, tgt + off, z_travel, yaw=yaw)
    go(robot, [*(tgt + off), rel_z + hover], yaw=yaw, max_steps=40)
    if remeasure_radius is None and dest is not None:
        remeasure_radius = min(0.12, 0.5 * max(dest["length"], dest["width"]) + 0.02)
    if remeasure_radius:
        robot.wait(3)
        held_bottom = eef(robot)[2] - below
        kw = {}
        if dest is not None:
            kw = {"min_height": max(0.012, 0.5 * dest["height"]), "support": dest["support_z"]}
        ref = np.asarray(dest["centre"], dtype=float) if dest is not None else tgt.copy()
        m = measure(robot, ref, remeasure_radius, z_max=held_bottom - 0.01, **kw)
        if m is not None and dest is not None and (m["height"] < 0.7 * dest["height"] - 0.005
                                                    or m["length"] < 0.7 * dest["length"] - 0.01):
            # e.g. an object already inside the container was found instead of the container
            print("place: re-measure rejected (not the destination):", describe(m))
            m = None
        if m is not None:
            print("place: destination re-measure", describe(m))
            shift = np.asarray(m["centre"], dtype=float) - ref
            if 0.006 < np.hypot(*shift) < remeasure_radius + 0.03:
                print("place: destination moved by", np.round(shift, 3))
                tgt = tgt + shift
                go(robot, [*(tgt + off), rel_z + hover], yaw=yaw, max_steps=40)
    go(robot, [*(tgt + off), rel_z], yaw=yaw, max_steps=40, tol=0.008)
    robot.open_gripper(steps=open_steps)
    robot.wait(3)
    p = eef(robot)
    go(robot, [p[0], p[1], p[2] + retreat], max_steps=30)
    print("place: released at", np.round(p, 3), "target centre", np.round(tgt, 3))
    return {"released_at": [float(v) for v in p], "target": [float(tgt[0]), float(tgt[1])]}
