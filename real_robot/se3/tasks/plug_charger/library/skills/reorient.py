"""Rotate a held object about vertical (yaw) in small increments and tilt it."""
import math
from library.skills.motion import safe_move, eef


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def rotate_yaw_held(robot, arm, delta, max_inc=0.9):
    """Turn the held object by `delta` rad about the vertical at the current position (gripper down),
    in increments of at most max_inc so the controller cannot pick the yaw+pi wrist solution.

    Returns {'yaw_before', 'yaw_after', 'turned': yaw_after - yaw_before (wrapped), 'opening'}.
    Check 'turned' against delta: the object turns by what the wrist actually turned.
    """
    y0 = float(robot.state()[arm]["yaw"])
    n = max(1, int(math.ceil(abs(delta) / max_inc)))
    p = eef(robot, arm)
    cur = y0
    for i in range(n):
        cur = y0 + delta * (i + 1) / n
        safe_move(robot, p, arm=arm, yaw=cur, extra_steps=12)
        robot.wait(4)
    y1 = float(robot.state()[arm]["yaw"])
    return {"yaw_before": y0, "yaw_after": y1, "turned": _wrap(y1 - y0),
            "opening": float(robot.state()[arm]["gripper_opening"])}


def tilt_held(robot, arm, xyz, yaw, tilt, n_inc=3):
    """Move the held object to xyz while tilting the gripper to `tilt` (rad, leaning away from the arm's
    base; 1.57 = gripper horizontal, pointing away from the base), in n_inc increments.
    yaw is the finger-closing line in the table plane (keep it perpendicular to the radial direction,
    so the object rotates about the closing axis). Ends at rest.

    Returns {'reached', 'eef_pos', 'opening', 'moves'}. A drop shows as opening < ~8 mm.
    """
    p0 = eef(robot, arm)
    moves = []
    t0 = 0.0
    for i in range(n_inc):
        f = (i + 1) / n_inc
        p = [p0[k] + f * (xyz[k] - p0[k]) for k in range(3)]
        moves.append(safe_move(robot, p, arm=arm, yaw=yaw, tilt=t0 + f * (tilt - t0), extra_steps=20))
    robot.wait(3)
    return {"reached": bool(moves[-1].get("reached", False)), "eef_pos": list(eef(robot, arm)),
            "opening": float(robot.state()[arm]["gripper_opening"]), "moves": moves}
