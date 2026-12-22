"""Bounded motion helpers. Only the documented robot API is used."""
import math
import numpy as np


def _steps_for(dist):
    return int(max(15, round(2 * (8 + 100 * dist))))


def eef(robot, arm):
    return np.array(robot.state()[arm]["eef_pos"], dtype=float)


def safe_move(robot, xyz, arm="right", yaw=None, tilt=None, tol=0.006, extra_steps=0):
    """Straight-line move of one arm's tool point to xyz with a step bound of 2*(8+100*d), >= 15.

    Returns the move_to dict plus 'dist_m'. Never raises SafetyStop silently: the exception is caught and
    returned as {'reached': False, 'safety_stop': str(e)} so the caller can see it. A large tilt or yaw
    change costs extra steps (joint speed limit), pass extra_steps for those.
    """
    p = eef(robot, arm)
    d = float(np.linalg.norm(np.array(xyz, dtype=float) - p))
    ms = _steps_for(d) + int(extra_steps)
    try:
        r = robot.move_to([float(v) for v in xyz], yaw=yaw, max_steps=ms, tol=tol, arm=arm, tilt=tilt)
    except Exception as e:  # SafetyStop on the real robot
        return {"reached": False, "safety_stop": repr(e), "dist_m": d, "eef_pos": list(p)}
    r = dict(r)
    r["dist_m"] = d
    return r


def radial_angle(arm, xy):
    """Angle (rad) in the table plane of the direction from the arm's base to point xy."""
    by = 0.0 if arm == "left" else -0.61
    return math.atan2(xy[1] - by, xy[0])


def go_home_checked(robot, arm="both", max_steps=150):
    """Open both grippers? No: only moves home. Returns state of both arms after the move."""
    try:
        r = robot.go_home(arm=arm, max_steps=max_steps)
    except Exception as e:
        r = {"error": repr(e)}
    st = robot.state()
    return {"result": r, "left": st["left"]["eef_pos"], "right": st["right"]["eef_pos"],
            "steps_left": st["steps_left"]}
