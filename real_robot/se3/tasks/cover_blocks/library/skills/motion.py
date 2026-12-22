"""Bounded motion helpers. Every move gets max_steps = 2 * (8 + 100 * distance), at least 15."""
import math


def steps_for(robot, arm, xyz):
    p = robot.state()[arm]["eef_pos"]
    d = math.sqrt(sum((a - b) ** 2 for a, b in zip(p, xyz)))
    return max(15, int(2 * (8 + 100 * d)))


def move(robot, arm, xyz, yaw=None, tilt=None, tol=0.006, extra=0):
    """Bounded straight-line move of one arm's tool point. Returns the move_to result dict
    (reached / planned / blocked / eef_pos / error_m / steps_used)."""
    xyz = [float(c) for c in xyz]
    ms = steps_for(robot, arm, xyz) + extra
    kw = dict(max_steps=ms, tol=tol, arm=arm)
    if yaw is not None:
        kw["yaw"] = yaw
    if tilt is not None:
        kw["tilt"] = tilt
    return robot.move_to(xyz, **kw)


def other(arm):
    return "left" if arm == "right" else "right"


def home(robot, arm="both", max_steps=120):
    """Joint-space move back to the folded start pose. Returns the final robot.state()."""
    robot.go_home(arm=arm, max_steps=max_steps)
    return robot.state()
