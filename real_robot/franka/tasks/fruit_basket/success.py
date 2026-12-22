"""check(world): the task's success condition in the simulated world."""
import numpy as np
COL = np.array([0.581, -0.183]); BOWL = np.array([0.589, 0.210])
FRUITS = ("banana", "orange", "mango"); VEG = ("corn", "eggplant", "cabbage")
HOME_TCP = np.array([0.36, 0.0, 0.29])   # go_home() tool point (t0 state: 0.364, -0.008, 0.288)


def _pos(world, name):
    return np.asarray(world.body_pos(name), float)


def _upright(world, name):
    w, x, y, z = np.asarray(world.body_quat(name), float)
    return 1 - 2 * (x * x + y * y) > 0.97      # body z axis within ~14 deg of vertical


def _inside(p, c, r=0.14):
    return np.hypot(p[0] - c[0], p[1] - c[1]) < r and p[2] < 0.12


def check(world):
    try:
        for f in FRUITS:
            if not _inside(_pos(world, f), COL):
                return False
        for v in VEG:
            if not _inside(_pos(world, v), BOWL):
                return False
        if np.hypot(*(_pos(world, "colander")[:2] - COL)) > 0.02 or np.hypot(*(_pos(world, "bowl")[:2] - BOWL)) > 0.02:
            return False
        if not (_upright(world, "colander") and _upright(world, "bowl")):
            return False
        return world.gripper_opening() > 0.07 and np.linalg.norm(np.asarray(world.tcp(), float) - HOME_TCP) < 0.03
    except Exception:
        return False
