"""Success: one bowl stack with every bowl, one cup stack with every cup, both on the table; gripper open; arm home."""
import math
import numpy as np

HOME_TCP = np.array([0.363, -0.008, 0.287])


def _upright(q):
    w, x, y, z = q
    return 1 - 2 * (x * x + y * y) > 0.9          # body z-axis within ~25 deg of vertical


def _one_stack(world, names):
    if not names:
        return True, None
    P = np.array([world.body_pos(n) for n in names], float)
    if not all(_upright(world.body_quat(n)) for n in names):
        return False, None
    low = P[np.argmin(P[:, 2])]
    if low[2] > 0.01 or P[:, 2].min() < -0.01:     # bottom item stands on the table
        return False, None
    if np.max(np.linalg.norm(P[:, :2] - low[:2], axis=1)) > 0.03:
        return False, None
    if np.any(np.abs(P[:, 0] - 0.62) > 0.36) or np.any(np.abs(P[:, 1]) > 0.65):
        return False, None
    return True, low[:2]


def check(world):
    names = world.body_names()
    bowls = [n for n in names if n.startswith("scene_bowl")]
    cups = [n for n in names if n.startswith("scene_cup")]
    ok_b, cb = _one_stack(world, bowls)
    ok_c, cc = _one_stack(world, cups)
    if not (ok_b and ok_c):
        return False
    if cb is not None and cc is not None and np.linalg.norm(cb - cc) < 0.10:
        return False                               # cups standing in / on the bowl stack
    if world.gripper_opening() < 0.07:
        return False
    return bool(np.linalg.norm(np.array(world.tcp(), float) - HOME_TCP) < 0.03)
