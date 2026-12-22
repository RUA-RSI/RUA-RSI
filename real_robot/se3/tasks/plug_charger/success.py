"""World success check (see contract.md): charger prongs fully in one socket of the strip, prongs pointing
down, charger body resting on the strip top, both arms back home (so the charger was let go), for 10 steps."""
import math
import numpy as np

_ok = 0
HOME = {"left": [0.254, 0.003, 0.159], "right": [0.254, -0.610, 0.155]}
SOCK_Y = [0.072 - 0.04 * k for k in range(6)]


def _R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def plugged(world):
    pc = np.array(world.body_pos("charger")); Rc = _R(world.body_quat("charger"))
    ps = np.array(world.body_pos("power_strip")); Rs = _R(world.body_quat("power_strip"))
    prong = Rc[:, 0]
    tip = pc + Rc @ np.array([0.0295, 0, 0])
    loc = Rs.T @ (tip - ps)
    in_hole = any(abs(loc[0]) < 0.006 and abs(loc[1] - y) < 0.0105 for y in SOCK_Y) and loc[2] < 0.017
    seated = (Rs.T @ (pc - ps))[2] < 0.026 + 0.0135 + 0.004
    return bool(in_hole and seated and prong[2] < -0.95)


def check(world):
    global _ok
    home = all(np.linalg.norm(np.array(world.tcp(a)) - HOME[a]) < 0.03 for a in HOME)
    _ok = _ok + 1 if (home and plugged(world)) else 0
    return _ok >= 10
