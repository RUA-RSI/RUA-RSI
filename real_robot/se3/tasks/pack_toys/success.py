"""check(world) -> bool. True when: all four objects (car, shoe, hammer, toothbrush) lie inside the box footprint
and low (z < 0.12, i.e. not on a wall), each front axis (body +x) within 35 deg of world +y, the box has not been
moved > 3 cm or turned > 10 deg since the start, and both tool points are back within 5 cm of home.
Uses the WorldView API: body_pos, body_quat (w,x,y,z), tcp(arm)."""
import math
import numpy as np

_init = {}
OBJECTS = ("car", "shoe", "hammer", "toothbrush")
HOME = {"left": np.array([0.256, 0.003, 0.152]), "right": np.array([0.256, -0.61, 0.148])}
BOX_HALF = (0.1825, 0.1895)


def _R(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def check(world):
    bp = np.array(world.body_pos("box"))
    bR = _R(world.body_quat("box"))
    yaw = math.atan2(bR[1, 0], bR[0, 0])
    if "box" not in _init:
        _init["box"] = (bp.copy(), yaw)
    b0, y0 = _init["box"]
    if np.linalg.norm(bp[:2] - b0[:2]) > 0.03:
        return False
    if abs((yaw - y0 + math.pi) % (2 * math.pi) - math.pi) > math.radians(10):
        return False
    ex, ey = bR[:2, 0], bR[:2, 1]
    for name in OBJECTS:
        p = np.array(world.body_pos(name))
        rel = p[:2] - bp[:2]
        if abs(rel @ ex) > BOX_HALF[0] - 0.005 or abs(rel @ ey) > BOX_HALF[1] - 0.005 or p[2] > 0.12:
            return False
        f = _R(world.body_quat(name)) @ np.array([1.0, 0, 0])
        f = f[:2] / (np.linalg.norm(f[:2]) + 1e-9)
        if f[1] < math.cos(math.radians(35)):
            return False
    for arm in ("left", "right"):
        if np.linalg.norm(np.array(world.tcp(arm)) - HOME[arm]) > 0.05:
            return False
    return True
