"""Success for cube_order in my world: R,Y,G,B,P left->right (increasing base y), each inside its own cell, upright,
exactly 4 moves (cube lifts), gripper open, tool point back at its start position."""
import math

COLOURS = ["red", "yellow", "green", "blue", "purple"]
HALF = (0.068, 0.0525)  # cell half-size in my scene.xml (x, y)
MIN_MOVES = 4
_s = {"start": None, "lifted": {}, "moves": 0}


def check(world):
    if _s["start"] is None:
        _s["start"] = list(world.tcp())
    # count moves: a cube rising above 3 cm is one pick
    for c in COLOURS:
        z = world.body_pos(c + "_cube")[2]
        up = z > 0.03
        if up and not _s["lifted"].get(c):
            _s["moves"] += 1
        _s["lifted"][c] = up
    cells = [world.body_pos("cell_%d" % i) for i in range(6)]
    at = []
    for c in COLOURS:
        p = world.body_pos(c + "_cube")
        q = world.body_quat(c + "_cube")
        tilt = 2 * math.degrees(math.acos(min(1.0, math.sqrt(q[0] ** 2 + q[3] ** 2))))
        if tilt > 10 or p[2] > 0.02:
            return False
        inside = [i for i, cp in enumerate(cells) if abs(p[0] - cp[0]) < HALF[0] and abs(p[1] - cp[1]) < HALF[1]]
        if len(inside) != 1:
            return False
        at.append(inside[0])
    if len(set(at)) != 5 or at != sorted(at):  # cells are ordered by y = left->right in the side view
        return False
    if _s["moves"] != MIN_MOVES:
        return False
    if world.gripper_opening() < 0.07:
        return False
    return math.dist(world.tcp(), _s["start"]) < 0.03
