"""Success check for: cover blocks left->right with upside-down cups, uncover green, dark blue, cyan, arms home.
check(world) is called after every control step; state is kept in module globals."""
import math

CUPS = ["cup_left", "cup_middle", "cup_right"]
BLOCKS = ["block_dark_blue", "block_cyan", "block_green"]      # left -> right = required cover order
UNCOVER_ORDER = ["block_green", "block_dark_blue", "block_cyan"]
HOME = {"left": [0.255, 0.0, 0.157], "right": [0.255, -0.611, 0.157]}
COVER_R = 0.025      # cup centre within 2.5 cm of block centre (inner rim radius ~3.9 cm, block half-diag ~1.8 cm)
FREE_R = 0.07        # uncovered: no cup centre within 7 cm of the block
covered_at = {}      # block -> step first covered (while resting on the table)
uncovered_at = {}    # block -> step first uncovered after all three were covered
all_covered = None
failed = None
t = 0
min_up = {}


def _up(q):
    w, x, y, z = q
    return 1 - 2 * (x * x + y * y)        # z-component of the cup's own z axis (1 = upright body = upside-down cup)


def _d(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def check(world):
    global all_covered, failed, t
    t += 1
    if failed:
        return False
    for c in CUPS:
        u = _up(world.body_quat(c))
        if u < min_up.get(c, 2):
            min_up[c] = u
            if u < 0.97:
                print("TILT", c, round(math.degrees(math.acos(max(-1, min(1, u)))), 1), "deg at step", t)
        if _up(world.body_quat(c)) < 0.8:
            failed = "cup %s tipped over at step %d" % (c, t)
            print("FAIL", failed)
            return False
    cups = {c: world.body_pos(c) for c in CUPS}
    blocks = {b: world.body_pos(b) for b in BLOCKS}
    for b in BLOCKS:
        if blocks[b][2] > 0.03:
            failed = "block %s lifted/knocked at step %d" % (b, t); print("FAIL", failed); return False
    cov = {b: any(_d(cups[c], blocks[b]) < COVER_R and cups[c][2] < 0.012 for c in CUPS) for b in BLOCKS}
    free = {b: all(_d(cups[c], blocks[b]) > FREE_R for c in CUPS) for b in BLOCKS}
    if all_covered is None:
        for b in BLOCKS:
            if cov[b] and b not in covered_at:
                covered_at[b] = t
                order = [x for x in BLOCKS if x in covered_at]
                if order != BLOCKS[:len(order)]:
                    failed = "cover order wrong: %s" % order; print("FAIL", failed); return False
                print("COVERED", b, t)
        if all(cov.values()):
            all_covered = t
            print("ALL COVERED", t)
        return False
    for b in BLOCKS:
        if free[b] and b not in uncovered_at:
            uncovered_at[b] = t
            order = sorted(uncovered_at, key=lambda k: uncovered_at[k])
            if order != UNCOVER_ORDER[:len(order)]:
                failed = "uncover order wrong: %s" % order; print("FAIL", failed); return False
            print("UNCOVERED", b, t)
    if len(uncovered_at) == 3 and all(free.values()):
        home = all(_d3(world.tcp(a), HOME[a]) < 0.03 for a in HOME)
        return home
    return False


def _d3(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
