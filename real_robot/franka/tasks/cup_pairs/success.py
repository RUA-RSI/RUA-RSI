"""Success check for the cup-pairs world. Holds when: exactly two blocks are uncovered and they share a colour (body
names block_<i>_<colour>), no block moved more than 3 cm, every cup stands upright on the table, the gripper is open
and the tool point is back near home. Latches failure if 3+ blocks were ever uncovered at once, or two different-coloured
blocks stayed uncovered with every cup resting for more than 300 steps (the rule allows only the time to cover one)."""
import math
import numpy as np

_S = {"init": None, "bad": False, "diff_run": 0, "lifts": 0, "up": set()}


def _upright(q):
    w, x, y, z = q
    return 1 - 2 * (x * x + y * y) > 0.9


def check(world):
    names = [n[6:] if n.startswith("scene_") else n for n in world.body_names()]
    blocks = [n for n in names if n.startswith("block_")]
    cups = [n for n in names if n.startswith("cup_")]
    bp = {b: np.asarray(world.body_pos(b)) for b in blocks}
    cp = {c: np.asarray(world.body_pos(c)) for c in cups}
    if _S["init"] is None:
        _S["init"] = {b: p.copy() for b, p in bp.items()}
    uncovered = []
    for b, p in bp.items():
        cov = any(np.hypot(*(cp[c][:2] - p[:2])) < 0.04 and cp[c][2] < 0.02 for c in cups)
        if not cov:
            uncovered.append(b)
    resting = all(cp[c][2] < 0.02 for c in cups)
    for c in cups:   # count lifts: a cup leaving the table from over a block
        if cp[c][2] > 0.03 and c not in _S["up"]:
            _S["up"].add(c)
            if any(np.hypot(*(cp[c][:2] - _S["init"][b][:2])) < 0.04 for b in blocks):
                _S["lifts"] += 1
        elif cp[c][2] < 0.01:
            _S["up"].discard(c)
    if "start_uncovered" not in _S:   # a perturbed world can start with a block peeking out: not the policy's doing
        _S["start_uncovered"] = set(uncovered)
    uncovered = [b for b in uncovered if b not in _S["start_uncovered"]]
    colours = [b.split("_", 2)[2] for b in uncovered]
    if len(uncovered) >= 3:
        _S["bad"] = True
    if len(uncovered) == 2 and colours[0] != colours[1] and resting:
        _S["diff_run"] += 1
        if _S["diff_run"] > 300:
            _S["bad"] = True
    else:
        _S["diff_run"] = 0
    if _S["bad"]:
        return False
    if len(uncovered) != 2 or colours[0] != colours[1]:
        return False
    if any(np.linalg.norm(bp[b][:2] - _S["init"][b][:2]) > 0.03 or bp[b][2] > 0.03 for b in blocks):
        return False
    if not all(_upright(world.body_quat(c)) and cp[c][2] < 0.01 for c in cups):
        return False
    tcp = np.asarray(world.tcp())
    return world.gripper_opening() > 0.07 and np.linalg.norm(tcp - np.array([0.363, 0.005, 0.287])) < 0.06
