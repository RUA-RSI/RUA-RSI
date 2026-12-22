"""World success check (see contract.md): each plate holds exactly one flat slice whose centre is over the plate's
floor, the toaster has not moved (< 1 cm) or tipped, the gripper is open and the arm is at its home posture."""
import numpy as np

HOME = np.array([0.0, -0.6283, 0.0, -2.5133, 0.0, 1.885, 0.7854])
_T0 = {}


def check(world):
    t = np.array(world.body_pos("toaster"))
    tq = np.array(world.body_quat("toaster"))
    if "t" not in _T0:
        _T0["t"] = t
    if np.linalg.norm(t[:2] - _T0["t"][:2]) > 0.01 or abs(tq[0]) < 0.99:
        return False
    plates = {p: np.array(world.body_pos(p)) for p in ("plate_orange", "plate_blue")}
    count = {p: 0 for p in plates}
    for s in ("bread_back", "bread_front"):
        b = np.array(world.body_pos(s))
        if b[2] > 0.03:                      # not lying flat on a plate
            return False
        on = [p for p, c in plates.items() if np.hypot(*(b[:2] - c[:2])) < 0.045]
        if len(on) != 1:
            return False
        count[on[0]] += 1
    if sorted(count.values()) != [1, 1]:
        return False
    if world.gripper_opening() < 0.07:
        return False
    names = [n for n in world.joint_names() if "joint" in n and "finger" not in n][:7]
    q = np.array([world.joint_q(n) for n in names])
    return bool(len(q) == 7 and np.max(np.abs(q - HOME)) < 0.05)
