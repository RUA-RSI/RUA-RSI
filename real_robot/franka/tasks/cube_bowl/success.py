"""Success check for cube_bowl (see contract.md). check(world) is called after every control step."""
import math

CUBES = {"red_cube_1": "orange_red_bowl", "red_cube_2": "orange_red_bowl",
         "green_cube_1": "teal_bowl", "green_cube_2": "teal_bowl",
         "yellow_cube_1": "orange_yellow_bowl", "yellow_cube_2": "orange_yellow_bowl"}
BOWLS = ("orange_red_bowl", "teal_bowl", "orange_yellow_bowl")
DISTRACTORS = ("distractor_black",)
R_IN_TOP = 0.072      # inner radius of the bowl at the rim (world bowl: 0.075 outer)
RIM_Z = 0.07
_start = {}


def _tilt(q):
    w, x, y, z = q
    # z axis of the body in world frame: third column of R
    zz = 1 - 2 * (x * x + y * y)
    return math.degrees(math.acos(max(-1.0, min(1.0, zz))))


def check(world, verbose=False):
    if not _start:
        _start["q"] = {n: world.joint_q(n) for n in world.joint_names() if n.startswith("fr3_joint")}
        _start["pos"] = {n: world.body_pos(n) for n in BOWLS + DISTRACTORS}
    ok = True
    why = []
    for b in BOWLS:
        p, p0 = world.body_pos(b), _start["pos"][b]
        if math.hypot(p[0] - p0[0], p[1] - p0[1]) > 0.02 or _tilt(world.body_quat(b)) > 10:
            ok = False; why.append(b + " moved/tipped")
    for d in DISTRACTORS:
        p, p0 = world.body_pos(d), _start["pos"][d]
        if math.dist(p, p0) > 0.01:
            ok = False; why.append(d + " disturbed")
    for c, b in CUBES.items():
        p, bp = world.body_pos(c), world.body_pos(b)
        r = math.hypot(p[0] - bp[0], p[1] - bp[1])
        # inside: within the inner radius, centre below the rim, not held up by the fingers
        if not (r < R_IN_TOP - 0.008 and p[2] < RIM_Z - 0.005):
            ok = False; why.append("%s not in %s (r=%.3f z=%.3f)" % (c, b, r, p[2]))
    if world.gripper_opening() < 0.07:
        ok = False; why.append("gripper not open")
    dq = max(abs(world.joint_q(n) - q) for n, q in _start["q"].items())
    if dq > 0.05:
        ok = False; why.append("arm not at start posture (%.3f rad)" % dq)
    if verbose:
        print("success" if ok else why)
    return ok
