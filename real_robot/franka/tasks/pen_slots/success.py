"""Success for pen_slots in the world: every slot holds a pen pushed in (centre within 6 mm of the slot centre x,
within 2.5 cm of the slot centre y, lying along y, centre z below 0.019 = seated on the floor of the groove), no pen elsewhere,
holder not moved (< 5 mm), gripper open, arm at home."""
import math

SLOT_X0, PITCH, SLOT_Y = 0.461, 0.0234, 0.017
HOLDER0 = (0.4925, 0.017)
HOME_Q = [0.0, -0.6283, 0.0, -2.5133, 0.0, 1.885, 0.7854]
_state = {}


def _axis_dev_from_y(q):
    w, x, y, z = q
    # pen axis = body x axis rotated; for a pen lying flat take yaw from the quaternion
    ax = (1 - 2 * (y * y + z * z), 2 * (x * y + w * z), 2 * (x * z - w * y))
    return math.degrees(math.acos(min(1.0, abs(ax[1]) / math.sqrt(ax[0] ** 2 + ax[1] ** 2 + ax[2] ** 2 + 1e-12))))


def evaluate(world):
    hx, hy, _ = world.body_pos("holder")
    if "h0" not in _state:          # first call: where the holder starts (a perturbed world may shift it)
        _state["h0"] = (hx, hy)
    dx, dy = hx - HOLDER0[0], hy - HOLDER0[1]
    moved = math.hypot(hx - _state["h0"][0], hy - _state["h0"][1])
    slots = [None] * 6
    loose = []
    for n in world.body_names():
        if "pen" not in n:
            continue
        x, y, z = world.body_pos(n)
        i = round((x - dx - SLOT_X0) / PITCH)
        sx = SLOT_X0 + i * PITCH + dx
        ok = (0 <= i < 6 and abs(x - sx) < 0.006 and abs(y - SLOT_Y - dy) < 0.025 and z < 0.019
              and _axis_dev_from_y(world.body_quat(n)) < 10)
        if ok and slots[i] is None:
            slots[i] = n
        else:
            loose.append(n)
    q = [world.joint_q(f"fr3_joint{k}") for k in range(1, 8)] if _has_joints(world) else None
    at_home = q is None or max(abs(a - b) for a, b in zip(q, HOME_Q)) < 0.05
    return {"slots": slots, "loose": loose, "holder_moved_m": moved,
            "gripper_open": world.gripper_opening() > 0.07, "at_home": at_home}


def _has_joints(world):
    try:
        world.joint_q("fr3_joint1")
        return True
    except Exception:
        return False


def check(world):
    e = evaluate(world)
    return (all(s is not None for s in e["slots"]) and not e["loose"] and e["holder_moved_m"] < 0.005
            and e["gripper_open"] and e["at_home"])
