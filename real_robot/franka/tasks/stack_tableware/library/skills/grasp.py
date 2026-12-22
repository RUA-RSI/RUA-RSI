"""Pick and place upside-down cups and bowls with the binary parallel gripper (8 cm max opening)."""
import math
import numpy as np
from library.skills.common import SAFE_Z, travel, descend, lift, wrap_yaw

FINGER_HALF_SPAN = 0.045    # fingertip centre distance from the tool point when open (8 cm opening + pad)


def choose_yaw(xy, obstacles, candidates=12):
    """Grasp yaw (fingers close along yaw) whose two finger positions (+-5 cm) stay farthest from obstacle
    centres (list of [x, y]). Returns yaw in [-pi/2, pi/2)."""
    if not obstacles:
        return math.pi / 2
    best, by = -1, 0.0
    for k in range(candidates):
        a = -math.pi / 2 + math.pi * k / candidates
        f = [np.array(xy) + s * 0.05 * np.array([math.cos(a), math.sin(a)]) for s in (1, -1)]
        d = min(np.linalg.norm(fi - np.array(o)) for fi in f for o in obstacles)
        if d > best:
            best, by = d, a
    return by


def pick_cup(robot, xy, top_h, depth=0.03, yaw=None, obstacles=None):
    """Grasp an upside-down cup (or the top cup of a cup stack) from the side, `depth` below its top.

    Open, travel at SAFE_Z above xy, descend to above the top, go down to z = top_h - depth, close, check, lift to
    SAFE_Z. Returns {"holding", "opening_m", "grasp_z", "yaw", "depth"}; holding False means the fingers closed
    on nothing (missed: wrong xy, or the cup was pushed): the gripper is reopened and lifted.
    The fingers are 8 cm apart open; a cup ~7-8 cm wide near its rim is tight, so grasp near the (narrower) top."""
    if yaw is None:
        yaw = choose_yaw(xy, obstacles or [])
    robot.open_gripper()
    travel(robot, xy, max(SAFE_Z, top_h + 0.10), yaw=yaw)
    descend(robot, top_h + 0.05, yaw=yaw)
    gz = max(top_h - depth, 0.015)
    descend(robot, gz, yaw=yaw)
    robot.close_gripper()
    st = robot.state()
    holding = st["gripper_opening_m"] > 0.01
    if not holding:
        robot.open_gripper()
    lift(robot, SAFE_Z)
    st2 = robot.state()
    still = st2["gripper_opening_m"] > 0.01 and st2["gripper"] > 0.05
    return {"holding": bool(holding and still), "opening_m": float(st2["gripper_opening_m"]), "grasp_z": gz,
            "yaw": yaw, "depth": depth, "steps": st2["steps_used"]}


def place_cup_on(robot, target_xy, target_top_h, held_h=0.095, depth=0.03, overlap=0.03):
    """Put the held upside-down cup over an upside-down cup stack at target_xy whose top is at target_top_h.

    held_h: height of the held cup (rim to top); depth: how far below its top it was grasped. The held rim is
    lowered to target_top_h - overlap (so the stack guides it), then the gripper opens and the arm lifts to SAFE_Z.
    For an empty spot on the table use target_top_h = 0 and overlap = -0.005.
    Returns {"release_z", "steps"}. Check in the side image that the stack grew by one cup and stands upright."""
    rz = target_top_h - overlap + held_h - depth
    rz = max(rz, held_h - depth + 0.003)
    travel(robot, target_xy, max(SAFE_Z, target_top_h + held_h + 0.06))
    descend(robot, rz + 0.04)
    descend(robot, rz)
    robot.open_gripper()
    lift(robot, SAFE_Z)
    return {"release_z": rz, "steps": robot.state()["steps_used"]}


def bowl_grasp_point(center_xy, rim_d, direction, inset=0.012):
    """Tool point over the bowl wall: centre + (rim radius - inset) * direction. Returns (xy, yaw)."""
    d = np.array(direction, float); d /= np.linalg.norm(d)
    g = np.array(center_xy) + (rim_d / 2 - inset) * d
    return g.tolist(), wrap_yaw(math.atan2(d[1], d[0]))


def pick_bowl(robot, center_xy, rim_h, rim_d=0.15, direction=(0.0, -1.0), depth=0.025, inset=0.012):
    """Grasp a bowl (or a whole bowl stack: both walls are pinched together) by its rim wall.

    The tool point goes over the wall on the side `direction` (unit xy from the bowl centre; default towards the
    robot), fingers closing radially. World tests: from +-y (yaw pi/2) it held every time (opening ~0.003
    after the lift); from +-x it slipped 3 of 4 times, so prefer direction (0, +-1) (one finger inside the bowl, one outside), down to rim_h - depth, close, lift.
    Returns {"holding", "opening_m", "grasp_xy", "yaw", "offset" (grasp_xy - center), "grasp_z", "depth"}.
    holding False: missed the wall (centre or rim_d off by > 1.5 cm): reopened and lifted."""
    g, yaw = bowl_grasp_point(center_xy, rim_d, direction, inset)
    robot.open_gripper()
    travel(robot, g, max(SAFE_Z, rim_h + 0.12), yaw=yaw)
    descend(robot, rim_h + 0.04, yaw=yaw)
    gz = max(rim_h - depth, 0.012)
    descend(robot, gz, yaw=yaw)
    c = robot.close_gripper()
    st = robot.state()
    contact = bool(c.get("holding_something", st["gripper_opening_m"] > 0.002))
    if not contact:
        robot.open_gripper()
    lift(robot, SAFE_Z)
    st2 = robot.state()
    # a pinched wall is only 2-5 mm thick: the opening after the lift is small but not ~0
    return {"holding": bool(contact and st2["gripper_opening_m"] > 0.0015), "contact_at_close": contact,
            "opening_at_close": float(st["gripper_opening_m"]),
            "opening_m": float(st2["gripper_opening_m"]), "grasp_xy": g, "yaw": yaw,
            "offset": [g[0] - center_xy[0], g[1] - center_xy[1]], "grasp_z": gz, "depth": depth}


def place_bowl_in(robot, target_xy, target_rim_h, offset, depth=0.025, drop=0.025, n_held=1, nest_step=0.012):
    """Lower the held bowl(s) into the bowl stack at target_xy (rim at target_rim_h) and release.

    offset: the pick's grasp offset (grasp_xy - bowl centre), kept with the same yaw so the held bowl ends up centred.
    The held rim is released `drop` above where it will rest (target_rim_h + n_held * nest_step).
    Returns {"release_z", "expected_rim_h"}. Check in the side image: one stack, rims concentric, nothing tilted."""
    rest_rim = target_rim_h + n_held * nest_step
    rz = rest_rim + drop - depth
    g = [target_xy[0] + offset[0], target_xy[1] + offset[1]]
    travel(robot, g, max(SAFE_Z, rest_rim + 0.15))
    descend(robot, rz + 0.05)
    descend(robot, rz)
    robot.open_gripper()
    lift(robot, SAFE_Z)
    return {"release_z": rz, "expected_rim_h": rest_rim, "steps": robot.state()["steps_used"]}
