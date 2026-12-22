"""Pick and place with the gripper pointing down. Each call ends with the robot at rest."""
import math
import numpy as np


def travel(robot, xyz, yaw=None, safe_z=0.28, segment_m=0.05):
    """Go to xyz the safe way: straight up to safe_z (if lower), across at safe_z in short straight pieces (a single
    joint-space move can bow 10+ cm DOWN on the way: it once dragged a basket), then straight down. Returns move_to's
    result for the last leg plus 'steps'."""
    s0 = robot.state()["steps_used"]
    cur = robot.state()["eef_pos"]
    hz = max(safe_z, float(xyz[2]))
    if cur[2] < hz - 0.005:
        robot.move_to([cur[0], cur[1], hz], max_steps=200)
    if math.hypot(cur[0] - xyz[0], cur[1] - xyz[1]) > 0.005:
        robot.move_to([float(xyz[0]), float(xyz[1]), hz], yaw=yaw, segment_m=segment_m, max_steps=400)
    elif yaw is not None:
        robot.move_to([float(xyz[0]), float(xyz[1]), hz], yaw=yaw)
    r = robot.move_to([float(c) for c in xyz], yaw=yaw, max_steps=200)
    r["steps"] = robot.state()["steps_used"] - s0
    return r


def pick(robot, xyz, yaw, grasp_z, hover_z=0.28, lift_z=0.30, pre_dz=0.07, alt_yaws=(0.0,), blocked_m=0.015,
         min_opening=0.015, max_opening=None):
    """Grasp an object at xy = xyz[:2] from above, fingers closing along `yaw`, pads at height grasp_z.

    Opens, moves to (x, y, hover_z), descends vertically to grasp_z + pre_dz then to grasp_z, closes, lifts straight
    up to lift_z. Returns {'holding' (fingers stopped apart), 'opening_m', 'reached_z', 'descend_error_m',
    'eef_pos', 'steps'}.
    If the final descent stops more than blocked_m above grasp_z (fingers resting on a neighbour), it rises to
    grasp_z + pre_dz and tries the next yaw offset in alt_yaws (e.g. (0, pi/2, pi/4, -pi/4) for a round object); if all
    are blocked it closes at the last one anyway and reports 'blocked': True (a grasp on the top of an object slips).
    If max_opening is given and the fingers stop wider than it (two toys, or a bigger neighbour), it also opens again
    before lifting and reports 'wide_grasp': True, holding False.
    If the fingers close to less than min_opening (thinner than any toy: a basket wall/rim or nothing), it opens
    again BEFORE lifting and reports 'thin_grasp': True, holding False (lifting a rim drags the basket: unrecoverable).
    'slipped_on_lift': True = it was held at the close but the fingers are shut after the lift (lost it: grasped too
    high on a round toy, or on top of a pile) -> look where it fell, re-locate, retry ~1 cm lower.
    Fails if: holding False (missed: xy or yaw off, object rolled) -> re-locate and retry; the descent stopped early
    (descend_error_m > 0.01: touching something, maybe pressing the basket: do NOT push lower); object slips during
    lift (check the side image: object still between the fingers?).
    """
    s0 = robot.state()["steps_used"]
    x, y = float(xyz[0]), float(xyz[1])
    robot.open_gripper()
    travel(robot, [x, y, hover_z], yaw=yaw, safe_z=hover_z)
    tried = []
    for k, dy in enumerate(alt_yaws):
        yk = (yaw + dy + math.pi / 2) % math.pi - math.pi / 2
        robot.move_to([x, y, grasp_z + pre_dz], yaw=yk)
        r = robot.move_to([x, y, grasp_z], yaw=yk, max_steps=120)
        blocked = r["eef_pos"][2] > grasp_z + blocked_m
        tried.append([round(yk, 3), round(float(r["eef_pos"][2]), 4)])
        if not blocked or k == len(alt_yaws) - 1:
            break
        robot.move_to([x, y, grasp_z + pre_dz], max_steps=120)
    g = robot.close_gripper()
    st = robot.state()
    thin = st["gripper_opening_m"] < min_opening
    wide = max_opening is not None and st["gripper_opening_m"] > max_opening
    if thin or wide:
        robot.open_gripper()
    robot.move_to([x, y, grasp_z + pre_dz], max_steps=120)
    robot.move_to([x, y, lift_z])
    st2 = robot.state()
    lost = st2["gripper_opening_m"] < 0.004          # fingers closed fully during the lift: it slipped out
    return {"holding": (not thin) and (not wide) and (not lost) and bool(g.get("holding_something", True)),
            "slipped_on_lift": bool(lost and not thin and not wide),
            "thin_grasp": bool(thin), "wide_grasp": bool(wide),
            "opening_m": round(float(st2["gripper_opening_m"]), 4),
            "opening_at_close_m": round(float(st["gripper_opening_m"]), 4),
            "reached_z": round(float(r["eef_pos"][2]), 4), "blocked": bool(blocked), "yaws_tried": tried, "descend_error_m": round(float(r["error_m"]), 4),
            "eef_pos": [round(float(c), 4) for c in st2["eef_pos"]], "steps": st2["steps_used"] - s0}


def place(robot, xyz, release_z, hover_z=0.30, yaw=None, retreat_z=0.30):
    """Carry the held object to above xyz at hover_z (short segments, so the path does not bow into a rim), descend to
    release_z, open, rise to retreat_z. Returns {'opening_before_release_m' (≈0: the object was lost on the way),
    'eef_pos', 'steps'}.
    Fails if: the object fell during transport (opening_before_release_m < 0.004); release too high (object bounces
    out: keep release_z within ~5-8 cm of the rim).
    """
    s0 = robot.state()["steps_used"]
    x, y = float(xyz[0]), float(xyz[1])
    travel(robot, [x, y, hover_z], yaw=yaw, safe_z=hover_z)
    robot.move_to([x, y, release_z], max_steps=150)
    op = robot.state()["gripper_opening_m"]
    robot.open_gripper()
    robot.wait(5)
    robot.move_to([x, y, retreat_z])
    st = robot.state()
    return {"opening_before_release_m": round(float(op), 4),
            "eef_pos": [round(float(c), 4) for c in st["eef_pos"]], "steps": st["steps_used"] - s0}


def park(robot, z=0.35):
    """Lift the gripper to height z, then go home (gripper open, start posture). Returns robot.state() subset."""
    cur = robot.state()["eef_pos"]
    if cur[2] < z:
        robot.move_to([cur[0], cur[1], z])
    travel(robot, [0.40, 0.0, z], safe_z=z)
    robot.go_home()
    st = robot.state()
    return {"eef_pos": [round(float(c), 4) for c in st["eef_pos"]], "gripper": st["gripper"],
            "steps_used": st["steps_used"], "steps_left": st["steps_left"]}
