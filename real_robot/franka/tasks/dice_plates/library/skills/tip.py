"""Turn the die by tipping it over: push the closed gripper horizontally against one side face near its top.
The pushed face becomes the new top face; the die ends one die-size further along the push direction."""
import math
import numpy as np


def tip_plan(die_xy, die_yaw, die_size, stacks, table_x=(0.30, 0.80), table_y=(-0.45, 0.45), margin=0.03, pusher=False):
    """For the 4 push directions along the die's face normals, say whether the push is safe:
    the landing square (one die size ahead) must be clear of every stack (xy, radius_m) by `margin` and inside the
    table limits (and, with pusher=True, for tip_die side pushes, also the pusher start behind the die; roll_die
    does not need room behind the die). Returns a list of
    {"dir_rad", "dir_xy", "ok", "ok2" (a 2nd roll the same way also lands clear), "landing_xy", "why"}; the pushed face is the one facing -dir_xy (away from the push)."""
    out = []
    for k in range(4):
        a = die_yaw + k * math.pi / 2
        a = (a + math.pi) % (2 * math.pi) - math.pi
        d = np.array([math.cos(a), math.sin(a)])
        c = np.array(die_xy, float)
        land = c + d * die_size
        start = c - d * (die_size / 2 + 0.045)
        why = []
        checks = [("landing", land, die_size * 0.75)] + ([("pusher", start, 0.03)] if pusher else [])
        for name, p, r in checks:
            if not (table_x[0] < p[0] < table_x[1] and table_y[0] < p[1] < table_y[1]):
                why.append(name + " off the work area")
            for s in stacks:
                if np.linalg.norm(p - np.array(s["xy"])) < s["radius_m"] + r + margin:
                    why.append(name + " hits stack at %s" % (s["xy"],))
        land2 = c + d * 2 * die_size
        ok2 = table_x[0] < land2[0] < table_x[1] and table_y[0] < land2[1] < table_y[1] and all(
            np.linalg.norm(land2 - np.array(s["xy"])) >= s["radius_m"] + die_size * 0.75 + margin for s in stacks)
        out.append({"dir_rad": round(a, 3), "dir_xy": [round(float(d[0]), 3), round(float(d[1]), 3)],
                    "ok": not why, "ok2": bool(ok2 and not why), "landing_xy": [round(float(land[0]), 3), round(float(land[1]), 3)], "why": why})
    return out


def tip_die(robot, die_xy, die_size, dir_rad, push_height_frac=0.95, back_off=0.045, overshoot=0.012, safe_z=None):
    """Tip the die over once in direction dir_rad (radians in the table plane; use a face normal, e.g. from tip_plan).
    Sequence: close gripper at a safe height, go above the start point (die_size/2 + back_off behind the pushed
    face), descend to push_height_frac * die_size, push in short segments to overshoot past the die centre,
    lift straight up, return to a safe height. About 200-300 steps.
    Returns {"pushed_to", "lift", "expected_xy"}. Check afterwards with refine_die_wrist at expected_xy:
    top_pips must have changed to the face that was pushed. Fails: the die slides instead of tipping
    (same top face, die moved ~5 cm) -> push again from the measured xy with push_height_frac 0.97 (fingertips at the very top edge; in the world only pushes at >= 0.95 tipped, lower pushes slid); the die stops balanced on an edge
    -> push it a further 2 cm; fingers land on the die top (bad die xy) -> re-measure."""
    d = np.array([math.cos(dir_rad), math.sin(dir_rad)])
    c = np.array(die_xy, float)
    safe_z = safe_z or die_size + 0.10
    start = c - d * (die_size / 2 + back_off)
    end = c + d * (0.1 * die_size + overshoot)
    zp = push_height_frac * die_size
    yaw = ((dir_rad + math.pi / 2 + math.pi / 2) % math.pi) - math.pi / 2
    st = robot.state()
    if st["eef_pos"][2] < safe_z:
        robot.move_to([st["eef_pos"][0], st["eef_pos"][1], safe_z])
    robot.close_gripper()
    robot.move_to([start[0], start[1], safe_z], yaw=yaw)
    robot.move_to([start[0], start[1], zp], yaw=yaw)
    r = robot.move_to([end[0], end[1], zp], yaw=yaw, segment_m=0.02)
    lift = robot.move_to([end[0], end[1], safe_z + 0.05], yaw=yaw)
    robot.open_gripper()
    exp = c + d * die_size
    return {"pushed_to": r.get("eef_pos"), "push_reached": r.get("reached"), "lift": lift.get("reached"),
            "expected_xy": [round(float(exp[0]), 4), round(float(exp[1]), 4)]}


def finish(robot):
    """Open the gripper and return to the start (home) posture. Returns robot.state() essentials."""
    robot.open_gripper()
    robot.go_home()
    s = robot.state()
    return {"eef_pos": s["eef_pos"], "gripper_opening_m": s["gripper_opening_m"], "steps_used": s["steps_used"]}


def roll_die(robot, die_xy, die_size, dir_rad, press=0.006, from_edge=0.015, theta_end_deg=60.0, n_way=8, safe_z=None):
    """Roll the die 90 deg toward dir_rad (a face normal) by pressing the closed fingertips down on its TOP face,
    `from_edge` behind the leading top edge, and dragging along an arc around the leading bottom edge (the pivot).
    Pressing down keeps the die from sliding; the fingertip friction rotates it. After theta_end_deg it is past
    balance; lifting straight up lets it fall onto the leading face.
    Face change, rolling toward +dir: top -> +dir side, +dir face -> bottom, bottom -> -dir side, -dir face -> TOP.
    So the face that looks toward -dir (the trailing face) becomes the new top.
    The die centre moves about 4-8 cm along dir (4 cm in the world). About 300-350 steps.
    This is the PREFERRED way to turn the die (tip_die side pushes only slid the die in the world).
    Returns {"reached", "expected_xy", "path_end"}. Check with refine_die_wrist at expected_xy.
    Fails: fingertips slip over the top (top unchanged, die barely moved) -> retry with press=0.010;
    die slid (top unchanged, moved several cm) -> retry with from_edge=0.01; die balanced on an edge -> push lightly."""
    d = np.array([math.cos(dir_rad), math.sin(dir_rad)])
    c = np.array(die_xy, float)
    s = die_size
    safe_z = safe_z or s + 0.08
    piv = c + d * (s / 2)
    yaw = ((dir_rad + math.pi) % math.pi) - math.pi / 2
    st = robot.state()
    if st["eef_pos"][2] < safe_z:
        robot.move_to([st["eef_pos"][0], st["eef_pos"][1], safe_z])
    robot.close_gripper()
    r0, h = from_edge, s - press
    p0 = piv - d * r0
    robot.move_to([p0[0], p0[1], safe_z], yaw=yaw)
    robot.move_to([p0[0], p0[1], s + 0.012], yaw=yaw)
    robot.move_to([p0[0], p0[1], h], yaw=yaw)
    ok = True
    last = None
    for k in range(1, n_way + 1):
        th = math.radians(theta_end_deg) * k / n_way
        x = -r0 * math.cos(th) + h * math.sin(th)
        z = r0 * math.sin(th) + h * math.cos(th)
        p = piv + d * x
        r = robot.move_to([p[0], p[1], z], yaw=yaw)
        ok = ok and bool(r.get("reached"))
        last = r.get("eef_pos")
    e = robot.state()["eef_pos"]
    robot.move_to([e[0], e[1], s + 0.04], yaw=yaw)
    robot.move_to([e[0], e[1], safe_z + 0.04], yaw=yaw)
    robot.open_gripper()
    exp = c + d * s
    return {"reached": ok, "path_end": last, "expected_xy": [round(float(exp[0]), 4), round(float(exp[1]), 4)]}
