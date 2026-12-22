"""Skills for the cups-over-blocks task: measure from above, move an upside-down cup (cover / uncover)."""
import math
from library.skills.motion import move, other
from library.skills.perceive import locate, locate_disk


def measure_above(robot, arm, guess_xyz, color, z_obj, hover=0.18, back=0.06, iters=2, radius=160,
                  min_px=12, yaw=math.pi / 2, r_top=None, tilt=None):
    """Bring `arm`'s gripper `hover` m above and `back` m behind (towards the arm, -x) the object and
    re-measure it in that arm's wrist camera (exact pose) with pixel_to_plane at height z_obj.

    The wrist camera looks ahead of the fingers, so standing a little behind keeps the object in view.
    r_top: give the cup's top radius when measuring a cup top (uses locate_disk, which removes the bias
    from the visible side wall); leave None for blocks.
    Repeats `iters` times, re-centring on the new estimate.
    Returns {"ok", "xyz" (best estimate, or the guess if never seen), "history": [...], "steps"}.
    Fails (ok False) when the colour blob is not in view: then look at the wrist frame, find the object by eye
    and call again with a better guess, or fall back to the topdown estimate.
    """
    s0 = robot.state()["steps_used"]
    cam = "wrist_" + arm
    est = [float(c) for c in guess_xyz]
    hist = []
    ok = False
    for _ in range(iters):
        tgt = [est[0] - back, est[1], z_obj + hover]
        mv = move(robot, arm, tgt, yaw=yaw, tilt=tilt)
        robot.wait(3)
        if r_top:
            r = locate_disk(robot, cam, color, z_obj, r_top, guess_xyz=est, radius=radius, min_px=max(min_px, 40))
        else:
            r = locate(robot, cam, color, z_obj, guess_xyz=est, radius=radius, min_px=min_px)
        hist.append({"target": tgt, "reached": mv.get("reached"), "seen": r["ok"], "uv": r["uv"],
                     "xyz": r["xyz"], "n": r["n"]})
        if not r["ok"]:
            break
        ok = True
        est = r["xyz"]
    return {"ok": ok, "xyz": est, "history": hist, "steps": robot.state()["steps_used"] - s0}


def move_cup(robot, arm, cup_xy, dest_xy, cup_h=0.09, grip_below_top=0.03, lift=0.07, approach=0.05,
             yaw=math.pi / 2, min_hold=0.03, retreat=0.10, tilt=None):
    """Pick the upside-down cup whose centre is at cup_xy (top at height cup_h) by its upper part, lift it
    straight up by `lift`, carry it level to dest_xy, set it down there, release and rise `retreat` m.
    The gripper points down (leaning only by `tilt`), so the cup stays upside down.

    Use it to cover a block (dest_xy = block centre) or to uncover one (cup_xy = block centre, dest_xy = a free
    spot on the table).
    tilt: gripper lean (rad, None = controller default 0.26). Use ~0.45 for spots near the arm's reach limit
    (e.g. x > 0.47 at 0.3 m sideways from the base): the cup is then carried leaning by that angle (still
    upside down) and set down rim-first.
    Returns {"ok", "held_opening" (m between fingers while holding; ~cup diameter if held, ~0 if missed),
    "held", "placed_eef", "steps", "moves": [...]}.
    Fails: fingers miss the cup (held False, opening ~0) -> the cup was not moved, re-measure and retry;
    fingers land on the cup top (blocked on descent) -> position off by > 1-2 cm; cup slips while carrying
    (seen in the cameras: cup not where expected).
    Descent that stops > 1.5 cm above the grip height -> returns reason "landed_on_top" without closing.
    If the grasp missed, this skill does NOT carry on: it opens, rises and returns held False.
    """
    s0 = robot.state()["steps_used"]
    moves = []
    zg = cup_h - grip_below_top
    robot.open_gripper(arm=arm)
    moves.append(("above", move(robot, arm, [cup_xy[0], cup_xy[1], cup_h + approach], yaw=yaw, tilt=tilt)))
    moves.append(("down", move(robot, arm, [cup_xy[0], cup_xy[1], zg], yaw=yaw, tilt=tilt, extra=10)))
    dn = moves[-1][1]
    zdn = dn["eef_pos"][2]
    if zdn > zg + 0.015:
        # fingers stopped on the cup's top or rim: the xy estimate is off by more than ~1 cm
        robot.open_gripper(arm=arm)
        move(robot, arm, [cup_xy[0], cup_xy[1], cup_h + approach], tilt=tilt)
        return {"ok": False, "held": False, "reason": "landed_on_top", "down_z": zdn,
                "steps": robot.state()["steps_used"] - s0,
                "moves": [(k, m.get("reached"), m.get("eef_pos")) for k, m in moves]}
    robot.close_gripper(arm=arm, steps=15)
    op = robot.state()[arm]["gripper_opening"]
    held = op > min_hold
    if not held:
        robot.open_gripper(arm=arm)
        move(robot, arm, [cup_xy[0], cup_xy[1], cup_h + approach], tilt=tilt)
        return {"ok": False, "held": False, "reason": "missed", "held_opening": op, "steps": robot.state()["steps_used"] - s0,
                "moves": [(k, m.get("reached"), m.get("eef_pos")) for k, m in moves]}
    moves.append(("lift", move(robot, arm, [cup_xy[0], cup_xy[1], zg + lift], tilt=tilt)))
    moves.append(("carry", move(robot, arm, [dest_xy[0], dest_xy[1], zg + lift], tilt=tilt)))
    op2 = robot.state()[arm]["gripper_opening"]
    moves.append(("lower", move(robot, arm, [dest_xy[0], dest_xy[1], zg + 0.004], tilt=tilt, extra=10)))
    robot.open_gripper(arm=arm)
    placed = robot.state()[arm]["eef_pos"]
    moves.append(("retreat", move(robot, arm, [dest_xy[0], dest_xy[1], cup_h + retreat], tilt=tilt)))
    robot.wait(5)
    return {"ok": op2 > min_hold, "held": True, "held_opening": op, "opening_after_carry": op2,
            "placed_eef": placed, "steps": robot.state()["steps_used"] - s0,
            "moves": [(k, m.get("reached"), [round(c, 3) for c in m.get("eef_pos")]) for k, m in moves]}
