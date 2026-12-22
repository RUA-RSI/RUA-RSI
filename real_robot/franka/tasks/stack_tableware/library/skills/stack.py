"""One-phase moves for the tableware task: move one cup (or the top cups of a stack) onto the cup target, move one
bowl unit into the bowl target. Each call ends at rest at SAFE_Z and returns what the check needs."""
import numpy as np
from library.skills.locate import wrist_refine
from library.skills.grasp import pick_cup, place_cup_on, pick_bowl, place_bowl_in
from library.skills.common import SAFE_Z


def move_cup(robot, src_xy, src_top_h, dst_xy, dst_top_h, held_h=0.10, depth=0.03, refine=True,
             obstacles=None, nest_step=0.03):
    """Pick the top cup of the cup unit at src_xy (top at src_top_h) and put it over the cup stack at dst_xy
    (top at dst_top_h). refine: wrist_refine src first (coloured cups only; white cups: pass refine=False and an xy
    you read in the wrist image yourself).
    Returns {"refine", "pick", "place", "placed", "new_dst_top_h" (dst_top_h + nest_step), "steps"}.
    placed False: the pick missed (nothing moved, or the cup was pushed: re-measure it). After placed True still
    look at the side image: the target should be one cup taller and upright."""
    s0 = robot.state()["steps_used"]
    w = None
    xy = list(src_xy)
    if refine:
        # the wrist blob centre of an upside-down cup matches its axis at about half the unit's height (world test:
        # z_ref 0 left 1-2 cm, z_ref = h/2 with two looks < 1 cm)
        for _ in range(2):
            w = wrist_refine(robot, xy, src_top_h / 2)
            if not w["found"]:
                break
            xy = w["xy"]
    p = pick_cup(robot, xy, src_top_h, depth=depth, obstacles=obstacles)
    out = {"refine": w, "pick": p, "place": None, "placed": False, "src_xy_used": xy}
    if p["holding"]:
        out["place"] = place_cup_on(robot, dst_xy, dst_top_h, held_h=held_h, depth=depth)
        out["placed"] = True
        out["new_dst_top_h"] = dst_top_h + nest_step
    out["steps"] = robot.state()["steps_used"] - s0
    return out


def move_bowl(robot, src_xy, src_rim_h, dst_xy, dst_rim_h, n_held=1, rim_d=0.155, direction=(0.0, -1.0),
              depth=0.025, refine=True, nest_step=0.012):
    """Pick the bowl unit at src_xy (rim at src_rim_h; n_held bowls nested in it) by its wall on side `direction`
    and lower it into the bowl stack at dst_xy (rim at dst_rim_h).
    Returns {"refine", "pick", "place", "placed", "new_dst_rim_h", "steps"}. placed False: the wall was missed or
    slipped (bowl still on the table, maybe shifted: re-measure)."""
    s0 = robot.state()["steps_used"]
    w = None
    xy = list(src_xy)
    if refine:
        for _ in range(2):
            w = wrist_refine(robot, xy, src_rim_h)
            if not w["found"]:
                break
            xy = w["xy"]
    p = pick_bowl(robot, xy, src_rim_h, rim_d=rim_d, direction=direction, depth=depth)
    out = {"refine": w, "pick": p, "place": None, "placed": False, "src_xy_used": xy}
    if p["holding"]:
        out["place"] = place_bowl_in(robot, dst_xy, dst_rim_h, p["offset"], depth=depth, n_held=n_held,
                                     nest_step=nest_step)
        out["placed"] = True
        out["new_dst_rim_h"] = dst_rim_h + n_held * nest_step
    out["steps"] = robot.state()["steps_used"] - s0
    return out


def measure_xy(robot, xy, z_ref, looks=2):
    """Wrist-camera xy of a coloured unit (use before choosing it as a target, and before placing on it).
    z_ref: cups ~ half the unit height, bowls the rim height. Returns {"xy", "found", "shifts"}; found False: the
    colour mask saw nothing near xy (white object, or xy > 5 cm off): read the wrist image yourself."""
    xy = list(xy); shifts = []
    for _ in range(looks):
        w = wrist_refine(robot, xy, z_ref)
        if not w["found"]:
            return {"xy": xy, "found": False, "shifts": shifts, "last": w}
        shifts.append(round(w["shift_m"], 4)); xy = w["xy"]
    return {"xy": xy, "found": True, "shifts": shifts}
