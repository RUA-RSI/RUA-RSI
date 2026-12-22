"""Dry run of harness.md: the phase scripts in order (camera check first)."""
import math
from library.skills.calib import camera_check
from library.skills.locate import locate_holder, refine_slots_wrist, locate_loose_pens, slot_occupancy, refine_pen_wrist
from library.skills.pen import pick_pen, place_pen_in_slot
from library.skills.motion import home

SIDE_MEASURED = {"pos": [0.82787, -0.00786, 0.64012],
                 "rot": [[0.018428, -0.945408, 0.325369], [0.999826, 0.018407, -0.003143], [-0.003017, 0.32537, 0.945582]]}
HOLDER_BOX = (0.385, 0.600, -0.052, 0.086, 0.03)
SLOT_X = [0.461, 0.4844, 0.5078, 0.5312, 0.5546, 0.578]
SLOT_Y = 0.017


def run(robot):
    # Phase A
    r = camera_check(robot, measured_pose=SIDE_MEASURED)
    print("A", {k: r[k] for k in ("mean_err_px", "mean_offset_px", "n_found", "applied")}, r["refit"] and r["refit"]["rms_px"])
    for row in r["per_point"]:
        print("  ", row)
    # Phase B1
    h = locate_holder(robot, HOLDER_BOX); print("B1 holder", h)
    dx, dy = (h["dx"], h["dy"]) if h["dx"] is not None and abs(h["dx"]) < 0.04 and abs(h["dy"]) < 0.04 else (0.0, 0.0)
    slot_x = [x + dx for x in SLOT_X]; slot_y = SLOT_Y + dy
    box = (HOLDER_BOX[0] + dx, HOLDER_BOX[1] + dx, HOLDER_BOX[2] + dy, HOLDER_BOX[3] + dy, HOLDER_BOX[4])
    w = refine_slots_wrist(robot, slot_x, slot_y); print("B1 wrist", w)
    if w["consistent"]:
        slot_x = w["slot_x"]
    home(robot); print("slots", slot_x, slot_y, "steps", robot.state()["steps_used"])
    # Phase B2
    L = locate_loose_pens(robot, box); S = slot_occupancy(robot, slot_x, slot_y)
    for p in L["pens"]:
        print("B2 pen", p["xy"], round(p["axis"], 2), round(p["length"], 3), p["uv"])
    print("B2", S, "wrist empty:", w["empty"])
    empty = list(S["empty"])
    # Phase C: one pen per round; re-survey (0 steps) before each round
    fails = 0
    for rnd in range(10):
        L = locate_loose_pens(robot, box); S = slot_occupancy(robot, slot_x, slot_y)
        print("C0 round", rnd, "pens", [p["xy"] for p in L["pens"]], "slots", S)
        if not L["pens"] or not S["empty"] or fails >= 3 or robot.state()["steps_left"] < 1500:
            break
        p = L["pens"][0]
        wp = refine_pen_wrist(robot, p["xy"], p["axis"], holder_box=box); print("C1 wrist", wp)
        if not wp["found"]:
            wp = refine_pen_wrist(robot, p["xy"], p["axis"], holder_box=box, height=0.30); print("C1 wrist retry", wp)
        if not wp["found"]:
            print("C1 skip: no pen confirmed at", p["xy"]); fails += 1; home(robot); continue
        g = pick_pen(robot, wp["xy"], wp["grasp_yaw"]); print("C1 grasp", g)
        if not g["holding"]:
            home(robot); print("C1 miss"); fails += 1; continue
        i = S["empty"][0]
        r = place_pen_in_slot(robot, (slot_x[i], slot_y)); print("C2 place", i, r)
        home(robot); print("C2 steps", robot.state()["steps_used"])
    # Phase D
    st = home(robot)
    print("D", st["gripper_opening_m"], slot_occupancy(robot, slot_x, slot_y), locate_loose_pens(robot, box)["n"], st["steps_used"])
