"""Dry run of harness.md: the phase scripts in order. Colour judgements, which the stage-2 agent makes by eye, are
made here by same_colour() on read_block()'s median colours."""
from library.skills.calibrate import camera_check
from library.skills.cups import locate_cup_wrist, lift_cup, park, cover, recover_parked, same_colour
from library.skills.strategy import after_lift

SIDE_POS = [0.82787, -0.00786, 0.64012]
SIDE_ROT = [[0.018428, -0.945408, 0.325369], [0.999826, 0.018407, -0.003143], [-0.003017, 0.32537, 0.945582]]
PRIOR = [(0.465, -0.274), (0.472, -0.098), (0.477, 0.050), (0.484, 0.208), (0.492, 0.385)]
H = 0.10


def run(robot):
    # Phase A: camera check
    if robot.observe()["cameras"]["side"]["calib"].get("pos") is None:
        robot.set_camera_pose("side", SIDE_POS, SIDE_ROT)
    r = camera_check(robot)
    print("A", {k: r.get(k) for k in ("n_found", "mean_err_px", "mean_offset_uv", "fit", "applied", "err_after_px")})
    # Phase B: wrist look (advisory)
    cups = [list(p) for p in PRIOR]
    for xy in PRIOR:
        b = locate_cup_wrist(robot, xy, height=H)
        print("B", b["prior_xy"], b["dxy"], b["accepted"], b.get("area_frac"))
    # Phases C/D
    colours, rgbs, open_cup, lifts = [None] * 5, [], None, 0
    order = [0, 1, 2, 3, 4]
    for i in order:
        r = lift_cup(robot, cups[i], height=H)
        lifts += 1
        blk = r.get("block") or {}
        print("C", i, r["holding"], blk.get("rgb"), blk.get("n_px"), r["steps_used"])
        if not r["holding"] or blk.get("rgb") is None:
            print("lift failed / no colour; stop"); break
        lab = None
        for k, c in rgbs:
            same, d = same_colour(blk["rgb"], c)
            print("   vs", k, d)
            if same:
                lab = k; break
        if lab is None:
            lab = len(rgbs); rgbs.append((lab, blk["rgb"]))
        colours[i] = lab
        act, k = after_lift(colours, open_cup, i)
        print("D", act, k, colours)
        gz = r["grasp_z"]
        if act == "park_first":
            park(robot, cups[i], gz); open_cup = i
        elif act == "park_done":
            park(robot, cups[i], gz); break
        elif act == "cover":
            cover(robot, cups[i], gz)
        elif act == "switch":
            park(robot, cups[i], gz)
            o = open_cup
            recover_parked(robot, [cups[o][0] - 0.13, cups[o][1]], cups[o], height=H)
            r2 = lift_cup(robot, cups[k], height=H); lifts += 1
            print("C", k, r2["holding"], (r2.get("block") or {}).get("rgb"))
            park(robot, cups[k], r2["grasp_z"])
            break
    robot.go_home()
    s = robot.state()
    print("F lifts", lifts, "steps", s["steps_used"], "open", s["gripper_opening_m"], s["eef_pos"])
    return {"lifts": lifts, "colours": colours}
