"""Dry run of harness.md phases 0-6 in my world. On the real robot the stage-2 agent runs each phase separately and
counts the plates itself; here N_PLATES is given (set per scene)."""
import math
from library.skills.calibrate import camera_check
from library.skills.locate import find_stacks, find_die_side, refine_die_wrist, view_stack
from library.skills.tip import tip_plan, roll_die, finish
from library.skills.dice import choose_roll

N_PLATES = 4
DIE = 0.08
# station-measured side camera pose (frames/side_t0_calib.json); only used if the robot does not report one
SIDE_POS = [0.82787, -0.00786, 0.64012]
SIDE_ROT = [[0.018428, -0.945408, 0.325369], [0.999826, 0.018407, -0.003143], [-0.003017, 0.32537, 0.945582]]


def run(robot):
    # Phase 0: camera check
    if robot.observe()["cameras"]["side"]["calib"].get("pos") is None:
        robot.set_camera_pose("side", SIDE_POS, SIDE_ROT)
    c = camera_check(robot)
    print("P0", {k: c[k] for k in ("mean_before_px", "before_px", "missed", "fit", "applied", "after_px")})
    # Phase 1: find stacks and die
    robot.go_home()
    st = find_stacks(robot)["stacks"]
    die = find_die_side(robot, die_size=DIE)
    print("P1", st, die, robot.state()["steps_used"])
    # Phase 2: look at each stack (the agent counts the plates in the wrist image)
    for s in st:
        print("P2 view", s["xy"], view_stack(robot, s["xy"]).get("ok"))
    robot.go_home()
    print("P2 steps", robot.state()["steps_used"])
    # Phase 3: measure the die
    d = refine_die_wrist(robot, die["xy"], die_size=DIE)
    print("P3", d)
    # Phase 4/5: roll until top == N
    last = None
    for it in range(7):
        if not d.get("found"):
            robot.go_home(); die = find_die_side(robot, die_size=DIE)
            d = refine_die_wrist(robot, die["xy"], die_size=DIE)
        plan = tip_plan(d["xy"], d["yaw"], DIE, st)
        ch = choose_roll(d["top_pips"], N_PLATES, plan, last)
        print("P4", it, d["top_pips"], ch)
        if ch["done"] or ch["dir_rad"] is None:
            break
        for _ in range(ch["repeat"]):
            prev = d["top_pips"]
            robot.go_home()
            t = roll_die(robot, d["xy"], DIE, ch["dir_rad"])
            d = refine_die_wrist(robot, t["expected_xy"], die_size=DIE)
            print("P5", t, d, robot.state()["steps_used"])
            if not d.get("found") or d["top_pips"] == prev:
                break  # the roll failed: re-plan from the measurement
        last = ch["dir_rad"]
    print("P6", finish(robot))
