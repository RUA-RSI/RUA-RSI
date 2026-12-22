"""Dry run of harness.md on the t0 layout (pixels read by eye from the side image, as the stage-2 agent does)."""
import math
from library.skills.calibrate import camera_check
from library.skills.locate import scan_side, cup_from_side, bowl_from_side
from library.skills.stack import move_cup, move_bowl, measure_xy
from library.skills.common import finish

# the station's measured side pose (frames/side_t0_calib.json); only used if observe() has no pose yet
SIDE_POS = [0.82787, -0.00786, 0.64012]
SIDE_ROT = [[0.018428, -0.945408, 0.325369], [0.999826, 0.018407, -0.003143], [-0.003017, 0.32537, 0.945582]]


def run(robot):
    # Phase 0: camera check
    if robot.observe()["cameras"]["side"]["calib"].get("pos") is None:
        robot.set_camera_pose("side", SIDE_POS, SIDE_ROT)
    r = camera_check(robot)
    print("PHASE0", {k: r.get(k) for k in ("n_found", "mean_err_px", "mean_offset_px", "refit", "fit", "residual_px_after")})
    # Phase 1: measurement (arm home, out of view)
    robot.go_home()
    for o in scan_side(robot)["objects"]:
        print("BLOB", o["colour"], o["bbox"])
    # units read from the side image: bowls by rim left/right extreme pixels, cups by top/bottom pixels
    bA = bowl_from_side(robot, (112, 140), (292, 140), 0.079)     # teal-in-orange, 2 bowls
    bC = bowl_from_side(robot, (420, 250), (604, 250), 0.079)     # orange-in-teal, 2 bowls
    bY = bowl_from_side(robot, (600, 105), (766, 105), 0.065)     # yellow, 1
    cS = cup_from_side(robot, (420, 22), (416, 152))              # white-over-teal, 2 cups
    cO = cup_from_side(robot, (884, 56), (854, 176))
    cY = cup_from_side(robot, (292, 290), (323, 398))
    cW = cup_from_side(robot, (775, 300), (745, 410))             # white: pixels by eye
    for n, u in (("bA", bA), ("bC", bC), ("bY", bY), ("cS", cS), ("cO", cO), ("cY", cY), ("cW", cW)):
        print("UNIT", n, u)
    print("STEPS after measurement", robot.state()["steps_used"])
    # Phase 2: wrist-measure the targets (bowl target: most bowls; cup target: tallest COLOURED unit)
    tb = measure_xy(robot, bC["xy"], 0.079); print("TARGET bowl", tb)
    tc = measure_xy(robot, cO["xy"], 0.05); print("TARGET cup", tc)
    rim = 0.079
    for n, u, rh, k in (("bA", bA, 0.079, 2), ("bY", bY, 0.065, 1)):
        m = move_bowl(robot, u["xy"], rh, tb["xy"], rim, n_held=k, direction=(0, -1))
        print("MOVE", n, m["placed"], m["pick"], m["steps"]); rim = m.get("new_dst_rim_h", rim)
    top = 0.10
    # white-over-teal stack: the white cup is taken from the side estimate (by eye on the robot), then the teal one
    for n, xy, h, ref in (("cY", cY["xy"], 0.10, True), ("cS-white", cS["xy"], 0.135, False),
                          ("cS-teal", cS["xy"], 0.10, True)):
        m = move_cup(robot, xy, h, tc["xy"], top, refine=ref)
        print("MOVE", n, m["placed"], m["pick"], m["src_xy_used"], m["steps"])
        top = m.get("new_dst_top_h", top)
    m = move_cup(robot, cW["xy"], 0.10, tc["xy"], top, refine=False)
    print("MOVE cW", m["placed"], m["pick"], m["steps"])
    st = finish(robot)
    print("FINISH", st["gripper_opening_m"], st["steps_used"])
