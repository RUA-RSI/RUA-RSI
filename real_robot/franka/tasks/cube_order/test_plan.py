"""Dry run of harness.md: the phase scripts in order (calibration first)."""
from library.skills.calibrate import calibrate_side, grid_points
from library.skills.locate import locate_cells, cubes_in_cells
from library.skills.plan import plan_moves
from library.skills.grasp import move_cube

CUBE = 0.025
TARGET = ["red", "yellow", "green", "blue", "purple"]
GUESS_POS = [0.7687, 0.0224, 0.6384]
GUESS_ROT = [[0.010307, -0.947186, 0.320519], [0.999929, 0.00782, -0.009045], [0.006061, 0.32059, 0.947199]]


def run(robot):
    # phase 0: look
    st = robot.state()
    q0 = list(st["joints"])
    print("P0", st["eef_pos"], st["steps_left"])
    # phase 1: calibrate
    pts = grid_points((0.46, 0.66), (-0.30, 0.30), [0.07, 0.14], nx=3, ny=3)
    cal = calibrate_side(robot, GUESS_POS, GUESS_ROT, pts)
    robot.go_home()
    print("P1", {k: cal.get(k) for k in ("ok", "rms_px", "max_px", "missing", "dropped", "pos")}, robot.state()["steps_used"])
    if not cal["ok"]:
        pts = grid_points((0.48, 0.64), (-0.25, 0.25), [0.07, 0.12], 3, 3)
        cal = calibrate_side(robot, cal.get("pos") or GUESS_POS, cal.get("rot") or GUESS_ROT, pts)
        robot.go_home()
        print("P1 retry", cal.get("ok"), cal.get("rms_px"))
    # phase 2: measure + plan
    cells = locate_cells(robot, n_cells=6)
    print("P2 cells", cells["ok"], [(c["xy"], c["size_xy"]) for c in cells["cells"]])
    sc = cubes_in_cells(robot, cells["cells"], CUBE)
    print("P2 occ", sc["occupancy"], sc["outside"])
    plan = plan_moves(sc["occupancy"], TARGET)
    print("P2 plan", plan)
    if not (cells["ok"] and plan["ok"]):
        return
    CELLS = [c["xy"] for c in cells["cells"]]
    # phases 3..: one move each
    for colour, src, dst in plan["moves"]:
        sc = cubes_in_cells(robot, cells["cells"], CUBE)
        c = sc["cubes"].get(colour)
        if c is None or c["cell"] != src or sc["occupancy"][dst] is not None:
            print("STOP: state differs", sc["occupancy"])
            return
        r = move_cube(robot, colour, c["xyz"], CELLS[dst], CUBE, side_yaw=c["yaw_side"])
        robot.go_home()
        after = cubes_in_cells(robot, cells["cells"], CUBE)
        print("MOVE", colour, src, dst, {k: r.get(k) for k in ("ok", "attempts", "grasp_xyz", "grasp_yaw", "wrist_disagrees", "used_wrist")},
              r.get("pick"), after["occupancy"], {k: v["edge_m"] for k, v in after["cubes"].items()}, robot.state()["steps_used"])
        if not r["ok"]:
            return
    # final
    robot.open_gripper()
    robot.move_joints(q0)
    sc = cubes_in_cells(robot, cells["cells"], CUBE)
    st = robot.state()
    print("FINAL", sc["occupancy"], [c for c in sc["occupancy"] if c] == TARGET, st["gripper_opening_m"], st["eef_pos"], st["steps_used"])
