"""Dry run of harness.md: the phase scripts in order (calibration first)."""
import math
import numpy as np
from library.skills.calibrate import calibrate_side_camera, refit_from_grasps
from library.skills.locate import locate_scene, cubes_to_move
from library.skills.transfer import transfer_cube
from library.skills.place import finish
from library.skills.survey import survey_and_refit

GUESS_POS = [0.737, 0.0, 0.65]
GUESS_ROT = [[0.0, -0.939498, 0.342555], [1.0, 0.0, 0.0], [0.0, 0.342555, 0.939498]]
CUBE = 0.025
SLOTS = [(0.0, 0.022), (0.0, -0.022)]


def run(robot):
    # phase 0
    st = robot.state(); Q0 = st["joints"]
    print("Q0 =", Q0, st["eef_pos"])
    # phase 1
    cal = calibrate_side_camera(robot, GUESS_POS, GUESS_ROT, tip_below_tcp=0.03)
    print("PHASE1", {k: cal.get(k) for k in ("ok", "rms_px", "max_px", "missed", "moved_from_guess_m", "steps")})
    POS, ROT = (cal["pos"], cal["rot"]) if cal["ok"] else (GUESS_POS, GUESS_ROT)
    # phase 2
    robot.move_to([0.40, 0.0, 0.30])
    scene = locate_scene(robot, cube_size=CUBE, bowl_height=0.07)
    print("PHASE2 counts", scene["counts"], "steps", robot.state()["steps_used"])
    # phase 3: survey with the wrist camera, refit the side camera
    sv = survey_and_refit(robot, scene, cube_size=CUBE, bowl_height=0.07)
    print("PHASE3", {k: sv.get(k) for k in ("ok", "rms_px", "max_px", "moved_m", "failed", "steps")})
    if sv["ok"]:
        POS, ROT = sv["pos"], sv["rot"]
    BOWLS = dict(sv["bowls"])
    robot.move_to([0.40, 0.0, 0.30])
    scene = locate_scene(robot, cube_size=CUBE, bowl_height=0.07)
    for k, b in scene["bowls"].items():
        BOWLS.setdefault(k, b)
    # phases 3-8
    REF = None
    PLACED = {"red": 0, "yellow": 0, "dark_green": 0}
    PIX, GR = [], []
    refitted = sv["ok"]
    FAILS = {}
    tries = 0
    while tries < 10 and robot.state()["steps_left"] > 1500:
        scene = locate_scene(robot, cube_size=CUBE, bowl_height=0.07, verbose=False)
        todo = [c for c in cubes_to_move(scene) if FAILS.get((c["colour"], round(c["pixel"][0] / 15), round(c["pixel"][1] / 15)), 0) < 2]
        if not todo:
            break
        c = todo[0]
        tries += 1
        print("TRANSFER", tries, c["colour"], c["pixel"], np.round(c["xyz"], 3).tolist())
        r = transfer_cube(robot, c, BOWLS, cube_size=CUBE, release_z=0.11, hover_z=0.20,
                          wrist_ref_uv=REF, measure_ref=(REF is None),
                          slot_offset=SLOTS[PLACED[c["colour"]] % 2])
        print("RESULT", r["picked"], r["in_target"], r["scene"]["counts"], r["scene"]["warnings"], "steps", robot.state()["steps_used"])
        if not r["picked"]:
            key = (c["colour"], round(c["pixel"][0] / 15), round(c["pixel"][1] / 15))
            FAILS[key] = FAILS.get(key, 0) + 1
        if r["picked"]:
            if REF is None and r["wrist_ref_uv"] is not None:
                REF = r["wrist_ref_uv"]
            PLACED[c["colour"]] += 1
            PIX.append(r["cube_pixel"]); GR.append(r["grasp_xyz"])
        if len(PIX) >= 4 and not refitted:
            ref = refit_from_grasps(robot, PIX, GR, POS, ROT, cube_size=CUBE)
            refitted = True
    # phase 9
    print("PHASE9", finish(robot, start_joints=Q0))
