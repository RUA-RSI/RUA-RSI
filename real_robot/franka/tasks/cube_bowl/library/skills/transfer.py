"""One cube -> its bowl, with the check, as one phase."""
import math
from library.skills.grasp import pick
from library.skills.place import place_in_bowl
from library.skills.locate import locate_scene, BOWL_NAME, BOWL_OF


def transfer_cube(robot, cube, bowls, cube_size=0.025, bowl_height=0.07, release_z=0.11, hover_z=0.20,
                  grip_z=None, refine=True, wrist_ref_uv=None, measure_ref=False, slot_offset=(0.0, 0.0), verbose=True):
    """Pick `cube` (an entry of locate_scene()["cubes"]) and put it into the bowl of its colour.

    bowls: locate_scene()["bowls"]. The target bowl is BOWL_NAME[cube colour] (red -> orange_red_bowl,
    yellow -> orange_yellow_bowl, dark_green -> teal_bowl). If the grasp fails the cube is NOT carried
    anywhere (the gripper opens where it is, at hover height, over the cube's own spot).
    Afterwards the side camera is read again (locate_scene) to check.
    slot_offset: (dx, dy) from the bowl centre for the release, so that two cubes do not stack (use (0, +0.02)
    for the first cube of a bowl and (0, -0.02) for the second).
    wrist_ref_uv / measure_ref: see grasp.pick (measure on the first transfer, pass the result to the others).
    Returns {"picked", "wrist_ref_uv", "placed", "bowl", "pick", "scene" (fresh locate_scene), "in_target" (number of cubes of
    this colour now inside the target bowl), "steps"}.
    """
    s0 = robot.state()["steps_used"]
    bname = BOWL_NAME[cube["colour"]]
    if bname not in bowls:
        raise RuntimeError("target bowl %s unknown" % bname)
    p = pick(robot, cube["xyz"], cube["colour"], cube_size=cube_size, yaw=cube.get("yaw", 0.0),
             hover_z=hover_z, grip_z=grip_z, refine=refine, wrist_ref_uv=wrist_ref_uv,
             measure_ref=measure_ref, verbose=verbose)
    placed = False
    pl = None
    if p["holding"]:
        pl = place_in_bowl(robot, bowls[bname]["xyz"], release_z=release_z, travel_z=hover_z,
                           bowl_classes=BOWL_OF[cube["colour"]], slot_offset=slot_offset, bowl_height=bowl_height,
                           verbose=verbose)
        placed = True
    else:
        robot.open_gripper()
    # park the hand away from the bowls' image area before looking (the hand hides parts of the scene)
    e = robot.state()["eef_pos"]
    robot.move_to([0.40, 0.0, 0.30])
    scene = locate_scene(robot, cube_size=cube_size, bowl_height=bowl_height, verbose=verbose)
    n_in = sum(1 for c in scene["cubes"] if c["colour"] == cube["colour"] and c["in_bowl"] == bname)
    out = {"picked": p["holding"], "wrist_ref_uv": p.get("wrist_ref_uv"), "grasp_xyz": p["xyz"], "cube_pixel": cube["pixel"], "placed": placed, "place": pl, "bowl": bname, "pick": p, "scene": scene,
           "in_target": n_in, "steps": robot.state()["steps_used"] - s0}
    if verbose:
        print("transfer %s -> %s: picked=%s, %d %s cube(s) now seen in %s, steps=%d" % (
            cube["colour"], bname, p["holding"], n_in, cube["colour"], bname, out["steps"]))
    return out
