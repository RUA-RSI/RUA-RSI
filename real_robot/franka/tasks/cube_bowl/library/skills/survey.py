"""Survey: visit every cube and bowl with the wrist camera, then refit the side camera from what it measured."""
import math
import numpy as np
from library.skills.grasp import wrist_find
from library.skills.place import wrist_bowl_centre
from library.skills.locate import BOWL_OF, BOWL_NAME


def _centre_on_cube(robot, colour, xyz, cube_size, hover_z, yaw, verbose):
    """Hover over xyz, re-centre on the cube of `colour` with the wrist (up to 3 looks). Returns (xyz or None, info)."""
    target = [float(xyz[0]), float(xyz[1]), cube_size / 2]
    robot.move_to([target[0], target[1], hover_z], yaw=yaw)
    last = None
    for _ in range(3):
        w = wrist_find(robot, colour, target, cube_size, search_px=220, verbose=verbose)
        if w is None:
            return None, "not seen"
        last = math.hypot(*w["shift_m"])
        if last > 0.15:
            return None, "shift %.3f too large" % last
        target = w["xyz"]
        robot.move_to([target[0], target[1], hover_z], yaw=yaw)
        if last < 0.006:
            return target, "ok"
    return (target, "ok") if last is not None and last < 0.015 else (None, "not converged")


def _centre_on_bowl(robot, classes, xyz, bowl_height, hover_z, yaw, verbose):
    """Hover over xyz, re-centre on the bowl with the wrist (up to 4 looks). Returns (xy or None, info)."""
    x, y = float(xyz[0]), float(xyz[1])
    robot.move_to([x, y, hover_z], yaw=yaw)
    for _ in range(4):
        c = wrist_bowl_centre(robot, classes, bowl_height, verbose=False)
        if c is None:
            return None, "not seen"
        d = math.hypot(c[0] - x, c[1] - y)
        if verbose:
            print("  bowl wrist centre (%.3f,%.3f), change %.3f" % (c[0], c[1], d))
        x, y = c
        if d < 0.008:
            return [x, y], "ok"
        if math.hypot(x - xyz[0], y - xyz[1]) > 0.18:
            return None, "drifted"
        robot.move_to([x, y, hover_z], yaw=yaw)
    return None, "not converged"


def survey_and_refit(robot, scene, cube_size=0.025, bowl_height=0.07, hover_z=0.20, bowl_hover_z=0.26,
                     yaw=math.pi / 2, max_rms_px=6.0, use_bowls=True, set_pose=True, verbose=True):
    """Measure every cube and bowl of `scene` (locate_scene output) with the wrist camera, then refit the side camera.

    For each cube: hover at hover_z over its side-camera estimate and move over the wrist-camera centre until it
    stops moving (< 6 mm); that tool xy is the cube's xy (up to the wrist hand-eye error, a constant 1-2 cm offset on
    the real robot). For each bowl (use_bowls): the same at bowl_hover_z with the bowl's blob. Pairs (side pixel,
    measured xyz; cubes at z = cube_size/2, bowls at bowl_height/2, the convention locate_scene uses) are fitted with
    robot.fit_camera_pose starting from the current pose; up to 2 outliers (> 2.5x median) are dropped. The pose is
    set when rms <= max_rms_px and set_pose.
    Never closes the gripper and never goes below hover_z: it cannot move an object.

    Returns {"ok", "rms_px", "per_point_px", "pos", "rot", "moved_m", "cubes": [{colour, xyz, pixel}] (wrist-measured),
             "bowls": {name: {"xyz"}} (wrist-measured), "failed": [what was not measured, why], "steps"}.
    Fails (ok False, pose unchanged) with < 5 measured points or a large rms: then the side camera is suspect (look
    at "failed": a cube 'not seen' means its side estimate is > ~10 cm off or it is hidden).
    """
    s0 = robot.state()["steps_used"]
    calib = robot.observe()["cameras"]["side"]["calib"]
    guess = {"pos": list(map(float, calib["pos"])), "rot": np.asarray(calib["rot"], float).tolist()}
    robot.open_gripper()
    uv, xyz, labels, failed = [], [], [], []
    cubes_out, bowls_out = [], {}
    for c in sorted(scene["cubes"], key=lambda k: (k["xyz"][1])):
        if c.get("in_bowl"):
            continue
        p, info = _centre_on_cube(robot, c["colour"], c["xyz"], cube_size, hover_z, yaw, verbose)
        if verbose:
            print("survey cube %s px=(%.0f,%.0f) side=(%.3f,%.3f) -> wrist %s %s" % (
                c["colour"], c["pixel"][0], c["pixel"][1], c["xyz"][0], c["xyz"][1],
                None if p is None else "(%.3f,%.3f)" % (p[0], p[1]), info))
        if p is None:
            failed.append([c["colour"], c["pixel"], info])
            continue
        uv.append(list(c["pixel"])); xyz.append([p[0], p[1], cube_size / 2]); labels.append(c["colour"])
        cubes_out.append({"colour": c["colour"], "xyz": [p[0], p[1], cube_size / 2], "pixel": c["pixel"],
                          "yaw": c.get("yaw", 0.0), "side_xyz": c["xyz"]})
    if use_bowls:
        for colour, name in BOWL_NAME.items():
            b = scene["bowls"].get(name)
            if b is None:
                failed.append([name, None, "not in scene"])
                continue
            p, info = _centre_on_bowl(robot, BOWL_OF[colour], b["xyz"], bowl_height, bowl_hover_z, yaw, verbose)
            if verbose:
                print("survey %s side=(%.3f,%.3f) -> wrist %s %s" % (name, b["xyz"][0], b["xyz"][1],
                      None if p is None else "(%.3f,%.3f)" % (p[0], p[1]), info))
            if p is None:
                failed.append([name, b["pixel"], info])
                continue
            bowls_out[name] = {"xyz": [p[0], p[1], 0.0], "radius_m": b.get("radius_m"), "pixel": b["pixel"]}
            uv.append(list(b["pixel"])); xyz.append([p[0], p[1], bowl_height / 2]); labels.append(name)
    out = {"ok": False, "cubes": cubes_out, "bowls": bowls_out, "failed": failed, "pairs": list(zip(labels, uv, xyz))}
    if len(uv) < 5:
        out["steps"] = robot.state()["steps_used"] - s0
        if verbose:
            print("survey: only %d points measured, side camera pose unchanged" % len(uv))
        return out
    keep = list(range(len(uv)))
    fit = robot.fit_camera_pose("side", uv, xyz, guess=guess)
    for _ in range(2):
        per = np.asarray(fit["per_point_px"], float)
        if len(keep) <= 6 or per.max() <= 2.5 * max(np.median(per), 1.0):
            break
        k = int(np.argmax(per))
        if verbose:
            print("survey: dropping outlier %s (%.1f px)" % (labels[keep[k]], per[k]))
        del keep[k]
        fit = robot.fit_camera_pose("side", [uv[i] for i in keep], [xyz[i] for i in keep], guess=guess)
    moved = float(np.linalg.norm(np.asarray(fit["pos"]) - np.asarray(guess["pos"])))
    out.update({"rms_px": fit["rms_px"], "max_px": fit["max_px"], "per_point_px": fit["per_point_px"],
                "used": [labels[i] for i in keep], "pos": fit["pos"], "rot": fit["rot"], "moved_m": moved})
    if fit["rms_px"] <= max_rms_px:
        out["ok"] = True
        if set_pose:
            robot.set_camera_pose("side", fit["pos"], fit["rot"])
    out["steps"] = robot.state()["steps_used"] - s0
    if verbose:
        print("survey refit: %d points, rms %.2f px, max %.2f px, camera moved %.3f m, ok=%s, steps=%d" % (
            len(keep), fit["rms_px"], fit["max_px"], moved, out["ok"], out["steps"]))
    return out
