"""Wheeled base: frames, tucked driving, and backing the hand away after a release.
robot.move_base_by(forward, left, turn) works in the base's own frame; the cameras ride on the base,
so re-measure everything after a drive."""
import math
import numpy as np


def base_pose(robot):
    """(xy, yaw) of the base in the world frame."""
    s = robot.state()
    b = s.get("base_pos") or [0.0, 0.0, 0.0]
    return np.asarray(b[:2], dtype=float), float(s.get("base_yaw", 0.0) or 0.0)


def base_to_world(robot, fwd, left):
    """World xy of a point `fwd` m ahead of and `left` m left of the base centre."""
    b, yaw = base_pose(robot)
    return b + fwd * np.array([math.cos(yaw), math.sin(yaw)]) + left * np.array([-math.sin(yaw), math.cos(yaw)])


def world_to_base_xy(robot, xy):
    """(forward, left) of a world xy point relative to the base: plan drives with it."""
    b, yaw = base_pose(robot)
    d = np.asarray(xy[:2], dtype=float) - b
    return float(d[0] * math.cos(yaw) + d[1] * math.sin(yaw)), float(-d[0] * math.sin(yaw) + d[1] * math.cos(yaw))


def tuck(robot, fwd=0.40, z=None, max_steps=60):
    """Bring the hand back over the base (fwd m ahead of it), horizontally first (out of a shelf or
    cabinet without hitting its top), then to height z (default: keep)."""
    from library.skills.manip import go
    p = np.asarray(robot.state()["eef_pos"], dtype=float)
    f, l = world_to_base_xy(robot, p)
    if f > fwd + 0.02 or abs(l) > 0.15:
        xy = base_to_world(robot, min(f, fwd), max(-0.15, min(0.15, l)))
        go(robot, [xy[0], xy[1], p[2]], max_steps=max_steps, tol=0.02)
    if z is not None:
        p = np.asarray(robot.state()["eef_pos"], dtype=float)
        go(robot, [p[0], p[1], z], max_steps=max_steps, tol=0.02)


def drive(robot, forward=0.0, left=0.0, turn=0.0, max_steps=150, tuck_first=True):
    """move_base_by with the arm tucked: the hand comes out of fixtures and back over the base, is
    levelled if tilted, and translation and turn run as separate moves (a combined drive+turn swept
    a held object into an open door). Prints the grip opening before and after: if it dropped while
    holding, the object slipped. Returns the last move_base_by result plus "opening_before/after"."""
    s0 = robot.state()
    o0 = s0["gripper_opening_m"]
    if tuck_first:
        tuck(robot)
        from library.skills.articulated import approach_axis, tilt_to
        a = approach_axis(robot)
        if a is not None and -a[2] < math.cos(math.radians(8)):   # tilted > 8 deg: level it
            tilt_to(robot, [0, 0, -1])
    r = None
    if abs(forward) > 1e-3 or abs(left) > 1e-3:
        r = robot.move_base_by(float(forward), float(left), 0.0, max_steps=max_steps)
        if r.get("blocked") or not r.get("reached"):
            print("drive: translation blocked/short:", {k: r.get(k) for k in ("reached", "blocked", "base_pos")})
    if abs(turn) > 1e-3:
        r = robot.move_base_by(0.0, 0.0, float(turn), max_steps=max_steps)
        if r.get("blocked") or not r.get("reached"):
            print("drive: turn blocked/short:", {k: r.get(k) for k in ("reached", "blocked", "base_yaw")})
    o1 = robot.state()["gripper_opening_m"]
    b, yaw = base_pose(robot)
    print("drive: base now", np.round(b, 3), "yaw %.3f" % yaw, "opening %.4f -> %.4f" % (o0, o1))
    if o0 > 0.0025 and o1 < o0 - 0.006:
        print("drive: WARNING grip opening dropped - the held object may have slipped; look before going on")
    r = dict(r or {})
    r.update({"opening_before": o0, "opening_after": o1})
    return r


def retreat_from(robot, obj_xyz, dist=0.32, z_max=1.55, max_steps=60):
    """After a release: up (straight, as far as free and <= z_max), then back toward the base until
    the gripper is > dist from obj_xyz (success checks need it > 0.25 m away). Prints the distance."""
    from library.skills.manip import go
    o = np.asarray(obj_xyz, dtype=float)
    p = np.asarray(robot.state()["eef_pos"], dtype=float)
    if np.linalg.norm(p - o) < dist:
        up = math.sqrt(max(0.0, dist ** 2 - float(np.sum((p[:2] - o[:2]) ** 2)))) + o[2]
        go(robot, [p[0], p[1], min(z_max, max(p[2], up))], max_steps=max_steps // 2, tol=0.02)
    p = np.asarray(robot.state()["eef_pos"], dtype=float)
    if np.linalg.norm(p - o) < dist:
        b, _ = base_pose(robot)
        back = b - p[:2]
        n = np.linalg.norm(back)
        if n > 1e-6:
            need = dist - float(np.linalg.norm(p - o)) + 0.05
            xy = p[:2] + back / n * min(need, max(0.0, n - 0.25))
            go(robot, [xy[0], xy[1], p[2]], max_steps=max_steps // 2, tol=0.02)
    d = float(np.linalg.norm(np.asarray(robot.state()["eef_pos"], dtype=float) - o))
    print("retreat_from: gripper %.3f m from the object%s" % (d, "" if d > 0.25 else " - STILL TOO CLOSE (< 0.25)"))
    return d
