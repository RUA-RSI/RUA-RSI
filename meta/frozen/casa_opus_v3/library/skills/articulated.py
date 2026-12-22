"""Handles on vertical faces (drawers, doors): tilt the gripper, grasp from the front, pull to the
end stop ("open" means fully open, so pull() aims past a typical travel and stops when it stalls)."""
import math
import numpy as np


def _rot(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def approach_axis(robot):
    """Direction the fingers point (the gripper's z axis); [0,0,-1] when pointing straight down."""
    q = robot.state().get("eef_quat_xyzw")
    if q is None:
        return None
    a = _rot(q)[:, 2]
    return a / np.linalg.norm(a)


def closing_axis(robot):
    """Direction the fingers close along (the gripper's y axis)."""
    q = robot.state().get("eef_quat_xyzw")
    return None if q is None else _rot(q)[:, 1]


def world_to_base(robot, v):
    """A world-frame vector in the base frame (x forward, y left): step_raw takes base-frame values."""
    yaw = float(robot.state().get("base_yaw", 0.0) or 0.0)
    c, s = math.cos(yaw), math.sin(yaw)
    v = np.asarray(v, dtype=float)
    return np.array([c * v[0] + s * v[1], -s * v[0] + c * v[1], v[2]])


def tilt_to(robot, target_axis, tol_deg=4.0, max_steps=45, gain=1.0, grip=None):
    """Rotate (step_raw feedback loop) until the fingers point along target_axis (WORLD frame), e.g.
    [0,-1,0]; [0,0,-1] levels the hand again. The rotation is converted to the base frame for
    step_raw (a world-frame axis turned the hand the wrong way once the base had turned).
    The eef drifts a few cm while turning: do it in free space. Returns the error in degrees.
    grip: None keeps the gripper as it is (the old default -1 opened it and dropped held objects)."""
    if grip is None:
        grip = 1.0 if str(robot.state().get("gripper_command")).lower() in ("close", "closed", "1", "1.0") else -1.0
    t = np.asarray(target_axis, dtype=float)
    t = t / np.linalg.norm(t)
    err = 180.0
    for _ in range(max_steps):
        a = approach_axis(robot)
        if a is None:
            print("tilt_to: no orientation in state; cannot tilt")
            return None
        ax = np.cross(a, t)
        s = np.linalg.norm(ax)
        ang = math.atan2(s, float(a @ t))
        err = math.degrees(ang)
        if err < tol_deg:
            break
        ax = world_to_base(robot, ax / max(s, 1e-9))
        k = min(1.0, gain * ang / 0.5)       # 1.0 = 0.5 rad offset of the goal
        if robot.state()["steps_left"] < 5:
            break
        robot.step_raw([0, 0, 0, float(k * ax[0]), float(k * ax[1]), float(k * ax[2]), grip])
    print("tilt_to: axis", np.round(approach_axis(robot), 3), "error %.1f deg" % err,
          "closing axis", np.round(closing_axis(robot), 2))
    return err


def front_grasp(robot, handle_xyz, out_dir, standoff=0.09, depth=0.0, safe_z=None, max_steps=40):
    """Grasp a horizontal bar on a vertical face from the front, fingers closing vertically.
    out_dir: horizontal unit vector OUT of the face; depth: push past the bar centre (< bar-face gap).
    Tilts first `standoff`+5 cm out (at safe_z if given). Returns {"held", "opening", "eef"}."""
    h = np.asarray(handle_xyz, dtype=float)
    d = np.asarray(out_dir, dtype=float)
    d = d / np.linalg.norm(d[:2])
    d[2] = 0.0
    robot.open_gripper(steps=8)
    free = h + d * (standoff + 0.05)
    if safe_z is not None:
        free[2] = safe_z
    # closing direction (-sin yaw, cos yaw) along out_dir: the tilt then turns it vertical
    from library.skills.manip import near_yaw
    yaw = near_yaw(robot, math.atan2(-d[0], d[1]))
    robot.move_to([float(v) for v in free], yaw=yaw, max_steps=max_steps, tol=0.015)
    tilt_to(robot, -d)
    c = closing_axis(robot)
    if c is not None and abs(c[2]) < 0.8:
        print("front_grasp: WARNING fingers do not close vertically (closing axis %s); "
              "a horizontal bar needs a vertical closing axis" % np.round(c, 2))
    pre = h + d * standoff
    robot.move_to([float(v) for v in pre], max_steps=max_steps, tol=0.01)
    tgt = h - d * depth
    r = robot.move_to([float(v) for v in tgt], max_steps=max_steps, tol=0.006)
    p = np.asarray(robot.state()["eef_pos"], dtype=float)
    short = float((p - tgt)[:2] @ d[:2])
    if short > 0.015:
        print("front_grasp: stopped %.3f m short of the handle (face/post in the way?)" % short)
    robot.close_gripper(steps=15)
    o = robot.state()["gripper_opening_m"]
    print("front_grasp: closed at", np.round(p, 3), "opening %.4f" % o)
    return {"held": o > 0.004, "opening": round(float(o), 4), "eef": [float(v) for v in p]}


def pull(robot, out_dir, distance=0.17, step=0.03, min_gain=0.006, max_steps=12):
    """Pull along out_dir in `step` moves until `distance` or two moves gain < min_gain (end stop)."""
    d = np.asarray(out_dir, dtype=float)
    d[2] = 0.0
    d = d / np.linalg.norm(d)
    p0 = np.asarray(robot.state()["eef_pos"], dtype=float)
    last, stuck = 0.0, 0
    while last < distance - 0.003:
        if robot.state()["steps_left"] < 12:
            print("pull: stopping, budget low")
            break
        nxt = min(distance, last + step)
        robot.move_to([float(v) for v in p0 + d * nxt], max_steps=max_steps, tol=0.006)
        p = np.asarray(robot.state()["eef_pos"], dtype=float)
        got = float((p - p0) @ d)
        stuck = stuck + 1 if got - last < min_gain else 0
        last = max(last, got)
        if robot.state()["gripper_opening_m"] < 0.003:
            print("pull: handle slipped out of the fingers at %.3f m" % last)
            break
        if stuck >= 2:
            print("pull: stopped moving at %.3f m (end stop or blocked)" % last)
            break
    print("pull: travelled %.3f m along %s" % (last, np.round(d, 2)))
    return last
