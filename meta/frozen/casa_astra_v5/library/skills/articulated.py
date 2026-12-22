"""Grasp bars and follow measured sliding or hinged motion; hand travel never proves an end stop."""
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


def orient_to(robot, approach, closing, raw_frame="world", grip=-1.0,
              max_steps=45, tol_deg=5.0, max_drift=0.04):
    """Align both finger axes in free space; needs quaternion state. No translation correction.
    Empty fingers are symmetric; with grip>0 preserve the signed closing axis to orient the load."""
    a, c = np.asarray(approach, float), np.asarray(closing, float)
    if not np.all(np.isfinite([a, c])) or np.linalg.norm(a) < 1e-8:
        raise ValueError("Finite nonzero axes required")
    a = a / np.linalg.norm(a)
    c = c - a * (c @ a)
    if np.linalg.norm(c) < 1e-8 or raw_frame not in ("world", "base"):
        raise ValueError("Independent axes and explicit world/base rotation frame required")
    c = c / np.linalg.norm(c)
    target = np.column_stack((np.cross(c, a), c, a))
    s = robot.state()
    if raw_frame == "base" and "base_yaw" not in s:
        raise ValueError("Base-frame rotation requires measured base_yaw")
    start, origin = s["steps_used"], np.asarray(s["eef_pos"], float)
    if s.get("eef_quat_xyzw") is not None and grip <= 0:
        current = _rot(s["eef_quat_xyzw"])
        flipped = target @ np.diag([-1., -1., 1.])
        if np.trace(flipped @ current.T) > np.trace(target @ current.T):
            target = flipped
    reason, checkpoint, err = "budget", 181., 180.
    for i in range(int(max_steps) + 1):
        s = robot.state()
        if s.get("eef_quat_xyzw") is None:
            reason = "no_orientation"
            break
        delta = target @ _rot(s["eef_quat_xyzw"]).T
        angle = math.acos(float(np.clip((np.trace(delta) - 1) / 2, -1, 1)))
        err = math.degrees(angle)
        if np.linalg.norm(np.asarray(s["eef_pos"]) - origin) > max_drift:
            reason = "drift"
            break
        if err <= tol_deg:
            reason = "aligned"
            break
        if i == max_steps or s["steps_left"] <= 5:
            break
        if i and i % 6 == 0 and checkpoint - err < 1.0:
            reason = "stalled"
            break
        if i % 6 == 0:
            checkpoint = err
        axis = np.array([delta[2, 1]-delta[1, 2], delta[0, 2]-delta[2, 0],
                         delta[1, 0]-delta[0, 1]])
        if np.linalg.norm(axis) < 1e-7:
            axis = np.linalg.eigh((delta + delta.T) / 2)[1][:, -1]
        axis = axis / np.linalg.norm(axis)
        if raw_frame == "base":
            y = float(s["base_yaw"])
            axis = np.array([math.cos(y)*axis[0]+math.sin(y)*axis[1],
                             -math.sin(y)*axis[0]+math.cos(y)*axis[1], axis[2]])
        robot.step_raw([0., 0., 0., *(axis * min(0.5, angle / 0.5)).tolist(), grip])
        if robot.state()["steps_used"] <= s["steps_used"]:
            reason = "no_progress"
            break
    print("orient_to:", reason, "error %.1f deg" % err)
    return {"reached": reason == "aligned", "error": err, "reason": reason,
            "steps_used": robot.state()["steps_used"] - start}


def tilt_to(robot, target_axis, tol_deg=4.0, max_steps=45, gain=1.0, grip=-1.0,
            raw_frame="world", max_drift=0.04):
    """Rotate (step_raw feedback loop) until the fingers point along target_axis, e.g. [0,-1,0].
    raw_frame follows the episode API; "base" converts using live base_yaw. Do this in free space.
    Stops on orientation stall or max_drift translation; returns the final error in degrees."""
    t = np.asarray(target_axis, dtype=float)
    if raw_frame not in ("world", "base") or np.linalg.norm(t) < 1e-9:
        raise ValueError("Specify a nonzero axis and raw_frame='world' or 'base'")
    t = t / np.linalg.norm(t)
    state = robot.state()
    if raw_frame == "base" and "base_yaw" not in state:
        raise ValueError("Base-frame rotation requires measured base_yaw")
    origin = np.asarray(state["eef_pos"], dtype=float)
    checkpoint = 180.0
    err = 180.0
    for i in range(max_steps):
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
        if np.linalg.norm(np.asarray(robot.state()["eef_pos"]) - origin) > max_drift:
            print("tilt_to: translation drift; recover in free space")
            break
        if i and i % 6 == 0:
            if checkpoint - err < 1.0:
                print("tilt_to: orientation stalled; change approach")
                break
        if i % 6 == 0:
            checkpoint = err
        if s < 1e-8:  # antiparallel axes need a nonzero rotation axis
            ax = np.cross(a, np.eye(3)[int(np.argmin(np.abs(a)))])
            s = np.linalg.norm(ax)
        ax = ax / max(s, 1e-9)
        k = min(0.5, gain * ang / 0.5)
        if raw_frame == "base":
            yaw = float(robot.state()["base_yaw"])
            c, sn = math.cos(yaw), math.sin(yaw)
            ax = np.array([c * ax[0] + sn * ax[1], -sn * ax[0] + c * ax[1], ax[2]])
        if robot.state()["steps_left"] < 5:
            break
        robot.step_raw([0, 0, 0, float(k * ax[0]), float(k * ax[1]), float(k * ax[2]), grip])
    a = approach_axis(robot)
    err = math.degrees(math.acos(float(np.clip(a @ t, -1, 1))))
    print("tilt_to: axis", np.round(approach_axis(robot), 3), "error %.1f deg" % err,
          "closing axis", np.round(closing_axis(robot), 2))
    return err


def front_grasp(robot, handle_xyz, out_dir, standoff=0.09, depth=0.0, safe_z=None, max_steps=40,
                raw_frame="world", bar_axis=None):
    """Grasp a bar on a vertical face; bar_axis is its measured world direction (default horizontal).
    out_dir: horizontal unit vector OUT of the face; depth: push past the bar centre (< bar-face gap).
    Tilts first `standoff`+5 cm out (at safe_z if given). Returns {"held", "opening", "eef"}."""
    h = np.asarray(handle_xyz, dtype=float)
    d = np.asarray(out_dir, dtype=float)
    if np.linalg.norm(d[:2]) < 1e-8:
        raise ValueError("out_dir must have a horizontal component")
    d = d / np.linalg.norm(d[:2])
    d[2] = 0.0
    bar = np.cross([0., 0., 1.], d) if bar_axis is None else np.asarray(bar_axis, float)
    close = np.cross(bar, -d)
    if np.linalg.norm(close) < 1e-8:
        raise ValueError("Bar must not point along the approach")
    close = close / np.linalg.norm(close)
    robot.open_gripper(steps=8)
    free = h + d * (standoff + 0.05)
    if safe_z is not None:
        free[2] = safe_z
    from library.skills.manip import go
    def failed(reason):
        print("front_grasp: BLOCKED", reason, "- not closing; re-measure and change approach")
        s = robot.state()
        return {"held": False, "blocked": True, "opening": s["gripper_opening_m"], "eef": s["eef_pos"]}
    if not go(robot, free, max_steps=max_steps, tol=0.015)["reached"]:
        return failed("free-space approach incomplete")
    pose = orient_to(robot, -d, close, raw_frame=raw_frame, max_steps=max_steps)
    if not pose["reached"]:
        return failed("orientation unsuitable for the measured bar")
    pre = h + d * standoff
    if not go(robot, pre, max_steps=max_steps, tol=0.01)["reached"]:
        return failed("standoff not reached")
    tgt = h - d * depth
    go(robot, tgt, max_steps=max_steps, tol=0.006)
    p = np.asarray(robot.state()["eef_pos"], dtype=float)
    a, c = approach_axis(robot), closing_axis(robot)
    if np.linalg.norm(p - tgt) > 0.015 or a is None or c is None or a @ (-d) < 0.99 or abs(c @ close) < 0.99:
        return failed("position or orientation drift at contact")
    robot.close_gripper(steps=15)
    o = robot.state()["gripper_opening_m"]
    print("front_grasp: closed at", np.round(p, 3), "opening %.4f" % o)
    return {"held": o > 0.004, "opening": round(float(o), 4), "eef": [float(v) for v in p]}


def follow_arc(robot, pivot, axis, angle, raw_frame="world", max_steps=90, reserve=70):
    """Move an already grasped part through a short signed angle about a measured world hinge.
    Rotate both hand axes with each <=2 cm, <=0.05 rad arc segment. Stops on slip, drift or stall.
    Inspect the PART after each call; reached is hand motion, not articulation or an end stop.
    Re-measure pivot/axis and regrasp after slip; never resume an old arc from a displaced hand."""
    from library.skills.manip import carry
    pivot, axis = np.asarray(pivot, float), np.asarray(axis, float)
    if not np.all(np.isfinite([pivot, axis])) or np.linalg.norm(axis) < 1e-8 or not np.isfinite(angle):
        raise ValueError("Finite pivot, nonzero axis and finite angle required")
    axis = axis / np.linalg.norm(axis)
    s = robot.state()
    start = int(s["steps_used"])
    cap = max(0, min(int(max_steps), int(s["steps_left"]) - int(reserve)))
    offset = np.asarray(s["eef_pos"], float) - pivot
    radial = offset - axis * (axis @ offset)
    radius = float(np.linalg.norm(radial))
    if radius < 0.01:
        raise ValueError("Grasp point must be at least 1 cm from the hinge axis")
    a0, c0 = approach_axis(robot), closing_axis(robot)
    reason, completed = "no_orientation", 0.0
    width = float(s["gripper_opening_m"])
    if a0 is not None and c0 is not None:
        n = max(1, int(math.ceil(abs(angle) / min(0.05, 0.02 / radius))))
        x, y, z = axis
        skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
        reason = "reached"
        for theta in np.linspace(0., angle, n+1)[1:]:
            s = robot.state()
            if s["gripper_opening_m"] <= 0.0025 or abs(s["gripper_opening_m"]-width) > max(0.003, 0.25*width):
                reason = "grasp_changed"
                break
            left = cap - (int(s["steps_used"]) - start)
            if left <= 0:
                reason = "budget"
                break
            rotation = np.eye(3) + math.sin(theta)*skew + (1-math.cos(theta))*(skew @ skew)
            pose = orient_to(robot, rotation @ a0, rotation @ c0, raw_frame=raw_frame,
                             grip=1., max_steps=min(8, left), tol_deg=2., max_drift=0.025)
            if not pose["reached"]:
                reason = "orientation_" + pose["reason"]
                break
            left = cap - (int(robot.state()["steps_used"]) - start)
            motion = carry(robot, [pivot + rotation @ offset], {"opening": width},
                           max_steps=min(12, max(0, left)), reserve=reserve, tol=0.005,
                           max_angle_deg=10)
            if not motion["reached"]:
                reason = motion["reason"]
                break
            completed = float(theta)
    now = np.asarray(robot.state()["eef_pos"], float) - pivot
    now = now - axis * (axis @ now)
    measured = math.atan2(float(axis @ np.cross(radial, now)), float(radial @ now))
    print("follow_arc:", reason, "hand angle %.3f; verify moving part in fresh cameras" % measured)
    return {"reached": reason == "reached", "reason": reason, "commanded_angle": completed,
            "hand_angle": measured, "steps_used": int(robot.state()["steps_used"]) - start,
            "needs_verification": True}


def pull(robot, out_dir, distance=0.17, step=0.03, min_gain=0.006, max_steps=12):
    """Pull along out_dir until distance or two low-gain moves; inspect the part to establish a stop."""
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
