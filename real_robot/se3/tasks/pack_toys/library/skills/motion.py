"""Bounded motions, pick / reorient / place for one arm. Each public function is one phase and ends at rest.

Yaw convention (robot API): yaw is the world direction along which the fingers CLOSE. To grasp a long object whose
long axis has world angle a, use yaw = a + pi/2. Rotating the wrist by d rotates the held object by d.
"""
import math
import numpy as np

BASES = {"left": np.array([0.0, 0.0]), "right": np.array([0.0, -0.61])}


def wrap(a):
    """Wrap angle to (-pi, pi]."""
    while a > math.pi:
        a -= 2 * math.pi
    while a <= -math.pi:
        a += 2 * math.pi
    return a


def _steps_for(robot, arm, xyz):
    p = np.asarray(robot.state()[arm]["eef_pos"], float)
    d = float(np.linalg.norm(np.asarray(xyz, float) - p))
    return max(15, int(2 * (8 + 100 * d)))


def move(robot, arm, xyz, yaw=None, tilt=None, extra=0, tol=0.006):
    """move_to with a step bound of 2*(8+100*dist) (+extra, for big wrist turns). Returns move_to's dict."""
    n = _steps_for(robot, arm, xyz) + extra
    kw = {"yaw": yaw, "max_steps": n, "tol": tol, "arm": arm}
    if tilt is not None:
        kw["tilt"] = tilt
    return robot.move_to([float(a) for a in xyz], **kw)


def reach_ok(arm, xy, r=0.55):
    """True if world point xy is within r of the arm's base (horizontal)."""
    return float(np.linalg.norm(np.asarray(xy[:2], float) - BASES[arm])) <= r


def view_point(robot, arm, target_xy, back=0.12, z=0.20, yaw=None):
    """Move `arm` so its wrist camera looks at target_xy from close by: the gripper goes `back` m short of the
    target along the line from the arm's base, at height z. Returns {move, target_px:(u,v), visible}.
    The wrist camera looks ahead of the gripper, so the target appears in the lower-middle of the image.
    Then up to two corrections move the gripper so the target lands near pixel (320,200) of the wrist image.
    Fails: target not visible (visible False) -> raise z and call again, or check the estimate.
    """
    t = np.asarray(target_xy[:2], float)
    b = BASES[arm]
    d = t - b
    d = d / (np.linalg.norm(d) + 1e-9)
    p = t - back * d
    if yaw is None:
        yaw = math.atan2(d[1], d[0]) + math.pi / 2
    r = move(robot, arm, [p[0], p[1], z], yaw=yaw, extra=20)
    robot.wait(3)
    # one correction: put the target near pixel (320, 200) of the wrist image (the camera looks steeply down)
    for _ in range(2):
        c = robot.pixel_to_plane("wrist_" + arm, 320, 200, 0.0)
        e = t - np.asarray(c[:2], float)
        if float(np.linalg.norm(e)) < 0.02:
            break
        q = np.asarray(robot.state()[arm]["eef_pos"], float)
        r = move(robot, arm, [q[0] + e[0], q[1] + e[1], z], yaw=yaw, extra=10)
        robot.wait(3)
    u, v, dist = robot.world_to_pixel("wrist_" + arm, [t[0], t[1], 0.0])
    vis = dist > 0 and 0 <= u < 640 and 0 <= v < 360
    return {"move": r, "target_px": [float(u), float(v)], "visible": bool(vis),
            "eef_pos": robot.state()[arm]["eef_pos"]}


def yaw_err_pi(a, b):
    """Difference of two gripper yaws modulo pi (the gripper is symmetric), in (-pi/2, pi/2]."""
    d = wrap(a - b)
    if d > math.pi / 2:
        d -= math.pi
    if d <= -math.pi / 2:
        d += math.pi
    return d


def ensure_yaw(robot, arm, xyz, yaw, tilt=None, tries=3, tol=0.08):
    """Turn the wrist at xyz until its yaw is within tol (mod pi) of `yaw`, going the short way in <= 45 deg
    increments (a move ends when the POSITION is reached; a big one-shot turn can lag or stall). Returns the
    remaining yaw error (rad)."""
    e = yaw_err_pi(robot.state()[arm]["yaw"], yaw)
    for _ in range(tries):
        if abs(e) < tol:
            break
        y0 = robot.state()[arm]["yaw"]
        n = max(1, int(math.ceil(abs(e) / (math.pi / 4))))
        for i in range(1, n + 1):
            move(robot, arm, xyz, yaw=y0 - e * i / n, tilt=tilt, extra=25)
        robot.wait(4)
        e = yaw_err_pi(robot.state()[arm]["yaw"], yaw)
    return e


def pick(robot, arm, xy, yaw, grasp_z, approach_dz=0.10, lift_z=0.20, open_width=None, min_open=0.004,
         tilt=None):
    """Grasp at world xy with closing direction `yaw`, tool point at height grasp_z, then lift to lift_z.

    Sequence: open (or open to open_width), move above (grasp_z+approach_dz), descend, close, wait, lift straight up.
    Returns dict: held (gripper_opening > min_open after the lift: the fingers did not close on nothing),
    yaw_err_before_descent (rad; > 0.1 means the fingers came down turned and may land on the object),
    opening_closed, opening_lifted, eef_pos, moves (list of move results), blocked (descent stopped on something).
    Fails: held False -> missed (position or yaw off) - re-measure and retry. blocked True during the descent ->
    the fingers landed on the object (z too low for its top or xy off by more than half a finger gap).
    """
    moves = []
    if open_width is None:
        robot.open_gripper(steps=10, arm=arm)
    else:
        robot.open_gripper(steps=10, arm=arm, width=open_width)
    above = [xy[0], xy[1], grasp_z + approach_dz]
    moves.append(move(robot, arm, above, yaw=yaw, tilt=tilt, extra=30))
    yaw_err = ensure_yaw(robot, arm, above, yaw, tilt=tilt)
    moves.append(move(robot, arm, [xy[0], xy[1], grasp_z], yaw=yaw, tilt=tilt))
    blocked = bool(moves[-1].get("blocked", False))
    robot.close_gripper(steps=14, arm=arm)
    robot.wait(4)
    oc = robot.state()[arm]["gripper_opening"]
    p = robot.state()[arm]["eef_pos"]
    moves.append(move(robot, arm, [p[0], p[1], lift_z], tilt=tilt))
    robot.wait(5)
    ol = robot.state()[arm]["gripper_opening"]
    return {"held": bool(ol > min_open), "opening_closed": float(oc), "opening_lifted": float(ol),
            "yaw_err_before_descent": float(yaw_err),
            "eef_pos": robot.state()[arm]["eef_pos"], "blocked": blocked,
            "moves": [{k: m.get(k) for k in ("reached", "planned", "error_m", "steps_used", "blocked")}
                      for m in moves]}


def rotate_held(robot, arm, delta, max_inc=math.pi / 4, tilt=None):
    """Turn the wrist (and the held object) by `delta` radians (+ = counter-clockwise seen from above), in
    increments of at most max_inc so the controller cannot take the other (yaw+pi) solution.
    Stays at the current tool point. Returns {turned (measured change of state yaw, wrapped), error (turned-delta),
    yaw_before, yaw_after}. Check: |error| < 0.2 rad. If |error| is near pi the object now points the opposite way.
    """
    st = robot.state()[arm]
    y0 = st["yaw"]
    p = st["eef_pos"]
    n = max(1, int(math.ceil(abs(delta) / max_inc)))
    turned = 0.0
    yprev = y0
    for i in range(1, n + 1):
        target = y0 + delta * i / n
        move(robot, arm, p, yaw=target, tilt=tilt, extra=25)
        yn = robot.state()[arm]["yaw"]
        turned += wrap(yn - yprev)
        yprev = yn
    robot.wait(3)
    yn = robot.state()[arm]["yaw"]
    turned += wrap(yn - yprev)
    return {"turned": float(turned), "error": float(wrap(turned - delta)), "yaw_before": float(y0),
            "yaw_after": float(yn), "eef_pos": robot.state()[arm]["eef_pos"]}


def place(robot, arm, xy, release_z, carry_z=0.22, retreat_z=0.22, tilt=None, open_width=None, via=None):
    """Carry the held object at carry_z to above xy (keeping the current yaw), lower the tool point to release_z,
    open, and rise to retreat_z. Returns {moves, eef_pos, opening_before_release, released_ok}.
    carry_z must clear the box walls/flaps plus the object's hanging length below the tool point.
    via: optional list of xy waypoints flown through at carry_z first (to go around the box).
    Fails: descent blocked (object lands on something higher) - it is still released there; check the cameras.
    """
    moves = []
    p = robot.state()[arm]["eef_pos"]
    if p[2] < carry_z - 0.01:
        moves.append(move(robot, arm, [p[0], p[1], carry_z], tilt=tilt))
    yaw = robot.state()[arm]["yaw"]
    for w in (via or []):
        moves.append(move(robot, arm, [w[0], w[1], carry_z], yaw=yaw, tilt=tilt, extra=10))
    moves.append(move(robot, arm, [xy[0], xy[1], carry_z], yaw=yaw, tilt=tilt, extra=10))
    moves.append(move(robot, arm, [xy[0], xy[1], release_z], yaw=yaw, tilt=tilt))
    ob = robot.state()[arm]["gripper_opening"]
    if open_width is None:
        robot.open_gripper(steps=12, arm=arm)
    else:
        robot.open_gripper(steps=12, arm=arm, width=open_width)
    robot.wait(5)
    p = robot.state()[arm]["eef_pos"]
    moves.append(move(robot, arm, [p[0], p[1], retreat_z], tilt=tilt))
    return {"moves": [{k: m.get(k) for k in ("reached", "planned", "error_m", "steps_used", "blocked")}
                      for m in moves],
            "eef_pos": robot.state()[arm]["eef_pos"], "opening_before_release": float(ob)}


def home(robot, arm="both"):
    """Open nothing, just go to the folded start pose. Returns the two tool points."""
    robot.go_home(arm=arm, max_steps=120)
    robot.wait(3)
    s = robot.state()
    return {"left": s["left"]["eef_pos"], "right": s["right"]["eef_pos"], "steps_left": s["steps_left"]}


def carry_to(robot, arm, xy, z, via=None, tilt=None):
    """Phase: move the held object (keeping the current yaw) through optional xy waypoints `via` to above xy at
    height z. Returns {moves, eef_pos, opening}: opening ~0 means the object was dropped on the way."""
    moves = []
    yaw = robot.state()[arm]["yaw"]
    p = robot.state()[arm]["eef_pos"]
    if abs(p[2] - z) > 0.01:
        moves.append(move(robot, arm, [p[0], p[1], z], yaw=yaw, tilt=tilt))
    for w in list(via or []) + [xy]:
        moves.append(move(robot, arm, [w[0], w[1], z], yaw=yaw, tilt=tilt, extra=10))
    robot.wait(3)
    return {"moves": [{k: m.get(k) for k in ("reached", "planned", "error_m", "blocked")} for m in moves],
            "eef_pos": robot.state()[arm]["eef_pos"], "opening": float(robot.state()[arm]["gripper_opening"])}


def turn_with_regrasp(robot, arm, delta, set_z, grasp_z, lift_z=0.22, tol=0.15):
    """Phase: turn the held object by `delta` (rad, + = counter-clockwise from above). If the wrist stops short
    (joint limit: rotate_held error > tol), set the object down right here (tool point to set_z), open, lift 3 cm,
    unwind the empty wrist by pi the other way (same closing line, other wrist end), re-grasp at grasp_z, lift to
    lift_z and turn the rest. Returns {turned_total, error, regrasped, held, first, second}.
    Check: |error| < 0.15 and held True. If held False the object is lying here, turned by turned_total."""
    r1 = rotate_held(robot, arm, delta)
    out = {"first": r1, "regrasped": False, "turned_total": r1["turned"], "error": r1["error"], "held": True}
    if abs(r1["error"]) < tol:
        out["held"] = robot.state()[arm]["gripper_opening"] > 0.004
        return out
    rest = wrap(delta - r1["turned"])
    p = robot.state()[arm]["eef_pos"]
    move(robot, arm, [p[0], p[1], set_z])
    robot.open_gripper(steps=10, arm=arm)
    move(robot, arm, [p[0], p[1], set_z + 0.03])
    sgn = 1.0 if rest > 0 else -1.0
    y0 = robot.state()[arm]["yaw"]
    for i in range(1, 5):
        move(robot, arm, [p[0], p[1], set_z + 0.03], yaw=y0 - sgn * math.pi * i / 4, extra=25)
    move(robot, arm, [p[0], p[1], grasp_z])
    robot.close_gripper(steps=14, arm=arm)
    robot.wait(4)
    move(robot, arm, [p[0], p[1], lift_z])
    r2 = rotate_held(robot, arm, rest)
    tot = r1["turned"] + r2["turned"]
    out.update({"second": r2, "regrasped": True, "turned_total": float(tot), "error": float(wrap(tot - delta)),
                "held": bool(robot.state()[arm]["gripper_opening"] > 0.004)})
    return out
