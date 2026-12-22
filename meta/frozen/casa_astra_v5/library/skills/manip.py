"""Pick and place, re-measuring at a hover pose right before the grasp and right before the release
(the target or destination may move a few cm while the gripper is near it)."""
import math
import numpy as np
from library.skills.perception import measure, measure_round, describe

FINGER_LEN = 0.045    # eef must stay above (object top - this) or the hand hits the object top
MAX_OPEN = 0.078      # widest object the fingers can span (m)


def cur_yaw(robot):
    """Gripper yaw (rad) from the state quaternion (gripper pointing down)."""
    q = robot.state().get("eef_quat_xyzw")
    if q is None:   # not reported: the last yaw commanded through go() in this script (else 0)
        return _LAST_YAW[0]
    x, y, z, w = q
    return math.atan2(2 * (x * y + w * z), 1 - 2 * (y * y + z * z))


_LAST_YAW = [0.0]


def near_yaw(robot, yaw):
    """The fingers are symmetric: yaw and yaw+pi grip the same way; return the one closest to now."""
    c = cur_yaw(robot)
    while yaw - c > math.pi / 2:
        yaw -= math.pi
    while yaw - c < -math.pi / 2:
        yaw += math.pi
    return yaw


def go(robot, xyz, yaw=None, tol=0.01, max_steps=60, chunk=10):
    """Bounded move_to in chunks, stopping when a chunk gains < 3 mm (a stalled move_to burns all its
    steps). A yaw change > 0.3 rad is done first in place (turning while moving drags the gripper)."""
    start = int(robot.state()["steps_used"])
    max_steps = min(int(max_steps), int(robot.state()["steps_left"]))
    if yaw is not None:
        d = (yaw - cur_yaw(robot) + math.pi) % (2 * math.pi) - math.pi
        if abs(d) > 0.3 and max_steps > 0:
            robot.move_to([float(v) for v in eef(robot)], yaw=yaw, max_steps=min(25, max_steps), tol=0.02)
        _LAST_YAW[0] = yaw
    tgt = np.asarray(xyz, dtype=float)
    used, r = int(robot.state()["steps_used"]) - start, {}
    while used < max_steps:
        d0 = float(np.linalg.norm(eef(robot) - tgt))
        n = min(max(1, int(chunk)), max_steps - used, int(robot.state()["steps_left"]))
        if n <= 0:
            break
        r = robot.move_to([float(v) for v in tgt], yaw=yaw, max_steps=n, tol=tol)
        after = int(robot.state()["steps_used"]) - start
        d1 = float(np.linalg.norm(eef(robot) - tgt))
        consumed = after - used
        used = after
        if d1 < tol or r.get("blocked") or consumed <= 0 or (d0 - d1 < 0.003 and consumed >= n):
            break
    error = float(np.linalg.norm(eef(robot) - tgt))
    r = dict(r, reached=error <= tol, eef_pos=eef(robot).tolist(), steps_used=used)
    if not r["reached"] and error > max(tol, 0.012):
        print("go: stopped %.3f m short of" % error, np.round(tgt, 3))
    return r


def eef(robot):
    return np.asarray(robot.state()["eef_pos"], dtype=float)


def open_ok(robot, min_open=0.0025):
    # empty fingers read 1.0-1.4 mm; thin bowl walls held at 3.2-3.6 mm
    return robot.state()["gripper_opening_m"] > min_open


def lift_to(robot, z, max_steps=40):
    p = eef(robot)
    if p[2] < z - 0.005:
        go(robot, [p[0], p[1], z], max_steps=max_steps)


def travel(robot, xy, z_travel, yaw=None):
    """Up to z_travel, then across (never sweeps low through the scene)."""
    lift_to(robot, z_travel)
    if eef(robot)[2] < z_travel - 0.015:
        print("travel: clearance lift failed; not moving sideways")
        return {"reached": False, "blocked": True, "eef_pos": eef(robot).tolist()}
    return go(robot, [xy[0], xy[1], max(z_travel, eef(robot)[2])], yaw=yaw, max_steps=80, tol=0.015)


def carry(robot, waypoints, hold, max_steps=80, reserve=70, tol=0.01, max_angle_deg=20):
    """Follow measured free absolute waypoints without changing orientation or releasing.
    Check contact width and pose every three steps. A stop needs visual inspection, not blind retry.
    hold may contain opening and eef_quat_xyzw from a visually verified grasp; otherwise sample now.
    This detects some slips; unchanged width does not prove retention. No automatic clearance lift."""
    s = robot.state()
    start = int(s["steps_used"])
    cap = max(0, min(int(max_steps), int(s["steps_left"]) - int(reserve)))
    width = float(hold.get("opening", s["gripper_opening_m"]))
    q0 = hold.get("eef_quat_xyzw", s.get("eef_quat_xyzw"))
    if q0 is not None:
        q0 = np.asarray(q0, float)
        q0 = q0 / np.linalg.norm(q0)
    reason, completed = "reached", 0
    route = list(waypoints)
    for target in route:
        target = np.asarray(target, float)
        checkpoint, checkpoint_step = eef(robot), int(robot.state()["steps_used"])
        while True:
            s = robot.state()
            used = int(s["steps_used"]) - start
            w = float(s["gripper_opening_m"])
            if w <= 0.0025 or abs(w - width) > max(0.003, 0.25 * width):
                reason = "grasp_changed"
                break
            if q0 is not None and s.get("eef_quat_xyzw") is not None:
                q = np.asarray(s["eef_quat_xyzw"], float)
                angle = math.degrees(2 * math.acos(float(np.clip(abs(q @ q0) / np.linalg.norm(q), 0, 1))))
                if angle > max_angle_deg:
                    reason = "orientation_changed"
                    break
            if np.linalg.norm(eef(robot) - target) <= tol:
                completed += 1
                break
            if used >= cap:
                reason = "budget"
                break
            r = robot.move_to(target.tolist(), max_steps=min(3, cap-used), tol=tol)
            after = int(robot.state()["steps_used"])
            if after <= int(s["steps_used"]):
                reason = "no_progress"
                break
            if r.get("blocked"):
                reason = "blocked"
                break
            if after - checkpoint_step >= 12:
                gain = np.linalg.norm(checkpoint-target) - np.linalg.norm(eef(robot)-target)
                if gain < 0.003:
                    reason = "stalled"
                    break
                checkpoint, checkpoint_step = eef(robot), after
        if reason != "reached":
            break
    print("carry:", reason, "%d/%d waypoints; inspect retention before further transport" % (completed, len(route)))
    return {"reached": bool(route) and completed == len(route), "reason": reason,
            "completed": completed, "eef_pos": eef(robot).tolist(),
            "steps_used": int(robot.state()["steps_used"]) - start}


def pick(robot, xy, grasp_z=None, yaw="auto", radius=0.07, z_travel=None, hover=0.08,
         remeasure=True, offset=(0.0, 0.0), close_steps=15, lift=0.10, support=None,
         z_max=None, cams=("wrist", "agentview")):
    """Grasp the object near xy from above; returns a dict (check "held").

    grasp_z: eef height; default mid-height but never deeper than top - FINGER_LEN.
    yaw:     "auto" = fingers across the narrow side of elongated objects; a number; None = keep.
    offset:  (dx, dy) of the grasp from the centre (wall pinch), or "auto" (pinch_side picks the wall).
    support/z_max/cams: measured layer and useful views, applied before any motion and at the hover.
    held: contact width plus completed clearance lift; verify target motion in images before transport.
    """
    m = measure(robot, xy, radius, support=support, z_max=z_max, cams=cams)
    if m is None:
        print("pick: nothing found near", xy)
        return {"held": False, "object": None}
    print("pick: first measure", describe(m))
    if z_travel is None:
        z_travel = m["top_z"] + hover
    if robot.state()["gripper_opening_m"] < MAX_OPEN - 0.004:   # already open: save 8 steps
        robot.open_gripper(steps=8)

    off = np.zeros(2) if isinstance(offset, str) else np.asarray(offset, dtype=float)

    def plan(m):
        if yaw == "auto":
            # round things keep the current yaw (rotating costs steps and drags the gripper)
            elong = m["length"] - m["width"] > 0.02 and m["length"] > 1.3 * m["width"]
            y = near_yaw(robot, m["grasp_yaw"]) if elong else None
        else:
            y = yaw
        c = np.asarray(m["centre"], dtype=float)
        gz = grasp_z
        if gz is None:
            gz = max(m["support_z"] + 0.5 * m["height"], m["top_z"] - FINGER_LEN, m["support_z"] + 0.012)
        if auto_pinch:
            if pinned:   # keep the wall chosen first (re-choosing flipped walls and knocked a mug over)
                y = pinned[0]
                gzp = max(m["top_z"] - 0.033, m["support_z"] + 0.012)
            else:
                y, off[:], gzp = pinch_side(robot, m)
                pinned.append(y)
            gz = gzp if grasp_z is None else grasp_z
        return y, c, gz

    auto_pinch = isinstance(offset, str)   # "auto": wall pinch on the side whose hand footprint is free
    pinned = []
    y, c, gz = plan(m)
    gxy = c + off
    route = travel(robot, gxy, z_travel, yaw=y)
    if not route.get("reached"):
        print("pick: approach incomplete; not descending or closing")
        return {"held": False, "blocked": True, "object": m}
    go(robot, [gxy[0], gxy[1], m["top_z"] + hover], yaw=y, max_steps=40)
    if remeasure:
        robot.wait(3)
        for k in range(2):   # at the hover, and once more after a correction > 6 mm
            cap = min(eef(robot)[2] - 0.02, z_max if z_max is not None else np.inf)
            m2 = measure(robot, c, radius, support=support, z_max=cap, cams=cams)
            if m2 is None or abs(m2["top_z"] - m["top_z"]) > 0.03 or m2["length"] > m["length"] + 0.03:
                print("pick: re-measure", describe(m2), "- not the same object, keeping", describe(m))
                break
            print("pick: re-measure", describe(m2))
            shift = math.hypot(m2["centre"][0] - c[0], m2["centre"][1] - c[1])
            m = m2
            y, c, gz = plan(m)
            gxy = c + off
            if shift <= 0.006 or k == 1:
                break
            go(robot, [gxy[0], gxy[1], m["top_z"] + hover], yaw=y, max_steps=40)
    if m["width"] > MAX_OPEN and not np.any(off) and yaw == "auto":
        print("pick: WARNING object %.3f wide > gripper; consider a wall pinch (offset)" % m["width"])
    go(robot, [gxy[0], gxy[1], max(gz, m["top_z"] + 0.02)], yaw=y, max_steps=30, tol=0.01)
    go(robot, [gxy[0], gxy[1], gz], yaw=y, max_steps=30, tol=0.008)
    p = eef(robot)
    if p[2] > gz + 0.02 or math.hypot(p[0] - gxy[0], p[1] - gxy[1]) > 0.015:
        print("pick: BLOCKED at", np.round(p, 3), "target", np.round([gxy[0], gxy[1], gz], 3),
              "- not closing; lifting. Re-measure, change side/yaw/offset before retrying.")
        go(robot, [p[0], p[1], max(p[2] + 0.05, z_travel)], max_steps=25)
        return {"held": False, "blocked": True, "grasp": [round(float(v), 4) for v in p],
                "centre": [float(c[0]), float(c[1])], "object": m}
    robot.close_gripper(steps=close_steps)
    robot.wait(2)
    p = eef(robot)
    lift_goal = max(p[2] + lift, z_travel if lift >= 0.1 else p[2] + lift)
    lift_to(robot, lift_goal)
    lifted, contact = bool(eef(robot)[2] >= lift_goal - 0.015), bool(open_ok(robot))
    below = float(p[2] - m["support_z"])
    if open_ok(robot):
        below = held_bottom_below(robot, c - gxy, m, below)
    if contact and not lifted:
        print("pick: clearance lift incomplete; retain grasp and plan an exit before transport")
    res = {"held": contact and lifted, "contact": contact, "lifted": bool(lifted),
           "opening": round(robot.state()["gripper_opening_m"], 4),
           "grasp": [round(float(v), 4) for v in p], "centre": [float(c[0]), float(c[1])],
           "yaw": y, "bottom_below_eef": round(below, 4),
           "top_above_eef": round(float(m["top_z"] - p[2]), 4), "object": m}
    if robot.state().get("eef_quat_xyzw") is not None:
        res["eef_quat_xyzw"] = list(robot.state()["eef_quat_xyzw"])
    print("pick:", {k: v for k, v in res.items() if k != "object"})
    return res


def held_bottom_below(robot, rel, m, below):
    """Distance eef -> lowest point of the held object, measured from the agentview depth after the
    lift. An object held off-centre (wall pinch) slips and hangs tilted: in records it hung 2.5-4 cm
    lower than at the grasp, so place() stalled on the destination and carries dragged it over
    obstacles. rel = object centre - grasp (xy). Only ever increases `below` (by at most 8 cm)."""
    from library.skills.perception import points
    e = eef(robot)
    c = e[:2] + np.asarray(rel, dtype=float)
    r = 0.5 * max(m.get("width", 0.05), 0.03)
    p = points(robot, cams=("agentview",))
    d = np.hypot(p[:, 0] - c[0], p[:, 1] - c[1])
    # only above the object's old top: its support and shorter neighbours are not counted
    sel = p[(d < r) & (p[:, 2] > m["top_z"] + 0.005) & (p[:, 2] < e[2] - 0.005)]
    if len(sel) < 15:
        return below
    low = float(np.percentile(sel[:, 2], 8))   # robust to depth noise
    meas = float(e[2] - low)
    if below + 0.01 < meas < below + 0.08:
        print("pick: held object hangs %.3f below the eef (%.3f at the grasp) - using the measured value"
              % (meas, below))
        return meas
    return below


def release_and_retreat(robot, waypoints=None, retreat=0.20, open_steps=10,
                        settle_steps=8, max_steps=70, min_open=0.074):
    """At a verified supported release pose, open fully, settle, then follow measured free waypoints.
    Default exit is upward. Returned opened/retreated are motion checks, NOT object stability."""
    start = robot.state()["steps_used"]
    cap = min(int(max_steps), int(robot.state()["steps_left"]))
    def left():
        return max(0, cap - (robot.state()["steps_used"] - start))
    result = {"released_at": None, "opened": False, "retreated": False, "needs_verification": True}
    opening, settling = max(10, int(open_steps)), max(8, int(settle_steps))
    if cap < opening + settling + 10:
        print("release: insufficient release/exit reserve; retaining grasp")
        return result
    robot.open_gripper(steps=opening)
    robot.wait(steps=settling)
    if robot.state()["gripper_opening_m"] < min_open and left() >= 8 + settling + 5:
        robot.open_gripper(steps=8)
        robot.wait(steps=settling)
    if robot.state()["gripper_opening_m"] < min_open:
        print("release: fingers not fully open; inspect trapping before withdrawal")
        return result
    p = eef(robot)
    result.update(released_at=p.tolist(), opened=True)
    route = [p + [0., 0., retreat]] if waypoints is None else list(waypoints)
    if not route:
        print("release: no exit supplied; hand still near release")
        return result
    for point in route:
        if left() <= 5 or not go(robot, point, max_steps=min(30, left()-5), tol=0.01)["reached"]:
            print("release: EXIT INCOMPLETE; inspect a free route and continue withdrawal")
            return result
    robot.wait(steps=min(5, left()))
    result["retreated"] = True
    print("release: hand withdrawn; verify object stayed supported in fresh cameras")
    return result


def place(robot, xy, surface_z, hold, clearance=0.015, z_travel=None, yaw=None,
          remeasure_radius=None, hover=0.06, retreat=0.20, open_steps=10, dest=None,
          support_bounds=None, half_extent=None, retreat_waypoints=None):
    """Put the held object so that its centre lands on xy, its bottom `clearance` above surface_z.

    hold: pick()'s dict, or {"grasp": [x,y,z], "centre": [x,y], "bottom_below_eef": d}.
    dest: the destination's measure()/measure_round() dict (ALWAYS pass it): re-measured at the hover
          (at half its height, or as a circle), and xy follows its shift; a re-measure much smaller
          than dest (an object inside it) is rejected. remeasure_radius overrides the search radius.
    z_travel: carry height; default from path_top over the held object's swept footprint.
    support_bounds: ((xmin,xmax),(ymin,ymax)) rectangle inside the measured support.
    half_extent: current held footprint half-sizes in world x/y; otherwise conservatively uses length.
    retreat_waypoints: measured free absolute xyz exit path; default upward. Check opened/retreated.
    """
    off = np.asarray(hold["grasp"][:2], dtype=float) - np.asarray(hold["centre"], dtype=float)
    below = float(hold["bottom_below_eef"])
    rel_z = surface_z + below + clearance
    tgt = np.asarray(xy, dtype=float)
    if z_travel is None:
        z_travel = max(eef(robot)[2], rel_z + hover + 0.03)
        obj = hold.get("object") or {}
        r_obj = max(0.5 * obj.get("length", 0.06), 0.02)
        top = path_top(robot, eef(robot)[:2] - off, tgt, half_width=r_obj + 0.03, start_r=r_obj + 0.02)
        margin = 0.04 + (0.02 if np.hypot(*off) > 0.02 else 0.0)   # off-centre grasp: tilted, lower edge
        if top + below + margin > z_travel:
            zt = min(top + below + margin, eef(robot)[2] + 0.25)
            print("place: obstacle top %.3f under the carry line -> z_travel %.3f" % (top, zt))
            z_travel = zt
    guard = dict(hold)
    guard.setdefault("opening", robot.state()["gripper_opening_m"])
    guard.setdefault("eef_quat_xyzw", robot.state().get("eef_quat_xyzw"))
    if yaw is not None and abs((yaw-cur_yaw(robot)+math.pi) % (2*math.pi)-math.pi) > 0.1:
        print("place: rotate in free space, then re-measure load geometry before placement")
        return {"released_at": None, "blocked": True}
    high = max(z_travel, eef(robot)[2])
    route = carry(robot, [[*eef(robot)[:2], high], [*(tgt+off), high]], guard,
                  max_steps=120, tol=0.015)
    p = eef(robot)
    if not route.get("reached") or math.hypot(p[0] - tgt[0] - off[0], p[1] - tgt[1] - off[1]) > 0.03:
        print("place: CARRY STALLED at", np.round(p, 3), "- clearance or position not reached."
              " Not descending. Check collision, reach and budget before changing the route.")
        return {"released_at": None, "blocked": True, "stalled": True, "target": [float(tgt[0]), float(tgt[1])]}
    def lower(point):
        return carry(robot, [point], guard, max_steps=40, tol=0.008)["reached"]
    if not lower([*(tgt + off), rel_z + hover]):
        return {"released_at": None, "blocked": True}
    if remeasure_radius is None and dest is not None:
        remeasure_radius = min(0.12, 0.5 * max(dest["length"], dest["width"]) + 0.02)
    if remeasure_radius:
        robot.wait(3)
        held_bottom = eef(robot)[2] - below
        if dest is not None:
            held_bottom = min(held_bottom, dest["top_z"] + 0.04)
        kw = {}
        if dest is not None:
            kw = {"min_height": max(0.012, 0.5 * dest["height"]), "support": dest["support_z"]}
        ref = np.asarray(dest["centre"], dtype=float) if dest is not None else tgt.copy()
        if dest is not None and dest.get("circle_r"):
            cr = dest["circle_r"]   # round destination: circle fit ignores neighbours and occlusion
            m = measure_round(robot, ref, cr + 0.05, rmin=0.85 * cr, rmax=1.15 * cr, z_max=held_bottom - 0.01,
                              support=dest["support_z"])
            if m is not None and not m.get("circle_r"):
                m = None
        else:
            m = measure(robot, ref, remeasure_radius, z_max=held_bottom - 0.01, **kw)
        if m is not None and dest is not None and (m["height"] < 0.7 * dest["height"] - 0.005
                                                    or m["length"] < 0.7 * dest["length"] - 0.01):
            print("place: re-measure rejected (not the destination):", describe(m))
            m = None
        if m is not None:
            print("place: destination re-measure", describe(m))
            shift = np.asarray(m["centre"], dtype=float) - ref
            if 0.006 < np.hypot(*shift) < remeasure_radius + 0.03:
                print("place: destination moved by", np.round(shift, 3))
                tgt = tgt + shift
                if not lower([*(tgt + off), rel_z + hover]):
                    return {"released_at": None, "blocked": True}
    if not lower([*(tgt + off), rel_z]):
        return {"released_at": None, "blocked": True}
    p = eef(robot)
    if support_bounds is not None:
        # Bounds describe a measured support rectangle, not merely a shelf-height point.
        bounds = np.asarray(support_bounds, dtype=float).reshape(2, 2)
        obj = hold.get("object") or {}
        if half_extent is None:
            if not obj:
                print("place: footprint unknown; not releasing")
                return {"released_at": None, "blocked": True}
            half_extent = [0.5 * max(obj["length"], obj["width"])] * 2
        margin = np.asarray(half_extent, dtype=float) + 0.015
        centre = p[:2] - off
        if np.any(centre - margin < bounds[:, 0]) or np.any(centre + margin > bounds[:, 1]):
            print("place: footprint outside support bounds; not releasing")
            return {"released_at": None, "blocked": True}
    if p[2] > rel_z + 0.02 or math.hypot(p[0] - tgt[0] - off[0], p[1] - tgt[1] - off[1]) > 0.02:
        print("place: BLOCKED at", np.round(p, 3), "target", np.round([*(tgt + off), rel_z], 3),
              "- not releasing; lifted back. Re-measure support and change the approach.")
        go(robot, [p[0], p[1], p[2] + 0.04], max_steps=20)
        return {"released_at": None, "blocked": True, "target": [float(tgt[0]), float(tgt[1])]}
    res = release_and_retreat(robot, waypoints=retreat_waypoints, retreat=retreat, open_steps=open_steps)
    res["target"] = tgt.tolist()
    return res


def path_top(robot, a, b, half_width=0.06, skip=0.10, start_r=None):
    """Highest scene point in a +-half_width corridor along the held object's carry line a->b (xy),
    without the held object (disc start_r around a) and the destination (last `skip` m).
    Agentview points > 8 cm above the hand are the arm, not obstacles (the wrist camera never sees it)."""
    from library.skills.perception import points
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    L = float(np.hypot(*(b - a)))
    if L < skip + 0.02:
        return -np.inf
    u = (b - a) / L
    hz = eef(robot)[2]
    p = np.concatenate([points(robot, cams=("wrist",)),
                        points(robot, cams=("agentview",), z_max=hz + 0.08)], 0)
    s = (p[:, :2] - a) @ u
    w = np.abs((p[:, :2] - a) @ np.array([-u[1], u[0]]))
    away = np.hypot(p[:, 0] - a[0], p[:, 1] - a[1]) > (skip if start_r is None else start_r)
    sel = (s > -half_width) & (s < L - skip) & (w < half_width) & away
    if not np.any(sel):
        return -np.inf
    top = float(p[sel, 2].max())
    return top + 0.03 if top > hz + 0.07 else top   # may be cut at the cap: something taller is there


def pinch_side(robot, m, hand_half=0.105, hand_thick=0.03, depth=0.033):
    """Wall to pinch on an object wider than the gripper: tries the +-y walls (yaw 0) and +-x walls
    (yaw pi/2); the hand body (+-hand_half along the closing direction, from ~3 cm above the fingertips)
    and the outer finger must clear every neighbour. Returns (yaw, offset, grasp_z), least rotation first."""
    from library.skills.perception import points
    c = np.asarray(m["centre"], dtype=float)
    r = 0.5 * max(m["width"], m["length"])
    gz = max(m["top_z"] - depth, m["support_z"] + 0.012)
    p = points(robot)
    p = p[(np.abs(p[:, 0] - c[0]) < 0.3) & (np.abs(p[:, 1] - c[1]) < 0.3) & (p[:, 2] > m["support_z"] + 0.01)]
    p = p[np.hypot(p[:, 0] - c[0], p[:, 1] - c[1]) > r + 0.015]       # drop the object itself
    y0 = cur_yaw(robot)
    best = None
    for yaw, d in ((0.0, (0, 1)), (0.0, (0, -1)), (math.pi / 2, (1, 0)), (math.pi / 2, (-1, 0))):
        d = np.asarray(d, dtype=float)
        g = c + d * (r - 0.012)
        a = (p[:, :2] - g) @ d                    # along the closing direction
        b = (p[:, :2] - g) @ np.array([-d[1], d[0]])
        hand = p[(np.abs(a) < hand_half) & (np.abs(b) < hand_thick)]
        hand_top = float(hand[:, 2].max()) if len(hand) else m["support_z"]
        fing = p[(np.abs(a - 0.02) < 0.015) & (np.abs(b) < 0.015)]
        fing_top = float(fing[:, 2].max()) if len(fing) else m["support_z"]
        blocked = hand_top > gz + 0.03 or fing_top > gz - 0.005
        rot = abs((near_yaw(robot, yaw) - y0))
        score = (1 if blocked else 0, round(rot, 1), max(hand_top, fing_top))
        print("pinch_side: wall %s yaw %.2f hand_top %.3f finger_top %.3f%s" %
              (np.round(d, 0), yaw, hand_top, fing_top, " BLOCKED" if blocked else ""))
        if best is None or score < best[0]:
            best = (score, near_yaw(robot, yaw), (float(d[0] * (r - 0.012)), float(d[1] * (r - 0.012))))
    print("pinch_side: chose yaw %.2f offset %s grasp_z %.3f" % (best[1], np.round(best[2], 3), gz))
    return best[1], best[2], gz
