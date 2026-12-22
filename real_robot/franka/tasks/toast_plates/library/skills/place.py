"""Lay a held upright slice down flat on a plate, and finish."""
import math
import numpy as np
from library.skills.util import rest, euler_xyz_to_rot, rot_to_euler_xyz


def tilt_tool(robot, alpha, tcp_offset=0.2):
    """Tilt the hand by alpha (rad) about the base y axis keeping the tool point fixed (move_pose).
    alpha > 0 swings the fingertips (and a hanging slice's bottom) toward -x. Returns the move_pose result."""
    st = robot.state()
    fp = st["flange_pose"]
    R0 = euler_xyz_to_rot(*fp[3:6])
    tool = np.array(st["eef_pos"], float)
    c, s = math.cos(alpha), math.sin(alpha)
    Ry = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    R1 = Ry @ R0
    # tool point = flange + R[:, 2] * L ; measure L from the current pose so the true offset is used
    L = float(np.dot(tool - np.array(fp[:3]), R0[:, 2]))
    f1 = tool - R1[:, 2] * L
    return robot.move_pose(list(f1) + list(rot_to_euler_xyz(R1)))


def place_slice(robot, plate_xy, hang_m, plate_floor_z=0.005, tilt_deg=25.0, clearance=0.012, travel_z=0.30,
                fall_dir=-1.0, _last_try=False):
    """Put the held slice on the plate at plate_xy so that it ends lying flat, roughly centred.
    hang_m = distance from the tool point down to the slice's bottom edge while held (slice height - pinch depth).
    The slice falls over its bottom edge: we tilt the hand so the bottom leads by tilt_deg, place the bottom at
    plate_centre - fall_dir * hang/2 in x (fall_dir=-1: it falls toward -x, i.e. toward the robot), lower to
    `clearance` above the floor, open, rise.
    Returns {"ok" (released), "drop_xyz", "move": move result, "eef_pos"}. Ends at rest at travel_z, pointing down.
    Fails: IK rejects the tilted pose or its descent (far / sideways plates) -> it drops untilted at the centre (slice may then fall either way);
    hang_m too small -> slice hits the plate early (reach error), too large -> drops from higher (may bounce)."""
    px, py = plate_xy
    # bottom swings toward -x for alpha>0 and then the slice falls toward +x. We want fall toward fall_dir.
    alpha = math.radians(tilt_deg) * (-1.0 if fall_dir < 0 else 1.0)
    # bottom offset relative to tool after tilt: (-sin(alpha) * hang, 0, -cos(alpha) * hang)
    bx = px - fall_dir * 0.5 * hang_m * 0.9
    tx = bx + math.sin(alpha) * hang_m
    tz = plate_floor_z + clearance + math.cos(alpha) * hang_m
    robot.move_to([tx, py, travel_z], yaw=0.0, max_steps=300)
    rest(robot)
    t = tilt_tool(robot, alpha)
    rejected = isinstance(t, dict) and t.get("rejected")
    if rejected:
        tz = plate_floor_z + clearance + hang_m
        tx = px
        robot.move_to([tx, py, travel_z], yaw=0.0)
    # go down vertically keeping orientation: small move_pose steps
    st = robot.state()
    fp = list(st["flange_pose"])
    dz = tz - st["eef_pos"][2]
    dx = tx - st["eef_pos"][0]
    n = max(1, int(abs(dz) / 0.04) + 1)
    m = None
    descent_failed = False
    for i in range(1, n + 1):
        f = list(fp)
        f[0] += dx * i / n
        f[2] += dz * i / n
        m = robot.move_pose(f)
        if isinstance(m, dict) and (m.get("rejected") or m.get("ok") is False or m.get("error_m", 0) > 0.02):
            descent_failed = True
            break
    if descent_failed and not _last_try:
        # try tilting the other way (falls toward +x) before giving up on the tilt
        robot.move_to([px, py, travel_z], yaw=0.0, max_steps=300)
        return place_slice(robot, plate_xy, hang_m, plate_floor_z, tilt_deg, clearance, travel_z, -fall_dir, True)
    if descent_failed:
        # the tilted pose is not reachable here: go back up, untilt, lower straight down at the plate centre
        robot.move_to([px, py, travel_z], yaw=0.0, max_steps=300)
        robot.move_to([px, py, plate_floor_z + clearance + hang_m], yaw=0.0, max_steps=200, segment_m=0.03)
    rest(robot)
    drop = robot.state()["eef_pos"]
    robot.open_gripper()
    rest(robot, 10)
    st = robot.state()
    fp = list(st["flange_pose"])
    fp[2] += 0.10
    robot.move_pose(fp)
    robot.move_to([robot.state()["eef_pos"][0], py, travel_z], yaw=0.0)
    rest(robot)
    return {"ok": True, "drop_xyz": [round(v, 4) for v in drop], "tilt_rejected": bool(rejected or descent_failed), "fall_dir": fall_dir,
            "move": m, "eef_pos": robot.state()["eef_pos"]}


def _pose_for(R0, tool_xyz, alpha, L):
    """Flange pose [x, y, z, rx, ry, rz] that puts the tool point at tool_xyz with the hand R0 turned by alpha about
    base y (alpha > 0 swings the fingertips toward -x)."""
    c, s = math.cos(alpha), math.sin(alpha)
    R1 = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ R0
    f = np.asarray(tool_xyz, float) - R1[:, 2] * L
    return list(f) + list(rot_to_euler_xyz(R1))


def _hand_points(R1, tool, L):
    """Sample points on the tilted hand: tool point, finger mid, flange, and the hand's two ends along the closing axis."""
    z = R1[:, 2]
    x = R1[:, 0]
    f = tool - z * L
    pts = [tool, tool - z * 0.5 * L, f, f + z * 0.06 + x * 0.10, f + z * 0.06 - x * 0.10]
    return pts


def _in_box(p, box):
    return all(box[i][0] <= p[i] <= box[i][1] for i in range(3))


def choose_fall_dir(plate_xy, hang_m, keepout, slice_h=0.09, bottom_extra=0.01, max_tilt_deg=55.0, L=0.2):
    """Safe tilt (deg) for fall_dir -1 and +1: the largest arc angle whose sampled hand points stay out of the keep-out
    box (the toaster with the slice still in it). Returns (best_dir, {-1: deg, +1: deg}). Prefers -1 (toward the
    robot, always reachable) when it allows >= 40 deg."""
    px, py = plate_xy
    safe = {}
    for fd in (-1.0, 1.0):
        bx = px - fd * (0.5 * slice_h + bottom_extra)
        B = np.array([bx, py, 0.01])
        ok = 0.0
        for k in range(1, 12):
            a = math.radians(max_tilt_deg) * k / 11
            tool = B + hang_m * np.array([fd * math.sin(a), 0.0, math.cos(a)])
            al = fd * a
            c, s = math.cos(al), math.sin(al)
            R1 = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ np.diag([1.0, -1.0, -1.0])
            if any(_in_box(q, keepout) for q in _hand_points(R1, tool, L)):
                break
            ok = math.degrees(a)
        safe[fd] = ok
    if safe[-1.0] >= 40.0 or safe[-1.0] >= safe[1.0]:
        return -1.0, safe
    return 1.0, safe


def lay_slice(robot, plate_xy, hang_m, fall_dir=None, plate_floor_z=0.004, clearance=0.006, max_tilt_deg=55.0,
              n_arc=6, travel_z=0.30, slice_h=0.09, bottom_extra=0.01,
              keepout=((0.38, 0.56), (-0.10, 0.13), (0.0, 0.20)), _tried=False):
    """Lay a held upright slice flat on the plate by HINGING it over its bottom edge (deterministic fall direction).
    hang_m = tool point to slice bottom while held (slice height - pinch depth; from pick_slice's z_grasp and the
    measured z_top). The bottom edge is put at B = plate centre - fall_dir * (slice_h/2 + bottom_extra) (x; in the world
    the slice ends ~2.5 cm short of a pure hinge, bottom_extra=1 cm compensates part of it), `clearance` above the
    floor; then the hand is turned about base y in n_arc steps (up to max_tilt_deg) with the tool point moving on a
    circle of radius hang_m around B, so the slice rotates about its bottom edge toward fall_dir (fall_dir=-1: toward
    -x, i.e. toward the robot); then the gripper opens and the slice falls the rest of the way, ending ~centred.
    If a tilted pose is rejected / not reached (far plates), it releases at the last reached angle (`tilt_deg`) and,
    if not even 15 deg was reached, tries fall_dir=+1 once, then falls back to place_slice.
    fall_dir=None chooses it (choose_fall_dir): the tilted hand must stay out of `keepout` (x, y, z ranges: the toaster
    and the slice still standing in it); the arc is also cut where it would enter the box.
    Returns {"ok", "tilt_deg", "fall_dir", "safe_deg", "bottom_xyz", "eef_pos", "fallback"}. Ends at rest at travel_z, pointing
    down, gripper open. Check in the side image that the slice lies inside the plate outline."""
    px, py = plate_xy
    safe = None
    if fall_dir is None:
        fall_dir, safe = choose_fall_dir(plate_xy, hang_m, keepout, slice_h, bottom_extra, max_tilt_deg)
        max_tilt_deg = max(15.0, min(max_tilt_deg, safe[fall_dir]))
    bx = px - fall_dir * (0.5 * slice_h + bottom_extra)
    bz = plate_floor_z + clearance
    robot.move_to([bx, py, travel_z], yaw=0.0, max_steps=300)
    robot.move_to([bx, py, bz + hang_m + 0.03], yaw=0.0, max_steps=300, segment_m=0.03)
    robot.move_to([bx, py, bz + hang_m], yaw=0.0, max_steps=150)
    rest(robot)
    st = robot.state()
    fp = st["flange_pose"]
    R0 = euler_xyz_to_rot(*fp[3:6])
    tool = np.array(st["eef_pos"], float)
    L = float(np.dot(tool - np.array(fp[:3]), R0[:, 2]))
    B = np.array([bx, tool[1], tool[2] - hang_m])
    reached = 0.0
    for k in range(1, n_arc + 1):
        a = math.radians(max_tilt_deg) * k / n_arc          # slice angle from vertical toward fall_dir
        tool_k = B + hang_m * np.array([fall_dir * math.sin(a), 0.0, math.cos(a)])
        alpha = fall_dir * a                                  # fingertips swing opposite to fall_dir... see below
        # tips must point from the tool to B: direction (-fall_dir sin a, 0, -cos a) = Ry(alpha) (0,0,-1) with
        # Ry(alpha)(0,0,-1) = (-sin alpha, 0, -cos alpha)  ->  alpha = fall_dir * a
        m = robot.move_pose(_pose_for(R0, tool_k, alpha, L))
        bad = isinstance(m, dict) and (m.get("rejected") or m.get("ok") is False or m.get("error_m", 0) > 0.015)
        if bad:
            break
        reached = math.degrees(a)
    rest(robot)
    if reached < 15.0:
        robot.move_to([bx, py, travel_z], yaw=0.0, max_steps=300)
        if not _tried:
            return lay_slice(robot, plate_xy, hang_m, -fall_dir, plate_floor_z, clearance, 55.0, n_arc, travel_z,
                             slice_h, bottom_extra, keepout, True)
        r = place_slice(robot, plate_xy, hang_m)
        r["fallback"] = "place_slice"
        return r
    robot.open_gripper()
    rest(robot, 10)
    st = robot.state()
    fp = list(st["flange_pose"])
    fp[2] += 0.08
    robot.move_pose(fp)
    e = robot.state()["eef_pos"]
    robot.move_to([e[0], e[1], travel_z], yaw=0.0, max_steps=300)
    rest(robot)
    return {"ok": True, "tilt_deg": round(reached, 1), "fall_dir": fall_dir, "safe_deg": safe,
            "bottom_xyz": [round(float(v), 4) for v in B], "eef_pos": robot.state()["eef_pos"], "fallback": None}


def finish(robot):
    """Open the gripper and return to the home posture. Returns robot.state()."""
    robot.open_gripper()
    s = robot.state()
    if s["eef_pos"][2] < 0.25:
        robot.move_delta([0, 0, 0.25 - s["eef_pos"][2]])
    robot.go_home()
    return rest(robot)
