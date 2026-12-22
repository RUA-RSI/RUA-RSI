"""Perception skills: find the die and the plate stacks with the calibrated cameras, point the wrist camera."""
import math
import numpy as np
from library.skills.vision import (red_mask, table_mask, green_mask, components, plane_points, square_yaw,
                                   euler_to_R, R_to_euler, rgb_int)


def find_die_side(robot, die_size=0.08):
    """Locate the die (largest red blob) in the side image. Projects the blob onto the plane z = die_size (top face)
    and removes the front-face part (which projects beyond the top face, toward the camera).
    Returns {"found", "xy", "pixel", "n_px"}; xy good to ~1-2 cm (refine with refine_die_wrist).
    Fails: no red blob (die hidden by the arm -> go_home first)."""
    o = robot.observe()
    cam = o["cameras"]["side"]
    comps = components(red_mask(cam["rgb"]), min_px=150)
    if not comps:
        return {"found": False}
    c = comps[0]
    xy = plane_points(cam["calib"], c["us"], c["vs"], die_size)
    cpos = np.array(cam["calib"]["pos"][:2])
    # top-face points are those whose distance from the camera foot is within die_size of the farthest
    d = np.linalg.norm(xy - cpos, axis=1)
    top = xy[d >= d.max() - die_size * 1.0]
    ctr = top.mean(axis=0)
    return {"found": True, "xy": [round(float(ctr[0]), 4), round(float(ctr[1]), 4)],
            "pixel": [round(c["u"]), round(c["v"])], "n_px": c["n"]}


def count_pips(img, comp, dist_m, pip_d_m=0.015, fx=680.0):
    """Count dark pips inside the red blob `comp` of the image. Returns (count, list of pip pixel centres)."""
    us, vs = comp["us"], comp["vs"]
    u0, u1, v0, v1 = us.min(), us.max(), vs.min(), vs.max()
    pad_u, pad_v = 0.06 * (u1 - u0), 0.06 * (v1 - v0)
    a = rgb_int(img)[int(v0 + pad_v):int(v1 - pad_v) + 1, int(u0 + pad_u):int(u1 - pad_u) + 1]
    dark = a.max(axis=2) < 90
    exp_area = math.pi * (pip_d_m * fx / dist_m / 2) ** 2
    pips = []
    for k in components(dark, min_px=max(6, int(0.25 * exp_area)), step=1):
        if k["n"] <= 3.0 * exp_area:
            pips.append([round(k["u"] + u0 + pad_u), round(k["v"] + v0 + pad_v)])
    return len(pips), pips


def _measure_die_wrist(robot, die_size):
    o = robot.observe()
    cam = o["cameras"]["wrist"]
    comps = components(red_mask(cam["rgb"]), min_px=300)
    if not comps:
        return {"found": False, "tool_pos": o["state"]["eef_pos"]}
    c = comps[0]
    xy = plane_points(cam["calib"], c["us"], c["vs"], die_size)
    yw, ext = square_yaw(xy)
    cs, sn = math.cos(yw), math.sin(yw)
    Rm = np.array([[cs, -sn], [sn, cs]])
    p = xy @ Rm
    ctr = Rm @ ((p.max(0) + p.min(0)) / 2)
    dist = float(cam["calib"]["pos"][2] - die_size)
    n_all, pips = count_pips(cam["rgb"], c, dist, fx=cam["calib"]["fx"])
    inside = []
    if pips:
        pq = plane_points(cam["calib"], [q[0] for q in pips], [q[1] for q in pips], die_size)
        loc = (pq - ctr) @ Rm
        inside = [q for q, l in zip(pips, loc) if abs(l[0]) < 0.4 * die_size and abs(l[1]) < 0.4 * die_size]
    return {"found": True, "xy": [round(float(ctr[0]), 4), round(float(ctr[1]), 4)], "yaw": round(float(yw), 3),
            "sides_m": [round(float(e), 3) for e in ext], "top_pips": len(inside), "dark_blobs": n_all,
            "pip_px": inside, "blob_px": c["n"], "tool_pos": o["state"]["eef_pos"]}


def refine_die_wrist(robot, die_xy, die_size=0.08, cam_height=0.30, yaw=None):
    """Put the wrist camera cam_height above the die top, looking straight down (look_at; the hand is tilted
    ~24 deg), measure, and if the die is more than 1.5 cm off the look point, look again from above the measured xy.
    From the wrist image: red blob projected on z = die_size gives centre, yaw (face rotation in [0, pi/2)) and side
    lengths; dark blobs inside the top square give the pip count of the top face.
    Returns {"found", "xy", "yaw", "sides_m", "top_pips", "dark_blobs", "pip_px", "tool_pos", "looks"}. Ends at rest above the die.
    Check: sides_m both ~die_size (larger/unequal: die tilted or on an edge); top_pips equals what YOU count in the
    wrist image (dark_blobs > top_pips means side-face pips or shadows were seen and dropped).
    Fails: die out of view -> found False (go_home, find_die_side, retry); pip count wrong under glare -> trust your eyes."""
    res = {"found": False}
    for look in range(3):
        lk = look_at(robot, [die_xy[0], die_xy[1], die_size + cam_height], [die_xy[0], die_xy[1], die_size])
        if not lk["ok"]:
            robot.move_to([die_xy[0], die_xy[1], die_size + cam_height], yaw=yaw)
        robot.wait(3)
        res = _measure_die_wrist(robot, die_size)
        res["looks"] = look + 1
        if not res["found"]:
            return res
        off = math.hypot(res["xy"][0] - die_xy[0], res["xy"][1] - die_xy[1])
        die_xy = res["xy"]
        if off < 0.015:
            break
    return res


def find_stacks(robot, min_px=4000, top_z=0.03, min_radius_m=0.08):
    """Find plate stacks in the side image: large blobs that are neither table, red die, nor green gripper.
    Run with the arm at home (out of the work area). Returns {"stacks": [{"xy", "radius_m", "pixel", "n_px",
    "mean_rgb"}]} with xy on the plane z = top_z (stack top; the stack height is not known yet).
    Fails: shadows or a dark table region merged into a blob (check the count against the image);
    two touching stacks merged into one (radius_m much larger than ~0.12).
    Blobs smaller than min_radius_m (a plate is ~0.115) or reddish (the die's shaded side faces) go to "rejected"."""
    o = robot.observe()
    cam = o["cameras"]["side"]
    img = cam["rgb"]
    m = ~table_mask(img) & ~red_mask(img) & ~green_mask(img)
    m[:12, :] = False
    stacks, rejected = [], []
    for c in components(m, min_px=min_px, step=3):
        xy = plane_points(cam["calib"], c["us"], c["vs"], top_z)
        ctr = (xy.max(0) + xy.min(0)) / 2
        r = float(np.max(xy.max(0) - xy.min(0)) / 2)
        col = rgb_int(img)[c["vs"], c["us"]].mean(axis=0)
        s = {"xy": [round(float(ctr[0]), 3), round(float(ctr[1]), 3)], "radius_m": round(r, 3),
             "pixel": [round(c["u"]), round(c["v"])], "n_px": c["n"],
             "mean_rgb": [int(x) for x in col], "maybe_merged": r > 0.14}
        reddish = col[0] > 1.6 * col[1] and col[0] > 1.6 * col[2]
        (rejected if (r < min_radius_m or reddish) else stacks).append(s)
    return {"stacks": stacks, "rejected": rejected}


def look_at(robot, eye, target, finger_len=0.20, min_finger_z=0.04, up=None, avoid=None):
    """Move the hand (any orientation, robot.move_pose) so the wrist camera sits at `eye` and looks at `target`
    with image-up roughly world-up. Tries several rolls about the optical axis; skips poses that put the
    fingertips below min_finger_z. Returns {"ok", "roll_deg", "result", "cam_pos"}; ends at rest.
    avoid: optional list of (x, y, r, top_z): the fingertips must stay outside radius r of (x, y) or 4 cm above top_z.
    Use it to view the side of a plate stack (count the plates) or the side faces of the die.
    Fails: all candidate poses rejected/unreachable -> ok False (try another eye)."""
    o = robot.observe()
    st = o["state"]
    fp = st["flange_pose"]
    Rf = euler_to_R(*fp[3:])
    pf = np.array(fp[:3])
    cal = o["cameras"]["wrist"]["calib"]
    Rc = np.array(cal["rot"], float)
    pc = np.array(cal["pos"], float)
    Mr = Rf.T @ Rc
    Mp = Rf.T @ (pc - pf)
    eye = np.array(eye, float)
    z = -(np.array(target, float) - eye)
    z /= np.linalg.norm(z)
    up = np.array(up if up is not None else [0.0, 0.0, 1.0], float)
    if abs(up.dot(z)) > 0.95:  # looking straight down: image-up toward the robot base
        up = np.array([-1.0, 0.0, 0.0])
    y = up - up.dot(z) * z
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    for roll in (0, 20, -20, 40, -40, 60, -60, 90, -90, 120, -120):
        a = math.radians(roll)
        xr = math.cos(a) * x + math.sin(a) * y
        yr = -math.sin(a) * x + math.cos(a) * y
        Rc2 = np.stack([xr, yr, z], axis=1)
        Rf2 = Rc2 @ Mr.T
        pf2 = eye - Rf2 @ Mp
        tip = pf2 + Rf2[:, 2] * finger_len
        if tip[2] < min_finger_z or pf2[2] < 0.12:
            continue
        bad = False
        for (ax, ay, ar, az) in (avoid or []):
            if math.hypot(tip[0] - ax, tip[1] - ay) < ar and tip[2] < az + 0.04:
                bad = True
        if bad:
            continue
        r = robot.move_pose([*map(float, pf2), *R_to_euler(Rf2)])
        if (r.get("ok") or r.get("reached")) and not r.get("rejected"):
            c = robot.observe()["cameras"]["wrist"]["calib"]["pos"]
            return {"ok": True, "roll_deg": roll, "result": {k: r[k] for k in r if k != "eef_pos"},
                    "cam_pos": [round(float(v), 3) for v in c]}
    return {"ok": False}


def view_stack(robot, stack_xy, radius=0.115, dist=0.25, eye_z=0.20, top_z=0.08, azimuths_deg=(180, 150, 210, 120, 240, 90, 270)):
    """Look at the side of a plate stack with the wrist camera from about `dist` beyond its rim, eye at eye_z,
    so the plate edges are seen nearly side-on and can be counted. azimuth = direction from the stack to the eye
    (180 = toward the robot base). Returns look_at's dict plus "azimuth_deg". Ends at rest.
    Before the next motion that is not another look_at, go to a safe height (go_home)."""
    for az in azimuths_deg:
        a = math.radians(az)
        eye = [stack_xy[0] + (radius + dist) * math.cos(a), stack_xy[1] + (radius + dist) * math.sin(a), eye_z]
        if not (0.2 < eye[0] < 0.8 and -0.6 < eye[1] < 0.6):
            continue
        tgt = [stack_xy[0] + radius * 0.7 * math.cos(a), stack_xy[1] + radius * 0.7 * math.sin(a), 0.015]
        r = look_at(robot, eye, tgt, avoid=[(stack_xy[0], stack_xy[1], radius + 0.03, top_z)])
        if r["ok"]:
            r["azimuth_deg"] = az
            return r
    return {"ok": False}
