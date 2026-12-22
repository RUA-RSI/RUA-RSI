"""Small geometry / image helpers shared by the skills (numpy + math only)."""
import math
import numpy as np


def calib_of(obs, cam):
    """The calib dict of camera `cam` from an observe() result."""
    return obs["cameras"][cam]["calib"]


def pixel_ray(calib, u, v):
    """(origin, unit direction) in the base frame of the ray through pixel (u, v). MuJoCo convention:
    camera looks along its -z, +y is image up."""
    R = np.array(calib["rot"], float)
    p = np.array(calib["pos"], float)
    d = np.array([(u - calib["cx"]) / calib["fx"], -(v - calib["cy"]) / calib["fy"], -1.0])
    d = R @ d
    return p, d / np.linalg.norm(d)


def project(calib, xyz):
    """Base-frame point -> (u, v) pixel for this calib (no distortion)."""
    R = np.array(calib["rot"], float)
    q = R.T @ (np.asarray(xyz, float) - np.array(calib["pos"], float))
    return calib["cx"] + calib["fx"] * q[0] / -q[2], calib["cy"] - calib["fy"] * q[1] / -q[2]


def ray_plane_z(calib, u, v, z):
    o, d = pixel_ray(calib, u, v)
    t = (z - o[2]) / d[2]
    return o + t * d


def triangulate(o1, d1, o2, d2):
    """Closest point between two rays: (midpoint xyz, gap_m)."""
    w = o1 - o2
    a, b, c = d1 @ d1, d1 @ d2, d2 @ d2
    d, e = d1 @ w, d2 @ w
    den = a * c - b * b
    if abs(den) < 1e-9:
        return None, 1e9
    s = (b * e - c * d) / den
    t = (a * e - b * d) / den
    p1, p2 = o1 + s * d1, o2 + t * d2
    return (p1 + p2) / 2, float(np.linalg.norm(p1 - p2))


def hsv(rgb):
    """uint8 HxWx3 -> float h (deg 0..360), s (0..1), v (0..1)."""
    x = rgb.astype(np.float32) / 255.0
    mx, mn = x.max(-1), x.min(-1)
    d = mx - mn + 1e-6
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) * 60.0
    s = np.where(mx > 0, (mx - mn) / (mx + 1e-6), 0)
    return h, s, mx


def mask_color(rgb, name):
    """Boolean mask for a named colour class: 'orange' (plate), 'blue' (dark blue plate), 'bread' (crust+crumb),
    'crust', 'teal' (toaster), 'green' (finger pads), 'yellow' (finger mounts)."""
    h, s, v = hsv(rgb)
    if name == "orange":      # saturated red-orange, darker/redder than bread crust
        return (h < 28) & (s > 0.55) & (v > 0.35)
    if name == "blue":        # dark desaturated blue
        return (h > 180) & (h < 230) & (s > 0.35) & (v < 0.55) & (v > 0.12)
    if name == "crust":
        return (h > 15) & (h < 40) & (s > 0.45) & (v > 0.6)
    if name == "bread":
        return (h > 15) & (h < 45) & (s > 0.25) & (v > 0.55)
    if name == "teal":
        return (h > 165) & (h < 200) & (s > 0.3) & (v > 0.45)
    if name == "green":
        return (h > 85) & (h < 150) & (s > 0.4) & (v > 0.3)
    if name == "yellow":
        return (h > 45) & (h < 70) & (s > 0.5) & (v > 0.5)
    raise ValueError(name)


def blobs(mask, min_px=30):
    """Connected components (4-neighbour) of a bool mask, largest first: list of dicts
    {n, u, v (centroid), umin, umax, vmin, vmax}. Pure numpy/python flood fill on a downsampled grid."""
    H, W = mask.shape
    lab = np.zeros((H, W), np.int32)
    out = []
    cur = 0
    ys, xs = np.nonzero(mask)
    for y0, x0 in zip(ys, xs):
        if lab[y0, x0]:
            continue
        cur += 1
        stack = [(y0, x0)]
        lab[y0, x0] = cur
        pts = []
        while stack:
            y, x = stack.pop()
            pts.append((y, x))
            for yy, xx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if 0 <= yy < H and 0 <= xx < W and mask[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = cur
                    stack.append((yy, xx))
        if len(pts) >= min_px:
            p = np.array(pts)
            out.append({"n": len(pts), "u": float(p[:, 1].mean()), "v": float(p[:, 0].mean()),
                        "umin": int(p[:, 1].min()), "umax": int(p[:, 1].max()),
                        "vmin": int(p[:, 0].min()), "vmax": int(p[:, 0].max())})
    out.sort(key=lambda b: -b["n"])
    return out


def rot_to_euler_xyz(R):
    """Rotation matrix -> extrinsic xyz Euler (rx, ry, rz), R = Rz(rz) Ry(ry) Rx(rx)."""
    ry = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    rx = math.atan2(R[2, 1], R[2, 2])
    rz = math.atan2(R[1, 0], R[0, 0])
    return rx, ry, rz


def euler_xyz_to_rot(rx, ry, rz):
    cx, sx, cy, sy, cz, sz = math.cos(rx), math.sin(rx), math.cos(ry), math.sin(ry), math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def rest(robot, steps=3):
    robot.wait(steps)
    return robot.state()


def wrist_look_xy(robot):
    """Horizontal unit direction (x, y) the wrist camera currently looks along (from observe()'s wrist calib)."""
    R = np.array(robot.observe()["cameras"]["wrist"]["calib"]["rot"], float)
    d = -R[:, 2][:2]
    return d / (np.linalg.norm(d) + 1e-9)


def face_wrist(robot, want_xy):
    """Yaw and yaw + pi are the same grasp, and the station's IK may pick either hand orientation (it depends on the
    joints before the move): the wrist camera then sits on the other side of the hand and looks the other way.
    If the wrist camera's horizontal look direction points away from want_xy (e.g. (0, 1) = toward +y), rotate the
    hand by pi about the vertical tool axis (move_joints with joint 7 +- pi; the tool point stays put).
    Returns {"flipped": bool, "look_xy": [..], "ok": bool (camera now looks within 90 deg of want_xy)}."""
    want = np.asarray(want_xy, float)
    d = wrist_look_xy(robot)
    if float(d @ want) >= 0:
        return {"flipped": False, "look_xy": [round(float(v), 3) for v in d], "ok": True}
    q = list(robot.state()["joints"])
    q7 = q[6] + math.pi if q[6] < 0 else q[6] - math.pi     # joint 7 turns the hand about the vertical tool axis
    if abs(q7) > 2.9:
        return {"flipped": False, "look_xy": [round(float(v), 3) for v in d], "ok": False, "why": "joint 7 limit"}
    q[6] = q7
    robot.move_joints(q)
    rest(robot)
    d = wrist_look_xy(robot)
    return {"flipped": True, "look_xy": [round(float(v), 3) for v in d], "ok": bool(float(d @ want) >= 0)}
