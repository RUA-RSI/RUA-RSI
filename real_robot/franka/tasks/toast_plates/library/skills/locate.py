"""Find plates (side camera, colour + table plane) and the bread slices in the toaster (side + wrist rays)."""
import numpy as np
from library.skills.util import mask_color, blobs, calib_of, project, ray_plane_z, rest, face_wrist


def locate_plates(robot, plate_z=0.01, exclude_xy=(0.48, 0.01), exclude_r=0.11, min_px=400):
    """Find the orange and the dark-blue plate in the side image. Each plate = largest blob of its colour whose
    table-plane position is farther than exclude_r from exclude_xy (the toaster / bread). Centre = blob centroid
    projected on the plane z = plate_z; diameter from the blob's width in pixels.
    Returns {"orange": {"xy", "px", "n_px", "diam_m"} or None, "blue": {...} or None}.
    Fails: arm occluding a plate (park the arm at home first), plate partly out of view, lighting shifts colours
    (check n_px: a full 15 cm plate is a few thousand pixels)."""
    obs = robot.observe()
    rgb = obs["cameras"]["side"]["rgb"]
    out = {}
    for name in ("orange", "blue"):
        best = None
        m = mask_color(rgb, name)
        # downsample by 2 for speed
        small = m[::2, ::2]
        for b in blobs(small, min_px=min_px // 4):
            u, v = 2 * b["u"], 2 * b["v"]
            p = robot.pixel_to_plane("side", u, v, plate_z)
            if np.hypot(p[0] - exclude_xy[0], p[1] - exclude_xy[1]) < exclude_r:
                continue
            pl = robot.pixel_to_plane("side", 2 * b["umin"], v, plate_z)
            pr = robot.pixel_to_plane("side", 2 * b["umax"], v, plate_z)
            best = {"xy": [round(float(p[0]), 4), round(float(p[1]), 4)], "px": [round(u, 1), round(v, 1)],
                    "n_px": 4 * b["n"], "diam_m": round(float(abs(pr[1] - pl[1])), 3)}
            break
        out[name] = best
    return out


def _bands(col_mask_rows, min_len=3):
    """Runs of True in a 1-D bool array -> list of (start, end)."""
    runs, s = [], None
    for i, x in enumerate(col_mask_rows):
        if x and s is None:
            s = i
        if not x and s is not None:
            if i - s >= min_len:
                runs.append((s, i - 1))
            s = None
    if s is not None and len(col_mask_rows) - s >= min_len:
        runs.append((s, len(col_mask_rows) - 1))
    return runs


def side_slice_edges(robot, toaster_xy=(0.48, 0.012), half_width_y=0.03, z_range=(0.06, 0.26)):
    """Side image: rows of the top edges of the bread slices in the columns over the toaster centre.
    A slice's top edge = first row of a crust/bread run (scanning down) in each column; runs are clustered.
    Returns {"u_cols": [...], "tops_v": [v_back, v_front, ...] (ascending v), "u_span": [umin, umax] of bread}."""
    obs = robot.observe()
    rgb = obs["cameras"]["side"]["rgb"]
    m = mask_color(rgb, "bread") | mask_color(rgb, "crust")
    x0, y0 = toaster_xy
    ua = robot.world_to_pixel("side", [x0, y0 - half_width_y, 0.15])[0]
    ub = robot.world_to_pixel("side", [x0, y0 + half_width_y, 0.15])[0]
    vtop = int(max(0, robot.world_to_pixel("side", [x0 - 0.06, y0, z_range[1]])[1]))
    vbot = int(min(539, robot.world_to_pixel("side", [x0 + 0.05, y0, z_range[0]])[1]))
    cols = list(range(int(min(ua, ub)), int(max(ua, ub)) + 1, 3))
    starts = []
    for u in cols:
        col = m[vtop:vbot, u]
        # a slice face: run of bread pixels; new slice where a crust run starts after a gap or after crumb
        crust = mask_color(rgb[vtop:vbot, u:u + 1], "crust")[:, 0]
        runs = _bands(crust, 2)
        starts.append([vtop + r[0] for r in runs])
    # cluster run starts across columns
    allv = sorted(v for s in starts for v in s)
    clusters = []
    for v in allv:
        if clusters and v - clusters[-1][-1] <= 6:
            clusters[-1].append(v)
        else:
            clusters.append([v])
    clusters = [c for c in clusters if len(c) >= max(3, len(cols) // 4)]
    tops = [float(np.median(c)) for c in clusters]
    ys, xs = np.nonzero(m[vtop:vbot, :])
    span = [int(xs.min()), int(xs.max())] if len(xs) else None
    return {"u_center": float((ua + ub) / 2), "tops_v": tops, "u_span": span, "n_cols": len(cols)}


def locate_slices2(robot, toaster_xy=(0.48, 0.012), z_guess=0.16, z_range=(0.09, 0.26), y_far=None, expect=2,
                   merge_px=36):
    """Measure the two upright slices with the WRIST camera only (its pose comes from the encoders, ~3 mm; the
    side camera is not needed):
      view A (yaw 0, tool at toaster + (0, -0.06, 0.33)): the slices are two strips seen from above; each strip's
        column centre -> its x (insensitive to the unknown height);
      view C (yaw 0, tool at toaster + (0, -0.10, 0.33), looking along the slices toward +y): for each slice scan z
        downward at its far (+y) end y_far (-4..-10 mm; y_far from the side camera's bread span unless given); the
        first z whose points land on bread pixels is its top (above the top the ray passes beyond the slice).
    After each move it makes sure the wrist camera looks toward +y (face_wrist: the IK may choose the hand rotated
    by pi, which puts the camera on the other side).
    Ends at view C (at rest). Returns {"slices": [{"x", "y", "z_top", "hits"}] sorted by x (back first),
    "strips_u", "delta_z", "spacing_x", "wrist_ok" (False: the camera could not be turned toward +y: results invalid),
    "flipped", "merged" (True: view A showed ONE wide strip (> merge_px) where `expect`=2 slices were expected; it was
    split in the middle: the slices touch or one leans: look at the wrist image before grasping)}.
    Fails: not exactly 2 strips in view A (strips merge if the toaster is far off / view occluded) -> "slices" has
    fewer entries: look at the wrist image; colours: bread = tan crumb / orange crust (hue 15-45 deg)."""
    tx, ty = toaster_xy
    robot.move_to([tx, ty - 0.06, 0.33], yaw=0.0, max_steps=300)
    rest(robot)
    fa = face_wrist(robot, (0.0, 1.0))
    o = robot.observe()
    ca = calib_of(o, "wrist")
    ma = mask_color(o["cameras"]["wrist"]["rgb"], "bread") | mask_color(o["cameras"]["wrist"]["rgb"], "crust")
    # region of interest: projection of the toaster top area
    pts = [project(ca, [tx + dx, ty + dy, z_guess]) for dx in (-0.05, 0.05) for dy in (-0.05, 0.05)]
    u0, u1 = int(max(0, min(p[0] for p in pts))), int(min(959, max(p[0] for p in pts)))
    v0, v1 = int(max(0, min(p[1] for p in pts))), int(min(539, max(p[1] for p in pts)))
    # keep only pixels whose ray meets z = z_guess +- 4 cm over the toaster opening: a slice already lying on a plate
    # (also tan/orange) must not count or raise the threshold
    R = np.array(ca["rot"], float)
    cp = np.array(ca["pos"], float)
    vv_, uu_ = np.mgrid[v0:v1 + 1, u0:u1 + 1]
    d = np.stack([(uu_ - ca["cx"]) / ca["fx"], -(vv_ - ca["cy"]) / ca["fy"], -np.ones_like(uu_, dtype=float)], -1) @ R.T
    foot = np.zeros(d.shape[:2], bool)
    for zz in (z_guess - 0.04, z_guess, z_guess + 0.04):
        t = (zz - cp[2]) / d[..., 2]
        X, Y = cp[0] + t * d[..., 0], cp[1] + t * d[..., 1]
        foot |= (np.abs(X - tx) < 0.05) & (np.abs(Y - ty) < 0.06)
    colsum = (ma[v0:v1 + 1, u0:u1 + 1] & foot).sum(0)
    thr = max(5, 0.3 * colsum.max()) if colsum.size else 5
    on = colsum > thr
    strips = []
    s = None
    for i, x in enumerate(list(on) + [False]):
        if x and s is None:
            s = i
        if not x and s is not None:
            if i - s >= 3:
                strips.append((u0 + s, u0 + i - 1))
            s = None
    merged = False
    if expect == 2 and len(strips) == 1 and strips[0][1] - strips[0][0] > merge_px:
        # two slices touching / one leaning on the other: one wide strip -> split it in the middle
        a, b = strips[0]
        strips = [(a, (a + b) // 2), ((a + b) // 2 + 1, b)]
        merged = True
    vm = 0.5 * (v0 + v1)
    xs = []
    for a, b in strips[:4]:
        uc = 0.5 * (a + b)
        rows = np.nonzero(ma[v0:v1 + 1, int(uc)])[0]
        vv = v0 + float(np.median(rows)) if len(rows) else vm
        p = ray_plane_z(ca, uc, vv, z_guess)
        xs.append(float(p[0]))
    # far (+y) end of the slices, from the side camera (its error is mostly along x / height, not y)
    if y_far is None:
        sd = side_slice_edges(robot, toaster_xy)
        if sd["u_span"]:
            vv = (sd["tops_v"][0] + 8) if sd["tops_v"] else 100
            y_far = float(robot.pixel_to_plane("side", sd["u_span"][1], vv, z_guess)[1])
        else:
            y_far = ty + 0.045
        if not (ty + 0.03 <= y_far <= ty + 0.065):    # other orange/tan things (a plate) in the columns
            y_far = ty + 0.045
    # view C: from the -y side above (at yaw 0 the wrist camera sits on the hand's -y side and looks toward +y); rays stay at constant x, so the two
    # slices cannot be confused; sample just inside the far end: above the top the ray passes beyond the slice
    robot.move_to([tx, ty - 0.10, 0.33], yaw=0.0, max_steps=300)
    rest(robot)
    fc = face_wrist(robot, (0.0, 1.0))
    o = robot.observe()
    cb = calib_of(o, "wrist")
    mb = mask_color(o["cameras"]["wrist"]["rgb"], "bread") | mask_color(o["cameras"]["wrist"]["rgb"], "crust")
    H, W = mb.shape
    res = []
    for x in xs:
        found = None
        for z in np.arange(z_range[1], z_range[0], -0.002):
            hits = 0
            for dy in (-0.004, -0.007, -0.010):
                for dx in (-0.003, 0.0, 0.003):
                    u, v = project(cb, [x + dx, y_far + dy, z])
                    if 0 <= u < W and 0 <= v < H and mb[int(v), int(u)]:
                        hits += 1
            if hits >= 5:
                found = (z, hits)
                break
        if found is None:
            continue
        res.append({"x": round(x, 4), "y": round(float(ty), 4), "z_top": round(float(found[0]), 4),
                    "hits": found[1]})
    res.sort(key=lambda r: r["x"])
    out = {"slices": res, "strips_u": strips, "y_far": round(y_far, 4),
           "wrist_ok": bool(fa["ok"] and fc["ok"]), "flipped": [fa["flipped"], fc["flipped"]], "merged": merged}
    if len(res) == 2:
        out["delta_z"] = round(res[0]["z_top"] - res[1]["z_top"], 4)
        out["spacing_x"] = round(res[1]["x"] - res[0]["x"], 4)
    return out


def refine_plate_wrist(robot, xy_guess, color, plate_z=0.007, view_z=0.30, min_px=1500):
    """Refine a plate centre with the wrist camera (pose from encoders, ~3 mm): yaw 0, tool at
    (x, y - 0.15, view_z) so the camera (on the hand's -y side, looking toward +y and down) centres the plate.
    The largest blob of `color` ('orange' / 'blue') -> centroid ray -> plane z = plate_z.
    Returns {"xy", "n_px", "shift_m" (vs guess)} or {"xy": None} if not seen. Ends at rest at the view pose."""
    gx, gy = xy_guess
    robot.move_to([gx, gy - 0.15, view_z], yaw=0.0, max_steps=300)
    rest(robot)
    fw = face_wrist(robot, (0.0, 1.0))
    if not fw["ok"]:
        return {"xy": None, "n_px": 0, "why": "wrist camera faces the wrong way", "face": fw}
    o = robot.observe()
    m = mask_color(o["cameras"]["wrist"]["rgb"], color)
    b = blobs(m[::2, ::2], min_px=min_px // 4)
    if not b:
        return {"xy": None, "n_px": 0}
    u, v = 2 * b[0]["u"], 2 * b[0]["v"]
    p = ray_plane_z(calib_of(o, "wrist"), u, v, plate_z)
    return {"xy": [round(float(p[0]), 4), round(float(p[1]), 4)], "n_px": 4 * b[0]["n"],
            "shift_m": round(float(np.hypot(p[0] - gx, p[1] - gy)), 4),
            "touches_border": bool(2 * b[0]["umin"] <= 2 or 2 * b[0]["umax"] >= 956 or 2 * b[0]["vmin"] <= 2 or 2 * b[0]["vmax"] >= 536)}
