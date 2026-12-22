"""Find loose pens (side camera, then wrist camera close up) and empty holder slots."""
import math
import numpy as np
from library.skills.vision import find_pens, box_pixel_mask, project, pen_mask, components, blob_to_pen, dilate, pix2plane
from library.skills.motion import wrap_yaw


def _holder_exclusion(calib, shape, holder_box, margin_px=6):
    xmin, xmax, ymin, ymax, ztop = holder_box
    return box_pixel_mask(calib, shape, xmin - 0.005, xmax + 0.005, ymin - 0.005, ymax + 0.005, 0.0, ztop + 0.01,
                          margin_px)


def locate_loose_pens(robot, holder_box, roi=(0.36, 0.80, -0.55, 0.55), z_top=0.012, top_rows_ignore=20):
    """Side-camera survey (arm should be at home, out of the work area). Pens = elongated blobs of dark or
    bluish-white pixels, outside the holder footprint holder_box = (xmin, xmax, ymin, ymax, ztop).
    Returns {"pens": [{"xy", "axis" (pen axis angle, rad, [-pi/2,pi/2)), "grasp_yaw", "length", "width",
    "uv"}], "n"}. Fails: a pen touching the holder or another pen (merged/missed blob: length outside
    0.08-0.18 m is dropped), the arm in view, strong shadows."""
    obs = robot.observe()
    cam = obs["cameras"]["side"]
    rgb, cal = cam["rgb"], cam["calib"]
    ex = _holder_exclusion(cal, rgb.shape, holder_box)
    ex[:top_rows_ignore, :] = True
    pens = find_pens(rgb, cal, z_top=z_top, exclude=ex, roi=roi)
    for p in pens:
        p["grasp_yaw"] = wrap_yaw(p["axis"] + math.pi / 2)
        p["xy"] = [round(p["xy"][0], 4), round(p["xy"][1], 4)]
    return {"pens": pens, "n": len(pens)}


def slot_occupancy(robot, slot_x, slot_y, half_len=0.042, z=0.022, occ_frac=0.25, empty_frac=0.10):
    """For each slot centre (slot_x[i], slot_y) sample the side image along the slot (along base y, 25 points
    at height z; brightness = max of RGB over 3x3 patches). An empty slot is black along its whole length
    (real t0 frame: 7-24). A pen shows bright barrel pixels over part of its length, even a pen with a black
    cap and black label (real: brown/green labels 40-70, barrels 100-175).
    Threshold thr = max(2 ref, ref + 25), ref = the darkest slot's 20th-percentile brightness.
    occupied: fraction of samples > thr is >= occ_frac; empty: < empty_frac; unsure: between.
    Returns {"fill": fraction per slot, "level": median per slot, "threshold", "empty", "occupied", "unsure"}.
    Fails: arm/hand over the holder (run at home), a pen lying across two slots (both may read occupied),
    wrong slot_x (a rib row reads empty) -> check the projection of the slot rows first."""
    obs = robot.observe()
    cam = obs["cameras"]["side"]
    rgb, cal = cam["rgb"].astype(np.int32), cam["calib"]
    H, W = rgb.shape[:2]
    samples = []
    for x in slot_x:
        ys = np.linspace(slot_y - half_len, slot_y + half_len, 25)
        uv = project(cal, [[x, y, z] for y in ys])
        vals = []
        for u, v in uv:
            u, v = int(round(u)), int(round(v))
            if 1 <= u < W - 1 and 1 <= v < H - 1:
                vals.append(rgb[v - 1:v + 2, u - 1:u + 2].max(-1).mean())
        samples.append(np.array(vals if vals else [0.0]))
    ref = min(float(np.percentile(v, 20)) for v in samples)
    thr = max(2 * ref, ref + 25)
    fill = [float(np.mean(v > thr)) for v in samples]
    empty = [i for i, f in enumerate(fill) if f < empty_frac]
    occ = [i for i, f in enumerate(fill) if f >= occ_frac]
    uns = [i for i in range(len(fill)) if i not in empty and i not in occ]
    return {"fill": [round(f, 2) for f in fill], "level": [round(float(np.median(v))) for v in samples],
            "threshold": round(thr), "empty": empty, "occupied": occ, "unsure": uns}


LOOK_BOX = (0.22, 0.80, -0.60, 0.60)     # where the tool point may go for a wrist look (inside the safety box)


def wrist_look(robot, xy, yaw, height=0.25, z_obj=0.012, aim_uv=(480, 170)):
    """Move so that base point (xy, z_obj) appears near pixel aim_uv of the wrist image, with the tool
    pointing down at `height`. The wrist camera looks 15-20 cm 'behind' the tool point in a direction that
    turns with the hand, so the tool point is offset from xy; if that offset would leave LOOK_BOX for `yaw`,
    yaw + 90 deg and yaw - 90 deg are tried (the look yaw does not matter for measuring a pen).
    Returns the observe() dict of the final view (its state has the yaw actually used).
    Fails: no yaw keeps the tool point in LOOK_BOX -> the view is taken from the clamped position
    (the object may be near the image edge or missing)."""
    from library.skills.vision import pix2plane
    from library.skills.motion import wrap_yaw

    def clamp(p):
        return np.array([min(max(p[0], LOOK_BOX[0]), LOOK_BOX[1]), min(max(p[1], LOOK_BOX[2]), LOOK_BOX[3])])

    def inside(p):
        return LOOK_BOX[0] <= p[0] <= LOOK_BOX[1] and LOOK_BOX[2] <= p[1] <= LOOK_BOX[3]

    p = robot.state()["eef_pos"]
    if p[2] < height - 0.02:
        robot.move_to([p[0], p[1], height], max_steps=200)
    tgt = np.array([xy[0], xy[1]], float)
    best = None
    for y_try in (yaw, wrap_yaw(yaw + math.pi / 2), wrap_yaw(yaw - math.pi / 2)):
        start = clamp(tgt)
        robot.move_to([float(start[0]), float(start[1]), height], yaw=y_try, max_steps=200)
        tcp = np.array(robot.state()["eef_pos"][:2], float)
        cal = robot.observe()["cameras"]["wrist"]["calib"]
        off = pix2plane(cal, [aim_uv[0]], [aim_uv[1]], z_obj)[0, :2] - tcp     # seen point - tool point
        want = tgt - off
        if inside(want):
            best = (y_try, want)
            break
        if best is None:
            best = (y_try, clamp(want))
    y_try, want = best
    for _ in range(2):
        robot.move_to([float(want[0]), float(want[1]), height], yaw=y_try, max_steps=200)
        obs = robot.observe()
        cal = obs["cameras"]["wrist"]["calib"]
        seen = pix2plane(cal, [aim_uv[0]], [aim_uv[1]], z_obj)[0, :2]
        d = tgt - seen
        if np.linalg.norm(d) < 0.01 or np.linalg.norm(d) > 0.10:
            break
        want = clamp(np.array(obs["state"]["eef_pos"][:2]) + d)
    return robot.observe()


def wrist_exclusion(shape, finger_v=150, finger_u=(355, 645), hand_v=400):
    """Image region covered by the open fingers and the hand in the wrist image (fixed: camera is on the hand)."""
    H, W = shape[:2]
    ex = np.zeros((H, W), bool)
    ex[finger_v:, :finger_u[0]] = True
    ex[finger_v:, finger_u[1]:] = True
    ex[hand_v:, :] = True
    return ex


def refine_pen_wrist(robot, xy, axis, holder_box=None, height=0.25, z_top=0.012, max_dist=0.05):
    """Close-up of one loose pen with the wrist camera. Positions the arm so the pen is in view (pointing
    down, grasp yaw = axis + 90 deg), detects the pen nearest to xy.
    Returns {"found", "xy", "axis", "grasp_yaw", "length", "shift_m" (vs the input xy), "uv"}.
    Fails: pen not found within max_dist (found False: keep the side estimate, or look again)."""
    yaw = wrap_yaw(axis + math.pi / 2)
    obs = wrist_look(robot, xy, yaw, height=height, z_obj=z_top)
    yaw = obs["state"]["yaw"]
    cam = obs["cameras"]["wrist"]
    rgb, cal = cam["rgb"], cam["calib"]
    ex = wrist_exclusion(rgb.shape)
    if holder_box is not None:
        ex |= _holder_exclusion(cal, rgb.shape, holder_box, margin_px=10)
    pens = find_pens(rgb, cal, z_top=z_top, exclude=ex, len_range=(0.07, 0.2), min_area=200)
    best = None
    for p in pens:
        d = math.hypot(p["xy"][0] - xy[0], p["xy"][1] - xy[1])
        if d < max_dist and (best is None or d < best[0]):
            best = (d, p)
    if best is None:
        return {"found": False, "xy": list(xy), "axis": axis, "grasp_yaw": wrap_yaw(axis + math.pi / 2), "n_candidates": len(pens),
                "candidates": [q["xy"] for q in pens]}
    p = best[1]
    return {"found": True, "xy": [round(p["xy"][0], 4), round(p["xy"][1], 4)], "axis": p["axis"],
            "grasp_yaw": wrap_yaw(p["axis"] + math.pi / 2), "length": round(p["length"], 3),
            "shift_m": round(best[0], 4), "uv": p["uv"]}


def locate_holder(robot, nominal_box, dark_max=70, search_m=0.04):
    """Measure the holder's outline in the side image (a large very dark blob) and return its offset from
    nominal_box = (xmin, xmax, ymin, ymax, ztop). Uses the far edge (bottom of the blob in the image, at the
    table, z = 0) for x and the left/right edges near that bottom for y.
    Returns {"dx", "dy", "x_far", "y_min", "y_max", "n_px"}; dx, dy None if no blob (holder hidden by the arm).
    Fails: arm over the holder (run at home), dark shadows touching the holder."""
    obs = robot.observe()
    cam = obs["cameras"]["side"]
    rgb, cal = cam["rgb"], cam["calib"]
    xmin, xmax, ymin, ymax, ztop = nominal_box
    roi = box_pixel_mask(cal, rgb.shape, xmin - search_m, xmax + search_m, ymin - search_m, ymax + search_m,
                         0.0, ztop, 0)
    m = (rgb.astype(int).max(-1) < dark_max) & roi
    comps = components(m, 500)
    if not comps:
        return {"dx": None, "dy": None, "n_px": 0}
    vs, us = comps[0]
    # far edge: for the middle 60% of the blob's columns, the lowest dark pixel
    u0, u1 = np.percentile(us, 20), np.percentile(us, 80)
    sel = (us >= u0) & (us <= u1)
    cols = {}
    for u, v in zip(us[sel], vs[sel]):
        cols[u] = max(cols.get(u, 0), v)
    vb = float(np.median(list(cols.values())))
    um = float((u0 + u1) / 2)
    x_far = float(pix2plane(cal, [um], [vb + 0.5], 0.0)[0, 0])
    # y edges: rows just above the far edge
    rows = (vs > vb - 25) & (vs < vb - 5)
    ul, ur = np.percentile(us[rows], 1), np.percentile(us[rows], 99)
    pl = pix2plane(cal, [ul - 0.5, ur + 0.5], [vb - 15, vb - 15], 0.0)
    y_lo, y_hi = float(min(pl[:, 1])), float(max(pl[:, 1]))
    return {"dx": round(x_far - xmax, 4), "dy": round((y_lo + y_hi) / 2 - (ymin + ymax) / 2, 4),
            "x_far": round(x_far, 4), "y_min": round(y_lo, 4), "y_max": round(y_hi, 4), "n_px": int(len(us))}


def refine_slots_wrist(robot, slot_x, slot_y, pitch=None, z_pen_top=0.025, height=0.30, white_bmr=15,
                       white_b=110):
    """Look down at the holder with the wrist camera (yaw 0), find the white barrels of the pens in the
    holder, and fit the slot grid offset along x (and the pens' mean y) from them.
    slot_x: current slot centre estimates (list), slot_y: current slot centre y.
    Returns {"slot_x": refined list, "slot_y", "dx", "pens_x": barrel x per detected pen, "occupied": slot
    indices with a pen, "empty": the others, "n_pens", "spread": max deviation of a pen from the fitted grid,
    "consistent": spread < 3 mm, |dx| < 6 mm and pens seen in >= 2 different slots (use slot_x only if True)}.
    The wrist view may miss the slots nearest the eraser / far wall, so 'occupied'/'empty' here are a hint only:
    slot_occupancy (side camera) is the reference. dx is 0 and slot_x unchanged when no pen is found
    (all slots empty) - then rely on locate_holder.
    Fails: |true offset| > pitch/2 (grid ambiguity: run locate_holder first after the camera check)."""
    if pitch is None:
        pitch = (slot_x[-1] - slot_x[0]) / (len(slot_x) - 1)
    xc = (slot_x[0] + slot_x[-1]) / 2
    obs = wrist_look(robot, (xc, slot_y), 0.0, height=height, z_obj=z_pen_top, aim_uv=(480, 200))
    cam = obs["cameras"]["wrist"]
    rgb, cal = cam["rgb"].astype(np.int32), cam["calib"]
    R, B = rgb[..., 0], rgb[..., 2]
    hb = box_pixel_mask(cal, rgb.shape, slot_x[0] - pitch / 2, slot_x[-1] + pitch / 2, slot_y - 0.06, slot_y + 0.06,
                        0.0, 0.03, 0)
    white = ((B - R) > white_bmr) & (B > white_b) & hb & ~wrist_exclusion(rgb.shape)
    xs, ys = [], []
    for vs, us in components(white, 60):
        P = pix2plane(cal, us, vs, z_pen_top)
        xs.append(float(np.median(P[:, 0]))); ys.append(float(np.median(P[:, 1])))
    if not xs:
        return {"slot_x": list(slot_x), "slot_y": slot_y, "dx": 0.0, "pens_x": [], "occupied": [],
                "empty": list(range(len(slot_x))), "n_pens": 0, "spread": 0.0, "consistent": False}
    res = [((x - slot_x[0] + pitch / 2) % pitch) - pitch / 2 for x in xs]
    dx = float(np.median(res))
    spread = float(np.max(np.abs(np.array(res) - dx)))
    new_x = [round(x + dx, 4) for x in slot_x]
    occ = sorted(set(int(np.argmin([abs(x - s) for s in new_x])) for x in xs))
    return {"slot_x": new_x, "slot_y": slot_y, "dx": round(dx, 4), "pens_x": [round(x, 4) for x in xs],
            "occupied": occ, "empty": [i for i in range(len(slot_x)) if i not in occ], "n_pens": len(xs),
            "spread": round(spread, 4), "consistent": spread < 0.003 and abs(dx) < 0.006 and len(occ) >= 2}
