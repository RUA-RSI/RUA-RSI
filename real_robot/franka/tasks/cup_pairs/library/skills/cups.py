"""Upside-down cup skills: locate a cup with the wrist camera, lift it and hold it aside, read the block colour with the
side camera, park the cup on the table (block stays uncovered), put it back over its block, re-cover from the park spot.
All positions are base frame metres. A cup is described by its table-centre xy and its height (top at z = height)."""
import math
import numpy as np
from library.skills.vision import object_mask, centroid, patch_mean, colour_distance

SAFE_Z = 0.24          # travel height of the tool point (cup top ~0.10, held cup hangs ~8 cm below the tool point)


def _at_rest_report(robot):
    s = robot.state()
    return {"eef_pos": [round(x, 4) for x in s["eef_pos"]], "gripper_opening_m": round(s["gripper_opening_m"], 4),
            "steps_used": s["steps_used"], "steps_left": s["steps_left"]}


def locate_cup_wrist(robot, xy, height=0.10, view_z=0.32, yaw=math.pi / 2, max_shift=0.03, thr=45):
    """Moves the tool point to (x, y, view_z) above the prior cup centre `xy`, takes a wrist image, segments the pixels
    that differ from the table and are not table shadow (darker, same chromaticity as the table) and converts their centroid to base xy on the plane
    z = height * 0.9 (the cup's upper part dominates the blob seen from above). Ends at rest above the cup.
    Returns {"xy": refined or prior, "dxy": refined - prior, "accepted": bool, "n_px", "uv", "pred_uv"}.
    Refinement is rejected (accepted False, xy = prior) if the blob is too small/large or the shift > max_shift.
    Fails: cup colour close to the table (white/gray cups on beige wood): check the returned n_px and the wrist image."""
    robot.move_to([xy[0], xy[1], view_z], yaw=yaw, max_steps=250)
    robot.wait(3)
    obs = robot.observe()
    img = obs["cameras"]["wrist"]["rgb"]
    pu, pv, dist = robot.world_to_pixel("wrist", [xy[0], xy[1], height])
    half = 0.07 * obs["cameras"]["wrist"]["calib"]["fx"] / max(dist, 0.05)   # ~7 cm around the cup
    roi = (pu - half, pv - half, pu + half, pv + half)
    # the cup's own colour, sampled at the predicted top centre (the prior is within ~2 cm, the top disk ~5.7 cm wide)
    m, bg = object_mask(img, roi, thr=thr)
    a = img.astype(np.int32)
    # drop table shadows: darker than the table but with the table's chromaticity
    bgv = np.asarray(bg, float) + 1.0
    chrom = np.abs((a + 1.0) / (a + 1.0).sum(axis=2, keepdims=True) - bgv / bgv.sum()).sum(axis=2)
    m &= ~((chrom < 0.03) & (a.sum(axis=2) < bgv.sum() - 20) & (a.sum(axis=2) > 0.45 * bgv.sum()))
    # ignore the fingers: green/yellow/very dark pixels
    finger = ((a[..., 1] > a[..., 0] + 30) & (a[..., 1] > a[..., 2] + 30)) | (a.sum(axis=2) < 90)
    c = centroid(m & ~finger, roi=roi, min_px=50)
    out = {"prior_xy": [float(xy[0]), float(xy[1])], "pred_uv": [round(pu, 1), round(pv, 1)], "bg_rgb": bg,
           "xy": [float(xy[0]), float(xy[1])], "dxy": [0.0, 0.0], "accepted": False, "n_px": 0}
    if c is None:
        out["reason"] = "no blob"
        return out
    out["uv"] = [round(c[0], 1), round(c[1], 1)]
    out["n_px"] = c[2]
    area_frac = c[2] / float((2 * half) ** 2)
    p = robot.pixel_to_plane("wrist", c[0], c[1], height * 0.9)
    d = [float(p[0] - xy[0]), float(p[1] - xy[1])]
    out["dxy"] = [round(d[0], 4), round(d[1], 4)]
    out["area_frac"] = round(area_frac, 3)
    if math.hypot(*d) <= max_shift and 0.08 < area_frac < 0.7:
        out["accepted"] = True
        out["xy"] = [float(p[0]), float(p[1])]
    else:
        out["reason"] = "shift or blob size implausible"
    return out


def read_block(robot, xy, block_z=0.012, win_m=0.05, thr=60):
    """Side-camera colour of the block at table position `xy` (centre height block_z). Call while the cup is lifted
    away. Searches a window of +-win_m around the projected block for pixels that differ from the table (border median)
    and are not very dark, and returns their median colour, so a side pose that is off by a few
    cm still finds the block. Returns {"rgb": median RGB or None, "uv": blob centroid, "pred_uv", "n_px", "table_rgb"}.
    Fails: another object in the window (a neighbouring cup, the held cup) -> wrong colour: check the side image;
    n_px tiny -> block not visible (cup not lifted, block hidden)."""
    obs = robot.observe()
    img = obs["cameras"]["side"]["rgb"]
    cal = obs["cameras"]["side"]["calib"]
    u, v, dist = robot.world_to_pixel("side", [xy[0], xy[1], block_z])
    half = win_m * cal["fx"] / max(dist, 0.1)
    roi = (u - half, v - 1.6 * half, u + half, v + half)
    m, bg = object_mask(img, roi, thr=thr)
    a = img.astype(np.int32)
    m &= a.sum(axis=2) >= 60          # not the black shadows / pads (green blocks are allowed)
    c = centroid(m, roi=roi, min_px=15)
    out = {"pred_uv": [round(u, 1), round(v, 1)], "table_rgb": bg, "rgb": None, "uv": None, "n_px": 0}
    if c is None:
        return out
    vs, us = np.nonzero(m)
    out["rgb"] = [float(x) for x in np.median(img[vs, us].astype(float), axis=0)]
    out["uv"] = [round(c[0], 1), round(c[1], 1)]
    out["n_px"] = c[2]
    return out


def lift_cup(robot, xy, height=0.10, grasp_below_top=0.025, yaw=math.pi / 2, aside_dx=-0.13, hold_z=SAFE_Z):
    """ONE LIFT (counts as an operation). Opens, goes above the cup at xy, descends so the pads are `grasp_below_top`
    under the cup top, closes, lifts straight up to hold_z, then moves aside by aside_dx in x (towards the robot, so the
    block is visible to the side camera) and stops there holding the cup. Then reads the block colour.
    Returns {"holding": bool, "block": read_block(...), "aside_xy", "grasp_z", ...rest state}.
    Fails: holding False (missed the cup: cup position/height wrong; it is opened and raised again, the cup is not
    lifted); cup slips during the lift (side image shows the cup still on/near the block)."""
    gz = height - grasp_below_top
    robot.open_gripper()
    robot.move_to([xy[0], xy[1], hold_z], yaw=yaw, max_steps=250)
    robot.move_to([xy[0], xy[1], gz + 0.05], yaw=yaw)
    robot.move_to([xy[0], xy[1], gz], yaw=yaw)
    g = robot.close_gripper()
    holding = bool(g.get("holding_something")) if isinstance(g, dict) else bool(g)
    if not holding:
        robot.open_gripper()
        robot.move_to([xy[0], xy[1], hold_z], yaw=yaw)
        return dict(_at_rest_report(robot), holding=False, grasp_z=gz)
    robot.move_to([xy[0], xy[1], hold_z], yaw=yaw)
    aside = [xy[0] + aside_dx, xy[1]]
    robot.move_to([aside[0], aside[1], hold_z], yaw=yaw)
    robot.wait(5)
    s = robot.state()
    out = dict(_at_rest_report(robot), holding=s["gripper_opening_m"] > 0.01, aside_xy=aside, grasp_z=gz)
    out["block"] = read_block(robot, xy)
    return out


def put_down(robot, xy, grasp_z, yaw=None, hold_z=SAFE_Z, clearance=0.006):
    """Puts the held cup down upside down at table position xy (its block if xy is the block, or a park spot): moves
    above xy at hold_z, descends to grasp_z + clearance, opens, rises to hold_z. Not a lift.
    Returns rest state + {"placed_xy"}. Fails: cup tilted in the grasp lands crooked (check the side image)."""
    robot.move_to([xy[0], xy[1], hold_z], yaw=yaw, max_steps=250)
    robot.move_to([xy[0], xy[1], grasp_z + clearance + 0.04], yaw=yaw)
    robot.move_to([xy[0], xy[1], grasp_z + clearance], yaw=yaw)
    robot.open_gripper()
    robot.move_to([xy[0], xy[1], hold_z], yaw=yaw)
    return dict(_at_rest_report(robot), placed_xy=[float(xy[0]), float(xy[1])])


def park(robot, held_from_xy, grasp_z, aside_dx=-0.13):
    """Leaves the held cup standing on the table at its park spot (held_from_xy + (aside_dx, 0)): its block stays
    UNCOVERED. Returns put_down(...) report with "park_xy"."""
    pk = [held_from_xy[0] + aside_dx, held_from_xy[1]]
    r = put_down(robot, pk, grasp_z)
    r["park_xy"] = pk
    return r


def cover(robot, block_xy, grasp_z):
    """Puts the held cup back over its block at block_xy (covering it). Not a lift. Returns put_down(...) report."""
    return put_down(robot, block_xy, grasp_z)


def recover_parked(robot, park_xy, block_xy, height=0.10, grasp_below_top=0.025, yaw=math.pi / 2, hold_z=SAFE_Z):
    """Covers a block again with its parked cup: grasps the cup standing at park_xy, carries it over block_xy and puts
    it down. This is covering, not lifting a cup off a block. Returns {"holding", ...put_down report}.
    Fails: holding False (park position off: re-locate with locate_cup_wrist(park_xy) and retry)."""
    gz = height - grasp_below_top
    robot.open_gripper()
    robot.move_to([park_xy[0], park_xy[1], hold_z], yaw=yaw, max_steps=250)
    robot.move_to([park_xy[0], park_xy[1], gz + 0.05], yaw=yaw)
    robot.move_to([park_xy[0], park_xy[1], gz], yaw=yaw)
    g = robot.close_gripper()
    holding = bool(g.get("holding_something")) if isinstance(g, dict) else bool(g)
    if not holding:
        robot.open_gripper()
        robot.move_to([park_xy[0], park_xy[1], hold_z], yaw=yaw)
        return dict(_at_rest_report(robot), holding=False)
    robot.move_to([park_xy[0], park_xy[1], hold_z], yaw=yaw)
    r = put_down(robot, block_xy, gz)
    r["holding"] = True
    return r


def same_colour(rgb1, rgb2, thr=35.0):
    """(bool, distance): whether two block colours read by read_block look the same (vision.colour_distance < thr).
    Always confirm with your own look at the side image: this is a hint, not the decision."""
    d = colour_distance(rgb1, rgb2)
    return d < thr, round(d, 1)
