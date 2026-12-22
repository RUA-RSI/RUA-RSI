"""One object = one phase: locate in the side image, refine with the wrist camera, pick, carry, release."""
import math
import numpy as np
from library.skills.locate import locate_object, wrist_refine, wrist_measure_3d
from library.skills.manip import pick, place


def fingers_clear(xyz, yaw, grasp_z, walls, finger_reach=0.045, margin=0.0):
    """True if both fingertips (finger_reach m either side of xyz along yaw, open gripper) stay `margin` inside a
    sloped basket wall at height grasp_z. walls = (cx, cy, r_floor, r_rim, rim_z)."""
    cx, cy, r0, r1, h = walls
    rz = r0 + (r1 - r0) * min(max(grasp_z, 0.0), h) / h
    for s in (1, -1):
        px = xyz[0] + s * finger_reach * math.cos(yaw)
        py = xyz[1] + s * finger_reach * math.sin(yaw)
        if math.hypot(px - cx, py - cy) > rz - margin:
            return False
    return True


def transfer_object(robot, seed_uv, z_mid, grasp_z, dest_xyz, release_z, tol=25, ref_rgb=None,
                    use_wrist=True, yaw=None, max_shift=0.07, hover=0.20, lift_z=0.30, round_obj=None, region=None, walls=None, strict_walls=True, max_opening=None,
                    measure_height=True, grasp_depth=0.015, z_limits=(0.02, 0.13)):
    """Move one object: seed_uv = a pixel on it in the CURRENT side image; z_mid = height of its visible centre
    (for pixel->xy); grasp_z = tool height for the pads; dest_xyz = drop point (x, y, *); release_z = tool height at
    release. yaw: override the grasp yaw (radians; default: across the measured long axis).
    measure_height: first triangulate the object's visible centre from two wrist views (wrist_measure_3d); if the
    rays agree (gap < 1 cm) its height replaces z_mid and grasp_z becomes max(height - grasp_depth, z_limits[0]).
    use_wrist: re-measure from `hover` m above with the wrist camera, twice (the second time from above the first
    refined point; accepted only if it moved < max_shift in total). The wrist camera is the accurate one (~5 mm).
    region: (cx, cy, r): refuse to grasp if the point to grasp is farther than r from (cx, cy) (e.g. the source
    basket centre, r = 0.12: a grasp near the rim takes the basket with it). Returns 'refused' then, no motion down.
    walls: (cx, cy, r_floor, r_rim, rim_z) of the source basket: before descending, both fingertips (+-finger_reach
    along the yaw) must be inside the wall at grasp height (wall radius r_floor + (r_rim - r_floor) * z /
    rim_z). Otherwise other yaws are tried (round objects any; long objects +-0.25 rad), then 1.5 cm higher; if none
    is clear, a long object's grasp point is slid up to 5.5 cm along its long axis (off-centre grasps of light toys
    are fine); still none: strict_walls=True (default) refuses ('refused': 'fingers would hit the basket wall', no motion down), else it
    grasps 1.5 cm higher anyway and reports 'wall_warning' (pick's thin-grasp check opens if it caught the wall). Gripping the wall lifts the basket.
    max_opening: widest plausible finger opening on this object (its width + ~2 cm); wider = two toys -> released
    before lifting ('pick.wide_grasp').
    round_obj: True for the orange (any yaw; on a blocked descent other yaws are tried). Default: length < 1.3 width.
    Returns {'side': locate result, 'wrist': refine result or None, 'used_xyz', 'used_yaw', 'pick': pick result,
             'place': place result or None, 'ok' (holding at release), 'steps'}.
    On a missed grasp it does NOT place: the gripper is open and up at lift_z above the object.
    Fails if: side segmentation leaked (check side.length_m/width_m vs the object's size), wrist refinement chose a
    neighbour (wrist.shift_m large), grasp missed (pick.holding False), object dropped (place.opening_before_release_m 0).
    """
    s0 = robot.state()["steps_used"]
    loc = locate_object(robot, seed_uv[0], seed_uv[1], z_mid, tol=tol, ref_rgb=ref_rgb)
    out = {"side": loc, "wrist": None, "pick": None, "place": None, "ok": False}
    if "error" in loc:
        out["steps"] = robot.state()["steps_used"] - s0
        return out
    xyz, gy = loc["xyz"], (loc["grasp_yaw"] if yaw is None else yaw)
    if measure_height:
        m3 = wrist_measure_3d(robot, xyz, loc["ref_rgb"], z_mid, yaw=gy, tol=tol)
        out["wrist3d"] = m3
        if "error" not in m3 and m3["ray_gap_m"] < 0.01 and z_limits[0] < m3["xyz"][2] < z_limits[1] \
                and math.hypot(m3["xyz"][0] - xyz[0], m3["xyz"][1] - xyz[1]) < max_shift:
            z_mid = m3["xyz"][2]
            grasp_z = max(z_mid - grasp_depth, z_limits[0])
            xyz = [m3["xyz"][0], m3["xyz"][1], z_mid]
    out["z_mid"], out["grasp_z"] = round(z_mid, 4), round(grasp_z, 4)
    if use_wrist:
        xyz0 = list(xyz)
        for it in range(2):
            wr = wrist_refine(robot, xyz, loc["ref_rgb"], z_mid, yaw=gy, hover=hover, tol=tol)
            out["wrist"] = wr
            if "error" in wr or math.hypot(wr["xyz"][0] - xyz0[0], wr["xyz"][1] - xyz0[1]) > max_shift:
                out["wrist_rejected"] = True
                break
            xyz = wr["xyz"]
            if yaw is None and wr["length_m"] > 1.3 * wr["width_m"]:
                gy = wr["grasp_yaw"]
            if math.hypot(*wr["shift_m"]) < 0.01:
                break
    out["used_xyz"] = [round(c, 4) for c in xyz]
    out["used_yaw"] = round(gy, 3)
    if region is not None and math.hypot(xyz[0] - region[0], xyz[1] - region[1]) > region[2]:
        out["refused"] = "grasp point outside region"
        out["steps"] = robot.state()["steps_used"] - s0
        return out
    if round_obj is None:
        L, W = (out["wrist"] or loc).get("length_m", 0), (out["wrist"] or loc).get("width_m", 1)
        round_obj = L < 1.3 * W
    alts = (0.0, math.pi / 2, math.pi / 4, -math.pi / 4) if round_obj else (0.0, 0.25, -0.25)
    if walls is not None:
        ok_alts = [a for a in alts if fingers_clear(xyz, gy + a, grasp_z, walls)]
        if not ok_alts:   # the wall is wider higher up: grasp up to 1.5 cm higher (the pads are ~4 cm tall)
            hi = [a for a in alts if fingers_clear(xyz, gy + a, grasp_z + 0.015, walls)]
            if hi:
                ok_alts, grasp_z = hi, grasp_z + 0.015
                out["grasp_z"] = round(grasp_z, 4)
        out["wall_ok_yaw_offsets"] = [round(a, 3) for a in ok_alts]
        if not ok_alts and not round_obj:   # long object: slide the grasp point along its long axis
            la = gy - math.pi / 2
            for sft in (0.02, -0.02, 0.04, -0.04, 0.055, -0.055):
                p = [xyz[0] + sft * math.cos(la), xyz[1] + sft * math.sin(la), xyz[2]]
                good = [a for a in alts if fingers_clear(p, gy + a, grasp_z, walls)]
                if good:
                    xyz, ok_alts = p, good
                    out["slid_along_axis_m"] = sft
                    out["used_xyz"] = [round(c, 4) for c in xyz]
                    break
        if not ok_alts and strict_walls:
            out["refused"] = "fingers would hit the basket wall"
            out["steps"] = robot.state()["steps_used"] - s0
            return out
        if not ok_alts:   # soft: go 1.5 cm higher with the best yaw; pick()'s thin-grasp check guards the rim
            out["wall_warning"] = True
            grasp_z += 0.015
            out["grasp_z"] = round(grasp_z, 4)
        else:
            alts = tuple(ok_alts)
    pk = pick(robot, xyz, gy, grasp_z, hover_z=max(z_mid + hover, 0.25), lift_z=lift_z, alt_yaws=alts,
              max_opening=max_opening)
    out["pick"] = pk
    if not pk["holding"]:
        robot.open_gripper()
        out["steps"] = robot.state()["steps_used"] - s0
        return out
    pl = place(robot, dest_xyz, release_z, hover_z=lift_z)
    out["place"] = pl
    out["ok"] = pl["opening_before_release_m"] > 0.004
    out["steps"] = robot.state()["steps_used"] - s0
    return out
