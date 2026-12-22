"""Dry run of harness.md phases (calibration first)."""
from library.skills.calibrate import camera_check
from library.skills.locate import locate_plates, refine_plate_wrist, locate_slices2
from library.skills.grasp import pick_slice
from library.skills.place import lay_slice, finish

SLICE_H = 0.09


def run(robot):
    r = camera_check(robot)
    print("CAM", {k: r.get(k) for k in ("n_found", "mean_err_px", "mean_offset_uv", "offset_std_px", "consistent", "refit")})
    print("CAM pts", r["per_point"], "steps", robot.state()["steps_used"])
    robot.go_home()
    p = locate_plates(robot); print("PLATES", p)
    P = {}
    for c in ("orange", "blue"):
        if p[c] is None:
            print("plate not found", c); return
        w = refine_plate_wrist(robot, p[c]["xy"], c); print("WRIST", c, w)
        P[c] = w["xy"] if (w.get("xy") and not w.get("touches_border") and w.get("shift_m", 1) < 0.03) else p[c]["xy"]
    print("P", P, "steps", robot.state()["steps_used"])
    s = locate_slices2(robot); print("SLICES", s)
    if len(s["slices"]) < 2:
        print("fewer than 2 slices"); finish(robot); return
    hi, lo = sorted(s["slices"], key=lambda r: -r["z_top"])
    d = hi["z_top"] - lo["z_top"]
    kw = {} if d >= 0.015 else {"start_above": -max(0.004, d - 0.004)}
    g = pick_slice(robot, hi["x"], hi["y"], hi["z_top"], other_top_z=lo["z_top"], max_probes=6, **kw); print("PICK1", g)
    if not g["ok"]:
        finish(robot); return
    pr = lay_slice(robot, P["orange"], SLICE_H - (hi["z_top"] - g["z_grasp"])); print("PLACE1", pr, "steps", robot.state()["steps_used"])
    s2 = locate_slices2(robot, expect=1); print("SLICES2", s2)
    if not s2["slices"] or not s2["wrist_ok"]:
        print("second slice not found: stop and look"); finish(robot); return
    lo2 = max(s2["slices"], key=lambda r: r["z_top"])
    g2 = pick_slice(robot, lo2["x"], lo2["y"], lo2["z_top"], max_probes=8, min_z=0.125); print("PICK2", g2)
    if g2["ok"]:
        pr2 = lay_slice(robot, P["blue"], SLICE_H - (lo2["z_top"] - g2["z_grasp"])); print("PLACE2", pr2)
    print("FINISH", finish(robot))
