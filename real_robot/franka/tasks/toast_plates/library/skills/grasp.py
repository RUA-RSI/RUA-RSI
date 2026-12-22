"""Pinch an upright bread slice by its top edge (probing downward) and lift it straight out of the toaster."""
from library.skills.util import rest


def pick_slice(robot, x, y, z_top, yaw=0.0, start_above=-0.012, step=0.004, max_probes=8, min_z=None,
               tip_below_tcp=0.0, other_top_z=None, clear_z=0.30, lift_to=0.33, single_max_open=0.019,
               min_open=0.007, seat_m=0.006, retry_up=2):
    """Grasp a slice standing in a toaster slot (thin along base x for yaw=0) by its top edge.
    Opens, goes to (x, y, clear_z), straight down to tool z = z_top + start_above, then PROBES: close; if the
    fingers closed on nothing (not holding_something / opening < min_open) open, go down `step`, repeat up to
    max_probes times; a close that stops with opening < min_open only grazed the crust edge and counts as empty
    (never below min_z, default: other_top_z + 4 mm + tip_below_tcp when other_top_z is given,
    i.e. fingertips stay above the other slice).
    On the first single-slice contact (the top edge) it re-grasps seat_m deeper (not below min_z).
    After a close that holds something it checks the opening BEFORE lifting:
      opening > single_max_open -> the pads touch BOTH slices: opens and retries `step` higher (retry_up times,
      without the seat step), then gives up: opens, rises 5 cm, returns why "two_slices";
    else lifts straight up (segments) to lift_to and checks it still holds.
    Returns {"ok", "why" ("ok" | "empty" | "two_slices" | "dropped_on_lift"), "z_grasp", "opening_m",
             "probes", "eef_pos"}. Ends at rest. Cost ~60 steps per probe + ~60 to lift."""
    robot.open_gripper()
    s = robot.state()
    if s["eef_pos"][2] < clear_z - 0.02:
        robot.move_delta([0, 0, clear_z - s["eef_pos"][2]])
    robot.move_to([x, y, clear_z], yaw=yaw, max_steps=300)
    if min_z is None:
        min_z = (other_top_z + 0.004 + tip_below_tcp) if other_top_z is not None else 0.03
    z = max(z_top + start_above, min_z)
    robot.move_to([x, y, z + 0.04], yaw=yaw, max_steps=200)
    out = {"probes": []}
    for k in range(max_probes):
        robot.move_to([x, y, z], yaw=yaw, max_steps=120)
        rest(robot, 2)
        c = robot.close_gripper()
        st = robot.state()
        op = float(st["gripper_opening_m"])
        hold = bool(c.get("holding_something", False)) if isinstance(c, dict) else bool(c)
        out["probes"].append([round(z, 4), round(op, 4), hold])
        if hold and op >= min_open and seat_m > 0 and op <= single_max_open:
            # first contact = the top edge; re-grasp seat_m deeper for a pad contact that holds while lifting
            zs = max(z - seat_m, min_z)
            if zs < z - 1e-4:
                robot.open_gripper()
                z = zs
                robot.move_to([x, y, z], yaw=yaw, max_steps=120)
                rest(robot, 2)
                c = robot.close_gripper()
                st = robot.state()
                op = float(st["gripper_opening_m"])
                hold = bool(c.get("holding_something", False)) if isinstance(c, dict) else bool(c)
                out["probes"].append([round(z, 4), round(op, 4), hold, "seat"])
        if hold and op >= min_open:
            out.update(z_grasp=round(z, 4), opening_m=round(op, 4))
            if op > single_max_open and retry_up > 0:
                # pads reached the other slice too: let go (nothing lifted) and try a little higher
                retry_up -= 1
                robot.open_gripper()
                z += step
                seat_m = 0.0
                continue
            if op > single_max_open:
                robot.open_gripper()
                robot.move_to([x, y, z + 0.05], yaw=yaw)
                rest(robot)
                out.update(ok=False, why="two_slices", eef_pos=robot.state()["eef_pos"])
                return out
            robot.move_to([x, y, max(lift_to, z + 0.15)], yaw=yaw, max_steps=300, segment_m=0.03)
            rest(robot)
            st = robot.state()
            held = st["gripper_opening_m"] > min_open
            out.update(ok=bool(held), why="ok" if held else "dropped_on_lift", eef_pos=st["eef_pos"],
                       opening_after_lift=round(float(st["gripper_opening_m"]), 4))
            return out
        robot.open_gripper()
        if z - step < min_z - 1e-6:
            break
        z -= step
    robot.move_to([x, y, z + 0.05], yaw=yaw)
    rest(robot)
    out.update(ok=False, why="empty", z_grasp=None, opening_m=None, eef_pos=robot.state()["eef_pos"])
    return out
