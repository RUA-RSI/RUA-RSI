"""Push held prongs down into a socket, with a small search pattern."""
import math
import numpy as np
from library.skills.motion import safe_move, eef


def press_down(robot, arm, xy, z_start, z_target, yaw=None, tilt=None):
    """From (xy, z_start) move straight down towards z_target (aim a little below expected full insertion;
    the move stops when blocked). Returns {'z_end', 'blocked', 'reached', 'eef_pos'}."""
    safe_move(robot, [xy[0], xy[1], z_start], arm=arm, yaw=yaw, tilt=tilt)
    r = safe_move(robot, [xy[0], xy[1], z_target], arm=arm, yaw=yaw, tilt=tilt, tol=0.003)
    robot.wait(4)
    p = eef(robot, arm)
    return {"z_end": float(p[2]), "blocked": bool(r.get("blocked", False)),
            "reached": bool(r.get("reached", False)), "eef_pos": list(p)}


def insert_search(robot, arm, socket_xy, z_contact, z_full, yaw=None, tilt=None, step=0.003,
                  rings=2, lift=0.012, ok_margin=0.004):
    """Try to insert held prongs at socket_xy: press down, and if the tool point stops above
    z_full + ok_margin (prong tips resting on the strip), lift `lift`, shift in a square spiral of `step`
    and retry (1 + 8 per ring tries, ~12 steps each).

    z_contact: tool z when the prong tips just touch the socket face; z_full: tool z when fully inserted.
    Returns {'inserted': bool, 'xy': where it went in, 'z_end', 'depth_m': z_contact - z_end, 'tries'}.
    'inserted' only means the tool went down to within ok_margin of z_full: confirm in the cameras that the
    charger body sits flat on the strip. 'too_low': the tool went > 3 mm below z_full, i.e. the charger is not on
    the strip (slipped off its edge or in the fingers) - in the world this happened when S was 2-4 cm off.
    """
    offs = [(0, 0)]
    for r in range(1, rings + 1):
        for i in range(-r, r + 1):
            for j in range(-r, r + 1):
                if max(abs(i), abs(j)) == r:
                    offs.append((i, j))
    tries = []
    best = None
    for (i, j) in offs:
        xy = [socket_xy[0] + i * step, socket_xy[1] + j * step]
        res = press_down(robot, arm, xy, z_contact + lift, z_full - 0.006, yaw=yaw, tilt=tilt)
        tries.append({"xy": xy, "z_end": res["z_end"]})
        if best is None or res["z_end"] < best["z_end"]:
            best = {"xy": xy, "z_end": res["z_end"]}
        if res["z_end"] < z_full - 0.003:
            # went lower than a seated charger can: it slipped off the strip / between fingers. Stop.
            return {"inserted": False, "too_low": True, "xy": xy, "z_end": res["z_end"],
                    "opening": float(robot.state()[arm]["gripper_opening"]), "tries": tries}
        if res["z_end"] <= z_full + ok_margin:
            return {"inserted": True, "opening": float(robot.state()[arm]["gripper_opening"]), "xy": xy, "z_end": res["z_end"], "depth_m": z_contact - res["z_end"],
                    "tries": tries}
    return {"inserted": False, "xy": best["xy"], "z_end": best["z_end"],
            "depth_m": z_contact - best["z_end"], "tries": tries}


def release_and_retreat(robot, arm, up=0.08, back=0.06, tilt=None):
    """Open the gripper, wait, then move the tool point back along the gripper axis (`back`, away from the
    object, towards the arm base) and up. Returns {'opening', 'eef_pos'}. If the object comes out with the
    fingers, it was not inserted (check the cameras)."""
    robot.open_gripper(steps=12, arm=arm)
    robot.wait(4)
    p = eef(robot, arm)
    by = 0.0 if arm == "left" else -0.61
    a = math.atan2(p[1] - by, p[0])
    q = [p[0] - back * math.cos(a), p[1] - back * math.sin(a), p[2]]
    safe_move(robot, q, arm=arm, tilt=tilt)
    q[2] += up
    safe_move(robot, q, arm=arm, tilt=tilt)
    return {"opening": float(robot.state()[arm]["gripper_opening"]), "eef_pos": list(eef(robot, arm))}
