"""Dry run of harness.md: the phase scripts in order (calibration first). Imports only numpy/math/library.skills."""
import math, json
from library.skills.calibrate import calibrate_side
from library.skills.scene import find_toys
from library.skills.task import transfer_object
from library.skills.manip import park
from library.skills.verify import basket_report

MEAS_POS = [0.82787, -0.00786, 0.64012]
MEAS_ROT = [[0.018428, -0.945408, 0.325369], [0.999826, 0.018407, -0.003143], [-0.003017, 0.32537, 0.945582]]
BOWL = (0.589, 0.210)          # right basket (source), rim radius ~0.15
COLANDER = (0.581, -0.183)     # left basket (destination)
WALLS = (0.589, 0.210, 0.095, 0.150, 0.10)
GRASP = {"banana": (0.03, 0.025), "orange": (0.04, 0.035), "mango": (0.04, 0.035)}   # (z_mid, grasp_z)
MAXOPEN = {"banana": 0.06, "orange": 0.08, "mango": 0.08}


def P(*a):
    print(*a, flush=True)


def run(robot):
    # Phase 0: camera check
    r = calibrate_side(robot, MEAS_POS, MEAS_ROT)
    P("CAL", json.dumps({k: r[k] for k in r if k not in ("uv", "xyz", "rot", "pos")}))
    # Phase 1: measurement
    f = find_toys(robot, BOWL, 0.14)
    P("FIND", json.dumps(f))
    # Phases 2-4: fruits
    done = []
    for attempt in range(6):
        todo = [k for k in ("orange", "mango", "banana") if k not in done]
        if not todo:
            break
        f = find_toys(robot, BOWL, 0.14)["toys"]
        cand = [k for k in todo if k in f]
        if not cand:
            P("no fruit found", todo)
            break
        k = max(cand, key=lambda n: f[n]["n_px"])  # most visible first
        zm, gz = GRASP[k]
        t = transfer_object(robot, seed_uv=f[k]["pixel"], z_mid=zm, grasp_z=gz, dest_xyz=(COLANDER[0], COLANDER[1], 0),
                            release_z=0.15, region=(BOWL[0], BOWL[1], 0.12), walls=WALLS, max_opening=MAXOPEN[k],
                            round_obj=(k == "orange"))
        if t.get("refused"):   # harness: fingers would touch the wall -> once more with the soft wall check
            t = transfer_object(robot, seed_uv=f[k]["pixel"], z_mid=zm, grasp_z=gz, dest_xyz=(COLANDER[0], COLANDER[1], 0),
                                release_z=0.15, region=(BOWL[0], BOWL[1], 0.13), walls=WALLS, strict_walls=False,
                                max_opening=MAXOPEN[k], round_obj=(k == "orange"))
        P("XFER", k, json.dumps({x: t.get(x) for x in ("used_xyz", "used_yaw", "ok", "refused", "z_mid", "grasp_z", "pick", "steps")}))
        if t["ok"]:
            rep = basket_report(robot, BOWL, COLANDER)
            P("REPORT", json.dumps(rep))
            if k in rep["colander"]:
                done.append(k)
    # Phase 5: home + final check
    P("PARK", park(robot))
    P("FINAL", json.dumps(basket_report(robot, BOWL, COLANDER)))
