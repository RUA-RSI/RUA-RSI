"""A short, slow, supervised motion test of the adapter on the real robot (no LLM): ``./run_trial.sh <task> motion``.

It checks, before any trial, that RUA-RSI's commands do on your robot what they do in our simulation:
- ``go_home`` reaches the home joints, with the gripper pointing straight down;
- ``move_to`` puts the tool point where it is told (in the base frame), straight down, and turns the fingers to ``yaw``;
- the gripper closes and opens.

The arm moves only above the middle of the table (x = 0.45 m, y = 0, z between 0.30 and 0.20 m), well above any object.
Clear that space and keep the e-stop at hand.

**Tool-point check:** at the 0.20 m stop the script waits 8 seconds. Measure the height of the fingertip ends above the
table with a ruler. It should be about 0.20 m. If it is not, change ``tcp_offset_m`` in ``station.json`` by the
difference: fingertips lower than 0.20 m means the offset is too small.
"""

import math
import time


def run(robot):
    def show(tag, r=None):
        s = robot.state()
        print(f"{tag:12s} tool point {s['eef_pos']}  yaw {s['yaw']:+.2f}  pointing down {s['pointing_down']}  "
              f"gripper {s['gripper']:.2f}" + (f"  | {r}" if r is not None else ""))
        return s

    show("start")
    show("home", robot.go_home())
    for z in (0.30, 0.20):
        r = robot.move_to([0.45, 0.0, z], yaw=0.0)
        s = show(f"z={z:.2f}", r)
        assert r.get("rejected") is None, f"the station rejected the pose: {r['rejected']}"
        assert r["error_m"] < 0.01, f"the tool point is {r['error_m'] * 100:.1f} cm from the target"
        assert s["pointing_down"], "the gripper does not point down"
        if z == 0.20:
            print(">>> measure the fingertip height above the table now (should be about 0.20 m); waiting 8 s")
            time.sleep(8)
    r = robot.move_to([0.45, 0.0, 0.30], yaw=math.pi / 2)
    s = show("yaw=+90deg", r)
    assert abs(abs(s["yaw"]) - math.pi / 2) < 0.1, f"yaw is {s['yaw']:.2f}, expected about +-1.57"
    print(">>> the fingers should now close along the robot's left-right (base y) axis")
    show("close", robot.close_gripper())
    show("open", robot.open_gripper())
    show("home", robot.go_home())
    print("motion test passed")
