"""Small motion helpers shared by the skills."""
import math


def wrap_yaw(a):
    """Wrap a grasp yaw to [-pi/2, pi/2) (yaw and yaw+pi are the same grasp)."""
    return (a + math.pi / 2) % math.pi - math.pi / 2


def safe_move(robot, xyz, yaw=None, travel_z=0.15, max_steps=250, segment_m=None):
    """Lift straight up to travel_z (if lower), travel at travel_z (segment_m: split into short pieces,
    gentler when carrying), go straight down to xyz.
    Returns the last move_to result (dict) plus 'ok'."""
    s = robot.state()
    p = s["eef_pos"]
    if p[2] < travel_z - 0.01:
        robot.move_to([p[0], p[1], travel_z], max_steps=max_steps)
    kw = {} if segment_m is None else {"segment_m": segment_m}
    r = robot.move_to([xyz[0], xyz[1], max(travel_z, xyz[2])], yaw=yaw, max_steps=max_steps, **kw)
    if xyz[2] < travel_z - 0.005:
        r = robot.move_to(list(xyz), yaw=yaw, max_steps=max_steps)
    r = dict(r)
    r["ok"] = bool(r.get("reached")) and not r.get("rejected")
    return r


def home(robot):
    """Lift straight up to 0.15 m if low, then robot.go_home() (opens the gripper).
    Returns robot.state() after."""
    p = robot.state()["eef_pos"]
    if p[2] < 0.14:
        robot.move_to([p[0], p[1], 0.15])
    robot.go_home()
    return robot.state()
