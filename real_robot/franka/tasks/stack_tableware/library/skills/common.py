"""Motion helpers shared by the skills. Every function ends with the robot at rest."""
import math
import numpy as np

SAFE_Z = 0.28          # travel height of the tool point (above any stack of the tableware seen so far)


def state(robot):
    """robot.state() as a plain dict (shortcut)."""
    return robot.state()


def lift(robot, z=SAFE_Z):
    """Go straight up (or down) to height z at the current xy. Returns the move result."""
    p = robot.state()["eef_pos"]
    return robot.move_to([p[0], p[1], z], max_steps=150)


def travel(robot, xy, z=SAFE_Z, yaw=None):
    """Lift to z at the current xy, then move at height z to xy (yaw optional).

    Returns the last move result. Fails (reached False) if the pose is out of reach; check "reached"."""
    p = robot.state()["eef_pos"]
    if p[2] < z - 0.01:
        robot.move_to([p[0], p[1], z], max_steps=150)
    return robot.move_to([xy[0], xy[1], z], yaw=yaw, max_steps=250, segment_m=0.08)


def descend(robot, z, yaw=None, max_steps=200):
    """Vertical move to height z in short pieces (keeps the path straight). Returns the move result."""
    return robot.move_to(list(robot.state()["eef_pos"][:2]) + [z], yaw=yaw, max_steps=max_steps, segment_m=0.04)


def wrap_yaw(a):
    """Map an angle to [-pi/2, pi/2) (a grasp yaw and yaw+pi are the same)."""
    return (a + math.pi / 2) % math.pi - math.pi / 2


def finish(robot):
    """Open the gripper and return to the start posture. Returns robot.state()."""
    robot.open_gripper()
    robot.go_home()
    return robot.state()
