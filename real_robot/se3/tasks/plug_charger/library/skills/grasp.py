"""Top-down grasp and lift."""
import numpy as np
from library.skills.motion import safe_move, eef


def grasp_top(robot, xyz, yaw, arm="right", grasp_z=0.013, approach_h=0.09, open_width=None,
              lift_z=0.10, min_opening=0.008, close_steps=15):
    """Open, come down above xyz (gripper pointing down, tilt 0, fingers closing along `yaw`), close at
    grasp_z, lift straight up to lift_z. Ends at rest, holding.

    Returns {'holding': bool, 'opening': gripper opening after lift (m), 'eef_pos', 'moves': [...]}.
    holding is False when the fingers closed to < min_opening (missed the object, or it slipped).
    Fails when xyz is off by more than ~1.5 cm across the fingers (fingers land on top of the object; the
    descent then reports blocked) or along them (object misses the 2.7 cm-wide finger plates).
    """
    x, y = float(xyz[0]), float(xyz[1])
    moves = []
    if open_width is None:
        robot.open_gripper(steps=10, arm=arm)
    else:
        robot.open_gripper(steps=10, arm=arm, width=open_width)
    moves.append(safe_move(robot, [x, y, grasp_z + approach_h], arm=arm, yaw=yaw, tilt=0.0, extra_steps=20))
    moves.append(safe_move(robot, [x, y, grasp_z], arm=arm, yaw=yaw, tilt=0.0))
    robot.close_gripper(steps=close_steps, arm=arm)
    robot.wait(3)
    moves.append(safe_move(robot, [x, y, lift_z], arm=arm, tilt=0.0))
    robot.wait(3)
    op = float(robot.state()[arm]["gripper_opening"])
    return {"holding": op > min_opening, "opening": op, "eef_pos": list(eef(robot, arm)),
            "blocked_on_descent": bool(moves[1].get("blocked", False)), "moves": moves}
