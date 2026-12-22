"""Blade/slot alignment planning and turning the power strip about a socket."""
import math
from library.skills.motion import safe_move, eef, radial_angle
from library.skills.reorient import rotate_yaw_held


def _wrap_half(a):
    """Wrap a line angle difference to (-pi/2, pi/2]."""
    a = (a + math.pi / 2) % math.pi - math.pi / 2
    return a


def blade_line_at(arm, socket_xy, sep_mode):
    """World angle (rad) of the line joining the two prong blades when `arm` holds the charger with the gripper
    horizontal (tilt 1.57) over socket_xy. With tilt 1.57 the gripper axis points radially away from the arm base
    and the fingers close tangentially, so the result depends only on the position:
      sep_mode 'across_fingers' (blades side by side along the finger-closing line when grasped) -> tangential,
      sep_mode 'stacked' (one blade above the other when the charger lay on the table) -> radial."""
    a = radial_angle(arm, socket_xy)
    return a + math.pi / 2 if sep_mode == "across_fingers" else a


def plan_alignment(arm, socket_xy, slot_line, sep_mode):
    """How far the strip must turn (about the socket, + = counter-clockwise seen from above) so the socket's slot
    line (angle of the line joining its two slots) matches the blade line. Returns {'blade_line', 'delta'};
    |delta| < 0.05 rad needs no turn."""
    b = blade_line_at(arm, socket_xy, sep_mode)
    return {"blade_line": b, "delta": _wrap_half(b - slot_line)}


def turn_strip(robot, arm, grasp_xy, strip_axis, delta, grasp_z=0.014, lift=0.012, open_width=0.075):
    """Grasp the power strip across its width at grasp_xy (fingers on its two long sides; strip_axis = angle of
    its long axis), lift it `lift`, turn it by `delta` rad about the grasp point, put it down, open, go up 8 cm.
    Grasp at the socket you will use, so that socket stays where it is. Ends at rest, gripper open, above.

    Returns {'held_opening' (should be ~ strip width 0.04-0.06), 'turned', 'eef_pos'}. Fails if the strip is
    too heavy / the cord pulls it (opening drops or strip did not turn: re-measure in the cameras)."""
    x, y = grasp_xy
    yaw = strip_axis + math.pi / 2
    robot.open_gripper(steps=10, arm=arm, width=open_width)
    safe_move(robot, [x, y, grasp_z + 0.08], arm=arm, yaw=yaw, tilt=0.0, extra_steps=25)
    safe_move(robot, [x, y, grasp_z], arm=arm, yaw=yaw, tilt=0.0)
    robot.close_gripper(steps=15, arm=arm)
    robot.wait(3)
    held = float(robot.state()[arm]["gripper_opening"])
    safe_move(robot, [x, y, grasp_z + lift], arm=arm, tilt=0.0)
    r = rotate_yaw_held(robot, arm, delta, max_inc=0.3)
    safe_move(robot, [x, y, grasp_z + 0.002], arm=arm, tilt=0.0)
    robot.open_gripper(steps=10, arm=arm, width=open_width)
    robot.wait(3)
    safe_move(robot, [x, y, grasp_z + 0.08], arm=arm, tilt=0.0)
    return {"held_opening": held, "turned": r["turned"], "eef_pos": list(eef(robot, arm))}
