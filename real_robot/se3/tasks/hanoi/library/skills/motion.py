import math
import numpy as np


def move(robot, xyz, arm, yaw=0.0, tilt=0.0, tol=0.004):
    """One bounded straight move, ending at rest. Returns controller and state evidence; never proves contact success."""
    before = robot.state()
    start = before[arm]['eef_pos']
    if yaw is None:
        yaw = before[arm]['yaw']
    distance = float(np.linalg.norm(np.asarray(xyz)-start))
    result = robot.move_to(list(xyz), yaw=yaw, tilt=tilt, arm=arm,
                           max_steps=max(15, int(math.ceil(2*(8+100*distance)))), tol=tol)
    robot.wait(steps=3)
    state = robot.state()
    actual = state[arm]
    yaw_error = abs((actual['yaw']-yaw+math.pi/2) % math.pi-math.pi/2)
    return {'motion': result, 'state': state, 'target': list(xyz),
            'actual_error_m': float(np.linalg.norm(np.asarray(actual['eef_pos'])-xyz)),
            'yaw_error_rad': yaw_error, 'cost_steps': state['steps_used']-before['steps_used']}


def hover(robot, xy, z, arm, yaw=0.0, tilt=0.0):
    """Move at current/safe height, first raising if needed. Returns each bounded move; aborts gross errors."""
    p = list(robot.state()[arm]['eef_pos'])
    records = []
    if p[2] < z-0.005:
        p[2] = z
        r = move(robot, p, arm, yaw, tilt); records.append(r)
        if r['actual_error_m'] > .012 or not r['motion']['planned']:
            return {'ok': False, 'moves': records}
    r = move(robot, [xy[0], xy[1], z], arm, yaw, tilt); records.append(r)
    return {'ok': r['actual_error_m'] <= .012 and r['motion']['planned'], 'moves': records}


def descend_open(robot, xy, tool_z, width, arm, yaw=0.0, tilt=0.26):
    """Open and descend only; never close. Returns precise actual pose and yaw error for a visual single-layer check. Can stop short or rotate unexpectedly."""
    p = robot.state()[arm]['eef_pos']
    if np.linalg.norm(np.asarray(p[:2])-xy) > .010:
        return {'ok': False, 'reason': 'not centered above source'}
    robot.open_gripper(steps=12, arm=arm, width=width)
    return move(robot, [xy[0], xy[1], tool_z], arm, yaw, tilt, tol=.001)


def close_on_piece(robot, arm, min_tool_z, max_tool_z):
    """Close only after a human confirms one layer between fingers. Z band guards against a low/doubled grasp; returns opening and state, not proof of possession."""
    p = robot.state()[arm]['eef_pos']
    if not min_tool_z <= p[2] <= max_tool_z:
        return {'ok': False, 'reason': 'actual tool height outside approved band',
                'actual_z': p[2], 'approved_z': [min_tool_z, max_tool_z]}
    robot.close_gripper(steps=12, arm=arm)
    return {'ok': True, 'opening': robot.state()[arm]['gripper_opening'], 'state': robot.state()}


def lift(robot, z, arm, yaw=0.0, tilt=0.0):
    """Lift vertically off peg. Returns displacement evidence; cannot detect a slipped or doubled grasp."""
    p = list(robot.state()[arm]['eef_pos']); p[2] = z
    return move(robot, p, arm, yaw, tilt)


def lower(robot, xy, tool_z, arm, yaw=0.0, tilt=0.0):
    """Lower held piece vertically onto peg, keeping grip. Returns motion; inspect alignment and seating before release."""
    p = robot.state()[arm]['eef_pos']
    if np.linalg.norm(np.asarray(p[:2])-xy) > .010:
        return {'ok': False, 'reason': 'not above destination'}
    return move(robot, [xy[0], xy[1], tool_z], arm, yaw, tilt, tol=.001)


def release(robot, width, arm):
    """Open at a visually confirmed support height; no other motion. Returns state; piece may remain jammed."""
    robot.open_gripper(steps=12, arm=arm, width=width)
    robot.wait(steps=4)
    return {'state': robot.state()}
