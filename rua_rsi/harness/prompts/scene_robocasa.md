
## This scene: a kitchen, and the arm is on a wheeled base
- The scene is a kitchen (counters, cabinets, drawers, appliances), not a table top. Fixtures such as doors, drawers,
  knobs, levers and buttons are part of the scene and move only when the robot pushes or pulls them.
- **Open and close all the way.** "Open" means to the end of its travel and "close" means fully shut: keep pulling or
  pushing until the fixture itself stops (the move is blocked while the gripper still holds or presses it), not until
  it looks open or shut. If the arm runs out of reach first, move the base and continue. Then confirm how far it moved
  from depth or the measured handle position, not from the picture alone: a door or drawer that looks shut or open
  can still be several centimetres or degrees short.
- **Put objects well inside where they go.** When you place an object in or on something (a plate, a pan, a bowl,
  a basket, a shelf, a sink), put it near the middle of it, resting in a stable pose (lying flat, not standing on an
  edge or on the rim), then release it and move the gripper away. Check in the cameras that it stays there.
- The arm is mounted on a wheeled base. The cameras `agentview` (left), `agentview_right` and `agentview_center` ride on
  the base (they move with it); the robot's own arm often hides part of one view, so check the others.
  `robot.state()` and `frames/state_t*.json` also give `base_pos` and `base_yaw` (radians about world z).
- The gripper fingers open along the base's left-right axis (not world y) unless you rotate them with `yaw`.
- **Tilting the hand.** `move_to` controls position and yaw only. To roll or pitch the gripper (e.g. to hook a handle,
  reach under something or pour), use `robot.step_raw([dx, dy, dz, droll, dpitch, dyaw, grip])` (base frame, each in
  [-1, 1], grip > 0 closes): one step of the arm's operational-space controller towards a goal offset of up to 5 cm
  and 0.5 rad. `state()` gives `eef_quat_xyzw` (with the hand pointing down: x forward, z down). A later `move_to`
  with `yaw` keeps the tilt.
- **Steps.** The step budget is RoboCasa's own (1000 control steps); every `move_to`, gripper and base call counts.
- **Blocked moves stop.** On this robot `move_to` stops when the gripper has made no progress (less than 2 mm in 10
  steps) and returns `"blocked": True` (with `"reached": False`). Check the result: a blocked descent usually means
  the gripper sits on something higher than you thought (a rim, a handle, the counter) — re-measure before retrying.
- **Driving the base.** The arm reaches roughly 0.3–0.9 m in front of the base. If the target is out of reach, use
  `robot.move_base_by(forward_m, left_m, turn_rad, max_steps=150)`: it drives the base by that distance in the base's
  own frame (forward, left, metres), then turns (radians, counter-clockwise), closed-loop on the measured base pose,
  and returns `reached`, `blocked`, `base_pos`, `base_yaw`, `steps_used` (about 3 cm or 0.06 rad per step). The base
  often starts against a counter, so driving forward may be blocked. After any base move, call `robot.observe()` and
  re-measure the target before reaching: the cameras moved with the base. (`robot.move_base(forward, left, turn,
  steps)` drives open-loop with velocity commands in [-1, 1]; at 1.0 it covers about 3.6 cm or 0.066 rad per step,
  much less than proportionally at lower commands, and drifts while turning, so prefer `move_base_by`.)
- **Your world's robot is this robot** (world modes). When practice (and `SimRobot`) loads your world it takes your
  world's floating gripper out and puts this robot in, as the real scene runs it: the wheeled base, torso, Panda arm
  and hand, at the first frame's base pose and arm joints, with the real controller, so `move_to`, `step_raw`, the
  gripper and the base move there as on the real robot, a held object's weight acts on the arm, and the arm and base
  collide with your fixtures. The cameras ride on its base and hand as on the real robot, so all four render. Keep
  building the world as described (with its gripper); what is near the robot matters most: the counter edge and the
  fixtures the arm reaches into. The practice report lists `robot_touches_world_at_start` when your world overlaps
  the robot at the start: the real robot starts free, so fix the world there.
