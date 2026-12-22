## This scene: two arms at a table (ARX X5)
- The robot has **two arms**, `"left"` (world x < 0, base at about (-0.30, -0.45, 0.765)) and `"right"` (x > 0, base at
  about (0.30, -0.45, 0.765)), each a 6-joint arm with a parallel gripper. They stand at the table's near edge and face
  +y; the table top is at z of about 0.765. `frames/state_t0.json` gives each gripper's start position. Each arm works
  best on its own side of the table (reach about 0.6 m from its base); use the arm on the object's side (either arm
  for objects near the centre line x = 0).
- Every arm call takes `arm="left"` or `arm="right"` (default `"right"`): `robot.move_to(xyz, yaw=None, max_steps=120,
  tol=0.006, arm=...)`, `robot.move_delta(dxyz, arm=...)`, `robot.open_gripper(steps=8, arm=...)`,
  `robot.close_gripper(steps=8, arm=...)`. `robot.move_both(left_xyz, right_xyz, left_yaw=None, right_yaw=None,
  max_steps=120)` moves both arms at the same time; `wait` holds both. `close_gripper`/`open_gripper` also take
  `arm="both"`.
- `move_to` moves the gripper point (the centre between the gripping faces) to `xyz` with the gripper pointing straight
  down, along a collision-free joint path planned for you. `yaw` (radians, about world z) turns the gripper relative to
  its straight-down reference orientation (at yaw 0 the fingers open and close along world x); `None` keeps the
  current yaw. It returns `{"reached", "planned", "eef_pos", "error_m", "steps_used"}`; `planned: False` means no path was found (out of reach, joint limits or a collision): try a
  nearer or higher point. `max_steps` caps the move's duration; a move needs about one step per 0.05 rad of the
  largest joint's travel, and a move squeezed into fewer steps may lag behind.
- The arms **start with their grippers pointing forward (+y), not down**; the first `move_to` turns a gripper down.
  `robot.go_home(arm="both")` (or `arm="left"`/`"right"`) brings an arm back to its exact start pose (its start joints:
  position and orientation; a gripper lower than z 0.88 is lifted first). When a task asks for the arms back where they
  started, finish with `go_home`: `move_to` the start position would leave the gripper pointing down.
- `robot.state()` has one entry per arm: `state["left"]` / `state["right"]` with `eef_pos`, `yaw`, `tool_tilt_deg`
  (0 = pointing straight down, 90 = horizontal), `gripper_command` (1 = open, 0 = closed), `gripper_reading` (RoboDojo
  reports the command as limited near the fingers: closed on an object w m wide about (w / 2 - 0.0008) / 0.054, e.g.
  0.44 for 5 cm; about 0 when closed on nothing or on something thin) and `joints`; the top-level `eef_pos` is the right arm's.
  `robot.step_raw` takes 14 joint targets (left 6 joints + gripper 0..1, right 6 joints + gripper 0..1).
- Cameras: `agentview` is the fixed head camera; `wrist` is on the right gripper and `wrist_left` on the left one.
- Time: one control step is 0.04 s (25 per second). A gripper open or close takes about 8 steps.
- Some tasks ask for several things in order, or for the arms to return to where they started at the end: read the
  instruction closely; `frames/state_t0.json` has the start positions, and `go_home` returns there.
