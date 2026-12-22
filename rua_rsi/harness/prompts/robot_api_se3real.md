# Robot API: the two-arm YAM station

`robot` is the only handle you get. All positions are in the **world frame, metres**: x points away from the arms
(across the table), y to the left as seen from behind the arms, z up; **the table top is z = 0**. The same API is offered
by the real station and by your own simulated world (`rua_rsi.se3.world`), so code that runs in your world runs unchanged
on the real robot.

The robot: two 6-joint YAM arms, each with a parallel (linear) gripper that opens to about 9 cm between the fingers. The
**left arm's base is at (0, 0, 0)** and the **right arm's base at (0, -0.61, 0)**; both face +x. Each arm reaches up to about
0.55 m from its base. The arms start folded at their home pose (gripper about 0.25 m in front of the base, 0.17 m up).

| Call | What it does |
| --- | --- |
| `robot.observe()` | Current cameras and state: `{"state": {...}, "cameras": {"topdown": {"rgb", "depth", "calib"}, "wrist_left": {...}, "wrist_right": {...}}}`. `rgb` is 360x640x3 uint8 (upright); `calib` as in `frames/*_calib.json`. **There is no depth**: `depth` is all NaN. Costs no steps. |
| `robot.state()` | `state["left"]` / `state["right"]`: `eef_pos` (the tool point between the fingertips), `yaw`, `joints` (6 angles, rad), `gripper_opening` (m between the fingers), `gripper_command`; plus `steps_used`, `steps_left`. |
| `robot.move_to(xyz, yaw=None, max_steps=200, tol=0.006, arm="right", tilt=None)` | Move one arm's tool point to `xyz` in a straight line (at most 0.2 m/s) with the gripper pointing down. `yaw` (radians) is the direction in the table plane along which the fingers close (0 = along world x, pi/2 = along world y; a gripper is symmetric, so yaw and yaw + pi are the same); `None` keeps the current one. `tilt` (radians, default 0.26 = 15 deg) is how far the gripper leans away from its arm's base; 0 points it straight down (best for lifting a piece straight off a peg, but the arm reaches less far that way). The move ends within `tol` of `xyz` or reports why not. Returns `{"reached", "planned", "eef_pos", "error_m", "steps_used"}`; `planned: False` means part of the line was out of reach. |
| `robot.move_both(left_xyz, right_xyz, left_yaw=None, right_yaw=None, max_steps=200, tol=0.006, left_tilt=None, right_tilt=None)` | Move both arms at the same time. |
| `robot.move_delta(dxyz, arm="right", ...)` | Relative move of one arm's tool point. |
| `robot.open_gripper(steps=12, arm="right", width=None)` / `robot.close_gripper(steps=12, arm="right")` | Open a gripper fully, or to `width` metres between the fingers (useful where fully open fingers would hit a neighbouring object); close it (`arm="both"` for both). Closing on an object holds it with the gripper's force. |
| `robot.go_home(arm="both", max_steps=120)` | Joint-space move back to the folded start pose. |
| `robot.wait(steps=5)` | Hold still. |
| `robot.step_raw(action14)` | One control step of joint targets: left 6 joints (rad), left gripper (0 closed .. 1 open), right 6 joints, right gripper. Rarely needed. |
| `robot.pixel_to_plane(camera, u, v, z)` | World point where the ray through pixel (u = column, v = row) of that camera's **current** frame meets the horizontal plane at height `z` (e.g. the table, z = 0, or the top of an object of known height). |
| `robot.world_to_pixel(camera, xyz)` | Project a world point into the current frame: `(u, v, distance along the optical axis)`. |

Cameras (RealSense D405, RGB only here): `topdown` is fixed on a gantry above the far side of the table, looking down at
the work area; `wrist_left` / `wrist_right` ride on the grippers (they look past the fingers, ahead of the gripper). Their
calibrations differ in quality: a **wrist camera's pose is exact** (CAD mount plus the arm's joint encoders, so it moves
with the arm), while the **topdown camera's pose is an estimate fitted to the robot itself and can be off by 2-5 cm** on the
far side of the table. To measure a position well, look at it with a wrist camera from 10-25 cm away, or combine two
cameras (`rua_rsi.se3.geom triangulate`).

Motion and safety limits (the station's controller; your world runs the same controller, so they hold in both):
- **Joint speed**: no joint moves more than 0.12 rad in one step (2.4 rad/s). A command that needs more is spread over
  several steps (so a big wrist or arm reconfiguration costs extra steps).
- **Wrist half-turns**: the gripper is symmetric, so for every pose the controller takes whichever of the two equivalent
  wrist angles (`yaw` or `yaw + pi`) is nearer the current joints: the fingers close along the requested line either way,
  but `state()[arm]["yaw"]` may read `yaw + pi` and the wrist camera may then look from the other side of the gripper.
- **Contact**: when an arm stalls against something during a move (its commanded tool point keeps going while the measured
  one has stopped, more than 8 mm behind), the move stops pushing and returns `"blocked": True` with `"reached": False`.
  To press a button, aim a little below where you expect contact; the fingertips stop on it and push only a few mm.
- **Floor**: a move never aims the tool point below z = 0.012 (lower targets are raised to it and the result says
  `"clamped_to_floor"`), and no command ever puts it below z = 0.008.
- **Workspace**: the tool points stay within x 0.05..0.70, y -0.95..0.35, z <= 0.45, and at least 10 cm from each other.
  A command that would leave this raises `SafetyStop` and is not sent; the arm stays where it was.

Time: one control step is 0.05 s (20 per second); every step counts against the budget. `move_to` costs about one step per
centimetre (straight lines at 0.2 m/s) plus a few steps to settle; a gripper open or close costs its `steps`.

Practical notes:
- Use the arm on the object's side: the left arm for objects at y > -0.30, the right arm for y < -0.30 (either near the
  middle). Keep the arm you are not using at home or well away, so the two arms do not collide in the middle.
- The tool point is between the fingertips; the fingertips reach about 2 mm below it when the gripper points down, and the
  finger plates are about 2.7 cm wide and 5 cm tall above that. To push or press something from above, close the gripper
  first and press with the closed fingertips.
- To grasp, open, come down from about 8-10 cm above, close, lift before moving sideways.
- Without depth, a pixel gives a ray: you need a second camera, a known height (`pixel_to_plane`) or the table plane to
  get a 3-D point.
- Your code may import only `numpy` and `math` (and your own modules under `library/skills/`).
