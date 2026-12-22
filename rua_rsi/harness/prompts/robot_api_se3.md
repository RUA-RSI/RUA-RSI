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
| `robot.observe()` | Current cameras and state: `{"state": {...}, "cameras": {"topdown": {"rgb", "depth", "calib"}, "wrist_left": {...}, "wrist_right": {...}}}`. `rgb` is 360x640x3 uint8 (upright), `depth` is metres along the optical axis (NaN where unknown), `calib` as in `frames/*_calib.json`. Costs no steps. |
| `robot.state()` | `state["left"]` / `state["right"]`: `eef_pos` (the tool point between the fingertips), `yaw`, `joints` (6 angles, rad), `gripper_opening` (m between the fingers), `gripper_command`; plus `steps_used`, `steps_left`. |
| `robot.move_to(xyz, yaw=None, max_steps=200, tol=0.006, arm="right", tilt=None)` | Move one arm's tool point to `xyz` in a straight line (at most 0.2 m/s) with the gripper pointing down. `yaw` (radians) is the direction in the table plane along which the fingers close (0 = along world x, pi/2 = along world y; a gripper is symmetric, so yaw and yaw + pi are the same); `None` keeps the current one. `tilt` (radians, default 0.26 = 15 deg) is how far the gripper leans away from its arm's base; 0 points it straight down (best for lifting a piece straight off a peg, but the arm reaches less far that way). The move ends within `tol` of `xyz` or reports why not. Returns `{"reached", "planned", "eef_pos", "error_m", "steps_used"}`; `planned: False` means part of the line was out of reach. |
| `robot.move_both(left_xyz, right_xyz, left_yaw=None, right_yaw=None, max_steps=200, tol=0.006, left_tilt=None, right_tilt=None)` | Move both arms at the same time. |
| `robot.move_delta(dxyz, arm="right", ...)` | Relative move of one arm's tool point. |
| `robot.open_gripper(steps=12, arm="right", width=None)` / `robot.close_gripper(steps=12, arm="right")` | Open a gripper fully, or to `width` metres between the fingers (useful where fully open fingers would hit a neighbouring object); close it (`arm="both"` for both). Closing on an object holds it with the gripper's force. |
| `robot.go_home(arm="both", max_steps=120)` | Joint-space move back to the folded start pose. |
| `robot.wait(steps=5)` | Hold still. |
| `robot.step_raw(action14)` | One control step of joint targets: left 6 joints (rad), left gripper (0 closed .. 1 open), right 6 joints, right gripper. Rarely needed. |
| `robot.pixel_to_world(camera, u, v)` | 3-D point under pixel (u = column, v = row) of the **current** frame of that camera, from its depth. |
| `robot.world_to_pixel(camera, xyz)` | Project a world point into the current frame: `(u, v, depth)`. |

Cameras: `topdown` is fixed above the far side of the table looking down at the work area; `wrist_left` / `wrist_right` ride on
the grippers (they look past the fingers, ahead of the gripper). They are RealSense D405 cameras: depth is good within about
0.1-0.6 m, noisy and with holes beyond.

Time: one control step is 0.05 s (20 per second); every step counts against the budget. `move_to` costs about one step per
centimetre (straight lines at 0.2 m/s) plus a few steps to settle; a gripper open or close costs its `steps`.

Practical notes:
- Use the arm on the object's side: the left arm for objects at y > -0.30, the right arm for y < -0.30 (either near the
  middle). Keep the arm you are not using at home or well away, so the two arms do not collide in the middle.
- The tool point is between the fingertips; the fingertips reach about 2 mm below it when the gripper points down, and the
  finger plates are about 2.7 cm wide and 5 cm tall above that. To push or press something from above, close the gripper
  first and press with the closed fingertips.
- To grasp, open, come down from about 8-10 cm above, close, lift before moving sideways.
- Depth gives the visible surface (the top of an object seen from above), not its centre.
- Your code may import only `numpy` and `math` (and your own modules under `library/skills/`).
