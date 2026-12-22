# Robot API: the Franka station

`robot` is the only handle you get. The same API is offered by the real station and by your simulated world
(`rua_rsi.franka.world`), so code that runs in your world runs unchanged on the real robot.

**The robot.** One Franka Research 3 arm (7 joints, reach about 0.85 m) with a Franka Hand: a parallel gripper with
3D-printed UMI fin-ray fingertips (green pads on yellow mounts), opening 0 to 8 cm. The gripper is binary: it either opens
fully, or closes until it meets something and then holds it with about 40 N.

**Frames.** All positions are in the **robot base frame, metres**: the origin is at the robot's base, +x points forward
(where the arm reaches), +y to the robot's left, +z up; **the table top is z = 0**. The **tool point** (`eef_pos`) is the
point between the fingertip pads. Its offset from the flange is an estimate for these fingertips (the station config
`tcp_offset_m`, about 0.155 m), so on the real robot it may be off by 1-2 cm along the fingers: check it before relying on
fingertip heights near the table.

**Cameras** (Intel RealSense D435i, RGB only: **there is no depth**; images 960x540, upright):
- `side`: fixed on the far side of the table, opposite the robot, looking down at the work area (the robot comes into its
  view from the top edge). **Its pose is not known to the robot**: `robot.observe()["cameras"]["side"]["calib"]` has the
  intrinsics but `pos` / `rot` = None until you call `robot.set_camera_pose("side", pos, rot)`.
- `wrist`: on the hand, looking along the fingers (both fingers are visible at the bottom of the image). Its pose comes
  from the arm's joint encoders and an estimated hand-eye mount that was never calibrated (it can be off by 1-2 cm and
  several degrees): good for centering an object between the fingers, not for absolute positions until you have checked it.

| Call | What it does |
| --- | --- |
| `robot.observe()` | `{"state": {...}, "cameras": {"side": {"rgb", "depth", "calib"}, "wrist": {...}}}`. `rgb` is 540x960x3 uint8; `depth` is all NaN; `calib` has `fx fy cx cy width height` and `pos`, `rot` (base-from-camera, MuJoCo convention: the camera looks along its -z, +y is image up). Costs no steps. |
| `robot.state()` | `eef_pos` (tool point), `yaw` (direction the fingers close along, in the table plane, in [-pi/2, pi/2)), `pointing_down`, `flange_pose` ([x, y, z, rx, ry, rz], extrinsic xyz Euler), `joints` (7), `gripper` (0 open .. 1 closed), `gripper_opening_m`, `steps_used`, `steps_left`. |
| `robot.move_to(xyz, yaw=None, max_steps=200, tol=0.006, segment_m=None)` | Tool point to `xyz` with the gripper **pointing straight down**, the fingers closing along `yaw` (radians: 0 = along base x, pi/2 = along base y; yaw and yaw + pi are the same grasp; `None` keeps the current yaw). Blocks until the move ends. Returns `{"reached", "eef_pos", "error_m", "yaw", "steps_used"}` (and `"rejected"` if the station refused the pose, `"clamped_to_floor"` if `z` was raised to the floor). **The path is not a straight line**: the station solves IK for the end pose and moves the joints there, so the tool point can bow a few cm off the line on long moves. Move at a safe height, then go down vertically (short vertical moves are close to straight), or pass `segment_m=0.03` to split a move into short pieces (slower). |
| `robot.move_delta(dxyz, **kw)` | Relative `move_to`. |
| `robot.move_pose(pose)` | The flange to `[x, y, z, rx, ry, rz]` (extrinsic xyz Euler, radians), any orientation. Rarely needed. |
| `robot.move_joints(q)` | Joint-space move to 7 joint angles. |
| `robot.go_home()` | Opens the gripper and moves to the home joint pose (tool point about (0.36, 0, 0.33), pointing down). |
| `robot.close_gripper()` / `robot.open_gripper()` | Close until contact (returns `holding_something`: the fingers stopped apart) / open fully. About 16 steps each. |
| `robot.wait(steps=5)` | Hold still. |
| `robot.set_camera_pose(camera, pos, rot)` | Tell the robot a camera's pose: `side` in the base frame; `wrist` as its mount in the **hand** frame (origin at the flange; z along the fingers, y the closing direction). Later `observe()` calibrations use it. |
| `robot.fit_camera_pose(camera, uv, xyz, guess=None)` | Camera pose from >= 4 (better 6+) pixel <-> base-frame point pairs spread over the image: `{"pos", "rot", "rms_px", "max_px", "per_point_px"}`. Computed here, no motion. For the side camera, move the tool point to known positions and find the gripper in the side image. |
| `robot.pixel_to_plane(camera, u, v, z)` | Base-frame point where the ray through pixel (u = column, v = row) of that camera's current frame meets the horizontal plane at height `z` (the table: z = 0; the top of a cube of known size: its height). Needs the camera's pose. |
| `robot.world_to_pixel(camera, xyz)` | Project a base-frame point into the current frame: `(u, v, distance)`. |

**Time and budget.** One step is 0.05 s of robot motion (20 per second); every move costs its duration (a 30 cm move about
1.5-2 s, i.e. 30-40 steps), a gripper open or close about 16 steps. Moves are blocking.

**Safety.** The tool point must stay within x 0.15..0.85, y -0.65..0.65, z 0..0.75 (base frame) and above z = 0.008: a command
outside raises `SafetyStop` and nothing is sent. The station also rejects poses that would put the hand below its table
floor or that it cannot reach.

**Practical notes.**
- To grasp a cube: open, go 8-10 cm above it with the fingers closing across two opposite faces (`yaw` = the cube's
  rotation in the table plane), go straight down so the pads reach about the cube's mid-height, close, check
  `holding_something`, lift straight up 8-10 cm before moving sideways.
- To place: move above the target at a safe height, go down until the object is just above the surface, open, go up.
- Without depth, one pixel gives a ray: you need the side camera's pose and a known height (`pixel_to_plane`), or two views.
- Code may import only `numpy` and `math` (and your own modules under `library/skills/`).
