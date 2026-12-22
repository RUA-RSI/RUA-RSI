# Robot API

Your `policy.py` must define:

```python
def run(robot):
    ...
```

`robot` is the only handle you get. All positions are in the **world frame, metres**
(z is up). The same API is offered by the real scene and by your own simulated world
(`rua_rsi.world.SimRobot`), so a policy that runs in your world runs unchanged on the real scene.

| Call | What it does |
| --- | --- |
| `robot.observe()` | Current cameras and state: `{"state": {...}, "cameras": {"agentview": {"rgb", "depth", "calib"}, "wrist": {...}}}`. `rgb` is HxWx3 uint8 (upright), `depth` is metres, `calib` as in `frames/*_calib.json`. |
| `robot.state()` | `eef_pos` (gripper point between the fingertips), `gripper_opening_m`, `gripper_command`, `steps_used`, `steps_left`. |
| `robot.move_to(xyz, yaw=None, max_steps=120, tol=0.006)` | Servo the gripper point to `xyz` in a straight line. `yaw` (radians, about world z) rotates the gripper; leave `None` to keep the current orientation. Returns `{"reached", "eef_pos", "steps_used"}`. |
| `robot.move_delta(dxyz, ...)` | Relative move. |
| `robot.open_gripper(steps=15)` / `robot.close_gripper(steps=15)` | Open / close the parallel gripper (fingers open along world y, max opening about 8 cm). The gripper holds its position while closing. |
| `robot.wait(steps=5)` | Hold still. |
| `robot.step_raw([dx, dy, dz, droll, dpitch, dyaw, grip])` | One low-level step, values in [-1, 1] (1.0 = 5 cm / 0.5 rad offset of the goal; grip > 0 closes). Rarely needed. |
| `robot.pixel_to_world(camera, u, v)` | 3-D point under pixel (u = column, v = row) of the **current** frame. |
| `robot.world_to_pixel(camera, xyz)` | Project a world point into the current frame: `(u, v, depth)`. |

Budget: every control step counts (20 steps per second). `move_to` uses about 1 step per 2–3 cm.
When the budget runs out the episode ends.

Practical notes:
- The gripper points straight down. Approach objects from above (for example 8–10 cm above), descend, close, then lift before moving sideways.
- `eef_pos` is the point between the fingertips: to grasp an object, put that point at roughly the object's centre height (not its top).
- Depth gives the visible surface, which is closer to the camera than the object's centre.
- `policy.py` may import only `numpy` and `math`.
