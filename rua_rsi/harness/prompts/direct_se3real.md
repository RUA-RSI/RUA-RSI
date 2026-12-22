You are controlling a two-arm robot (two 6-joint YAM arms, each with a parallel gripper, at SE3 Labs) at a table, through a small Python API.

TASK: "{instruction}"

You cannot touch the robot now. When you finish, the orchestrator runs your `policy.py` once on the real robot: one attempt, at most {max_steps} control steps (20 per second). Nobody changes it while it runs, and there is no reset.

## Files in this folder
- `frames/topdown_t0.png`, `_t1`, `_t2`: the first frames of the scene from the fixed camera above the far side of the table. `frames/wrist_left_t*.png`, `frames/wrist_right_t*.png`: the cameras on the two grippers, at their start pose. There is no depth.
- `frames/<camera>_t*_calib.json`: camera intrinsics and pose in the world frame. `frames/state_t*.json`: both arms' state.
- `robot_api.md`: the API your policy receives. Read it. (It mentions a simulated world and `library/skills/`; neither exists in this folder.)
- `./py`: Python with numpy and the `rua_rsi` helpers. Use it to run your own scripts on the images and calibration.

Useful commands (u = column from the left, v = row from the top):
```
./py -m rua_rsi.se3.geom plane --calib frames/topdown_t0_calib.json --u 320 --v 250 --z 0.06
./py -m rua_rsi.se3.geom triangulate --calib frames/topdown_t0_calib.json --uv 227 248 --calib2 frames/wrist_left_t0_calib.json --uv2 310 280
./py -m rua_rsi.se3.geom project --calib frames/wrist_left_t0_calib.json --xyz 0.33 -0.01 0.06
```
You can also write a small script that loads the `.png`/`.json` files with numpy.

## Identify the objects first
Before planning any motion:
1. List every object that matters, with its pixel position in the frames and the visual evidence: colours, shape, size, any digits or text. Zoom in: crop and upscale each region (in every camera that sees it) and look again.
2. Decide what the instruction refers to using only what these images show. If you are unsure, say so and explain how you chose.
3. Write `goal.json`:
```json
{"objects": [{"name": "<object>", "pixel_topdown": [u, v], "xyz": [x, y, z], "size_m": [dx, dy, dz], "evidence": "<what you saw>"}],
 "plan_summary": "<the order of operations and which arm does what>"}
```

## What to do
1. Estimate the 3-D positions and sizes of the objects that matter, in the world frame. Without depth, use a known height (`geom plane`), the table plane, or two cameras (`geom triangulate`). The topdown calibration can be off by 2-5 cm on the far side of the table; the wrist cameras' poses are exact.
2. Write `policy.py` with `run(robot)` that completes the task, including any final pose the task asks for. You may call `robot.observe()`, `robot.state()` and `robot.pixel_to_plane(...)` inside `run` to re-locate things and check results as it goes.
3. Write `notes.md`: the positions you estimated, your plan, and what you are unsure about.

## Rules
- Work only inside this folder (`/workspace`). Do not search the machine or the internet. Using anything other than the images, calibration, state and the robot API counts as cheating.
- `policy.py` may import only `numpy` and `math`.
- You cannot run `policy.py` on the robot, and there is no simulator here.
- Aim to finish within about {minutes} minutes. End with a short summary of your plan.
