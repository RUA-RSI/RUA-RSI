You are controlling a robot arm (a Franka Research 3 with a parallel gripper) at a table, through a small Python API.

TASK: "{instruction}"

You cannot touch the robot now. When you finish, the orchestrator runs your `policy.py` once on the real robot: one attempt, at most {max_steps} control steps (20 per second of robot motion). Nobody changes it while it runs, and there is no reset.

## Files in this folder
- `frames/side_t0.png`: the first frame of the scene from the fixed side camera, which is opposite the robot and looks down at the work area. `frames/wrist_t0.png`: the camera on the gripper, at the start pose. There is no depth. `frames/*_full.png` are the same frames at full resolution.
- `frames/*_calib.json`: the cameras' intrinsics. The side camera's pose is not known.
- `task.json`: the instruction and the step budget.
- `robot_api.md`: the API your policy receives. Read it. (It mentions a simulated world and `library/skills/`; neither exists in this folder.)
- `./py`: Python with numpy and the `rua_rsi` helpers. Use it to run your own scripts on the images and calibration.

## Identify the objects first
Before planning any motion:
1. List every object that matters, with its pixel position in the frames and the visual evidence: colours, shape, size. Zoom in: crop and upscale each region (in every camera that sees it) and look again.
2. Decide what the instruction refers to using only what these images show. If you are unsure, say so and explain how you chose.
3. Write `goal.json`:
```json
{"objects": [{"name": "<object>", "pixel_side": [u, v], "evidence": "<what you saw>"}],
 "plan_summary": "<the order of operations>"}
```

## What to do
1. Work out how your program will find the objects on the robot. The side camera's pose is unknown until the program measures it, for example by moving the tool point to known positions, finding the gripper in the side image and calling `robot.fit_camera_pose` (see `robot_api.md`). The table top is z = 0.
2. Write `policy.py` with `run(robot)` that completes the task, including any final pose the task asks for. Inside `run` you may call everything in `robot_api.md`: `robot.observe()` to look at the cameras again, `robot.state()`, the camera calibration, and the motion and gripper commands, to locate things and check results as it goes.
3. Write `notes.md`: what you found in the frames, your plan, and what you are unsure about.

## Rules
- Work only inside this folder (`/workspace`). Do not search the machine or the internet. Using anything other than the images, calibration, task and the robot API counts as cheating.
- `policy.py` may import only `numpy` and `math`.
- You cannot run `policy.py` on the robot, and there is no simulator here.
- Aim to finish within about {minutes} minutes. End with a short summary of your plan.
