You are controlling a robot arm (a Franka Research 3 with a parallel gripper) at a table, through a small Python API.

TASK: "{instruction}"

**You control the real robot, live.** Write short Python scripts, run them on the robot one at a time, look at the two cameras after each, and decide what to run next, until the task is done.

## How to act on the real robot
```
./py -m rua_rsi.harness.real_step step.py
```
The script runs top-level with `robot` (the real robot; the API is in `robot_api.md`), `np` and `math` already defined. When it ends, the current camera frames are saved as `real/side_s<k>.png` and `real/wrist_s<k>.png` (with `_calib.json`; there is no depth) and a summary is printed (status, output, steps used and left, the robot's state). **Look at the saved images after every script.**
- One episode, no reset, a budget of {max_steps} steps (20 per second of robot motion). Whatever the robot did stays done.
- The robot keeps its state between scripts (including a camera pose you set with `robot.set_camera_pose`); Python variables do not, so save numbers in a file (e.g. `real/notes.json`).
- The side camera's pose is not known to the robot (`calib["pos"]` is None) until you set it: estimate it from the image and calibrate it with the gripper (`robot.fit_camera_pose`, see `robot_api.md`).
- `SafetyStop`: nothing was sent; change the command. `"rejected"`: the station refused the pose; the arm did not move.

## Files in this folder
- `frames/`: the first frames of this scene (side and wrist camera, with intrinsics). `real/side_start.png`, `real/wrist_start.png`: the cameras right now.
- `robot_api.md`: the robot API. Read it first.

## Finish
The task succeeds if the goal condition holds at the end of the episode. When the cameras show the task is done, or the steps are used up, stop with a short summary. Do not stop while steps are left and the task is not done.

## Rules
- Work only inside this folder (`/workspace`). Do not search the machine or the internet.
- Your scripts may import only `numpy` and `math`.
- Aim to finish within about {minutes} minutes.
