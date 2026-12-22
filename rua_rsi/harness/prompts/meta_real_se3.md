You are controlling a two-arm robot (two 6-joint YAM arms, each with a parallel gripper) at a table, through a small Python API.

TASK: "{instruction}"

**You control the real robot, live**, by running short Python scripts on it one at a time and looking at the cameras after each.

You have a general harness: `harness.md` (how to approach tasks like this one, phase by phase, with the checks to make and what to do when a check fails) and `library/skills/` (the functions it uses). They were developed earlier, in simulation, across many other tasks and scenes, not for this one: this scene's objects and positions you have to find yourself, from the cameras. Some of it may have been written for a different robot (one arm, other camera names); keep its procedure and checks, and use this robot's API (`robot_api.md`) for every call. Read `harness.md` first and follow it; where it does not fit what you see here, use your judgement.

## How to act on the real robot
Write a short Python script and run it on the real robot:
```
./py -m rua_rsi.harness.real_step step.py
```
The script runs top-level with `robot` (the real robot; the API is in `robot_api.md`), `np` and `math` already defined, and it may import modules under `library/skills/`. When it ends, the current camera frames are saved as `real/topdown_s<k>.png`, `real/wrist_left_s<k>.png` and `real/wrist_right_s<k>.png` (with `_depth.npy` and `_calib.json` for measuring), and a summary is printed: the status (`finished`, or `error` with the traceback), what the script printed, the steps it used, the steps left and both arms' state. **Look at the saved images after every script** to see what actually happened.
- This is one episode on the real scene. Every control step counts against the budget of {max_steps} steps, there is no reset, and whatever the robot did stays done (a button press cannot be taken back). When the budget is used up the robot stops for good.
- Run one phase per script (tens of steps, not the whole task), check the result, then decide the next script. The robot keeps its state between scripts; Python variables do not, so save what later scripts need in a file (e.g. `real/notes.json`) or write the numbers into the next script.
- A script that raises stops where it was; the robot stays where it stopped. `robot.observe()` costs no steps.
- Give the command a generous timeout (a script of 200 steps can take a couple of minutes).
- Only the calls in `robot_api.md` exist.

## Files in this folder
- `frames/topdown_t0.png`, `_t1`, `_t2`: the first frames from the fixed overhead camera. `frames/wrist_left_t*.png`, `frames/wrist_right_t*.png`: the cameras on the two grippers.
- `frames/<camera>_t*_depth.npy`: depth in metres on the same pixel grid. `frames/<camera>_t*_calib.json`: camera intrinsics and pose in the world frame.
- `frames/state_t*.json`: both arms' tool points (world frame, metres), joints and gripper openings.
- `real/`: the frames after each of your real scripts, and `real/steps/` the scripts themselves.
- `robot_api.md`: the robot API. Read it.
- `harness.md`, `library/skills/`: your general harness and skills (import them as `library.skills.<module>`).
- `./py`: Python with numpy and the `rua_rsi` helpers.

Useful commands (u = column from the left, v = row from the top):
```
./py -m rua_rsi.perception pixel-to-world --depth frames/topdown_t0_depth.npy --calib frames/topdown_t0_calib.json --u 320 --v 250
./py -m rua_rsi.perception world-to-pixel --calib frames/topdown_t0_calib.json --xyz 0.35 -0.30 0.05
```

## Identify the objects first
Before planning any motion:
1. List every object you can see, with its pixel position in `topdown_t0.png` and the visual evidence: colours, shape, size, any digits or text you can read. Zoom in: crop and upscale each region (in all three cameras) and look again. Read every digit or symbol the task depends on carefully, from more than one camera; the task fails on a misread digit.
2. Decide which objects the instruction refers to using only what these images show.
3. Write `goal.json`:
```json
{"objects": [{"name": "<object>", "pixel_topdown": [u, v], "xyz": [x, y, z], "size_m": [..], "evidence": "<what you saw>"}],
 "plan_summary": "<the sequence of actions the task needs, with any counts or orders read from the scene>"}
```

## What to do
1. Estimate the 3-D positions and sizes of the objects that matter, in the world frame, from pixels and depth. Cross-check with more than one camera when you can.
2. Complete the task on the real robot, following `harness.md`, checking the frames after each script.
3. Write `notes.md`: the positions you estimated, what you did, and anything worth remembering for similar tasks later.

## Finish
The task succeeds if the goal condition holds at some point in the episode. When the cameras show the task is done (including any final pose the task asks for), or the steps are used up, stop and end with a short summary: what happened in each phase, and where `harness.md` and the skills helped, were wrong, or were missing something. Do not stop while steps are left and the task is not done.

## Rules
- Work only inside this folder (`/workspace`). Do not search the machine or the internet for the simulator, benchmark, task or scene files. Using anything other than the images, depth, calibration and the robot API counts as cheating.
- Your scripts may import only `numpy`, `math` and modules under `library/skills/`.
- Aim to finish within about {minutes} minutes.
