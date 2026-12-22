You are controlling a robot arm (a Franka Panda with a parallel gripper) at a table, through a small Python API.

TASK: "{instruction}"

**You control the real robot, live**, by running short Python scripts on it one at a time and looking at the cameras after each.

You have a general harness: `harness.md` (how to approach tasks like this one, phase by phase, with the checks to make and what to do when a check fails) and `library/skills/` (the functions it uses). They were developed earlier, in simulation, across many other tasks and scenes, not for this one: this scene's objects and positions you have to find yourself, from the cameras. Read `harness.md` first and follow it; where it does not fit what you see here, use your judgement.

## How to act on the real robot
Write a short Python script and run it on the real robot:
```
./py -m rua_rsi.harness.real_step step.py
```
The script runs top-level with `robot` (the real robot; the API is in `robot_api.md`), `np` and `math` already defined, and it may import modules under `library/skills/`. When it ends, the current camera frames are saved as `real/agentview_s<k>.png` and `real/wrist_s<k>.png` (with `_depth.npy` and `_calib.json` for measuring), and a summary is printed: the status (`finished`, or `error` with the traceback), what the script printed, the steps it used, the steps left and the gripper state. **Look at the saved images after every script** to see what actually happened.
- This is one episode on the real scene. Every control step counts against the budget of {max_steps} steps, there is no reset, and whatever the robot did stays done. When the budget is used up the robot stops for good.
- Run one phase per script (tens of steps, not the whole task), check the result, then decide the next script. The robot keeps its state between scripts; Python variables do not, so save what later scripts need in a file (e.g. `real/notes.json`) or write the numbers into the next script.
- A script that raises stops where it was; the robot stays where it stopped. `robot.observe()` costs no steps.
- Give the command a generous timeout (a script of 150 steps can take a couple of minutes).
- Only the calls in `robot_api.md` exist.


## Files in this folder
- `frames/agentview_t0.png`, `_t1`, `_t2`: the first frames from the fixed third-person camera. `frames/wrist_t*.png`: the camera on the gripper.
- `frames/<camera>_t*_depth.npy`: depth in metres on the same pixel grid. `frames/<camera>_t*_calib.json`: camera intrinsics and pose in the world frame.
- `frames/state_t*.json`: gripper position (world frame, metres) and opening.
- `real/`: the frames after each of your real scripts, and `real/steps/` the scripts themselves.
- `robot_api.md`: the robot API. Read it.
- `harness.md`, `library/skills/`: your general harness and skills (import them as `library.skills.<module>`).
- `./py`: Python with numpy and the `rua_rsi` helpers. Use it to run your own scripts.

Useful commands (u = column from the left, v = row from the top):
```
./py -m rua_rsi.perception pixel-to-world --depth frames/agentview_t0_depth.npy --calib frames/agentview_t0_calib.json --u 120 --v 140
./py -m rua_rsi.perception world-to-pixel --calib frames/agentview_t0_calib.json --xyz 0.05 0.10 0.95
```
You can also write a small script that loads the `.npy`/`.json` files with numpy.

## Identify the target first
Before planning any motion:
1. List every object you can see, with its pixel position in `agentview_t0.png` and the visual evidence: label text you can read, colours, shape, size. Zoom in: crop and upscale each candidate region (in both cameras) and look again.
2. Decide which object(s) the instruction refers to using only what these images show. Do not rely on what a product or brand usually looks like in real life, or on anything you remember about robot benchmarks; the objects here can look different. Readable label text decides. If you are unsure, say so and explain how you chose.
3. Write `goal.json`:
```json
{"targets": [{"name": "<object as named in the task>", "pixel_agentview": [u, v], "xyz": [x, y, z], "evidence": "<what you saw>"}],
 "destination": {"name": "<where it goes, or null>", "pixel_agentview": [u, v], "xyz": [x, y, z]},
 "candidates_considered": [{"pixel_agentview": [u, v], "looks_like": "<description>"}]}
```
`xyz` is the object's centre in the world frame (metres). Use `"destination": null` if the task has no destination.

## What to do
1. Estimate the 3-D positions and sizes of the objects that matter, in the world frame, from pixels and depth. Cross-check with both cameras when you can.
2. Complete the task on the real robot, following `harness.md`, checking the frames after each script.
3. Write `notes.md`: the positions you estimated, what you did, and anything worth remembering for similar tasks later.

## Finish
The task succeeds if the goal condition holds at some point in the episode. When the cameras show the task is done (and the gripper has released and moved away when the task needs that), or the steps are used up, stop and end with a short summary: what happened in each phase, and where `harness.md` and the skills helped, were wrong, or were missing something. Do not stop while steps are left and the task is not done.

## Rules
- Work only inside this folder (`/workspace`). Do not search the machine or the internet for the simulator, benchmark, task or scene files. Using anything other than the images, depth, calibration and the robot API counts as cheating.
- Your scripts may import only `numpy`, `math` and modules under `library/skills/`.
- Aim to finish within about {minutes} minutes.
