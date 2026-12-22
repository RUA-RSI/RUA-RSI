You are controlling a two-arm robot (two 6-joint YAM arms, each with a parallel gripper, at SE3 Labs) at a table, through a small Python API.

TASK: "{instruction}"

**You control the real robot, live**, by running short Python scripts on it one at a time and looking at the cameras after each.

You have a general harness: `harness.md` (how to approach tasks on this station, phase by phase, with the checks to make and what to do when a check fails) and `library/skills/` (the functions it uses). They were developed earlier, in simulation, across several tasks of this station, not for this scene: its objects, positions and sizes you have to find yourself, from the cameras. Some of it may have been written for a different robot (one arm, other camera names, depth); keep its procedure and checks, and use this robot's API (`robot_api.md`) for every call. Read `harness.md` first and follow it; where it does not fit what you see here, use your judgement.

## How to act on the real robot
Write a short Python script and run it on the robot:
```
./py -m rua_rsi.harness.real_step step.py
```
The script runs top-level with `robot` (the real robot; the API is in `robot_api.md`), `np` and `math` already defined, and it may import modules under `library/skills/`. When it ends, the current camera frames are saved as `real/topdown_s<k>.png`, `real/wrist_left_s<k>.png` and `real/wrist_right_s<k>.png` (with `_calib.json`; there is no depth), and a summary is printed: the status (`finished`, or `error` with the traceback), what the script printed, the steps it used, the steps left and both arms' state. **Look at the saved images after every script** to see what actually happened.
- This is one episode on the real robot. Every control step counts against the budget of {max_steps} steps, there is no reset, and whatever the robot did stays done. When the budget is used up the robot stops for good.
- Run one phase per script (tens of steps, not the whole task), check the result, then decide the next script. The robot keeps its state between scripts; Python variables do not, so save what later scripts need in a file (e.g. `real/notes.json`) or write the numbers into the next script.
- A script that raises stops where it was; the robot stays where it stopped. A `SafetyStop` error means a command would have left the safe workspace or brought the two arms too close: nothing was sent; change the command. `robot.observe()` costs no steps.
- Give the command a generous timeout (a script of 200 steps takes at least 10 seconds of robot motion).
- Only the calls in `robot_api.md` exist.

## Files in this folder
- `frames/topdown_t0.png`, `_t1`, `_t2`: the first frames from the fixed overhead camera; `frames/wrist_left_t*.png`, `frames/wrist_right_t*.png`: the cameras on the two grippers; `frames/<camera>_t*_calib.json`: each camera's intrinsics and pose in the world frame; `frames/state_t*.json`: both arms' tool points, joints and gripper openings. There is **no depth**.
- `real/topdown_start.png`, `real/wrist_left_start.png`, `real/wrist_right_start.png`: the cameras right now, before your first script. `real/`: the frames after each of your scripts, and `real/steps/` the scripts themselves.
- `robot_api.md`: the robot API, with the cameras' calibration quality and the motion and safety limits. Read it.
- `harness.md`, `library/skills/`: your general harness and skills (import them as `library.skills.<module>`).
- `./py`: Python with numpy and the `rua_rsi` helpers, e.g. `./py -m rua_rsi.se3.geom plane --calib <calib.json> --u U --v V --z Z` (the world point where a pixel's ray meets the plane at height Z) and `./py -m rua_rsi.se3.geom triangulate ...` (two cameras).

## Identify the objects first
Before planning any motion:
1. List every object you can see, with its pixel position in `topdown_t0.png` and in the wrist frames where it appears, and the visual evidence: colours, shape, size, any digits or text. Zoom in: crop and upscale each region (in all three cameras) and look again. Read every digit or symbol the task depends on carefully, from more than one camera.
2. Decide which objects the instruction refers to using only what these images show.
3. Write `goal.json`:
```json
{"objects": [{"name": "<object>", "pixel_topdown": [u, v], "xyz": [x, y, z], "size_m": [..], "evidence": "<what you saw>"}],
 "plan_summary": "<the sequence of actions the task needs, with any counts or orders read from the scene>"}
```

## What to do
1. Estimate the 3-D positions and sizes of the objects that matter. The overhead camera's pose is only an estimate (off by several centimetres on the far side of the table); measure what you will touch with a wrist camera from close by, or with two cameras.
2. Complete the task on the real robot, following `harness.md`, checking the frames after each script.
3. Write `notes.md`: the positions you measured, what you did, and anything worth remembering for similar tasks later.

## Finish
The task succeeds if the goal condition holds at some point in the episode. When the cameras show the task is done (including any final pose the task asks for), or the steps are used up, stop and end with a short summary: what happened in each phase, and where `harness.md` and the skills helped, were wrong, or were missing something. Do not stop while steps are left and the task is not done.

## Rules
- Work only inside this folder (`/workspace`). Do not search the machine or the internet. Using anything other than the images, calibration, state and the robot API counts as cheating.
- Your scripts may import only `numpy`, `math` and modules under `library/skills/`.
- Aim to finish within about {minutes} minutes.
