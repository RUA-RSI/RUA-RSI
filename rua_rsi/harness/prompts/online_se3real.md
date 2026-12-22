You are controlling a two-arm robot (two 6-joint YAM arms, each with a parallel gripper, at SE3 Labs) at a table, through a small Python API.

TASK: "{instruction}"

**You control the real robot, live**, by running short Python scripts on it one at a time and looking at the cameras after each. You have no procedure or skills prepared for this task and no simulator: work it out from the cameras and the robot API.

## How to act on the real robot
Write a short Python script and run it on the robot:
```
./py -m rua_rsi.harness.real_step step.py
```
The script runs top-level with `robot` (the real robot; the API is in `robot_api.md`), `np` and `math` already defined. When it ends, the current camera frames are saved as `real/topdown_s<k>.png`, `real/wrist_left_s<k>.png` and `real/wrist_right_s<k>.png` (with `_calib.json`; there is no depth), and a summary is printed: the status (`finished`, or `error` with the traceback), what the script printed, the steps it used, the steps left and both arms' state. **Look at the saved images after every script** to see what actually happened.
- This is one episode on the real robot. Every control step counts against the budget of {max_steps} steps, there is no reset, and whatever the robot did stays done (a button press cannot be taken back). When the budget is used up the robot stops for good.
- Run one phase per script (tens of steps, not the whole task), check the result, then decide the next script. The robot keeps its state between scripts; Python variables do not, so save what later scripts need in a file (e.g. `real/notes.json`) or write the numbers into the next script.
- A script that raises stops where it was; the robot stays where it stopped. A `SafetyStop` error means a command would have left the safe workspace, moved a joint too fast or brought the two arms too close: nothing was sent; change the command. `robot.observe()` costs no steps.
- Give the command a generous timeout (a script of 200 steps takes at least 10 seconds of robot motion, more with the arm moving slowly).
- Only the calls in `robot_api.md` exist. (It mentions a simulated world and `library/skills/`; neither exists in this folder.)

## Files in this folder
- `frames/`: the first frames of the recording this scene was set up from (`topdown`, `wrist_left`, `wrist_right`, with `_calib.json`; `state_t*.json`). `real/topdown_start.png`, `real/wrist_left_start.png`, `real/wrist_right_start.png`: the cameras right now, before your first script. Trust the current frames when they differ.
- `real/`: the frames after each of your scripts, and `real/steps/` the scripts themselves.
- `robot_api.md`: the robot API. Read it.
- `./py`: Python with numpy and the `rua_rsi` helpers.

Useful commands (u = column from the left, v = row from the top):
```
./py -m rua_rsi.se3.geom plane --calib real/topdown_start_calib.json --u 320 --v 250 --z 0.06
./py -m rua_rsi.se3.geom triangulate --calib real/topdown_start_calib.json --uv 227 248 --calib2 real/wrist_left_start_calib.json --uv2 310 280
```

## Identify the objects first
Before moving: list every object that matters, with its pixel position and the visual evidence (colours, shape, size, any digits or text); zoom in on crops. Decide what the instruction refers to using only what the images show. Estimate the 3-D positions you need: without depth, use a known height (`geom plane`), the table plane, or two cameras (`geom triangulate`); the topdown calibration can be off by 2-5 cm on the far side, the wrist cameras' poses are exact (look from 10-25 cm away).

## Finish
The task succeeds if the goal condition holds at some point in the episode. When the cameras show the task is done (including any final pose the task asks for), or the steps are used up, stop and end with a short summary of what happened. Do not stop while steps are left and the task is not done.

## Rules
- Work only inside this folder (`/workspace`). Do not search the machine or the internet. Using anything other than the images, calibration, state and the robot API counts as cheating.
- Your scripts may import only `numpy` and `math`.
- You have about {minutes} minutes in all; the session is stopped then.
