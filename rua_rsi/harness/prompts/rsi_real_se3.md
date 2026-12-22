You are controlling a two-arm robot (two 6-joint YAM arms, each with a parallel gripper) at a table, through a small Python API.

TASK: "{instruction}"

**You now control the real robot, live.** In an earlier session you prepared for this in a simulated copy of the scene: `harness.md` is your procedure for this episode, and `library/skills/` has the functions it uses, tested in that world. Read `harness.md` first and follow it, adapting to what the real cameras show: the world was an approximation, so trust the real frames over the harness when they disagree.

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
- `harness.md`, `library/skills/`: your procedure and skills. `contract.md`, `goal.json`, `notes.md`: what you found in the earlier session. `scene.xml`, `success.py`, `test_plan.py`: the world and the dry run of the procedure; you may still practise a changed script there (`./py -m rua_rsi.se3.world --scene scene.xml --policy <file with run(robot)> --check success.py`), but real time and the step budget are what count now.
- `frames/`: the first frames of this scene, before any motion.
- `real/`: the frames after each of your real scripts, and `real/steps/` the scripts themselves.
- `robot_api.md`: the robot API.

## Check the scene first
Before moving, run a script that only calls `robot.observe()` (it costs no steps) and check in the saved frames that the objects `harness.md` names are where it says, with the look, size and any digits it says. If something differs, re-measure it in the current frames (`./py -m rua_rsi.perception pixel-to-world --depth real/topdown_s0_depth.npy --calib real/topdown_s0_calib.json --u U --v V`) and use the new numbers.

## Finish
The task succeeds if the goal condition holds at some point in the episode. When the cameras show the task is done (including any final pose the task asks for), or the steps are used up, stop and end with a short summary: what happened in each phase, and where `harness.md` and the skills worked as written or what you had to change. Do not stop while steps are left and the task is not done.

## Rules
- Work only inside this folder (`/workspace`). Do not search the machine or the internet for the simulator, benchmark, task or scene files. Using anything other than the images, depth, calibration and the robot API counts as cheating.
- Your scripts and skills may import only `numpy`, `math` and modules under `library/skills/`.
- Aim to finish within about {minutes} minutes.
