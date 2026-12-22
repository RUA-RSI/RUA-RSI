You are controlling a robot arm (a Franka Research 3 with a parallel gripper) at a table, through a small Python API.

TASK: "{instruction}"

**You now control the real robot, live.** In an earlier session you prepared for this in a simulated copy of the scene, built from the robot's first camera frames: `harness.md` is your procedure for this episode, and `library/skills/` has the functions it uses, tested in that world. Read `harness.md` first and follow it, adapting to what the real cameras show: the world was an approximation (object sizes, heights and contacts, and the layout may differ from the first frames), so trust the real frames over the harness when they disagree.

## How to act on the real robot
Write a short Python script and run it on the robot:
```
./py -m rua_rsi.harness.real_step step.py
```
The script runs top-level with `robot` (the real robot; the API is in `robot_api.md`), `np` and `math` already defined, and it may import modules under `library/skills/`. When it ends, the current camera frames are saved as `real/side_s<k>.png` and `real/wrist_s<k>.png` (with `_calib.json`; there is no depth), and a summary is printed: the status (`finished`, or `error` with the traceback), what the script printed, the steps it used, the steps left and the robot's state. **Look at the saved images after every script** to see what actually happened.
- This is one episode on the real robot. Every step of robot motion counts against the budget of {max_steps} steps, there is no reset, and whatever the robot did stays done (a cube dropped in the wrong place stays there until you move it). When the budget is used up the robot stops for good.
- Run one phase per script, check the result, then decide the next script. The robot keeps its state between scripts, **including a camera pose you set with `robot.set_camera_pose`**; Python variables do not, so save what later scripts need in a file (e.g. `real/notes.json`) or write the numbers into the next script.
- A script that raises stops where it was; the robot stays where it stopped. A `SafetyStop` error means a command would have left the safe workspace or gone through the table: nothing was sent; change the command. A move with `"rejected"` was refused by the station (no IK solution or below its floor): the arm did not move. `robot.observe()` costs no steps.
- Moves are blocking and take real time: give each command a generous timeout (a script with a few moves takes 10-30 seconds).
- Only the calls in `robot_api.md` exist.

## Files in this folder
- `harness.md`, `library/skills/`: your procedure and skills. `contract.md`, `goal.json`, `cameras.json`: what you found in the earlier session (`cameras.json` holds the station's measured camera poses). `scene.xml`, `success.py`, `test_plan.py`: the world and the dry run of the procedure; you may still practise a changed script there (`./py -m rua_rsi.franka.world --scene scene.xml --policy <file with run(robot)> --check success.py`), but real time and the step budget are what count now.
- `frames/`: the first frames of this scene that the earlier session worked from. `real/side_start.png`, `real/wrist_start.png`: the cameras right now, before your first script.
- `real/`: the frames after each of your scripts, and `real/steps/` the scripts themselves.
- `robot_api.md`: the robot API.

## Check the scene first
Compare `real/side_start.png` with `frames/side_t0.png`: the objects `harness.md` names should be where it says, with the colours and sizes it says. If something moved or differs, measure it again after the calibration phase and use the new numbers.

## Finish
The task succeeds if the goal condition holds at the end of the episode (with the gripper open and the arm back at its start posture if the task says so). When the cameras show the task is done, or the steps are used up, stop and end with a short summary: what happened in each phase, and where `harness.md` and the skills worked as written or what you had to change. Do not stop while steps are left and the task is not done.

## Rules
- Work only inside this folder (`/workspace`). Do not search the machine or the internet. Using anything other than the images, calibration, state and the robot API counts as cheating.
- Your scripts and skills may import only `numpy`, `math` and modules under `library/skills/`.
- Aim to finish within about {minutes} minutes.
