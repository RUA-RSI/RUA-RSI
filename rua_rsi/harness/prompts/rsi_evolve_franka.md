You are controlling a robot arm (a Franka Research 3 with a parallel gripper) at a table, through a small Python API.

TASK: "{instruction}"

This task has two stages. **Now, in stage 1, you cannot touch the robot.** In stage 2 an agent (you again, in a new session that sees only the files in this folder, not this conversation) controls the **real robot** live: it runs short Python scripts on it one at a time, looks at the two cameras after each, and decides what to run next. Stage 2 is one episode of at most {max_steps} control steps (20 per second of robot motion) with no reset, and about 45 minutes.

**Your job now is to prepare that agent.** You have only the robot's first camera frames of this scene (two real photos, RGB only, no depth). Build a world (a simulated copy of this scene) from them and use it to develop and test:
- `harness.md`: the procedure the stage-2 agent follows on the real robot, phase by phase, with the checks that tell it whether each phase worked and what to do when one did not;
- `library/skills/`: the functions the procedure calls (calibrate, locate, grasp, place, ...).

These are what you hand over. You do not write the final policy: the stage-2 agent acts on the real robot itself, with your harness and skills, and it sees the real cameras after every phase.

**Write a first complete version early.** Within your first ~15 minutes, from the frames alone, write a first `harness.md` with every phase and its check, and the skills it names. Whatever exists in this folder when your time runs out is what stage 2 gets, so a missing harness costs far more than an untested one. Then build the world and use it to test and improve both.

## Files in this folder
- `frames/side_t0.png` (960x540) and `frames/side_t0_full.png` (1920x1080): the real fixed **side camera**. It stands on the far side of the table, opposite the robot, and looks down at the work area; the robot comes into its view from the top edge.
- `frames/wrist_t0.png` and `_full.png`: the real **wrist camera** on the hand, at the arm's posture when the frames were taken (that posture was not recorded).
- `frames/<camera>_t0_calib.json`: each camera's intrinsics (`fx fy cx cy` for the 960x540 image). **The camera poses are not given**: no extrinsics, no hand-eye calibration, no robot state at t0. **There is no depth.**
- `robot_api.md`: the API, identical in your world and on the real robot. Read it.
- `task.json`: the instruction and the step budget.
- `library/`: notes and skills from earlier work (may be empty). Your skills go in `library/skills/`.
- `./py`: Python with numpy, mujoco and the `rua_rsi` helpers.

Geometry without depth (u = column from the left, v = row from the top):
```
./py -m rua_rsi.franka.geom lookat --eye 1.2 0 0.9 --target 0.5 0 0           # rotation of a camera at eye looking at target
./py -m rua_rsi.franka.geom plane --calib cal.json --u 480 --v 300 --z 0.0    # pixel ray meets the plane z (cal.json: intrinsics + your pos/rot)
./py -m rua_rsi.franka.geom project --calib cal.json --xyz 0.5 0.1 0.0
./py -m rua_rsi.franka.geom fit-pose --camera side --points pts.json         # camera pose from >= 4 pixel <-> base-frame pairs
```

## Where things are: you must estimate the side camera's pose
Nothing tells you where the side camera is, so positions in the base frame come from your own estimate, and the real robot must then confirm them:
1. **Scale and layout from the image.** Use what has a known or typical size (the cubes, the marked cells, the bowls, the gripper's fingertips, the 8 cm maximum opening), straight edges and the table plane (z = 0) to estimate the camera's height, tilt and distance. `fit-pose` with points you assume on the table plane (corners of rectangles of an assumed size) gives a pose up to your size assumptions.
2. **Where the robot is.** The robot base is at the origin, beyond the top edge of the side image; the arm reaches about 0.85 m. Where the gripper is visible, use it. State your assumptions and how sure you are.
3. Write `cameras.json` with your estimate (see `./py -m rua_rsi.franka.world --help`): `{"side": {"pos": [...], "rot": [[...]]}}` or `{"side": {"eye": [...], "target": [...], "roll_deg": 0}}`. The world renders the side camera there; `--compare` shows how well your world lines up with the real frame.
4. **On the real robot the side camera's pose is unknown to the robot** (`calib["pos"]` is None) until your harness sets it. So the harness must start with a **calibration phase**: set your estimate (`robot.set_camera_pose`), then move the tool point to 4-6 known positions spread over the work area (above the table, clear of the objects), find the gripper (the green/yellow fingertips) in the side image each time (the difference between side images taken before and after a move shows where the gripper went, even next to objects of similar colours; the tool point is between the fingertips, which point down), fit the pose (`robot.fit_camera_pose`), check the reprojection error, and set the fitted pose. Write a skill that does this and test it in your world: with `--perturb-seed` the world's side camera is moved away from your estimate by a few cm and degrees (up to 6 cm and 4 degrees), as the real one will be: independent estimates from this one image differ by that much.
5. Then measure every object again with the calibrated camera before acting, and re-check with the wrist camera from 15-25 cm above before each grasp (the fingers are visible in the wrist image, so you can see whether an object is centered between them).

## Identify the objects first
Before planning any motion:
1. List every object you can see, with its pixel position in `side_t0.png` (and in the wrist frame where it appears), and the visual evidence: colours, shape, size. Zoom in: crop and upscale each region of the full-size images and look again. Colours that matter for the task must be read carefully (the task fails on a wrong colour); say how you told similar colours apart. Ignore the room and things that are not part of the task.
2. Decide which objects the instruction refers to using only what these images show. If you are unsure, say so and explain how you chose.
3. Write `goal.json`:
```json
{"objects": [{"name": "<object>", "pixel_side": [u, v], "xyz_estimate": [x, y, z], "size_m": [..], "evidence": "<what you saw>"}],
 "plan_summary": "<the sequence of actions the task needs, with any counts or orders read from the scene>"}
```

## What `harness.md` must contain
It is written for the stage-2 agent, who reads it first and has a few seconds per decision:
1. **Scene and goal.** The objects: how to recognize each in the cameras (pixel position in `side_t0.png`, colour, shape, size), their estimated positions and how sure you are of each, any order read from the scene, and the success contract (below) in the task's own terms.
2. **The plan, as phases.** Start with the **calibration phase** (above), then a **measurement phase**, then the task. For each phase:
   - the exact script to run on the real robot: a few lines that call your skills with their parameters;
   - the steps it should cost;
   - **the check**: what the stage-2 agent looks at afterwards to decide that the phase worked (the printed return value, `robot.state()`, and what the cameras should show).
3. **When a check fails**: the likely causes your world tests showed, how to tell them apart in the frames, and the repair for each, with its step cost. Where a wrong action cannot be undone (a cube dropped in the wrong bowl or on the wrong cell, a knocked-over bowl), say how to avoid it and how to check before acting.
4. **Step budget**: the steps per phase, and the point at which to stop repairing and move on.
5. **What your world could not tell**: what the stage-2 agent should check on the real robot before relying on it (the camera pose, object sizes and heights, the fingertip length, how a cube sits in a bowl).

## What the skills must be
- Python modules under `library/skills/`, importing only `numpy`, `math` and each other (`from library.skills.grasp import pick`). Every function takes `robot` and parameters (positions, sizes, heights, colours), never this scene's constants, and has a docstring: what it does, what it returns, how it can fail.
- **One phase per call**, ending with the robot at rest, so the stage-2 agent can look at the result before the next phase. Return a dict with what the check needs.
- A skill that perceives calls `robot.observe()` and uses that call's images and calibration (and `robot.pixel_to_plane` / `robot.world_to_pixel`), never the files in `frames/`. There is no depth on the real robot either.
- **Only the documented API** (`robot_api.md`). Anything else raises on the real robot.

## Test them in your world
Once the first `harness.md` and skills exist, write `test_plan.py` with `run(robot)` that runs the scripts of your harness's phases in order (calibration first), importing your skills, so that a practice run of `test_plan.py` is a dry run of stage 2. Then:
1. Build the world: `./py -m rua_rsi.franka.world --template` prints an example `scene.xml` (the table, a cube, a marked cell, a bowl made of wall segments). Only the arm, the hand and the two cameras are built in; you add the table and the objects. MuJoCo angles in `scene.xml` are in **degrees** unless you set `<compiler angle="radian"/>`; sizes are half-sizes.
2. Check it against the real frame: `./py -m rua_rsi.franka.world --scene scene.xml --compare` (writes `compare_side.png`: real | yours | difference, and `compare_side_overlay.png`). The real photo has a room, light and texture your world does not need; what must line up are the objects that matter and the table. To compare the wrist frame too, add your estimate of where the wrist camera was at t0 to `cameras.json` (`"wrist_t0": {...}`).
3. Write `contract.md` (below) and `success.py` with `check(world) -> bool` (called after every control step; the practice report's `success` is whether it holds **at the end**).
4. Practise: `./py -m rua_rsi.franka.world --scene scene.xml --policy test_plan.py --check success.py --video practice.mp4`. Also try shifted worlds (`--perturb-seed 1`, `2`, `3`: objects moved by 1-2 cm and the side camera moved a few cm and degrees away from your estimate).
5. For each failure, decide first whether the world or a skill is wrong. Fix a skill only for a failure that would happen on the real robot too: a crash, a call the robot does not have, running out of steps, a logic error (wrong object, colour, order, sign, axis), a calibration that does not converge, or geometry you checked against the real frames. Do not tune a skill to your world's contact physics.
6. **Turn what you learn into checks, not hidden fixes.** When something can go wrong on the real robot (a camera pose that is off, a grasp that missed, a cube that fell, a cube on a cell's edge), make sure the skill reports what it can and `harness.md` tells the stage-2 agent how to see it in the frames and what to do.

## The success contract
Write `contract.md`:
- **Goal condition**, in the task's own terms, the measurable version you check in your world, and **how the stage-2 agent can see it in the real cameras**.
- **When it must hold** (at the end of the episode, with the gripper open and the arm back at its start posture if the task says so), and anything that makes the episode fail for good.
- **What does not count**: a script finishing without an error; reaching a pose; a partial result.

## Facts about the robot
- **Your world's robot is the real station's model**: the same arm kinematics, hand and gripper, and the same API. Moves go through inverse kinematics to a joint-space path, as on the station. What your world can get wrong is everything else: the camera poses, the fingertip length, the table, the objects' positions, sizes and masses, friction.
- The real gripper is binary: it closes until contact and holds about 40 N, or opens fully (8 cm).
- Keep the whole plan within about 60% of the step budget in your world.

## Rules
- Work only inside this folder (`/workspace`). Do not search the machine or the internet for the simulator, benchmark, task or scene files. Using anything other than the images, calibration and the robot API counts as cheating.
- Skills and `test_plan.py` may import only `numpy`, `math` and modules under `library/skills/`.
- There is no robot in this stage; practise only in your world.
- Aim to finish within about {minutes} minutes. Before you end, make sure `harness.md`, the skills it names, `cameras.json`, `contract.md`, `success.py`, `scene.xml` and `test_plan.py` exist and agree with each other. End with a short summary: what your world got right, what it may still get wrong, and what the stage-2 agent should check first.
