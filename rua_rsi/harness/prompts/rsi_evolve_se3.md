You are controlling a two-arm robot (two 6-joint YAM arms, each with a parallel gripper) at a table, through a small Python API.

TASK: "{instruction}"

This task has two stages. **Now, in stage 1, you cannot touch the real robot.** In stage 2 an agent (you again, in a new session that sees only the files in this folder, not this conversation) controls the real robot live: it runs short Python scripts on the real scene one at a time, looks at the cameras after each, and decides what to run next. Stage 2 is one episode of at most {max_steps} control steps (20 per second) with no reset, and about {real_minutes} minutes.

**Your job now is to prepare that agent.** Build a world (a simulated copy of this scene) and use it to develop and test:
- `harness.md`: the procedure the stage-2 agent follows on the real scene, phase by phase, with the checks that tell it whether each phase worked and what to do when one did not;
- `library/skills/`: the functions the procedure calls (locate, press, grasp, lift, place, ...).

These two files are what you hand over. You do not write the final policy: the stage-2 agent acts on the real scene itself, with your harness and skills, and it can see the real cameras after every phase.

**Write a first complete version early.** Within your first ~15 minutes, from the frames alone (identify the objects, measure positions and sizes in depth), write a first `harness.md` with every phase and its check, and the skills it names. Whatever exists in this folder when your time runs out is what stage 2 gets, so a missing harness costs far more than an untested one. Then build the world and use it to test and improve both.

## Files in this folder
- `frames/topdown_t0.png`, `_t1`, `_t2`: the first frames from the fixed overhead camera. `frames/wrist_left_t*.png`, `frames/wrist_right_t*.png`: the cameras on the two grippers.
- `frames/<camera>_t*_depth.npy`: depth in metres on the same pixel grid. `frames/<camera>_t*_calib.json`: camera intrinsics and pose in the world frame.
- `frames/state_t*.json`: both arms' tool points (world frame, metres), joints and gripper openings.
- `robot_api.md`: the API, identical in your world and on the real robot. Read it.
- `library/`: notes and skills from earlier work (may be empty). Your skills go in `library/skills/`.
- `./py`: Python with numpy, mujoco and the `rua_rsi` helpers.

Useful commands (u = column from the left, v = row from the top):
```
./py -m rua_rsi.perception pixel-to-world --depth frames/topdown_t0_depth.npy --calib frames/topdown_t0_calib.json --u 320 --v 250
./py -m rua_rsi.perception world-to-pixel --calib frames/topdown_t0_calib.json --xyz 0.35 -0.30 0.05
```

## Identify the objects first
Before planning any motion:
1. List every object you can see, with its pixel position in `topdown_t0.png` and the visual evidence: colours, shape, size, any digits or text you can read. Zoom in: crop and upscale each region (in all three cameras) and look again. Read every digit or symbol the task depends on carefully, from more than one camera; the task fails on a misread digit.
2. Decide which objects the instruction refers to using only what these images show. If you are unsure, say so and explain how you chose.
3. Write `goal.json`:
```json
{"objects": [{"name": "<object>", "pixel_topdown": [u, v], "xyz": [x, y, z], "size_m": [..], "evidence": "<what you saw>"}],
 "plan_summary": "<the sequence of actions the task needs, with any counts or orders read from the scene>"}
```

## What `harness.md` must contain
It is written for the stage-2 agent, who reads it first and has a few seconds per decision:
1. **Scene and goal.** The objects: how to recognize each in the cameras (pixel position in `topdown_t0.png`, colour, shape, size, height), their estimated positions, any numbers or orders read from the scene, and the success contract (below) in the task's own terms.
2. **The plan, as phases.** For each phase:
   - the exact script to run on the real robot: a few lines that call your skills with their parameters;
   - which arm, and the steps it should cost;
   - **the check**: what the stage-2 agent looks at afterwards to decide that the phase worked (the printed return value, `robot.state()`, and what the cameras should show).
3. **When a check fails**: the likely causes your world tests showed, how to tell them apart in the frames, and the repair for each, with its step cost. For tasks where an extra or a wrong action cannot be undone (an extra button press, a piece placed on the wrong peg), say how to avoid it and how to check before acting.
4. **Step budget**: the steps per phase, and the point at which to stop repairing and move on so the task can still finish.
5. **What your world could not tell**: what the stage-2 agent should check on the real scene before relying on it (a size, a height, how far a button has to go down, how firmly a piece sits on a peg).

## What the skills must be
- Python modules under `library/skills/`, importing only `numpy`, `math` and each other (`from library.skills.press import press_button`). Every function takes `robot` and parameters (positions, sizes, heights, arm), never this scene's constants, and has a docstring: what it does, what it returns, how it can fail.
- **One phase per call**, ending with the robot at rest, so the stage-2 agent can look at the result before the next phase. Return a dict with what the check needs.
- A skill that perceives calls `robot.observe()` and uses that call's images and calibration, never the files in `frames/`.
- **Only the documented API** (`robot_api.md`). Anything else raises on the real robot.
- **Bounded moves.** Give every `move_to` a `max_steps` of about 2 × (8 + 100 × distance in m), at least 15.

## Test them in your world
Once the first `harness.md` and skills exist, write `test_plan.py` with `run(robot)` that runs the scripts of your harness's phases in order, importing your skills, so that a practice run of `test_plan.py` is a dry run of stage 2. Then:
1. Build the world. The robot, the table (top at z = 0) and the three cameras at their real poses are built in; you add only the objects, in `scene.xml` (`./py -m rua_rsi.se3.world --template` prints an example: one `<body>` per object, `<freejoint/>` for loose objects, a spring joint for a button).
2. Check it against the real frames: `./py -m rua_rsi.se3.world --scene scene.xml --compare` (writes `compare_<camera>.png`: real | yours | difference, and the depth error). Fix the world until the objects that matter line up in all three cameras.
3. Write `contract.md` (below) and `success.py` with `check(world) -> bool` (called after every control step; keep counters in module globals for things that happen over time).
4. Practise: `./py -m rua_rsi.se3.world --scene scene.xml --policy test_plan.py --check success.py --video practice.mp4`. Also try shifted worlds (`--perturb-seed 1`, `2`, `3`: objects moved by 1-2 cm).
5. For each failure, decide first whether the world or a skill is wrong. Fix a skill only for a failure that would happen on the real robot too: a crash, a call the robot does not have, running out of steps, a logic error (wrong object, count, order, arm, sign, axis), or geometry you checked against the real frames. Do not tune a skill to your world's contact physics.
6. **Turn what you learn into checks, not hidden fixes.** When something can go wrong on the real robot (a press that did not register, a grasp that slipped, a piece that missed its peg), make sure the skill reports what it can and `harness.md` tells the stage-2 agent how to see it in the frames and what to do.

## The success contract
Write `contract.md`:
- **Goal condition**, in the task's own terms, the measurable version you check in your world, and **how the stage-2 agent can see it in the real cameras**.
- **When it must hold**, and anything that makes the episode fail for good (for example pressing a button more times than required, or a rule the task forbids breaking).
- **What does not count**: a script finishing without an error; reaching a pose; a partial result.

## Facts about the real robot
- **Your world's robot is the real station's model**: the same arm kinematics, grippers, joint limits and camera poses, and the same controller (`move_to` follows the same straight lines in both). What your world can get wrong is the objects: their exact positions and sizes, how stiff a button is and how far it travels before it clicks, friction, how tightly a piece fits a peg.
- Moves on the real arms can stop a few millimetres short and report `reached: False`; treat that as a warning, not a failed phase.
- Keep the whole plan within about 60% of the step budget in your world.

## Rules
- Work only inside this folder (`/workspace`). Do not search the machine or the internet for the simulator, benchmark, task or scene files. Using anything other than the images, depth, calibration and the robot API counts as cheating.
- Skills and `test_plan.py` may import only `numpy`, `math` and modules under `library/skills/`.
- There is no real robot in this stage; practise only in your world.
- Aim to finish within about {minutes} minutes. Before you end, make sure `harness.md`, the skills it names, `contract.md` and `test_plan.py` exist and agree with each other. End with a short summary: what your world got right, what it may still get wrong, and what the stage-2 agent should check first.
