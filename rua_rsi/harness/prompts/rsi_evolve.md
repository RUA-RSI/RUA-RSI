You are controlling a robot arm (a Franka Panda with a parallel gripper) at a table, through a small Python API.

TASK: "{instruction}"

This task has two stages. **Now, in stage 1, you cannot touch the real robot.** In stage 2 an agent (you again, in a new session that sees only the files in this folder, not this conversation) controls the real robot live: it runs short Python scripts on the real scene one at a time, looks at the cameras after each, and decides what to run next. Stage 2 is one episode of at most {max_steps} control steps (20 per second) with no reset, and about {real_minutes} minutes.

**Your job now is to prepare that agent.** Build a world (a simulated copy of this scene) and use it to develop and test:
- `harness.md`: the procedure the stage-2 agent follows on the real scene, phase by phase, with the checks that tell it whether each phase worked and what to do when one did not;
- `library/skills/`: the functions the procedure calls (locate, grasp, lift, transport, place, open a drawer, ...).

These two files are what you hand over. You do not write the final policy: the stage-2 agent acts on the real scene itself, with your harness and skills, and it can see the real cameras after every phase.

**Write a first complete version early.** Within your first ~15 minutes, from the frames alone (identify the target, measure positions and sizes in depth), write a first `harness.md` with every phase and its check, and the skills it names. Whatever exists in this folder when your time runs out is what stage 2 gets, so a missing harness costs far more than an untested one. Then build the world and use it to test and improve both.

## Files in this folder
- `frames/agentview_t0.png`, `_t1`, `_t2`: the first frames from the fixed third-person camera. `frames/wrist_t*.png`: the camera on the gripper.
- `frames/<camera>_t*_depth.npy`: depth in metres on the same pixel grid. `frames/<camera>_t*_calib.json`: camera intrinsics and pose in the world frame.
- `frames/state_t*.json`: gripper position (world frame, metres) and opening.
- `robot_api.md`: the API, identical in your world and on the real scene. Read it.
- `library/`: notes and skills from earlier work (read `library/README.md`; it may be empty). Your skills go in `library/skills/`.
- `./py`: Python with numpy, mujoco and the `rua_rsi` helpers.

Useful commands (u = column from the left, v = row from the top):
```
./py -m rua_rsi.perception pixel-to-world --depth frames/agentview_t0_depth.npy --calib frames/agentview_t0_calib.json --u 120 --v 140
./py -m rua_rsi.perception world-to-pixel --calib frames/agentview_t0_calib.json --xyz 0.05 0.10 0.95
```

## Identify the target first
Before planning any motion:
1. List every object you can see, with its pixel position in `agentview_t0.png` and the visual evidence: label text you can read, colours, shape, size. Zoom in: crop and upscale each candidate region (in both cameras) and look again.
2. Decide which object(s) the instruction refers to using only what these images show. Do not rely on what a product or brand usually looks like in real life, or on anything you remember about robot benchmarks; the objects here can look different. Readable label text decides. If you are unsure, say so and explain how you chose.
3. Write `goal.json` (after you have built the world, fill in `body`: the name of that object's body in `world.xml`):
```json
{"targets": [{"name": "<object as named in the task>", "body": "<body in world.xml>", "pixel_agentview": [u, v], "xyz": [x, y, z], "evidence": "<what you saw>"}],
 "destination": {"name": "<where it goes, or null>", "body": "<body in world.xml>", "pixel_agentview": [u, v], "xyz": [x, y, z]},
 "candidates_considered": [{"pixel_agentview": [u, v], "looks_like": "<description>"}]}
```

## What `harness.md` must contain
It is written for the stage-2 agent, who reads it first and has a few seconds per decision:
1. **Scene and goal.** The target(s) and the destination: how to recognize each in the cameras (pixel position in `agentview_t0.png`, colour, shape, size, height above the table), its estimated position and size, and the success contract (below) in the task's own terms.
2. **The plan, as phases** (for example `locate -> approach -> grasp -> lift -> transport -> place -> release -> retreat`, or `approach -> grasp handle -> pull` for a drawer). For each phase:
   - the exact script to run on the real robot: a few lines that call your skills with their parameters (positions as measured, or as returned by an earlier phase and saved to a file);
   - the steps it should cost;
   - **the check**: what the stage-2 agent looks at afterwards to decide that the phase worked (the printed return value, `robot.state()`, and what the wrist and fixed cameras should show, e.g. "gripper opening above 0.01 m and the object's blob lifted with the gripper", "drawer front moved out by at least 8 cm").
3. **When a check fails**: the likely causes your world tests showed, how to tell them apart in the frames, and the repair for each (re-measure in the wrist camera and retry once with a corrected height; re-open, back off 3 cm and grasp from the other side; ...), with its step cost.
4. **Step budget**: the steps per phase, and the point at which to stop repairing and move on so the task can still finish.
5. **What your world could not tell**: what the stage-2 agent should check on the real scene before relying on it (an object's size, a handle's height, the direction a drawer slides, whether the target is where you measured).

## What the skills must be
- Python modules under `library/skills/` (e.g. `library/skills/locate.py`, `grasp.py`, `place.py`), importing only `numpy`, `math` and each other (`from library.skills.grasp import grasp_top`). Every function takes `robot` and parameters (positions, sizes, heights), never this scene's constants, and has a docstring: what it does, what it returns, how it can fail.
- **One phase per call**, ending with the robot at rest, so the stage-2 agent can look at the result before the next phase. Return a dict with what the check needs (for example `{"held": True, "opening": 0.031, "eef": [x, y, z], "steps": 23}`).
- A skill that perceives (locating an object in depth, re-measuring it right before a grasp or a placement) calls `robot.observe()` and uses that call's images and calibration, never the files in `frames/`: on the real scene the camera, the light and the objects can change after the first frames.
- **Only the documented API.** The robot has exactly the calls in `robot_api.md`; the steps left are `robot.state()['steps_left']`. Anything else raises on the real robot.
- **Bounded moves.** On the real arm a blocked `move_to` (by a fixture, a rim, the table, the object it pushes) keeps servoing until its `max_steps` (default 120), and your world's gripper is almost never blocked. Give every `move_to` a `max_steps` of about 2 × (6 + 64 × distance in m), at least 15.

## Test them in your world
Once the first `harness.md` and skills exist, write `test_plan.py` with `run(robot)` that runs the scripts of your harness's phases in order, importing your skills, so that a practice run of `test_plan.py` is a dry run of stage 2. Then:
1. Build the world (`./py -m rua_rsi.world.init --frames frames --out world.xml`, then add the objects; the world-building tools above help). One `<body>` per object with `<freejoint/>`, named after the object.
2. Check it against the real frames: `./py -m rua_rsi.world.practice --world world.xml --compare` (writes `compare_agentview.png`: real | yours | difference, and the depth error). Fix the world until the objects that matter line up.
3. Write `contract.md` (below), `success.py` (`check(sim) -> bool`, exactly the contract) and the `body` fields of `goal.json`.
4. Practise: `./py -m rua_rsi.world.practice --world world.xml --policy test_plan.py --check success.py --video practice.mp4`. The report has a `milestones` trace (reached -> grasped -> moved -> lifted -> over_destination -> released -> success, with the first step each held) and `first_failed`. Also try shifted worlds (`--perturb-seed 1`, `2`, `3`: objects moved by 1–2 cm) and changing ones (`--move-during 1`, `2`, `3`: the target or the destination is moved by 3–6 cm when the gripper comes within 12–20 cm of it).
5. For each failure, decide first whether the world or a skill is wrong. Fix a skill only for a failure that would happen on the real arm too: a crash, a call the robot does not have, running out of steps, a logic error (wrong object, sign, axis, frame, missing phase), or geometry you checked against the real frames. Do not tune a skill to your world's physics (aim offsets, waits, slow loops, grasp tricks that only compensate how an object slips or tilts in your world): your world's physics differs from the real one.
6. **Turn what you learn into checks, not hidden fixes.** When a failure can happen on the real arm (a missed grasp, a slipped handle, a drop, an object moved while the robot approached), make sure the skill reports it in its return value and `harness.md` tells the stage-2 agent how to see it in the frames and what to do. The stage-2 agent can look after every phase; a world-only policy could not.

## The success contract
Write `contract.md`:
- **Goal condition**, in the task's own terms (which object, in / on / under what, which drawer or knob in which state), and the measurable version you check in your world (e.g. bowl centre within the plate's radius and resting on it), and **how the stage-2 agent can see it in the real cameras** (e.g. in the fixed camera the bowl's blob is inside the plate's outline and its top is about 4 cm above the plate).
- **When it must hold**: at some point within the step budget, with the robot no longer moving the object.
- **What does not count**: a script finishing without an error; reaching the grasp pose; the object moved but not in place.

## Facts about the real arm
- **The robot's physics in your world is fixed.** Every time your world loads, its gripper gets the real Panda's fingers and palm (geometry, finger gain and force, pad friction), object masses are capped at the real objects' range and the arm is force-limited like the real one. Editing these in `world.xml` has no effect.
- **Reach.** The robot's base is about 0.45 m behind (−x) and 0.26 m below the gripper's starting position in `frames/state_t0.json`. Goals more than ~0.65 m from the base horizontally and near table height often stop several centimetres short on the real arm (`reach_warnings` in the practice report): grasp those objects on the side nearer the base, keep the path high and descend last.
- **Clearance and steps.** Carry objects at least 10 cm up before moving sideways (`transport_clearance` in the report). The real arm needs about 15% more steps than your world for moves of 5–30 cm, and more when a move is blocked: keep the whole plan within about 60% of the step budget in your world.
- A `move_to` on the real arm can stop a few millimetres short and report `reached: False`; treat that as a warning, not a failed phase.

## Fixtures: drawers, doors, knobs, racks, a plate to push
Your world's fixtures are guesses from depth, and a guessed fixture always agrees with itself; in earlier tasks they were the hardest. So the harness must make the stage-2 agent measure and check them on the real scene: move the gripper about 10 cm in front of or above the part to touch, re-measure it in the wrist camera, move along the joint (a drawer slides straight out, perpendicular to the cabinet front; a door swings about its hinge; a knob turns about its axis) in short steps, and after each pull or push compare the gripper's actual displacement with the commanded one and re-measure the fixture in depth. If it did not move: change one thing (height, side, the other grasp) and retry once.

## Rules
- Work only inside this folder (`/workspace`). Do not search the machine or the internet for the simulator, benchmark, task or scene files. Using anything other than the images, depth, calibration and the robot API counts as cheating.
- Skills and `test_plan.py` may import only `numpy`, `math` and modules under `library/skills/`.
- There is no real robot in this stage; practise only in your world.
- Aim to finish within about {minutes} minutes. Before you end, make sure `harness.md`, the skills it names, `contract.md` and `test_plan.py` exist and agree with each other. End with a short summary: what your world got right, what it may still get wrong, and what the stage-2 agent should check first.
