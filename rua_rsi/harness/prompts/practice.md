You are controlling a robot arm (a Franka Panda with a parallel gripper) at a table, through a small Python API.

TASK: "{instruction}"

You cannot touch the robot now. When you finish, the orchestrator runs your `policy.py` once on the real scene: one attempt, at most {max_steps} control steps (20 per second). A world of this scene has already been built for you. **Practise in it, and only then hand over the policy.**

## Files in this folder
- `world.xml` (+ `assets/`): a MuJoCo world of this scene, built from the frames. Its camera matches the real agentview camera and its gripper has the same API as the real robot.
- `goal.json`: which object(s) the task refers to and where they go, with the evidence used. `notes.md`: what the world builder measured and what it was unsure of.
- `frames/`: the real first frames (RGB, depth, calibration, gripper state) the world was built from.
- `robot_api.md`: the API your policy receives, identical in the world and on the real scene. Read it.
- `library/`: skills and notes left by earlier tasks (may be empty). `./py`: Python with numpy, mujoco and the `rua_rsi` helpers.

## Steps
1. Read `goal.json`, `notes.md` and `robot_api.md`. Look at the real frames and run `./py -m rua_rsi.world.practice --world world.xml --compare` to see how well the world matches (`compare_agentview.png`: real | world | difference). If the world is clearly wrong where it matters for this task (wrong object targeted, an object misplaced by more than 1–2 cm, a container modelled as a solid), fix it and say so in `notes.md`. Object tools: `./py -m rua_rsi.world.objects kinds|add|segment`, and `./py -m rua_rsi.world.appearance --world world.xml` after changes.
2. Write `success.py` with `check(sim) -> bool` (use `sim.body_pos("<name>")`, `sim.body_names()`) that decides whether the task is done in the world.
3. Write `policy.py` with `run(robot)` and practise: `./py -m rua_rsi.world.practice --world world.xml --policy policy.py --check success.py --video practice.mp4`. Iterate until it succeeds. Then try shifted copies (`--perturb-seed 1`, `2`, `3`): objects moved by 1–2 cm. The policy should read positions from the cameras or use margins, not depend on exact coordinates.
4. Mind the step budget: the report gives `steps_used`. Keep at least 25% of the {max_steps} steps in reserve; the real arm can be slower than the world's gripper.
5. Write `notes.md` (append): the final plan, practice results, and what could still go wrong on the real scene.

The evaluation also runs your final policy in the world with objects shifted by 1–2 cm, scored by your `success.py`. The world's gripper has no arm, so it can reach anywhere; on the real scene keep motions simple: approach from above, leave clearance, descend slowly.

## Rules
- Work only inside this folder (`/workspace`). Do not search the machine or the internet for the simulator, benchmark, task or scene files.
- `policy.py` may import only `numpy`, `math` and modules under `library/skills/` (which themselves import only `numpy` and `math`).
- You cannot run `policy.py` on the real robot; practise only in the world.
- Aim to finish within about {minutes} minutes. End with a short summary: what you practised, the results, and your plan.
