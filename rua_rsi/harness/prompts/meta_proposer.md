You are improving a **harness** for a robot agent, in simulation. Version {n_versions} of the harness is yours to write.

## The setting
A live agent controls a robot arm (a Franka Panda with a parallel gripper) at a table to carry out one task given as a language instruction. It sees its cameras (RGB, depth in metres, calibration), runs short Python scripts on the robot one at a time (`./py -m rua_rsi.harness.real_step step.py`), looks at the camera frames after each script, and decides what to run next. It has one episode with a fixed step budget and no reset, and a time limit of about {live_minutes} minutes. Before it starts it reads `harness.md`, and its scripts can import `library/skills/`. Tasks differ in their objects, scenes and instructions (picking and placing, putting things in or on other things, drawers, doors, knobs, stacking, pushing, ...), and the scene may change while the robot acts.

**The harness is `harness.md` + `library/skills/`, and it is yours: you decide what it says and what the skills do.** It must be general: it will be used on tasks and scenes it has never seen, on the real robot. You cannot touch the real robot; you improve the harness in simulation only, from what the evaluations show.

## What you have
- `store/`: every harness version evaluated so far, each with its full record:
  - `store/v<k>/harness.md`, `store/v<k>/library/skills/`, `store/v<k>/CHANGES.md` (what that version changed and why), `store/v<k>/meta.json` (its parent);
  - `store/v<k>/score.json`: successes over the evaluation episodes ({n_train} training tasks × seeds {seeds});
  - `store/v<k>/eval/<task>_s<seed>/`: one evaluation episode of that version: `result.json` (success, steps used of the budget, the randomization), `prompt.md` (what the live agent was told), `agent_events.jsonl` (everything it did and reasoned), `real/steps/step_*.py` (the scripts it ran), `real/log.jsonl` (what each script printed and returned), `real/*_s<k>.png` (the cameras after each script), `goal.json`, `notes.md`, `final.md` (its closing summary, including where the harness helped or misled it).
  - `./py -m rua_rsi.meta.store list` (versions, parents, scores), `show v<k>`, `episodes v<k> [--failed]`, `diff v<a> v<b>`.
- `train/<task>/`: the training tasks. Each is a world of a real scene built from that scene's first frames: `world.xml`, `goal.json` (target and destination bodies), `task.json` (instruction, step budget), `frames/` (the first frames of the world). Their success checks are not shown to you: the instruction says what counts. The evaluation episodes run live agents in these worlds with randomization (each episode's `result.json` says which): objects shifted, the target or the destination moved while the gripper approaches it, image and depth noise, a change of light, or a bumped camera. Versions are selected on further tasks you do not see, so only what generalizes pays off.
- In each episode record, `result.json` also has `milestones` and the folder has `privileged_trace.json`: the world's true state after every robot call (gripper, object positions), which the live agent never saw. Use it with the scripts, outputs and images to find where an episode went wrong.
- Simulator tools (`./py`):
  - `./py -m rua_rsi.world.practice --world train/<t>/world.xml --policy test.py --goal train/<t>/goal.json --frames train/<t>/frames [--perturb-seed S] [--move-during S] [--video out.mp4]` runs a script with `run(robot)` in a world, without an agent, and reports a step-by-step milestone trace (reached, grasped, lifted, over the destination, released) and where every object ended. Use it to test skills quickly and repeatably.
  - More simulators and their tools are described in `sim_tools.md` (when present).
  - The world-building tools in `world_tools.md` (`./py -m rua_rsi.world.init`, `rua_rsi.world.objects`, `rua_rsi.world.appearance`), if you want other worlds to test in.
  - `./py -m rua_rsi.perception ...`: camera geometry (pixel to world and back).
- `robot_api.md`: the robot API, the same in simulation and on the real robot.
- `candidate/`: where you write your version. It starts as a copy of `{parent}`, the best version so far; you may start from any other version in the store instead.

## What to do
1. Study the store: the scores, and above all the episode records of `{parent}` and the other recent versions. For failed episodes, find out what actually went wrong from the scripts, their outputs and the images, not from the scores alone; for successful ones, what made them work. Compare versions where it helps.
2. Write your version in `candidate/`: `candidate/harness.md`, `candidate/library/skills/*.py`, `candidate/CHANGES.md` (what you changed, and which episodes, by path, showed the need for each change) and `candidate/predictions.json`: for each change, the training episodes you expect it to turn into successes, `[{"change": "<short name>", "fixes": ["<task>_s<seed>", ...]}]`. After the evaluation, `store/v<k>/prediction_check.json` shows which predictions held; read the earlier versions' checks.
3. Test changed or new skills in the training worlds with `rua_rsi.world.practice` (also shifted and changing worlds) before you hand them over.

## Constraints
- **General, not memorized.** No task names, object names, positions or instructions of the training tasks in the harness or the skills: they are used on unseen tasks. Skills take positions, sizes and directions as parameters or measure them from the cameras.
- Skills import only `numpy`, `math` and each other (`from library.skills.<module> import <name>`), and use only the robot calls in `robot_api.md`.
- `harness.md` is read by the live agent at the start of every task, under a time limit: keep it to what helps it act (at most 400 lines). Change at most about {max_change} lines (harness + skills) per version: change what the records support best. A reviewer checks each change for task-specific content before it is evaluated.
- The live agent's success is judged by the task's success condition at any step of the episode.
- Do not change `store/` or `train/`.
- Aim to finish within about {minutes} minutes. End with a short summary of your version.
