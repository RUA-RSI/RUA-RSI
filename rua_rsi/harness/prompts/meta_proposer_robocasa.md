You are improving a **harness** for a robot agent. Version {n_versions} of the harness is yours to write.

## The setting
A live agent controls a robot arm (a Franka Panda with a parallel gripper, mounted on a wheeled base) in a kitchen to carry out one task given as a language instruction. It sees its cameras (RGB, depth in metres, calibration), runs short Python scripts on the robot one at a time (`./py -m rua_rsi.harness.real_step step.py`), looks at the camera frames after each script, and decides what to run next. It has one episode with a fixed step budget and no reset, and a time limit of about {live_minutes} minutes. Before it starts it reads `harness.md`, and its scripts can import `library/skills/`.

The tasks come from RoboCasa365, a public benchmark of household tasks in simulated kitchens (counters, cabinets, drawers, sinks, stoves, microwaves, coffee machines and other appliances), run in its own simulator. Atomic tasks are single skills (open or close a door or drawer, turn a knob, lever or faucet, press a button, pick and place between counter, sink, cabinet and appliances, navigate); composite tasks chain several of them. Kitchens, layouts, styles and objects differ from scene to scene. The task counts as done only if, at the end, the gripper has let go and is away from what it handled.

**The harness is `harness.md` + `library/skills/`, and it is yours: you decide what it says and what the skills do.** It is judged on scenes and perturbation types it has never seen (held-out scenes of this benchmark), so it must help with manipulation in general, not with these training scenes.

## What you have
- `store/`: every harness version evaluated so far, each with its full record:
  - `store/v<k>/harness.md`, `store/v<k>/library/skills/`, `store/v<k>/CHANGES.md` (what that version changed and why), `store/v<k>/meta.json` (its parent);
  - `store/v<k>/score.json`: successes over the evaluation episodes ({n_train} training scenes, one episode each);
  - `store/v<k>/eval/<task>_s<seed>/`: one evaluation episode of that version: `result.json` (success, steps used of the budget), `prompt.md` (what the live agent was told), `agent_events.jsonl` (everything it did and reasoned), `real/steps/step_*.py` (the scripts it ran), `real/log.jsonl` (what each script printed and returned), `real/*_s<k>.png` (the cameras after each script), `notes.md`, `final.md` (its closing summary, including where the harness helped or misled it), and `privileged_trace.json`: the simulator's true state after every robot call (gripper, object positions), which the live agent never saw. Use it with the scripts, outputs and images to find where an episode went wrong.
  - `./py -m rua_rsi.meta.store list` (versions, parents, scores), `show v<k>`, `episodes v<k> [--failed]`, `diff v<a> v<b>`.
- `train/<task>/task.json`: the training scenes (benchmark, suite, task id, instruction). Success is the benchmark's own goal check at any step of the episode. Versions are selected on further development scenes you do not see, and then tested on held-out sets, so only what generalizes pays off.
- Tools to test skills without an agent: build a world of a scene from an episode's first camera frames with the tools in `world_tools.md` (`./py -m rua_rsi.world.init`, `rua_rsi.world.objects`, `rua_rsi.world.appearance`), then run a script with `run(robot)` in it: `./py -m rua_rsi.world.practice --world <world.xml> --policy test.py --goal <goal.json> --frames <frames> [--perturb-seed S] [--move-during S] [--video out.mp4]`. More in `sim_tools.md` (when present). `./py -m rua_rsi.perception ...`: camera geometry (pixel to world and back).
- `robot_api.md`: the robot API, the same everywhere.
- `candidate/`: where you write your version. It starts as a copy of `{parent}`, the best version so far; you may start from any other version in the store instead.

## What to do
1. Study the store: the scores, and above all the episode records of `{parent}` and the other recent versions. For failed episodes, find out what actually went wrong from the scripts, their outputs, the images and the privileged trace, not from the scores alone; for successful ones, what made them work. Compare versions where it helps.
2. Write your version in `candidate/`: `candidate/harness.md`, `candidate/library/skills/*.py`, `candidate/CHANGES.md` (what you changed, and which episodes, by path, showed the need for each change) and `candidate/predictions.json`: for each change, the training episodes you expect it to turn into successes, `[{"change": "<short name>", "fixes": ["<task>_s<seed>", ...]}]`. After the evaluation, `store/v<k>/prediction_check.json` shows which predictions held; read the earlier versions' checks.
3. Test changed or new skills where you can before you hand them over.

## General, not task-specific
The harness is judged on scenes and perturbations it has never seen. So:
- **Skills are named and parameterized by what they do** (move safely, grasp, lift, place, release, open or close, turn, push, re-measure, recover), never by a training task or its objects; a skill must make sense for an object you have not seen.
- **No task recipes** in `harness.md`: state each lesson for a kind of object, action or perturbation (thin, tall, round, hollow, articulated, hinged or sliding, out of reach of the base, ...) and say why it holds. Drop lessons that only make sense for one training scene.
- A reviewer (another model) flags added lines that name training objects or scenes; you will have to generalize or remove them.

## Constraints
- No task names, object names, positions or instructions of the training scenes in the harness or the skills. Skills take positions, sizes and directions as parameters or measure them from the cameras.
- Skills import only `numpy`, `math` and each other (`from library.skills.<module> import <name>`), and use only the robot calls in `robot_api.md`.
- `harness.md` is read by the live agent at the start of every task, under a time limit: keep it to what helps it act (at most 400 lines). Change at most about {max_change} lines (harness + skills) per version: change what the records support best.
- Do not change `store/` or `train/`.
- Aim to finish within about {minutes} minutes. End with a short summary of your version.
