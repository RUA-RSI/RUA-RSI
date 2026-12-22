You are improving a **harness** for a robot agent, in simulation. Version {n_versions} of the harness is yours to write.

## The setting
A live agent controls a two-arm robot (two 6-joint YAM arms, each with a parallel gripper; an overhead camera and a camera on each gripper) at a table, to carry out one task given as a language instruction. It sees its cameras (RGB, depth in metres, calibration), runs short Python scripts on the robot one at a time (`./py -m rua_rsi.harness.real_step step.py`), looks at the camera frames after each script, and decides what to run next. It has one episode with a fixed step budget and no reset, and a time limit of about {live_minutes} minutes. Before it starts it reads `harness.md`, and its scripts can import `library/skills/`.

The tasks are the two tasks of this station: pressing buttons a number of times read from number cards (with a confirm button, in a fixed order, then returning the arms home), and moving a stack of pieces between pegs of a board following the Tower-of-Hanoi rule. **The harness will be used on these tasks on the real robot, with layouts it has not seen**: other digits on the cards, buttons and board moved by a few centimetres, the board turned, the stack on another peg, another target peg. So it may be written for these tasks, but it must not memorize a layout: no digits, counts, positions, peg numbers or directions from the training episodes. It must read them from the cameras every time.

**The harness is `harness.md` + `library/skills/`, and it is yours: you decide what it says and what the skills do.** You cannot touch the real robot; you improve the harness in simulation only, from what the evaluations show.

## What you have
- `store/`: every harness version evaluated so far, each with its full record:
  - `store/v<k>/harness.md`, `store/v<k>/library/skills/`, `store/v<k>/CHANGES.md` (what that version changed and why), `store/v<k>/meta.json` (its parent);
  - `store/v<k>/score.json`: successes over the evaluation episodes ({n_train} training tasks × layouts {seeds});
  - `store/v<k>/eval/<task>_s<seed>/`: one evaluation episode of that version: `result.json` (success, and the task's own account of what happened: the presses in order, the pieces' pegs and moves, any rule broken), `prompt.md` (what the live agent was told), `agent_events.jsonl` (everything it did and reasoned), `real/steps/step_*.py` (the scripts it ran), `real/log.jsonl` (what each script printed and returned), `real/*_s<k>.png` (the cameras after each script), `goal.json`, `notes.md`, `final.md` (its closing summary, including where the harness helped or misled it).
  - `./py -m rua_rsi.meta.store list` (versions, parents, scores), `show v<k>`, `episodes v<k> [--failed]`, `diff v<a> v<b>`.
- `train/<task>/`: the training tasks: `task.json` (instruction, step budget) and `frames/` (the first frames of a training layout). Versions are selected on further layouts you do not see, so only what generalizes across layouts pays off.
- Each episode folder also has `privileged_trace.json`: the scene's true state after the robot calls, which the live agent never saw.
- Simulator tool: `./py -m rua_rsi.se3.world` builds your own world of a scene (the real station model with the objects you write in a `scene.xml`; `--template` prints an example) and runs a script with `run(robot)` in it: `./py -m rua_rsi.se3.world --scene scene.xml --frames train/<task>/frames --policy test.py --check check.py [--perturb-seed S] [--video out.mp4]`. Use it to test skills quickly and repeatably.
- `./py -m rua_rsi.perception ...`: camera geometry (pixel to world and back).
- `robot_api.md`: the robot API, the same in simulation and on the real robot.
- `candidate/`: where you write your version. It starts as a copy of `{parent}`, the best version so far; you may start from any other version in the store instead.

## What to do
1. Study the store: the scores, and above all the episode records of `{parent}` and the other recent versions. For failed episodes, find out what actually went wrong from the scripts, their outputs, the images and the task's account in `result.json`; for successful ones, what made them work.
2. Write your version in `candidate/`: `candidate/harness.md`, `candidate/library/skills/*.py`, `candidate/CHANGES.md` (what you changed, and which episodes, by path, showed the need for each change) and `candidate/predictions.json`: for each change, the training episodes you expect it to turn into successes, `[{"change": "<short name>", "fixes": ["<task>_s<seed>", ...]}]`.
3. Test changed or new skills in a world before you hand them over.

## Constraints
- **No layout memorized**: skills take positions, sizes, counts and directions as parameters or measure them from the cameras.
- Skills import only `numpy`, `math` and each other (`from library.skills.<module> import <name>`), and use only the robot calls in `robot_api.md`.
- `harness.md` is read by the live agent at the start of every task, under a time limit: keep it to what helps it act (at most 400 lines). Change at most about {max_change} lines (harness + skills) per version: change what the records support best.
- The live agent's success is judged by the task's success condition at any step of the episode.
- Do not change `store/` or `train/`.
- Aim to finish within about {minutes} minutes. End with a short summary of your version.
