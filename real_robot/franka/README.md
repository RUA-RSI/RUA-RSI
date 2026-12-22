# RUA-RSI on a Franka FR3

A Franka FR3 with a Franka Hand, a fixed side camera and a wrist camera, both RGB only, with only their intrinsics known
(the harness first calibrates the side camera from the gripper). This folder runs the live stage of RUA-RSI on it, and
the two baselines of the paper (Online and Direct).

| Path | What |
| --- | --- |
| `tasks/<task>/` | One task: `harness.md` and `library/skills/` written in stage 1 by an agent in its own simulated copy of the scene, built from the two first frames; `task.json`, `contract.md`, `success.py`, `scene.xml`, `test_plan.py` and `frames/`. |
| `station_io.py` | The only file to adapt: six methods that connect RUA-RSI to the robot and the cameras. |
| `station.json` | The station's calibration: the tool point, the side camera's pose, the wrist camera's mount, the intrinsics. |
| `setup.sh`, `check.sh`, `run_trial.sh`, `pack_trial.sh` | Install, a read-only check, one trial, a zip of the trials. |
| `stage1/` | How the harnesses were chosen: every stage-1 attempt's dry runs in its own world and in the other attempts' worlds. |
| `code` | A link to the repository root (the robot adapter is `rua_rsi/franka/`). |

## Tasks

| Task | Instruction (abridged; full text in `tasks/<task>/task.json`) |
| --- | --- |
| `cube_bowl` | Put each cube into the bowl of its colour. |
| `cube_order` | Six cells, five cubes: rearrange them through the empty cell so that they read red, yellow, green, blue, purple. |
| `cup_pairs` | Lift cups one at a time until two blocks of the same colour are uncovered. |
| `dice_plates` | Count the plates, then turn the die so that face is up. |
| `fruit_basket`, `pen_slots`, `stack_tableware`, `toast_plates` | Further pick-and-place tasks; see their `task.json`. |

The paper reports `cube_order` and `cube_bowl` (five trials of each method per task), with the objects placed anew
before every trial.

## Run

```bash
cd real_robot/franka
./setup.sh                                  # .venv with numpy, MuJoCo, Pillow, imageio; then a check
codex login                                 # or Claude Code: export CLAUDE_CODE_OAUTH_TOKEN=..., and BACKEND=claude below
./setup.sh --ping                           # one tiny call through the agent CLI and the sandbox
```

Adapt `station_io.py` to the robot's Python interface:

| Method | What it must do |
| --- | --- |
| `read()` | `{"q": 7 joint angles, "ee_pose": [x, y, z, rx, ry, rz], "gripper": 0 open .. 1 closed}`; `ee_pose` is the flange in the base frame (metres, extrinsic xyz Euler angles). |
| `move_pose(pose)` | Move the flange to `pose`, return when the move has ended (`{"ok": False, "error": ...}` if refused). |
| `move_joints(q)` | Move to 7 joint angles. |
| `gripper(close)` | Close or open fully. |
| `wait(seconds)` | Hold still. |
| `images()` | `{"side": RGB, "wrist": RGB}`, HxWx3 uint8. |

Then fill in `station.json` (fields described in it) and run:

```bash
./check.sh                                  # reads the state once, never moves; pose_convention.ok must be true
./run_trial.sh cube_bowl sim                # a dry run in the simulated scene
./run_trial.sh cube_bowl motion             # a short motion test without the agent (e-stop at hand)
./run_trial.sh cube_bowl                    # RUA-RSI: a live agent follows tasks/cube_bowl/ (45 min at most)
./run_trial.sh cube_bowl online             # Online: a live agent with only the instruction, the frames and the API
./run_trial.sh cube_bowl direct             # Direct: a program written from the frames with no robot, then run once
./run_trial.sh score <trial dir> yes "..."  # the operator's verdict for a finished trial
./pack_trial.sh                             # zips each new trial folder into uploads/ (no logins, keys or links)
```

Each trial folder keeps `trial.json` (task, agent, time, steps, the operator's score), the agent's events, every script
it ran with both cameras before and after, and every robot command.

## A new task

Capture the two first frames into `inputs/<task>/frames/` with a `task.json`, run stage 1 with no robot
(`python -m rua_rsi.franka.evolve batch ...`, several attempts per task), choose an attempt by its dry runs in the
other attempts' worlds (`python -m rua_rsi.franka.evolve cross ...`), and copy it into `tasks/<task>/`
(`python -m rua_rsi.franka.handover`).
