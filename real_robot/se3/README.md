# RUA-RSI on the bimanual SE3 station

The station has two 6-DoF YAM arms and three RGB cameras without depth: a top-down camera and one on each wrist. This
folder runs the live stage of RUA-RSI on it, and the two baselines of the paper (Online and Direct).

| Path | What |
| --- | --- |
| `tasks/<task>/` | One task: `harness.md` and `library/skills/` written in stage 1 by an agent in its own simulated copy of the scene, built from the station's first frames; `task.json` (instruction, step budget), `contract.md`, `success.py`, `scene.xml`, `test_plan.py` and `frames/`. |
| `run_se3.sh` | One episode through the SE3 Labs SDK (`se3labs` 0.0.3): the operator runs the station from the SE3 dashboard, this machine is the policy. |
| `run_trial.sh` | One episode through a `StationIO` served on the station PC (`station/`). |
| `direct.sh` | The Direct baseline: an agent writes one program from the first frames, with no robot. |
| `setup.sh`, `requirements.txt`, `SETUP.md` | Install, agent credentials, the station link, dry runs, troubleshooting. |
| `station/` | The `StationIO` template (about 40 lines) for another station. |
| `code` | A link to the repository root (`PYTHONPATH=code`). |

## Tasks

| Task | Instruction (abridged; full text in `tasks/<task>/task.json`) | Step budget |
| --- | --- | --- |
| `press_number` | Press each carded button as many times as its card shows, left one first, then the confirm button after each; arms home. | 2,400 |
| `cover_blocks` | Cover the three blocks with the upside-down cups from left to right, then uncover them in the order green, dark blue, cyan; arms home. | 2,400 |
| `plug_charger` | Plug the charger into the power strip, prongs fully in; arms home. | 3,600 |
| `pack_toys` | Put the car, hammer, shoe and toothbrush into the box, front ends pointing left, box not turned; arms home. | 4,800 |
| `hang_mugs` | Hang all the mugs on the mug rack by their handles; arms home. | 3,600 |
| `hanoi` | Move the three-piece stack to the left-arm end peg, one piece at a time, never larger on smaller. | 5,600 |

## Run

```bash
./setup.sh                                                     # venv, packages and the checker
export CLAUDE_CODE_USE_BEDROCK=1 AWS_REGION=us-west-2 AWS_BEARER_TOKEN_BEDROCK=...   # or another agent, see SETUP.md
.venv/bin/pip install "se3labs==0.0.3" && se3labs auth login
export SE3LABS_STATION=<station id> SE3LABS_ADDRESS=<relay host:port>
PYTHONPATH=code .venv/bin/python -m rua_rsi.se3.se3sdk check

./run_se3.sh press_number                                      # RUA-RSI: a live agent follows tasks/press_number/
ONLINE=1 ./run_se3.sh press_number                             # Online: a live agent with only the task, frames and API
./direct.sh press_number                                       # Direct, step 1 (no robot): writes one program
POLICY=direct/<run>/workspace/policy.py ./run_se3.sh press_number   # Direct, step 2: the program runs once
FAKE=1 ./run_se3.sh press_number                               # a dry run with a simulated stand-in station
```

`BACKEND` (`claude` or `codex`), `AUTH` (`bedrock`, `subscription` or `api_key`) and `MODEL` choose the agent; use the
same for all three methods. In the paper the live agent is GPT-6 Astra at half speed (`SPEED=0.5`, the default, with the
step budget scaled), and every method has the same time limit (45 minutes of agent time at most). Each trial is saved in
`trials/` with every command sent, every observation, the agent's scripts and the camera video;
`python -m rua_rsi.se3.inspect_trial trials/<trial>` summarizes one.

## A new task

1. Capture the first frames of every camera (the arms do not move):
   `python -m rua_rsi.se3.capture_frames live --io <io> --out inputs/my_task --task my_task --instruction "..." --max-steps 2400`.
2. Stage 1, with no robot: `python -m rua_rsi.se3.evolve_real batch --tasks inputs/my_task --agents "codex|bedrock|openai.gpt-6-astra|4" --minutes 50 --out stage1/my_task`.
3. Package the chosen run as a task folder: `python -m rua_rsi.se3.handover --pick my_task=<run> --task-root inputs --out .`.
4. Run it live: `./run_se3.sh my_task`.

For another robot, implement a `StationIO` (`station/station_io_template.py`) and fit the fixed camera's pose once.
