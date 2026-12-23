# RUA-RSI: Robot-Use Agents That Build Worlds to Recursively Improve Themselves

Yunbei Zhang<sup>1\*†</sup>, Janet Wang<sup>1\*</sup>, Yue Yang<sup>2</sup>, Peilin Meng<sup>3</sup>, Yunhao Luo<sup>3</sup>,
Jihun Hamm<sup>1</sup>, Nuno Vasconcelos<sup>4</sup>, Yijiang Li<sup>4†</sup>

<sup>1</sup>Tulane &nbsp;&nbsp; <sup>2</sup>UNC &nbsp;&nbsp; <sup>3</sup>UMich &nbsp;&nbsp; <sup>4</sup>UCSD &nbsp;&nbsp;&nbsp;&nbsp; <sup>\*</sup>Equal contribution &nbsp;&nbsp; <sup>†</sup>Co-corresponding authors

**[Project page](https://RUA-RSI.github.io)** &nbsp;·&nbsp; **[Paper](https://RUA-RSI.github.io/assets/RUA-RSI.pdf)** &nbsp;·&nbsp; **[Blog](https://yunbeizhang.github.io/RUA-RSI/)** &nbsp;·&nbsp; arXiv (coming soon)

![RUA-RSI](assets/teaser.jpg)

A robot-use agent (RUA) is a coding agent that reads a robot's camera images and writes the code that moves it. It sees
a new scene only through a few frames and gets a single attempt. RUA-RSI is recursive self-improvement (RSI) for such
agents: it lets them rehearse first. The agent turns the first frames into a physics simulation of the scene, runs the
task there and in perturbed copies, and writes what it learns into a **harness**: the steps, a check after each, repairs
for likely failures, and tested skills. A new agent follows the harness on the real robot while watching the cameras.

- On **640 held-out scenes** of LIBERO-PRO, LIBERO-Plus and LIBERO-MAX, RUA-RSI raises Claude Opus 5.5 from 63.3% (a
  program written once) and 67.8% (a live agent) to **79.7%**, and to **83.6%** when rehearsal starts from a Meta
  Harness, ahead of a fine-tuned π<sub>0.5</sub> (72.7%).
- The gains hold for GPT-6 Astra and Gemini 4 Argon, carry over to two-arm (RoboDojo) and mobile (RoboCasa365)
  manipulation, and to two physical robots. On a Franka arm, RUA-RSI succeeds in **10 of 10** trials, against 5 for a
  live agent and 0 for a program written once.
- RUA-RSI-Continuous passes the general part of each harness on to the next task: 86.7% at $1.38 per task.

## How it works

![Method](assets/method.jpg)

| Stage | What happens |
| --- | --- |
| 1. World Building | From the first frames (and depth and calibration, when the environment has them) the agent builds a MuJoCo world of the objects that matter and the real robot, with a test of when the task is done. |
| 2. Rehearsal | It runs the task in this world and in copies whose objects are shifted or moved during the run, and revises its plan after every failed dry run. |
| 3. Harness | It writes `harness.md` and `library/skills/`. No policy is handed over. |
| 4. Live Execution | A new agent session holds only the harness and the robot API, runs short scripts on the robot and looks at the cameras after each. |

The agent never sees object poses, the success check or anything else inside the environment. It works in a bubblewrap
sandbox and reaches the robot through a socket.

## Install

```bash
sudo apt install bubblewrap                          # the agents' sandbox
git clone https://github.com/RUA-RSI/RUA-RSI.git
bash RUA-RSI/scripts/setup_env.sh /path/to/workdir   # a venv with LIBERO (robosuite 1.4, MuJoCo 3.3) and this package
source /path/to/workdir/rua_rsi_env.sh
python -m pytest -q RUA-RSI/tests                    # offline tests: no simulator downloads, no credentials
```

The agents are the Claude Code CLI (`--backend claude`) and the Codex CLI (`--backend codex`), with a subscription
login, an API key or Amazon Bedrock (`--auth subscription | api_key | bedrock`); Gemini runs through an
OpenAI-compatible endpoint (`--backend local`). `rua-rsi check-backends` makes one tiny call to check the credentials.
LIBERO-PRO, LIBERO-Plus, LIBERO-MAX, RoboCasa365 and RoboDojo each need their own checkout: see
[docs/SETUP.md](docs/SETUP.md).

## Run

A first run on one LIBERO scene needs only the install above and Claude Code. Log in with `claude setup-token` and export
the token as `CLAUDE_CODE_OAUTH_TOKEN`, or use an API key with `--auth api_key`.

```bash
rua-rsi run --suite libero_object --task 0 --mode rsi --backend claude --timeout-min 40 --real-min 30
```

One held-out LIBERO-MAX scene with each method, from the repository folder:

```bash
export RUA_RSI_LIBERO_MAX_CASES=benchmarks/v1/libero_max100c.json   # the scene file that --task counts in
S="--benchmark libero_max --task 0 --backend claude --auth bedrock"
rua-rsi run $S --mode direct   --timeout-min 20                 # Direct: a program written once from the frames
rua-rsi run $S --mode online   --timeout-min 40                 # Online: a live agent, no rehearsal
rua-rsi run $S --mode rsi      --timeout-min 40 --real-min 30   # RUA-RSI
rua-rsi run $S --mode meta_rsi --timeout-min 40 --real-min 30   # RUA-RSI-Meta (meta/frozen/libero_opus_v9)
```

Each run writes `runs/run_<time>_<id>/` with the agent's workspace (the frames, `world.xml`, `harness.md`, the skills,
every script run on the scene), the agent's event logs, `reality.mp4` and `result.json` (`success` is the
benchmark's own check).

Many scenes and methods at once, from a spec:

```bash
rua-rsi batch --spec configs/smoke/libero_bedrock.yaml --gpus 0-3 --jobs-per-gpu 2 --out runs/smoke
python scripts/batch_status.py runs/smoke        # one line per job
python scripts/analyze_batch.py runs/smoke       # success, time and cost by method, and where runs fail
```

## Reproducing the paper

| Experiment | Spec |
| --- | --- |
| LIBERO-MAX, LIBERO-PRO, LIBERO-Plus, round 1 (640 scenes), Claude Opus 5.5 | `configs/libero/heldout_*_opus.yaml` |
| Round 2 (940 more scenes) | `configs/libero/round2_*_opus.yaml` |
| GPT-6 Astra and Gemini 4 Argon | `configs/libero/astra_*.yaml`, `configs/libero/argon_max100c.yaml` |
| RUA-RSI-Continuous (540 scenes in sequences) | `configs/libero/continuous_*_opus.yaml` |
| RoboCasa365 (50 held-out kitchen scenes) | `configs/robocasa/` |
| RoboDojo (two arms, Isaac Sim) | `rua_rsi/robodojo/` (`run_methods.sh`, `run_x5_stage1.sh`, `run_x5_full.sh`) |
| Bimanual SE3 station | [`real_robot/se3/`](real_robot/se3/README.md) |
| Franka FR3 | [`real_robot/franka/`](real_robot/franka/README.md) |

The scene sets are in `benchmarks/` and were fixed before any method ran on them. The Meta Harnesses are frozen in
`meta/frozen/` (LIBERO: `libero_opus_v9`; RoboCasa365: `casa_opus_v3`, `casa_astra_v5`) and were evolved with
`python -m rua_rsi.meta.evolve` on the development scenes in `meta_train/`. [docs/REPRODUCE.md](docs/REPRODUCE.md) gives
the commands, the outside baselines (Show-Harness and π<sub>0.5</sub>) and how to evolve a Meta Harness.

## Layout

```
rua_rsi/             the package
  loop.py, live.py   one task end to end: Direct; the live modes (online, rsi, meta_rsi, rsi_cont3)
  world/             the agent's world: builder tools, the practice robot, dry runs (practice.py)
  harness/           the prompts and the agent's workspace
  reality/           each benchmark as "reality" behind a socket (LIBERO, LIBERO-MAX, RoboCasa365)
  meta/              Meta Harness evolution;  continual.py: RUA-RSI-Continuous
  backends/          Claude Code, Codex and OpenAI-compatible agents;  sandbox.py: the bubblewrap sandbox
  baselines/         Show-Harness and π0.5 on the same scenes
  robodojo/, se3/, franka/   RoboDojo and the two physical robots
library/             the starting library of every rehearsal
meta/frozen/         the frozen Meta Harnesses;  meta_train/: their development scenes
configs/, benchmarks/   batch specs and scene sets
real_robot/          the per-task harnesses and run scripts of the two physical robots
```

## Citation

```bibtex
@misc{zhang2026ruarsi,
  title  = {RUA-RSI: Robot-Use Agents That Build Worlds to Recursively Improve Themselves},
  author = {Zhang, Yunbei and Wang, Janet and Yang, Yue and Meng, Peilin and
            Luo, Yunhao and Hamm, Jihun and Vasconcelos, Nuno and Li, Yijiang},
  year   = {2026},
  url    = {https://RUA-RSI.github.io}
}
```

## License

The code is under the [MIT license](LICENSE). Third-party parts keep their own licenses, next to the files: the Franka FR3
and Panda hand models (`rua_rsi/franka/assets/fr3/`, Apache 2.0), the YAM arm model (`rua_rsi/se3/assets/yam_station/`,
MIT), and RoboDojo's ARX X5 model and motion planner (`rua_rsi/robodojo/x5/`, MIT).

## Acknowledgements

We thank [SE3 Labs](https://se3labs.ai) for providing data collection and real-world robotic evaluation infrastructure that supported this research.
