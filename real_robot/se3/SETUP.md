# Setting up a new machine

RUA-RSI runs on one machine, the **RUA-RSI side**: this folder, an agent CLI and its credentials. It reaches the robot
through the **station link**. A small server on the station PC wraps the station SDK (`StationIO`), and an SSH tunnel
carries the link to its port. 

## 1. Install

```bash
./setup.sh
```

The script picks a Python 3.10–3.14 (if none is found it installs 3.12 with `uv`) and creates `.venv`. It installs
`requirements.txt` (numpy, scipy, mujoco, pillow, imageio, imageio-ffmpeg) and runs the checker. On Linux, also install
bubblewrap if you can (`sudo apt install bubblewrap`): the agent then runs in a sandbox that sees only its workspace. It
is optional; see section 3. GPUs are not needed. Tested: Python 3.12 + MuJoCo 3.3.0 + numpy 2.2.6, and Python 3.14 +
MuJoCo 3.17.0 + numpy 2.5.4.

## 2. The agent and its credentials

Install the CLI once:
- Claude Code: `curl -fsSL https://claude.ai/install.sh | bash` (or `npm install -g @anthropic-ai/claude-code`);
- Codex: `npm install -g @openai/codex` (codex-cli 0.162 or later).

Then choose one mode and pass it to `run_trial.sh` as `BACKEND`, `AUTH`, `MODEL` (or to `run_real` as `--backend`,
`--auth`, `--model`).

| Agent | `BACKEND` / `AUTH` | `MODEL` (default) | Credentials |
|---|---|---|---|
| Claude Opus 5.5 on Amazon Bedrock | `claude` / `bedrock` | `us.anthropic.claude-opus-5-5` | `export CLAUDE_CODE_USE_BEDROCK=1 AWS_REGION=us-west-2 AWS_BEARER_TOKEN_BEDROCK=<Bedrock API key>` (or AWS credentials: `AWS_PROFILE` / `~/.aws`) |
| Claude Opus 5.5 with a Claude login (Pro/Max/Team) | `claude` / `subscription` | `claude-opus-5-5` | `claude setup-token` on a machine with a browser, then `export CLAUDE_CODE_OAUTH_TOKEN=...`. Without the sandbox a normal login also works: `CLAUDE_CONFIG_DIR=~/.rua_rsi/claude-home claude`, then `/login` |
| Claude Opus 5.5 with an Anthropic API key | `claude` / `api_key` | `claude-opus-5-5` | `export ANTHROPIC_API_KEY=...` |
| GPT-6 Astra through Codex on Amazon Bedrock | `codex` / `bedrock` | `openai.gpt-6-astra` | `export AWS_REGION=us-west-2 AWS_BEARER_TOKEN_BEDROCK=<Bedrock API key>` |
| GPT-6 Astra through Codex with a ChatGPT login | `codex` / `subscription` | `gpt-6-astra` | `codex login` (on a headless machine: `codex login --device-auth`) |
| GPT-6 Astra through Codex with an API key | `codex` / `api_key` | `gpt-6-astra` | `export CODEX_API_KEY=...` (or `OPENAI_API_KEY`) |

Check a mode before a trial; `--ping` makes one tiny live call (a few cents) through the same CLI, credentials and sandbox:

```bash
PYTHONPATH=code .venv/bin/python -m rua_rsi.se3.doctor --backend claude --auth bedrock --ping
PYTHONPATH=code .venv/bin/python -m rua_rsi.se3.doctor --backend codex  --auth bedrock --ping
```

A Bedrock API key can be short-term (up to 12 h). If a call fails with "security token ... expired", make a new key.

## 3. Sandbox

`run_real` and `run_trial.sh` take `--sandbox auto|on|off`, default `auto`.

- **`auto`:** on Linux, with bubblewrap installed and working, the agent runs isolated. It sees its workspace, the code and
  the CLI; everything else on the machine is hidden. Otherwise (macOS, no bubblewrap, or Ubuntu 24.04 blocking
  unprivileged user namespaces) the agent runs directly in its workspace, and the runner prints a note.
- **Codex:** inside our sandbox, its own sandbox is switched off (`danger-full-access`), because it fails on some kernels.
  Without our sandbox Codex keeps its own (`workspace-write`). Set `RUA_RSI_CODEX_SANDBOX` to override.
- **Fresh agent state:** each run starts with a fresh per-run CLI home in both modes, with no history or user config. A
  login file (Codex) is linked in.

## 4. The station side

See `station/STATION.md`. In short:
1. SE3 fills in `station/station_io_template.py`: `read`, `command`, `images`, `close` on the station SDK.
2. On the station PC (Python 3.10+, `pip install -r requirements.txt`, this folder), serve it:
   ```bash
   PYTHONPATH=code:station python -m rua_rsi.se3.station_link serve --io station:station_io_template:StationIO --port 7071 --key-file link.key
   ```
3. Copy `link.key` to the RUA-RSI side, open a tunnel (`ssh -N -L 7071:localhost:7071 <station-pc>`), then check the
   link and the conventions:
   ```bash
   PYTHONPATH=code .venv/bin/python -m rua_rsi.se3.doctor --io remote:localhost:7071:link.key            # read once, no motion
   PYTHONPATH=code .venv/bin/python -m rua_rsi.se3.station_check --io remote:localhost:7071:link.key \
       --topdown-calib tasks/press_number/frames/topdown_t0_calib.json --out check/                    # tool points on images
   PYTHONPATH=code .venv/bin/python -m rua_rsi.se3.station_check --io remote:localhost:7071:link.key \
       --topdown-calib tasks/press_number/frames/topdown_t0_calib.json --out check/ --wiggle --speed 0.3  # 3 cm lifts
   ```

## 5. A trial

```bash
./run_trial.sh press_number remote:localhost:7071:link.key            # Claude Opus on Bedrock (default)
BACKEND=codex AUTH=bedrock ./run_trial.sh press_number remote:localhost:7071:link.key
./run_trial.sh hanoi remote:localhost:7071:link.key --sandbox off     # extra arguments go to run_real
SPEED=1 ./run_trial.sh cover_blocks remote:localhost:7071:link.key    # full speed, normal budget
```

**Defaults:**
- `SPEED=0.5` with `--scale-budget`: at half speed a task takes about 1.6–1.7× the steps, so the step budget is
  divided by the speed.
- Time limit `MINUTES` by task: press 40, cover 45, plug 60, hanoi, hang and pack 90.

**Outputs.** Each trial writes `trials/rua_rsi_<task>_<time>/`: `trial.json`, `commands.jsonl` (every command and reading),
`cameras.mp4`, `workspace/real/` (every script and the frames after it) and `agent_events.jsonl`. Score it with
`python -m rua_rsi.se3.run_real score --trial <dir> --success yes|no --notes "..."`. Send the folder back.

## 6. A dry run without the station

The same path, with a simulated scene standing in for `StationIO`. 

```bash
T=press_number; W=tasks/$T
MUJOCO_GL=egl PYTHONPATH=code .venv/bin/python -m rua_rsi.se3.station_link serve --io sim:$W/scene.xml:$W/frames:$W/success.py --port 7071 --key-file link.key &
./run_trial.sh $T remote:localhost:7071:link.key
```

The simulated scene needs OpenGL: on a headless Linux machine `MUJOCO_GL=egl` (GPU or Mesa EGL); on macOS leave
`MUJOCO_GL` unset (with a display). The real station needs no rendering on the RUA-RSI side.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `doctor`: station model fails | an old copy of the code with a newer MuJoCo (≥ 3.4 changed joint damping); use this repository's code |
| `bubblewrap ... cannot run` | `--sandbox off`, or allow unprivileged user namespaces |
| Codex 401 "security token ... expired" | the Bedrock API key expired; make a new one |
| Codex 401 "workspace routing discovery unauthorized" | the ChatGPT login expired: `codex login` |
| a script reports `no_real_robot` | the agent cannot reach the reality socket; use the runner (`run_trial.sh` / `run_real trial`), not the CLI alone |
| `budget exhausted` at half speed | `--scale-budget` (default in `run_trial.sh`) |
| dry run: `EGLError` / `glGetError` when the simulated scene starts | no OpenGL on this machine: use one with a GPU, or install Mesa (`sudo apt install libegl1 libgl1-mesa-dri libosmesa6`, then `MUJOCO_GL=egl` or `osmesa`). Station runs do not need it |
