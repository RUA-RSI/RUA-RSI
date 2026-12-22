# Setup

Put the repository, the venv, the simulators and the runs on a large disk. The folder that holds this repository is the
work directory; the benchmark checkouts below are looked for there unless their variables are set.

```bash
bash scripts/setup_env.sh /path/to/workdir      # venv + LIBERO + this package; caches under workdir/.cache
source /path/to/workdir/rua_rsi_env.sh
python scripts/smoke_libero.py                  # no agent: the environment, the camera geometry, motion
python -m pytest -q tests                       # offline tests
```

## Benchmarks

| Benchmark | `--benchmark` | Cameras | What to set |
| --- | --- | --- | --- |
| LIBERO | `libero` | `agentview`, `wrist` (with depth) | nothing (installed by `setup_env.sh`) |
| LIBERO-PRO | `libero_pro` | same | a checkout in `<workdir>/LIBERO-PRO`, or `RUA_RSI_LIBERO_PRO_ROOT` |
| LIBERO-Plus | `libero_plus` | same | a checkout in `<workdir>/LIBERO-plus`, or `RUA_RSI_LIBERO_PLUS_ROOT`; apply `patches/libero_plus_numpy2_fog.patch` |
| LIBERO-MAX | `libero_max` | same; objects move during the task | a checkout in `<workdir>/LIBERO-MAX`, or `RUA_RSI_LIBERO_MAX_ROOT`, next to LIBERO-Plus and the LIBERO-PRO version it pins (`<workdir>/LIBERO-PRO-max`, or `RUA_RSI_LIBERO_PRO_MAX_ROOT`). For one scene typed by hand, `RUA_RSI_LIBERO_MAX_CASES` names the file `--task` counts in |
| RoboCasa365 | `robocasa` | four, with depth; a mobile base | `RUA_RSI_ROBOCASA_PYTHON`: a separate venv with robosuite 1.5 and robocasa (and its kitchen assets); `RUA_RSI_RC_PRACTICE_PYTHON` (the same interpreter) runs RoboCasa's own PandaOmron in the agent's world |
| RoboDojo | (its own driver) | a head and two wrist cameras | Isaac Sim on a Windows machine driven from WSL: `RUA_RSI_RD_WIN` (the Windows-side folder with the RoboDojo checkout, its venv and the runs), `RUA_RSI_RD_GPU`, `RUA_RSI_PLANNER_GPU`; `rua_rsi/robodojo/sync_win.sh` copies the Windows-side pieces into the checkout |

LIBERO-PRO, LIBERO-Plus and LIBERO-MAX's LIBERO-PRO each read their paths from their own LIBERO config folder:
`<workdir>/.libero_pro`, `.libero_plus` and `.libero_pro_max`, each with a `config.yaml` like the one `setup_env.sh` writes to
`<workdir>/.libero`, pointing into that checkout. LIBERO-Plus's sensor-noise scenes need ImageMagick (`RUA_RSI_MAGICK_HOME` when
it is not installed system-wide).

Each benchmark runs in its own process (and, for RoboCasa365, its own Python). The agent reaches it only through a
socket with the agent key: `observe()`, `state()`, `move_to(xyz, yaw)`, `move_delta`, `open_gripper()`,
`close_gripper()`, `wait(steps)`, and `move_base(...)` for a mobile base. Every call costs control steps.

## Agents

| Agent | `--auth subscription` | `--auth api_key` | `--auth bedrock` |
| --- | --- | --- | --- |
| Codex (`--backend codex`, GPT-6 Astra) | `codex login` | `CODEX_API_KEY` or `OPENAI_API_KEY` | `AWS_REGION`, `AWS_BEARER_TOKEN_BEDROCK` |
| Claude Code (`--backend claude`, Claude Opus 5.5) | `CLAUDE_CODE_OAUTH_TOKEN` from `claude setup-token` | `ANTHROPIC_API_KEY` | `CLAUDE_CODE_USE_BEDROCK=1`, `AWS_REGION`, `AWS_BEARER_TOKEN_BEDROCK` |
| Gemini (`--backend local`) | | `RUA_RSI_LOCAL_PROVIDER=gemini`, `RUA_RSI_LOCAL_API_KEY`, `--model gemini-4-argon --endpoint https://generativelanguage.googleapis.com/v1beta/openai` | |

```bash
rua-rsi check-backends --backend all --auth subscription   # one tiny call per backend
rua-rsi sandbox-check                                      # what an agent can see inside the sandbox
```

The agent runs in a bubblewrap sandbox (`sudo apt install bubblewrap`) that sees only its workspace. On hosts that do not
allow nested namespaces, set `RUA_RSI_CODEX_SANDBOX=danger-full-access`; the outer sandbox still isolates the agent.
Keep keys in the shell or an untracked `.env`, never in the repository.
