#!/usr/bin/env bash
# One episode on the Franka station.
#   ./run_trial.sh <task> [mode]
#     mode = trial (default)  RUA-RSI: a live Codex agent (GPT-6 Astra) follows tasks/<task>/harness.md on the robot
#            online           baseline: a live agent with no harness (only the instruction, the first frames and the API)
#            direct           baseline: an agent writes one program from the first frames (no robot, MINUTES_DIRECT=20),
#                             then it runs once on the robot with no agent watching
#            scripted         no LLM: run tasks/<task>/test_plan.py once on the robot (the harness's scripted dry run)
#            motion           no LLM: a short supervised motion test of the adapter above the table (motion_test.py)
#            sim, sim-online, sim-direct   dry runs of trial / online / direct WITHOUT the robot: the agent-built world
#                             of the task stands in for the station
#            sim-scripted     test_plan.py in that world, no LLM, no robot
#   ./run_trial.sh score <trial dir> <yes|no> "<notes>"     record your verdict for a finished trial
#   Agent: BACKEND (codex), AUTH (subscription | api_key | bedrock), MODEL (gpt-6-astra; openai.gpt-6-astra on Bedrock),
#          MINUTES (45: the live agent's limit, the same for trial and online). The station: IO (station:station_io:RsiStationIO), station.json.
set -euo pipefail
cd "$(dirname "$0")"
[ $# -ge 1 ] || { sed -n 2,15p "$0"; exit 1; }
export PYTHONPATH="$PWD:$PWD/code${PYTHONPATH:+:$PYTHONPATH}" RUA_RSI_FRANKA_STATION="$PWD/station.json"
if [ "$1" = score ]; then
  [ $# -ge 3 ] || { echo 'usage: ./run_trial.sh score <trial dir> <yes|no> "<notes>"'; exit 1; }
  exec ./.python -m rua_rsi.franka.run_real score --trial "$2" --success "$3" --notes "${4:-}"
fi
TASK=$1; MODE=${2:-trial}
H=tasks/$TASK; [ -d "$H" ] || { echo "no task $H (tasks: $(ls tasks | tr '\n' ' '))"; exit 1; }
BACKEND=${BACKEND:-codex}; AUTH=${AUTH:-subscription}
case "$BACKEND/$AUTH" in codex/bedrock) M=openai.gpt-6-astra ;; codex/*) M=gpt-6-astra ;; claude/bedrock) M=us.anthropic.claude-opus-5-5 ;; *) M=claude-opus-5-5 ;; esac
MODEL=${MODEL:-$M}
IO=${IO:-station:station_io:RsiStationIO}
OUT=trials/${MODE}_${TASK}_$(date +%m%d_%H%M%S)
AG=(--backend "$BACKEND" --auth "$AUTH" --model "$MODEL")
LIVE=${MINUTES:-45}; WRITE=${MINUTES_DIRECT:-20}
case "$MODE" in
  trial)        exec ./.python -m rua_rsi.franka.run_real trial --handover "$H" --io "$IO" --out "$OUT" "${AG[@]}" --minutes "$LIVE" ;;
  online)       exec ./.python -m rua_rsi.franka.run_real trial --online --handover "$H" --io "$IO" --out "$OUT" "${AG[@]}" --minutes "$LIVE" ;;
  direct)       exec ./.python -m rua_rsi.franka.direct_real trial --handover "$H" --io "$IO" --out "$OUT" "${AG[@]}" --minutes "$WRITE" ;;
  scripted)     exec ./.python -m rua_rsi.franka.run_real scripted --handover "$H" --io "$IO" --out "$OUT" ;;
  motion)       exec ./.python -m rua_rsi.franka.run_real scripted --handover "$H" --io "$IO" --out "$OUT" --policy motion_test.py ;;
  sim-motion)   exec ./.python -m rua_rsi.franka.run_real scripted --handover "$H" --io "sim:$H:1" --out "$OUT" --policy motion_test.py ;;
  sim)          exec ./.python -m rua_rsi.franka.run_real trial --handover "$H" --io "sim:$H:1" --out "$OUT" "${AG[@]}" --minutes "$LIVE" ;;
  sim-online)   exec ./.python -m rua_rsi.franka.run_real trial --online --handover "$H" --io "sim:$H:1" --out "$OUT" "${AG[@]}" --minutes "$LIVE" ;;
  sim-direct)   exec ./.python -m rua_rsi.franka.direct_real trial --yes --handover "$H" --io "sim:$H:1" --out "$OUT" "${AG[@]}" --minutes "$WRITE" ;;
  sim-scripted) exec ./.python -m rua_rsi.franka.run_real scripted --handover "$H" --io "sim:$H:1" --out "$OUT" ;;
  *) echo "unknown mode $MODE"; exit 1 ;;
esac
