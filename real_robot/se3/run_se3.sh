#!/usr/bin/env bash
# One episode on an SE3 station through the SE3 Labs SDK (se3labs 0.0.3): the operator runs the station from the SE3
# dashboard; this machine is the policy, through SE3's relay. Nothing of ours runs on the station PC.
#   ./run_se3.sh <task> [recording|registry|ROBODOJO-REAL-NN] [more se3sdk trial arguments]
#   recording (default): the task's own instruction and setup (tasks/<task>/task.json)
#   registry / ROBODOJO-REAL-NN: the RoboDojo-Real task, sampled with SEED; its instruction comes from the station
# Needs: se3labs auth login (once); SE3LABS_STATION=<station id> SE3LABS_ADDRESS=<relay host:port>.
# Agent: BACKEND=claude|codex, AUTH=bedrock|subscription|api_key, MODEL, as in run_trial.sh.
# ROLLOUT_MIN (rollout limit asked of the station; default by task), SEED (0), SPEED (0.5), PYTHON (.venv/bin/python).
# Dry run without a station: FAKE=1 ./run_se3.sh press_number  (an in-process stand-in speaks the same SDK messages)
# Baselines (by default the same time limit as RUA-RSI's live agent: 45 min, or less if the task's rollout is shorter):
#   Direct: POLICY=direct/<run>/workspace/policy.py ./run_se3.sh <task>   runs that program once, no live agent
#           (written beforehand, with no robot, by ./direct.sh <task>)
#   Online: ONLINE=1 ./run_se3.sh <task>   a live agent with no hand-over: only the task, the first frames and the API
# MINUTES: the agent's (or the program's) time limit; the station's rollout limit is then MINUTES + 2.
set -euo pipefail
cd "$(dirname "$0")"
[ $# -ge 1 ] || { sed -n 2,15p "$0"; exit 1; }
TASK=$1; shift
WHICH=recording
if [ $# -ge 1 ] && [[ "$1" != -* ]]; then WHICH=$1; shift; fi
BACKEND=${BACKEND:-claude}; AUTH=${AUTH:-bedrock}
case "$BACKEND/$AUTH" in
  claude/bedrock) M=us.anthropic.claude-opus-5-5 ;; claude/*) M=claude-opus-5-5 ;;
  codex/bedrock)  M=openai.gpt-6-astra ;;            codex/*)  M=gpt-6-astra ;;
  *) M= ;;
esac
MODEL=${MODEL:-$M}
case "$TASK" in press_number) DM=40 ;; cover_blocks) DM=45 ;; plug_charger) DM=60 ;; *) DM=90 ;; esac
if [ -n "${ONLINE:-}${POLICY:-}" ]; then MINUTES=${MINUTES:-$(( DM - 2 < 45 ? DM - 2 : 45 ))}; fi   # as RUA-RSI's live agent (run_real: 45 min)
if [ -n "${MINUTES:-}" ]; then DM=$(( ${MINUTES%.*} + 2 )); fi
ROLLOUT_MIN=${ROLLOUT_MIN:-$DM}; SPEED=${SPEED:-0.5}; SEED=${SEED:-0}; PYTHON=${PYTHON:-.venv/bin/python}
H=tasks/$TASK; [ -d "$H" ] || { echo "no task $H"; exit 1; }
EXTRA=()
[ -n "${ONLINE:-}" ] && EXTRA+=(--online)
[ -n "${MINUTES:-}" ] && EXTRA+=(--minutes "$MINUTES")
SB=(); "$PYTHON" -c "import sys; sys.exit(0 if float('$SPEED') < 1 else 1)" && SB+=(--scale-budget)
FAKEARG=(); [ -n "${FAKE:-}" ] && FAKEARG+=(--fake "sim:$H/scene.xml:$H/frames:$H/success.py")
POLARG=(); if [ -n "${POLICY:-}" ]; then [ -f "$POLICY" ] || { echo "no policy $POLICY"; exit 1; }; POLARG+=(--policy "$POLICY"); fi
[ -n "${ONLINE:-}" ] && [ -n "${POLICY:-}" ] && { echo "ONLINE and POLICY are two different baselines; set one"; exit 1; }
[ -n "${ONLINE:-}" ] && POLARG+=(--out "trials/se3_online_${TASK}_$(date +%m%d_%H%M%S)")
export PYTHONPATH=code${PYTHONPATH:+:$PYTHONPATH}
set -x
exec "$PYTHON" -m rua_rsi.se3.se3sdk trial --handover "$H" --task "$WHICH" --seed "$SEED" --max-rollout-min "$ROLLOUT_MIN" \
  ${FAKEARG[@]+"${FAKEARG[@]}"} ${POLARG[@]+"${POLARG[@]}"} "$@" -- --backend "$BACKEND" --auth "$AUTH" --model "$MODEL" --speed "$SPEED" ${SB[@]+"${SB[@]}"} ${EXTRA[@]+"${EXTRA[@]}"}
