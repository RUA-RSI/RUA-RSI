#!/usr/bin/env bash
# Direct baseline, step 1 (no robot needed): an agent writes policy.py once from the task's first frames.
#   ./direct.sh <task>            e.g. ./direct.sh press_number
# Same agent settings as run_se3.sh: BACKEND=claude|codex, AUTH=bedrock|subscription|api_key, MODEL; SPEED (0.5) sets the
# step budget the program is told about (scaled like the RUA-RSI trials); MINUTES (20) is the agent's time; OUT.
# Step 2, on the station: POLICY=<OUT>/workspace/policy.py ./run_se3.sh <task>   (runs it once, no live agent)
set -euo pipefail
cd "$(dirname "$0")"
[ $# -ge 1 ] || { sed -n 2,7p "$0"; exit 1; }
TASK=$1; shift
BACKEND=${BACKEND:-codex}; AUTH=${AUTH:-subscription}
case "$BACKEND/$AUTH" in
  claude/bedrock) M=us.anthropic.claude-opus-5-5 ;; claude/*) M=claude-opus-5-5 ;;
  codex/bedrock)  M=openai.gpt-6-astra ;;            codex/*)  M=gpt-6-astra ;;
  *) M= ;;
esac
MODEL=${MODEL:-$M}; SPEED=${SPEED:-0.5}; MINUTES=${MINUTES:-20}; PYTHON=${PYTHON:-.venv/bin/python}
H=tasks/$TASK; [ -d "$H" ] || { echo "no task $H (tasks: $(ls tasks | tr '\n' ' '))"; exit 1; }
OUT=${OUT:-direct/${TASK}_${MODEL##*.}_$(date +%m%d_%H%M%S)}
SB=(); "$PYTHON" -c "import sys; sys.exit(0 if float('$SPEED') < 1 else 1)" && SB+=(--scale-budget)
export PYTHONPATH=code${PYTHONPATH:+:$PYTHONPATH}
"$PYTHON" -m rua_rsi.se3.direct_real write --handover "$H" --out "$OUT" --backend "$BACKEND" --auth "$AUTH" --model "$MODEL" \
  --minutes "$MINUTES" --speed "$SPEED" ${SB[@]+"${SB[@]}"} "$@"
echo
echo "policy: $OUT/workspace/policy.py   (the agent's notes: $OUT/workspace/notes.md, goal.json)"
echo "on the station:  POLICY=$OUT/workspace/policy.py ./run_se3.sh $TASK"
