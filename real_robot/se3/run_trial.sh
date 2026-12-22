#!/usr/bin/env bash
# One live trial: ./run_trial.sh <task> <io> [more run_real arguments]
#   io: remote:localhost:7071:link.key (station link), station:<module>:<Class> (on the station PC), sim:... (dry run)
# Agent: BACKEND=claude|codex (claude), AUTH=bedrock|subscription|api_key (bedrock), MODEL (per backend/auth).
# SPEED (0.5; below 1 the step budget is scaled with --scale-budget), MINUTES (per task), PYTHON (.venv/bin/python), OUT.
set -euo pipefail
cd "$(dirname "$0")"
[ $# -ge 2 ] || { sed -n 2,6p "$0"; exit 1; }
TASK=$1; IO=$2; shift 2
BACKEND=${BACKEND:-claude}; AUTH=${AUTH:-bedrock}
case "$BACKEND/$AUTH" in
  claude/bedrock) M=us.anthropic.claude-opus-5-5 ;;
  claude/*)       M=claude-opus-5-5 ;;
  codex/bedrock)  M=openai.gpt-6-astra ;;
  codex/*)        M=gpt-6-astra ;;
  *)              M= ;;
esac
MODEL=${MODEL:-$M}
case "$TASK" in
  press_number) DM=40 ;; cover_blocks) DM=45 ;; plug_charger) DM=60 ;; *) DM=90 ;;
esac
MINUTES=${MINUTES:-$DM}; SPEED=${SPEED:-0.5}; PYTHON=${PYTHON:-.venv/bin/python}
H=tasks/$TASK
[ -d "$H" ] || { echo "no task $H (tasks: $(ls tasks | tr '\n' ' '))"; exit 1; }
SB=""; if "$PYTHON" -c "import sys; sys.exit(0 if float('$SPEED') < 1 else 1)"; then SB="--scale-budget"; fi
OUT=${OUT:-trials/rua_rsi_${TASK}_$(date +%m%d_%H%M%S)}
export PYTHONPATH="$PWD/code${PYTHONPATH:+:$PYTHONPATH}"
set -x
exec "$PYTHON" -m rua_rsi.se3.run_real trial --handover "$H" --io "$IO" --out "$OUT" --backend "$BACKEND" --auth "$AUTH" \
  ${MODEL:+--model "$MODEL"} --minutes "$MINUTES" --speed "$SPEED" $SB "$@"
