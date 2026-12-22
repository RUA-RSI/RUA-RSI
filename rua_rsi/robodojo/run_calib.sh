#!/usr/bin/env bash
# Run the calibration program in RoboDojo for one task's first layout(s): start Isaac, hand each ready episode calib.py
# and go.json {"mode": "calib"}. usage: run_calib.sh <task> <episodes> <run_name> [gpu_uuid]
WIN="${RUA_RSI_RD_WIN:?set RUA_RSI_RD_WIN to the Windows-side rua_rsi folder (RoboDojo, venv, runs) as seen from WSL}"
set -uo pipefail
task=$1; eps=$2; name=$3; gpu=${4:-0}
WR=~/project/rua_rsi/RUA-RSI/rua_rsi/robodojo
root=$WIN/runs/$name
mkdir -p "$root" ~/project/rua_rsi/logs
RUA_RSI_RD_GPU=$gpu bash $WR/run_win.sh "$task" 0 "$eps" "$name" 30 > ~/project/rua_rsi/logs/$name.win.log 2>&1 &
pid=$!
done_eps=0
while kill -0 $pid 2>/dev/null; do
  for r in "$root"/*/ready.json; do
    [ -f "$r" ] || continue
    d=$(dirname "$r")
    if [ ! -f "$d/go.json" ]; then
      cp $WR/calib.py "$d/calib.py"
      echo '{"mode": "calib"}' > "$d/go.json"
      echo "[calib] go $(basename $d) $(date +%T)"
    fi
  done
  sleep 5
done
wait $pid
echo "[calib] isaac exit $? $(date +%T)"
