#!/usr/bin/env bash
# Start win_main.py on Windows for one task (holding the box's Isaac lock so other Isaac jobs queue behind it).
# usage: run_win.sh <task> <layout_set> <episodes> <run_name> [wait_min]
WIN="${RUA_RSI_RD_WIN:?set RUA_RSI_RD_WIN to the Windows-side rua_rsi folder (RoboDojo, venv, runs) as seen from WSL}"
set -euo pipefail
task=$1; seed=$2; eps=$3; name=$4; wait=${5:-60}
mkdir -p "$WIN/runs/$name" ~/project/rua_rsi/logs
cd "$WIN/RoboDojo"
# GPU: RUA_RSI_RD_GPU (an index or a UUID, default 0) and one lock per GPU, so one Isaac process runs per GPU
gpu=${RUA_RSI_RD_GPU:-0}
mkdir -p "$WIN/locks"; lock=${RUA_RSI_RD_LOCK:-$WIN/locks/$gpu.lock}
export OMNI_KIT_ACCEPT_EULA=YES ACCEPT_EULA=Y PYTHONIOENCODING=utf-8 PYTHONUTF8=1 CUDA_VISIBLE_DEVICES=$gpu
export WSLENV=OMNI_KIT_ACCEPT_EULA:ACCEPT_EULA:PYTHONIOENCODING:PYTHONUTF8:RUA_RSI_RD_CAPTURE_ONLY:CUDA_VISIBLE_DEVICES  # RoboDojo prints emoji; the console is GBK
exec flock $lock \
  "$WIN/venv/Scripts/python.exe" -u rua_rsi_main.py --task_name "$task" --seed "$seed" --episodes "$eps" \
  --run_root "$(wslpath -w "$WIN/runs/$name")" --wait_min "$wait"
