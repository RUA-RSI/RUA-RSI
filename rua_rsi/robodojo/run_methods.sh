#!/usr/bin/env bash
# The live methods one after the other on the box's single Isaac slot: online, then rsi stage 2 (stage 1 runs ahead with
# `driver --stage1-only`). Waits for any running RoboDojo session (tmux rd_win / rd_drv) to end first.
# usage: run_methods.sh <tag> <stage1_dir> "<task> <task> ..." [layouts=3]
WIN="${RUA_RSI_RD_WIN:?set RUA_RSI_RD_WIN to the Windows-side rua_rsi folder (RoboDojo, venv, runs) as seen from WSL}"
set -u
tag=$1; stage1=$2; tasks=$3; eps=${4:-3}
cd ~/project/rua_rsi
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl GALLIUM_DRIVER=llvmpipe PATH=$HOME/.local/bin:$PATH
unset DISPLAY WAYLAND_DISPLAY
source ~/miniconda3/etc/profile.d/conda.sh && conda activate rua_rsi_arm   # rua_rsi + torch, warp 1.8, cuRobo (the practice world plans with RoboDojo's planner)
export CLAUDE_CODE_OAUTH_TOKEN=$(cat ~/project/rua_rsi/secrets/claude_oauth_token)
while tmux has-session -t rd_win 2>/dev/null || tmux has-session -t rd_drv 2>/dev/null; do sleep 30; done

run_mode() {  # <mode> <name> <wait_min> <driver args...>
  local mode=$1 name=$2 wait=$3; shift 3
  mkdir -p runs/$name
  (cd RUA_RSI && python -u -m rua_rsi.robodojo.driver --run-root $WIN/runs/$name --out ~/project/rua_rsi/runs/$name \
     --backend claude --auth subscription --model claude-opus-5-5 --mode $mode --idle-exit-min 900 --max-weekly 0.85 "$@" \
     >> ../logs/$name.driver.log 2>&1) &
  local drv=$!
  for t in $tasks; do
    bash RUA_RSI/rua_rsi/robodojo/run_win.sh $t 0 $eps $name $wait >> logs/$name.win.log 2>&1
    echo "[win] $t exit $?" >> logs/$name.win.log
  done
  sleep 60; kill $drv 2>/dev/null; wait $drv 2>/dev/null
  echo "[methods] $mode done $(date)" >> logs/$name.win.log
}

run_mode online rd_online_opus55_$tag 600 --timeout-min 40
run_mode rsi rd_rsi_opus55_$tag 600 --timeout-min 60 --real-min 40 --stage1-from $stage1
echo "[methods] all done $(date)"
