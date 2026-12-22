#!/usr/bin/env bash
# rsi with the X5-arm practice world, live on RoboDojo: one Isaac slot (GPU) and one driver per call. Stage 1 comes
# from the --stage1-only run rd_rsi_stage1_x5 (waits for it when queued there); same budgets as rd_rsi_opus55_32task.
# usage: run_x5_full.sh <run_name> <isaac_gpu_uuid> "<task> <task> ..." [layouts=3]
WIN="${RUA_RSI_RD_WIN:?set RUA_RSI_RD_WIN to the Windows-side rua_rsi folder (RoboDojo, venv, runs) as seen from WSL}"
set -u
name=$1; gpu=$2; tasks=$3; eps=${4:-3}
cd ~/project/rua_rsi
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl GALLIUM_DRIVER=llvmpipe PATH=$HOME/.local/bin:$PATH
unset DISPLAY WAYLAND_DISPLAY
source ~/miniconda3/etc/profile.d/conda.sh && conda activate rua_rsi_arm
export CLAUDE_CODE_OAUTH_TOKEN=$(cat ${TOKEN_FILE:-secrets/claude_oauth_token} | sed -n ${TOKEN_LINE:-1}p)   # TOKEN_FILE/LINE: another credential
export RUA_RSI_SKIP_EPS="${SKIP_EPS:-}"   # the driver leaves these alone
export RUA_RSI_PLANNER_GPU=${RUA_RSI_PLANNER_GPU:-0}   # cuRobo for the practice world; Isaac elsewhere
mkdir -p runs/$name
(cd RUA_RSI && python -u -m rua_rsi.robodojo.driver --run-root $WIN/runs/$name --out ~/project/rua_rsi/runs/$name \
   --backend claude --auth subscription --model claude-opus-5-5 --mode rsi --idle-exit-min 900 --max-weekly ${MAXW:-0.85} \
   --timeout-min 60 --real-min 40 --stage1-from ~/project/rua_rsi/runs/rd_rsi_stage1_x5 \
   --stage1-wait-root ~/project/rua_rsi/runs/x5_simfail_frames >> ../logs/$name.driver.log 2>&1) &
drv=$!
# SKIP_EPS: episodes already run elsewhere; Isaac gets go.json "none" for them so the driver never takes them
for e in ${SKIP_EPS:-}; do
  (until [ -f $WIN/runs/$name/$e/ready.json ]; do sleep 2; done
   echo '{"mode": "none", "skipped": true}' > $WIN/runs/$name/$e/go.json) &
done
for t in $tasks; do
  RUA_RSI_RD_GPU=$gpu bash RUA_RSI/rua_rsi/robodojo/run_win.sh $t 0 $eps $name 900 >> logs/$name.win.log 2>&1
  echo "[win] $t exit $?" >> logs/$name.win.log
done
sleep 60; kill $drv 2>/dev/null; wait $drv 2>/dev/null
echo "[x5 full] done $(date)" >> logs/$name.win.log
