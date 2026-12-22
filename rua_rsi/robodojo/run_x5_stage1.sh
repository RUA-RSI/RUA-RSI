#!/usr/bin/env bash
# rsi stage 1 again, in the practice world with RoboDojo's arms, on the episodes whose stage 1 (floating grippers)
# never got a practice success. Same budget and gate as rd_rsi_stage1_opus55_32task.
set -u
cd ~/project/rua_rsi
name=rd_rsi_stage1_x5_simfail
root=runs/x5_simfail_frames
mkdir -p $root runs/$name
python3 - <<PY
import json, glob, os
a = json.load(open("runs/rsi_audit.json"))
eps = sorted(k.split("|")[1] for k, v in a.items() if k.startswith("rsi|") and not v.get("practice_success_any"))
for ep in eps:
    src = json.load(open(sorted(glob.glob(f"runs/rd_rsi*/{ep}/stage1.json"))[0]))["frames_from"]
    dst = f"$root/{ep}"
    if not os.path.lexists(dst):
        os.symlink(src, dst)
print(len(eps), "episodes")
PY
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl GALLIUM_DRIVER=llvmpipe PATH=$HOME/.local/bin:$PATH
unset DISPLAY WAYLAND_DISPLAY
source ~/miniconda3/etc/profile.d/conda.sh && conda activate rua_rsi_arm
export CLAUDE_CODE_OAUTH_TOKEN=$(cat secrets/claude_oauth_token)
cd RUA_RSI && python -u -m rua_rsi.robodojo.driver --stage1-only --run-root ~/project/rua_rsi/$root \
  --out ~/project/rua_rsi/runs/$name --backend claude --auth subscription --model claude-opus-5-5 --mode rsi \
  --timeout-min 60 --real-min 40 --parallel 6 --idle-exit-min 5 --max-weekly ${MAXW:-0.85} >> ../logs/$name.log 2>&1
echo "[x5 stage1] done $(date)" >> ../logs/$name.log
