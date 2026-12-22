#!/usr/bin/env bash
# Copy the Windows-side pieces of the RoboDojo adapter into the RoboDojo checkout that Isaac reads ($RUA_RSI_RD_WIN/RoboDojo).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RD="${RUA_RSI_RD_WIN_ROOT:-${RUA_RSI_RD_WIN:?set RUA_RSI_RD_WIN}/RoboDojo}"
cp "$HERE/win_main.py" "$RD/rua_rsi_main.py"
mkdir -p "$RD/rua_rsi_stubs" && cp -r "$HERE/win_stubs/h5py" "$RD/rua_rsi_stubs/"
cp "$HERE/camera_config_rua_rsi.yml" "$RD/env_cfg/camera/camera_config_rua_rsi.yml"
cp "$HERE/arx_x5_rua_rsi.yml" "$RD/env_cfg/arx_x5_rua_rsi.yml"
mkdir -p "$RD/XPolicyLab/policy/RUA_RSI"
cp "$HERE"/policy/{__init__.py,deploy.py,robot.py,deploy.yml} "$RD/XPolicyLab/policy/RUA_RSI/"
echo "synced to $RD"
