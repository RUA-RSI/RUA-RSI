#!/usr/bin/env bash
# Connect to the robot through station_io.py, read the state and save both camera images. MOVES NOTHING.
#   ./check.sh            -> trials/check_<time>/ (check.json, side.png, wrist.png, *_calib.json)
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD:$PWD/code${PYTHONPATH:+:$PYTHONPATH}" RUA_RSI_FRANKA_STATION="$PWD/station.json"
exec ./.python -m rua_rsi.franka.run_real check --io "${IO:-station:station_io:RsiStationIO}" --out "trials/check_$(date +%m%d_%H%M%S)"
