#!/usr/bin/env bash
# Zip trial folders for upload into uploads/, without your agent login, the socket keys or symbolic links.
#   ./pack_trial.sh                      # every folder in trials/ not packed yet
#   ./pack_trial.sh trials/<dir> ...     # these folders (again, if already packed)
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD:$PWD/code${PYTHONPATH:+:$PYTHONPATH}"
./.python -m rua_rsi.franka.run_real pack --out uploads "$@"
echo
echo "The zips are in uploads/."
