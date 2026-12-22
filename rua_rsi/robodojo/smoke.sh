#!/usr/bin/env bash
# Smoke test: one episode of <task> with a fixed policy (no agent). usage: smoke.sh <task> <run_name> [policy.py]
WIN="${RUA_RSI_RD_WIN:?set RUA_RSI_RD_WIN to the Windows-side rua_rsi folder (RoboDojo, venv, runs) as seen from WSL}"
set -u
task=$1; name=$2; pol=${3:-}; HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; root=$WIN/runs/$name
rm -rf "$root"; mkdir -p "$root" ~/project/rua_rsi/logs
bash "$HERE/run_win.sh" "$task" 0 1 "$name" 15 > ~/project/rua_rsi/logs/$name.log 2>&1 &
for i in $(seq 1 120); do ep=$(ls -d "$root"/*_L* 2>/dev/null | head -1); [ -n "$ep" ] && [ -f "$ep/ready.json" ] && break; sleep 5; done
[ -z "${ep:-}" ] && { echo "no episode"; exit 1; }
echo "ready: $ep"; cp "${pol:-$HERE/smoke_policy.py}" "$ep/policy.py"; echo '{"mode": "policy"}' > "$ep/go.json"
for i in $(seq 1 240); do [ -f "$ep/result.json" ] && break; sleep 5; done
cat "$ep/result.json"; wait
