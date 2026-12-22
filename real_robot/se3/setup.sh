#!/usr/bin/env bash
# Set up this folder on a new machine: a Python venv with the packages, then the checker.
# Usage: ./setup.sh [doctor arguments, e.g. --backend claude --auth bedrock --ping]
set -euo pipefail
cd "$(dirname "$0")"
pick() {
  for p in python3.12 python3.13 python3.11 python3.14 python3.10 python3; do
    if command -v "$p" >/dev/null 2>&1 && "$p" -c 'import sys, venv; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 14) else 1)' 2>/dev/null; then
      echo "$p"; return 0
    fi
  done
  return 1
}
PY=${PYTHON:-$(pick || true)}
if [ -n "$PY" ] && "$PY" -m venv .venv 2>/dev/null && [ -x .venv/bin/python ]; then
  .venv/bin/python -m pip install -q --upgrade pip
  .venv/bin/python -m pip install -q -r requirements.txt
else
  echo "[setup] no usable Python 3.10-3.14 venv; using uv to install Python 3.12"
  command -v uv >/dev/null 2>&1 || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
  uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python -r requirements.txt
fi
command -v bwrap >/dev/null 2>&1 || [ "$(uname)" != Linux ] || echo "[setup] optional: sudo apt install bubblewrap (agent sandbox)"
command -v claude >/dev/null 2>&1 || echo "[setup] Claude Code not found: curl -fsSL https://claude.ai/install.sh | bash"
command -v codex >/dev/null 2>&1 || echo "[setup] Codex not found (only for GPT-6 Astra): npm install -g @openai/codex"
PYTHONPATH="$PWD/code" .venv/bin/python -m rua_rsi.se3.doctor "$@"
