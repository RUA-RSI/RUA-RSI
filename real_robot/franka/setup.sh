#!/usr/bin/env bash
# Set up this folder: a Python venv with the packages, then a check of Python, the sandbox and (optionally) the agent.
#   ./setup.sh                      # packages + offline checks
#   ./setup.sh --ping               # + one tiny Codex call (GPT-6 Astra) to prove the login works
#   BACKEND=claude ./setup.sh --ping   # the same for Claude Code (needs CLAUDE_CODE_OAUTH_TOKEN, see README)
# To use the station's own Python (the one that has the `rsi` wrapper): PYTHON=/path/to/python ./setup.sh
set -euo pipefail
cd "$(dirname "$0")"
if [ -n "${PYTHON:-}" ]; then
  "$PYTHON" -m pip install -q -r requirements.txt
  PYBIN=$(command -v "$PYTHON" || echo "$PYTHON")
else
  for p in python3.12 python3.13 python3.11 python3.10 python3; do command -v "$p" >/dev/null 2>&1 && PY=$p && break; done
  "$PY" -m venv --system-site-packages .venv          # system site-packages: so the station's `rsi` wrapper stays importable
  .venv/bin/python -m pip install -q --upgrade pip
  .venv/bin/python -m pip install -q -r requirements.txt
  PYBIN="$PWD/.venv/bin/python"
fi
# ./.python: the interpreter the other scripts use (a wrapper, not a symlink: a venv is found from the path it is run by)
printf '#!/bin/sh\nexec "%s" "$@"\n' "$PYBIN" > .python && chmod +x .python
command -v bwrap >/dev/null 2>&1 || [ "$(uname)" != Linux ] || echo "[setup] optional: sudo apt install bubblewrap (the agent then runs in a sandbox that sees only its workspace)"
command -v codex >/dev/null 2>&1 || command -v claude >/dev/null 2>&1 || echo "[setup] no agent CLI found: npm install -g @openai/codex, then: codex login   (or Claude Code, see README section 1)"
PING=(); [ "${1:-}" = "--ping" ] && PING=(--ping)
PYTHONPATH="$PWD/code" ./.python -m rua_rsi.se3.doctor --backend "${BACKEND:-codex}" --auth "${AUTH:-subscription}" ${PING[@]+"${PING[@]}"} || true
PYTHONPATH="$PWD/code" ./.python -m pytest -q -p no:cacheprovider code/tests/test_franka.py 2>/dev/null || PYTHONPATH="$PWD/code" ./.python -c "import rua_rsi.franka.robot, rua_rsi.franka.world; print('[setup] rua_rsi.franka imports ok')"
