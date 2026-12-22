#!/usr/bin/env bash
# Create the RUA-RSI Python environment with LIBERO (robosuite 1.4 + MuJoCo).
#
# Usage:  bash scripts/setup_env.sh [WORKDIR]
#   Put WORKDIR (and this repo) on the machine's large data disk, never on a small root disk.
#   WORKDIR defaults to the parent of this repo. It will contain:
#     WORKDIR/venvs/rua_rsi   the virtualenv
#     WORKDIR/LIBERO           a clone of the official LIBERO repo (bddl files, init states, assets)
#     WORKDIR/.libero          LIBERO's config dir (we set LIBERO_CONFIG_PATH so ~/.libero is untouched)
#
# Pins follow LIBERO's own requirements, updated for Python 3.12 (robosuite 1.4.0 + mujoco 3.3.0).
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORKDIR="${1:-$(dirname "$REPO_DIR")}"
VENV="$WORKDIR/venvs/rua_rsi"
LIBERO_DIR="$WORKDIR/LIBERO"
PY="${PYTHON:-python3}"

echo "[setup] repo=$REPO_DIR workdir=$WORKDIR venv=$VENV"
mkdir -p "$WORKDIR/venvs" "$WORKDIR/.cache"
# keep package caches on the data disk too
export XDG_CACHE_HOME="$WORKDIR/.cache" UV_CACHE_DIR="$WORKDIR/.cache/uv" PIP_CACHE_DIR="$WORKDIR/.cache/pip"

if [ ! -d "$LIBERO_DIR/.git" ]; then
  git clone --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git "$LIBERO_DIR"
fi

if [ ! -x "$VENV/bin/python" ]; then
  "$PY" -m venv "$VENV"
fi
# shellcheck disable=SC1091
source "$VENV/bin/activate"
python -m pip install -q -U pip uv

uv pip install \
  "mujoco==3.3.0" "robosuite==1.4.0" "bddl==1.0.1" "gym==0.25.2" \
  "numpy>=1.26,<2.3" easydict cloudpickle future "imageio[ffmpeg]" pillow pyyaml \
  opencv-python-headless h5py matplotlib termcolor scipy pytest
# LIBERO stores init states as torch pickles; the CPU wheel is enough to read them.
uv pip install torch --index-url https://download.pytorch.org/whl/cpu
uv pip install -e "$LIBERO_DIR"
# LIBERO's top-level folder has no __init__.py, so PEP 660 editable installs miss the package;
# put the checkout on sys.path directly.
echo "$LIBERO_DIR" > "$(python -c 'import site; print(site.getsitepackages()[0])')/libero_src.pth"
uv pip install -e "$REPO_DIR"

# LIBERO asks an interactive question on first import unless a config exists.
export LIBERO_CONFIG_PATH="$WORKDIR/.libero"
mkdir -p "$LIBERO_CONFIG_PATH"
ROOT="$LIBERO_DIR/libero/libero"
cat > "$LIBERO_CONFIG_PATH/config.yaml" <<EOF
benchmark_root: $ROOT
bddl_files: $ROOT/bddl_files
init_states: $ROOT/init_files
datasets: $LIBERO_DIR/libero/datasets
assets: $ROOT/assets
EOF

cat > "$WORKDIR/rua_rsi_env.sh" <<EOF
# source this file before running RUA-RSI
source "$VENV/bin/activate"
export LIBERO_CONFIG_PATH="$LIBERO_CONFIG_PATH"
export MUJOCO_GL="\${MUJOCO_GL:-egl}"
export PYOPENGL_PLATFORM="\${PYOPENGL_PLATFORM:-egl}"
export XDG_CACHE_HOME="$WORKDIR/.cache" UV_CACHE_DIR="$WORKDIR/.cache/uv" PIP_CACHE_DIR="$WORKDIR/.cache/pip"
export HF_HOME="$WORKDIR/.cache/huggingface" TORCH_HOME="$WORKDIR/.cache/torch"
export RUA_RSI_CLAUDE_HOME="$WORKDIR/.rua_rsi/claude-home"
export PATH="\$HOME/.local/bin:\$PATH"
EOF

echo "[setup] done. Next: source $WORKDIR/rua_rsi_env.sh && python scripts/smoke_libero.py"
