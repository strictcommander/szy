#!/bin/bash
set -euo pipefail
source /home/em/szy/MoSE3/env.sh
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME" "$XDG_DATA_HOME" "$XDG_STATE_HOME" \
  "$PIP_CACHE_DIR" "$HF_HUB_CACHE" "$HF_XET_CACHE" "$TORCH_HOME" \
  "$PYTORCH_KERNEL_CACHE_PATH" "$CUDA_CACHE_PATH" "$TRITON_CACHE_DIR" \
  "$IMAGEIO_USERDIR" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
cd "$MOSE3_ROOT"
git clone https://github.com/mose3-tracker/MoSE3.git repo
git -C repo rev-parse HEAD > logs/source_commit.txt
/usr/bin/python3 -B -m venv .venv
.venv/bin/python -B -m pip install 'torch==2.6.0' --index-url https://download.pytorch.org/whl/cu126
.venv/bin/python -B -m pip install -r repo/requirements.txt
.venv/bin/python -B -m pip check
.venv/bin/python -B -m pip freeze > logs/requirements.installed.txt
printf 'INSTALL_COMPLETE\n'
