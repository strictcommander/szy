#!/bin/bash
set -euo pipefail
# 根文件系统只读，仅允许本项目目录写入。
exec bwrap --ro-bind / / \
  --bind /home/em/szy/MoSE3 /home/em/szy/MoSE3 \
  --unshare-pid --proc /proc \
  --dev /dev \
  --dev-bind /dev/nvidia0 /dev/nvidia0 \
  --dev-bind /dev/nvidiactl /dev/nvidiactl \
  --dev-bind /dev/nvidia-uvm /dev/nvidia-uvm \
  --dev-bind /dev/nvidia-uvm-tools /dev/nvidia-uvm-tools \
  --chdir /home/em/szy/MoSE3/repo \
  /bin/bash --noprofile --norc -c \
  'source /home/em/szy/MoSE3/env.sh && exec /home/em/szy/MoSE3/.venv/bin/python -B "$@"' \
  bash "$@"
