#!/usr/bin/env bash
# tests/check.sh with each given binary (submit from the worktree root)
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
nvidia-smi --query-gpu=index,name,memory.used,utilization.gpu --format=csv,noheader
export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | sort -t, -k2n | head -1 | cut -d, -f1)
echo "GPU $CUDA_VISIBLE_DEVICES"
for b in "$@"; do echo "== $b"; TREE_BIN="$b" tests/check.sh 2>&1 | tail -4; echo "exit ${PIPESTATUS[0]}"; done
