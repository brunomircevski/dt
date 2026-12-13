#!/usr/bin/env bash
# p17 GPU node: check.sh with ./tree, --hybrid tree identity ref vs new (CPU part).
#   sbatch -J p17-gpu -p ampere -c 16 --oversubscribe -t 6:00:00 -o $J/gpu-%j.log $J/gpu.sh
set -uo pipefail
J=/home/bmircevski/jobs/proposals/p17
cd /home/bmircevski/.t3/worktrees/dt/t3-6b36cacb-a08e8975122838b5
export SLURM_SUBMIT_DIR=$PWD REPEAT_WARMUP=1 GPU_MIN_MIB=40000
echo "node $(hostname) $(date '+%F %T')"; nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu --format=csv
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits | awk -F", " '$1==2||$1==3' | sort -t, -k2,2n | head -1 | cut -d, -f1)
. bench/tools/cluster/gpu80.sh; echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
echo "== check.sh new tree"; TREE_BIN=$J/bin/new/tree tests/check.sh 2>&1 | tail -1; echo "check status ${PIPESTATUS[0]}"
bench/tools/cluster/ab.sh $J/ab-ampere-hyb-ident $J/cases/var-hyb.txt $J/cases/hyb-ident.txt 1 1
echo "all done $(date '+%F %T')"
