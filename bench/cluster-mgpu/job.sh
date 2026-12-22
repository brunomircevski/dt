#!/bin/bash
# One dataset of the multi-GPU benchmark on hopper (whole node, all 4 H100s):
#   sbatch -J mgpu-<dataset> bench/cluster-mgpu/job.sh <dataset>   (from the repository root)
#SBATCH -p hopper
#SBATCH --exclusive
#SBATCH -c 32
#SBATCH -t 04:00:00
#SBATCH -o bench/cluster-mgpu/logs/job-%j.out
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export LD_LIBRARY_PATH=/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
unset CUDA_VISIBLE_DEVICES
export TMPDIR="$(mktemp -d "/tmp/dt-mgpu-$SLURM_JOB_ID.XXXXXX")"
trap 'rm -rf -- "$TMPDIR" /dev/shm/dt-mgpu-"$SLURM_JOB_ID"' EXIT
trap 'exit 143' TERM INT
export TREE_COMMIT="$(cat bench/cluster-mgpu/COMMIT 2>/dev/null || echo unknown)"
echo "job $SLURM_JOB_ID on $(hostname), $(nproc) CPUs, $(date '+%F %T'), tree $TREE_COMMIT"
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader
# logind's RemoveIPC wipes /dev/shm ~10 s after the job's PAM session starts
sleep 20
python3 bench/cluster-mgpu/run_mgpu.py "$@"
echo "done $(date '+%F %T')"
