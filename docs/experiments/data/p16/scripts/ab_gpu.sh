#!/usr/bin/env bash
# p16: ab.sh on the idlest A100 40 GB of ampere (GPU 2 or 3), or a free 80 GB card if FREE80=1 and one is idle.
# Submit from the worktree root: sbatch -p ampere -c 16 --oversubscribe ... ab_gpu.sh <ab.sh args>
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv,noheader
nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv,noheader
pick=$(nvidia-smi --query-gpu=index,memory.total,memory.used,utilization.gpu --format=csv,noheader,nounits |
  awk -F', *' -v free80="${FREE80:-0}" '($2 < 50000 || free80 == 1) && $3 < 100 && $4 == 0 {print $2 < 50000, $1}' | sort -n | head -1 | cut -d' ' -f2)
[ -n "$pick" ] || { echo "no idle GPU"; exit 1; }
export CUDA_VISIBLE_DEVICES=$pick GPU_MIN_MIB=40000
echo "using GPU $pick; load: $(uptime)"
( while sleep 600; do echo "$(date '+%T') gpus: $(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tr '\n' ' ')"; done ) &
bash bench/tools/cluster/ab.sh "$@"
# then PROFILE_ROUNDS rounds of one tree each with --profile (it refuses --repeat)
if [ -n "${PROFILE_ROUNDS:-}" ]; then
  PROFILE=1 REPEAT_WARMUP=0 bash bench/tools/cluster/ab.sh "$1/profile" "$2" "$3" "$PROFILE_ROUNDS" 1
fi
kill %1 2>/dev/null
