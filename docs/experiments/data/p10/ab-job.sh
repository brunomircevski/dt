#!/bin/bash
# p10 A/B: ab-job.sh <out-dir> <cases> <rounds> <repeat> <profile-rounds> <min-gpu-mib>
# timing (no --profile) into <out-dir>, then <profile-rounds> rounds of one tree with --profile into <out-dir>-profile
P=/home/bmircevski/jobs/proposals/p10
cd $P
export GPU_MIN_MIB=${6:-80000}
. $P/pickgpu.sh
export REPEAT_WARMUP=2
echo "CPUs: $(nproc) $(taskset -pc $$)"; uptime
$P/ab.sh "$1" $P/variants.txt "$2" "$3" "$4"
nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv; uptime
if [ "${5:-0}" -gt 0 ]; then
  PROFILE=1 $P/ab.sh "$1-profile" $P/variants.txt "$2" "$5" 1
  nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_memory --format=csv; uptime
fi
