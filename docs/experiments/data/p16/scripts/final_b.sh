#!/usr/bin/env bash
# p16 full-size sets on an idle 80 GB GPU (identity + timing, then one --profile round), or exit
# args: <out dir> <cases file> [rounds]
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
J=/home/bmircevski/jobs/proposals/p16
export CUDA_DEVICE_ORDER=PCI_BUS_ID
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv,noheader
pick=$(nvidia-smi --query-gpu=index,memory.total,memory.used,utilization.gpu --format=csv,noheader,nounits |
  awk -F', *' '$2 > 70000 && $3 < 100 && $4 == 0 {print $1}' | tail -1)
[ -n "$pick" ] || { echo "no idle 80 GB GPU"; exit 1; }
export CUDA_VISIBLE_DEVICES=$pick
echo "using GPU $pick; $(uptime)"
( while sleep 600; do echo "$(date '+%T') gpus: $(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tr '\n' ' ') load $(cut -d' ' -f1 /proc/loadavg)"; done ) &
OUT=$1 CASES=$2
bash bench/tools/cluster/ab.sh $OUT $J/full/variants.txt $CASES ${3:-3} 2
PROFILE=1 REPEAT_WARMUP=0 bash bench/tools/cluster/ab.sh $OUT/profile $J/full/variants.txt $CASES 1 1
kill %1
