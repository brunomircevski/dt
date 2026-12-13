#!/usr/bin/env bash
# p16 final on one ampere A100 40 GB: identity matrix, GPU memory, timing A/B, check.sh
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
J=/home/bmircevski/jobs/proposals/p16
export CUDA_DEVICE_ORDER=PCI_BUS_ID
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv,noheader
pick=$(nvidia-smi --query-gpu=index,memory.total,memory.used,utilization.gpu --format=csv,noheader,nounits |
  awk -F', *' '$2 < 50000 && $3 < 100 && $4 == 0 {print $1}' | head -1)
[ -n "$pick" ] || { echo "no idle 40 GB GPU"; exit 1; }
export CUDA_VISIBLE_DEVICES=$pick GPU_MIN_MIB=40000
echo "using GPU $pick; $(uptime)"
( while sleep 600; do echo "$(date '+%T') gpus: $(nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | tr '\n' ' ') load $(cut -d' ' -f1 /proc/loadavg)"; done ) &
mon=$!
echo "== identity"
REPEAT_WARMUP=0 bash bench/tools/cluster/ab.sh $J/final/ident $J/final/ident_variants.txt $J/final/ident_cases.txt 1 1
echo "== GPU memory (peak memory.used, 50 ms samples)"
D=/home/bmircevski/datasets
for c in "--gpu-only --cart -d 10 --rows 5000000 $D/ecbdl/train.f32" "--gpu-only --cart -d 10 --rows 1250000 $D/sorel/train.f32" \
         "--gpu-only --cart -d 10 $D/chess/chess_1b.f32" "--hybrid --cart -d 10 --rows 5000000 $D/ecbdl/train.f32" "--gpu-only --cart $D/higgs/train.f32"; do
  for v in ref final; do
    b=/home/bmircevski/jobs/proposals/ref/tree; [ $v = final ] && b=$J/bin/final/tree
    nvidia-smi --id=$pick --query-gpu=memory.used --format=csv,noheader,nounits -lms 50 > $J/final/mem.tmp &
    s=$!; $b $c > /dev/null 2>&1; kill $s; wait $s 2>/dev/null
    echo "mem $v | $c | $(sort -n $J/final/mem.tmp | tail -1) MiB"
  done
done
rm -f $J/final/mem.tmp
echo "== timing"
bash bench/tools/cluster/ab.sh $J/final/time $J/final/variants.txt $J/final/cases.txt 5 3
echo "== check.sh"
TREE_BIN=$J/bin/final/tree tests/check.sh 2>&1 | tail -3
kill $mon
echo "all done $(date)"
