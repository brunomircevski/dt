#!/usr/bin/env bash
# p13 final: tests, depth-10 timing (ref/c/ca --gpu, 3 x 3, --profile), identity at unlimited depth (ID=1).
set -uo pipefail
P=/home/bmircevski/jobs/proposals/p13
node=$(hostname -s)
cd "$SLURM_SUBMIT_DIR"
echo "job $SLURM_JOB_ID on $node $(date '+%F %T'), cpus $(nproc), affinity $(taskset -pc $$ | cut -d: -f2)"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv
export CUDA_DEVICE_ORDER=PCI_BUS_ID
CUDA_VISIBLE_DEVICES=$(nvidia-smi --query-gpu=index,memory.total,memory.used,utilization.gpu --format=csv,noheader,nounits |
  awk -F', ' '$2 >= 80000 {print $3 + 100 * $4, $1}' | sort -n | head -1 | cut -d' ' -f2)
export CUDA_VISIBLE_DEVICES
echo "using GPU $CUDA_VISIBLE_DEVICES"; cat $P/bin/new/COMMIT $P/bin/ref/COMMIT
[ "${SKIP_TESTS:-}" = 1 ] || for flags in "DT_P13_BITS=1" "DT_P13_PACK=1" "DT_P13_BITS=1 DT_P13_PACK=1"; do
  echo "== tests/check.sh with [$flags]"; env $flags TREE_BIN=$P/bin/new/tree tests/check.sh 2>&1 | tail -1
done
export REPEAT_WARMUP=1
bench/tools/cluster/ab.sh $P/$node-d10 $P/variants-time.txt $P/cases-d10-$node.txt 3 3
PROFILE=1 bench/tools/cluster/ab.sh $P/$node-profile $P/variants-time.txt $P/cases-d10-$node.txt 1 1
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
echo "done $(date '+%F %T')"
