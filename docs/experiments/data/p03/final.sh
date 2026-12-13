#!/usr/bin/env bash
# p03 final A/B on one CPU node: golden tests, then ref vs new.
#   final.sh OUT
set -uo pipefail
cd "$SLURM_SUBMIT_DIR"
J=/home/bmircevski/jobs/proposals/p03
OUT=$J/$1; mkdir -p $OUT
echo "job $SLURM_JOB_ID on $(hostname) $(date '+%F %T')"
TREE_BIN=$J/bin/final/tree_cpu tests/check.sh > $OUT/check.txt 2>&1; echo "check: $? ($(tail -1 $OUT/check.txt))"
bench/tools/cluster/ab.sh $OUT/d10 $J/final-variants.txt $J/final-d10-cases.txt 5 2
bench/tools/cluster/ab.sh $OUT/deep $J/final-variants.txt $J/final-deep-cases.txt 3 1
bench/tools/cluster/ab.sh $OUT/serial $J/final-variants.txt $J/final-serial-cases.txt 1 1
