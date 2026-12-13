#!/usr/bin/env bash
# p17 threshold sweep on one node: check.sh, serial sweep, 48-thread sweep.
#   sbatch -J p17-sweep-<node> -p <part> --exclusive -t 8:00:00 -o $J/sweep-<node>-%j.log $J/sweep.sh <node-label>
set -uo pipefail
J=/home/bmircevski/jobs/proposals/p17
cd /home/bmircevski/.t3/worktrees/dt/t3-6b36cacb-a08e8975122838b5
export SLURM_SUBMIT_DIR=$PWD REPEAT_WARMUP=1
N="$1"
echo "node $(hostname) $(date '+%F %T')"; lscpu | grep -E 'Model name|^CPU\(s\)|L3|NUMA node\(s\)'; free -g | head -2
for t in 0 16 100000; do
  echo "== check.sh tree_cpu DT_NT_MIB=DT_NT_PAR_MIB=$t"
  DT_NT_MIB=$t DT_NT_PAR_MIB=$t TREE_BIN=$J/bin/new/tree_cpu tests/check.sh 2>&1 | tail -2; echo "check status ${PIPESTATUS[0]}"
done
bench/tools/cluster/ab.sh $J/sweep-$N-serial $J/cases/var-serial-sweep.txt $J/cases/serial-sweep.txt 3 2
bench/tools/cluster/ab.sh $J/sweep-$N-par $J/cases/var-par-sweep.txt $J/cases/par-sweep.txt 3 3
echo "all done $(date '+%F %T')"
