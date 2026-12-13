#!/usr/bin/env bash
# p17 final A/B on one node (ref vs new; nt0 = sweep build with old stores).
#   sbatch -J p17-ab-<node> -p <part> --exclusive -t 8:00:00 -o $J/ab-<node>-%j.log $J/ab.sh <node-label>
set -uo pipefail
J=/home/bmircevski/jobs/proposals/p17; C=$J/cases
cd /home/bmircevski/.t3/worktrees/dt/t3-6b36cacb-a08e8975122838b5
export SLURM_SUBMIT_DIR=$PWD REPEAT_WARMUP=1
N="$1"; A=bench/tools/cluster/ab.sh
echo "node $(hostname) $(date '+%F %T') new=$(cat $J/bin/new/COMMIT)"; lscpu | grep -E 'Model name|^CPU\(s\)'
echo "== check.sh new tree_cpu"; TREE_BIN=$J/bin/new/tree_cpu tests/check.sh 2>&1 | tail -1; echo "check status ${PIPESTATUS[0]}"
$A $J/ab-$N-par-small $C/var-par.txt $C/small.txt 5 3
$A $J/ab-$N-par-big $C/var-par.txt $C/big.txt 3 2
$A $J/ab-$N-par-ident $C/var-par.txt $C/ident-par.txt 1 1
$A $J/ab-$N-ser-small $C/var-serial3.txt $C/small.txt 5 2
$A $J/ab-$N-ser-big $C/var-serial.txt $C/big.txt 3 1
$A $J/ab-$N-ser-ident $C/var-serial.txt $C/ident-serial.txt 1 1
echo "all done $(date '+%F %T')"
