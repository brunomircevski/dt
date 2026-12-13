#!/usr/bin/env bash
# p07 A/B: ref vs new, --parallel 48 threads; plain rounds, then profiled rounds.
set -uo pipefail
P=/home/bmircevski/jobs/proposals/p07
W=/home/bmircevski/.t3/worktrees/dt/t3-cf3c14ec-662285c364fbec5a
cd "$W"   # ab.sh sources bench/tools/cluster/gpu80.sh relative to SLURM_SUBMIT_DIR
export SLURM_SUBMIT_DIR="$W"
node=$(hostname -s)
echo "job $SLURM_JOB_ID on $node $(date '+%F %T'); ref $(cat $P/bin/ref/COMMIT) new $(cat $P/bin/new/COMMIT)"
free -g | head -2
bench/tools/cluster/ab.sh "$P/ab/$node-plain" "$P/ab-variants.txt" "$P/ab-cases.txt" 5 3
PROFILE=1 bench/tools/cluster/ab.sh "$P/ab/$node-profile" "$P/ab-variants.txt" "$P/ab-cases.txt" 2 1
