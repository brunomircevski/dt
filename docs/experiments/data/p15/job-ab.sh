#!/usr/bin/env bash
# p15 A/B: ab.sh <tag> <variants> <cases> <rounds> <repeat>
set -uo pipefail
P=/home/bmircevski/jobs/proposals/p15
W=/home/bmircevski/.t3/worktrees/dt/t3-bb73ffe6-ad452e8e5fc1e798
cd "$W"; export SLURM_SUBMIT_DIR="$W"
node=$(hostname -s)
echo "job $SLURM_JOB_ID on $node $(date '+%F %T') $(grep -m1 'model name' /proc/cpuinfo)"
bench/tools/cluster/ab.sh "$P/ab/$node-$1" "$P/$2" "$P/$3" "$4" "$5"
