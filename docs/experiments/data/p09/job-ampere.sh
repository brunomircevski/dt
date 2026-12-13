#!/usr/bin/env bash
# p09 on ampere: check.sh, tree identity (+ peak RSS), A/B timing, --profile.
# Submitted from the worktree root (ab.sh sources gpu80.sh from there).
set -uo pipefail
P=/home/bmircevski/jobs/proposals/p09
W=/home/bmircevski/.t3/worktrees/dt/t3-8d72159e-c2adc3004f1405e0
RUSAGE=/home/bmircevski/jobs/proposals/ref/bench/tools/.tools/rusage
cd "$W"
export TMPDIR="$(mktemp -d "/tmp/dt-$SLURM_JOB_ID.XXXXXX")"
trap 'rm -rf "$TMPDIR"; kill $MON 2>/dev/null' EXIT
echo "job $SLURM_JOB_ID on $(hostname) $(date '+%F %T'), CPUs $(taskset -pc $$ | cut -d: -f2)"
export CUDA_DEVICE_ORDER=PCI_BUS_ID
nvidia-smi --query-gpu=index,name,memory.total,memory.used,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv
# an idle GPU (under 2 GB used, under 10% busy), the largest first
g=$(nvidia-smi --query-gpu=index,memory.total,memory.used,utilization.gpu --format=csv,noheader,nounits |
    awk -F', ' -v need="${MIN_TOTAL_MIB:-0}" '$3 < 2000 && $4 < 10 && $2 >= need {print $2, $1}' | sort -k1,1nr -k2,2n | head -1 | cut -d' ' -f2)
[ -n "$g" ] || { echo "no idle GPU"; exit 1; }
export CUDA_VISIBLE_DEVICES=$g GPU_MIN_MIB=${MIN_TOTAL_MIB:-40000}
echo "using GPU $g"
nvidia-smi --query-gpu=timestamp,index,memory.used,utilization.gpu --format=csv -l 300 > "$P/gpumon-$SLURM_JOB_ID.csv" &
MON=$!
C=$P/cases
steps="${STEPS:-check ident rss small big prof}"
for step in $steps; do
  echo "=== $step $(date '+%T')"
  case $step in
    check)
      TREE_BIN=$P/bin/s4/tree tests/check.sh > "$P/check-s4-gpu.log" 2>&1; echo "check.sh s4 status $?"; tail -2 "$P/check-s4-gpu.log" ;;
    ident)
      REPEAT_WARMUP=0 bench/tools/cluster/ab.sh "$P/ident" "$C/variants-final.txt" "$C/ident.txt" 1 1 ;;
    rss)
      mkdir -p "$P/rss"; echo "label,mode,case,maxrss_kib" > "$P/rss/rss.csv"
      grep -h -- '-d10|' "$C/ab-small.txt" "$C/ab-big.txt" "$C/ident.txt" | while IFS='|' read -r cname cargs cdata; do
        for v in ref s4; do for mode in --gpu-only --hybrid; do
          args="$cargs"; [ "$mode" = --hybrid ] || args="$(sed -E 's/--handoff-rows [0-9]+//' <<< "$cargs")"
          # shellcheck disable=SC2086
          "$RUSAGE" "$P/rss/r.txt" "$P/bin/$v/tree" $args $mode --profile "$P/rss/$v$mode-$cname.json" $cdata > "$P/rss/$v$mode-$cname.txt" 2>&1
          echo "$v,$mode,$cname,$(awk '{print $1}' "$P/rss/r.txt")" >> "$P/rss/rss.csv"
        done; done
      done; cat "$P/rss/rss.csv" ;;
    identfull)
      REPEAT_WARMUP=0 bench/tools/cluster/ab.sh "$P/ident-full" "$C/variants-final.txt" "$C/ident-full.txt" 1 1 ;;
    small) bench/tools/cluster/ab.sh "$P/ab-small" "$C/variants-small.txt" "$C/ab-small.txt" 5 3 ;;
    big) bench/tools/cluster/ab.sh "$P/ab-big" "$C/variants-final.txt" "$C/ab-big.txt" 3 1 ;;
    prof)
      PROFILE=1 REPEAT_WARMUP=2 bench/tools/cluster/ab.sh "$P/prof-small" "$C/variants-small.txt" "$C/ab-small.txt" 2 1
      PROFILE=1 REPEAT_WARMUP=2 bench/tools/cluster/ab.sh "$P/prof-big" "$C/variants-final.txt" "$C/ab-big.txt" 1 1 ;;
  esac
done
echo "done $(date '+%F %T')"
