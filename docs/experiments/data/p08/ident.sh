#!/usr/bin/env bash
# Tree identity (and single-run time, peak RSS, GPU memory) of variants on one
# GPU node. ident.sh <out-dir> <variants-file> <cases-file> [timeout-s]
# variants: label|binary|backend args|env (e.g. DT_P08=ks)   cases: name|args|data
set -uo pipefail
OUT="$1" VARIANTS="$2" CASES="$3" TMO="${4:-1200}"
mkdir -p "$OUT/out"
mapfile -t variants < <(grep -v '^\s*#' "$VARIANTS" | grep -v '^\s*$')
mapfile -t cases < <(grep -v '^\s*#' "$CASES" | grep -v '^\s*$')
echo "job ${SLURM_JOB_ID:-} on $(hostname) $(date '+%F %T')"
. /home/bmircevski/jobs/proposals/p08/pickgpu.sh
[ -f "$OUT/runs.csv" ] || echo "label,case,backend,train_ms,peak_kib,pid,sha256,status" > "$OUT/runs.csv"
nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-compute-apps=pid,used_memory --format=csv,noheader,nounits -lms 20 >> "$OUT/smi-apps.log" 2>&1 &
smi=$!
trap 'kill $smi 2>/dev/null' EXIT
for c in "${cases[@]}"; do
  IFS='|' read -r cname cargs cdata <<< "$c"
  for backend in --gpu-only --hybrid; do
    for v in "${variants[@]}"; do
      IFS='|' read -r label bin vargs venv <<< "$v"
      args="$cargs"
      [ "$backend" = --hybrid ] || args="$(sed -E 's/--handoff-rows [0-9]+//' <<< "$cargs")"
      b=${backend#--}
      log="$OUT/out/$label-$cname-$b.txt"; dump="$OUT/out/$label-$cname-$b.tree"
      # shellcheck disable=SC2086
      env $venv timeout "$TMO" "$bin" $backend $args $vargs --dump "$dump" "$cdata" > "$log" 2>&1 &
      pid=$!; wait $pid; status=$?
      sha=$(sha256sum "$dump" 2>/dev/null | cut -c1-16); rm -f "$dump"
      t=$(grep -o 'train total *[0-9.]*' "$log" | awk '{print $3}')
      peak=$(grep -o 'peak after training [0-9]*' "$log" | awk '{print $4}')
      echo "$label,$cname,$b,$t,$peak,$pid,$sha,$status" >> "$OUT/runs.csv"
      echo "$(date '+%T') $label $cname $b: train $t ms, peak $peak KiB, sha $sha, status $status"
    done
  done
done
echo "done $(date '+%F %T')"
