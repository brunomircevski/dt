#!/usr/bin/env bash
# p15 tree identity: ref vs new, --dump SHA-256, train time and peak RSS.
#   ident.sh <out-dir> <cases-file>
# cases file: name|args|input   (input args include --rows for prefix sets)
set -uo pipefail
OUT="$1"; CASES="$2"; NEWLABEL="${3:-v1}"
P=/home/bmircevski/jobs/proposals/p15
RUSAGE=/home/bmircevski/jobs/proposals/ref/bench/tools/.tools/rusage
mkdir -p "$OUT/out"
[ -f "$OUT/ident.csv" ] || echo "label,case,train_s,maxrss_kib,sha256,status" > "$OUT/ident.csv"
echo "job ${SLURM_JOB_ID:-} on $(hostname) $(date '+%F %T')"
mapfile -t cases < <(grep -v '^\s*#' "$CASES" | grep -v '^\s*$')
for c in "${cases[@]}"; do
  IFS='|' read -r cname cargs cin <<< "$c"
  for label in ref $NEWLABEL; do
    bin="$P/bin/$label/${TREE_NAME:-tree_cpu}"
    log="$OUT/out/$label-$cname.txt"; dump="$OUT/out/$label-$cname.tree"; ru="$OUT/out/$label-$cname.rusage"
    # shellcheck disable=SC2086
    timeout 3600 "$RUSAGE" "$ru" "$bin" $cargs --no-accuracy --dump "$dump" $cin > "$log" 2>&1
    status=$?
    sha=$(sha256sum "$dump" 2>/dev/null | cut -c1-16)
    t=$(awk '/train total/ {print ($4 == "ms" ? $3 / 1000 : $3)}' "$log")
    echo "$label,$cname,${t:-},$(awk '{print $1}' "$ru" 2>/dev/null),$sha,$status" >> "$OUT/ident.csv"
    echo "$(date '+%T') $label $cname status $status sha $sha train ${t:-?}"
  done
  # keep only the dumps that differ
  if cmp -s "$OUT/out/ref-$cname.tree" "$OUT/out/$NEWLABEL-$cname.tree"; then
    rm -f "$OUT/out/ref-$cname.tree" "$OUT/out/$NEWLABEL-$cname.tree"
  else
    echo "DIFFERENT: $cname"
  fi
done
echo "done $(date '+%F %T')"
