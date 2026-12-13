#!/usr/bin/env bash
# p11 identity / check runner: ident.sh <out-dir> <list>   list lines: name|binary|args
# Writes <out-dir>/results.csv: name,status,sha256,train_ms,prune_ms,maxrss_kib,check
set -uo pipefail
OUT="$1" LIST="$2"
mkdir -p "$OUT/logs" "$OUT/dumps"
[ -f "$OUT/results.csv" ] || echo "name,status,sha256,train_ms,prune_ms,maxrss_kib,check" > "$OUT/results.csv"
echo "job ${SLURM_JOB_ID:-} on $(hostname) $(date '+%F %T')"
[ -z "${GPU:-}" ] || . /home/bmircevski/.t3/worktrees/dt/t3-ed75aab4-95c7e5d5700146e1/bench/tools/cluster/gpu80.sh
while IFS='|' read -r name bin args; do
  [[ -z "$name" || "$name" == \#* ]] && continue
  grep -q "^$name," "$OUT/results.csv" && continue   # resume
  log="$OUT/logs/$name.txt" dump="$OUT/dumps/$name.tree"
  # shellcheck disable=SC2086
  timeout 5400 /usr/bin/time -f "MAXRSS_KIB %M" "$bin" $args --dump "$dump" > "$log" 2>&1
  status=$?
  sha=$(sha256sum "$dump" 2>/dev/null | cut -c1-16); rm -f "$dump"
  train=$(grep -o 'train total *[0-9.]* ms' "$log" | grep -o '[0-9.]*' | head -1)
  prune=$(grep -o '^ *prune *[0-9.]* ms' "$log" | grep -o '[0-9.]*' | head -1)
  rss=$(grep -o 'MAXRSS_KIB [0-9]*' "$log" | awk '{print $2}' | tail -1)
  check=$(grep 'P11CHECK settles' "$log" | sed 's/P11CHECK //; s/,/;/g' | tr '\n' ' ')
  nmis=$(grep -c 'P11CHECK mismatch' "$log")
  [ "$nmis" = 0 ] || check="$check MISMATCH_LINES=$nmis"
  echo "$name,$status,$sha,$train,$prune,$rss,$check" >> "$OUT/results.csv"
  echo "$(date '+%T') $name status $status sha $sha train $train prune $prune rss $rss $check"
done < "$LIST"
echo "done $(date '+%F %T')"
