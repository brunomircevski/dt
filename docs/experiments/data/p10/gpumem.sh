#!/bin/bash
# ab.sh prefix: runs the command under GNU time (peak RSS) while nvidia-smi samples
# the used memory of the job's GPU every 10 ms; prints both to stderr (into ab.sh's log).
gpu=${CUDA_VISIBLE_DEVICES%%,*}
idle=$(nvidia-smi --id="$gpu" --query-gpu=memory.used --format=csv,noheader,nounits)
apps0=$(nvidia-smi --id="$gpu" --query-compute-apps=pid --format=csv,noheader | wc -l)
f=$(mktemp -p /home/bmircevski/jobs/proposals/p10/runs gpumem.XXXXXX)
nvidia-smi --id="$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits -lms 10 > "$f" &
sp=$!
if [ -x /usr/bin/time ]; then
  /usr/bin/time -f 'peak_rss_kb %M' "$@"; st=$?
else
  u=$f.rusage; /home/bmircevski/jobs/proposals/ref/bench/tools/.tools/rusage "$u" "$@"; st=$?
  echo "peak_rss_kb $(cut -d' ' -f1 "$u" 2>/dev/null)" >&2; rm -f "$u"
fi
kill "$sp"; wait "$sp" 2>/dev/null
peak=$(cut -d, -f1 "$f" | sort -n | tail -1)
echo "gpu $gpu idle_mib $idle peak_mib $peak other_apps_before $apps0" >&2
rm -f "$f"
exit $st
