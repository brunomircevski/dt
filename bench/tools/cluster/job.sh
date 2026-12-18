#!/usr/bin/env bash
# One benchmark on one whole node of mordor3, as a SLURM job; submit.sh submits
# it with the partition, --exclusive and the log file:
#
#   job.sh <results directory> <run name> <dataset> <impls> <runs per case> [protocols] [threads] [timeout]
#
# e.g. job.sh cluster-higgs cuda-hopper-higgs higgs tree,tree_cuda 3
#   -> bench/cluster-higgs/cuda-hopper-higgs/
# threads: run.py's --threads (default all); "scaling" = 1, 2, 4, then every
# 4 up to the node's CPU count (scaling.sh). timeout: seconds per ./tree process
# (default 3600). RUN_EXTRA (environment): more run.py arguments, e.g.
# --profile (profile.sh). HANDOFF (environment): run.py's --handoff-rows (a
# number or "default"). ACCURACY (environment, submit.sh -e): run.py's
# --test-accuracy instead of the default --train-accuracy-only. NUMA_NODE (environment, submit.sh -n): the GPU
# is the first one attached to that NUMA node instead of GPU 0. CUDA runs
# always get one (below) and use every CPU of the node, that node's first,
# with the memory placed where it is first touched; CPU runs only when it is
# given, and then the threads and the memory (numactl --membind) stay on it.
# SOCKET (environment, submit.sh's socket-* runs): every CPU of that socket
# ("auto": the one with the most free memory) and the memory of its NUMA nodes
# only, for the parallel backend on one CPU of a two-socket node.

set -euo pipefail
ACCURACY="${ACCURACY:---train-accuracy-only}"
DIR="$1" NAME="$2" DATASET="$3" IMPLS="$4" RUNS="$5" PROTOCOLS="${6:-cart_alpha_nodepth,c45}" THREADS="${7:-all}" TIMEOUT="${8:-3600}"
cd "$SLURM_SUBMIT_DIR"  # repository root
PY=bench/tools/.venv/bin/python
OUT="bench/$DIR/$NAME"
step() { echo; echo "=== $(date +%H:%M:%S)  $*"; }
# Every temp file in one folder of the job, removed at the end with the
# datasets' page cache, also when the job fails or SLURM ends it (cleanup.sh).
export TMPDIR="$(mktemp -d "/tmp/dt-$SLURM_JOB_ID.XXXXXX")"
trap 'bench/tools/cluster/cleanup.sh "$TMPDIR" bench/tools/data' EXIT
trap 'exit 143' TERM INT
echo "log: $OUT/run.log, job $SLURM_JOB_ID on $(hostname), started $(date '+%F %T')"

# SLURM on mordor3 hands out cores, not GPUs (no GRES): the job owns the node
# through --exclusive, and ./tree uses GPU 0 in nvidia-smi's (PCI) order (with
# NUMA_NODE the first on that node), the GPU whose memory run.py samples.
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0
# CUDA runs use both sockets: their GPU is a GPU with the most memory, on the
# NUMA node with the most free memory of those (ampere: an A100 80 GB on node 0;
# hopper: node 1, node 0's memory was taken in 2026-10), its
# CPUs come first and the rest follow (on ampere, CUDA hybrid at no depth limit
# was up to 1.5x faster on both sockets than on the GPU's; 2026-11-06).
# Each GPU node's fixed GPU (the paper's placement; free memory alone is a tie
# on hopper and picked GPU 0 or 2 by chance): hopper GPU 2 on NUMA node 1,
# ampere GPU 0 (an A100 80 GB) on node 0. Another GPU stops the job unless
# GPU_ANY=1 (tuning only).
case "$(hostname -s)" in
  hopper) GPU_EXPECTED=2 GPU_NUMA=1 ;;
  ampere) GPU_EXPECTED=0 GPU_NUMA=0 ;;
  *) GPU_EXPECTED= GPU_NUMA= ;;
esac
CUDA=; [[ "$IMPLS" == *tree_cuda* || "$IMPLS" == *tree_gpu_only* || "$IMPLS" == *cuml* || "$IMPLS" == *xgboost* ]] && CUDA=1
[ -z "${NUMA_NODE:-}" ] && [ -n "$CUDA" ] && [ -n "$GPU_NUMA" ] && NUMA_NODE=$GPU_NUMA
if [ -z "${NUMA_NODE:-}" ] && [ -n "$CUDA" ]; then
  # The node of a GPU with the most memory (ampere: GPUs 0-1 are A100 80 GB
  # on node 0, GPUs 2-3 A100 40 GB on node 1; free memory alone picked node 1
  # on 2026-11-17), then of those the node with the most free memory.
  NUMA_NODE="$(nvidia-smi --query-gpu=memory.total,pci.bus_id --format=csv,noheader,nounits | tr A-Z a-z |
    while IFS=', ' read -r total bus; do
      node="$(cat "/sys/bus/pci/devices/${bus: -12}/numa_node")"
      echo "$total $(numactl -H | awk -v n="$node" '$1 == "node" && $2 == n && $3 == "free:" { print $4 }') $node"
    done | sort -k1,1nr -k2,2nr | head -1 | cut -d' ' -f3)"
  [ -n "$NUMA_NODE" ] || { echo "no NUMA node with a GPU found" >&2; exit 1; }
fi
if [ -n "${NUMA_NODE:-}" ] &&
   [ "$(lscpu -p=NODE,SOCKET | grep -v '^#' | awk -F, -v n="$NUMA_NODE" '$1 == n { print $2 }' | sort -u | wc -l)" != 1 ]; then
  echo "NUMA node $NUMA_NODE spans more than one socket" >&2; exit 1
fi
if [ -n "${SOCKET:-}" ]; then
  [ -z "${NUMA_NODE:-}" ] || { echo "SOCKET and NUMA_NODE together" >&2; exit 1; }
  free_mb() { numactl -H | awk -v n="$1" '$1 == "node" && $2 == n && $3 == "free:" { print $4 }'; }
  socket_nodes() { lscpu -p=NODE,SOCKET | grep -v '^#' | awk -F, -v s="$1" '$2 == s { print $1 }' | sort -un; }
  if [ "$SOCKET" = auto ]; then
    SOCKET="$(for s in $(lscpu -p=SOCKET | grep -v '^#' | sort -un); do
      echo "$(for n in $(socket_nodes "$s"); do free_mb "$n"; done | awk '{ t += $1 } END { print t }') $s"
    done | sort -rn | head -1 | cut -d' ' -f2)"
  fi
  SOCKET_NODES="$(socket_nodes "$SOCKET" | paste -sd,)"
  [ -n "$SOCKET_NODES" ] || { echo "no socket $SOCKET" >&2; exit 1; }
fi
MEMBIND=()
[ -z "${SOCKET:-}" ] || MEMBIND=(--membind "$SOCKET_NODES")
if [ -n "${NUMA_NODE:-}" ]; then
  if [ -n "$CUDA" ]; then
    # GPU_PREFERRED=1: numactl --preferred on the GPU's node (no page migration,
    # but on hopper the upload stays bimodal, 0.75-1.11 s, job 413), else first-touch
    [ -z "${GPU_PREFERRED:-}" ] || MEMBIND=(--preferred "$NUMA_NODE")
  else
    MEMBIND=(--membind "$NUMA_NODE")
  fi
  # nvidia-smi's bus id (00000000:2A:00.0) ends in the sysfs one (0000:2a:00.0).
  gpu="$(nvidia-smi --query-gpu=index,memory.total,pci.bus_id --format=csv,noheader,nounits | tr A-Z a-z |
    while IFS=', ' read -r index total bus; do  # the node's GPU with the most memory, the first on a tie
      [ "$(cat "/sys/bus/pci/devices/${bus: -12}/numa_node")" = "$NUMA_NODE" ] && echo "$total $index"
    done | sort -s -k1,1nr | head -1 | cut -d' ' -f2 || true)"
  [ -n "$gpu" ] || { echo "no GPU on NUMA node $NUMA_NODE" >&2; exit 1; }
  CUDA_VISIBLE_DEVICES="$gpu"
fi
if [ -n "$CUDA" ]; then
  # Every GPU run is on an 80 GB card (ampere also has two A100 40 GB, GPUs
  # 2-3): a smaller GPU stops the job (GPU_MIN_MIB, default 80000).
  gpu_mib="$(nvidia-smi --id="$CUDA_VISIBLE_DEVICES" --query-gpu=memory.total --format=csv,noheader,nounits)"
  [ "${gpu_mib:-0}" -ge "${GPU_MIN_MIB:-80000}" ] ||
    { echo "GPU $CUDA_VISIBLE_DEVICES has ${gpu_mib:-?} MiB, under ${GPU_MIN_MIB:-80000}: not an 80 GB card" >&2; exit 1; }
  [ -z "$GPU_EXPECTED" ] || [ "$CUDA_VISIBLE_DEVICES" = "$GPU_EXPECTED" ] || [ -n "${GPU_ANY:-}" ] ||
    { echo "GPU $CUDA_VISIBLE_DEVICES on $(hostname -s), not its fixed GPU $GPU_EXPECTED (GPU_ANY=1 allows it)" >&2; exit 1; }
fi
export NVCC=/usr/local/cuda/bin/nvcc LD_LIBRARY_PATH=/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
export PYTHONUNBUFFERED=1
# R (rpart) and the JDK (Weka J48) of the micromamba env dtbench (mordor3)
DTBENCH="${DTBENCH:-$HOME/micromamba/envs/dtbench}"
[ ! -d "$DTBENCH/bin" ] || export PATH="$DTBENCH/bin:$PATH"
# Every CPU of the node, socket by socket and NUMA node by node, so t threads
# take the first t CPUs of one node, then of one socket. epyc numbers its CPUs
# that way already (0-23 socket 0); dell numbers them round-robin over its four
# nodes (0 node 0, 1 node 2, 2 node 1, 3 node 3), where "the first t CPUs"
# spread 2-12 threads over both sockets and NUMA balancing then migrated
# 0.1-0.8 M pages a run (2026-11-20, bench/cluster-cpu-scaling, dell-clock-2026-11-20).
CPUS="$(lscpu -p=CPU,SOCKET,NODE | grep -v '^#' | sort -t, -k2,2n -k3,3n -k1,1n | cut -d, -f1 | paste -sd,)"
[ -z "${NUMA_NODE:-}" ] || CPUS="$(cat "/sys/devices/system/node/node$NUMA_NODE/cpulist")"
if [ -n "$CUDA" ]; then  # the GPU's node first, then every other node's CPUs
  CPUS="$CPUS$(for n in /sys/devices/system/node/node[0-9]*; do
    [ "${n##*node}" = "$NUMA_NODE" ] || printf ,%s "$(cat "$n/cpulist")"
  done)"
fi
[ -z "${SOCKET:-}" ] ||
  CPUS="$(lscpu -p=CPU,SOCKET | grep -v '^#' | awk -F, -v s="$SOCKET" '$2 == s { print $1 }' | paste -sd,)"
[ "$THREADS" != scaling ] || THREADS="1,2,4,$(seq -s, 8 4 "$(nproc)")"

step "1/3 machine check"
echo "CPUs allocated: $(nproc) ($CPUS), SLURM_JOB_CPUS_PER_NODE=$SLURM_JOB_CPUS_PER_NODE"
governors="$(cat /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor 2>/dev/null | sort -u | tr '\n' ' ')"
echo "CPU governor: ${governors:-unknown}"
echo "load average: $(cut -d' ' -f1-3 /proc/loadavg)"
echo "free memory per NUMA node: $(numactl -H | awk '/ free:/ { printf "%snode %s %d GiB", (n++ ? ", " : ""), $2, $4 / 1024 }')"
echo "/dev/shm: $(df -Ph /dev/shm | awk 'NR == 2 { print $2 " total, " $3 " used, " $4 " free" }')"
if [ -n "$CUDA" ]; then echo "GPU $CUDA_VISIBLE_DEVICES on NUMA node $NUMA_NODE; CPUs $CPUS (both sockets), memory ${GPU_PREFERRED:+preferred on node $NUMA_NODE}${GPU_PREFERRED:-first-touch}"
elif [ -n "${NUMA_NODE:-}" ]; then echo "NUMA node $NUMA_NODE: CPUs $CPUS, memory bound to it"; fi
[ -z "${SOCKET:-}" ] || echo "socket $SOCKET: CPUs $CPUS, memory bound to its NUMA nodes $SOCKET_NODES"
echo "CPU order (the threads take them from the first): CPU, NUMA node, socket, core"
lscpu -e=CPU,NODE,SOCKET,CORE | awk 'NR > 1 { printf "%s%s:%s/%s/%s", (NR > 2 ? " " : ""), $1, $2, $3, $4 } END { print "" }'
if [ -n "$CUDA" ]; then
  nvidia-smi --query-gpu=index,name,memory.used,memory.total,utilization.gpu,power.limit,pstate \
    --format=csv,noheader | sed 's/^/GPU /'
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader |
    sed 's/^/GPU process: /'
fi
echo "code: $TREE_GIT_DESCRIBE (from submit.sh: hopper has no git)"
echo "runs per case: $RUNS"

# The page cache: the datasets leave it before every process (--drop-cache).
# Active datasets stage into /dev/shm by default (SHM=0 passes --no-shm).
# --spin: every CPU busy for SPIN s (default 10) right before rep 0;
# --per-run-spin: target CPUs busy for PER_RUN_SPIN s (default 2) right before
# every measured process so powersave/schedutil clocks are up when the timer starts
# (one value for every benchmark; 0.25 s was tried on dell4 on 2026-12-17:
# bench/cluster-cpu-scaling/dell-warmup-0.25s-2026-12-17/).
CACHE=(--drop-cache)
SHM_ARGS=(--shm)
[ "${SHM:-1}" != 0 ] || SHM_ARGS=(--no-shm)
step "2/3 benchmark: $DATASET, $PROTOCOLS, $IMPLS, threads $THREADS (of $(nproc)), $RUNS run(s) per case"
"$PY" bench/tools/run.py "$DATASET" --protocols "$PROTOCOLS" --impls "$IMPLS" --threads "$THREADS" \
  --cpus "$CPUS" ${MEMBIND[@]+"${MEMBIND[@]}"} "${CACHE[@]}" "${SHM_ARGS[@]}" --reps "$RUNS" --timeout "$TIMEOUT" --run-id "$DIR/$NAME" "$ACCURACY" \
  --spin "${SPIN:-10}" --per-run-spin "${PER_RUN_SPIN:-2}" --long-runs "${LONG_RUNS:-0}" --long-seconds "${LONG_SECONDS:-3600}" ${HANDOFF:+--handoff-rows "$HANDOFF"} ${RUN_EXTRA:-}

step "3/3 tables and CSV files"
"$PY" bench/tools/report.py "$OUT" --md "$OUT/report.md" --csv "$OUT/summary.csv" --runs-csv "$OUT/runs.csv"
echo "done $(date '+%F %T')"
