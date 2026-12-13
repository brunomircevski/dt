#!/usr/bin/env bash
# p16: build ./tree (all switches off) as build.sh does, then one ./tree per
# variant (gpu_grower.cu with -D switches), copied to p16/bin/<label>/tree.
# Submit from the worktree root. Args: label=FLAGS ... e.g. wide="-DP16_WIDE=1"
#SBATCH -p hopper
#SBATCH -c 16
#SBATCH -t 01:00:00
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
P16=/home/bmircevski/jobs/proposals/p16
bash bench/tools/cluster/build.sh
export TMPDIR="$(mktemp -d "/tmp/p16-$SLURM_JOB_ID.XXXXXX")"
trap 'rm -rf "$TMPDIR"' EXIT
CUDA_ARCH="-gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_90,code=sm_90"
OBJECTS=$(ls build/*/*.o | grep -v 'gpu_grower')
mkdir -p "$P16/bin/base"; cp tree tree_cpu "$P16/bin/base/"
cp "build/COMMIT" "$P16/bin/base/" 2>/dev/null || true
pids=()
for spec in "$@"; do
  label=${spec%%=*}; flags=${spec#*=}
  (
    mkdir -p "build/p16/$label" "$P16/bin/$label"
    /usr/local/cuda/bin/nvcc -std=c++20 -O3 $CUDA_ARCH -Isrc -Xcompiler -Wall $flags \
      -c src/build/gpu_grower.cu -o "build/p16/$label/gpu_grower.o"
    g++ -std=c++20 -O3 -falign-functions=64 -falign-loops=32 -pthread -Wall -Wextra -Isrc \
      $OBJECTS "build/p16/$label/gpu_grower.o" -L/usr/local/cuda/lib64 -lcudart -o "$P16/bin/$label/tree"
    echo "$flags" > "$P16/bin/$label/FLAGS"
    cp build/COMMIT "$P16/bin/$label/" 2>/dev/null || true
    echo "built $label ($flags) $(date '+%T')"
  ) &
  pids+=($!)
done
rc=0
for p in "${pids[@]}"; do wait "$p" || rc=1; done
echo "variants done rc=$rc $(date '+%F %T')"
exit $rc
