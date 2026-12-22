#!/usr/bin/env bash
# SLURM job on hopper (the CPU nodes have no CUDA toolkit): build ./tree (CPU +
# CUDA for RTX 2080 Ti, A100 and H100), ./tree_cpu and the rusage launcher. Submit it from
# the repository root (never build on the login node):
#
#   sbatch bench/tools/cluster/build.sh
#
#SBATCH -J dt-build
#SBATCH -p hopper
#SBATCH -c 16
#SBATCH -t 00:20:00
#SBATCH -o bench/tools/cluster/build.log

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# nvcc's temp files in a folder of the job, removed at the end (cleanup.sh)
export TMPDIR="$(mktemp -d "/tmp/dt-$SLURM_JOB_ID.XXXXXX")"
trap 'bench/tools/cluster/cleanup.sh "$TMPDIR"' EXIT
trap 'exit 143' TERM INT
# hopper has no git: the commit comes from the login node, if given
#   sbatch --export=ALL,TREE_GIT_DESCRIBE="$(git describe --always --dirty)" bench/tools/cluster/build.sh
echo "job $SLURM_JOB_ID on $(hostname), $SLURM_CPUS_PER_TASK CPUs, $(date '+%F %T'), commit ${TREE_GIT_DESCRIBE:-unknown}"
CUDA_ARCH="-gencode arch=compute_75,code=sm_75 -gencode arch=compute_80,code=sm_80 -gencode arch=compute_90,code=sm_90"
# make does not see a changed CUDA_ARCH: rebuild the CUDA object when it changes.
if [ "$(cat build/cuda_arch 2>/dev/null)" != "$CUDA_ARCH" ]; then
  rm -f build/build/gpu_grower.o build/build/mgpu_grower.o tree
  mkdir -p build && echo "$CUDA_ARCH" > build/cuda_arch
fi
make -j "$SLURM_CPUS_PER_TASK" tree tree_cpu NVCC=/usr/local/cuda/bin/nvcc \
  CUDA_LIB=/usr/local/cuda/lib64 CUDA_ARCH="$CUDA_ARCH"
mkdir -p bench/tools/.tools
[ -x bench/tools/.tools/rusage ] ||
  cc -O2 -static -Wall -o bench/tools/.tools/rusage bench/tools/adapters/rusage.c 2>/dev/null ||
  cc -O2 -Wall -o bench/tools/.tools/rusage bench/tools/adapters/rusage.c
# ./tree's upload as a library, for the GPU libraries' runs (cluster-gpu-vs-others' gpubench.py)
g++ -O2 -Wall -shared -fPIC bench/tools/adapters/uploader.cpp -Isrc -I/usr/local/cuda/include \
  -L/usr/local/cuda/lib64 -lcudart -o bench/tools/.tools/libuploader.so
/usr/local/cuda/bin/cuobjdump --list-elf tree | sed 's/^/kernels: /'
# the commit these binaries are built from (run.py records it in machine.json;
# final.sh refuses to submit when src/ or the Makefile changed since)
[ -z "${TREE_GIT_DESCRIBE:-}" ] || echo "$TREE_GIT_DESCRIBE" > build/COMMIT
echo "done $(date '+%F %T')"
