#!/bin/bash
# p01 gate: compile bench/tools/p01-gate/gate.cpp with the Makefile's flags, run the shapes.
set -uo pipefail
WT=/home/bmircevski/.t3/worktrees/dt/t3-6effb01a-a31026d7b99b17f1
OUT=/home/bmircevski/jobs/proposals/p01
echo "job $SLURM_JOB_ID on $(hostname) $(date '+%F %T')"
cd "$WT"
BIN=$OUT/bin/gate-$SLURM_JOB_ID
mkdir -p $OUT/bin
SRC="$(ls src/*/*.cpp | grep -v -e app/main.cpp) bench/tools/p01-gate/gate.cpp"
g++ -std=c++20 -O3 -falign-functions=64 -falign-loops=32 -pthread -Wall -Wextra -Isrc $SRC -o $BIN 2>&1 | grep -E "error|warning: unused" | head -30
[ -x $BIN ] || { echo "build failed"; exit 1; }
D=/home/bmircevski/datasets
run() { echo "=== $1 $(date '+%T')"; $BIN "$2" "$3" 48 "$4" 10 2>&1; }
for case in ${CASES:-higgs chess_100m chess_1b ecbdl_15m}; do
  case $case in
    higgs) run higgs $D/higgs/train.f32 0 7 ;;
    chess_100m) run chess_100m $D/chess/chess_2b.f32 100000000 5 ;;
    chess_1b) run chess_1b $D/chess/chess_1b.f32 0 3 ;;
    ecbdl_15m) run ecbdl_15m $D/ecbdl/train.f32 15000000 3 ;;
  esac
done
echo "done $(date '+%F %T')"
