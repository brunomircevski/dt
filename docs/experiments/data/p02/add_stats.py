"""Add temporary skip-rate counters to a source tree (argv[1]); for p02 only."""
import sys
root = sys.argv[1]
def patch(path, pairs):
    p = f"{root}/{path}"
    s = open(p).read()
    for old, new in pairs:
        assert s.count(old) == 1, (path, old)
        s = s.replace(old, new)
    open(p, "w").write(s)

patch("src/build/cpu_sweep.h", [
("#include <algorithm>\n", "#include <algorithm>\n#include <atomic>\n#include <cstdio>\n"),
("namespace dt {\n", """namespace dt {
// p02 stats: [0] bounded blocks (bound evaluated), [1] skipped by the bound,
// [2] cuts skipped by the bound (block + further), [3] cuts reaching the bound loop
inline std::atomic<unsigned long long> gBoundStats[4];
struct BoundStatsPrinter {
  ~BoundStatsPrinter() {
    std::fprintf(stderr, "P02STATS cpu blocks %llu skipped %llu skippedCuts %llu cuts %llu\\n",
                 gBoundStats[0].load(), gBoundStats[1].load(), gBoundStats[2].load(),
                 gBoundStats[3].load());
  }
};
inline BoundStatsPrinter gBoundStatsPrinter;
"""),
("""    while (cut <= lastCut) {
      const std::uint32_t blockEnd = std::min(cut + blockCuts, lastCut + 1); // cuts [cut, blockEnd)""",
"""    unsigned long long statBlocks = 0, statSkipped = 0, statSkippedCuts = 0;
    const std::uint32_t statFirst = cut;
    while (cut <= lastCut) {
      const std::uint32_t blockEnd = std::min(cut + blockCuts, lastCut + 1); // cuts [cut, blockEnd)"""),
("""        if (upper <= bestGain + kTieEps) {
""", """        ++statBlocks;
        if (upper <= bestGain + kTieEps) {
          ++statSkipped;
"""),
("""          cut = skipEnd;
          continue;""", """          statSkippedCuts += skipEnd - cut;
          cut = skipEnd;
          continue;"""),
("""    cut_ = cut;
    ones_ = ones;
    tries_ = tries;""", """    if (bounded) {
      gBoundStats[0].fetch_add(statBlocks, std::memory_order_relaxed);
      gBoundStats[1].fetch_add(statSkipped, std::memory_order_relaxed);
      gBoundStats[2].fetch_add(statSkippedCuts, std::memory_order_relaxed);
      gBoundStats[3].fetch_add(cut - statFirst, std::memory_order_relaxed);
    }
    cut_ = cut;
    ones_ = ones;
    tries_ = tries;"""),
])
patch("src/build/gpu_kernels.cuh", [
("namespace dt {\n", "namespace dt {\n// p02 stats: [0] tiles a bound could skip, [1] skipped by it\n__device__ unsigned long long gTileStats[2];\n"),
("""  if (constant[segmentIndex] || (!single && tileTries[tile] == 0) ||
      tileRuledOut(tileUpper, segmentLower, tile, segmentIndex)) {""",
"""  if (threadIdx.x == 0 && tileUpper && !constant[segmentIndex] &&
      (single || tileTries[tile] != 0)) {
    atomicAdd(&gTileStats[0], 1ull);
    if (tileRuledOut(tileUpper, segmentLower, tile, segmentIndex)) {
      atomicAdd(&gTileStats[1], 1ull);
    }
  }
  if (constant[segmentIndex] || (!single && tileTries[tile] == 0) ||
      tileRuledOut(tileUpper, segmentLower, tile, segmentIndex)) {"""),
("""  if (constant[segmentIndex] || tileRuledOut(tileUpper, segmentLower, tile, segmentIndex)) {
    if (lane == 0) {""",
"""  if (lane == 0 && tileUpper && !constant[segmentIndex]) {
    atomicAdd(&gTileStats[0], 1ull);
    if (tileRuledOut(tileUpper, segmentLower, tile, segmentIndex)) {
      atomicAdd(&gTileStats[1], 1ull);
    }
  }
  if (constant[segmentIndex] || tileRuledOut(tileUpper, segmentLower, tile, segmentIndex)) {
    if (lane == 0) {"""),
])
patch("src/build/gpu_grower.cu", [
("""  ~GpuGrower() override {
""", """  ~GpuGrower() override {
    {
      unsigned long long stats[2] = {0, 0};
      cudaMemcpyFromSymbol(stats, gTileStats, sizeof stats);
      std::fprintf(stderr, "P02STATS gpu tiles %llu skipped %llu\\n", stats[0], stats[1]);
    }
"""),
])
print("ok")
