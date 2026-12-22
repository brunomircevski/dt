#pragma once

// Memory-halving 4-byte feature-sharded multi-GPU grower (--mgpu-compact N).
//
// Stores 4-byte raw floats in node-contiguous sample order (plus one shared
// 4-byte packed (row, class) array per sample) instead of 8-byte presorted
// Entry columns -> 2x VRAM capacity with no PCIe streaming, 100% exact for both
// CART and C4.5. Each level materializes small feature batches into a reusable
// scratch buffer, sorts every (node, feature) segment via CUB
// DeviceSegmentedRadixSort::SortPairs, scores cuts with the existing exact
// sweep kernels, and partitions 4-byte columns sequentially.
//
// Included only by mgpu_grower.cu after gpu_host.cuh, gpu_kernels.cuh, and
// mgpu_common.cuh.

#include "build/mgpu_common.cuh"

#include <bit>

namespace dt {

namespace {

// ---------------------------------------------------------------------------
// Kernels specific to --mgpu-compact
// ---------------------------------------------------------------------------
// Order-preserving float <-> uint32 bijection (inputs normalized: -0.0f -> +0.0f).
__device__ __host__ __forceinline__ std::uint32_t floatToOrdered(float v) {
#ifdef __CUDA_ARCH__
  const std::uint32_t bits = __float_as_uint(v);
#else
  const std::uint32_t bits = std::bit_cast<std::uint32_t>(v);
#endif
  return (bits & 0x80000000u) ? ~bits : (bits ^ 0x80000000u);
}

__device__ __host__ __forceinline__ float orderedToFloat(std::uint32_t u) {
  const std::uint32_t bits = (u & 0x80000000u) ? (u ^ 0x80000000u) : ~u;
#ifdef __CUDA_ARCH__
  return __uint_as_float(bits);
#else
  return std::bit_cast<float>(bits);
#endif
}

__global__ void normalizeFloatsKernel(float *values, std::uint32_t count) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    values[i] = values[i] + 0.0f; // -0.0f -> +0.0f, matching presort
  }
}

__global__ void initRowMetaKernel(const std::uint16_t *labels, std::uint32_t count,
                                  EntryCodec codec, std::uint32_t *rowMeta) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    rowMeta[i] = codec.pack(i, labels[i]);
  }
}

struct CompactMatSeg {
  unsigned long long srcBase; // offset in rawCols (floats)
  unsigned long long dstBase; // offset in scratch keys/vals
  std::uint32_t rowBegin;     // node.begin in rowMeta
  std::uint32_t count;        // node.count
  std::uint32_t firstTile;
};

struct CompactSegRange {
  std::uint32_t orKey;
  std::uint32_t andKey;
  std::uint32_t minKey;
  std::uint32_t maxKey;
};

__global__ void initSegRangesKernel(CompactSegRange *ranges, std::uint32_t count) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    ranges[i] = {0u, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u};
  }
}

// Materialize order-preserving uint32 keys + 1-byte uint8 class labels, while
// accumulating per-segment (orKey, andKey, minKey, maxKey) so constant segments
// are skipped BEFORE sorting and active segments trim CUB radix passes to only
// the bits that actually vary (1-2 passes on MNIST8M / discrete columns!).
__global__ void __launch_bounds__(kThreads)
    compactMaterializeKernel(const float *rawCols, const std::uint32_t *rowMeta,
                             const CompactMatSeg *segs, const std::uint32_t *tileToSeg,
                             EntryCodec codec, std::uint32_t *outKeys, std::uint8_t *outVals,
                             CompactSegRange *ranges) {
  const std::uint32_t tile = blockIdx.x;
  const std::uint32_t sIdx = tileToSeg[tile];
  const CompactMatSeg seg = segs[sIdx];
  const std::uint32_t start = (tile - seg.firstTile) * kTile;
  const std::uint32_t length = min(kTile, seg.count - start);
  const float *src = rawCols + seg.srcBase + start;
  const std::uint32_t *meta = rowMeta + seg.rowBegin + start;
  std::uint32_t *dstK = outKeys + seg.dstBase + start;
  std::uint8_t *dstV = outVals + seg.dstBase + start;

  std::uint32_t localOr = 0u;
  std::uint32_t localAnd = 0xFFFFFFFFu;
  std::uint32_t localMin = 0xFFFFFFFFu;
  std::uint32_t localMax = 0u;
  for (std::uint32_t i = threadIdx.x; i < length; i += kThreads) {
    const std::uint32_t k = floatToOrdered(src[i]);
    dstK[i] = k;
    dstV[i] = static_cast<std::uint8_t>(codec.cls(meta[i]));
    localOr |= k;
    localAnd &= k;
    localMin = min(localMin, k);
    localMax = max(localMax, k);
  }

  // Warp reduction then shared-memory reduction across the 8 warps.
  const unsigned full = 0xFFFFFFFFu;
  for (int offset = 16; offset > 0; offset >>= 1) {
    localOr |= __shfl_down_sync(full, localOr, offset);
    localAnd &= __shfl_down_sync(full, localAnd, offset);
    localMin = min(localMin, __shfl_down_sync(full, localMin, offset));
    localMax = max(localMax, __shfl_down_sync(full, localMax, offset));
  }
  __shared__ std::uint32_t sOr[kWarps], sAnd[kWarps], sMin[kWarps], sMax[kWarps];
  const int warp = threadIdx.x >> 5;
  const int lane = threadIdx.x & 31;
  if (lane == 0) {
    sOr[warp] = localOr;
    sAnd[warp] = localAnd;
    sMin[warp] = localMin;
    sMax[warp] = localMax;
  }
  __syncthreads();
  if (warp == 0) {
    std::uint32_t bOr = (lane < kWarps) ? sOr[lane] : 0u;
    std::uint32_t bAnd = (lane < kWarps) ? sAnd[lane] : 0xFFFFFFFFu;
    std::uint32_t bMin = (lane < kWarps) ? sMin[lane] : 0xFFFFFFFFu;
    std::uint32_t bMax = (lane < kWarps) ? sMax[lane] : 0u;
    for (int offset = 4; offset > 0; offset >>= 1) {
      bOr |= __shfl_down_sync(full, bOr, offset);
      bAnd &= __shfl_down_sync(full, bAnd, offset);
      bMin = min(bMin, __shfl_down_sync(full, bMin, offset));
      bMax = max(bMax, __shfl_down_sync(full, bMax, offset));
    }
    if (lane == 0) {
      atomicOr(&ranges[sIdx].orKey, bOr);
      atomicAnd(&ranges[sIdx].andKey, bAnd);
      atomicMin(&ranges[sIdx].minKey, bMin);
      atomicMax(&ranges[sIdx].maxKey, bMax);
    }
  }
}

struct CompactPackSeg {
  std::uint32_t srcOffset;
  std::uint32_t dstOffset;
  std::uint32_t count;
  std::uint32_t firstTile;
  std::uint32_t inBuf0;
};

__global__ void __launch_bounds__(kThreads)
    packEntriesSegKernel(const std::uint32_t *k0, const std::uint8_t *v0,
                         const std::uint32_t *k1, const std::uint8_t *v1,
                         const CompactPackSeg *segs, const std::uint32_t *tileToSeg,
                         EntryCodec codec, Entry *out) {
  const std::uint32_t tile = blockIdx.x;
  const CompactPackSeg seg = segs[tileToSeg[tile]];
  const std::uint32_t start = (tile - seg.firstTile) * kTile;
  const std::uint32_t length = min(kTile, seg.count - start);
  const std::uint32_t *srcK = (seg.inBuf0 ? k0 : k1) + seg.srcOffset + start;
  const std::uint8_t *srcV = (seg.inBuf0 ? v0 : v1) + seg.srcOffset + start;
  Entry *dst = out + seg.dstOffset + start;
  for (std::uint32_t i = threadIdx.x; i < length; i += kThreads) {
    dst[i] = {orderedToFloat(srcK[i]), codec.pack(0u, srcV[i])};
  }
}

struct CompactMarkTile {
  unsigned long long colBase; // offset in rawCols (floats) of node's winning column
  std::uint32_t nodeBegin;    // node.begin (bit offset in goesLeftPos)
  std::uint32_t start;        // offset within node
  std::uint32_t length;
  float leftValue;            // exact split leftValue: left iff val <= leftValue
  std::uint32_t marksRight;
};

__global__ void markCompactGoesLeftKernel(const float *rawCols, const CompactMarkTile *tiles,
                                          std::uint32_t *goesLeftPos) {
  const CompactMarkTile t = tiles[blockIdx.x];
  const float *col = rawCols + t.colBase + t.start;
  const std::uint32_t basePos = t.nodeBegin + t.start;
  for (std::uint32_t i = threadIdx.x; i < t.length; i += kThreads) {
    const float v = col[i];
    const bool mark = t.marksRight ? (v > t.leftValue) : (v <= t.leftValue);
    if (mark) {
      const std::uint32_t pos = basePos + i;
      atomicOr(goesLeftPos + (pos >> 5), 1u << (pos & 31));
    }
  }
}

struct CompactPartSeg {
  unsigned long long base; // offset in words (4-byte)
  std::uint32_t nodeBegin; // node.begin (bit offset in goesLeftPos)
  std::uint32_t count;     // node.count
  std::uint32_t leftCount;
  std::uint32_t marksRight;
  std::uint32_t firstTile;
  long long shift;         // dst offset minus src offset (words)
  std::uint32_t waitTile;  // kNoTarget if none
};

struct CompactTileState {
  unsigned long long lefts; // 0, kTileLefts | count, or kTileTotal | total
};

// Single-pass stable 4-byte word partition (decoupled look-back). Used for both
// 4-byte float columns (in-place slot rotation) and 4-byte rowMeta (out-of-place).
__global__ void __launch_bounds__(kThreads)
    compactPartitionWordKernel(const std::uint32_t *src, std::uint32_t *dst,
                               const CompactPartSeg *segs, const std::uint32_t *tileToSeg,
                               const std::uint32_t *goesLeftPos, CompactTileState *tileStates,
                               unsigned int *tileCounter) {
  using Load = cub::BlockLoad<std::uint32_t, kThreads, kItems, cub::BLOCK_LOAD_WARP_TRANSPOSE>;
  using Scan = cub::BlockScan<std::uint32_t, kThreads>;
  __shared__ union {
    typename Load::TempStorage load;
    typename Scan::TempStorage scan;
    std::uint32_t staged[kTile];
  } storage;
  __shared__ std::uint32_t shared;

  if (threadIdx.x == 0) {
    shared = atomicAdd(tileCounter, 1u);
  }
  __syncthreads();
  const std::uint32_t tile = shared;
  const CompactPartSeg seg = segs[tileToSeg[tile]];
  const std::uint32_t start = (tile - seg.firstTile) * kTile;
  const std::uint32_t length = min(kTile, seg.count - start);
  const std::uint32_t flip = seg.marksRight ? 1u : 0u;

  std::uint32_t items[kItems];
  Load(storage.load)
      .Load(cub::CacheModifiedInputIterator<cub::LOAD_CS, std::uint32_t>(src + seg.base + start),
            items, length);

  const std::uint32_t first = threadIdx.x * kItems;
  bool left[kItems];
  std::uint32_t lefts = 0;
#pragma unroll
  for (int j = 0; j < kItems; ++j) {
    const std::uint32_t idx = first + j;
    if (idx < length) {
      const std::uint32_t pos = seg.nodeBegin + start + idx;
      left[j] = (((goesLeftPos[pos >> 5] >> (pos & 31)) & 1u) ^ flip) != 0;
      lefts += left[j];
    } else {
      left[j] = false;
    }
  }
  __syncthreads();

  std::uint32_t leftsBefore = 0;
  std::uint32_t tileLefts = 0;
  Scan(storage.scan).ExclusiveSum(lefts, leftsBefore, tileLefts);
  const std::uint32_t tileRights = length - tileLefts;
  const bool firstTile = tile == seg.firstTile;
  CompactTileState *state = tileStates + tile;

  if (threadIdx.x == 0) {
    atomicExch(&state->lefts, (firstTile ? kTileTotal : kTileLefts) | tileLefts);
    std::uint32_t before = 0;
    if (!firstTile) {
      for (std::uint32_t prev = tile - 1;; --prev) {
        const unsigned long long status = waitFor(&tileStates[prev].lefts);
        before += static_cast<std::uint32_t>(status);
        if (status >= kTileTotal) {
          break;
        }
      }
      atomicExch(&state->lefts, kTileTotal | (before + tileLefts));
    }
    if (seg.waitTile != kNoTarget) {
      waitForTotal(&tileStates[seg.waitTile].lefts);
    }
    shared = before;
  }
  __syncthreads();

#pragma unroll
  for (int j = 0; j < kItems; ++j) {
    const std::uint32_t idx = first + j;
    if (idx < length) {
      storage.staged[left[j] ? leftsBefore : tileLefts + (idx - leftsBefore)] = items[j];
      leftsBefore += left[j];
    }
  }
  __syncthreads();

  const std::uint32_t segLeftsBefore = shared;
  const std::uint32_t rightsBefore = start - segLeftsBefore;
  std::uint32_t *to = dst + (static_cast<long long>(seg.base) + seg.shift);

  for (std::uint32_t i = threadIdx.x; i < tileLefts; i += kThreads) {
    __stcs(to + segLeftsBefore + i, storage.staged[i]);
  }
  for (std::uint32_t i = threadIdx.x; i < tileRights; i += kThreads) {
    __stcs(to + seg.leftCount + rightsBefore + i, storage.staged[tileLefts + i]);
  }
}

struct CompactChildLeafJob {
  std::uint32_t begin;
  std::uint32_t count;
  std::uint32_t marksRight;
  std::uint32_t leftLeaf;  // UINT32_MAX if left child is not a leaf
  std::uint32_t rightLeaf; // UINT32_MAX if right child is not a leaf
};

__global__ void compactLeafKernel(const std::uint32_t *rowMeta, const LeafJob *jobs,
                                  EntryCodec codec, std::uint32_t *leafOfRow) {
  const LeafJob job = jobs[blockIdx.x];
  for (std::uint32_t i = threadIdx.x; i < job.count; i += blockDim.x) {
    leafOfRow[codec.row(rowMeta[job.from + i])] = job.leaf;
  }
}

__global__ void compactChildLeafKernel(const std::uint32_t *rowMeta,
                                       const std::uint32_t *goesLeftPos,
                                       const CompactChildLeafJob *jobs, EntryCodec codec,
                                       std::uint32_t *leafOfRow) {
  const CompactChildLeafJob job = jobs[blockIdx.x];
  const std::uint32_t flip = job.marksRight ? 1u : 0u;
  for (std::uint32_t i = threadIdx.x; i < job.count; i += blockDim.x) {
    const std::uint32_t pos = job.begin + i;
    const bool isLeft = (((goesLeftPos[pos >> 5] >> (pos & 31)) & 1u) ^ flip) != 0;
    const std::uint32_t leaf = isLeft ? job.leftLeaf : job.rightLeaf;
    if (leaf != UINT32_MAX) {
      leafOfRow[codec.row(rowMeta[pos])] = leaf;
    }
  }
}

// ---------------------------------------------------------------------------
// Per-GPU shard for --mgpu-compact N
// ---------------------------------------------------------------------------
struct CompactShard {
  static constexpr std::size_t kSlotAlign = (std::size_t{64} << 10) / sizeof(float); // 64 KiB

  MgpuDeviceInfo info;
  DeviceStaging *stg = nullptr;
  cudaStream_t stream = nullptr;

  std::size_t rows = 0;
  std::size_t globalFeatures = 0;
  int classCount = 0;
  EntryCodec codec{};
  ScanParams params{};
  bool isCart = true;
  bool recordLeaves = false;

  std::vector<std::uint32_t> localFeatures; // ascending global feature ids
  std::vector<std::uint8_t> isLocalMask;
  std::vector<std::uint32_t> localOfGlobal;

  // 4-byte raw float slots: (localFeatures.size() + 1) slots.
  std::size_t slotEntries = 0;
  std::size_t slotCount = 0;
  DeviceArray<float> rawCols;
  std::vector<std::uint32_t> slotOfLocal;

  // Node-contiguous packed (row, class) array, ping-ponged each level.
  DeviceArray<std::uint32_t> rowMeta[2];
  int metaCur = 0;

  // Scratch buffers for batched CUB SortPairs (4B uint32 ordered keys + 1B uint8
  // class labels, double-buffered) + 8B Entry array for exact sweeps (18 B/entry).
  std::size_t scratchCap = 0;
  std::size_t maxBatchCols = 1;
  DeviceArray<std::uint32_t> keyBuf[2];
  DeviceArray<std::uint8_t> valBuf[2];
  DeviceArray<Entry> sortedEntriesBuf;
  DeviceArray<unsigned char> sortTemp;
  DeviceArray<CompactSegRange> segRangesDev;
  PinnedBuffer<CompactSegRange> hSegRanges;
  DeviceArray<CompactPackSeg> packSegsDev;
  DeviceArray<std::uint32_t> packTileToSegDev;

  // Shared device buffers.
  DeviceArray<std::uint16_t> labels;
  DeviceArray<double> logTable;
  DeviceArray<std::uint32_t> rootCounts;
  std::vector<std::uint32_t> hostRootCounts;

  // Position-indexed goesLeft bitmap.
  DeviceArray<std::uint32_t> goesLeftPos;
  PinnedBuffer<std::uint32_t> hostGoesLeftPos;
  cudaEvent_t bitmapUploaded = nullptr;
  bool bitmapUploadPending = false;
  bool ownedWinnerThisLevel = false;

  // Batch sweep & partition device buffers.
  DeviceArray<CompactMatSeg> matSegs;
  DeviceArray<std::uint32_t> matTileToSeg;
  DeviceArray<std::uint32_t> smallSegBegins;
  DeviceArray<std::uint32_t> smallSegEnds;
  DeviceArray<Segment> segments;
  DeviceArray<std::uint32_t> tileSegment;
  DeviceArray<std::uint8_t> constant;
  DeviceArray<std::uint32_t> tileHist;
  DeviceArray<std::uint32_t> tileTries;
  DeviceArray<std::uint32_t> nodeCounts;
  DeviceArray<NodeDesc> nodes;
  DeviceArray<BestCut> tileBest;
  DeviceArray<double> tileUpper;
  DeviceArray<double> tileLower;
  DeviceArray<double> segmentLower;
  DeviceArray<unsigned long long> nodeLower;
  DeviceArray<CutCandidate> segmentBest;
  DeviceArray<std::uint32_t> segmentLeft;

  DeviceArray<CompactMarkTile> markTiles;
  DeviceArray<CompactPartSeg> partSegs;
  DeviceArray<std::uint32_t> partTileToSeg;
  DeviceArray<CompactTileState> partTileStates;
  DeviceArray<LeafJob> leafJobsDev;
  DeviceArray<CompactChildLeafJob> childLeafJobsDev;
  DeviceArray<std::uint32_t> leafOfRow;

  // Accumulated per-level host results across all batches of this shard.
  std::vector<CutCandidate> hBest;
  std::vector<std::uint32_t> hLefts;
  std::vector<std::uint8_t> hConstant;
  std::vector<std::uint32_t> hSegNode;
  std::vector<std::uint32_t> hSegFeature;

  ~CompactShard() { releaseAll(); }

  void releaseAll() {
    if (info.device < 0) {
      return;
    }
    if (cudaSetDevice(info.device) != cudaSuccess) {
      (void)cudaGetLastError();
      return;
    }
    rawCols.release();
    rowMeta[0].release();
    rowMeta[1].release();
    keyBuf[0].release();
    keyBuf[1].release();
    valBuf[0].release();
    valBuf[1].release();
    sortedEntriesBuf.release();
    sortTemp.release();
    segRangesDev.release();
    packSegsDev.release();
    packTileToSegDev.release();
    labels.release();
    logTable.release();
    rootCounts.release();
    goesLeftPos.release();
    matSegs.release();
    matTileToSeg.release();
    smallSegBegins.release();
    smallSegEnds.release();
    segments.release();
    tileSegment.release();
    constant.release();
    tileHist.release();
    tileTries.release();
    nodeCounts.release();
    nodes.release();
    tileBest.release();
    tileUpper.release();
    tileLower.release();
    segmentLower.release();
    nodeLower.release();
    segmentBest.release();
    segmentLeft.release();
    markTiles.release();
    partSegs.release();
    partTileToSeg.release();
    partTileStates.release();
    leafJobsDev.release();
    childLeafJobsDev.release();
    leafOfRow.release();
    if (bitmapUploaded) {
      cudaEventDestroy(bitmapUploaded);
      bitmapUploaded = nullptr;
    }
    if (stream) {
      cudaStreamDestroy(stream);
      stream = nullptr;
    }
  }

  void initDevice(const MgpuDeviceInfo &devInfo, unsigned threads) {
    info = devInfo;
    pinThreadToCpus(info.cpus);
    CUDA_CHECK(cudaSetDevice(info.device));
    CUDA_CHECK(cudaFree(nullptr));
    stg = &deviceStaging(info.device);
    stg->prepare(info, threads);
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaEventCreateWithFlags(&bitmapUploaded, cudaEventDisableTiming));
    cudaMemPool_t memPool = nullptr;
    CUDA_CHECK(cudaDeviceGetDefaultMemPool(&memPool, info.device));
    std::uint64_t keep = UINT64_MAX;
    CUDA_CHECK(cudaMemPoolSetAttribute(memPool, cudaMemPoolAttrReleaseThreshold, &keep));
  }

  void allocate(bool leaves, bool allocateLeafArray) {
    CUDA_CHECK(cudaSetDevice(info.device));
    recordLeaves = leaves;
    isLocalMask.assign(globalFeatures, 0);
    localOfGlobal.assign(globalFeatures, 0);
    for (std::size_t i = 0; i < localFeatures.size(); ++i) {
      isLocalMask[localFeatures[i]] = 1;
      localOfGlobal[localFeatures[i]] = static_cast<std::uint32_t>(i);
    }

    slotEntries = (rows + kSlotAlign - 1) / kSlotAlign * kSlotAlign;
    slotCount = localFeatures.empty() ? 0 : (localFeatures.size() + 1);
    const std::size_t rawBytes = slotCount * slotEntries * sizeof(float);
    const std::size_t metaBytes = 2 * rows * sizeof(std::uint32_t);
    const std::size_t fixedBytes =
        metaBytes + rows * sizeof(std::uint16_t) + (rows / 32 + 1) * sizeof(std::uint32_t) +
        (allocateLeafArray ? rows * sizeof(std::uint32_t) : 0);

    std::size_t freeBytes = 0;
    std::size_t totalBytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&freeBytes, &totalBytes));

    // Scratch capacity: 18 B/entry (2x4B keys + 2x1B uint8 classes + 8B Entry),
    // targeting up to 6 GiB when VRAM permits to minimize batch sync overhead.
    constexpr std::size_t kBytesPerScratchEntry =
        2 * sizeof(std::uint32_t) + 2 * sizeof(std::uint8_t) + sizeof(Entry);
    const std::size_t oneFeatureScratch = rows * kBytesPerScratchEntry;
    const std::size_t minNeeded = rawBytes + fixedBytes + oneFeatureScratch + (128ull << 20);
    if (!localFeatures.empty() && minNeeded > freeBytes) {
      throw std::runtime_error(
          "Not enough GPU memory on GPU " + std::to_string(info.device) +
          " for --mgpu-compact: need about " + std::to_string(minNeeded >> 20) + " MiB, " +
          std::to_string(freeBytes >> 20) + " MiB free. Use --mgpu-stream or more GPUs.");
    }

    const std::size_t envBatch = envSize("DT_MGPU_COMPACT_BATCH", 0);
    const std::size_t availForScratch =
        freeBytes > rawBytes + fixedBytes + (512ull << 20)
            ? freeBytes - rawBytes - fixedBytes - (512ull << 20)
            : oneFeatureScratch;
    const std::size_t targetScratch =
        std::min<std::size_t>(availForScratch / 2, std::size_t{6} << 30);
    maxBatchCols =
        localFeatures.empty()
            ? 0
            : std::clamp<std::size_t>(targetScratch / std::max<std::size_t>(1, oneFeatureScratch),
                                      1, std::min<std::size_t>(64, localFeatures.size()));
    if (envBatch > 0 && !localFeatures.empty()) {
      maxBatchCols = std::min(envBatch, localFeatures.size());
    }
    scratchCap = maxBatchCols * rows;

    if (slotCount > 0) {
      rawCols.reserve(slotCount * slotEntries);
    }
    rowMeta[0].reserve(rows);
    rowMeta[1].reserve(rows);
    if (scratchCap > 0) {
      keyBuf[0].reserve(scratchCap);
      keyBuf[1].reserve(scratchCap);
      valBuf[0].reserve(scratchCap);
      valBuf[1].reserve(scratchCap);
      sortedEntriesBuf.reserve(scratchCap);
    }
    labels.reserve(rows);
    goesLeftPos.reserve(rows / 32 + 1);
    hostGoesLeftPos.resize(rows / 32 + 1);
    if (allocateLeafArray) {
      leafOfRow.reserve(rows);
      CUDA_CHECK(cudaMemsetAsync(leafOfRow.get(), 0xff, rows * sizeof(std::uint32_t), stream));
    }
  }

  void uploadRaw(const Dataset &train, ThreadPool &fallbackPool, const std::vector<double> &logs,
                 bool computeRootCounts) {
    CUDA_CHECK(cudaSetDevice(info.device));
    uploadStagedDev(*stg, fallbackPool, stream, labels.get(), train.labels.data(),
                    rows * sizeof(std::uint16_t));
    initRowMetaKernel<<<static_cast<unsigned>((rows + 255) / 256), 256, 0, stream>>>(
        labels.get(), static_cast<std::uint32_t>(rows), codec, rowMeta[0].get());
    CUDA_CHECK(cudaGetLastError());
    metaCur = 0;

    logTable.reserve(logs.size(), stream);
    CUDA_CHECK(cudaMemcpyAsync(logTable.get(), logs.data(), logs.size() * sizeof(double),
                               cudaMemcpyHostToDevice, stream));
    params.codec = codec;
    params.classCount = classCount;
    params.logs = LogTable{logTable.get()};

    if (computeRootCounts) {
      rootCounts.reserve(classCount, stream);
      CUDA_CHECK(cudaMemsetAsync(rootCounts.get(), 0, classCount * sizeof(std::uint32_t), stream));
      countClassesKernel<<<static_cast<unsigned>(4 * info.smCount), 256, 0, stream>>>(
          labels.get(), static_cast<std::uint32_t>(rows), classCount, rootCounts.get());
      CUDA_CHECK(cudaGetLastError());
      hostRootCounts.assign(static_cast<std::size_t>(classCount), 0);
      CUDA_CHECK(cudaMemcpyAsync(hostRootCounts.data(), rootCounts.get(),
                                 classCount * sizeof(std::uint32_t), cudaMemcpyDeviceToHost,
                                 stream));
    }

    slotOfLocal.resize(localFeatures.size());
    for (std::size_t idx = 0; idx < localFeatures.size(); ++idx) {
      const std::uint32_t f = localFeatures[idx];
      slotOfLocal[idx] = static_cast<std::uint32_t>(idx);
      float *dst = rawCols.get() + idx * slotEntries;
      uploadStagedDev(*stg, fallbackPool, stream, dst,
                      train.values.data() + static_cast<std::size_t>(f) * rows,
                      rows * sizeof(float), /*syncAtEnd=*/false);
      normalizeFloatsKernel<<<static_cast<unsigned>((rows + 255) / 256), 256, 0, stream>>>(
          dst, static_cast<std::uint32_t>(rows));
      CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  // Batched on-the-fly segmented sort + exact sweep for all local features at this level.
  void sortAndSweepLevel(const std::vector<MgpuLevelNode> &globalLevel, bool segWarps,
                         const SplitRules &rules, NodeStore &store) {
    hBest.clear();
    hLefts.clear();
    hConstant.clear();
    hSegNode.clear();
    hSegFeature.clear();
    if (localFeatures.empty()) {
      return;
    }
    CUDA_CHECK(cudaSetDevice(info.device));

    const std::size_t nodeCount = globalLevel.size();
    const std::size_t classes = static_cast<std::size_t>(classCount);

    // Upload node descriptors & class counts once for the level.
    std::vector<NodeDesc> hNodes(nodeCount);
    std::vector<std::uint32_t> hCounts(nodeCount * classes);
    for (std::size_t n = 0; n < nodeCount; ++n) {
      const MgpuLevelNode &node = globalLevel[n];
      const std::uint32_t *counts = store.counts(node.node);
      std::copy_n(counts, classes, hCounts.data() + n * classes);
      hNodes[n] = NodeDesc{};
      hNodes[n].count = node.count;
      hNodes[n].minChild = rules.minChildRows(node.count);
      hNodes[n].parentWeighted =
          weightedImpurity(counts, classCount, node.count, rules.criterion(), rules.logTable());
    }
    nodes.reserve(nodeCount, stream);
    nodeCounts.reserve(nodeCount * classes, stream);
    CUDA_CHECK(
        cudaMemcpyAsync(nodes.get(), hNodes.data(), nodeCount * sizeof(NodeDesc),
                        cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(nodeCounts.get(), hCounts.data(),
                               nodeCount * classes * sizeof(std::uint32_t), cudaMemcpyHostToDevice,
                               stream));

    // Pre-index globalLevel by local feature ONCE per level so each batch is
    // O(nodes * batchCols) instead of O(nodes * F).
    std::vector<std::size_t> activeEntries(localFeatures.size(), 0);
    std::vector<std::vector<std::uint32_t>> nodesOfLocal(localFeatures.size());
    for (std::size_t n = 0; n < nodeCount; ++n) {
      const MgpuLevelNode &node = globalLevel[n];
      for (const std::uint32_t f : node.features) {
        if (isLocalMask[f]) {
          const std::size_t loc = localOfGlobal[f];
          activeEntries[loc] += node.count;
          nodesOfLocal[loc].push_back(static_cast<std::uint32_t>(n));
        }
      }
    }
    std::vector<std::size_t> activeLocal;
    for (std::size_t idx = 0; idx < localFeatures.size(); ++idx) {
      if (activeEntries[idx] > 0) {
        activeLocal.push_back(idx);
      }
    }
    if (activeLocal.empty()) {
      return;
    }

    std::vector<MgpuLevelNode> bLevel(nodeCount);
    for (std::size_t n = 0; n < nodeCount; ++n) {
      bLevel[n] = {globalLevel[n].node, globalLevel[n].begin, globalLevel[n].count,
                   globalLevel[n].depth, {}};
    }
    std::vector<CompactMatSeg> hMatSegs;
    std::vector<std::uint32_t> hMatTileToSeg;
    std::vector<std::uint32_t> hSegOffsets;
    std::vector<std::uint32_t> hSegNodeBatch;
    std::vector<std::uint32_t> hSegFeatBatch;
    std::vector<std::uint32_t> hSegCountBatch;
    std::vector<std::uint32_t> hSmallBegins;
    std::vector<std::uint32_t> hSmallEnds;
    std::vector<CompactPackSeg> hPackSegs;
    std::vector<std::uint32_t> hPackTileToSeg;
    std::vector<Segment> hSegs;
    std::vector<std::uint32_t> hTileSeg;
    std::vector<CutCandidate> bBest;
    std::vector<std::uint32_t> bLefts;

    std::uint32_t *k0 = keyBuf[0].get();
    std::uint32_t *k1 = keyBuf[1].get();
    std::uint8_t *v0 = valBuf[0].get();
    std::uint8_t *v1 = valBuf[1].get();

    for (std::size_t cursor = 0; cursor < activeLocal.size();) {
      for (std::size_t n = 0; n < nodeCount; ++n) {
        bLevel[n].features.clear();
      }
      std::size_t batchEnd = cursor;
      std::size_t batchEntries = 0;
      std::size_t batchCols = 0;
      while (batchEnd < activeLocal.size() && batchCols < maxBatchCols) {
        const std::size_t loc = activeLocal[batchEnd];
        const std::size_t add = activeEntries[loc];
        if (batchCols > 0 && batchEntries + add > scratchCap) {
          break;
        }
        batchEntries += add;
        const std::uint32_t f = localFeatures[loc];
        for (const std::uint32_t n : nodesOfLocal[loc]) {
          bLevel[n].features.push_back(f);
        }
        ++batchEnd;
        ++batchCols;
      }

      hMatSegs.clear();
      hMatTileToSeg.clear();
      hSegOffsets.clear();
      hSegNodeBatch.clear();
      hSegFeatBatch.clear();
      hSegCountBatch.clear();

      std::size_t offset = 0;
      std::uint32_t matTiles = 0;
      for (std::size_t n = 0; n < nodeCount; ++n) {
        const MgpuLevelNode &node = bLevel[n];
        const std::uint32_t tps = (node.count + kTile - 1) / kTile;
        for (const std::uint32_t f : node.features) {
          const std::uint32_t sIdx = static_cast<std::uint32_t>(hMatSegs.size());
          const std::size_t loc = localOfGlobal[f];
          const unsigned long long srcBase =
              static_cast<unsigned long long>(slotOfLocal[loc]) * slotEntries + node.begin;
          hMatSegs.push_back({srcBase, static_cast<unsigned long long>(offset), node.begin,
                              node.count, matTiles});
          for (std::uint32_t t = 0; t < tps; ++t) {
            hMatTileToSeg.push_back(sIdx);
          }
          matTiles += tps;
          hSegOffsets.push_back(static_cast<std::uint32_t>(offset));
          hSegNodeBatch.push_back(static_cast<std::uint32_t>(n));
          hSegFeatBatch.push_back(f);
          hSegCountBatch.push_back(node.count);
          offset += node.count;
        }
      }
      hSegOffsets.push_back(static_cast<std::uint32_t>(offset));
      const std::size_t segCount = hMatSegs.size();
      const std::uint32_t segCount32 = static_cast<std::uint32_t>(segCount);

      // 1. Materialize (uint32 ordered key, uint8 class) + per-segment key ranges.
      matSegs.reserve(segCount, stream);
      matTileToSeg.reserve(matTiles, stream);
      segRangesDev.reserve(segCount, stream);
      CUDA_CHECK(cudaMemcpyAsync(matSegs.get(), hMatSegs.data(), segCount * sizeof(CompactMatSeg),
                                 cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(matTileToSeg.get(), hMatTileToSeg.data(),
                                 matTiles * sizeof(std::uint32_t), cudaMemcpyHostToDevice, stream));
      initSegRangesKernel<<<(segCount32 + 255) / 256, 256, 0, stream>>>(segRangesDev.get(),
                                                                        segCount32);
      compactMaterializeKernel<<<matTiles, kThreads, 0, stream>>>(
          rawCols.get(), rowMeta[metaCur].get(), matSegs.get(), matTileToSeg.get(), codec, k0, v0,
          segRangesDev.get());
      CUDA_CHECK(cudaGetLastError());

      // Download tiny per-segment key ranges (16 B/seg) to skip constant segments
      // BEFORE sorting and trim CUB radix passes to exact varying bit ranges!
      hSegRanges.resize(segCount);
      hSegRanges.copyRanges(segCount * sizeof(CompactSegRange),
                            [&](std::size_t off, std::size_t bytes) {
                              CUDA_CHECK(cudaMemcpyAsync(
                                  reinterpret_cast<char *>(hSegRanges.data()) + off,
                                  reinterpret_cast<const char *>(segRangesDev.get()) + off, bytes,
                                  cudaMemcpyDeviceToHost, stream));
                            });
      CUDA_CHECK(cudaStreamSynchronize(stream));

      // Partition batch segments into constant (skipped completely!) vs active.
      std::vector<std::uint32_t> activeSegIdx;
      activeSegIdx.reserve(segCount);
      std::vector<std::uint8_t> segInBuf0(segCount, 0);
      const double minGap = rules.minValueGap();
      for (std::size_t s = 0; s < segCount; ++s) {
        const CompactSegRange &r = hSegRanges[s];
        const float minV = orderedToFloat(r.minKey);
        const float maxV = orderedToFloat(r.maxKey);
        if (r.minKey == r.maxKey || !isCut(minV, maxV, minGap)) {
          // Constant segment: skip sorting, packing, and sweeping completely!
          hBest.push_back(CutCandidate{});
          hConstant.push_back(1u);
          hSegNode.push_back(hSegNodeBatch[s]);
          hSegFeature.push_back(hSegFeatBatch[s]);
          for (std::size_t k = 0; k < classes; ++k) {
            hLefts.push_back(0u);
          }
        } else {
          activeSegIdx.push_back(static_cast<std::uint32_t>(s));
        }
      }

      if (activeSegIdx.empty()) {
        cursor = batchEnd;
        continue;
      }

      // 2. Hybrid bit-trimmed radix sort over ONLY non-constant segments:
      //    - Large segments: DeviceRadixSort::SortPairs with DoubleBuffer and
      //      per-segment [beginBit, endBit) (1-2 passes on MNIST8M & discrete features!).
      //    - Small segments: single batched DeviceSegmentedRadixSort::SortPairs
      //      with union [smallBeginBit, smallEndBit).
      constexpr std::uint32_t kLargeSegRows = 131072;
      hSmallBegins.clear();
      hSmallEnds.clear();
      std::uint32_t smallDiff = 0u;
      const bool forceDeviceWide = activeSegIdx.size() < 64;
      for (const std::uint32_t s : activeSegIdx) {
        const std::uint32_t beg = hSegOffsets[s];
        const std::uint32_t len = hSegCountBatch[s];
        const std::uint32_t diff = hSegRanges[s].orKey ^ hSegRanges[s].andKey;
        if (forceDeviceWide || len > kLargeSegRows) {
          const int beginBit = __builtin_ctz(diff);
          const int endBit = 32 - __builtin_clz(diff);
          cub::DoubleBuffer<std::uint32_t> dKeys(k0 + beg, k1 + beg);
          cub::DoubleBuffer<std::uint8_t> dVals(v0 + beg, v1 + beg);
          std::size_t tempBytes = 0;
          CUDA_CHECK(cub::DeviceRadixSort::SortPairs(nullptr, tempBytes, dKeys, dVals,
                                                     static_cast<int>(len), beginBit, endBit,
                                                     stream));
          sortTemp.reserve(tempBytes, stream);
          CUDA_CHECK(cub::DeviceRadixSort::SortPairs(sortTemp.get(), tempBytes, dKeys, dVals,
                                                     static_cast<int>(len), beginBit, endBit,
                                                     stream));
          segInBuf0[s] = (dKeys.Current() == k0 + beg) ? 1u : 0u;
        } else {
          hSmallBegins.push_back(beg);
          hSmallEnds.push_back(beg + len);
          smallDiff |= diff;
          segInBuf0[s] = 0u;
        }
      }
      if (!hSmallBegins.empty()) {
        const std::size_t smallN = hSmallBegins.size();
        const int smallBeginBit = __builtin_ctz(smallDiff);
        const int smallEndBit = 32 - __builtin_clz(smallDiff);
        smallSegBegins.reserve(smallN, stream);
        smallSegEnds.reserve(smallN, stream);
        CUDA_CHECK(cudaMemcpyAsync(smallSegBegins.get(), hSmallBegins.data(),
                                   smallN * sizeof(std::uint32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(smallSegEnds.get(), hSmallEnds.data(),
                                   smallN * sizeof(std::uint32_t), cudaMemcpyHostToDevice, stream));
        std::size_t tempBytes = 0;
        CUDA_CHECK(cub::DeviceSegmentedRadixSort::SortPairs(
            nullptr, tempBytes, k0, k1, v0, v1, static_cast<int>(offset),
            static_cast<int>(smallN), smallSegBegins.get(), smallSegEnds.get(), smallBeginBit,
            smallEndBit, stream));
        sortTemp.reserve(tempBytes, stream);
        CUDA_CHECK(cub::DeviceSegmentedRadixSort::SortPairs(
            sortTemp.get(), tempBytes, k0, k1, v0, v1, static_cast<int>(offset),
            static_cast<int>(smallN), smallSegBegins.get(), smallSegEnds.get(), smallBeginBit,
            smallEndBit, stream));
      }

      // Build compacted sweep level containing ONLY the non-constant segments.
      for (std::size_t n = 0; n < nodeCount; ++n) {
        bLevel[n].features.clear();
      }
      for (const std::uint32_t s : activeSegIdx) {
        bLevel[hSegNodeBatch[s]].features.push_back(hSegFeatBatch[s]);
      }
      std::vector<std::uint32_t> firstTile;
      const std::uint32_t largeTiles = tileOrderMgpu(bLevel, firstTile);
      const std::uint32_t tiles = firstTile[nodeCount];
      const std::uint32_t smallCount = tiles - largeTiles;

      const std::size_t activeSegCount = activeSegIdx.size();
      const std::uint32_t activeSegCount32 = static_cast<std::uint32_t>(activeSegCount);
      hPackSegs.clear();
      hPackTileToSeg.clear();
      hSegs.clear();
      hTileSeg.assign(tiles, 0);

      std::vector<std::uint32_t> nodeTileCursor(firstTile.begin(), firstTile.begin() + nodeCount);
      std::uint32_t packOffset = 0;
      std::uint32_t packTiles = 0;
      for (std::size_t a = 0; a < activeSegCount; ++a) {
        const std::uint32_t s = activeSegIdx[a];
        const std::uint32_t n = hSegNodeBatch[s];
        const std::uint32_t f = hSegFeatBatch[s];
        const std::uint32_t len = hSegCountBatch[s];
        const std::uint32_t tps = (len + kTile - 1) / kTile;
        const std::uint32_t tile = nodeTileCursor[n];
        nodeTileCursor[n] += tps;

        hPackSegs.push_back({hSegOffsets[s], packOffset, len, packTiles, segInBuf0[s]});
        for (std::uint32_t t = 0; t < tps; ++t) {
          hPackTileToSeg.push_back(static_cast<std::uint32_t>(a));
        }
        packTiles += tps;

        hSegs.push_back({static_cast<unsigned long long>(packOffset), len, n, f, tile, tps});
        std::fill_n(hTileSeg.data() + tile, tps, static_cast<std::uint32_t>(a));
        packOffset += len;
      }

      // Pack sorted (uint32 ordered key, uint8 class) into Entry[packOffset].
      Entry *sortedEntries = sortedEntriesBuf.get();
      packSegsDev.reserve(activeSegCount, stream);
      packTileToSegDev.reserve(packTiles, stream);
      CUDA_CHECK(cudaMemcpyAsync(packSegsDev.get(), hPackSegs.data(),
                                 activeSegCount * sizeof(CompactPackSeg), cudaMemcpyHostToDevice,
                                 stream));
      CUDA_CHECK(cudaMemcpyAsync(packTileToSegDev.get(), hPackTileToSeg.data(),
                                 packTiles * sizeof(std::uint32_t), cudaMemcpyHostToDevice,
                                 stream));
      packEntriesSegKernel<<<packTiles, kThreads, 0, stream>>>(
          k0, v0, k1, v1, packSegsDev.get(), packTileToSegDev.get(), codec, sortedEntries);
      CUDA_CHECK(cudaGetLastError());

      // 3. Run existing exact sweep kernels on non-constant `sortedEntries`.
      segments.reserve(activeSegCount, stream);
      tileSegment.reserve(tiles, stream);
      constant.reserve(activeSegCount, stream);
      tileHist.reserve(static_cast<std::size_t>(tiles) * classes, stream);
      tileTries.reserve(tiles, stream);
      tileBest.reserve(tiles, stream);
      segmentBest.reserve(activeSegCount, stream);
      segmentLeft.reserve(activeSegCount * classes, stream);
      if (classCount == 2) {
        tileUpper.reserve(tiles, stream);
        tileLower.reserve(tiles, stream);
        segmentLower.reserve(activeSegCount, stream);
        if (isCart) {
          nodeLower.reserve(nodeCount, stream);
        }
      }
      CUDA_CHECK(cudaMemcpyAsync(segments.get(), hSegs.data(), activeSegCount * sizeof(Segment),
                                 cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(tileSegment.get(), hTileSeg.data(),
                                 tiles * sizeof(std::uint32_t), cudaMemcpyHostToDevice, stream));
      // Every segment in `hSegs` was already verified non-constant!
      CUDA_CHECK(cudaMemsetAsync(constant.get(), 0, activeSegCount * sizeof(std::uint8_t), stream));
      dispatchHistogramStream(classCount, stream, sortedEntries, segments.get(), tileSegment.get(),
                              constant.get(), nodes.get(), params, tileHist.get(), tileTries.get(),
                              tiles);
      (segWarps ? segmentPrefixKernel<true> : segmentPrefixKernel<false>)<<<
          static_cast<unsigned>(segWarps ? (activeSegCount32 + kWarps - 1) / kWarps
                                         : activeSegCount32),
          kThreads, 0, stream>>>(tileHist.get(), classCount, segments.get(), constant.get(),
                                 activeSegCount32);
      dispatchScansStream(classCount, stream, sortedEntries, segments.get(), tileSegment.get(),
                          constant.get(), nodes.get(), params, tileHist.get(), nodeCounts.get(),
                          classCount == 2 ? tileUpper.get() : nullptr,
                          classCount == 2 ? tileLower.get() : nullptr,
                          classCount == 2 ? segmentLower.get() : nullptr,
                          (classCount == 2 && isCart) ? nodeLower.get() : nullptr, tileBest.get(),
                          tileTries.get(), segmentBest.get(), segmentLeft.get(), tiles, smallCount,
                          activeSegCount32, nodeCount, segWarps, isCart);

      bBest.resize(activeSegCount);
      bLefts.resize(activeSegCount * classes);
      CUDA_CHECK(cudaMemcpyAsync(bBest.data(), segmentBest.get(),
                                 activeSegCount * sizeof(CutCandidate), cudaMemcpyDeviceToHost,
                                 stream));
      CUDA_CHECK(cudaMemcpyAsync(bLefts.data(), segmentLeft.get(),
                                 activeSegCount * classes * sizeof(std::uint32_t),
                                 cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));

      for (std::size_t a = 0; a < activeSegCount; ++a) {
        hBest.push_back(bBest[a]);
        hConstant.push_back(0u);
        hSegNode.push_back(hSegs[a].node);
        hSegFeature.push_back(hSegs[a].feature);
        for (std::size_t k = 0; k < classes; ++k) {
          hLefts.push_back(bLefts[a * classes + k]);
        }
      }

      cursor = batchEnd;
    }
  }

  // Record failed-split parent leaves (GPU 0) and mark goesLeftPos from winning
  // raw columns owned by this shard. When `recordLeaves` is true, also mark nodes
  // that split into terminal children so GPU 0 can assign child leaves exactly
  // from goesLeftPos before partitioning.
  void markAndParentLeaves(const std::vector<MgpuLevelNode> &globalLevel,
                           const GlobalSplitResult &split, bool isDevice0, bool needDownload,
                           bool &needMarkAny) {
    CUDA_CHECK(cudaSetDevice(info.device));
    if (recordLeaves && isDevice0) {
      std::vector<LeafJob> parentJobs;
      constexpr std::uint32_t kPiece = 1u << 14;
      for (std::size_t n = 0; n < split.nodes.size(); ++n) {
        if (split.nodes[n].splitFeature < 0) {
          const std::uint32_t begin = globalLevel[n].begin;
          const std::uint32_t count = globalLevel[n].count;
          const std::uint32_t leaf = globalLevel[n].node;
          for (std::uint32_t done = 0; done < count; done += kPiece) {
            parentJobs.push_back({static_cast<unsigned long long>(begin) + done,
                                  std::min(kPiece, count - done), leaf});
          }
        }
      }
      if (!parentJobs.empty()) {
        leafJobsDev.reserve(parentJobs.size(), stream);
        CUDA_CHECK(cudaMemcpyAsync(leafJobsDev.get(), parentJobs.data(),
                                   parentJobs.size() * sizeof(LeafJob), cudaMemcpyHostToDevice,
                                   stream));
        compactLeafKernel<<<static_cast<unsigned>(parentJobs.size()), kThreads, 0, stream>>>(
            rowMeta[metaCur].get(), leafJobsDev.get(), codec, leafOfRow.get());
        CUDA_CHECK(cudaGetLastError());
      }
    }

    ownedWinnerThisLevel = false;
    std::vector<CompactMarkTile> tiles;
    for (std::size_t n = 0; n < split.nodes.size(); ++n) {
      const NodeDesc &nd = split.nodes[n];
      const bool markNode = nd.splitFeature >= 0 && (nd.partition || recordLeaves);
      if (!markNode) {
        continue;
      }
      needMarkAny = true;
      if (!isLocalMask[nd.splitFeature]) {
        continue;
      }
      ownedWinnerThisLevel = true;
      const std::size_t loc = localOfGlobal[nd.splitFeature];
      const unsigned long long colBase =
          static_cast<unsigned long long>(slotOfLocal[loc]) * slotEntries + globalLevel[n].begin;
      const std::uint32_t count = globalLevel[n].count;
      const float lv = split.splitLeftValue[n];
      const std::uint32_t mr = static_cast<std::uint32_t>(nd.marksRight);
      for (std::uint32_t start = 0; start < count; start += kTile) {
        tiles.push_back({colBase, globalLevel[n].begin, start, std::min(kTile, count - start), lv,
                         mr});
      }
    }

    if (ownedWinnerThisLevel) {
      CUDA_CHECK(cudaMemsetAsync(goesLeftPos.get(), 0, (rows / 32 + 1) * sizeof(std::uint32_t),
                                 stream));
      markTiles.reserve(tiles.size(), stream);
      CUDA_CHECK(cudaMemcpyAsync(markTiles.get(), tiles.data(),
                                 tiles.size() * sizeof(CompactMarkTile), cudaMemcpyHostToDevice,
                                 stream));
      markCompactGoesLeftKernel<<<static_cast<unsigned>(tiles.size()), kThreads, 0, stream>>>(
          rawCols.get(), markTiles.get(), goesLeftPos.get());
      CUDA_CHECK(cudaGetLastError());
      if (needDownload) {
        const std::size_t words = rows / 32 + 1;
        hostGoesLeftPos.resize(words);
        hostGoesLeftPos.copyRanges(words * sizeof(std::uint32_t),
                                   [&](std::size_t offset, std::size_t bytes) {
                                     CUDA_CHECK(cudaMemcpyAsync(
                                         reinterpret_cast<char *>(hostGoesLeftPos.data()) + offset,
                                         reinterpret_cast<const char *>(goesLeftPos.get()) + offset,
                                         bytes, cudaMemcpyDeviceToHost, stream));
                                   });
        CUDA_CHECK(cudaStreamSynchronize(stream));
      }
    }
  }

  // Record terminal child leaves on GPU 0 using the merged goesLeftPos bitmap
  // before rowMeta is partitioned.
  void recordChildLeaves(const PinnedBuffer<std::uint32_t> *mergedGoesLeft,
                         const std::vector<MgpuLevelNode> &globalLevel,
                         const GlobalSplitResult &split, NodeStore &store) {
    if (!recordLeaves) {
      return;
    }
    CUDA_CHECK(cudaSetDevice(info.device));
    if (mergedGoesLeft) {
      const std::size_t bytes = mergedGoesLeft->size() * sizeof(std::uint32_t);
      mergedGoesLeft->copyRanges(bytes, [&](std::size_t offset, std::size_t sz) {
        CUDA_CHECK(cudaMemcpyAsync(
            reinterpret_cast<char *>(goesLeftPos.get()) + offset,
            reinterpret_cast<const char *>(mergedGoesLeft->data()) + offset, sz,
            cudaMemcpyHostToDevice, stream));
      });
      CUDA_CHECK(cudaEventRecord(bitmapUploaded, stream));
      bitmapUploadPending = true;
    }
    // Map which children are non-leaves (present in split.next).
    std::vector<std::uint8_t> childLive(split.nodes.size() * 2, 0);
    for (const auto &[pn, side] : split.nextParent) {
      childLive[pn * 2 + static_cast<std::size_t>(side)] = 1;
    }
    std::vector<CompactChildLeafJob> jobs;
    constexpr std::uint32_t kPiece = 1u << 14;
    for (std::size_t n = 0; n < split.nodes.size(); ++n) {
      const NodeDesc &nd = split.nodes[n];
      if (nd.splitFeature < 0) {
        continue;
      }
      const Node &treeNode = store.node(globalLevel[n].node);
      const std::uint32_t leftLeaf = childLive[n * 2] ? UINT32_MAX : treeNode.left;
      const std::uint32_t rightLeaf = childLive[n * 2 + 1] ? UINT32_MAX : treeNode.right;
      if (leftLeaf == UINT32_MAX && rightLeaf == UINT32_MAX) {
        continue;
      }
      const std::uint32_t begin = globalLevel[n].begin;
      const std::uint32_t count = globalLevel[n].count;
      const std::uint32_t mr = static_cast<std::uint32_t>(nd.marksRight);
      for (std::uint32_t done = 0; done < count; done += kPiece) {
        jobs.push_back({begin + done, std::min(kPiece, count - done), mr, leftLeaf, rightLeaf});
      }
    }
    if (!jobs.empty()) {
      childLeafJobsDev.reserve(jobs.size(), stream);
      CUDA_CHECK(cudaMemcpyAsync(childLeafJobsDev.get(), jobs.data(),
                                 jobs.size() * sizeof(CompactChildLeafJob), cudaMemcpyHostToDevice,
                                 stream));
      compactChildLeafKernel<<<static_cast<unsigned>(jobs.size()), kThreads, 0, stream>>>(
          rowMeta[metaCur].get(), goesLeftPos.get(), childLeafJobsDev.get(), codec,
          leafOfRow.get());
      CUDA_CHECK(cudaGetLastError());
    }
  }

  // Upload merged goesLeftPos (if G > 1), partition rowMeta, and partition all active 4-byte columns.
  void partitionLevel(const PinnedBuffer<std::uint32_t> *mergedGoesLeft,
                      const std::vector<MgpuLevelNode> &globalLevel,
                      const GlobalSplitResult &split) {
    CUDA_CHECK(cudaSetDevice(info.device));
    if (mergedGoesLeft) {
      const std::size_t bytes = mergedGoesLeft->size() * sizeof(std::uint32_t);
      mergedGoesLeft->copyRanges(bytes, [&](std::size_t offset, std::size_t sz) {
        CUDA_CHECK(cudaMemcpyAsync(
            reinterpret_cast<char *>(goesLeftPos.get()) + offset,
            reinterpret_cast<const char *>(mergedGoesLeft->data()) + offset, sz,
            cudaMemcpyHostToDevice, stream));
      });
      CUDA_CHECK(cudaEventRecord(bitmapUploaded, stream));
      bitmapUploadPending = true;
    }

    // 1. Partition rowMeta (out-of-place from rowMeta[metaCur] -> rowMeta[1 - metaCur]).
    {
      std::vector<CompactPartSeg> segs;
      std::vector<std::uint32_t> tileToSeg;
      std::uint32_t tileCursor = 0;
      for (std::size_t n = 0; n < split.nodes.size(); ++n) {
        const NodeDesc &nd = split.nodes[n];
        if (!nd.partition) {
          continue;
        }
        const std::uint32_t sIdx = static_cast<std::uint32_t>(segs.size());
        const std::uint32_t count = globalLevel[n].count;
        const std::uint32_t tps = (count + kTile - 1) / kTile;
        segs.push_back({globalLevel[n].begin, globalLevel[n].begin, count, nd.leftCount,
                        static_cast<std::uint32_t>(nd.marksRight), tileCursor, 0, kNoTarget});
        for (std::uint32_t t = 0; t < tps; ++t) {
          tileToSeg.push_back(sIdx);
        }
        tileCursor += tps;
      }
      if (tileCursor > 0) {
        partSegs.reserve(segs.size(), stream);
        partTileToSeg.reserve(tileCursor, stream);
        partTileStates.reserve(static_cast<std::size_t>(tileCursor) + 1, stream);
        CUDA_CHECK(cudaMemcpyAsync(partSegs.get(), segs.data(),
                                   segs.size() * sizeof(CompactPartSeg), cudaMemcpyHostToDevice,
                                   stream));
        CUDA_CHECK(cudaMemcpyAsync(partTileToSeg.get(), tileToSeg.data(),
                                   tileCursor * sizeof(std::uint32_t), cudaMemcpyHostToDevice,
                                   stream));
        CUDA_CHECK(cudaMemsetAsync(partTileStates.get(), 0,
                                   (static_cast<std::size_t>(tileCursor) + 1) *
                                       sizeof(CompactTileState),
                                   stream));
        compactPartitionWordKernel<<<tileCursor, kThreads, 0, stream>>>(
            rowMeta[metaCur].get(), rowMeta[1 - metaCur].get(), partSegs.get(),
            partTileToSeg.get(), goesLeftPos.get(), partTileStates.get(),
            reinterpret_cast<unsigned int *>(partTileStates.get() + tileCursor));
        CUDA_CHECK(cudaGetLastError());
        metaCur = 1 - metaCur;
      }
    }

    if (localFeatures.empty()) {
      return;
    }

    // 2. Determine which local features are still needed by at least one next-level child.
    std::vector<std::uint8_t> neededNext(globalFeatures, 0);
    for (const MgpuLevelNode &child : split.next) {
      for (const std::uint32_t f : child.features) {
        if (isLocalMask[f]) {
          neededNext[f] = 1;
        }
      }
    }
    // Map each split node in globalLevel to which local features survive in its children.
    std::vector<std::vector<std::uint32_t>> nodeKeep(globalLevel.size());
    for (std::size_t c = 0; c < split.next.size(); ++c) {
      const std::size_t pn = split.nextParent[c].first;
      if (nodeKeep[pn].empty()) {
        for (const std::uint32_t f : split.next[c].features) {
          if (isLocalMask[f]) {
            nodeKeep[pn].push_back(f);
          }
        }
      }
    }

    // Assign free slots in ascending global feature order (matches nodeKeep[pn] order!).
    std::vector<bool> occupied(slotCount, false);
    for (std::size_t idx = 0; idx < localFeatures.size(); ++idx) {
      if (neededNext[localFeatures[idx]]) {
        occupied[slotOfLocal[idx]] = true;
      }
    }
    std::deque<std::pair<std::uint32_t, std::uint32_t>> freeSlots;
    for (std::uint32_t sl = 0; sl < slotCount; ++sl) {
      if (!occupied[sl]) {
        freeSlots.emplace_back(sl, kNoTarget);
      }
    }
    std::vector<std::uint32_t> oldSlot(localFeatures.size());
    std::vector<std::uint32_t> leaving(globalFeatures, kNoTarget);
    std::vector<long long> shift(globalFeatures, 0);
    for (std::size_t idx = 0; idx < localFeatures.size(); ++idx) {
      oldSlot[idx] = slotOfLocal[idx];
      const std::uint32_t f = localFeatures[idx];
      if (!neededNext[f]) {
        continue;
      }
      const auto [dstSlot, leftF] = freeSlots.front();
      freeSlots.pop_front();
      leaving[f] = leftF;
      shift[f] = (static_cast<long long>(dstSlot) - static_cast<long long>(slotOfLocal[idx])) *
                 static_cast<long long>(slotEntries);
      freeSlots.emplace_back(slotOfLocal[idx], f);
      slotOfLocal[idx] = dstSlot;
    }

    std::vector<CompactPartSeg> segs;
    std::vector<std::uint32_t> tileToSeg;
    std::vector<std::uint32_t> segOfF(globalFeatures, kNoTarget);
    std::uint32_t tileCursor = 0;
    for (std::size_t n = 0; n < globalLevel.size(); ++n) {
      if (!split.nodes[n].partition || nodeKeep[n].empty()) {
        continue;
      }
      const std::uint32_t count = globalLevel[n].count;
      const std::uint32_t tps = (count + kTile - 1) / kTile;
      const std::size_t firstSegIdx = segs.size();
      for (const std::uint32_t f : nodeKeep[n]) {
        const std::uint32_t sIdx = static_cast<std::uint32_t>(segs.size());
        const std::size_t loc = localOfGlobal[f];
        segOfF[f] = sIdx;
        segs.push_back({static_cast<unsigned long long>(oldSlot[loc]) * slotEntries +
                            globalLevel[n].begin,
                        globalLevel[n].begin, count, split.nodes[n].leftCount,
                        static_cast<std::uint32_t>(split.nodes[n].marksRight), tileCursor,
                        shift[f], kNoTarget});
        for (std::uint32_t t = 0; t < tps; ++t) {
          tileToSeg.push_back(sIdx);
        }
        tileCursor += tps;
      }
      for (std::size_t i = 0; i < nodeKeep[n].size(); ++i) {
        const std::uint32_t f = nodeKeep[n][i];
        const std::uint32_t waited = leaving[f] == kNoTarget ? kNoTarget : segOfF[leaving[f]];
        if (waited != kNoTarget) {
          segs[firstSegIdx + i].waitTile = segs[waited].firstTile + tps - 1;
        }
      }
      for (const std::uint32_t f : nodeKeep[n]) {
        segOfF[f] = kNoTarget;
      }
    }

    if (tileCursor > 0) {
      partSegs.reserve(segs.size(), stream);
      partTileToSeg.reserve(tileCursor, stream);
      partTileStates.reserve(static_cast<std::size_t>(tileCursor) + 1, stream);
      CUDA_CHECK(cudaMemcpyAsync(partSegs.get(), segs.data(),
                                 segs.size() * sizeof(CompactPartSeg), cudaMemcpyHostToDevice,
                                 stream));
      CUDA_CHECK(cudaMemcpyAsync(partTileToSeg.get(), tileToSeg.data(),
                                 tileCursor * sizeof(std::uint32_t), cudaMemcpyHostToDevice,
                                 stream));
      CUDA_CHECK(cudaMemsetAsync(partTileStates.get(), 0,
                                 (static_cast<std::size_t>(tileCursor) + 1) *
                                     sizeof(CompactTileState),
                                 stream));
      auto *rawWords = reinterpret_cast<std::uint32_t *>(rawCols.get());
      compactPartitionWordKernel<<<tileCursor, kThreads, 0, stream>>>(
          rawWords, rawWords, partSegs.get(), partTileToSeg.get(), goesLeftPos.get(),
          partTileStates.get(),
          reinterpret_cast<unsigned int *>(partTileStates.get() + tileCursor));
      CUDA_CHECK(cudaGetLastError());
    }
  }
};

// ---------------------------------------------------------------------------
// Host coordinator for --mgpu-compact N
// ---------------------------------------------------------------------------
class MgpuCompactGrower final : public Grower {
public:
  MgpuCompactGrower(const Dataset &train, const Options &options, ThreadPool &pool,
                    GpuSetupTimings &setupTimings)
      : train_(train), options_(options), pool_(pool), rows_(train.rowCount),
        features_(train.featureCount()), classCount_(static_cast<int>(train.classCount())),
        codec_(makeEntryCodec(train.classCount(), train.rowCount)) {
    if (classCount_ > kMaxGpuClasses) {
      throw std::runtime_error("The GPU backend supports at most 64 classes.");
    }
    if (features_ > 65535) {
      throw std::runtime_error("The GPU backend supports at most 65535 features.");
    }
    setup(setupTimings);
  }

  Tree grow(const SplitRules &rules, GrowTimings &timings, DistinctValues *distinct,
            RowLeaves *leafOfRow) override {
    if (grown_) {
      throw std::logic_error("MgpuCompactGrower: grows one tree");
    }
    grown_ = true;
    for (auto &sh : shards_) {
      sh->params.minGap = rules.minValueGap();
      sh->params.criterion = rules.criterion();
    }

    Tree tree;
    tree.featureNames = train_.featureNames;
    tree.classNames = train_.classNames;

    ScopedTimer buildTimer(timings.buildSeconds);
    NodeStore store(train_.classCount(), 2 * rows_);
    const bool recordLeaves = leafOfRow != nullptr;
    if (leafOfRow) {
      leafOfRow->ids.assign(rows_, UINT32_MAX);
      leafOfRow->map.clear();
    }

    std::vector<std::uint32_t> allFeatures(features_);
    std::iota(allFeatures.begin(), allFeatures.end(), 0u);
    MgpuLevelNode root{store.add(hostRootCounts_.data()), 0, static_cast<std::uint32_t>(rows_), 0,
                       std::move(allFeatures)};

    if (rules.isTerminal(store.counts(root.node), root.count, 0)) {
      if (leafOfRow) {
        std::fill(leafOfRow->ids.begin(), leafOfRow->ids.end(), root.node);
      }
      store.toTree(tree, &pool_, leafOfRow);
      if (distinct) {
        buildTreeDistinctFromHost(train_, tree, pool_, *distinct);
      }
      return tree;
    }

    std::vector<MgpuLevelNode> level;
    level.push_back(std::move(root));

    const std::size_t G = shards_.size();
    const std::size_t classes = static_cast<std::size_t>(classCount_);
    const std::size_t bitmapWords = rows_ / 32 + 1;
    PinnedBuffer<std::uint32_t> mergedGoesLeft;
    mergedGoesLeft.resize(bitmapWords);

    for (int depth = 0; !level.empty(); ++depth) {
      const bool segWarps = globalSegmentWarps(level);

      runParallelIndices(G, [&](std::size_t g) {
        CompactShard &sh = *shards_[g];
        pinThreadToCpus(sh.info.cpus);
        sh.sortAndSweepLevel(level, segWarps, rules, store);
      });

      // Merge per-shard results in global (node, feature) order.
      const std::size_t nodeCount = level.size();
      std::vector<std::size_t> firstSeg(nodeCount + 1, 0);
      for (std::size_t n = 0; n < nodeCount; ++n) {
        firstSeg[n + 1] = firstSeg[n] + level[n].features.size();
      }
      const std::size_t totalSegs = firstSeg[nodeCount];
      std::vector<std::uint32_t> segFeature(totalSegs);
      std::vector<CutCandidate> best(totalSegs);
      std::vector<std::uint32_t> lefts(totalSegs * classes, 0);
      std::vector<std::uint8_t> constant(totalSegs, 1);

      for (std::size_t n = 0; n < nodeCount; ++n) {
        for (std::size_t s = firstSeg[n]; s < firstSeg[n + 1]; ++s) {
          segFeature[s] = level[n].features[s - firstSeg[n]];
        }
      }
      for (std::size_t g = 0; g < G; ++g) {
        const CompactShard &sh = *shards_[g];
        for (std::size_t i = 0; i < sh.hSegNode.size(); ++i) {
          const std::size_t n = sh.hSegNode[i];
          const std::uint32_t f = sh.hSegFeature[i];
          const auto beginIt = segFeature.begin() + static_cast<std::ptrdiff_t>(firstSeg[n]);
          const auto endIt = segFeature.begin() + static_cast<std::ptrdiff_t>(firstSeg[n + 1]);
          const auto it = std::lower_bound(beginIt, endIt, f);
          const std::size_t gs = static_cast<std::size_t>(it - segFeature.begin());
          best[gs] = sh.hBest[i];
          constant[gs] = sh.hConstant[i];
          std::copy_n(sh.hLefts.data() + i * classes, classes, lefts.data() + gs * classes);
        }
      }

      GlobalSplitResult split =
          splitNodesGlobal(level, firstSeg, segFeature, best, lefts, constant, features_,
                           classCount_, rules, store, recordLeaves, pool_);

      const bool needHostSync = G > 1;
      std::vector<char> marked(G, 0);
      runParallelIndices(G, [&](std::size_t g) {
        CompactShard &sh = *shards_[g];
        pinThreadToCpus(sh.info.cpus);
        bool anyMark = false;
        sh.markAndParentLeaves(level, split, /*isDevice0=*/g == 0, needHostSync, anyMark);
        marked[g] = anyMark ? 1 : 0;
      });
      const bool anyMarked = std::any_of(marked.begin(), marked.end(), [](char v) { return v != 0; });

      const PinnedBuffer<std::uint32_t> *uploadBitmap = nullptr;
      if (needHostSync && anyMarked) {
        // Ensure all previous-level async uploads from mergedGoesLeft completed.
        for (std::size_t g = 0; g < G; ++g) {
          if (shards_[g]->bitmapUploadPending) {
            CUDA_CHECK(cudaSetDevice(shards_[g]->info.device));
            CUDA_CHECK(cudaEventSynchronize(shards_[g]->bitmapUploaded));
            shards_[g]->bitmapUploadPending = false;
          }
        }
        std::fill_n(mergedGoesLeft.data(), bitmapWords, 0u);
        for (std::size_t g = 0; g < G; ++g) {
          if (shards_[g]->ownedWinnerThisLevel) {
            const std::uint32_t *src = shards_[g]->hostGoesLeftPos.data();
            std::uint32_t *dst = mergedGoesLeft.data();
            for (std::size_t w = 0; w < bitmapWords; ++w) {
              dst[w] |= src[w];
            }
          }
        }
        uploadBitmap = &mergedGoesLeft;
      }

      if (recordLeaves && anyMarked) {
        shards_[0]->recordChildLeaves(uploadBitmap, level, split, store);
      }

      if (!split.anyPartition) {
        break;
      }

      runParallelIndices(G, [&](std::size_t g) {
        CompactShard &sh = *shards_[g];
        pinThreadToCpus(sh.info.cpus);
        // GPU 0 already uploaded `uploadBitmap` in recordChildLeaves() if recordLeaves is true.
        const PinnedBuffer<std::uint32_t> *bm = (g == 0 && recordLeaves) ? nullptr : uploadBitmap;
        sh.partitionLevel(bm, level, split);
      });

      level = std::move(split.next);
    }

    runParallelIndices(G, [&](std::size_t g) {
      CUDA_CHECK(cudaSetDevice(shards_[g]->info.device));
      CUDA_CHECK(cudaStreamSynchronize(shards_[g]->stream));
    });

    if (leafOfRow) {
      // GPU 0 recorded all leaves from rowMeta_.
      CompactShard &sh0 = *shards_[0];
      CUDA_CHECK(cudaSetDevice(sh0.info.device));
      downloadStagedDev(*sh0.stg, pool_, sh0.stream, leafOfRow->ids.data(), sh0.leafOfRow.get(),
                        rows_ * sizeof(std::uint32_t));
    }

    store.toTree(tree, &pool_, leafOfRow);
    if (distinct) {
      buildTreeDistinctFromHost(train_, tree, pool_, *distinct);
    }
    return tree;
  }

  std::span<std::byte> workspace() override {
    if (!workspace_) {
      workspace_.reset(new std::byte[features_ * rows_ * sizeof(Entry)]);
    }
    return {workspace_.get(), features_ * rows_ * sizeof(Entry)};
  }

private:
  void setup(GpuSetupTimings &timings) {
    const std::vector<MgpuDeviceInfo> devices = discoverMgpuDevices(options_.gpu.gpuCount);
    const ShardAssignment assign = assignFeaturesNumaAware(train_, devices);
    const std::size_t G = devices.size();
    const unsigned threads = threadCount(options_);
    const bool isCart = options_.algorithm == Algorithm::Cart;
    const bool isC45 = options_.algorithm == Algorithm::C45;
    const bool leaves = isC45 && options_.c45.prune;

    shards_.resize(G);
    for (std::size_t g = 0; g < G; ++g) {
      shards_[g] = std::make_unique<CompactShard>();
      shards_[g]->rows = rows_;
      shards_[g]->globalFeatures = features_;
      shards_[g]->classCount = classCount_;
      shards_[g]->codec = codec_;
      shards_[g]->isCart = isCart;
      shards_[g]->localFeatures = assign.shardFeatures[g];
    }

    {
      ScopedTimer timer(timings.buffersSeconds);
      runParallelIndices(G, [&](std::size_t g) { shards_[g]->initDevice(devices[g], threads); });
    }
    {
      ScopedTimer timer(timings.allocateSeconds);
      runParallelIndices(G, [&](std::size_t g) {
        pinThreadToCpus(devices[g].cpus);
        shards_[g]->allocate(leaves, /*allocateLeafArray=*/leaves && g == 0);
      });
    }
    const std::vector<double> logs = xlog2xTable();
    {
      ScopedTimer timer(timings.uploadSeconds);
      runParallelIndices(G, [&](std::size_t g) {
        pinThreadToCpus(devices[g].cpus);
        shards_[g]->uploadRaw(train_, pool_, logs, /*computeRootCounts=*/g == 0);
      });
    }
    hostRootCounts_ = shards_[0]->hostRootCounts;
    {
      ScopedTimer timer(timings.finishSeconds);
    }
  }

  const Dataset &train_;
  const Options &options_;
  ThreadPool &pool_;
  bool grown_ = false;
  std::size_t rows_ = 0;
  std::size_t features_ = 0;
  int classCount_ = 0;
  EntryCodec codec_;
  std::vector<std::unique_ptr<CompactShard>> shards_;
  std::vector<std::uint32_t> hostRootCounts_;
  std::unique_ptr<std::byte[]> workspace_;
};

} // namespace

} // namespace dt
