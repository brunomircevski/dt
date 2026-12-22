#pragma once

// Feature-sharded multi-GPU grower:
//   --mgpu N        (GpuMode::Shard):  all 8-byte presorted columns in pooled VRAM
//   --mgpu-stream N (GpuMode::Stream): pins what fits in VRAM, streams overflow
//                                      columns from immutable presorted hostSpill
//                                      with GPU bitmap replay (zero D2H after depth 0)
//
// Included only by mgpu_grower.cu after gpu_host.cuh, gpu_kernels.cuh, and
// mgpu_common.cuh.

#include "build/mgpu_common.cuh"

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace dt {

namespace {

// Place a feature's distinct values into the bounded GPU pool ONLY when its
// cardinality is small (<= maxPerFeature) and fits in the pool. High-cardinality
// features (e.g., SOREL continuous columns) skip the pool without overflow re-scans
// and are snapped on host only if they actually appear in the grown tree.
__global__ void placeSmallDistinctKernel(const int *counts, std::uint32_t feature,
                                         std::size_t maxPerFeature, std::size_t capacity,
                                         unsigned long long *used, unsigned long long *places) {
  const std::size_t count = static_cast<std::size_t>(counts[feature]);
  const unsigned long long start = *used;
  if (count <= maxPerFeature && start + count <= capacity) {
    places[feature] = start;
    *used = start + count;
  } else {
    places[feature] = kNotPlaced;
  }
}

struct PinnedHostSpill {
  Entry *ptr = nullptr;
  std::size_t bytes = 0;
  bool pinned = false;

  PinnedHostSpill() = default;
  PinnedHostSpill(const PinnedHostSpill &) = delete;
  PinnedHostSpill &operator=(const PinnedHostSpill &) = delete;
  ~PinnedHostSpill() { release(); }

  Entry *get() { return ptr; }
  const Entry *get() const { return ptr; }

  void allocate(std::size_t count, ThreadPool *touchPool) {
    release();
    if (count == 0) {
      return;
    }
    bytes = count * sizeof(Entry);
    constexpr std::size_t kHugeAlign = std::size_t{2} << 20;
    const std::size_t allocBytes = (bytes + kHugeAlign - 1) / kHugeAlign * kHugeAlign;
    void *mem = mmap(nullptr, allocBytes, PROT_READ | PROT_WRITE,
                     MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mem == MAP_FAILED) {
      throw std::bad_alloc();
    }
    ptr = static_cast<Entry *>(mem);
    bytes = allocBytes;
#if defined(__linux__) && defined(MADV_HUGEPAGE)
    (void)madvise(ptr, bytes, MADV_HUGEPAGE);
#endif
    // Parallel first-touch on 2 MiB stride so pages fault as local-NUMA huge pages
    // before cudaHostRegister locks them for direct 53 GB/s PCIe 5.0 DMA.
    const std::size_t hugePages = bytes / kHugeAlign;
    auto touch = [&](std::size_t i) {
      reinterpret_cast<volatile char *>(ptr)[i * kHugeAlign] = 0;
    };
    if (touchPool && hugePages >= 32) {
      touchPool->parallelFor(hugePages, touch);
    } else {
      for (std::size_t i = 0; i < hugePages; ++i) {
        touch(i);
      }
    }
    if (cudaHostRegister(ptr, bytes, cudaHostRegisterDefault) == cudaSuccess) {
      pinned = true;
    } else {
      (void)cudaGetLastError();
      pinned = false;
    }
  }

  void release() {
    if (ptr) {
      if (pinned) {
        (void)cudaHostUnregister(ptr);
        pinned = false;
      }
      munmap(ptr, bytes);
      ptr = nullptr;
      bytes = 0;
    }
  }
};

// One GPU's state in feature-sharded (--mgpu / --mgpu-stream) execution.
struct GpuShard {
  static constexpr std::size_t kSlotAlign = (std::size_t{64} << 10) / sizeof(Entry); // 64 KiB
  static constexpr std::size_t kSmallDistinctPoolBytes = std::size_t{16} << 20;      // 16 MiB
  static constexpr std::size_t kMaxSmallDistinct = 65536;

  MgpuDeviceInfo info;
  DeviceStaging *stg = nullptr;
  cudaStream_t stream = nullptr;
  cudaStream_t copyStream = nullptr;
  cudaStream_t d2hStream = nullptr;

  std::size_t rows = 0;
  std::size_t globalFeatures = 0;
  int classCount = 0;
  EntryCodec codec{};
  ScanParams params{};
  bool isCart = true;
  bool recordLeaves = false;

  // Features owned by this shard (strictly ascending global feature ids).
  // Indices [0, residentCount) live permanently in `columns`.
  // Indices [residentCount, localFeatures.size()) live in `hostSpill` (--mgpu-stream).
  std::vector<std::uint32_t> localFeatures;
  std::size_t residentCount = 0;
  std::size_t spilledCount = 0;

  // Masks indexed by global feature id for fast level filtering.
  std::vector<std::uint8_t> isLocalMask;
  std::vector<std::uint8_t> isResidentMask;
  std::vector<std::uint32_t> localOfGlobal; // global f -> index in localFeatures

  // Column buffer layout:
  //   Resident slots: [0, residentSlots)  where residentSlots = residentCount > 0 ? residentCount + 1 : 0
  //   Stream buffer 0: [streamBase[0], streamBase[0] + streamBufSlots)
  //   Stream buffer 1: [streamBase[1], streamBase[1] + streamBufSlots)
  // Each stream buffer holds `streamBatchCols` columns + 1 spare slot for partitionKernel.
  std::size_t slotEntries = 0;
  std::size_t residentSlots = 0;
  std::size_t streamBatchCols = 0;
  std::size_t streamBufSlots = 0;
  std::size_t streamBase[2] = {0, 0};
  std::size_t totalSlots = 0;

  DeviceArray<Entry> columns;
  std::vector<std::uint32_t> residentSlot; // [residentIdx] -> slot in [0, residentSlots)

  // Immutable presorted host spill storage (written once at depth 0, read-only
  // on depths 1..D-1 with GPU bitmap replay). 2 MiB THP + cudaHostRegister for direct DMA.
  PinnedHostSpill hostSpill;
  // Stored per-level goesLeft bitmaps on GPU for exact replay on depths 1..D-1.
  std::vector<std::unique_ptr<DeviceArray<std::uint32_t>>> replayGoesLeft;
  // Events synchronizing double-buffered H2D <-> Replay+Sweep overlap.
  cudaEvent_t h2dDone[2] = {};
  cudaEvent_t computeDone[2] = {};
  cudaEvent_t d2hDone[2] = {};

  // Presort / shared device buffers.
  DeviceArray<std::uint16_t> labels;
  DeviceArray<double> logTable;
  DeviceArray<unsigned char> sortTemp;
  std::size_t sortTempBytes = 0;
  DeviceArray<std::uint32_t> rootCounts;
  std::vector<std::uint32_t> hostRootCounts;

  // Bounded small-cardinality C4.5 distinct pool (<= 16 MiB, zero overflow re-scans).
  DeviceArray<std::uint32_t> distinctPool;
  std::size_t distinctPoolCap = 0;
  DeviceArray<int> distinctCounts;
  DeviceArray<unsigned long long> distinctPlaces;
  std::vector<std::vector<float>> smallDistinct; // [localIdx] -> sorted distinct floats if placed

  // Level buffers (resident).
  DeviceArray<std::uint32_t> goesLeft;
  PinnedBuffer<std::uint32_t> hostGoesLeft;
  bool ownedWinnerThisLevel = false;

  DeviceArray<Segment> segments;
  DeviceArray<std::uint32_t> tileSegment;
  DeviceArray<std::uint8_t> constant;
  DeviceArray<std::uint32_t> tileHist;
  DeviceArray<std::uint32_t> tileTries;
  DeviceArray<std::uint32_t> nodeCounts;
  DeviceArray<NodeDesc> nodes;
  DeviceArray<BestCut> tileBest;
  DeviceArray<PartitionUnit> partitionUnits;
  DeviceArray<double> tileUpper;
  DeviceArray<double> tileLower;
  DeviceArray<double> segmentLower;
  DeviceArray<unsigned long long> nodeLower;
  DeviceArray<TileState<true>> tileStates;
  DeviceArray<PartitionTarget> partitionTargets;
  DeviceArray<PartitionMove> partitionMoves;
  DeviceArray<CutCandidate> segmentBest;
  DeviceArray<std::uint32_t> segmentLeft;
  DeviceArray<LeafJob> leafJobsDev;
  DeviceArray<std::uint32_t> leafOfRow;

  // Separate level buffers for streamed batches so resident tileHist/tileTries
  // from partition(d-1) are never overwritten while streaming spilled batches.
  DeviceArray<Segment> sSegments;
  DeviceArray<std::uint32_t> sTileSegment;
  DeviceArray<std::uint8_t> sConstant;
  DeviceArray<std::uint32_t> sTileHist;
  DeviceArray<std::uint32_t> sTileTries;
  DeviceArray<std::uint32_t> sNextTileHist;
  DeviceArray<std::uint32_t> sNextTileTries;
  DeviceArray<std::uint32_t> sNodeCounts;
  DeviceArray<NodeDesc> sNodes;
  DeviceArray<BestCut> sTileBest;
  DeviceArray<PartitionUnit> sPartitionUnits;
  DeviceArray<double> sTileUpper;
  DeviceArray<double> sTileLower;
  DeviceArray<double> sSegmentLower;
  DeviceArray<unsigned long long> sNodeLower;
  DeviceArray<TileState<true>> sTileStates;
  DeviceArray<PartitionTarget> sPartitionTargets;
  DeviceArray<PartitionMove> sPartitionMoves;
  DeviceArray<CutCandidate> sSegmentBest;
  DeviceArray<std::uint32_t> sSegmentLeft;

  // Host pinned buffers for resident level planning and cut downloads.
  PinnedBuffer<Segment> hSegments;
  PinnedBuffer<std::uint32_t> hTileSegment;
  PinnedBuffer<NodeDesc> hNodes;
  PinnedBuffer<NodeDesc> hPartNodes;
  PinnedBuffer<std::uint32_t> hMarkTiles; // markGoesLeftKernel's tiles
  DeviceArray<std::uint32_t> markTilesDev;
  PinnedBuffer<std::uint32_t> hNodeCounts;
  PinnedBuffer<PartitionUnit> hUnits;
  PinnedBuffer<PartitionTarget> hTargets;
  PinnedBuffer<PartitionMove> hMoves;
  PinnedBuffer<CutCandidate> hBest;
  PinnedBuffer<std::uint32_t> hLefts;
  PinnedBuffer<std::uint8_t> hConstant;
  std::vector<std::size_t> hFirstSeg;
  std::uint32_t hTiles = 0;
  std::uint32_t hSmallCount = 0;
  bool histogramReady = false;

  // Host buffers for streamed batch downloads (accumulated per level).
  std::vector<CutCandidate> hSpillBest;
  std::vector<std::uint32_t> hSpillLefts;
  std::vector<std::uint8_t> hSpillConstant;
  std::vector<std::uint32_t> hSpillSegNode;
  std::vector<std::uint32_t> hSpillSegFeature;

  ~GpuShard() { releaseAll(); }

  void releaseAll() {
    if (info.device < 0) {
      return;
    }
    if (cudaSetDevice(info.device) != cudaSuccess) {
      (void)cudaGetLastError();
      return;
    }
    columns.release();
    hostSpill.release();
    for (auto &bm : replayGoesLeft) {
      bm->release();
    }
    replayGoesLeft.clear();
    labels.release();
    logTable.release();
    sortTemp.release();
    rootCounts.release();
    distinctPool.release();
    distinctCounts.release();
    distinctPlaces.release();
    goesLeft.release();
    segments.release();
    tileSegment.release();
    constant.release();
    tileHist.release();
    tileTries.release();
    nodeCounts.release();
    nodes.release();
    tileBest.release();
    partitionUnits.release();
    tileUpper.release();
    tileLower.release();
    segmentLower.release();
    nodeLower.release();
    tileStates.release();
    partitionTargets.release();
    partitionMoves.release();
    segmentBest.release();
    segmentLeft.release();
    leafJobsDev.release();
    leafOfRow.release();

    sSegments.release();
    sTileSegment.release();
    sConstant.release();
    sTileHist.release();
    sTileTries.release();
    sNextTileHist.release();
    sNextTileTries.release();
    sNodeCounts.release();
    sNodes.release();
    sTileBest.release();
    sPartitionUnits.release();
    sTileUpper.release();
    sTileLower.release();
    sSegmentLower.release();
    sNodeLower.release();
    sTileStates.release();
    sPartitionTargets.release();
    sPartitionMoves.release();
    sSegmentBest.release();
    sSegmentLeft.release();

    for (int i = 0; i < 2; ++i) {
      if (h2dDone[i]) {
        cudaEventDestroy(h2dDone[i]);
        h2dDone[i] = nullptr;
      }
      if (computeDone[i]) {
        cudaEventDestroy(computeDone[i]);
        computeDone[i] = nullptr;
      }
      if (d2hDone[i]) {
        cudaEventDestroy(d2hDone[i]);
        d2hDone[i] = nullptr;
      }
    }
    if (d2hStream) {
      cudaStreamDestroy(d2hStream);
      d2hStream = nullptr;
    }
    if (copyStream) {
      cudaStreamDestroy(copyStream);
      copyStream = nullptr;
    }
    if (stream) {
      cudaStreamDestroy(stream);
      stream = nullptr;
    }
  }

  std::size_t residentBase(std::uint32_t globalFeature) const {
    return std::size_t{residentSlot[localOfGlobal[globalFeature]]} * slotEntries;
  }

  void initDevice(const MgpuDeviceInfo &devInfo, unsigned threads) {
    info = devInfo;
    pinThreadToCpus(info.cpus);
    CUDA_CHECK(cudaSetDevice(info.device));
    CUDA_CHECK(cudaFree(nullptr));
    stg = &deviceStaging(info.device);
    stg->prepare(info, threads);
    CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&copyStream, cudaStreamNonBlocking));
    CUDA_CHECK(cudaStreamCreateWithFlags(&d2hStream, cudaStreamNonBlocking));
    for (int i = 0; i < 2; ++i) {
      CUDA_CHECK(cudaEventCreateWithFlags(&h2dDone[i], cudaEventDisableTiming));
      CUDA_CHECK(cudaEventCreateWithFlags(&computeDone[i], cudaEventDisableTiming));
      CUDA_CHECK(cudaEventCreateWithFlags(&d2hDone[i], cudaEventDisableTiming));
    }
    cudaMemPool_t memPool = nullptr;
    CUDA_CHECK(cudaDeviceGetDefaultMemPool(&memPool, info.device));
    std::uint64_t keep = UINT64_MAX;
    CUDA_CHECK(cudaMemPoolSetAttribute(memPool, cudaMemPoolAttrReleaseThreshold, &keep));
  }

  void allocate(bool allowStream, bool isC45, bool leaves) {
    CUDA_CHECK(cudaSetDevice(info.device));
    recordLeaves = leaves;
    isLocalMask.assign(globalFeatures, 0);
    isResidentMask.assign(globalFeatures, 0);
    localOfGlobal.assign(globalFeatures, 0);
    for (std::size_t i = 0; i < localFeatures.size(); ++i) {
      isLocalMask[localFeatures[i]] = 1;
      localOfGlobal[localFeatures[i]] = static_cast<std::uint32_t>(i);
    }

    slotEntries = (rows + kSlotAlign - 1) / kSlotAlign * kSlotAlign;
    const std::size_t slotBytes = slotEntries * sizeof(Entry);

    std::size_t freeBytes = 0;
    std::size_t totalBytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&freeBytes, &totalBytes));

    // Query CUB scratch sizes once.
    std::size_t tempBytes = 0;
    cub::DoubleBuffer<Entry> dummyBuf(nullptr, nullptr);
    CUDA_CHECK(cub::DeviceRadixSort::SortKeys(nullptr, tempBytes, dummyBuf,
                                              static_cast<int>(rows), EntryValue{}, 0, 32, stream));
    std::size_t uniqueBytes = 0;
    if (isC45) {
      CUDA_CHECK(cub::DeviceSelect::Unique(
          nullptr, uniqueBytes,
          thrust::make_transform_iterator(static_cast<Entry *>(nullptr), ValueBits{}),
          static_cast<std::uint32_t *>(nullptr), static_cast<int *>(nullptr),
          static_cast<int>(rows), stream));
    }
    sortTempBytes = tempBytes;
    const std::size_t maxTempBytes = std::max(tempBytes, uniqueBytes);

    // Non-column device overhead: labels, goesLeft, sortTemp, small distinct pool, leaves,
    // plus headroom for per-level tile/segment buffers.
    const std::size_t distinctBytes = isC45 ? kSmallDistinctPoolBytes : 0;
    const std::size_t fixedBytes =
        rows * sizeof(std::uint16_t) + (rows / 32 + 1) * sizeof(std::uint32_t) + maxTempBytes +
        distinctBytes + (leaves ? rows * sizeof(std::uint32_t) : 0);
    // Level metadata headroom: ~112 B per 2048 entries per active feature + margin
    // (1 GiB for streaming mode to cover replay bitmaps, spilled batch scratch, and pool growth).
    const std::size_t marginBytes = allowStream ? (1024ull << 20) : (256ull << 20);
    const std::size_t estLevelBytes =
        localFeatures.size() * ((rows + kTile - 1) / kTile) *
            (static_cast<std::size_t>(classCount) * 8 + 96) +
        marginBytes;
    const std::size_t overhead = fixedBytes + std::min(estLevelBytes, freeBytes / 6);

    const std::size_t envCapMiB = allowStream ? envSize("DT_MGPU_VRAM_MIB", 0) : 0;
    const std::size_t envResident = allowStream ? envSize("DT_MGPU_RESIDENT_COLS", ~std::size_t{0}) : ~std::size_t{0};
    std::size_t usableBytes = freeBytes > overhead ? freeBytes - overhead : 0;
    if (envCapMiB > 0) {
      usableBytes = std::min(usableBytes, envCapMiB << 20);
    }

    const std::size_t neededAllSlots = localFeatures.empty() ? 0 : (localFeatures.size() + 1);
    const std::size_t neededAllBytes = neededAllSlots * slotBytes;

    if (!allowStream) {
      if (neededAllBytes > usableBytes && (neededAllBytes + fixedBytes + (64ull << 20)) > freeBytes) {
        throw std::runtime_error(
            "Not enough GPU memory on GPU " + std::to_string(info.device) + ": need about " +
            std::to_string((neededAllBytes + fixedBytes + (64ull << 20)) >> 20) + " MiB, " +
            std::to_string(freeBytes >> 20) +
            " MiB free. Use --mgpu-stream, --mgpu-compact, or more GPUs.");
      }
      residentCount = localFeatures.size();
      spilledCount = 0;
      residentSlots = neededAllSlots;
      streamBatchCols = 0;
      streamBufSlots = 0;
      totalSlots = residentSlots;
    } else {
      const std::size_t maxSlots = slotBytes > 0 ? usableBytes / slotBytes : 0;
      const bool forcedSpill = envResident < localFeatures.size();
      if (!forcedSpill && neededAllSlots <= maxSlots) {
        // Fits completely in VRAM: zero spillover, identical to --mgpu!
        residentCount = localFeatures.size();
        spilledCount = 0;
        residentSlots = neededAllSlots;
        streamBatchCols = 0;
        streamBufSlots = 0;
        totalSlots = residentSlots;
      } else {
        // Out-of-core streaming: reserve two double-buffered stream windows (or
        // at minimum 2 slots for batchCols=1) and pack the rest with resident columns.
        if (maxSlots < 2 && (2 * slotBytes + fixedBytes + (64ull << 20)) > freeBytes) {
          throw std::runtime_error("Not enough GPU memory on GPU " +
                                   std::to_string(info.device) +
                                   " even for 1 streamed column.");
        }
        const std::size_t effectiveSlots = std::max<std::size_t>(maxSlots, 2);
        // Target ~1 GiB per stream buffer (at least 1 col, up to 32 cols) so double-buffered
        // direct DMA keeps the PCIe link saturated while leaving more VRAM for resident columns.
        const std::size_t targetBatch =
            std::clamp<std::size_t>((std::size_t{1} << 30) / std::max<std::size_t>(1, slotBytes),
                                    1, 32);
        streamBatchCols = std::min(targetBatch, localFeatures.size());
        // Shrink batch size if needed so 2 * (batch + 1) leaves room for resident cols.
        while (streamBatchCols > 1 && 2 * (streamBatchCols + 1) > effectiveSlots / 4) {
          streamBatchCols /= 2;
        }
        // Double buffer if we have room for 2 * (batch + 1); otherwise single-buffered (batch + 1).
        const bool canDouble = effectiveSlots >= 2 * (streamBatchCols + 1);
        streamBufSlots = streamBatchCols + 1;
        const std::size_t totalStreamSlots = canDouble ? 2 * streamBufSlots : streamBufSlots;
        const std::size_t availForResident =
            effectiveSlots > totalStreamSlots ? effectiveSlots - totalStreamSlots : 0;
        residentCount = availForResident >= 2 ? std::min(localFeatures.size(), availForResident - 1) : 0;
        if (forcedSpill) {
          residentCount = std::min(residentCount, envResident);
        }
        spilledCount = localFeatures.size() - residentCount;
        // Clamp batchCols to spilledCount.
        if (spilledCount > 0 && streamBatchCols > spilledCount) {
          streamBatchCols = spilledCount;
          streamBufSlots = streamBatchCols + 1;
        }
        residentSlots = residentCount > 0 ? residentCount + 1 : 0;
        streamBase[0] = residentSlots;
        streamBase[1] = canDouble ? residentSlots + streamBufSlots : residentSlots;
        totalSlots = residentSlots + (canDouble ? 2 * streamBufSlots : streamBufSlots);
        stg->prepareD2h();
      }
    }

    for (std::size_t i = 0; i < residentCount; ++i) {
      isResidentMask[localFeatures[i]] = 1;
    }

    if (totalSlots > 0) {
      columns.reserve(totalSlots * slotEntries);
    }
    labels.reserve(rows);
    goesLeft.reserve(rows / 32 + 1);
    hostGoesLeft.resize(rows / 32 + 1);
    sortTemp.reserve(maxTempBytes);
    if (isC45 && residentCount > 0) {
      distinctPoolCap = kSmallDistinctPoolBytes / sizeof(std::uint32_t);
      distinctPool.reserve(distinctPoolCap);
      distinctCounts.reserve(residentCount);
      distinctPlaces.reserve(residentCount + 1);
    }
    if (leaves) {
      leafOfRow.reserve(rows);
      CUDA_CHECK(cudaMemsetAsync(leafOfRow.get(), 0xff, rows * sizeof(std::uint32_t), stream));
    }
    if (spilledCount > 0) {
      hostSpill.allocate(spilledCount * rows, stg->copiers);
    }
  }

  // Upload labels and log table, then upload and presort the resident features
  // into the resident slots [0, residentCount + 1).
  void uploadAndPresortResident(const Dataset &train, ThreadPool &fallbackPool,
                                const std::vector<double> &logs, bool computeRootCounts,
                                bool extractSmallDistinct) {
    CUDA_CHECK(cudaSetDevice(info.device));
    // Labels & log table.
    uploadStagedDev(*stg, fallbackPool, stream, labels.get(), train.labels.data(),
                    rows * sizeof(std::uint16_t));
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

    if (residentCount == 0) {
      CUDA_CHECK(cudaStreamSynchronize(stream));
      return;
    }

    if (extractSmallDistinct) {
      CUDA_CHECK(cudaMemsetAsync(distinctPlaces.get() + residentCount, 0,
                                 sizeof(unsigned long long), stream));
    }

    // The raw values are uploaded into the tail of the resident slots on
    // copyStream, overlapping the presort on stream.
    const std::size_t rawStartFloats = 2 * residentSlots * slotEntries - residentCount * rows;
    float *rawBase = reinterpret_cast<float *>(columns.get()) + rawStartFloats;
    std::vector<bool> taken(residentSlots, false);
    residentSlot.assign(residentCount, 0);

    // Whether slot s overlaps the raw values of the features from firstRaw on.
    auto holdsRaw = [&](std::size_t s, std::size_t firstRaw) {
      return firstRaw < residentCount &&
             2 * (s + 1) * slotEntries > rawStartFloats + firstRaw * rows;
    };
    auto freeSlot = [&](std::size_t firstRaw, std::size_t other) {
      for (std::size_t s = 0; s < residentSlots; ++s) {
        if (!taken[s] && s != other && !holdsRaw(s, firstRaw)) {
          return s;
        }
      }
      throw std::logic_error("GpuShard: no free resident slot for presort");
    };

    for (std::size_t idx = 0; idx < residentCount; ++idx) {
      const std::uint32_t f = localFeatures[idx];
      const float *hostCol = train.values.data() + static_cast<std::size_t>(f) * rows;
      cudaEvent_t done = uploadStagedDev(*stg, fallbackPool, copyStream, rawBase + idx * rows,
                                         hostCol, rows * sizeof(float), /*syncAtEnd=*/false);
      if (done) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, done, 0));
      }
      const std::size_t first = freeSlot(idx, residentSlots);
      const std::size_t second = freeSlot(idx + 1, first);
      Entry *a = columns.get() + first * slotEntries;
      Entry *b = columns.get() + second * slotEntries;
      gatherKernel<<<static_cast<unsigned>((rows + 255) / 256), 256, 0, stream>>>(
          rawBase + idx * rows, static_cast<std::uint32_t>(rows), labels.get(), codec, a);
      CUDA_CHECK(cudaGetLastError());
      cub::DoubleBuffer<Entry> buffers(a, b);
      std::size_t tempBytes = sortTempBytes;
      CUDA_CHECK(cub::DeviceRadixSort::SortKeys(sortTemp.get(), tempBytes, buffers,
                                                static_cast<int>(rows), EntryValue{}, 0, 32,
                                                stream));
      const bool inFirst = buffers.Current() == a;
      const std::size_t chosen = inFirst ? first : second;
      residentSlot[idx] = static_cast<std::uint32_t>(chosen);
      taken[chosen] = true;

      if (extractSmallDistinct) {
        const auto bits = thrust::make_transform_iterator(buffers.Current(), ValueBits{});
        auto *unique = reinterpret_cast<std::uint32_t *>(inFirst ? b : a);
        std::size_t uBytes = sortTemp.capacity();
        CUDA_CHECK(cub::DeviceSelect::Unique(sortTemp.get(), uBytes, bits, unique,
                                             distinctCounts.get() + idx, static_cast<int>(rows),
                                             stream));
        placeSmallDistinctKernel<<<1, 1, 0, stream>>>(
            distinctCounts.get(), static_cast<std::uint32_t>(idx), kMaxSmallDistinct,
            distinctPoolCap, distinctPlaces.get() + residentCount, distinctPlaces.get());
        const unsigned blocks = static_cast<unsigned>(
            (std::min<std::size_t>(rows, kMaxSmallDistinct) + 255) / 256);
        copyDistinctKernel<<<blocks, 256, 0, stream>>>(
            unique, distinctCounts.get(), static_cast<std::uint32_t>(idx), distinctPlaces.get(),
            distinctPool.get());
        CUDA_CHECK(cudaGetLastError());
      }
    }
    CUDA_CHECK(cudaStreamSynchronize(copyStream));
    if (extractSmallDistinct) {
      std::vector<int> counts(residentCount, 0);
      std::vector<unsigned long long> places(residentCount + 1, kNotPlaced);
      CUDA_CHECK(cudaMemcpyAsync(counts.data(), distinctCounts.get(), residentCount * sizeof(int),
                                 cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(places.data(), distinctPlaces.get(),
                                 (residentCount + 1) * sizeof(unsigned long long),
                                 cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));
      const std::size_t totalPlaced = static_cast<std::size_t>(places[residentCount]);
      smallDistinct.assign(residentCount, {});
      if (totalPlaced > 0) {
        std::vector<float> poolHost(totalPlaced);
        downloadStagedDev(*stg, fallbackPool, stream, poolHost.data(), distinctPool.get(),
                          totalPlaced * sizeof(float));
        for (std::size_t i = 0; i < residentCount; ++i) {
          if (places[i] != kNotPlaced && counts[i] > 0) {
            const std::size_t len = static_cast<std::size_t>(counts[i]);
            smallDistinct[i].assign(poolHost.data() + places[i], poolHost.data() + places[i] + len);
          }
        }
      }
      distinctPool.release();
      distinctCounts.release();
      distinctPlaces.release();
      distinctPoolCap = 0;
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }

  // Helper: upload a PinnedBuffer to a DeviceArray on `s`.
  template <typename T>
  static void uploadPinned(cudaStream_t s, DeviceArray<T> &target, const PinnedBuffer<T> &src) {
    if (src.empty()) {
      return;
    }
    target.reserve(src.size(), s);
    src.copyRanges(src.size() * sizeof(T), [&](std::size_t offset, std::size_t bytes) {
      CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<char *>(target.get()) + offset,
                                 reinterpret_cast<const char *>(src.data()) + offset, bytes,
                                 cudaMemcpyHostToDevice, s));
    });
  }

  template <typename T>
  static void downloadPinned(cudaStream_t s, PinnedBuffer<T> &target, const DeviceArray<T> &src,
                             std::size_t count, bool wait = true) {
    target.resize(count);
    if (count > 0) {
      target.copyRanges(count * sizeof(T), [&](std::size_t offset, std::size_t bytes) {
        CUDA_CHECK(cudaMemcpyAsync(reinterpret_cast<char *>(target.data()) + offset,
                                   reinterpret_cast<const char *>(src.get()) + offset, bytes,
                                   cudaMemcpyDeviceToHost, s));
      });
    }
    if (wait) {
      CUDA_CHECK(cudaStreamSynchronize(s));
    }
  }

  // -------------------------------------------------------------------------
  // Resident level: plan + sweep (steps 0-4)
  // -------------------------------------------------------------------------
  void sweepResidentLevel(const std::vector<MgpuLevelNode> &globalLevel, bool segWarps,
                          const SplitRules &rules, NodeStore &store) {
    CUDA_CHECK(cudaSetDevice(info.device));
    const std::vector<MgpuLevelNode> localLevel = filterLevelFeatures(globalLevel, isResidentMask);
    const std::size_t nodeCount = localLevel.size();
    const std::size_t classes = static_cast<std::size_t>(classCount);

    hFirstSeg.resize(nodeCount + 1);
    std::vector<std::uint32_t> firstTile;
    const std::uint32_t largeTiles = tileOrderMgpu(localLevel, firstTile);
    std::vector<std::uint32_t> firstUnit(nodeCount + 1);
    std::size_t segTotal = 0;
    std::size_t unitTotal = 0;
    for (std::size_t n = 0; n < nodeCount; ++n) {
      hFirstSeg[n] = segTotal;
      segTotal += localLevel[n].features.size();
      firstUnit[n] = unitTotal;
      if (localLevel[n].count <= kSmallTile && !localLevel[n].features.empty()) {
        unitTotal += (localLevel[n].features.size() + kWarps - 1) / kWarps;
      }
    }
    hFirstSeg[nodeCount] = segTotal;
    const std::uint32_t tiles = firstTile[nodeCount];
    hTiles = tiles;
    hSmallCount = tiles - largeTiles;

    hSegments.resize(segTotal);
    hTileSegment.resize(tiles);
    hNodes.resize(nodeCount);
    hNodeCounts.resize(nodeCount * classes);
    hUnits.resize(unitTotal);

    for (std::size_t n = 0; n < nodeCount; ++n) {
      const MgpuLevelNode &node = localLevel[n];
      const std::uint32_t tilesPerSeg = (node.count + kTile - 1) / kTile;
      std::size_t segIdx = hFirstSeg[n];
      std::uint32_t tile = firstTile[n];
      for (const std::uint32_t f : node.features) {
        hSegments[segIdx] = {residentBase(f) + node.begin, node.count,
                             static_cast<std::uint32_t>(n), f, tile, tilesPerSeg};
        std::fill_n(hTileSegment.data() + tile, tilesPerSeg, static_cast<std::uint32_t>(segIdx));
        ++segIdx;
        tile += tilesPerSeg;
      }
      if (node.count <= kSmallTile && !node.features.empty()) {
        PartitionUnit *u = hUnits.data() + firstUnit[n];
        for (std::uint32_t done = 0; done < tile - firstTile[n]; done += kWarps) {
          *u++ = {firstTile[n] + done,
                  std::min<std::uint32_t>(kWarps, tile - firstTile[n] - done)};
        }
      }
      const std::uint32_t *counts = store.counts(node.node);
      std::copy_n(counts, classes, hNodeCounts.data() + n * classes);
      NodeDesc &desc = hNodes[n];
      desc = NodeDesc{};
      desc.count = node.count;
      desc.minChild = rules.minChildRows(node.count);
      desc.parentWeighted =
          weightedImpurity(counts, classCount, node.count, rules.criterion(), rules.logTable());
    }

    if (segTotal == 0) {
      hBest.resize(0);
      hConstant.resize(0);
      hLefts.resize(0);
      histogramReady = false;
      return;
    }

    uploadPinned(stream, segments, hSegments);
    uploadPinned(stream, tileSegment, hTileSegment);
    uploadPinned(stream, nodes, hNodes);
    uploadPinned(stream, nodeCounts, hNodeCounts);
    if (unitTotal > 0) {
      uploadPinned(stream, partitionUnits, hUnits);
    }

    constant.reserve(segTotal, stream);
    tileHist.reserve(static_cast<std::size_t>(tiles) * classes, stream);
    tileBest.reserve(tiles, stream);
    tileTries.reserve(tiles, stream);
    tileUpper.reserve(tiles, stream);
    tileLower.reserve(tiles, stream);
    segmentLower.reserve(segTotal, stream);
    if (isCart) {
      nodeLower.reserve(nodeCount, stream);
    }
    tileStates.reserve(static_cast<std::size_t>(tiles) + 2, stream);
    segmentBest.reserve(segTotal, stream);
    segmentLeft.reserve(segTotal * classes, stream);

    segmentConstantKernel<<<static_cast<unsigned>((segTotal + 255) / 256), 256, 0, stream>>>(
        columns.get(), segments.get(), segTotal, params.minGap, constant.get());
    CUDA_CHECK(cudaGetLastError());

    if (!histogramReady) {
      dispatchHistogramStream(classCount, stream, columns.get(), segments.get(), tileSegment.get(),
                              constant.get(), nodes.get(), params, tileHist.get(), tileTries.get(),
                              tiles);
    }
    histogramReady = false;

    const std::uint32_t segCount32 = static_cast<std::uint32_t>(segTotal);
    (segWarps ? segmentPrefixKernel<true> : segmentPrefixKernel<false>)<<<
        static_cast<unsigned>(segWarps ? (segCount32 + kWarps - 1) / kWarps : segCount32), kThreads,
        0, stream>>>(tileHist.get(), classCount, segments.get(), constant.get(), segCount32);
    CUDA_CHECK(cudaGetLastError());

    dispatchScansStream(classCount, stream, columns.get(), segments.get(), tileSegment.get(),
                        constant.get(), nodes.get(), params, tileHist.get(), nodeCounts.get(),
                        tileUpper.get(),
                        tileLower.get(),
                        segmentLower.get(),
                        isCart ? nodeLower.get() : nullptr, tileBest.get(),
                        tileTries.get(), segmentBest.get(), segmentLeft.get(), tiles, hSmallCount,
                        segCount32, nodeCount, segWarps, isCart);

    downloadPinned(stream, hBest, segmentBest, segTotal, false);
    downloadPinned(stream, hConstant, constant, segTotal, false);
    downloadPinned(stream, hLefts, segmentLeft, segTotal * classes, true);
  }

  // -------------------------------------------------------------------------
  // Streamed features (--mgpu-stream):
  //   depth == 0: raw H2D -> presort (+ distinct) -> sweep(0) -> D2H to hostSpill
  //   depth > 0:  H2D from hostSpill -> fused Partition(d-1) + Sweep(d) -> D2H
  // -------------------------------------------------------------------------
  void sweepSpilledDepth0(const Dataset &train, ThreadPool &fallbackPool,
                          const std::vector<MgpuLevelNode> &globalLevel, bool segWarps,
                          const SplitRules &rules, NodeStore &store, bool skipD2h) {
    hSpillBest.clear();
    hSpillLefts.clear();
    hSpillConstant.clear();
    hSpillSegNode.clear();
    hSpillSegFeature.clear();
    if (spilledCount == 0) {
      return;
    }
    CUDA_CHECK(cudaSetDevice(info.device));
    const MgpuLevelNode &root = globalLevel[0];
    const std::size_t classes = static_cast<std::size_t>(classCount);
    const std::uint32_t tilesPerSeg = (root.count + kTile - 1) / kTile;
    const bool doubleBuf = streamBase[1] != streamBase[0];

    // Node desc & counts (1 node: root).
    std::vector<NodeDesc> rootDesc(1);
    rootDesc[0].count = root.count;
    rootDesc[0].minChild = rules.minChildRows(root.count);
    rootDesc[0].parentWeighted = weightedImpurity(store.counts(root.node), classCount, root.count,
                                                  rules.criterion(), rules.logTable());
    sNodes.reserve(1, stream);
    sNodeCounts.reserve(classes, stream);
    CUDA_CHECK(cudaMemcpyAsync(sNodes.get(), rootDesc.data(), sizeof(NodeDesc),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(sNodeCounts.get(), store.counts(root.node),
                               classes * sizeof(std::uint32_t), cudaMemcpyHostToDevice, stream));

    // Process spilled features in batches of streamBatchCols.
    std::vector<Segment> bSegs;
    std::vector<std::uint32_t> bTileSeg;
    std::vector<CutCandidate> bBest;
    std::vector<std::uint32_t> bLefts;
    std::vector<std::uint8_t> bConst;

    // Double-buffered async D2H: direct GPU DMA when hostSpill is pinned, else staged async.
    std::future<void> d2hFuture[2];
    bool d2hEventUsed[2] = {false, false};
    auto waitD2h = [&](int bufId) {
      if (d2hEventUsed[bufId]) {
        CUDA_CHECK(cudaStreamWaitEvent(stream, d2hDone[bufId], 0));
        d2hEventUsed[bufId] = false;
      }
      if (d2hFuture[bufId].valid()) {
        d2hFuture[bufId].get();
      }
    };

    for (std::size_t bStart = 0, bIdx = 0; bStart < spilledCount;
         bStart += streamBatchCols, ++bIdx) {
      const std::size_t bCount = std::min(streamBatchCols, spilledCount - bStart);
      const int bufId = doubleBuf ? static_cast<int>(bIdx & 1) : 0;
      const std::size_t baseSlot = streamBase[bufId];
      waitD2h(bufId);

      // Presort each feature in the batch: raw floats into the spare slot, gather + sort.
      // Uploaded on `stream` so feature j+1 never overwrites `freeS` while feature j's
      // radix sort is still using it (batch b's D2H still overlaps on d2hStream).
      std::vector<std::size_t> colSlot(bCount);
      std::size_t freeS = bCount; // spare slot in [0, bCount]
      for (std::size_t j = 0; j < bCount; ++j) {
        const std::size_t spillIdx = bStart + j;
        const std::uint32_t f = localFeatures[residentCount + spillIdx];
        const std::size_t sA = j;
        const std::size_t sB = freeS;
        Entry *a = columns.get() + (baseSlot + sA) * slotEntries;
        Entry *b = columns.get() + (baseSlot + sB) * slotEntries;
        float *rawDst = reinterpret_cast<float *>(b);
        uploadStagedDev(*stg, fallbackPool, stream, rawDst,
                        train.values.data() + static_cast<std::size_t>(f) * rows,
                        rows * sizeof(float), /*syncAtEnd=*/false);
        gatherKernel<<<static_cast<unsigned>((rows + 255) / 256), 256, 0, stream>>>(
            rawDst, static_cast<std::uint32_t>(rows), labels.get(), codec, a);
        CUDA_CHECK(cudaGetLastError());
        cub::DoubleBuffer<Entry> buffers(a, b);
        std::size_t tempBytes = sortTempBytes;
        CUDA_CHECK(cub::DeviceRadixSort::SortKeys(sortTemp.get(), tempBytes, buffers,
                                                  static_cast<int>(rows), EntryValue{}, 0, 32,
                                                  stream));
        const bool inA = buffers.Current() == a;
        colSlot[j] = inA ? sA : sB;
        freeS = inA ? sB : sA;
      }

      // Sweep root for all bCount features in this batch.
      const std::uint32_t tiles = static_cast<std::uint32_t>(bCount * tilesPerSeg);
      const std::uint32_t smallCount = root.count <= kSmallTile ? tiles : 0;
      bSegs.resize(bCount);
      bTileSeg.resize(tiles);
      for (std::size_t j = 0; j < bCount; ++j) {
        const std::uint32_t f = localFeatures[residentCount + bStart + j];
        bSegs[j] = {(baseSlot + colSlot[j]) * slotEntries + root.begin, root.count, 0u, f,
                    static_cast<std::uint32_t>(j * tilesPerSeg), tilesPerSeg};
        std::fill_n(bTileSeg.data() + j * tilesPerSeg, tilesPerSeg, static_cast<std::uint32_t>(j));
      }
      sSegments.reserve(bCount, stream);
      sTileSegment.reserve(tiles, stream);
      sConstant.reserve(bCount, stream);
      sTileHist.reserve(static_cast<std::size_t>(tiles) * classes, stream);
      sTileTries.reserve(tiles, stream);
      sTileBest.reserve(tiles, stream);
      sSegmentBest.reserve(bCount, stream);
      sSegmentLeft.reserve(bCount * classes, stream);
      sTileUpper.reserve(tiles, stream);
      sTileLower.reserve(tiles, stream);
      sSegmentLower.reserve(bCount, stream);
      if (isCart) {
        sNodeLower.reserve(1, stream);
      }
      CUDA_CHECK(cudaMemcpyAsync(sSegments.get(), bSegs.data(), bCount * sizeof(Segment),
                                 cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(sTileSegment.get(), bTileSeg.data(),
                                 tiles * sizeof(std::uint32_t), cudaMemcpyHostToDevice, stream));
      segmentConstantKernel<<<static_cast<unsigned>((bCount + 255) / 256), 256, 0, stream>>>(
          columns.get(), sSegments.get(), bCount, params.minGap, sConstant.get());
      dispatchHistogramStream(classCount, stream, columns.get(), sSegments.get(),
                              sTileSegment.get(), sConstant.get(), sNodes.get(), params,
                              sTileHist.get(), sTileTries.get(), tiles);
      const std::uint32_t bCount32 = static_cast<std::uint32_t>(bCount);
      (segWarps ? segmentPrefixKernel<true> : segmentPrefixKernel<false>)<<<
          static_cast<unsigned>(segWarps ? (bCount32 + kWarps - 1) / kWarps : bCount32), kThreads,
          0, stream>>>(sTileHist.get(), classCount, sSegments.get(), sConstant.get(), bCount32);
      dispatchScansStream(classCount, stream, columns.get(), sSegments.get(), sTileSegment.get(),
                          sConstant.get(), sNodes.get(), params, sTileHist.get(), sNodeCounts.get(),
                          sTileUpper.get(),
                          sTileLower.get(),
                          sSegmentLower.get(),
                          isCart ? sNodeLower.get() : nullptr,
                          sTileBest.get(), sTileTries.get(), sSegmentBest.get(), sSegmentLeft.get(),
                          tiles, smallCount, bCount32, 1, segWarps, isCart);
      bBest.resize(bCount);
      bLefts.resize(bCount * classes);
      bConst.resize(bCount);
      CUDA_CHECK(cudaMemcpyAsync(bBest.data(), sSegmentBest.get(), bCount * sizeof(CutCandidate),
                                 cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(bLefts.data(), sSegmentLeft.get(),
                                 bCount * classes * sizeof(std::uint32_t), cudaMemcpyDeviceToHost,
                                 stream));
      CUDA_CHECK(cudaMemcpyAsync(bConst.data(), sConstant.get(), bCount * sizeof(std::uint8_t),
                                 cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaStreamSynchronize(stream));

      for (std::size_t j = 0; j < bCount; ++j) {
        hSpillBest.push_back(bBest[j]);
        hSpillConstant.push_back(bConst[j]);
        hSpillSegNode.push_back(0u);
        hSpillSegFeature.push_back(localFeatures[residentCount + bStart + j]);
        for (std::size_t k = 0; k < classes; ++k) {
          hSpillLefts.push_back(bLefts[j * classes + k]);
        }
      }

      // Download presorted columns to hostSpill asynchronously on d2hStream so batch b+1
      // overlaps on stream. Direct DMA when hostSpill is pinned (~53 GB/s, zero CPU copy).
      if (!skipD2h) {
        if (hostSpill.pinned) {
          CUDA_CHECK(cudaEventRecord(computeDone[bufId], stream));
          CUDA_CHECK(cudaStreamWaitEvent(d2hStream, computeDone[bufId], 0));
          for (std::size_t j = 0; j < bCount; ++j) {
            CUDA_CHECK(cudaMemcpyAsync(hostSpill.get() + (bStart + j) * rows,
                                       columns.get() + (baseSlot + colSlot[j]) * slotEntries,
                                       rows * sizeof(Entry), cudaMemcpyDeviceToHost, d2hStream));
          }
          CUDA_CHECK(cudaEventRecord(d2hDone[bufId], d2hStream));
          d2hEventUsed[bufId] = true;
        } else {
          std::vector<D2hRegion> regions;
          regions.reserve(bCount);
          for (std::size_t j = 0; j < bCount; ++j) {
            regions.push_back({hostSpill.get() + (bStart + j) * rows,
                               columns.get() + (baseSlot + colSlot[j]) * slotEntries,
                               rows * sizeof(Entry)});
          }
          if (doubleBuf) {
            waitD2h(1 - bufId);
            d2hFuture[bufId] = std::async(
                std::launch::async, [this, &fallbackPool, regions = std::move(regions)]() {
                  pinThreadToCpus(info.cpus);
                  CUDA_CHECK(cudaSetDevice(info.device));
                  downloadRegionsStagedDev(*stg, fallbackPool, d2hStream, regions,
                                           /*useD2hRing=*/true);
                });
          } else {
            downloadRegionsStagedDev(*stg, fallbackPool, d2hStream, regions, /*useD2hRing=*/true);
          }
        }
      }
    }
    waitD2h(0);
    waitD2h(1);
    CUDA_CHECK(cudaStreamSynchronize(d2hStream));
    CUDA_CHECK(cudaStreamSynchronize(copyStream));
  }

  // Immutable presorted hostSpill + GPU bitmap replay for spilled features at depth > 0:
  //   - ZERO D2H after depth 0 (cuts PCIe traffic in half and removes host DRAM write contention).
  //   - True double-buffered overlap: copyStream uploads batch b+1 into window (1-bufId) while
  //     stream replays goesLeft[0..depth-1] via partitionKernel and sweeps depth on window bufId.
  void replayAndSweepSpilled(
      ThreadPool &fallbackPool,
      const std::vector<std::vector<MgpuLevelNode>> &historyLevels,
      const std::vector<std::vector<NodeDesc>> &historyNodes,
      const std::vector<std::vector<std::pair<std::size_t, int>>> &historyNextParents,
      const std::vector<MgpuLevelNode> &globalLevel, bool segWarps, const SplitRules &rules,
      NodeStore &store) {
    hSpillBest.clear();
    hSpillLefts.clear();
    hSpillConstant.clear();
    hSpillSegNode.clear();
    hSpillSegFeature.clear();
    if (spilledCount == 0) {
      return;
    }
    CUDA_CHECK(cudaSetDevice(info.device));
    const int depth = static_cast<int>(historyLevels.size());
    const std::size_t classes = static_cast<std::size_t>(classCount);
    const std::size_t curNodeCount = globalLevel.size();

    // Find which spilled features are still active in `globalLevel` and pre-index their nodes.
    std::vector<std::vector<std::uint32_t>> curNodesOfSpill(spilledCount);
    for (std::size_t n = 0; n < curNodeCount; ++n) {
      for (const std::uint32_t f : globalLevel[n].features) {
        if (isLocalMask[f] && !isResidentMask[f]) {
          curNodesOfSpill[localOfGlobal[f] - residentCount].push_back(static_cast<std::uint32_t>(n));
        }
      }
    }
    std::vector<std::size_t> activeSpills;
    for (std::size_t s = 0; s < spilledCount; ++s) {
      if (!curNodesOfSpill[s].empty()) {
        activeSpills.push_back(s);
      }
    }
    if (activeSpills.empty()) {
      return;
    }

    // Backward-propagate active ancestor nodes for each active spilled feature across
    // levels t = depth-1 down to 0 so replay skips all terminal and constant branches.
    std::vector<std::vector<std::vector<std::uint32_t>>> replayNodesOfSpill(
        static_cast<std::size_t>(depth), std::vector<std::vector<std::uint32_t>>(spilledCount));
    for (const std::size_t s : activeSpills) {
      const auto *childList = &curNodesOfSpill[s];
      for (int t = depth - 1; t >= 0; --t) {
        auto &dst = replayNodesOfSpill[static_cast<std::size_t>(t)][s];
        const auto &np = historyNextParents[static_cast<std::size_t>(t)];
        for (const std::uint32_t c : *childList) {
          const std::uint32_t pn = static_cast<std::uint32_t>(np[c].first);
          if (dst.empty() || dst.back() != pn) {
            dst.push_back(pn);
          }
        }
        childList = &dst;
      }
    }

    // Prepare current level NodeDesc & counts on host once.
    std::vector<NodeDesc> curNodes(curNodeCount);
    std::vector<std::uint32_t> curCounts(curNodeCount * classes);
    for (std::size_t n = 0; n < curNodeCount; ++n) {
      const MgpuLevelNode &node = globalLevel[n];
      const std::uint32_t *counts = store.counts(node.node);
      std::copy_n(counts, classes, curCounts.data() + n * classes);
      curNodes[n] = NodeDesc{};
      curNodes[n].count = node.count;
      curNodes[n].minChild = rules.minChildRows(node.count);
      curNodes[n].parentWeighted =
          weightedImpurity(counts, classCount, node.count, rules.criterion(), rules.logTable());
    }

    const bool doubleBuf = streamBase[1] != streamBase[0];
    const std::size_t numBatches = (activeSpills.size() + streamBatchCols - 1) / streamBatchCols;

    auto launchBatchH2d = [&](std::size_t bIdx) {
      const std::size_t bStart = bIdx * streamBatchCols;
      const std::size_t bCount = std::min(streamBatchCols, activeSpills.size() - bStart);
      const int bufId = doubleBuf ? static_cast<int>(bIdx & 1) : 0;
      const std::size_t baseSlot = streamBase[bufId];
      for (std::size_t j = 0; j < bCount; ++j) {
        const std::size_t spillIdx = activeSpills[bStart + j];
        if (hostSpill.pinned) {
          CUDA_CHECK(cudaMemcpyAsync(columns.get() + (baseSlot + j) * slotEntries,
                                     hostSpill.get() + spillIdx * rows, rows * sizeof(Entry),
                                     cudaMemcpyHostToDevice, copyStream));
        } else {
          uploadStagedDev(*stg, fallbackPool, copyStream,
                          columns.get() + (baseSlot + j) * slotEntries,
                          hostSpill.get() + spillIdx * rows, rows * sizeof(Entry),
                          /*syncAtEnd=*/false);
        }
      }
      CUDA_CHECK(cudaEventRecord(h2dDone[bufId], copyStream));
    };

    std::vector<MgpuLevelNode> pLevel, cLevel(curNodeCount);
    for (std::size_t n = 0; n < curNodeCount; ++n) {
      cLevel[n] = {globalLevel[n].node, globalLevel[n].begin, globalLevel[n].count,
                   globalLevel[n].depth, {}};
    }
    std::vector<Segment> pSegs, cSegs;
    std::vector<std::uint32_t> pTileSeg, cTileSeg;
    std::vector<PartitionUnit> pUnits;
    std::vector<PartitionTarget> pTargets;
    std::vector<PartitionMove> pMoves;
    std::vector<CutCandidate> bBest;
    std::vector<std::uint32_t> bLefts;
    std::vector<std::uint8_t> bConst;
    std::vector<std::uint32_t> slotOf(globalFeatures, 0);
    std::vector<std::uint32_t> leaving(globalFeatures, kNoTarget);
    std::vector<long long> shift(globalFeatures, 0);
    std::vector<std::uint32_t> segOfF(globalFeatures, kNoTarget);

    // Pre-enqueue batch 0 H2D on copyStream.
    launchBatchH2d(0);

    for (std::size_t bIdx = 0; bIdx < numBatches; ++bIdx) {
      const std::size_t bStart = bIdx * streamBatchCols;
      const std::size_t bCount = std::min(streamBatchCols, activeSpills.size() - bStart);
      const int bufId = doubleBuf ? static_cast<int>(bIdx & 1) : 0;
      const std::size_t baseSlot = streamBase[bufId];

      // Start batch (bIdx + 1)'s H2D on copyStream IMMEDIATELY into window (1 - bufId)
      // BEFORE building batch bIdx's replay metadata on CPU! Window (1 - bufId) is
      // guaranteed idle because batch (bIdx - 1) already synced computeDone[1 - bufId].
      if (doubleBuf && bIdx + 1 < numBatches) {
        launchBatchH2d(bIdx + 1);
      }

      // Wait on GPU stream for batch bIdx's H2D to finish.
      CUDA_CHECK(cudaStreamWaitEvent(stream, h2dDone[bufId], 0));

      for (std::size_t n = 0; n < curNodeCount; ++n) {
        cLevel[n].features.clear();
      }
      for (std::size_t j = 0; j < bCount; ++j) {
        const std::size_t spillIdx = activeSpills[bStart + j];
        const std::uint32_t f = localFeatures[residentCount + spillIdx];
        slotOf[f] = static_cast<std::uint32_t>(j);
        for (const std::uint32_t n : curNodesOfSpill[spillIdx]) {
          cLevel[n].features.push_back(f);
        }
      }
      std::vector<std::uint32_t> cFirstTile;
      const std::uint32_t cLargeTiles = tileOrderMgpu(cLevel, cFirstTile);
      const std::uint32_t cTiles = cFirstTile[curNodeCount];
      const std::uint32_t cSmall = cTiles - cLargeTiles;

      // Replay partitionKernel for t = 0 .. depth - 1 using stored goesLeft bitmaps.
      std::uint32_t freeSlot = static_cast<std::uint32_t>(bCount);
      for (int t = 0; t < depth; ++t) {
        const auto &hLev = historyLevels[static_cast<std::size_t>(t)];
        const auto &hNd = historyNodes[static_cast<std::size_t>(t)];
        const std::size_t pNodeCount = hLev.size();
        pLevel.resize(pNodeCount);
        for (std::size_t n = 0; n < pNodeCount; ++n) {
          pLevel[n].node = hLev[n].node;
          pLevel[n].begin = hLev[n].begin;
          pLevel[n].count = hLev[n].count;
          pLevel[n].depth = hLev[n].depth;
          pLevel[n].features.clear();
        }
        for (std::size_t j = 0; j < bCount; ++j) {
          const std::size_t spillIdx = activeSpills[bStart + j];
          const std::uint32_t f = localFeatures[residentCount + spillIdx];
          for (const std::uint32_t n : replayNodesOfSpill[static_cast<std::size_t>(t)][spillIdx]) {
            pLevel[n].features.push_back(f);
          }
        }

        std::vector<std::uint32_t> pFirstTile;
        const std::uint32_t pLargeTiles = tileOrderMgpu(pLevel, pFirstTile);
        const std::uint32_t pTiles = pFirstTile[pNodeCount];
        const std::uint32_t pSmall = pTiles - pLargeTiles;

        std::vector<std::size_t> pFirstSeg(pNodeCount + 1, 0);
        pUnits.clear();
        for (std::size_t n = 0; n < pNodeCount; ++n) {
          pFirstSeg[n + 1] = pFirstSeg[n] + pLevel[n].features.size();
          if (pLevel[n].count <= kSmallTile && !pLevel[n].features.empty()) {
            const std::uint32_t sc = static_cast<std::uint32_t>(pLevel[n].features.size());
            for (std::uint32_t done = 0; done < sc; done += kWarps) {
              pUnits.push_back({pFirstTile[n] + done, std::min<std::uint32_t>(kWarps, sc - done)});
            }
          }
        }
        const std::size_t pSegTotal = pFirstSeg[pNodeCount];
        pSegs.resize(pSegTotal);
        pTileSeg.resize(pTiles);
        for (std::size_t n = 0; n < pNodeCount; ++n) {
          const MgpuLevelNode &node = pLevel[n];
          const std::uint32_t tps = (node.count + kTile - 1) / kTile;
          std::size_t sIdx = pFirstSeg[n];
          std::uint32_t tile = pFirstTile[n];
          for (const std::uint32_t f : node.features) {
            pSegs[sIdx] = {(baseSlot + slotOf[f]) * slotEntries + node.begin, node.count,
                           static_cast<std::uint32_t>(n), f, tile, tps};
            std::fill_n(pTileSeg.data() + tile, tps, static_cast<std::uint32_t>(sIdx));
            ++sIdx;
            tile += tps;
          }
        }

        // Only the final replay step (t == depth - 1) computes fused histograms for cLevel.
        const bool isFinalReplay = (t == depth - 1);
        pTargets.assign(pSegTotal, PartitionTarget{{kNoTarget, kNoTarget}, {0, 0}, {0, 0}});
        if (isFinalReplay) {
          const auto &lastNP = historyNextParents[static_cast<std::size_t>(t)];
          for (std::size_t c = 0; c < curNodeCount; ++c) {
            const MgpuLevelNode &child = cLevel[c];
            if (child.features.empty()) {
              continue;
            }
            const auto [pn, side] = lastNP[c];
            const std::uint32_t tps = (child.count + kTile - 1) / kTile;
            std::uint32_t tile = cFirstTile[c];
            std::size_t s = pFirstSeg[pn];
            const std::uint32_t minChild = rules.minChildRows(child.count);
            for (const std::uint32_t f : child.features) {
              while (pSegs[s].feature != f) {
                ++s;
              }
              pTargets[s].firstTile[side] = tile;
              pTargets[s].count[side] = child.count;
              pTargets[s].minChild[side] = minChild;
              tile += tps;
            }
          }
        }

        // Rotate batch columns by 1 slot inside [baseSlot, baseSlot + bCount].
        std::uint32_t nextDst = freeSlot;
        std::uint32_t leftFeat = kNoTarget;
        for (std::size_t j = 0; j < bCount; ++j) {
          const std::uint32_t f = localFeatures[residentCount + activeSpills[bStart + j]];
          const std::uint32_t oldS = slotOf[f];
          leaving[f] = leftFeat;
          shift[f] = (static_cast<long long>(nextDst) - static_cast<long long>(oldS)) *
                     static_cast<long long>(slotEntries);
          slotOf[f] = nextDst;
          nextDst = oldS;
          leftFeat = f;
        }
        freeSlot = nextDst;

        pMoves.assign(pSegTotal, PartitionMove{0, kNoTarget});
        for (std::size_t n = 0; n < pNodeCount; ++n) {
          if (!hNd[n].partition) {
            continue;
          }
          for (std::size_t s = pFirstSeg[n]; s < pFirstSeg[n + 1]; ++s) {
            segOfF[pSegs[s].feature] = static_cast<std::uint32_t>(s);
          }
          for (std::size_t s = pFirstSeg[n]; s < pFirstSeg[n + 1]; ++s) {
            const std::uint32_t f = pSegs[s].feature;
            pMoves[s].shift = shift[f];
            const std::uint32_t waited = leaving[f] == kNoTarget ? kNoTarget : segOfF[leaving[f]];
            if (waited != kNoTarget) {
              pMoves[s].waitTile = pSegs[waited].firstTile + pSegs[waited].tileCount - 1;
            }
          }
          for (std::size_t s = pFirstSeg[n]; s < pFirstSeg[n + 1]; ++s) {
            segOfF[pSegs[s].feature] = kNoTarget;
          }
        }

        sSegments.reserve(pSegTotal, stream);
        sTileSegment.reserve(pTiles, stream);
        sConstant.reserve(pSegTotal, stream);
        sNodes.reserve(pNodeCount, stream);
        sPartitionTargets.reserve(pSegTotal, stream);
        sPartitionMoves.reserve(pSegTotal, stream);
        sTileStates.reserve(static_cast<std::size_t>(pTiles) + 2, stream);
        if (!pUnits.empty()) {
          sPartitionUnits.reserve(pUnits.size(), stream);
          CUDA_CHECK(cudaMemcpyAsync(sPartitionUnits.get(), pUnits.data(),
                                     pUnits.size() * sizeof(PartitionUnit), cudaMemcpyHostToDevice,
                                     stream));
        }
        CUDA_CHECK(cudaMemcpyAsync(sSegments.get(), pSegs.data(), pSegTotal * sizeof(Segment),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(sTileSegment.get(), pTileSeg.data(),
                                   pTiles * sizeof(std::uint32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemsetAsync(sConstant.get(), 0, pSegTotal * sizeof(std::uint8_t), stream));
        CUDA_CHECK(cudaMemcpyAsync(sNodes.get(), hNd.data(), pNodeCount * sizeof(NodeDesc),
                                   cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(sPartitionTargets.get(), pTargets.data(),
                                   pSegTotal * sizeof(PartitionTarget), cudaMemcpyHostToDevice,
                                   stream));
        CUDA_CHECK(cudaMemcpyAsync(sPartitionMoves.get(), pMoves.data(),
                                   pSegTotal * sizeof(PartitionMove), cudaMemcpyHostToDevice,
                                   stream));
        CUDA_CHECK(cudaMemsetAsync(sTileStates.get(), 0,
                                   (static_cast<std::size_t>(pTiles) + 2) * sizeof(TileState<true>),
                                   stream));

        std::uint32_t *histOut = nullptr;
        std::uint32_t *triesOut = nullptr;
        if (isFinalReplay) {
          sNextTileHist.reserve(static_cast<std::size_t>(cTiles) * classes, stream);
          sNextTileTries.reserve(cTiles, stream);
          CUDA_CHECK(cudaMemsetAsync(
              sNextTileHist.get(), 0,
              static_cast<std::size_t>(cTiles) * classes * sizeof(std::uint32_t), stream));
          CUDA_CHECK(
              cudaMemsetAsync(sNextTileTries.get(), 0, cTiles * sizeof(std::uint32_t), stream));
          histOut = sNextTileHist.get();
          triesOut = sNextTileTries.get();
        }

        const std::uint32_t *bm = replayGoesLeft[static_cast<std::size_t>(t)]->get();
        if (pTiles > pSmall) {
          partitionKernel<false, true><<<pTiles - pSmall, kThreads, 0, stream>>>(
              columns.get(), columns.get(), sSegments.get(), sTileSegment.get(), sConstant.get(),
              sNodes.get(), params, bm, sPartitionTargets.get(), sPartitionMoves.get(),
              sTileStates.get(), reinterpret_cast<unsigned int *>(sTileStates.get() + pTiles),
              histOut, triesOut, nullptr);
          CUDA_CHECK(cudaGetLastError());
        }
        if (!pUnits.empty()) {
          partitionKernel<true, true><<<static_cast<unsigned>(pUnits.size()), kThreads, 0, stream>>>(
              columns.get(), columns.get(), sSegments.get(), sTileSegment.get(), sConstant.get(),
              sNodes.get(), params, bm, sPartitionTargets.get(), sPartitionMoves.get(),
              sTileStates.get(), reinterpret_cast<unsigned int *>(sTileStates.get() + pTiles + 1),
              histOut, triesOut, sPartitionUnits.get());
          CUDA_CHECK(cudaGetLastError());
        }
      }

      // Sweep cLevel on the final replayed slots using fused histograms.
      std::size_t cSegTotal = 0;
      for (std::size_t n = 0; n < curNodeCount; ++n) {
        cSegTotal += cLevel[n].features.size();
      }
      cSegs.resize(cSegTotal);
      cTileSeg.resize(cTiles);
      std::size_t sIdx = 0;
      for (std::size_t n = 0; n < curNodeCount; ++n) {
        const MgpuLevelNode &node = cLevel[n];
        const std::uint32_t tps = (node.count + kTile - 1) / kTile;
        std::uint32_t tile = cFirstTile[n];
        for (const std::uint32_t f : node.features) {
          cSegs[sIdx] = {(baseSlot + slotOf[f]) * slotEntries + node.begin, node.count,
                         static_cast<std::uint32_t>(n), f, tile, tps};
          std::fill_n(cTileSeg.data() + tile, tps, static_cast<std::uint32_t>(sIdx));
          ++sIdx;
          tile += tps;
        }
      }

      sSegments.reserve(cSegTotal, stream);
      sTileSegment.reserve(cTiles, stream);
      sConstant.reserve(cSegTotal, stream);
      sNodes.reserve(curNodeCount, stream);
      sNodeCounts.reserve(curNodeCount * classes, stream);
      sTileBest.reserve(cTiles, stream);
      sSegmentBest.reserve(cSegTotal, stream);
      sSegmentLeft.reserve(cSegTotal * classes, stream);
      sTileUpper.reserve(cTiles, stream);
      sTileLower.reserve(cTiles, stream);
      sSegmentLower.reserve(cSegTotal, stream);
      if (isCart) {
        sNodeLower.reserve(curNodeCount, stream);
      }
      CUDA_CHECK(cudaMemcpyAsync(sSegments.get(), cSegs.data(), cSegTotal * sizeof(Segment),
                                 cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(sTileSegment.get(), cTileSeg.data(),
                                 cTiles * sizeof(std::uint32_t), cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(sNodes.get(), curNodes.data(), curNodeCount * sizeof(NodeDesc),
                                 cudaMemcpyHostToDevice, stream));
      CUDA_CHECK(cudaMemcpyAsync(sNodeCounts.get(), curCounts.data(),
                                 curNodeCount * classes * sizeof(std::uint32_t),
                                 cudaMemcpyHostToDevice, stream));

      segmentConstantKernel<<<static_cast<unsigned>((cSegTotal + 255) / 256), 256, 0, stream>>>(
          columns.get(), sSegments.get(), cSegTotal, params.minGap, sConstant.get());
      const std::uint32_t cSegCount32 = static_cast<std::uint32_t>(cSegTotal);
      (segWarps ? segmentPrefixKernel<true> : segmentPrefixKernel<false>)<<<
          static_cast<unsigned>(segWarps ? (cSegCount32 + kWarps - 1) / kWarps : cSegCount32),
          kThreads, 0, stream>>>(sNextTileHist.get(), classCount, sSegments.get(), sConstant.get(),
                                 cSegCount32);
      dispatchScansStream(classCount, stream, columns.get(), sSegments.get(), sTileSegment.get(),
                          sConstant.get(), sNodes.get(), params, sNextTileHist.get(),
                          sNodeCounts.get(), sTileUpper.get(),
                          sTileLower.get(),
                          sSegmentLower.get(),
                          isCart ? sNodeLower.get() : nullptr,
                          sTileBest.get(), sNextTileTries.get(), sSegmentBest.get(),
                          sSegmentLeft.get(), cTiles, cSmall, cSegCount32, curNodeCount, segWarps,
                          isCart);

      bBest.resize(cSegTotal);
      bLefts.resize(cSegTotal * classes);
      bConst.resize(cSegTotal);
      CUDA_CHECK(cudaMemcpyAsync(bBest.data(), sSegmentBest.get(), cSegTotal * sizeof(CutCandidate),
                                 cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(bLefts.data(), sSegmentLeft.get(),
                                 cSegTotal * classes * sizeof(std::uint32_t),
                                 cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaMemcpyAsync(bConst.data(), sConstant.get(), cSegTotal * sizeof(std::uint8_t),
                                 cudaMemcpyDeviceToHost, stream));
      CUDA_CHECK(cudaEventRecord(computeDone[bufId], stream));
      CUDA_CHECK(cudaEventSynchronize(computeDone[bufId]));
      for (std::size_t s = 0; s < cSegTotal; ++s) {
        hSpillBest.push_back(bBest[s]);
        hSpillConstant.push_back(bConst[s]);
        hSpillSegNode.push_back(cSegs[s].node);
        hSpillSegFeature.push_back(cSegs[s].feature);
        for (std::size_t k = 0; k < classes; ++k) {
          hSpillLefts.push_back(bLefts[s * classes + k]);
        }
      }
      if (!doubleBuf && bIdx + 1 < numBatches) {
        launchBatchH2d(bIdx + 1);
      }
    }
    CUDA_CHECK(cudaStreamSynchronize(copyStream));
  }

  // -------------------------------------------------------------------------
  // Step 5a: record resident leaves + mark goesLeft for resident winning splits
  // -------------------------------------------------------------------------
  void markResidentAndLeaves(const std::vector<NodeDesc> &globalNodes,
                             const std::vector<MgpuLeafSpec> &allLeaves, bool anyPartition,
                             bool needDownloadGoesLeft) {
    CUDA_CHECK(cudaSetDevice(info.device));

    // Record leaves owned by this shard's resident features.
    if (recordLeaves) {
      std::vector<LeafJob> jobs;
      constexpr std::uint32_t kPiece = 1u << 14;
      for (const MgpuLeafSpec &spec : allLeaves) {
        if (isResidentMask[spec.feature]) {
          const std::size_t base = residentBase(spec.feature) + spec.begin;
          for (std::uint32_t done = 0; done < spec.count; done += kPiece) {
            jobs.push_back({base + done, std::min(kPiece, spec.count - done), spec.leaf});
          }
        }
      }
      if (!jobs.empty()) {
        leafJobsDev.reserve(jobs.size(), stream);
        CUDA_CHECK(cudaMemcpyAsync(leafJobsDev.get(), jobs.data(), jobs.size() * sizeof(LeafJob),
                                   cudaMemcpyHostToDevice, stream));
        leafKernel<<<static_cast<unsigned>(jobs.size()), kThreads, 0, stream>>>(
            columns.get(), leafJobsDev.get(), codec, leafOfRow.get());
        CUDA_CHECK(cudaGetLastError());
      }
    }

    ownedWinnerThisLevel = false;
    if (!anyPartition) {
      return;
    }

    for (const NodeDesc &nd : globalNodes) {
      if (nd.partition && nd.splitFeature >= 0 && isResidentMask[nd.splitFeature]) {
        ownedWinnerThisLevel = true;
        break;
      }
    }

    hPartNodes.resize(globalNodes.size());
    std::copy(globalNodes.begin(), globalNodes.end(), hPartNodes.begin());
    uploadPinned(stream, nodes, hPartNodes);

    if (ownedWinnerThisLevel && hTiles > 0) {
      CUDA_CHECK(cudaMemsetAsync(goesLeft.get(), 0, (rows / 32 + 1) * sizeof(std::uint32_t),
                                 stream));
      // The tiles of the winning resident columns that hold the rows to mark
      // (as GpuGrower::partitionLevel()).
      std::size_t markCount = 0;
      hMarkTiles.resize(rows / kTile + 2 * globalNodes.size());
      for (std::size_t n = 0; n < globalNodes.size(); ++n) {
        const NodeDesc &nd = globalNodes[n];
        if (!nd.partition || nd.splitFeature < 0 || !isResidentMask[nd.splitFeature]) {
          continue;
        }
        for (std::size_t s = hFirstSeg[n]; s < hFirstSeg[n + 1]; ++s) {
          if (static_cast<std::int32_t>(hSegments[s].feature) != nd.splitFeature) {
            continue;
          }
          const std::uint32_t from = marksRight(nd) ? nd.leftCount : 0u;
          const std::uint32_t to = marksRight(nd) ? nd.count : nd.leftCount;
          for (std::uint32_t tile = from / kTile; tile * kTile < to; ++tile) {
            hMarkTiles[markCount++] = hSegments[s].firstTile + tile;
          }
        }
      }
      hMarkTiles.resize(markCount);
      if (markCount > 0) {
        uploadPinned(stream, markTilesDev, hMarkTiles);
        markGoesLeftKernel<<<static_cast<unsigned>(markCount), kThreads, 0, stream>>>(
            columns.get(), segments.get(), tileSegment.get(), nodes.get(), codec,
            markTilesDev.get(), goesLeft.get());
      }
      CUDA_CHECK(cudaGetLastError());
      if (needDownloadGoesLeft) {
        downloadPinned(stream, hostGoesLeft, goesLeft, rows / 32 + 1, true);
      }
    }
  }

  // -------------------------------------------------------------------------
  // Step 5b: upload merged goesLeft (if needed), save replay bitmap if spilling,
  //          and partition resident columns.
  // -------------------------------------------------------------------------
  void partitionResident(const PinnedBuffer<std::uint32_t> *mergedGoesLeft,
                         const std::vector<MgpuLevelNode> &globalNext,
                         const std::vector<std::pair<std::size_t, int>> &nextParent,
                         const SplitRules &rules) {
    CUDA_CHECK(cudaSetDevice(info.device));
    if (mergedGoesLeft) {
      uploadPinned(stream, goesLeft, *mergedGoesLeft);
    }
    if (spilledCount > 0) {
      const std::size_t words = rows / 32 + 1;
      auto saved = std::make_unique<DeviceArray<std::uint32_t>>();
      saved->reserve(words, stream);
      CUDA_CHECK(cudaMemcpyAsync(saved->get(), goesLeft.get(), words * sizeof(std::uint32_t),
                                 cudaMemcpyDeviceToDevice, stream));
      replayGoesLeft.push_back(std::move(saved));
    }
    if (hSegments.empty()) {
      histogramReady = false;
      return;
    }
    const std::size_t segCount = hSegments.size();
    const std::size_t nodeCount = hPartNodes.size();
    const std::size_t classes = static_cast<std::size_t>(classCount);

    // Filter next-level children to this shard's resident features for fused histograms.
    const std::vector<MgpuLevelNode> localNext = filterLevelFeatures(globalNext, isResidentMask);
    std::vector<std::uint32_t> childTile;
    tileOrderMgpu(localNext, childTile);
    const std::size_t nextTiles = childTile[localNext.size()];

    hTargets.resize(segCount);
    std::fill(hTargets.begin(), hTargets.end(),
              PartitionTarget{{kNoTarget, kNoTarget}, {0, 0}, {0, 0}});
    for (std::size_t c = 0; c < localNext.size(); ++c) {
      const MgpuLevelNode &child = localNext[c];
      const auto [pn, side] = nextParent[c];
      const std::uint32_t tps = (child.count + kTile - 1) / kTile;
      std::uint32_t tile = childTile[c];
      std::size_t s = hFirstSeg[pn];
      const std::uint32_t minChild = rules.minChildRows(child.count);
      for (const std::uint32_t f : child.features) {
        while (hSegments[s].feature != f) {
          ++s;
        }
        hTargets[s].firstTile[side] = tile;
        hTargets[s].count[side] = child.count;
        hTargets[s].minChild[side] = minChild;
        tile += tps;
      }
    }
    uploadPinned(stream, partitionTargets, hTargets);

    if (nextTiles > 0) {
      tileHist.reserve(nextTiles * classes, stream);
      tileTries.reserve(nextTiles, stream);
      CUDA_CHECK(cudaMemsetAsync(tileHist.get(), 0, nextTiles * classes * sizeof(std::uint32_t),
                                 stream));
      CUDA_CHECK(cudaMemsetAsync(tileTries.get(), 0, nextTiles * sizeof(std::uint32_t), stream));
      histogramReady = true;
    } else {
      histogramReady = false;
    }

    auto partitioned = [&](std::size_t s) {
      return !hConstant[s] && hPartNodes[hSegments[s].node].partition;
    };
    std::vector<std::uint8_t> moved(globalFeatures, 0);
    for (std::size_t s = 0; s < segCount; ++s) {
      if (partitioned(s)) {
        moved[hSegments[s].feature] = 1;
      }
    }
    std::vector<bool> occupied(residentSlots, false);
    for (std::size_t idx = 0; idx < residentCount; ++idx) {
      const std::uint32_t f = localFeatures[idx];
      if (moved[f]) {
        occupied[residentSlot[idx]] = true;
      }
    }
    std::deque<std::pair<std::uint32_t, std::uint32_t>> freeSlots;
    for (std::uint32_t sl = 0; sl < residentSlots; ++sl) {
      if (!occupied[sl]) {
        freeSlots.emplace_back(sl, kNoTarget);
      }
    }
    // Assign new slots in ascending global feature order (matches segment order per node!).
    std::vector<std::uint32_t> leaving(globalFeatures, kNoTarget);
    std::vector<long long> shift(globalFeatures, 0);
    for (std::size_t idx = 0; idx < residentCount; ++idx) {
      const std::uint32_t f = localFeatures[idx];
      if (!moved[f]) {
        continue;
      }
      const auto [dstSlot, leftF] = freeSlots.front();
      freeSlots.pop_front();
      leaving[f] = leftF;
      shift[f] = (static_cast<long long>(dstSlot) - static_cast<long long>(residentSlot[idx])) *
                 static_cast<long long>(slotEntries);
      freeSlots.emplace_back(residentSlot[idx], f);
      residentSlot[idx] = dstSlot;
    }

    hMoves.resize(segCount);
    std::vector<std::uint32_t> segOf(globalFeatures, kNoTarget);
    for (std::size_t n = 0; n < nodeCount; ++n) {
      for (std::size_t s = hFirstSeg[n]; s < hFirstSeg[n + 1]; ++s) {
        hMoves[s] = PartitionMove{0, kNoTarget};
      }
      if (!hPartNodes[n].partition) {
        continue;
      }
      for (std::size_t s = hFirstSeg[n]; s < hFirstSeg[n + 1]; ++s) {
        segOf[hSegments[s].feature] = partitioned(s) ? static_cast<std::uint32_t>(s) : kNoTarget;
      }
      for (std::size_t s = hFirstSeg[n]; s < hFirstSeg[n + 1]; ++s) {
        if (!partitioned(s)) {
          continue;
        }
        const std::uint32_t f = hSegments[s].feature;
        hMoves[s].shift = shift[f];
        const std::uint32_t waited = leaving[f] == kNoTarget ? kNoTarget : segOf[leaving[f]];
        if (waited != kNoTarget) {
          hMoves[s].waitTile = hSegments[waited].firstTile + hSegments[waited].tileCount - 1;
        }
      }
      for (std::size_t s = hFirstSeg[n]; s < hFirstSeg[n + 1]; ++s) {
        segOf[hSegments[s].feature] = kNoTarget;
      }
    }
    uploadPinned(stream, partitionMoves, hMoves);

    tileStates.reserve(static_cast<std::size_t>(hTiles) + 2, stream);
    CUDA_CHECK(cudaMemsetAsync(tileStates.get(), 0,
                               (static_cast<std::size_t>(hTiles) + 2) * sizeof(TileState<true>), stream));
    if (hTiles > hSmallCount) {
      partitionKernel<false, true><<<hTiles - hSmallCount, kThreads, 0, stream>>>(
          columns.get(), columns.get(), segments.get(), tileSegment.get(), constant.get(),
          nodes.get(), params, goesLeft.get(), partitionTargets.get(), partitionMoves.get(),
          tileStates.get(), reinterpret_cast<unsigned int *>(tileStates.get() + hTiles),
          tileHist.get(), tileTries.get(), nullptr);
      CUDA_CHECK(cudaGetLastError());
    }
    if (!hUnits.empty()) {
      partitionKernel<true, true><<<static_cast<unsigned>(hUnits.size()), kThreads, 0, stream>>>(
          columns.get(), columns.get(), segments.get(), tileSegment.get(), constant.get(),
          nodes.get(), params, goesLeft.get(), partitionTargets.get(), partitionMoves.get(),
          tileStates.get(), reinterpret_cast<unsigned int *>(tileStates.get() + hTiles + 1),
          tileHist.get(), tileTries.get(), partitionUnits.get());
      CUDA_CHECK(cudaGetLastError());
    }
  }
};

// ---------------------------------------------------------------------------
// Host coordinator for --mgpu N and --mgpu-stream N
// ---------------------------------------------------------------------------
class MgpuShardGrower final : public Grower {
public:
  MgpuShardGrower(const Dataset &train, const Options &options, ThreadPool &pool,
                  GpuSetupTimings &setupTimings, bool allowStream)
      : train_(train), options_(options), pool_(pool), allowStream_(allowStream),
        rows_(train.rowCount), features_(train.featureCount()),
        classCount_(static_cast<int>(train.classCount())),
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
      throw std::logic_error("MgpuShardGrower: grows one tree");
    }
    grown_ = true;
    for (auto &shard : shards_) {
      shard->params.minGap = rules.minValueGap();
      shard->params.criterion = rules.criterion();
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
    for (auto &shard : shards_) {
      shard->histogramReady = false;
    }

    const std::size_t G = shards_.size();
    const std::size_t classes = static_cast<std::size_t>(classCount_);
    const std::size_t bitmapWords = rows_ / 32 + 1;
    PinnedBuffer<std::uint32_t> mergedGoesLeft;
    mergedGoesLeft.resize(bitmapWords);

    // For --mgpu-stream (anySpilled_): keep global level history for GPU bitmap replay
    // and maintain a node-contiguous host rowOrder[N] for spilled-winner marking & leaves.
    std::vector<std::uint8_t> isResidentGlobal(features_, 0);
    std::vector<std::uint32_t> rowOrder;
    std::vector<std::uint32_t> rowOrderNext;
    std::vector<std::vector<MgpuLevelNode>> historyLevels;
    std::vector<std::vector<NodeDesc>> historyNodes;
    std::vector<std::vector<std::pair<std::size_t, int>>> historyNextParents;
    if (anySpilled_) {
      for (const auto &sh : shards_) {
        for (std::size_t i = 0; i < sh->residentCount; ++i) {
          isResidentGlobal[sh->localFeatures[i]] = 1;
        }
      }
      rowOrder.resize(rows_);
      rowOrderNext.resize(rows_);
      const std::size_t initChunks = std::max<std::size_t>(1, (rows_ + (1u << 18) - 1) >> 18);
      const std::size_t initStride = (rows_ + initChunks - 1) / initChunks;
      pool_.parallelFor(initChunks, [&](std::size_t c) {
        const std::size_t s = c * initStride;
        const std::size_t e = std::min(rows_, s + initStride);
        for (std::size_t i = s; i < e; ++i) {
          rowOrder[i] = static_cast<std::uint32_t>(i);
        }
      });
    }

    auto recordSpilledLeaves = [&](const std::vector<MgpuLevelNode> &curLevel,
                                   const GlobalSplitResult &sp) {
      if (!recordLeaves || sp.leaves.empty()) {
        return;
      }
      const std::size_t nc = curLevel.size();
      std::vector<std::uint32_t> leftLeaf(nc, UINT32_MAX);
      std::vector<std::uint32_t> rightLeaf(nc, UINT32_MAX);
      std::vector<std::uint8_t> hasChildLeaf(nc, 0);
      for (std::size_t n = 0; n < nc; ++n) {
        const NodeDesc &nd = sp.nodes[n];
        if (nd.splitFeature < 0) {
          if (!curLevel[n].features.empty() && !isResidentGlobal[curLevel[n].features[0]]) {
            const std::uint32_t b = curLevel[n].begin;
            const std::uint32_t e = b + curLevel[n].count;
            const std::uint32_t lid = curLevel[n].node;
            for (std::uint32_t p = b; p < e; ++p) {
              leafOfRow->ids[rowOrder[p]] = lid;
            }
          }
        }
      }
      // Identify terminal children of nodes whose winning feature is spilled.
      for (const MgpuLeafSpec &spec : sp.leaves) {
        if (isResidentGlobal[spec.feature]) {
          continue;
        }
        for (std::size_t n = 0; n < nc; ++n) {
          const NodeDesc &nd = sp.nodes[n];
          if (nd.splitFeature != static_cast<int>(spec.feature)) {
            continue;
          }
          if (spec.begin == curLevel[n].begin && spec.count == nd.leftCount) {
            leftLeaf[n] = spec.leaf;
            hasChildLeaf[n] = 1;
            break;
          }
          if (spec.begin == curLevel[n].begin + nd.leftCount &&
              spec.count == curLevel[n].count - nd.leftCount) {
            rightLeaf[n] = spec.leaf;
            hasChildLeaf[n] = 1;
            break;
          }
        }
      }
      for (std::size_t n = 0; n < nc; ++n) {
        if (!hasChildLeaf[n]) {
          continue;
        }
        const float *col = train_.column(static_cast<std::size_t>(sp.nodes[n].splitFeature));
        const float lv = sp.splitLeftValue[n];
        const std::uint32_t b = curLevel[n].begin;
        const std::uint32_t e = b + curLevel[n].count;
        const std::uint32_t ll = leftLeaf[n];
        const std::uint32_t rl = rightLeaf[n];
        for (std::uint32_t p = b; p < e; ++p) {
          const std::uint32_t r = rowOrder[p];
          const float v = col[r] + 0.0f;
          const std::uint32_t lid = (v <= lv) ? ll : rl;
          if (lid != UINT32_MAX) {
            leafOfRow->ids[r] = lid;
          }
        }
      }
    };

    auto markSpilledWinners = [&](const std::vector<MgpuLevelNode> &curLevel,
                                  const GlobalSplitResult &sp) {
      struct MarkJob {
        const float *col;
        std::uint32_t begin;
        std::uint32_t count;
        float lv;
        bool right;
      };
      std::vector<MarkJob> jobs;
      constexpr std::uint32_t kChunk = 1u << 17;
      for (std::size_t n = 0; n < curLevel.size(); ++n) {
        const NodeDesc &nd = sp.nodes[n];
        if (!nd.partition || nd.splitFeature < 0 || isResidentGlobal[nd.splitFeature]) {
          continue;
        }
        const float *col = train_.column(static_cast<std::size_t>(nd.splitFeature));
        const float lv = sp.splitLeftValue[n];
        const bool right = marksRight(nd);
        const std::uint32_t b = curLevel[n].begin;
        const std::uint32_t cnt = curLevel[n].count;
        for (std::uint32_t off = 0; off < cnt; off += kChunk) {
          jobs.push_back({col, b + off, std::min(kChunk, cnt - off), lv, right});
        }
      }
      if (jobs.empty()) {
        return;
      }
      std::uint32_t *bm = mergedGoesLeft.data();
      pool_.parallelFor(jobs.size(), [&](std::size_t idx) {
        const MarkJob &j = jobs[idx];
        const std::uint32_t end = j.begin + j.count;
        for (std::uint32_t p = j.begin; p < end; ++p) {
          const std::uint32_t r = rowOrder[p];
          const float v = j.col[r] + 0.0f;
          const bool mark = j.right ? (v > j.lv) : (v <= j.lv);
          if (mark) {
            std::atomic_ref<std::uint32_t>(bm[r >> 5])
                .fetch_or(1u << (r & 31), std::memory_order_relaxed);
          }
        }
      });
    };

    auto partitionRowOrder = [&](const std::vector<MgpuLevelNode> &curLevel,
                                 const GlobalSplitResult &sp) {
      const std::uint32_t *bm = mergedGoesLeft.data();
      const std::size_t nc = curLevel.size();
      if (nc >= 16) {
        pool_.parallelFor(nc, [&](std::size_t n) {
          const NodeDesc &nd = sp.nodes[n];
          if (!nd.partition) {
            return;
          }
          const std::uint32_t b = curLevel[n].begin;
          const std::uint32_t e = b + curLevel[n].count;
          std::uint32_t lp = b;
          std::uint32_t rp = b + nd.leftCount;
          const std::uint32_t flip = marksRight(nd) ? 1u : 0u;
          for (std::uint32_t p = b; p < e; ++p) {
            const std::uint32_t r = rowOrder[p];
            const bool isLeft = (((bm[r >> 5] >> (r & 31)) & 1u) ^ flip) != 0;
            rowOrderNext[isLeft ? lp++ : rp++] = r;
          }
        });
      } else {
        constexpr std::uint32_t kChunk = 1u << 18;
        for (std::size_t n = 0; n < nc; ++n) {
          const NodeDesc &nd = sp.nodes[n];
          if (!nd.partition) {
            continue;
          }
          const std::uint32_t b = curLevel[n].begin;
          const std::uint32_t cnt = curLevel[n].count;
          const std::uint32_t flip = marksRight(nd) ? 1u : 0u;
          if (cnt <= kChunk) {
            std::uint32_t lp = b;
            std::uint32_t rp = b + nd.leftCount;
            for (std::uint32_t p = b; p < b + cnt; ++p) {
              const std::uint32_t r = rowOrder[p];
              const bool isLeft = (((bm[r >> 5] >> (r & 31)) & 1u) ^ flip) != 0;
              rowOrderNext[isLeft ? lp++ : rp++] = r;
            }
          } else {
            const std::size_t chunks = (cnt + kChunk - 1) / kChunk;
            std::vector<std::uint32_t> leftInChunk(chunks, 0);
            pool_.parallelFor(chunks, [&](std::size_t c) {
              const std::uint32_t s = b + static_cast<std::uint32_t>(c * kChunk);
              const std::uint32_t e = std::min(b + cnt, s + kChunk);
              std::uint32_t lc = 0;
              for (std::uint32_t p = s; p < e; ++p) {
                const std::uint32_t r = rowOrder[p];
                lc += (((bm[r >> 5] >> (r & 31)) & 1u) ^ flip);
              }
              leftInChunk[c] = lc;
            });
            std::vector<std::uint32_t> leftOff(chunks, 0);
            std::vector<std::uint32_t> rightOff(chunks, 0);
            std::uint32_t lAcc = 0;
            std::uint32_t rAcc = 0;
            for (std::size_t c = 0; c < chunks; ++c) {
              const std::uint32_t cLen =
                  std::min<std::uint32_t>(kChunk, cnt - static_cast<std::uint32_t>(c * kChunk));
              leftOff[c] = b + lAcc;
              rightOff[c] = b + nd.leftCount + rAcc;
              lAcc += leftInChunk[c];
              rAcc += cLen - leftInChunk[c];
            }
            pool_.parallelFor(chunks, [&](std::size_t c) {
              const std::uint32_t s = b + static_cast<std::uint32_t>(c * kChunk);
              const std::uint32_t e = std::min(b + cnt, s + kChunk);
              std::uint32_t lp = leftOff[c];
              std::uint32_t rp = rightOff[c];
              for (std::uint32_t p = s; p < e; ++p) {
                const std::uint32_t r = rowOrder[p];
                const bool isLeft = (((bm[r >> 5] >> (r & 31)) & 1u) ^ flip) != 0;
                rowOrderNext[isLeft ? lp++ : rp++] = r;
              }
            });
          }
        }
      }
      rowOrder.swap(rowOrderNext);
    };

    for (int depth = 0; !level.empty(); ++depth) {
      const bool segWarps = globalSegmentWarps(level);
      const bool isLastLevel =
          !recordLeaves && options_.maxDepth >= 0 && depth >= options_.maxDepth - 1;

      // 1. Parallel sweep across all GPUs (resident + spilled replay/sweep).
      runParallelIndices(G, [&](std::size_t g) {
        GpuShard &sh = *shards_[g];
        pinThreadToCpus(sh.info.cpus);
        sh.sweepResidentLevel(level, segWarps, rules, store);
        if (sh.spilledCount > 0) {
          if (depth == 0) {
            sh.sweepSpilledDepth0(train_, pool_, level, segWarps, rules, store, isLastLevel);
          } else {
            sh.replayAndSweepSpilled(pool_, historyLevels, historyNodes, historyNextParents, level,
                                     segWarps, rules, store);
          }
        }
      });

      // 2. Merge all shards' cuts in exact global (node, feature) order.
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

      auto mergeNode = [&](std::size_t n) {
        const std::size_t fBegin = firstSeg[n];
        const std::size_t fLen = level[n].features.size();
        for (std::size_t i = 0; i < fLen; ++i) {
          segFeature[fBegin + i] = level[n].features[i];
        }
        for (std::size_t g = 0; g < G; ++g) {
          const GpuShard &sh = *shards_[g];
          std::size_t gs = fBegin;
          for (std::size_t ls = sh.hFirstSeg[n]; ls < sh.hFirstSeg[n + 1]; ++ls) {
            const std::uint32_t f = sh.hSegments[ls].feature;
            while (segFeature[gs] != f) {
              ++gs;
            }
            best[gs] = sh.hBest[ls];
            constant[gs] = sh.hConstant[ls];
            std::copy_n(sh.hLefts.data() + ls * classes, classes, lefts.data() + gs * classes);
          }
        }
      };
      if (nodeCount >= 16) {
        pool_.parallelFor(nodeCount, mergeNode);
      } else {
        for (std::size_t n = 0; n < nodeCount; ++n) {
          mergeNode(n);
        }
      }
      for (std::size_t g = 0; g < G; ++g) {
        const GpuShard &sh = *shards_[g];
        if (!sh.hSpillSegNode.empty()) {
          for (std::size_t i = 0; i < sh.hSpillSegNode.size(); ++i) {
            const std::size_t n = sh.hSpillSegNode[i];
            const std::uint32_t f = sh.hSpillSegFeature[i];
            const auto beginIt = segFeature.begin() + static_cast<std::ptrdiff_t>(firstSeg[n]);
            const auto endIt = segFeature.begin() + static_cast<std::ptrdiff_t>(firstSeg[n + 1]);
            const auto it = std::lower_bound(beginIt, endIt, f);
            const std::size_t gs = static_cast<std::size_t>(it - segFeature.begin());
            best[gs] = sh.hSpillBest[i];
            constant[gs] = sh.hSpillConstant[i];
            std::copy_n(sh.hSpillLefts.data() + i * classes, classes, lefts.data() + gs * classes);
          }
        }
      }

      // 3. Global exact SplitRules::choose() once on host.
      GlobalSplitResult split =
          splitNodesGlobal(level, firstSeg, segFeature, best, lefts, constant, features_,
                           classCount_, rules, store, recordLeaves, pool_);

      // 4. Mark goesLeft on GPUs (resident winners) + host (spilled winners), and record leaves.
      const bool needHostSync = (G > 1) || anySpilled_;
      runParallelIndices(G, [&](std::size_t g) {
        GpuShard &sh = *shards_[g];
        pinThreadToCpus(sh.info.cpus);
        sh.markResidentAndLeaves(split.nodes, split.leaves, split.anyPartition, needHostSync);
      });

      if (!split.anyPartition) {
        if (anySpilled_ && recordLeaves) {
          recordSpilledLeaves(level, split);
        }
        break;
      }

      // Combine goesLeft bitmaps on host when G > 1 or any spilled features exist.
      const PinnedBuffer<std::uint32_t> *uploadBitmap = nullptr;
      if (needHostSync) {
        std::fill_n(mergedGoesLeft.data(), bitmapWords, 0u);
        for (std::size_t g = 0; g < G; ++g) {
          if (shards_[g]->ownedWinnerThisLevel) {
            const std::uint32_t *src = shards_[g]->hostGoesLeft.data();
            std::uint32_t *dst = mergedGoesLeft.data();
            for (std::size_t w = 0; w < bitmapWords; ++w) {
              dst[w] |= src[w];
            }
          }
        }
        if (anySpilled_) {
          if (recordLeaves) {
            recordSpilledLeaves(level, split);
          }
          markSpilledWinners(level, split);
          partitionRowOrder(level, split);
        }
        uploadBitmap = &mergedGoesLeft;
      }

      if (anySpilled_) {
        historyLevels.push_back(level);
        historyNodes.push_back(split.nodes);
        historyNextParents.push_back(split.nextParent);
      }

      // 5. Partition resident columns in parallel (and save replayGoesLeft on spilling shards).
      runParallelIndices(G, [&](std::size_t g) {
        GpuShard &sh = *shards_[g];
        pinThreadToCpus(sh.info.cpus);
        sh.partitionResident(uploadBitmap, split.next, split.nextParent, rules);
      });

      level = std::move(split.next);
    }

    // Sync all GPU streams before assembling tree / merging leaves.
    runParallelIndices(G, [&](std::size_t g) {
      CUDA_CHECK(cudaSetDevice(shards_[g]->info.device));
      CUDA_CHECK(cudaStreamSynchronize(shards_[g]->stream));
    });

    if (leafOfRow) {
      std::vector<std::uint32_t> tmp(rows_);
      for (std::size_t g = 0; g < G; ++g) {
        GpuShard &sh = *shards_[g];
        if (sh.residentCount == 0) {
          continue;
        }
        CUDA_CHECK(cudaSetDevice(sh.info.device));
        downloadStagedDev(*sh.stg, pool_, sh.stream, tmp.data(), sh.leafOfRow.get(),
                          rows_ * sizeof(std::uint32_t));
        for (std::size_t r = 0; r < rows_; ++r) {
          if (tmp[r] != UINT32_MAX) {
            leafOfRow->ids[r] = tmp[r];
          }
        }
      }
    }

    store.toTree(tree, &pool_, leafOfRow);
    if (distinct) {
      std::vector<std::vector<float>> precomputed(features_);
      for (const auto &sh : shards_) {
        for (std::size_t i = 0; i < sh->smallDistinct.size(); ++i) {
          if (!sh->smallDistinct[i].empty()) {
            precomputed[sh->localFeatures[i]] = sh->smallDistinct[i];
          }
        }
      }
      buildTreeDistinctFromHost(train_, tree, pool_, *distinct, &precomputed);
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
      shards_[g] = std::make_unique<GpuShard>();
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
        shards_[g]->allocate(allowStream_, isC45, leaves);
      });
    }
    anySpilled_ = false;
    for (const auto &sh : shards_) {
      if (sh->spilledCount > 0) {
        anySpilled_ = true;
      }
    }

    const std::vector<double> logs = xlog2xTable();
    {
      ScopedTimer timer(timings.uploadSeconds);
      runParallelIndices(G, [&](std::size_t g) {
        pinThreadToCpus(devices[g].cpus);
        shards_[g]->uploadAndPresortResident(train_, pool_, logs, /*computeRootCounts=*/g == 0,
                                             /*extractSmallDistinct=*/isC45);
      });
    }
    hostRootCounts_ = shards_[0]->hostRootCounts;
    {
      ScopedTimer timer(timings.finishSeconds);
      // Wait already happened in uploadAndPresortResident; nothing left to sync.
    }
  }

  const Dataset &train_;
  const Options &options_;
  ThreadPool &pool_;
  bool allowStream_ = false;
  bool anySpilled_ = false;
  bool grown_ = false;
  std::size_t rows_ = 0;
  std::size_t features_ = 0;
  int classCount_ = 0;
  EntryCodec codec_;
  std::vector<std::unique_ptr<GpuShard>> shards_;
  std::vector<std::uint32_t> hostRootCounts_;
  std::unique_ptr<std::byte[]> workspace_;
};

} // namespace

} // namespace dt
