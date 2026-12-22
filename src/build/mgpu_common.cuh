#pragma once

// Shared multi-GPU helpers for --mgpu, --mgpu-stream and --mgpu-compact.
// Included only by mgpu_grower.cu after gpu_host.cuh and gpu_kernels.cuh.

#include "algo/split_rules.h"
#include "build/node_store.h"
#include "build/presort.h"
#include "core/dataset.h"

#include <thrust/iterator/transform_iterator.h>
#include "core/options.h"
#include "core/thread_pool.h"
#include "core/timeline.h"
#include "core/timing.h"
#include "core/trace.h"

#include <algorithm>
#include <atomic>
#include <barrier>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <numeric>
#include <pthread.h>
#include <sched.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <vector>

namespace dt {

namespace {

// ---------------------------------------------------------------------------
// Device & NUMA discovery
// ---------------------------------------------------------------------------
struct MgpuDeviceInfo {
  int device = 0;
  int numaNode = -1;
  int smCount = 1;
  std::vector<int> cpus; // allowed CPUs on this device's NUMA node (may be empty)
};

inline int queryDeviceNumaNode(int device) {
  char busId[32] = {};
  if (cudaDeviceGetPCIBusId(busId, sizeof busId, device) != cudaSuccess) {
    (void)cudaGetLastError();
    return -1;
  }
  std::string id(busId);
  std::transform(id.begin(), id.end(), id.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  int node = -1;
  if (std::FILE *file = std::fopen(("/sys/bus/pci/devices/" + id + "/numa_node").c_str(), "r")) {
    if (std::fscanf(file, "%d", &node) != 1) {
      node = -1;
    }
    std::fclose(file);
  }
  return node;
}

inline void pinThreadToCpus(const std::vector<int> &cpus) {
  if (cpus.empty()) {
    return;
  }
  cpu_set_t set;
  CPU_ZERO(&set);
  for (const int cpu : cpus) {
    if (cpu >= 0 && cpu < CPU_SETSIZE) {
      CPU_SET(cpu, &set);
    }
  }
  if (CPU_COUNT(&set) > 0) {
    pthread_setaffinity_np(pthread_self(), sizeof set, &set);
  }
}

inline std::vector<int> queryNumaNodeCpus(int node) {
  if (node < 0) {
    return {};
  }
  std::FILE *file = std::fopen(
      ("/sys/devices/system/node/node" + std::to_string(node) + "/cpulist").c_str(), "r");
  if (!file) {
    return {};
  }
  cpu_set_t allowed;
  CPU_ZERO(&allowed);
  sched_getaffinity(0, sizeof allowed, &allowed);
  std::vector<int> cpus;
  int first = 0;
  while (std::fscanf(file, "%d", &first) == 1) {
    int last = first;
    if (std::fscanf(file, "-%d", &last) != 1) {
      last = first;
    }
    for (int cpu = first; cpu <= last; ++cpu) {
      if (cpu < CPU_SETSIZE && CPU_ISSET(cpu, &allowed)) {
        cpus.push_back(cpu);
      }
    }
    if (std::fgetc(file) != ',') {
      break;
    }
  }
  std::fclose(file);
  if (static_cast<int>(cpus.size()) == CPU_COUNT(&allowed)) {
    return {}; // single node or only this node's CPUs are allowed
  }
  return cpus;
}

inline std::vector<MgpuDeviceInfo> discoverMgpuDevices(int requested) {
  int available = 0;
  CUDA_CHECK(cudaGetDeviceCount(&available));
  if (requested < 1) {
    throw std::runtime_error("GPU count must be >= 1");
  }
  if (requested > available) {
    throw std::runtime_error("Requested " + std::to_string(requested) + " GPUs, but only " +
                             std::to_string(available) + " CUDA device(s) are available.");
  }
  // Query PCI/NUMA topology and SM count WITHOUT calling cudaSetDevice(d),
  // so unused GPUs never initialize a CUDA context inside the training timer.
  std::vector<MgpuDeviceInfo> all(static_cast<std::size_t>(available));
  for (int d = 0; d < available; ++d) {
    MgpuDeviceInfo &info = all[static_cast<std::size_t>(d)];
    info.device = d;
    info.numaNode = queryDeviceNumaNode(d);
    info.cpus = queryNumaNodeCpus(info.numaNode);
    CUDA_CHECK(cudaDeviceGetAttribute(&info.smCount, cudaDevAttrMultiProcessorCount, d));
  }

  // Pick devices round-robin across distinct NUMA nodes so e.g. N=2 on a
  // dual-socket 4-GPU server (GPU 0,1 on node 0; GPU 2,3 on node 1) uses both
  // sockets' DDR5 memory channels and copier pools instead of crowding node 0.
  std::vector<int> nodes;
  std::vector<std::vector<int>> byNode;
  for (int d = 0; d < available; ++d) {
    const int node = all[static_cast<std::size_t>(d)].numaNode;
    auto it = std::find(nodes.begin(), nodes.end(), node);
    if (it == nodes.end()) {
      nodes.push_back(node);
      byNode.push_back({d});
    } else {
      byNode[static_cast<std::size_t>(it - nodes.begin())].push_back(d);
    }
  }
  std::vector<MgpuDeviceInfo> selected;
  selected.reserve(static_cast<std::size_t>(requested));
  std::vector<std::size_t> cursor(byNode.size(), 0);
  while (static_cast<int>(selected.size()) < requested) {
    for (std::size_t b = 0; b < byNode.size() && static_cast<int>(selected.size()) < requested;
         ++b) {
      if (cursor[b] < byNode[b].size()) {
        selected.push_back(all[static_cast<std::size_t>(byNode[b][cursor[b]++])]);
      }
    }
  }
  return selected;
}

// Run body(i) for i in [0, count) on separate threads (or inline when count == 1).
// When count == 1, saves and restores the calling thread's CPU affinity so
// GPU-socket pinning does not leak into post-training evaluation.
// Propagates the first exception thrown.
template <typename Body> inline void runParallelIndices(std::size_t count, Body &&body) {
  if (count == 0) {
    return;
  }
  if (count == 1) {
    cpu_set_t saved;
    const bool haveSaved = sched_getaffinity(0, sizeof saved, &saved) == 0;
    struct RestoreAffinity {
      bool active;
      cpu_set_t mask;
      ~RestoreAffinity() {
        if (active) {
          pthread_setaffinity_np(pthread_self(), sizeof mask, &mask);
        }
      }
    } restore{haveSaved, saved};
    body(std::size_t{0});
    return;
  }
  std::vector<std::thread> threads;
  threads.reserve(count);
  std::mutex errMutex;
  std::exception_ptr firstErr;
  for (std::size_t i = 0; i < count; ++i) {
    threads.emplace_back([&, i]() {
      try {
        body(i);
      } catch (...) {
        std::lock_guard<std::mutex> lock(errMutex);
        if (!firstErr) {
          firstErr = std::current_exception();
        }
      }
    });
  }
  for (std::thread &t : threads) {
    t.join();
  }
  if (firstErr) {
    std::rethrow_exception(firstErr);
  }
}

// ---------------------------------------------------------------------------
// Per-NUMA-socket copier pool + per-device page-locked staging buffers
// ---------------------------------------------------------------------------
// Sharing one bounded copier pool per NUMA node prevents spawning 4 * 32 = 128
// threads on 4-GPU servers while keeping memory copies local to each GPU's socket.
struct MgpuSocketPools {
  std::mutex mutex;
  std::unordered_map<int, std::unique_ptr<ThreadPool>> pools; // numaNode -> pool

  ThreadPool *get(int numaNode, const std::vector<int> &cpus, unsigned maxThreads) {
    if (cpus.empty()) {
      return nullptr;
    }
    std::lock_guard<std::mutex> lock(mutex);
    auto it = pools.find(numaNode);
    if (it != pools.end()) {
      return it->second.get();
    }
    const std::size_t wanted =
        std::max<std::size_t>(Staging::kMinCopyThreads, static_cast<std::size_t>(maxThreads));
    const std::size_t count = std::min<std::size_t>({cpus.size(), std::size_t{16}, wanted});
    if (count <= 1) {
      pools.emplace(numaNode, nullptr);
      return nullptr;
    }
    auto pin = [cpus]() { pinThreadToCpus(cpus); };
    auto pool = std::make_unique<ThreadPool>(static_cast<unsigned>(count - 1), pin);
    ThreadPool *raw = pool.get();
    pools.emplace(numaNode, std::move(pool));
    return raw;
  }
};

inline MgpuSocketPools &mgpuSocketPools() {
  static MgpuSocketPools *instance = new MgpuSocketPools;
  return *instance;
}

struct DeviceStaging {
  static constexpr int kBuffers = 4;
  static constexpr std::size_t kBytes = std::size_t{32} << 20; // 32 MiB per chunk, 128 MiB total

  int device = -1;
  int numaNode = -1;
  std::vector<int> cpus;
  char *block = nullptr;
  char *buffers[kBuffers] = {};
  cudaEvent_t done[kBuffers] = {};
  int h2dCursor = 0;

  // Separate D2H ring for concurrent H2D + D2H in --mgpu-stream (allocated lazily).
  char *d2hBlock = nullptr;
  char *d2hBuffers[kBuffers] = {};
  cudaEvent_t d2hDone[kBuffers] = {};
  int d2hCursor = 0;

  ThreadPool *copiers = nullptr;
  std::once_flag initOnce;
  std::once_flag d2hOnce;

  void prepare(const MgpuDeviceInfo &info, unsigned threads) {
    std::call_once(initOnce, [&]() {
      device = info.device;
      numaNode = info.numaNode;
      cpus = info.cpus;
      // Allocate page-locked memory on the GPU's NUMA node and create events
      // in this GPU's CUDA context.
      std::exception_ptr err;
      std::thread([&]() {
        try {
          pinThreadToCpus(cpus);
          CUDA_CHECK(cudaSetDevice(device));
          block = dt::pinned::allocateHugePinned(kBuffers * kBytes);
          if (!block) {
            throw std::runtime_error("Cannot allocate page-locked staging memory for GPU " +
                                     std::to_string(device));
          }
          for (int i = 0; i < kBuffers; ++i) {
            buffers[i] = block + static_cast<std::size_t>(i) * kBytes;
            CUDA_CHECK(cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming));
          }
        } catch (...) {
          err = std::current_exception();
        }
      }).join();
      if (err) {
        std::rethrow_exception(err);
      }
      copiers = mgpuSocketPools().get(numaNode, cpus, threads);
    });
  }

  void prepareD2h() {
    std::call_once(d2hOnce, [&]() {
      std::exception_ptr err;
      std::thread([&]() {
        try {
          pinThreadToCpus(cpus);
          CUDA_CHECK(cudaSetDevice(device));
          d2hBlock = dt::pinned::allocateHugePinned(kBuffers * kBytes);
          if (!d2hBlock) {
            throw std::runtime_error("Cannot allocate D2H page-locked staging memory for GPU " +
                                     std::to_string(device));
          }
          for (int i = 0; i < kBuffers; ++i) {
            d2hBuffers[i] = d2hBlock + static_cast<std::size_t>(i) * kBytes;
            CUDA_CHECK(cudaEventCreateWithFlags(&d2hDone[i], cudaEventDisableTiming));
          }
        } catch (...) {
          err = std::current_exception();
        }
      }).join();
      if (err) {
        std::rethrow_exception(err);
      }
    });
  }

  ThreadPool &copyPool(ThreadPool &fallback) const { return copiers ? *copiers : fallback; }
};

inline DeviceStaging &deviceStaging(int device) {
  static std::mutex mutex;
  static std::unordered_map<int, DeviceStaging *> *instances =
      new std::unordered_map<int, DeviceStaging *>;
  std::lock_guard<std::mutex> lock(mutex);
  auto it = instances->find(device);
  if (it != instances->end()) {
    return *it->second;
  }
  auto *s = new DeviceStaging;
  instances->emplace(device, s);
  return *s;
}

// Per-device staged H2D upload. Must be called with cudaSetDevice(staging.device) active.
// Cycles across all 4 staging buffers so consecutive feature uploads pipeline without
// stalling on buffer 0, and uses the socket copier pool for >= 1 MiB transfers.
inline cudaEvent_t uploadStagedDev(DeviceStaging &stg, ThreadPool &fallbackPool,
                                   cudaStream_t stream, void *target, const void *source,
                                   std::size_t bytes, bool syncAtEnd = true,
                                   const std::function<void(std::size_t, cudaEvent_t)> &onChunk = {}) {
  constexpr std::size_t kChunk = DeviceStaging::kBytes;
  constexpr std::size_t kPerThread = std::size_t{2} << 20;
  if (bytes == 0) {
    return nullptr;
  }
  const char *from = static_cast<const char *>(source);
  char *to = static_cast<char *>(target);
  ThreadPool &copiers = stg.copyPool(fallbackPool);
  const std::size_t maxParts = std::min<std::size_t>(16, copiers.workerCount() + 1);
  cudaEvent_t lastEvent = nullptr;
  for (std::size_t offset = 0; offset < bytes; offset += kChunk) {
    const int buf = stg.h2dCursor++ % DeviceStaging::kBuffers;
    const std::size_t size = std::min(kChunk, bytes - offset);
    CUDA_CHECK(cudaEventSynchronize(stg.done[buf]));
    char *stage = stg.buffers[buf];
    const std::size_t parts = std::min(maxParts, size / kPerThread);
    if (parts > 1) {
      copiers.parallelFor(parts, [&](std::size_t part) {
        const std::size_t begin = size * part / parts;
        const std::size_t end = size * (part + 1) / parts;
        std::memcpy(stage + begin, from + offset + begin, end - begin);
      });
    } else {
      std::memcpy(stage, from + offset, size);
    }
    CUDA_CHECK(cudaMemcpyAsync(to + offset, stage, size, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaEventRecord(stg.done[buf], stream));
    lastEvent = stg.done[buf];
    if (onChunk) {
      onChunk(offset + size, stg.done[buf]);
    }
  }
  if (syncAtEnd) {
    CUDA_CHECK(cudaStreamSynchronize(stream));
  }
  return lastEvent;
}

// Pipelined multi-region staged D2H download across all 4 staging buffers so a
// batch of columns streams continuously without a per-column synchronization stall.
struct D2hRegion {
  void *dst;
  const void *src;
  std::size_t bytes;
};

inline void downloadRegionsStagedDev(DeviceStaging &stg, ThreadPool &fallbackPool,
                                     cudaStream_t stream, const std::vector<D2hRegion> &regions,
                                     bool useD2hRing = false) {
  if (regions.empty()) {
    return;
  }
  if (useD2hRing) {
    stg.prepareD2h();
  }
  char **bufs = useD2hRing ? stg.d2hBuffers : stg.buffers;
  cudaEvent_t *events = useD2hRing ? stg.d2hDone : stg.done;
  constexpr std::size_t kChunk = DeviceStaging::kBytes;
  constexpr std::size_t kPerThread = std::size_t{2} << 20;

  struct Chunk {
    char *dst;
    const char *src;
    std::size_t size;
  };
  std::vector<Chunk> chunks;
  for (const D2hRegion &r : regions) {
    const char *s = static_cast<const char *>(r.src);
    char *d = static_cast<char *>(r.dst);
    for (std::size_t off = 0; off < r.bytes; off += kChunk) {
      chunks.push_back({d + off, s + off, std::min(kChunk, r.bytes - off)});
    }
  }
  if (chunks.empty()) {
    return;
  }
  ThreadPool &copiers = stg.copyPool(fallbackPool);
  const std::size_t maxParts = std::min<std::size_t>(16, copiers.workerCount() + 1);
  auto enqueue = [&](std::size_t c) {
    const int buf = static_cast<int>(c % DeviceStaging::kBuffers);
    CUDA_CHECK(cudaMemcpyAsync(bufs[buf], chunks[c].src, chunks[c].size,
                               cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaEventRecord(events[buf], stream));
  };
  const std::size_t prefill = std::min<std::size_t>(chunks.size(), DeviceStaging::kBuffers);
  for (std::size_t c = 0; c < prefill; ++c) {
    enqueue(c);
  }
  for (std::size_t c = 0; c < chunks.size(); ++c) {
    const int buf = static_cast<int>(c % DeviceStaging::kBuffers);
    CUDA_CHECK(cudaEventSynchronize(events[buf]));
    const std::size_t size = chunks[c].size;
    char *to = chunks[c].dst;
    const char *stage = bufs[buf];
    const std::size_t parts = std::min(maxParts, size / kPerThread);
    if (parts > 1) {
      copiers.parallelFor(parts, [&](std::size_t part) {
        const std::size_t begin = size * part / parts;
        const std::size_t end = size * (part + 1) / parts;
        std::memcpy(to + begin, stage + begin, end - begin);
      });
    } else {
      std::memcpy(to, stage, size);
    }
    if (c + DeviceStaging::kBuffers < chunks.size()) {
      enqueue(c + DeviceStaging::kBuffers);
    }
  }
}

// Per-device staged D2H download for a single contiguous region.
inline void downloadStagedDev(DeviceStaging &stg, ThreadPool &fallbackPool, cudaStream_t stream,
                              void *target, const void *source, std::size_t bytes,
                              bool useD2hRing = false) {
  if (bytes == 0) {
    return;
  }
  if (bytes <= DeviceStaging::kBytes / 8) {
    CUDA_CHECK(cudaMemcpyAsync(target, source, bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return;
  }
  downloadRegionsStagedDev(stg, fallbackPool, stream, {{target, source, bytes}}, useD2hRing);
}

// ---------------------------------------------------------------------------
// Zero-move NUMA-aware feature assignment
// ---------------------------------------------------------------------------
// Queries which NUMA node each column's host pages already sit on and assigns
// each feature to the least-loaded GPU on that same NUMA node (keeping shard
// sizes balanced within ceil(F/N)). Each shard's feature list is kept in
// strictly ascending global feature order (required by partitionKernel waits).
struct ShardAssignment {
  std::vector<std::vector<std::uint32_t>> shardFeatures; // [gpu] -> sorted global feature ids
  std::vector<int> owner;                                // [globalFeature] -> gpu index
  std::vector<std::uint32_t> localIndex;                 // [globalFeature] -> local index in shard
};

inline int queryPageNumaNode(const void *addr) {
#if defined(__linux__) && defined(SYS_get_mempolicy)
  constexpr unsigned long kMpolFNode = 1ul << 0;
  constexpr unsigned long kMpolFAddr = 1ul << 1;
  int node = -1;
  if (syscall(SYS_get_mempolicy, &node, nullptr, 0ul, const_cast<void *>(addr),
              kMpolFNode | kMpolFAddr) == 0) {
    return node;
  }
#else
  (void)addr;
#endif
  return -1;
}

inline ShardAssignment assignFeaturesNumaAware(const Dataset &train,
                                               const std::vector<MgpuDeviceInfo> &devices) {
  const std::size_t F = train.featureCount();
  const std::size_t N = devices.size();
  ShardAssignment out;
  out.shardFeatures.resize(N);
  out.owner.assign(F, 0);
  out.localIndex.assign(F, 0);

  // Check if devices span more than one distinct valid NUMA node.
  bool multiNuma = false;
  int firstNode = devices[0].numaNode;
  for (std::size_t g = 1; g < N; ++g) {
    if (devices[g].numaNode >= 0 && firstNode >= 0 && devices[g].numaNode != firstNode) {
      multiNuma = true;
      break;
    }
  }
  const std::size_t maxPerGpu = (F + N - 1) / N;
  const bool probeNuma = multiNuma && train.rowCount * sizeof(float) >= (1u << 20);
  std::size_t rrCursor = 0;

  for (std::size_t f = 0; f < F; ++f) {
    int chosen = -1;
    if (probeNuma) {
      // Probe the middle of the column so boundary pages shared with neighbors don't mislead.
      const float *mid = train.values.data() + f * train.rowCount + train.rowCount / 2;
      const int pageNode = queryPageNumaNode(mid);
      if (pageNode >= 0) {
        std::size_t bestLoad = maxPerGpu;
        for (std::size_t g = 0; g < N; ++g) {
          if (devices[g].numaNode == pageNode && out.shardFeatures[g].size() < bestLoad) {
            bestLoad = out.shardFeatures[g].size();
            chosen = static_cast<int>(g);
          }
        }
      }
    }
    if (chosen < 0) {
      // Round-robin fallback among GPUs with minimum load.
      std::size_t minLoad = maxPerGpu + 1;
      for (std::size_t step = 0; step < N; ++step) {
        const std::size_t g = (rrCursor + step) % N;
        if (out.shardFeatures[g].size() < minLoad) {
          minLoad = out.shardFeatures[g].size();
          chosen = static_cast<int>(g);
        }
      }
      rrCursor = (static_cast<std::size_t>(chosen) + 1) % N;
    }
    const auto u = static_cast<std::size_t>(chosen);
    out.owner[f] = chosen;
    out.localIndex[f] = static_cast<std::uint32_t>(out.shardFeatures[u].size());
    out.shardFeatures[u].push_back(static_cast<std::uint32_t>(f));
  }
  return out;
}

// ---------------------------------------------------------------------------
// Global level structures, split selection, and exact kernel dispatch helpers
// ---------------------------------------------------------------------------
struct MgpuLevelNode {
  std::uint32_t node = 0; // NodeStore id
  std::uint32_t begin = 0;
  std::uint32_t count = 0;
  int depth = 0;
  std::vector<std::uint32_t> features; // ascending global feature ids
};

// Same tile numbering as GpuGrower::tileOrder(): nodes > kSmallTile first,
// small nodes (<= kSmallTile) last.
inline std::uint32_t tileOrderMgpu(const std::vector<MgpuLevelNode> &nodes,
                                   std::vector<std::uint32_t> &first) {
  first.resize(nodes.size() + 1);
  std::size_t total = 0;
  std::size_t large = 0;
  for (const bool small : {false, true}) {
    for (std::size_t n = 0; n < nodes.size(); ++n) {
      if ((nodes[n].count <= kSmallTile) == small) {
        first[n] = static_cast<std::uint32_t>(total);
        total += nodes[n].features.size() * ((nodes[n].count + kTile - 1) / kTile);
      }
    }
    large = small ? large : total;
  }
  first[nodes.size()] = static_cast<std::uint32_t>(total);
  return static_cast<std::uint32_t>(large);
}

// Derived globally across the level so every shard/batch uses the exact same
// warp vs block reduction mode as single-GPU.
inline bool globalSegmentWarps(const std::vector<MgpuLevelNode> &level) {
  std::size_t maxTiles = 0;
  for (const MgpuLevelNode &node : level) {
    maxTiles = std::max<std::size_t>(maxTiles, (node.count + kTile - 1) / kTile);
  }
  return maxTiles <= kWarpSegmentTiles;
}

// Filter a global level to only the features belonging to a subset `featureMask`
// (preserving ascending feature order within every node).
inline std::vector<MgpuLevelNode> filterLevelFeatures(const std::vector<MgpuLevelNode> &level,
                                                      const std::vector<std::uint8_t> &mask) {
  std::vector<MgpuLevelNode> out;
  out.resize(level.size());
  for (std::size_t n = 0; n < level.size(); ++n) {
    out[n].node = level[n].node;
    out[n].begin = level[n].begin;
    out[n].count = level[n].count;
    out[n].depth = level[n].depth;
    out[n].features.reserve(level[n].features.size());
    for (const std::uint32_t f : level[n].features) {
      if (mask[f]) {
        out[n].features.push_back(f);
      }
    }
  }
  return out;
}

// Leaf record request routed to either a GPU shard or host spill memory.
struct MgpuLeafSpec {
  std::uint32_t feature; // global feature id holding this node's rows
  std::uint32_t begin;
  std::uint32_t count;
  std::uint32_t leaf;
};

struct GlobalSplitResult {
  std::vector<NodeDesc> nodes;
  std::vector<float> splitLeftValue; // winning cut's leftValue per node (for --mgpu-compact)
  std::vector<MgpuLevelNode> next;
  std::vector<std::pair<std::size_t, int>> nextParent; // (node index in level, side 0/1)
  std::vector<MgpuLeafSpec> leaves;
  bool anyPartition = false;
};

// Run SplitRules::choose() ONCE globally per node over merged cuts in global
// feature order. Guarantees bit-identical decisions across all backends.
inline GlobalSplitResult splitNodesGlobal(
    const std::vector<MgpuLevelNode> &level, const std::vector<std::size_t> &firstSeg,
    const std::vector<std::uint32_t> &segFeature, const std::vector<CutCandidate> &best,
    const std::vector<std::uint32_t> &lefts, const std::vector<std::uint8_t> &constant,
    std::size_t featureCount, int classCount, const SplitRules &rules, NodeStore &store,
    bool recordLeaves, ThreadPool &pool) {
  const std::size_t nodeCount = level.size();
  const std::size_t classes = static_cast<std::size_t>(classCount);
  GlobalSplitResult res;
  res.nodes.resize(nodeCount);
  res.splitLeftValue.assign(nodeCount, 0.0f);

  std::vector<SplitRules::Decision> decisions(nodeCount);
  std::vector<std::size_t> winnerSegs(nodeCount, 0);
  std::vector<std::vector<std::uint32_t>> survivings(nodeCount);

  auto evalNode = [&](std::size_t n, std::vector<CutCandidate> &cuts) {
    const MgpuLevelNode &parent = level[n];
    const std::uint32_t *parentCounts = store.counts(parent.node);
    NodeDesc &desc = res.nodes[n];
    desc = NodeDesc{};
    desc.count = parent.count;
    desc.minChild = rules.minChildRows(parent.count);
    desc.parentWeighted =
        weightedImpurity(parentCounts, classCount, parent.count, rules.criterion(), rules.logTable());

    std::fill(cuts.begin(), cuts.end(), CutCandidate{});
    std::vector<std::uint32_t> &surviving = survivings[n];
    surviving.reserve(firstSeg[n + 1] - firstSeg[n]);
    for (std::size_t s = firstSeg[n]; s < firstSeg[n + 1]; ++s) {
      const std::uint32_t f = segFeature[s];
      cuts[f] = best[s];
      if (!constant[s]) {
        surviving.push_back(f);
      }
    }
    const SplitRules::Decision decision = rules.choose(cuts.data(), featureCount, parent.count);
    decisions[n] = decision;
    if (decision.feature >= 0) {
      std::size_t winnerSeg = firstSeg[n];
      for (std::size_t s = firstSeg[n]; s < firstSeg[n + 1]; ++s) {
        if (static_cast<int>(segFeature[s]) == decision.feature) {
          winnerSeg = s;
          break;
        }
      }
      winnerSegs[n] = winnerSeg;
      desc.splitFeature = decision.feature;
      desc.leftCount = decision.leftCount;
      desc.marksRight = 2 * std::size_t{decision.leftCount} > parent.count;
      res.splitLeftValue[n] = best[winnerSeg].leftValue;
    }
  };

  if (nodeCount >= 16) {
    const std::size_t workers =
        std::min<std::size_t>(nodeCount, static_cast<std::size_t>(pool.workerCount()) + 1);
    const std::size_t perWorker = (nodeCount + workers - 1) / workers;
    pool.parallelFor(workers, [&](std::size_t w) {
      const std::size_t begin = w * perWorker;
      const std::size_t end = std::min(nodeCount, begin + perWorker);
      if (begin >= end) {
        return;
      }
      std::vector<CutCandidate> cuts(featureCount);
      for (std::size_t n = begin; n < end; ++n) {
        evalNode(n, cuts);
      }
    });
  } else {
    std::vector<CutCandidate> cuts(featureCount);
    for (std::size_t n = 0; n < nodeCount; ++n) {
      evalNode(n, cuts);
    }
  }

  std::vector<std::uint32_t> childCounts(2 * classes);
  for (std::size_t n = 0; n < nodeCount; ++n) {
    const MgpuLevelNode &parent = level[n];
    const SplitRules::Decision &decision = decisions[n];
    if (decision.feature < 0) {
      if (recordLeaves && !parent.features.empty()) {
        res.leaves.push_back({parent.features[0], parent.begin, parent.count, parent.node});
      }
      continue;
    }
    NodeDesc &desc = res.nodes[n];
    const std::uint32_t *parentCounts = store.counts(parent.node);
    const std::size_t winnerSeg = winnerSegs[n];

    std::uint32_t *leftCounts = childCounts.data();
    std::uint32_t *rightCounts = leftCounts + classes;
    std::copy_n(lefts.data() + winnerSeg * classes, classes, leftCounts);
    for (std::size_t k = 0; k < classes; ++k) {
      rightCounts[k] = parentCounts[k] - leftCounts[k];
    }
    const std::uint32_t leftId = store.add(leftCounts);
    const std::uint32_t rightId = store.add(rightCounts);
    Node &node = store.node(parent.node);
    node.feature = decision.feature;
    node.threshold = decision.threshold;
    node.left = leftId;
    node.right = rightId;

    for (const bool left : {true, false}) {
      const std::uint32_t begin = left ? parent.begin : parent.begin + decision.leftCount;
      const std::uint32_t count = left ? decision.leftCount : parent.count - decision.leftCount;
      const int depth = parent.depth + 1;
      if (rules.isTerminal(left ? leftCounts : rightCounts, count, depth)) {
        if (recordLeaves) {
          res.leaves.push_back({static_cast<std::uint32_t>(decision.feature), begin, count,
                                left ? leftId : rightId});
        }
        continue;
      }
      desc.partition = 1;
      res.next.push_back({left ? leftId : rightId, begin, count, depth, survivings[n]});
      res.nextParent.emplace_back(n, left ? 0 : 1);
    }
    res.anyPartition = res.anyPartition || desc.partition != 0;
  }
  return res;
}

// Largest IEEE-754 float whose double value is <= t (for non-NaN t).
inline float floorDoubleToFloat(double t) {
  if (t == std::numeric_limits<double>::infinity()) {
    return std::numeric_limits<float>::infinity();
  }
  if (t >= static_cast<double>(std::numeric_limits<float>::max())) {
    return std::numeric_limits<float>::max();
  }
  if (t < static_cast<double>(-std::numeric_limits<float>::max())) {
    return -std::numeric_limits<float>::infinity();
  }
  float f = static_cast<float>(t);
  if (static_cast<double>(f) > t) {
    f = std::nextafter(f, -std::numeric_limits<float>::infinity());
  }
  return f;
}

// Build exact C4.5 DistinctValues containing the snapped training values for
// every internal-node threshold appearing in `tree`.
//
// Why this is 100% identical to extracting all distinct values of every feature:
// c45UseTrainingValueThresholds() only looks up `max { v in train[:, f] : v <= t }`
// for internal nodes `(f, t)` present in `tree` (after optional collapse, which
// only removes internal nodes). Storing the sorted unique set S(f) of those exact
// maxima satisfies `max { x in S(f) : x <= t } == max { v in train[:, f] : v <= t }`
// for every internal node, while avoiding multi-GB DeviceSelect::Unique + D2H +
// host merges on wide continuous datasets like SOREL-20M (~13.6 GiB -> <16 KiB).
inline void buildTreeDistinctFromHost(
    const Dataset &train, const Tree &tree, ThreadPool &pool, DistinctValues &out,
    const std::vector<std::vector<float>> *precomputedDistinct = nullptr) {
  const std::size_t F = train.featureCount();
  const std::size_t rows = train.rowCount;
  out.offsets.assign(F + 1, 0);
  out.values.clear();
  if (F == 0 || rows == 0 || tree.nodes.empty()) {
    return;
  }

  std::vector<std::vector<float>> tfsByFeat(F);
  for (const Node &node : tree.nodes) {
    if (!node.isLeaf() && !std::isnan(node.threshold)) {
      tfsByFeat[static_cast<std::size_t>(node.feature)].push_back(
          floorDoubleToFloat(node.threshold));
    }
  }

  struct UsedFeat {
    std::size_t feature;
    std::vector<float> tfs;
  };
  std::vector<UsedFeat> used;
  std::vector<std::vector<float>> snapped(F);
  for (std::size_t f = 0; f < F; ++f) {
    if (tfsByFeat[f].empty()) {
      continue;
    }
    if (precomputedDistinct && f < precomputedDistinct->size() &&
        !(*precomputedDistinct)[f].empty()) {
      snapped[f] = (*precomputedDistinct)[f];
      continue;
    }
    auto &tfs = tfsByFeat[f];
    std::sort(tfs.begin(), tfs.end());
    tfs.erase(std::unique(tfs.begin(), tfs.end()), tfs.end());
    used.push_back({f, std::move(tfs)});
  }

  if (!used.empty()) {
    const std::size_t kChunkRows = 1u << 20; // 4 MiB per chunk
    const std::size_t chunksPerFeat =
        std::clamp<std::size_t>((rows + kChunkRows - 1) / kChunkRows, 1, 32);
    const std::size_t strideRows = (rows + chunksPerFeat - 1) / chunksPerFeat;

    std::vector<std::size_t> bucketOffset(used.size() + 1, 0);
    for (std::size_t u = 0; u < used.size(); ++u) {
      bucketOffset[u + 1] = bucketOffset[u] + used[u].tfs.size();
    }
    const std::size_t totalBuckets = bucketOffset[used.size()];
    const float negInf = -std::numeric_limits<float>::infinity();
    std::vector<float> chunkBest(chunksPerFeat * totalBuckets, negInf);

    pool.parallelFor(used.size() * chunksPerFeat, [&](std::size_t task) {
      const std::size_t u = task / chunksPerFeat;
      const std::size_t c = task % chunksPerFeat;
      const std::size_t start = c * strideRows;
      const std::size_t end = std::min(rows, start + strideRows);
      if (start >= end) {
        return;
      }
      const float *col = train.column(used[u].feature);
      const std::vector<float> &tfs = used[u].tfs;
      const std::size_t k = tfs.size();
      float *dst = chunkBest.data() + c * totalBuckets + bucketOffset[u];
      if (k == 1) {
        const float tf0 = tfs[0];
        float best = negInf;
        for (std::size_t r = start; r < end; ++r) {
          const float v = col[r];
          if (v <= tf0 && v > best) {
            best = v;
          }
        }
        dst[0] = best;
      } else if (k <= 8) {
        const float tfLast = tfs[k - 1];
        float local[8];
        for (std::size_t j = 0; j < k; ++j) {
          local[j] = negInf;
        }
        for (std::size_t r = start; r < end; ++r) {
          const float v = col[r];
          if (v <= tfLast) {
            std::size_t b = 0;
            while (v > tfs[b]) {
              ++b;
            }
            if (v > local[b]) {
              local[b] = v;
            }
          }
        }
        for (std::size_t j = 0; j < k; ++j) {
          dst[j] = local[j];
        }
      } else {
        const float tfLast = tfs[k - 1];
        for (std::size_t r = start; r < end; ++r) {
          const float v = col[r];
          if (v <= tfLast) {
            const auto it = std::lower_bound(tfs.begin(), tfs.end(), v);
            const std::size_t b = static_cast<std::size_t>(it - tfs.begin());
            if (v > dst[b]) {
              dst[b] = v;
            }
          }
        }
      }
    });

    for (std::size_t u = 0; u < used.size(); ++u) {
      const std::size_t f = used[u].feature;
      const std::size_t k = used[u].tfs.size();
      const std::size_t bOff = bucketOffset[u];
      std::vector<float> best(k, negInf);
      for (std::size_t c = 0; c < chunksPerFeat; ++c) {
        const float *src = chunkBest.data() + c * totalBuckets + bOff;
        for (std::size_t j = 0; j < k; ++j) {
          if (src[j] > best[j]) {
            best[j] = src[j];
          }
        }
      }
      bool hasNegInf = false;
      if (best[0] == negInf) {
        const float *col = train.column(f);
        for (std::size_t r = 0; r < rows; ++r) {
          if (col[r] == negInf) {
            hasNegInf = true;
            break;
          }
        }
      }
      std::vector<float> &vals = snapped[f];
      vals.reserve(k);
      float running = negInf;
      bool hasRunning = hasNegInf;
      for (std::size_t j = 0; j < k; ++j) {
        if (best[j] > running) {
          running = best[j];
          hasRunning = true;
        }
        if (hasRunning) {
          const float norm = (running == 0.0f) ? 0.0f : running;
          if (vals.empty() || vals.back() != norm) {
            vals.push_back(norm);
          }
        }
      }
    }
  }

  for (std::size_t f = 0; f < F; ++f) {
    out.offsets[f + 1] = out.offsets[f] + snapped[f].size();
  }
  out.values.resize(out.offsets[F]);
  for (std::size_t f = 0; f < F; ++f) {
    std::copy_n(snapped[f].data(), snapped[f].size(), out.values.data() + out.offsets[f]);
  }
}

// Kernel dispatch wrappers shared across all multi-GPU backends.
template <int MAXK>
inline void launchHistogramStream(cudaStream_t stream, const Entry *columns,
                                  const Segment *segments, const std::uint32_t *tileSegment,
                                  const std::uint8_t *constant, const NodeDesc *nodes,
                                  const ScanParams &params, std::uint32_t *tileHist,
                                  std::uint32_t *tileTries, std::uint32_t tiles) {
  if (tiles == 0) {
    return;
  }
  tileHistogramKernel<MAXK><<<tiles, kThreads, 0, stream>>>(
      columns, segments, tileSegment, constant, nodes, params, tileHist, tileTries);
  CUDA_CHECK(cudaGetLastError());
}

inline void dispatchHistogramStream(int classCount, cudaStream_t stream, const Entry *columns,
                                    const Segment *segments, const std::uint32_t *tileSegment,
                                    const std::uint8_t *constant, const NodeDesc *nodes,
                                    const ScanParams &params, std::uint32_t *tileHist,
                                    std::uint32_t *tileTries, std::uint32_t tiles) {
  if (classCount <= 2)
    launchHistogramStream<2>(stream, columns, segments, tileSegment, constant, nodes, params,
                             tileHist, tileTries, tiles);
  else if (classCount <= 4)
    launchHistogramStream<4>(stream, columns, segments, tileSegment, constant, nodes, params,
                             tileHist, tileTries, tiles);
  else if (classCount == 7)
    launchHistogramStream<7>(stream, columns, segments, tileSegment, constant, nodes, params,
                             tileHist, tileTries, tiles);
  else if (classCount <= 8)
    launchHistogramStream<8>(stream, columns, segments, tileSegment, constant, nodes, params,
                             tileHist, tileTries, tiles);
  else if (classCount == 10)
    launchHistogramStream<10>(stream, columns, segments, tileSegment, constant, nodes, params,
                              tileHist, tileTries, tiles);
  else if (classCount <= 16)
    launchHistogramStream<16>(stream, columns, segments, tileSegment, constant, nodes, params,
                              tileHist, tileTries, tiles);
  else if (classCount <= 32)
    launchHistogramStream<32>(stream, columns, segments, tileSegment, constant, nodes, params,
                              tileHist, tileTries, tiles);
  else
    launchHistogramStream<64>(stream, columns, segments, tileSegment, constant, nodes, params,
                              tileHist, tileTries, tiles);
}

template <int MAXK>
inline void launchScansStream(cudaStream_t stream, const Entry *src, const Segment *segments,
                              const std::uint32_t *tileSegment, const std::uint8_t *constant,
                              const NodeDesc *nodes, const ScanParams &params,
                              const std::uint32_t *tileHist, const std::uint32_t *nodeCounts,
                              double *tileUpperBuf, double *tileLowerBuf, double *segmentLowerBuf,
                              unsigned long long *nodeLowerBuf, BestCut *tileBest,
                              std::uint32_t *tileTries, CutCandidate *segmentBest,
                              std::uint32_t *segmentLeft, std::uint32_t tiles,
                              std::uint32_t smallCount, std::uint32_t segmentCount,
                              std::size_t nodeCount, bool segmentWarps, bool isCart) {
  if (segmentCount == 0 || tiles == 0) {
    return;
  }
  const unsigned segmentBlocks =
      segmentWarps ? (segmentCount + kWarps - 1) / kWarps : segmentCount;
  const double *tileUpper = nullptr;
  const double *segmentLower = nullptr;
  if (params.classCount == 2) {
    tileBoundKernel<<<(tiles + 255) / 256, 256, 0, stream>>>(
        src, segments, tiles, tileSegment, constant, nodes, params, tileHist, nodeCounts,
        tileUpperBuf, tileLowerBuf);
    CUDA_CHECK(cudaGetLastError());
    (segmentWarps ? segmentMaxKernel<double, true> : segmentMaxKernel<double, false>)<<<
        segmentBlocks, kThreads, 0, stream>>>(segments, tileLowerBuf, segmentLowerBuf,
                                              segmentCount);
    CUDA_CHECK(cudaGetLastError());
    if (isCart && nodeLowerBuf) {
      const unsigned blocks = (segmentCount + 255) / 256;
      CUDA_CHECK(
          cudaMemsetAsync(nodeLowerBuf, 0, nodeCount * sizeof(unsigned long long), stream));
      nodeLowerKernel<<<blocks, 256, 0, stream>>>(segments, segmentLowerBuf, segmentCount,
                                                  nodeLowerBuf);
      segmentNodeLowerKernel<<<blocks, 256, 0, stream>>>(segments, nodeLowerBuf, segmentCount,
                                                         segmentLowerBuf);
      CUDA_CHECK(cudaGetLastError());
    }
    tileUpper = tileUpperBuf;
    segmentLower = segmentLowerBuf;
  }
  const std::uint32_t large = tiles - smallCount;
  if (smallCount > 0) {
    tileExactSmallKernel<MAXK><<<(smallCount + kWarps - 1) / kWarps, kThreads, 0, stream>>>(
        src, segments, tileSegment, constant, nodes, params, tileHist, nodeCounts, tileUpper,
        segmentLower, tileBest, tileTries, large, smallCount);
    CUDA_CHECK(cudaGetLastError());
  }
  if (large > 0) {
    tileExactKernel<MAXK><<<large, kThreads, 0, stream>>>(
        src, segments, tileSegment, constant, nodes, params, tileHist, nodeCounts, tileUpper,
        segmentLower, tileBest, tileTries);
    CUDA_CHECK(cudaGetLastError());
  }
  (segmentWarps ? segmentBestKernel<true> : segmentBestKernel<false>)<<<segmentBlocks, kThreads, 0,
                                                                        stream>>>(
      src, segments, params, tileHist, tileBest, tileTries, segmentBest, segmentLeft,
      segmentCount);
  CUDA_CHECK(cudaGetLastError());
}

inline void dispatchScansStream(int classCount, cudaStream_t stream, const Entry *src,
                                const Segment *segments, const std::uint32_t *tileSegment,
                                const std::uint8_t *constant, const NodeDesc *nodes,
                                const ScanParams &params, const std::uint32_t *tileHist,
                                const std::uint32_t *nodeCounts, double *tileUpperBuf,
                                double *tileLowerBuf, double *segmentLowerBuf,
                                unsigned long long *nodeLowerBuf, BestCut *tileBest,
                                std::uint32_t *tileTries, CutCandidate *segmentBest,
                                std::uint32_t *segmentLeft, std::uint32_t tiles,
                                std::uint32_t smallCount, std::uint32_t segmentCount,
                                std::size_t nodeCount, bool segmentWarps, bool isCart) {
  if (classCount <= 2)
    launchScansStream<2>(stream, src, segments, tileSegment, constant, nodes, params, tileHist,
                         nodeCounts, tileUpperBuf, tileLowerBuf, segmentLowerBuf, nodeLowerBuf,
                         tileBest, tileTries, segmentBest, segmentLeft, tiles, smallCount,
                         segmentCount, nodeCount, segmentWarps, isCart);
  else if (classCount <= 4)
    launchScansStream<4>(stream, src, segments, tileSegment, constant, nodes, params, tileHist,
                         nodeCounts, tileUpperBuf, tileLowerBuf, segmentLowerBuf, nodeLowerBuf,
                         tileBest, tileTries, segmentBest, segmentLeft, tiles, smallCount,
                         segmentCount, nodeCount, segmentWarps, isCart);
  else if (classCount == 7)
    launchScansStream<7>(stream, src, segments, tileSegment, constant, nodes, params, tileHist,
                         nodeCounts, tileUpperBuf, tileLowerBuf, segmentLowerBuf, nodeLowerBuf,
                         tileBest, tileTries, segmentBest, segmentLeft, tiles, smallCount,
                         segmentCount, nodeCount, segmentWarps, isCart);
  else if (classCount <= 8)
    launchScansStream<8>(stream, src, segments, tileSegment, constant, nodes, params, tileHist,
                         nodeCounts, tileUpperBuf, tileLowerBuf, segmentLowerBuf, nodeLowerBuf,
                         tileBest, tileTries, segmentBest, segmentLeft, tiles, smallCount,
                         segmentCount, nodeCount, segmentWarps, isCart);
  else if (classCount == 10)
    launchScansStream<10>(stream, src, segments, tileSegment, constant, nodes, params, tileHist,
                          nodeCounts, tileUpperBuf, tileLowerBuf, segmentLowerBuf, nodeLowerBuf,
                          tileBest, tileTries, segmentBest, segmentLeft, tiles, smallCount,
                          segmentCount, nodeCount, segmentWarps, isCart);
  else if (classCount <= 16)
    launchScansStream<16>(stream, src, segments, tileSegment, constant, nodes, params, tileHist,
                          nodeCounts, tileUpperBuf, tileLowerBuf, segmentLowerBuf, nodeLowerBuf,
                          tileBest, tileTries, segmentBest, segmentLeft, tiles, smallCount,
                          segmentCount, nodeCount, segmentWarps, isCart);
  else if (classCount <= 32)
    launchScansStream<32>(stream, src, segments, tileSegment, constant, nodes, params, tileHist,
                          nodeCounts, tileUpperBuf, tileLowerBuf, segmentLowerBuf, nodeLowerBuf,
                          tileBest, tileTries, segmentBest, segmentLeft, tiles, smallCount,
                          segmentCount, nodeCount, segmentWarps, isCart);
  else
    launchScansStream<64>(stream, src, segments, tileSegment, constant, nodes, params, tileHist,
                          nodeCounts, tileUpperBuf, tileLowerBuf, segmentLowerBuf, nodeLowerBuf,
                          tileBest, tileTries, segmentBest, segmentLeft, tiles, smallCount,
                          segmentCount, nodeCount, segmentWarps, isCart);
}

// Optional env override for testing spill / batch paths on small golden datasets.
inline std::size_t envSize(const char *name, std::size_t fallback = 0) {
  const char *val = std::getenv(name);
  if (!val || !*val) {
    return fallback;
  }
  char *end = nullptr;
  const unsigned long long parsed = std::strtoull(val, &end, 10);
  return (end && *end == '\0') ? static_cast<std::size_t>(parsed) : fallback;
}

} // namespace

} // namespace dt
