#pragma once

// Page-locked host memory for staged copies to and from the GPU, and the
// CPUs of the GPU's NUMA node. Plain C++ on the CUDA runtime, no other part
// of ./tree: ./tree's staging buffers (gpu_host.cuh, Staging) and the GPU
// libraries' upload in the benchmarks (bench/tools/adapters/uploader.cpp) both
// use it, so both get the same buffers.

#include <cuda_runtime.h>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <sched.h>
#include <string>
#include <sys/mman.h>
#include <vector>

namespace dt::pinned {

// The CPUs of the current GPU's NUMA node that this process may use; empty
// if that is unknown or the machine has a single node.
inline std::vector<int> gpuNodeCpus() {
  int device = 0;
  char busId[32] = {};
  if (cudaGetDevice(&device) != cudaSuccess ||
      cudaDeviceGetPCIBusId(busId, sizeof busId, device) != cudaSuccess) {
    return {};
  }
  std::string id(busId);
  std::transform(id.begin(), id.end(), id.begin(), [](unsigned char c) { return std::tolower(c); });
  int node = -1;
  if (std::FILE *file = std::fopen(("/sys/bus/pci/devices/" + id + "/numa_node").c_str(), "r")) {
    if (std::fscanf(file, "%d", &node) != 1) {
      node = -1;
    }
    std::fclose(file);
  }
  std::FILE *file =
      node < 0 ? nullptr
               : std::fopen(("/sys/devices/system/node/node" + std::to_string(node) + "/cpulist").c_str(), "r");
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
    return {}; // one node (or only its CPUs allowed): nothing to choose
  }
  return cpus;
}

// `bytes` of page-locked memory on the calling thread's NUMA node: 2 MiB
// aligned memory on huge pages, page-locked with cudaHostRegister.
// Page-locking faults the pages in, with huge pages 4x faster than 4 KiB
// pages (gpu_host.cuh, PinnedBuffer): for 128 MiB on the A100 node 14-17 ms
// instead of 60-70 ms as four cudaMallocHost buffers
// (docs/experiments/2026-12-p05-staging-buffers.md). If registering fails,
// the runtime's own page-locked memory (cudaMallocHost). Null if neither
// works. Never freed: the staging buffers live as long as the process.
inline char *allocateHugePinned(std::size_t bytes) {
  constexpr std::size_t kHuge = std::size_t{2} << 20;
  const std::size_t rounded = (bytes + kHuge - 1) / kHuge * kHuge;
  void *mapped = mmap(nullptr, rounded + kHuge, PROT_READ | PROT_WRITE,
                      MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  if (mapped == MAP_FAILED) {
    return nullptr;
  }
  const auto address = reinterpret_cast<std::uintptr_t>(mapped);
  const std::uintptr_t aligned = (address + kHuge - 1) / kHuge * kHuge;
  if (aligned > address) {
    munmap(mapped, aligned - address);
  }
  if (const std::uintptr_t tail = address + rounded + kHuge - (aligned + rounded); tail > 0) {
    munmap(reinterpret_cast<void *>(aligned + rounded), tail);
  }
  char *memory = reinterpret_cast<char *>(aligned);
  madvise(memory, rounded, MADV_HUGEPAGE); // only a hint
  if (cudaHostRegister(memory, rounded, cudaHostRegisterDefault) == cudaSuccess) {
    return memory;
  }
  (void)cudaGetLastError(); // cannot register: the runtime's own page-locked memory
  munmap(memory, rounded);
  void *fallback = nullptr;
  if (cudaMallocHost(&fallback, bytes) != cudaSuccess) {
    (void)cudaGetLastError();
    return nullptr;
  }
  return static_cast<char *>(fallback);
}

} // namespace dt::pinned
