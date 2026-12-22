// Multi-GPU tree builders (--mgpu, --mgpu-stream, --mgpu-compact).
//
// Compiled as a separate CUDA translation unit so the existing single-GPU
// builder (gpu_grower.cu) stays untouched while reusing gpu_host.cuh and
// gpu_kernels.cuh directly.

#include "build/gpu_host.cuh"
#include "build/gpu_kernels.cuh"
#include "build/grower.h"
#include "build/mgpu_common.cuh"
#include "build/mgpu_compact.cuh"
#include "build/mgpu_shard.cuh"

#include <chrono>
#include <memory>
#include <stdexcept>

namespace dt {

double mgpuPrepare(int gpuCount) {
  const auto start = std::chrono::steady_clock::now();
  int available = 0;
  if (cudaGetDeviceCount(&available) == cudaSuccess && available > 0) {
    // The same devices the growers' setup picks.
    const std::vector<MgpuDeviceInfo> devices =
        discoverMgpuDevices(std::clamp(gpuCount, 1, available));
    runParallelIndices(devices.size(), [&](std::size_t idx) {
      CUDA_CHECK(cudaSetDevice(devices[idx].device));
      CUDA_CHECK(cudaFree(nullptr));
    });
    (void)cudaSetDevice(devices[0].device);
  }
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
}

std::unique_ptr<Grower> makeMgpuGrower(const Dataset &train, const Options &options,
                                       ThreadPool &pool, GpuSetupTimings &setup) {
  switch (options.gpu.mode) {
  case GpuMode::Shard:
    return std::make_unique<MgpuShardGrower>(train, options, pool, setup, /*allowStream=*/false);
  case GpuMode::Stream:
    return std::make_unique<MgpuShardGrower>(train, options, pool, setup, /*allowStream=*/true);
  case GpuMode::Compact:
    return std::make_unique<MgpuCompactGrower>(train, options, pool, setup);
  case GpuMode::Single:
    break;
  }
  throw std::logic_error("makeMgpuGrower called with GpuMode::Single");
}

} // namespace dt
