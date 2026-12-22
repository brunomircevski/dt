// Linked into the CPU-only build (make cpu) instead of gpu_grower.cu.

#include "build/grower.h"

#include <stdexcept>

namespace dt {

double gpuPrepare(int) { return 0.0; }

double mgpuPrepare(int) { return 0.0; }

std::unique_ptr<Grower> makeGpuGrower(const Dataset &, const Options &, ThreadPool &, GpuSetupTimings &,
                                      Dataset *) {
  throw std::runtime_error("This binary was built without CUDA (use `make` instead of "
                           "`make cpu`), or pick --parallel, --optimized or --baseline.");
}

std::unique_ptr<Grower> makeMgpuGrower(const Dataset &, const Options &, ThreadPool &,
                                       GpuSetupTimings &) {
  throw std::runtime_error("This binary was built without CUDA (use `make` instead of "
                           "`make cpu`), or pick --parallel, --optimized or --baseline.");
}

} // namespace dt
