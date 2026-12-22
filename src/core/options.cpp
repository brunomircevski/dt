#include "core/options.h"
#include "core/thread_pool.h"

#include <algorithm>
#include <sched.h>
#include <initializer_list>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace dt {

const char *backendName(Backend backend) {
  switch (backend) {
  case Backend::Simple: return "baseline";
  case Backend::Serial: return "optimized";
  case Backend::Multicore: return "parallel";
  case Backend::Gpu: return "gpu-only";
  case Backend::Hybrid: return "hybrid";
  }
  return "unknown";
}

std::string backendName(const Options &options) {
  if (options.backend == Backend::Gpu && options.gpu.mode != GpuMode::Single) {
    const std::string n = std::to_string(options.gpu.gpuCount);
    switch (options.gpu.mode) {
    case GpuMode::Shard: return "mgpu(" + n + ")";
    case GpuMode::Stream: return "mgpu-stream(" + n + ")";
    case GpuMode::Compact: return "mgpu-compact(" + n + ")";
    case GpuMode::Single: break;
    }
  }
  return backendName(options.backend);
}

const char *algorithmName(Algorithm algorithm) {
  switch (algorithm) {
  case Algorithm::Cart: return "CART";
  case Algorithm::C45: return "C4.5";
  }
  return "unknown";
}

unsigned threadCount(const Options &options) {
  if (options.parallel.threads > 0) {
    return static_cast<unsigned>(options.parallel.threads);
  }
  // The CPUs this process may run on (taskset, numactl --cpunodebind, a
  // SLURM allocation), not every CPU of the machine.
  // (as before any thread was pinned: processCpus()).
  const cpu_set_t &allowed = processCpus();
  if (CPU_COUNT(&allowed) > 0) {
    return static_cast<unsigned>(CPU_COUNT(&allowed));
  }
  return std::max(1u, std::thread::hardware_concurrency());
}

std::size_t handoffRows(const Options &options, std::size_t features) {
  const GpuOptions &gpu = options.gpu;
  if (options.backend == Backend::Gpu) {
    return 1;
  }
  if (gpu.handoffRows > 0) {
    return gpu.handoffRows;
  }
  std::size_t rows = std::min(features * GpuOptions::kHandoffRowsPerFeature,
                              GpuOptions::kMaxHandoffRows);
  if (options.maxDepth >= 0) { // a depth limit: at most 2^D, and at most kMaxLimitedHandoffRows
    std::size_t cap = GpuOptions::kMaxLimitedHandoffRows;
    if (options.maxDepth < 63) {
      cap = std::min(cap, std::size_t{1} << options.maxDepth);
    }
    rows = std::min(rows, cap);
  }
  return std::max(rows, GpuOptions::kMinHandoffRows);
}

void printUsage(const char *program) {
  std::cout
      << "Usage: " << program << " [options] dataset.csv|dataset.f32\n"
      << "\n"
      << "Backend (default --parallel), the paper's five implementations:\n"
      << "  --baseline               Serial Baseline: one thread, the textbook algorithm\n"
      << "  --optimized              Serial Optimized: one thread, presorted columns\n"
      << "  --parallel               Parallel CPU: every CPU thread (see --threads)\n"
      << "  --gpu-only               GPU-Only: every node on the GPU (the CPU threads\n"
      << "                           feed the GPU and prune)\n"
      << "  --hybrid                 Hybrid: large nodes on the GPU, small subtrees on\n"
      << "                           the CPU threads\n"
      << "  --mgpu N                 Multi-GPU feature-sharded across N GPUs (pooled VRAM)\n"
      << "  --mgpu-stream N          Multi-GPU feature-sharded across N GPUs with\n"
      << "                           VRAM-cached out-of-core streaming (N >= 1)\n"
      << "  --mgpu-compact N         Multi-GPU 4-byte raw feature-sharded across N GPUs\n"
      << "                           with on-the-fly segmented GPU sort (2x VRAM)\n"
      << "\n"
      << "Algorithm (default --cart):\n"
      << "  --cart                   CART (Gini index)\n"
      << "  --c45                    C4.5 (gain ratio)\n"
      << "\n"
      << "Tree:\n"
      << "  -d, --max-depth N        depth limit (-1 = unlimited, the default)\n"
      << "  --min-leaf N             every child keeps at least N rows (default: 1 for\n"
      << "                           CART, 2 for C4.5)\n"
      << "  --prune X                prune the grown tree (default: no pruning).\n"
      << "                           CART: cost-complexity pruning, X = alpha (>= 0,\n"
      << "                           e.g. 0.00001). C4.5: error-based pruning with\n"
      << "                           subtree raising, X = the confidence factor (in\n"
      << "                           (0, 1); the c4.5 program's default is 0.25).\n"
      << "                           Unpruned C4.5 still collapses splits that do not\n"
      << "                           reduce the training errors.\n"
      << "\n"
      << "Data:\n"
      << "  --rows N                 use only the first N rows of the dataset\n"
      << "  --test FILE              test set: a CSV or .f32 file with the same features\n"
      << "  --test-last N            test set: the last N rows of the training file\n"
      << "  --holdout F              test set: a random fraction F of the rows\n"
      << "  --seed N                 random seed for the holdout split (default 1)\n"
      << "  A path ending in .f32 is a binary dataset (X.f32: row-major float32,\n"
      << "  X.y.i32: int32 class index per row, meta.json: the names, as\n"
      << "  bench/tools/prepare.py writes them); any other path is a CSV.\n"
      << "\n"
      << "Run:\n"
      << "  --threads N              CPU threads for loading, evaluation and (parallel,\n"
      << "                           gpu-only, hybrid) training (0 = every CPU it may run on)\n"
      << "  --handoff-rows N         --hybrid: smaller nodes go to the CPU threads\n"
      << "                           (default: " << GpuOptions::kHandoffRowsPerFeature
      << " x features, at least " << GpuOptions::kMinHandoffRows << ", at most "
      << GpuOptions::kMaxHandoffRows << ";\n"
      << "                           with a depth limit D at most 2^D and "
      << GpuOptions::kMaxLimitedHandoffRows << ")\n"
      << "\n"
      << "Output:\n"
      << "  --dump FILE              write the tree as text\n"
      << "  --no-accuracy            skip the training and test accuracy after training\n"
      << "  --profile FILE           write where the training time goes as JSON: phases,\n"
      << "                           thread time per kind of work, GPU kernels and copies\n"
      << "\n"
      << "Benchmarking (energy runs):\n"
      << "  --repeat N               train N trees in a row on the loaded data, each one\n"
      << "                           as a fresh process's only tree, and print each one's\n"
      << "                           time and Unix start/end\n"
      << "  --repeat-warmup S        with --repeat: keep the threads busy for S seconds\n"
      << "                           before each tree (as the CSV load does)\n"
      << "  --warm-up                train one untimed tree first, then the timed one\n"
      << "                           in the same (now warm) process\n";
}

namespace {

// Small cursor over argv that turns "missing value" into a clear error.
class ArgReader {
public:
  ArgReader(int argc, char *argv[]) : argc_(argc), argv_(argv) {}

  bool done() const { return index_ >= argc_; }
  std::string next() { return argv_[index_++]; }

  std::string value(const std::string &flag) {
    if (done()) {
      throw std::runtime_error("Option " + flag + " requires a value");
    }
    return next();
  }

private:
  int argc_;
  char **argv_;
  int index_ = 1;
};

long long parseInteger(const std::string &flag, const std::string &text, long long minimum) {
  try {
    std::size_t used = 0;
    const long long value = std::stoll(text, &used);
    if (used != text.size() || value < minimum) {
      throw std::invalid_argument(text);
    }
    return value;
  } catch (const std::logic_error &) {
    throw std::runtime_error("Option " + flag + " expects an integer >= " +
                             std::to_string(minimum) + ", got '" + text + "'");
  }
}

std::size_t parseCount(const std::string &flag, const std::string &text) {
  return static_cast<std::size_t>(parseInteger(flag, text, 0));
}

double parseReal(const std::string &flag, const std::string &text) {
  try {
    std::size_t used = 0;
    const double value = std::stod(text, &used);
    if (used != text.size()) {
      throw std::invalid_argument(text);
    }
    return value;
  } catch (const std::logic_error &) {
    throw std::runtime_error("Option " + flag + " expects a number, got '" + text + "'");
  }
}

// The flags of `group` that were given, in the group's order.
std::vector<std::string> givenOf(const std::set<std::string> &given,
                                 std::initializer_list<const char *> group) {
  std::vector<std::string> found;
  for (const char *flag : group) {
    if (given.count(flag) > 0) {
      found.push_back(flag);
    }
  }
  return found;
}

// A flag the chosen algorithm or backend would ignore, or two flags that
// contradict each other, is an error rather than silently dropped. Checked
// once every flag is read, so their order does not matter.
void checkFlagCombination(const Options &options, const std::set<std::string> &given) {
  for (const auto &group :
       {givenOf(given, {"--baseline", "--optimized", "--parallel", "--gpu-only", "--hybrid",
                        "--mgpu", "--mgpu-stream", "--mgpu-compact"}),
        givenOf(given, {"--cart", "--c45"})}) {
    if (group.size() > 1) {
      throw std::runtime_error("Options " + group[0] + " and " + group[1] +
                               " contradict each other; give only one");
    }
  }
  // `flags` must not be given in this configuration.
  auto refuse = [&](std::initializer_list<const char *> flags, const std::string &reason) {
    const std::vector<std::string> found = givenOf(given, flags);
    if (!found.empty()) {
      throw std::runtime_error("Option " + found[0] + " " + reason);
    }
  };
  if (options.backend != Backend::Hybrid) {
    refuse({"--handoff-rows"}, "is for --hybrid only");
  }
}

} // namespace

bool applyCommandLine(int argc, char *argv[], Options &options) {
  ArgReader args(argc, argv);
  std::set<std::string> given; // flags only; their values are read separately
  while (!args.done()) {
    const std::string arg = args.next();
    if (!arg.empty() && arg[0] == '-') {
      given.insert(arg);
    }

    if (arg == "-h" || arg == "--help") {
      return false;
    } else if (arg == "--baseline") {
      options.backend = Backend::Simple;
    } else if (arg == "--optimized") {
      options.backend = Backend::Serial;
    } else if (arg == "--parallel") {
      options.backend = Backend::Multicore;
    } else if (arg == "--gpu-only") {
      options.backend = Backend::Gpu;
      options.gpu.mode = GpuMode::Single;
      options.gpu.gpuCount = 1;
    } else if (arg == "--hybrid") {
      options.backend = Backend::Hybrid;
      options.gpu.mode = GpuMode::Single;
      options.gpu.gpuCount = 1;
    } else if (arg == "--mgpu") {
      options.backend = Backend::Gpu;
      options.gpu.mode = GpuMode::Shard;
      options.gpu.gpuCount = static_cast<int>(parseInteger(arg, args.value(arg), 1));
    } else if (arg == "--mgpu-stream") {
      options.backend = Backend::Gpu;
      options.gpu.mode = GpuMode::Stream;
      options.gpu.gpuCount = static_cast<int>(parseInteger(arg, args.value(arg), 1));
    } else if (arg == "--mgpu-compact") {
      options.backend = Backend::Gpu;
      options.gpu.mode = GpuMode::Compact;
      options.gpu.gpuCount = static_cast<int>(parseInteger(arg, args.value(arg), 1));
    } else if (arg == "--cart") {
      options.algorithm = Algorithm::Cart;
    } else if (arg == "--c45") {
      options.algorithm = Algorithm::C45;
    } else if (arg == "-d" || arg == "--max-depth") {
      options.maxDepth = static_cast<int>(parseInteger(arg, args.value(arg), -1));
    } else if (arg == "--min-leaf") {
      options.minLeaf = static_cast<std::size_t>(parseInteger(arg, args.value(arg), 1));
    } else if (arg == "--prune") {
      // One value for both algorithms; the chosen one reads its own.
      const double value = parseReal(arg, args.value(arg));
      options.cart.prune = options.c45.prune = true;
      options.cart.alpha = options.c45.confidence = value;
    } else if (arg == "--repeat") {
      options.repeat = parseCount(arg, args.value(arg));
    } else if (arg == "--warm-up") {
      options.warmUp = true;
    } else if (arg == "--repeat-warmup") {
      options.repeatWarmup = parseReal(arg, args.value(arg));
    } else if (arg == "--holdout") {
      options.holdout = parseReal(arg, args.value(arg));
    } else if (arg == "--test") {
      options.testPath = args.value(arg);
    } else if (arg == "--rows") {
      options.rows = static_cast<std::size_t>(parseInteger(arg, args.value(arg), 1));
    } else if (arg == "--test-last") {
      options.testLast = parseCount(arg, args.value(arg));
    } else if (arg == "--seed") {
      options.seed = static_cast<std::uint64_t>(parseCount(arg, args.value(arg)));
    } else if (arg == "--threads") {
      options.parallel.threads = static_cast<int>(parseCount(arg, args.value(arg)));
    } else if (arg == "--dump") {
      options.dumpPath = args.value(arg);
    } else if (arg == "--no-accuracy") {
      options.accuracy = false;
    } else if (arg == "--profile") {
      options.profilePath = args.value(arg);
    } else if (arg == "--handoff-rows") {
      options.gpu.handoffRows = parseCount(arg, args.value(arg));
    } else if (!arg.empty() && arg[0] == '-') {
      throw std::runtime_error("Unknown option: " + arg);
    } else if (!options.datasetPath.empty()) {
      throw std::runtime_error("Two datasets given: " + options.datasetPath + " and " + arg);
    } else {
      options.datasetPath = arg;
    }
  }
  if (options.datasetPath.empty()) {
    throw std::runtime_error("No dataset given (" + std::string(argv[0]) +
                             " [options] dataset.csv|dataset.f32; --help lists the options)");
  }
  checkFlagCombination(options, given);
  return true;
}

void validateOptions(const Options &options) {
  if (options.holdout < 0.0 || options.holdout >= 1.0) {
    throw std::runtime_error("--holdout must be in [0, 1)");
  }
  if ((!options.testPath.empty()) + (options.testLast > 0) + (options.holdout > 0.0) > 1) {
    throw std::runtime_error("--test, --test-last and --holdout exclude each other");
  }
  if (options.repeatWarmup < 0.0) {
    throw std::runtime_error("--repeat-warmup must be >= 0");
  }
  if (options.repeat > 1 && !options.profilePath.empty()) {
    throw std::runtime_error("--profile traces one tree: use it without --repeat");
  }
  if (options.warmUp && (options.repeat > 0 || !options.profilePath.empty())) {
    throw std::runtime_error("--warm-up: not with --repeat or --profile");
  }
  if (options.algorithm == Algorithm::Cart) {
    if (options.cart.prune && options.cart.alpha < 0.0) {
      throw std::runtime_error("CART: --prune (alpha) must be >= 0");
    }
  } else {
    if (options.c45.prune && (options.c45.confidence <= 0.0 || options.c45.confidence >= 1.0)) {
      throw std::runtime_error("C4.5: --prune (confidence factor) must be in (0, 1)");
    }
  }
}

} // namespace dt
