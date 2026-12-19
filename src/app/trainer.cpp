#include "app/trainer.h"

#include "algo/c45_pruning.h"
#include "algo/cart_pruning.h"
#include "algo/split_rules.h"
#include "build/grower.h"
#include "core/timeline.h"
#include "core/timing.h"
#include "core/trace.h"

#include <chrono>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>

namespace dt {

namespace {

double unixSeconds() {
  return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch())
      .count();
}

} // namespace

bool trainingMayReleaseValues(const Options &options) {
  // Only --hybrid: its CPU subtrees work on the hand-offs' columns and never
  // read the raw values. The CPU backends mark the rows of their big nodes
  // from a raw column; marking them from the sorted entries instead was up
  // to 48% slower (--serial on 1B rows of chess, 5-10% for --multicore on
  // SUSY C4.5 at depth 10).
  const bool c45Prune = options.algorithm == Algorithm::C45 && options.c45.prune;
  return options.backend == Backend::Hybrid && !c45Prune && options.repeat <= 1 &&
         !options.warmUp;
}

Tree trainTree(const Dataset &train, const Options &options, ThreadPool *pool,
               TrainTimings &timings, bool verbose, Dataset *releasable) {
  validateOptions(options);
  if (releasable && (releasable != &train || !trainingMayReleaseValues(options))) {
    releasable = nullptr;
  }
  if (train.classCount() == 0 || train.rowCount == 0) {
    throw std::runtime_error("Cannot train on an empty dataset.");
  }
  // The training time starts here (TrainTimings::trainSeconds), on the
  // timeline's clock: every span lies inside it.
  timeline::begin();
  timings.startUnix = unixSeconds();
  ThreadPool *buildPool = options.backend == Backend::Serial || options.backend == Backend::Simple
                               ? nullptr
                               : pool;
  const bool isCart = options.algorithm == Algorithm::Cart;

  std::unique_ptr<Grower> grower;
  // --profile: the trace ends with the training, before the grower frees its
  // memory (destroyed after this).
  struct TraceEnd {
    ~TraceEnd() { trace::stop(); }
  } traceEnd;
  // ... and the training time at the finished tree, before anything of the
  // training is freed (the grower, the rules, the distinct values).
  auto finish = [&timings]() {
    timings.trainSeconds = timeline::now();
    timings.endUnix = unixSeconds();
  };
  if (usesGpu(options.backend)) {
    if (!pool) {
      throw std::logic_error("The GPU backends need a thread pool");
    }
    trace::Phase phase("gpu setup");
    trace::Doing doing(trace::Work::GpuHost);
    grower = makeGpuGrower(train, options, *pool, timings.gpuSetup, releasable);
    timings.gpuSetupSeconds = timings.gpuSetup.total();
  } else if (options.backend == Backend::Simple) {
    grower = makeSimpleGrower(train);
  } else {
    grower = makeCpuGrower(train, options, buildPool);
  }

  const SplitRules rules(options, train.classCount(), train.rowCount);
  GrowTimings growTimings;
  DistinctValues distinct;      // C4.5's thresholds need them
  RowLeaves leafOfRow;          // C4.5's pruning starts from them
  const bool c45Prune = !isCart && options.c45.prune;
  Tree tree = grower->grow(rules, growTimings, isCart ? nullptr : &distinct,
                           c45Prune ? &leafOfRow : nullptr);
  timings.presortSeconds += growTimings.prepareSeconds;
  timings.buildSeconds += growTimings.buildSeconds;

  if (!isCart) {
    ScopedTimer timer(timings.pruneSeconds);
    {
      trace::Phase phase("c45 collapse, thresholds");
      trace::Doing doing(trace::Work::PruneOther);
      // Part of growing in c4.5 (done with or without pruning).
      c45CollapseUselessSplits(tree, buildPool, &leafOfRow);
      if (distinct.offsets.empty()) {
        distinct = distinctValues(train); // the grower did not provide them
      }
      c45UseTrainingValueThresholds(tree, distinct, buildPool);
    }
    if (options.c45.prune) {
      if (verbose) {
        std::cout << "  unpruned: " << tree.nodeCount() << " nodes\n";
      }
      const RowArranger arranger = [&](auto... args) { return grower->arrangeRows(args...); };
      // (--gpu allocates the workspace when asked for it)
      const std::span<std::byte> workspace = c45PruneUsesRowMajor(train.featureCount())
                                                 ? grower->workspace()
                                                 : std::span<std::byte>{};
      c45PessimisticPrune(tree, train, options.c45.confidence, buildPool, workspace, &leafOfRow,
                          arranger);
    }
  } else if (options.cart.prune) {
    if (verbose) {
      std::cout << "  unpruned: " << tree.nodeCount() << " nodes\n";
    }
    ScopedTimer timer(timings.pruneSeconds);
    trace::Phase phase("cart prune");
    trace::Doing doing(trace::Work::Prune);
    cartCostComplexityPrune(tree, options.cart.alpha);
  }
  finish();
  return tree;
}

} // namespace dt
