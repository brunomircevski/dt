#pragma once

#include "build/grower.h"
#include "core/dataset.h"
#include "core/options.h"
#include "core/thread_pool.h"
#include "core/tree.h"

namespace dt {

struct TrainTimings {
  // The training time: one interval of the steady clock, from trainTree()'s
  // start (the training data in host memory) to the finished tree (C4.5's
  // collapse and thresholds, any pruning), before the grower and the
  // training's other temporaries are freed. Everything in between is in it,
  // timed phase or not (the grower's construction, the split rules' tables).
  double trainSeconds = 0.0;
  // Its phases. Their sum is at most trainSeconds; the rest is otherSeconds().
  double gpuSetupSeconds = 0.0; // Cuda: allocation, upload (gpuSetup.total())
  GpuSetupTimings gpuSetup;     // Cuda: gpuSetupSeconds in its steps
  double presortSeconds = 0.0;  // sorting every feature once
  double buildSeconds = 0.0;    // growing the tree
  double pruneSeconds = 0.0;    // C4.5's collapse and thresholds; pruning
  // Cuda: the one-time start-up before training (the CUDA context), made
  // while the dataset loads. Not training work, so not in total(); reported
  // apart.
  double gpuStartupSeconds = 0.0;
  // Unix times of trainSeconds' start and end (the --repeat energy window
  // ends at endUnix).
  double startUnix = 0.0;
  double endUnix = 0.0;

  double total() const { return trainSeconds; }
  double phasesSeconds() const {
    return gpuSetupSeconds + presortSeconds + buildSeconds + pruneSeconds;
  }
  // The training time outside every phase: the grower's construction and
  // the split rules' tables before the first phase, the steps between phases.
  double otherSeconds() const { return trainSeconds - phasesSeconds(); }
};

// Train a CART or C4.5 tree on `train` as configured by `options`. `pool`
// is used by the Parallel and Cuda backends (the Serial backend ignores it);
// the Cuda backend needs one (it may have zero workers).
// `releasable` (null, or `train` itself, used for nothing else afterwards):
// the training may give the memory of its feature values back once it no
// longer needs them (then train.valuesReleased is set; the labels stay).
// Only where nothing reads them later (see trainingMayReleaseValues()).
Tree trainTree(const Dataset &train, const Options &options, ThreadPool *pool,
               TrainTimings &timings, bool verbose = true, Dataset *releasable = nullptr);

// Whether trainTree() could give the training values back: one tree, grown
// by --hybrid, and no C4.5 pruning (which reads them).
bool trainingMayReleaseValues(const Options &options);

} // namespace dt
