#pragma once

#include "algo/split_math.h"
#include "algo/split_rules.h"
#include "build/node_store.h"
#include "build/presort.h"
#include "core/dataset.h"
#include "core/options.h"
#include "core/thread_pool.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace dt {

// Presorted feature columns, each in a slot of `stride` entries: the i-th
// entry in value order of a column is slot[i]. A tree node owns the same
// index range [begin, end) in every slot. Splitting a node stably partitions
// each column's range into "left rows" then "right rows", so both children
// again own sorted ranges and nothing is ever sorted twice (the SLIQ/SPRINT
// idea).
//
// With more slots than features (and `leftBits`), big nodes are partitioned
// out of place: every column but the winner's (already in order) moves to a
// slot that holds none of the node's columns, the free ones first, then the
// ones that the moved columns leave (a column waits until the one it replaces
// is done). Only the node's own range is written, and that range is the
// node's in every slot, so nodes never conflict; each node knows its own
// columns' slots (Subtree::slots). That moves every entry once, which matters
// because big nodes are bound by memory bandwidth; in place, the rows of one
// child are also moved through a buffer. A slot or two more than features is
// enough: memory stays at about one copy of the columns.
//
// `train` (the training set, whose rows are the row ids; the CPU growers)
// allows this; the CUDA backend's hand-offs are partitioned in place. The
// rows of such a node that go left are marked in a bitmap of the thread that
// splits it (a bit per row id), the biggest nodes' from the raw values of
// `train` (see split()).
struct Columns {
  Entry *data = nullptr;
  std::size_t stride = 0;
  std::size_t slots = 0; // slots in data (0: one per feature)
  const Dataset *train = nullptr;
  // Keeps `data` alive while a task works on it (the CUDA backend's
  // hand-offs: their host block is reused once every task of its subtree is
  // done); every pool task the builder spawns holds a copy and drops it
  // before it counts as finished. Null for the CPU growers.
  std::shared_ptr<void> hold;

  Entry *slot(std::size_t index) const { return data + index * stride; }
};

// A node that still has to be split, and the features that can still split
// it: a feature whose values are all equal in a node is dropped for the whole
// subtree (its column range is not partitioned any more).
struct FeatureCuts;

struct Subtree {
  std::uint32_t node = 0; // id in the NodeStore (class counts already set)
  std::uint32_t begin = 0;
  std::uint32_t count = 0;
  int depth = 0;
  std::vector<std::uint32_t> features;
  std::shared_ptr<const SlotMap> slots; // its columns' slots (null: feature f in slot f)
  // If not null: the best cut of every feature, found while the parent's
  // columns were partitioned (the node does not sweep its columns again).
  std::shared_ptr<FeatureCuts> cuts;
};

// What a node's sweeps found, per feature (see Subtree::cuts).
struct FeatureCuts {
  FeatureCuts(std::size_t featureCount, std::size_t classCount)
      : cuts(featureCount), lefts(featureCount * classCount), constant(featureCount, 0) {}

  std::vector<CutCandidate> cuts;     // best cut (invalid for unswept features)
  std::vector<std::uint32_t> lefts;   // feature * classCount + class: counts left of it
  std::vector<std::uint8_t> constant; // all values (nearly) equal: no cut here or below
};

// Per-count tables for the sweep's gain estimates, for counts below `size`:
// c * log2(c) (the same values as LogTable and dt::xlog2x) and 1 / c. Above
// `size` the values are computed. The CPU grower passes tables that cover all
// training rows, only the one its criterion reads (entropy: xlog, Gini:
// inverse); the default ones cover counts below kLogTableSize.
struct CountTables {
  const double *xlog = nullptr;
  const double *inverse = nullptr;
  std::uint32_t size = 0;

  double xlog2x(std::uint32_t count) const {
    return count < size ? xlog[count] : dt::xlog2x(static_cast<double>(count));
  }
  double reciprocal(std::uint32_t count) const {
    return count < size ? inverse[count] : 1.0 / static_cast<double>(count);
  }
};

// Storage for CountTables. Not zero-filled: fillCountTables() writes every
// entry on the pool, which also touches the pages first (zero-filling 2 x 15M
// doubles took 0.28 s on one thread).
using CountTable = std::vector<double, UninitializedAllocator<double>>;

// Fill `xlog` and `inverse` (each unless null) with the tables for counts
// 0 .. size - 1.
void fillCountTables(std::size_t size, CountTable *xlog, CountTable *inverse, ThreadPool *pool);

struct SweepSetup; // what a threshold sweep needs from the builder (cpu_builder.cpp)

// Grows (sub)trees on the CPU from presorted columns. Used by the Serial and
// Parallel backends, and by the Cuda backend for nodes that are too small to be
// worth a GPU launch.
class CpuTreeBuilder {
public:
  // `goesLeft` is a scratch byte per row id (rows of different nodes never
  // collide) for nodes partitioned in place without `pool` or without
  // Columns::train (the CUDA backend's hand-offs); may be null otherwise.
  // `pool` may be null (serial build). Without `tables`,
  // tables for counts below kLogTableSize are used. `leafOfRow` (optional, a
  // value per row id) receives the NodeStore id of the leaf each row ends in.
  CpuTreeBuilder(const SplitRules &rules, const EntryCodec &codec, std::size_t featureCount,
                 NodeStore &store, std::uint8_t *goesLeft, ThreadPool *pool,
                 const ParallelOptions &options, CountTables tables = {},
                 std::uint32_t *leafOfRow = nullptr);

  // Grow the subtree under `root`. With a pool, parts of it are grown by pool
  // tasks: call pool->waitIdle() before using the tree.
  void grow(const Columns &columns, Subtree root);

private:
  // Which children of a split are grown further, i.e. need sorted columns.
  enum class Keep { Both, Left, Right };

  // A child whose sweeps run while its parent's columns are partitioned.
  struct ChildSweep {
    std::uint32_t count = 0;
    const std::uint32_t *total = nullptr; // class counts (the NodeStore's)
    double parentWeighted = 0.0;
    std::uint32_t minChild = 0;
    FeatureCuts *out = nullptr;
  };

  void split(const Columns &columns, Subtree &item, std::vector<Subtree> &stack);
  // leafOfRow_[row] = leaf for the rows of `count` entries (any order).
  void recordLeaf(const Entry *entries, std::uint32_t count, std::uint32_t leaf) const;
  // Best cut of one feature; `bestLeft` receives the class counts left of it.
  CutCandidate scanFeature(const Entry *entries, std::uint32_t count,
                           const std::uint32_t *total, double parentWeighted,
                           std::uint32_t minChild, std::uint32_t *bestLeft) const;
  template <Criterion Crit>
  CutCandidate scanFeatureFor(const Entry *entries, std::uint32_t count,
                              const std::uint32_t *total, double parentWeighted,
                              std::uint32_t minChild, std::uint32_t *bestLeft) const;
  SweepSetup sweepSetup() const;
  template <Criterion Crit, bool HasGap>
  CutCandidate scanTwoClasses(const Entry *entries, std::uint32_t count,
                              const std::uint32_t *total, double parentWeighted,
                              std::uint32_t minChild, std::uint32_t *bestLeft) const;
  // The sweeps of a big two-class node with few features, in chunks of cuts
  // on all threads: the best cut of every feature of `item` into
  // cuts[feature], its class counts left into lefts[2 * feature].
  void sweepInChunks(const Columns &columns, const Subtree &item, const std::uint32_t *total,
                     double parentWeighted, std::uint32_t minChild, CutCandidate *cuts,
                     std::uint32_t *lefts) const;
  template <Criterion Crit, bool HasGap>
  void sweepInChunksFor(const Columns &columns, const Subtree &item, const std::uint32_t *total,
                        double parentWeighted, std::uint32_t minChild, CutCandidate *cuts,
                        std::uint32_t *lefts) const;
  template <int FixedK, Criterion Crit>
  CutCandidate scanFeatureK(const Entry *entries, std::uint32_t count,
                            const std::uint32_t *total, double parentWeighted,
                            std::uint32_t minChild, std::uint32_t *bestLeft) const;
  // Returns the slots of the children's columns. `leftBits` (the rows going
  // left; null: goesLeft_) is required out of place. `children` (left, right;
  // null entries for children without) are swept on the way.
  std::shared_ptr<const SlotMap> partition(const Columns &columns, const Subtree &item,
                                           int winner, std::uint32_t leftCount, Keep keep,
                                           const std::uint64_t *leftBits, bool outOfPlace,
                                           bool blocked, ChildSweep *const *children);
  // partitionAndSweep() with the sweep for the class count (as scanFeatureFor()).
  template <Criterion Crit, bool HasGap>
  void partitionAndSweepFor(const Entry *source, Entry *target, std::uint32_t count,
                            std::uint32_t leftCount, Keep keep, const std::uint64_t *leftBits,
                            bool isWinner, std::uint32_t feature,
                            ChildSweep *const *children) const;
  template <class Sweep>
  void partitionAndSweep(const Entry *source, Entry *target, std::uint32_t count,
                         std::uint32_t leftCount, Keep keep, const std::uint64_t *leftBits,
                         bool isWinner, std::uint32_t feature,
                         ChildSweep *const *children) const;
  void sweepChildren(const Entry *entries, std::uint32_t feature, std::uint32_t leftCount,
                     ChildSweep *const *children) const;
  template <class IsLeft>
  void moveRows(const Entry *source, std::uint32_t count, Entry *target, std::uint32_t left,
                std::uint32_t right, Keep keep, IsLeft isLeft) const;
  void partitionFeatureOutOfPlace(const Entry *source, Entry *target, std::uint32_t count,
                                  std::uint32_t leftCount, Keep keep,
                                  const std::uint64_t *leftBits) const;
  void partitionInBlocks(const std::vector<const Entry *> &sources,
                         const std::vector<Entry *> &targets,
                         const std::vector<std::uint32_t> &waitFor, std::uint32_t count,
                         std::uint32_t leftCount, Keep keep,
                         const std::uint64_t *leftBits) const;
  template <class IsLeft>
  void partitionFeature(Entry *entries, std::uint32_t count, std::uint32_t leftCount,
                        Entry *buffer, Keep keep, IsLeft isLeft) const;

  const SplitRules &rules_;
  EntryCodec codec_;
  std::size_t featureCount_;
  int classCount_;
  NodeStore &store_;
  std::uint8_t *goesLeft_;
  ThreadPool *pool_;
  ParallelOptions options_;
  CountTables tables_;
  std::uint32_t *leafOfRow_;
};

} // namespace dt
