#include "build/cpu_builder.h"
#include "build/grower.h"
#include "core/timing.h"
#include "core/trace.h"

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>

namespace dt {

namespace {

class CpuGrower final : public Grower {
public:
  CpuGrower(const Dataset &train, const Options &options, ThreadPool *pool)
      : train_(train), options_(options), pool_(pool),
        rows_(train.rowCount), features_(train.featureCount()),
        codec_(makeEntryCodec(train.classCount(), train.rowCount)),
        slots_(features_ + spareSlots(pool, features_)),
        goesLeft_(pool ? nullptr : new std::uint8_t[rows_]) {
    // A slot per column and a few more (see Columns): serial and parallel
    // builds run the same algorithm, big nodes are partitioned out of place
    // in both, only on one thread or on many.
    work_.reset(new Entry[slots_ * rows_]);
  }

  Tree grow(const SplitRules &rules, GrowTimings &timings, DistinctValues *distinct,
            RowLeaves *leafOfRow) override {
    if (presorted_) {
      throw std::logic_error("CpuGrower: grows one tree");
    }
    presorted_ = true;
    const std::size_t count = rows_;
    {
      ScopedTimer timer(timings.prepareSeconds);
      trace::Phase phase("presort");
      trace::Doing doing(trace::Work::Presort);
      slotOf_ = presortColumns(train_, codec_, work_.get(), slots_, pool_);
      if (distinct) {
        distinctValues(count, *distinct);
      }
    }
    Tree tree;
    tree.featureNames = train_.featureNames;
    tree.classNames = train_.classNames;
    ScopedTimer timer(timings.buildSeconds);
    std::optional<trace::Phase> phase(std::in_place, "build");
    const std::vector<std::uint32_t> counts = countClasses(train_, pool_);
    NodeStore store(train_.classCount(), 2 * count);
    Subtree root;
    root.slots = std::make_shared<const SlotMap>(slotOf_);
    root.node = store.add(counts.data());
    root.count = static_cast<std::uint32_t>(count);
    root.features.resize(features_);
    std::iota(root.features.begin(), root.features.end(), 0u);
    if (leafOfRow) {
      leafOfRow->ids.resize(count);
      leafOfRow->map.clear();
    }
    CpuTreeBuilder builder(rules, codec_, features_, store, goesLeft_.get(), pool_,
                           options_.parallel, countTables(rules.criterion()),
                           leafOfRow ? leafOfRow->ids.data() : nullptr);
    builder.grow(Columns{work_.get(), count, slots_, &train_}, std::move(root));
    if (pool_) {
      pool_->waitIdle();
    }
    phase.emplace("assemble tree");
    trace::Doing doing(trace::Work::Assemble);
    store.toTree(tree, pool_, leafOfRow);
    return tree;
  }

  std::span<std::byte> workspace() override {
    return {reinterpret_cast<std::byte *>(work_.get()), slots_ * rows_ * sizeof(Entry)};
  }

private:
  // Column slots beyond one per feature (see Columns): features - 1, at most
  // the threads, so that every thread can move a column of a big node at
  // once. Fewer save memory (a slot is 8 bytes per row) and cost time: on 48
  // cores, 8 slots made HIGGS CART 35% slower, 2 twice as slow. The serial
  // build uses 1 (it moves one column at a time anyway).
  static std::size_t spareSlots(ThreadPool *pool, std::size_t features) {
    if (!pool) {
      return 1;
    }
    const std::size_t threads = pool->workerCount() + 1;
    return std::max<std::size_t>(1, std::min(features > 0 ? features - 1 : 0, threads));
  }

  // The sweep's per-count table for `criterion`, for every count up to the
  // number of training rows (the builder's default tables cover small
  // training sets). Only that one: on 100M rows (chess) each table is 800 MB,
  // and filling both made the build 9% slower on 48 threads.
  CountTables countTables(Criterion criterion) {
    if (rows_ < kLogTableSize) {
      return {};
    }
    const bool gini = criterion == Criterion::Gini;
    CountTable &table = gini ? countInverse_ : countXlog_;
    if (table.empty()) {
      fillCountTables(rows_ + 1, gini ? nullptr : &table, gini ? &table : nullptr, pool_);
    }
    return {countXlog_.data(), countInverse_.data(), static_cast<std::uint32_t>(rows_ + 1)};
  }

  // Every feature's distinct values, from the sorted columns in work_ (stride
  // `count`, slots slotOf_): the last value of each run, in chunks on the pool.
  // Counted first and then written in place, so that nothing is allocated on
  // the pool (growing thousands of vectors at once took SOREL's presort on a
  // 48-core EPYC from 11 s to 34 s in some runs) and nothing is copied on one
  // thread.
  // The resize leaves the values unset: zero-filling them on one thread took
  // 0.4 s or, in most runs of the same SOREL presort, 11.5 s.
  // Without a pool (--serial) one pass straight into distinct.values.
  void distinctValues(std::size_t count, DistinctValues &distinct) {
    constexpr std::size_t kChunk = std::size_t{1} << 20;
    const std::size_t chunks = (count + kChunk - 1) / kChunk;
    const auto chunkOf = [&](std::size_t part, auto &&take) {
      const Entry *column = work_.get() + slotOf_[part / chunks] * count;
      const std::size_t begin = part % chunks * kChunk;
      const std::size_t end = std::min(count, begin + kChunk);
      const auto bitsAt = [column](std::size_t at) {
        return std::bit_cast<std::uint32_t>(column[at].value);
      };
      for (std::size_t index = begin; index < end; ++index) {
        // To the end of the run of this value (within the chunk) in steps that
        // double while they stay in it, then halve: the values are sorted, so
        // few entries of a column with few distinct values are read.
        const std::uint32_t bits = bitsAt(index);
        std::size_t step = 1;
        while (step < end - index && bitsAt(index + step) == bits) {
          index += step;
          step *= 2;
        }
        while (step /= 2) {
          if (step < end - index && bitsAt(index + step) == bits) {
            index += step;
          }
        }
        if (index + 1 == count || bitsAt(index + 1) != bits) {
          take(column[index].value);
        }
      }
    };
    distinct.offsets.resize(features_ + 1);
    if (!pool_ || pool_->workerCount() == 0) { // one thread: one pass, not two
      distinct.values.clear();
      distinct.offsets[0] = 0;
      for (std::size_t feature = 0; feature < features_; ++feature) {
        for (std::size_t part = feature * chunks; part < (feature + 1) * chunks; ++part) {
          chunkOf(part, [&](float value) { distinct.values.push_back(value); });
        }
        distinct.offsets[feature + 1] = distinct.values.size();
      }
      return;
    }
    std::vector<std::size_t> start(features_ * chunks + 1, 0);
    parallelFor(pool_, features_ * chunks, [&](std::size_t part) {
      std::size_t found = 0;
      chunkOf(part, [&](float) { ++found; });
      start[part + 1] = found;
    });
    std::partial_sum(start.begin(), start.end(), start.begin());
    distinct.values.resize(start.back());
    parallelFor(pool_, features_ * chunks, [&](std::size_t part) {
      float *out = distinct.values.data() + start[part];
      chunkOf(part, [&](float value) { *out++ = value; });
    });
    for (std::size_t feature = 0; feature <= features_; ++feature) {
      distinct.offsets[feature] = start[feature * chunks];
    }
  }

  const Dataset &train_;
  const Options &options_;
  ThreadPool *pool_;
  bool presorted_ = false;
  std::size_t rows_;
  std::size_t features_;
  EntryCodec codec_;
  std::size_t slots_; // features_ + spareSlots()
  std::unique_ptr<Entry[]> work_;   // slots_ slots: the columns being partitioned
  SlotMap slotOf_;                  // where in work_ each feature's column starts
  std::unique_ptr<std::uint8_t[]> goesLeft_; // one thread: in-place marks (see split())
  CountTable countXlog_; // see countTables()
  CountTable countInverse_;
};

} // namespace

std::unique_ptr<Grower> makeCpuGrower(const Dataset &train, const Options &options,
                                      ThreadPool *pool) {
  return std::make_unique<CpuGrower>(train, options, pool);
}

} // namespace dt
