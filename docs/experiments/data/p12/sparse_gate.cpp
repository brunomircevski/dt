// Proposal 12 gate: sparse (default-value-omitted) presorted columns against
// the dense columns of main, for the big nodes of a build (the out-of-place
// partition, nodes of 32768+ rows, which take most of a 48-thread build).
//
// Level by level, node by node (each node's columns on all threads), the
// same splits in both modes:
//   dense:  main's code path: sweep (root), mark, partition every column but
//           the winner's out of place, children of 4096+ rows swept on the way
//           (partitionAndSweep(), copied from cpu_builder.cpp).
//   sparse: a feature whose most frequent value v0 covers >= --share of the
//           rows keeps only its other entries (sorted, v0's rows omitted). A
//           node owns the same capacity range [begin, begin + count) in every
//           column, of which a sparse column uses the first nnz entries:
//           [0, below) < v0 < [below, nnz). Partition: only those entries
//           move (and the class counts of each child's entries are counted on
//           the way); the children's sparse columns are swept afterwards
//           (their v0 rows' class counts = node counts - counted), with the
//           v0 rows injected as one run (sweepSparse()). Dense columns as in
//           main. A row list (4 bytes a row) is partitioned along: the v0
//           rows of a sparse winner are marked from it.
// Every (node, feature) cut of the sparse mode is checked against the dense
// mode's (gain bits, position, tries, values) and so is every decision.
//
//   sparse_gate DATA.f32 [--rows N] [--c45] [--depth D] [--threads T]
//               [--share S] [--mode dense|sparse|both] [--check]
//
// Columns: 2F slots (a ping-pong pair per feature) + the raw dataset.

#include "algo/split_rules.h"
#include "build/cpu_builder.h"
#include "build/cpu_sweep.h"
#include "build/presort.h"
#include "core/dataset.h"
#include "core/options.h"
#include "core/thread_pool.h"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <vector>
#if defined(__SSE2__)
#include <immintrin.h>
#endif

using namespace dt;

namespace {

constexpr std::uint32_t kOutOfPlaceRows = 1u << 15;
constexpr std::uint32_t kSweptChildRows = 1u << 12;
constexpr std::uint32_t kStageEntries = 1024;
constexpr std::size_t kRawMarkShare = 8;

using Clock = std::chrono::steady_clock;
double since(Clock::time_point start) {
  return std::chrono::duration<double>(Clock::now() - start).count();
}

std::uint64_t entryWord(const Entry &entry) { return std::bit_cast<std::uint64_t>(entry); }
std::uint32_t packedOf(std::uint64_t word) { return static_cast<std::uint32_t>(word >> 32); }
void putEntry(Entry *at, std::uint64_t word) { std::memcpy(at, &word, sizeof word); }
void streamEntry(Entry *at, std::uint64_t word) {
  _mm_stream_si64(reinterpret_cast<long long *>(at), static_cast<long long>(word));
}
void streamRow(std::uint32_t *at, std::uint32_t row) {
  _mm_stream_si32(reinterpret_cast<int *>(at), static_cast<int>(row));
}
std::uint32_t bitOf(const std::uint64_t *bits, std::uint32_t row) {
  return static_cast<std::uint32_t>(bits[row >> 6] >> (row & 63)) & 1u;
}
std::uint32_t leftBit(const std::uint64_t *bits, EntryCodec codec, std::uint64_t word) {
  return bitOf(bits, codec.row(packedOf(word)));
}
void setBit(std::uint64_t *bits, std::uint32_t row, bool on) {
  if (on) {
    bits[row >> 6] |= std::uint64_t{1} << (row & 63);
  } else {
    bits[row >> 6] &= ~(std::uint64_t{1} << (row & 63));
  }
}

void markByValue(const float *values, std::size_t rows, float leftValue, std::uint64_t *bits,
                 std::size_t fromWord, std::size_t toWord) {
  for (std::size_t word = fromWord; word < toWord; ++word) {
    const std::size_t first = word * 64;
    const std::size_t length = std::min<std::size_t>(64, rows - std::min(rows, first));
    std::uint64_t mask = 0;
    if (length == 64) {
      const __m128 limit = _mm_set1_ps(leftValue);
      for (std::size_t quad = 0; quad < 16; ++quad) {
        const __m128 four = _mm_loadu_ps(values + first + 4 * quad);
        mask |= std::uint64_t{static_cast<std::uint32_t>(_mm_movemask_ps(_mm_cmple_ps(four, limit)))}
                << (4 * quad);
      }
      bits[word] = mask;
      continue;
    }
    for (std::size_t bit = 0; bit < length; ++bit) {
      mask |= std::uint64_t{values[first + bit] <= leftValue} << bit;
    }
    bits[word] = mask;
  }
}

enum class Keep { Both, Left, Right };

// ---------------------------------------------------------------------------
// The sweep of a sparse (node, feature): the logical column is
//   P[0, below) < v0, `run` rows of value v0 (classes in increasing order,
//   counts runCounts), P[below, nnz) > v0
// (the order of equal values does not change any sweep's result). The sweep
// takes P where it can and small stitched windows around the run.
struct SparseColumn {
  const Entry *entries;
  std::uint32_t nnz;
  std::uint32_t below;
  std::uint32_t run;
  float v0;
  const std::uint32_t *runCounts; // classCount
};

template <class Sweep>
void sweepSparse(Sweep &sweep, const SparseColumn &column, std::uint32_t count,
                 std::uint32_t minChild, int classCount, EntryCodec codec) {
  const std::uint32_t a = column.below;
  const std::uint32_t m = column.run;
  const Entry *P = column.entries;
  if (m == 0) {
    sweep.advance(P, count);
    return;
  }
  auto runClass = [&](std::uint32_t j) {
    int k = 0;
    while (j >= column.runCounts[k]) {
      j -= column.runCounts[k];
      ++k;
    }
    return static_cast<std::uint32_t>(k);
  };
  auto at = [&](std::uint32_t i) -> Entry {
    if (i < a) {
      return P[i];
    }
    if (i < a + m) {
      return Entry{column.v0, codec.pack(0, runClass(i - a))};
    }
    return P[i - m];
  };
  std::uint32_t add[64] = {};
  // Start: the class counts of the entries before cut minChild - 1.
  for (std::uint32_t i = 0; i + 1 < minChild && i < count; ++i) {
    ++add[codec.cls(at(i).packed)];
  }
  sweep.jump(minChild, add);
  Entry stitched[8];
  auto window = [&](std::uint32_t lo, std::uint32_t hi) {
    for (std::uint32_t i = lo; i < hi; ++i) {
      stitched[i - lo] = at(i);
    }
    return reinterpret_cast<const Entry *>(reinterpret_cast<std::uintptr_t>(stitched) -
                                           std::uintptr_t{lo} * sizeof(Entry));
  };
  // Cuts below a - 1 read P only.
  if (a >= 2) {
    sweep.advanceUntil(P, a, a - 1);
  }
  // (A sweep that stops short of a segment has taken its last cut.)
  if (sweep.nextCut() + 1 < a) {
    return;
  }
  // Cuts a - 1 and a read v0's first rows.
  if (sweep.nextCut() < a + 1) {
    const std::uint32_t lo = sweep.from();
    const std::uint32_t hi = std::min(a + 2, count);
    sweep.advanceUntil(window(lo, hi), hi, a + 1);
  }
  // Cuts inside the run: no threshold, only its rows move left (all but
  // its last row, which cut a + m counts).
  auto runPrefix = [&](std::uint32_t j, std::uint32_t *out) {
    for (int k = 0; k < classCount; ++k) {
      const std::uint32_t take = std::min(j, column.runCounts[k]);
      out[k] = take;
      j -= take;
    }
  };
  if (sweep.nextCut() < a + 1) {
    return;
  }
  if (sweep.nextCut() < a + m) {
    std::uint32_t lo[64], hi[64];
    runPrefix(sweep.nextCut() - 1 - a, lo);
    runPrefix(m - 1, hi);
    for (int k = 0; k < classCount; ++k) {
      add[k] = hi[k] - lo[k];
    }
    sweep.jump(a + m, add);
  }
  // Cuts a + m and a + m + 1 read v0's last rows.
  if (sweep.nextCut() < a + m + 2) {
    const std::uint32_t lo = sweep.from();
    const std::uint32_t hi = std::min(a + m + 3, count);
    sweep.advanceUntil(window(lo, hi), hi, a + m + 2);
  }
  if (sweep.nextCut() < a + m + 2) {
    return;
  }
  // The rest reads P (logical entry i is P[i - m]).
  sweep.advance(reinterpret_cast<const Entry *>(reinterpret_cast<std::uintptr_t>(P) -
                                                std::uintptr_t{m} * sizeof(Entry)),
                count);
}

// ---------------------------------------------------------------------------

struct Node {
  std::uint32_t begin = 0;
  std::uint32_t count = 0;
  int depth = 0;
  std::vector<std::uint32_t> total;
  std::vector<std::uint32_t> features;
  std::vector<std::uint8_t> side;  // per feature: column in slot f (0) or F + f (1)
  std::vector<std::uint32_t> nnz;   // sparse features: entries held
  std::vector<std::uint32_t> below; // sparse features: entries < v0
  std::uint8_t rowSide = 0;
  std::shared_ptr<FeatureCuts> cuts;
};

struct Record {
  int feature;
  std::uint32_t leftCount;
  double threshold;
  std::vector<CutCandidate> cuts; // per feature
};

struct Times {
  double sweep = 0, mark = 0, partition = 0, postSweep = 0, total = 0;
  std::size_t moved = 0, swept = 0;
};

struct Gate {
  Dataset train;
  std::size_t n = 0, F = 0;
  int K = 2;
  EntryCodec codec;
  Options options;
  std::unique_ptr<SplitRules> rules;
  ThreadPool *pool = nullptr;
  std::unique_ptr<Entry[]> data; // 2F slots of n
  std::vector<std::uint32_t> home, partner; // per feature: its two slots
  std::unique_ptr<std::uint32_t[]> rowList; // 2 x n
  std::vector<std::uint64_t> bits;
  CountTable xlog, inverse;
  CountTables tables;
  SweepSetup setup;
  std::vector<std::uint8_t> sparse; // per feature (sparse mode)
  std::vector<float> v0;
  bool sparseMode = false;
  bool check = false;
  std::size_t checkMismatches = 0;

  Entry *slot(std::uint32_t feature, int side) const {
    return data.get() + std::size_t{side ? partner[feature] : home[feature]} * n;
  }
  std::uint32_t *rows(int side) const { return rowList.get() + (side ? n : 0); }
  bool isSparse(std::uint32_t f) const { return sparseMode && sparse[f]; }

  // Logical first/last value of a (node, feature).
  std::pair<float, float> ends(const Node &node, std::uint32_t f) const {
    const Entry *e = slot(f, node.side[f]) + node.begin;
    if (!isSparse(f)) {
      return {e[0].value, e[node.count - 1].value};
    }
    const std::uint32_t nnz = node.nnz[f], b = node.below[f];
    const bool hasRun = nnz < node.count;
    const float first = b > 0 ? e[0].value : (hasRun ? v0[f] : e[0].value);
    const float last = b < nnz ? e[nnz - 1].value : (hasRun ? v0[f] : e[nnz - 1].value);
    return {first, last};
  }

  // Best cut of a (node, feature) from its column.
  template <Criterion Crit, bool HasGap>
  CutCandidate scan(const Node &node, std::uint32_t f, const std::uint32_t *total,
                    double parentWeighted, std::uint32_t minChild, std::uint32_t *bestLeft) const {
    const Entry *e = slot(f, node.side[f]) + node.begin;
    auto run = [&](auto &sweep) {
      if (isSparse(f)) {
        std::uint32_t runCounts[64];
        for (int k = 0; k < K; ++k) {
          runCounts[k] = total[k];
        }
        for (std::uint32_t i = 0; i < node.nnz[f]; ++i) {
          --runCounts[codec.cls(e[i].packed)];
        }
        sweepSparse(sweep, SparseColumn{e, node.nnz[f], node.below[f], node.count - node.nnz[f],
                                        v0[f], runCounts},
                    node.count, minChild, K, codec);
      } else {
        sweep.advance(e, node.count);
      }
      return sweep.finish(bestLeft);
    };
    if (K == 2 && node.count < tables.size) {
      TwoClassSweep<Crit, HasGap> sweep(setup, node.count, total, parentWeighted, minChild);
      return run(sweep);
    }
    KClassSweep<0, Crit> sweep(setup, node.count, total, parentWeighted, minChild);
    return run(sweep);
  }

  // As scan(), with the class counts of the sparse entries already known
  // (counted by the partition).
  template <Criterion Crit, bool HasGap>
  CutCandidate scanCounted(const Entry *e, std::uint32_t count, std::uint32_t nnz,
                           std::uint32_t below, std::uint32_t f, const std::uint32_t *runCounts,
                           const std::uint32_t *total, double parentWeighted,
                           std::uint32_t minChild, std::uint32_t *bestLeft) const {
    SparseColumn column{e, nnz, below, count - nnz, v0[f], runCounts};
    if (K == 2 && count < tables.size) {
      TwoClassSweep<Crit, HasGap> sweep(setup, count, total, parentWeighted, minChild);
      sweepSparse(sweep, column, count, minChild, K, codec);
      return sweep.finish(bestLeft);
    }
    KClassSweep<0, Crit> sweep(setup, count, total, parentWeighted, minChild);
    sweepSparse(sweep, column, count, minChild, K, codec);
    return sweep.finish(bestLeft);
  }

  struct ChildSweep {
    std::uint32_t count = 0;
    const std::uint32_t *total = nullptr;
    double parentWeighted = 0.0;
    std::uint32_t minChild = 0;
    FeatureCuts *out = nullptr;
  };

  // main's partitionAndSweep() (cpu_builder.cpp), for a dense column.
  template <class Sweep>
  void partitionAndSweep(const Entry *source, Entry *target, std::uint32_t count,
                         std::uint32_t leftCount, Keep keep, bool isWinner, std::uint32_t feature,
                         ChildSweep *const *children) const {
    const std::uint64_t *leftBits = bits.data();
    const bool kept[2] = {keep != Keep::Right, keep != Keep::Left};
    const std::uint32_t childBegin[2] = {0, leftCount};
    const std::uint32_t childCount[2] = {leftCount, count - leftCount};
    const double gap = rules->minValueGap();
    auto constantIn = [&](int child) {
      if (isWinner) {
        const Entry *entries = source + childBegin[child];
        return !isCut(entries[0].value, entries[childCount[child] - 1].value, gap);
      }
      constexpr std::uint32_t kEndScan = 64;
      const std::uint32_t wanted = child == 0;
      const std::uint32_t scan = std::min(count, kEndScan);
      std::uint32_t first = 0;
      while (first < scan && leftBit(leftBits, codec, entryWord(source[first])) != wanted) {
        ++first;
      }
      std::uint32_t last = count - 1;
      while (last >= count - scan && leftBit(leftBits, codec, entryWord(source[last])) != wanted) {
        --last;
      }
      return first < scan && last >= count - scan &&
             !isCut(source[first].value, source[last].value, gap);
    };
    std::optional<Sweep> sweeps[2];
    for (int child = 0; child < 2; ++child) {
      if (children[child] && !constantIn(child)) {
        const ChildSweep &info = *children[child];
        sweeps[child].emplace(setup, info.count, info.total, info.parentWeighted, info.minChild);
      }
    }
    if (isWinner) {
      for (int child = 0; child < 2; ++child) {
        if (kept[child] && sweeps[child]) {
          sweeps[child]->advance(source + childBegin[child], childCount[child]);
        }
      }
    } else {
      struct Stage {
        Entry *data;
        std::uint32_t base = 0;
        std::uint32_t size = 0;
        std::uint32_t written = 0;
      };
      constexpr std::uint32_t kCapacity = kStageEntries + 64;
      thread_local std::vector<Entry> memory(2 * kCapacity);
      Stage stages[2] = {{memory.data()}, {memory.data() + kCapacity}};
      auto flush = [&](int child) {
        Stage &stage = stages[child];
        Entry *to = target + childBegin[child];
        const std::uint32_t end = stage.base + stage.size;
        for (std::uint32_t index = stage.written; index < end; ++index) {
          streamEntry(to + index, entryWord(stage.data[index - stage.base]));
        }
        stage.written = end;
        std::uint32_t from = end;
        if (sweeps[child]) {
          const Entry *window = reinterpret_cast<const Entry *>(
              reinterpret_cast<std::uintptr_t>(stage.data) - std::uintptr_t{stage.base} * sizeof(Entry));
          sweeps[child]->advance(window, end);
          from = std::min(sweeps[child]->from(), end);
        }
        std::memmove(stage.data, stage.data + (from - stage.base), (end - from) * sizeof(Entry));
        stage.size = end - from;
        stage.base = from;
      };
      const EntryCodec c = codec;
      if (keep == Keep::Both) {
        Stage &left = stages[0];
        Stage &right = stages[1];
        for (std::uint32_t index = 0; index < count;) {
          const std::uint32_t end =
              index + std::min(count - index, kCapacity - std::max(left.size, right.size));
          Entry *const leftData = left.data;
          Entry *const rightData = right.data;
          std::uint32_t leftSize = left.size;
          std::uint32_t rightSize = right.size;
          for (; index < end; ++index) {
            const std::uint64_t word = entryWord(source[index]);
            const std::uint32_t isLeft = leftBit(leftBits, c, word);
            putEntry(leftData + leftSize, word);
            putEntry(rightData + rightSize, word);
            leftSize += isLeft;
            rightSize += 1 - isLeft;
          }
          left.size = leftSize;
          right.size = rightSize;
          for (int child = 0; child < 2; ++child) {
            if (stages[child].size >= kStageEntries) {
              flush(child);
            }
          }
        }
        flush(0);
        flush(1);
      } else {
        const int child = keep == Keep::Left ? 0 : 1;
        const std::uint32_t wanted = keep == Keep::Left;
        Stage &stage = stages[child];
        for (std::uint32_t index = 0; index < count;) {
          const std::uint32_t end = index + std::min(count - index, kCapacity - stage.size);
          Entry *const d = stage.data;
          std::uint32_t size = stage.size;
          for (; index < end; ++index) {
            const std::uint64_t word = entryWord(source[index]);
            putEntry(d + size, word);
            size += leftBit(leftBits, c, word) == wanted;
          }
          stage.size = size;
          if (size >= kStageEntries) {
            flush(child);
          }
        }
        flush(child);
      }
    }
    _mm_sfence();
    for (int child = 0; child < 2; ++child) {
      if (!children[child]) {
        continue;
      }
      FeatureCuts &out = *children[child]->out;
      const std::size_t classes = static_cast<std::size_t>(K);
      if (sweeps[child]) {
        out.cuts[feature] = sweeps[child]->finish(out.lefts.data() + feature * classes);
      }
      const Entry *entries = (isWinner ? source : target) + childBegin[child];
      out.constant[feature] = !isCut(entries[0].value, entries[childCount[child] - 1].value, gap);
    }
  }

  // main's moveRows() for a dense column without sweeps.
  void moveRows(const Entry *source, std::uint32_t count, Entry *target, std::uint32_t left,
                std::uint32_t right, Keep keep) const {
    const std::uint64_t *leftBits = bits.data();
    if (keep == Keep::Both) {
      for (std::uint32_t index = 0; index < count; ++index) {
        const std::uint64_t word = entryWord(source[index]);
        const std::uint32_t isLeft = leftBit(leftBits, codec, word);
        streamEntry(target + (right ^ ((left ^ right) & (0u - isLeft))), word);
        left += isLeft;
        right += 1 - isLeft;
      }
      return;
    }
    const std::uint32_t wanted = keep == Keep::Left;
    Entry *write = target + (keep == Keep::Left ? left : right);
    for (std::uint32_t index = 0; index < count; ++index) {
      const std::uint64_t word = entryWord(source[index]);
      if (leftBit(leftBits, codec, word) == wanted) {
        streamEntry(write++, word);
      }
    }
  }

  // Sparse column: moves its nnz entries (left ones to target[0...], right
  // ones to target[leftCount...]) and counts each child's entries, entries
  // below v0 and class counts (classes[2k + side]).
  void moveSparse(const Entry *source, std::uint32_t nnz, std::uint32_t below, Entry *target,
                  std::uint32_t leftCount, Keep keep, std::uint32_t *childNnz,
                  std::uint32_t *childBelow, std::uint32_t *classes) const {
    const std::uint64_t *leftBits = bits.data();
    std::uint32_t left = 0;
    std::uint32_t right = leftCount;
    std::fill_n(classes, 2 * K, 0u);
    auto part = [&](std::uint32_t from, std::uint32_t to) {
      if (keep == Keep::Both) {
        if (K == 2) {
          std::uint32_t ones = 0, leftOnes = 0;
          for (std::uint32_t index = from; index < to; ++index) {
            const std::uint64_t word = entryWord(source[index]);
            const std::uint32_t isLeft = leftBit(leftBits, codec, word);
            const std::uint32_t cls = codec.cls(packedOf(word));
            streamEntry(target + (right ^ ((left ^ right) & (0u - isLeft))), word);
            left += isLeft;
            right += 1 - isLeft;
            ones += cls;
            leftOnes += cls & isLeft;
          }
          classes[2 * 1 + 0] += leftOnes;
          classes[2 * 1 + 1] += ones - leftOnes;
        } else {
          for (std::uint32_t index = from; index < to; ++index) {
            const std::uint64_t word = entryWord(source[index]);
            const std::uint32_t isLeft = leftBit(leftBits, codec, word);
            streamEntry(target + (right ^ ((left ^ right) & (0u - isLeft))), word);
            left += isLeft;
            right += 1 - isLeft;
            ++classes[2 * codec.cls(packedOf(word)) + 1 - isLeft];
          }
        }
        return;
      }
      const std::uint32_t wanted = keep == Keep::Left;
      std::uint32_t &write = wanted ? left : right;
      for (std::uint32_t index = from; index < to; ++index) {
        const std::uint64_t word = entryWord(source[index]);
        if (leftBit(leftBits, codec, word) == wanted) {
          streamEntry(target + write++, word);
          ++classes[2 * codec.cls(packedOf(word)) + 1 - wanted];
        }
      }
    };
    part(0, below);
    childBelow[0] = left;
    childBelow[1] = right - leftCount;
    part(below, nnz);
    childNnz[0] = left;
    childNnz[1] = right - leftCount;
    // K == 2, Both: class 0 = entries - class 1
    if (keep == Keep::Both && K == 2) {
      classes[0] = childNnz[0] - classes[2];
      classes[1] = childNnz[1] - classes[3];
    }
  }

  void moveRowList(const std::uint32_t *source, std::uint32_t count, std::uint32_t *target,
                   std::uint32_t leftCount, Keep keep) const {
    const std::uint64_t *leftBits = bits.data();
    std::uint32_t left = 0, right = leftCount;
    const std::uint32_t wanted = keep == Keep::Left;
    for (std::uint32_t index = 0; index < count; ++index) {
      const std::uint32_t row = source[index];
      const std::uint32_t isLeft = bitOf(leftBits, row);
      if (keep == Keep::Both) {
        streamRow(target + (right ^ ((left ^ right) & (0u - isLeft))), row);
        left += isLeft;
        right += 1 - isLeft;
      } else if (isLeft == wanted) {
        streamRow(target + (wanted ? left++ : right++), row);
      }
    }
  }

  template <Criterion Crit, bool HasGap>
  void build(int maxDepth, Times &times, std::vector<Record> &records,
             std::vector<double> &levelTimes);
};

template <Criterion Crit, bool HasGap>
void Gate::build(int maxDepth, Times &times, std::vector<Record> &records,
                 std::vector<double> &levelTimes) {
  const std::size_t classes = static_cast<std::size_t>(K);
  const double gap = rules->minValueGap();
  std::vector<Node> level(1);
  {
    Node &root = level[0];
    root.count = static_cast<std::uint32_t>(n);
    root.total = countClasses(train, pool);
    root.features.resize(F);
    std::iota(root.features.begin(), root.features.end(), 0u);
    root.side.assign(F, 0);
    if (sparseMode) {
      root.nnz.assign(F, 0);
      root.below.assign(F, 0);
      for (std::uint32_t f = 0; f < F; ++f) {
        if (sparse[f]) {
          // the presort put the column in slot f; compact it (not timed:
          // the presort's job)
          Entry *e = slot(f, 0);
          std::uint32_t write = 0, below = 0;
          for (std::size_t i = 0; i < n; ++i) {
            if (e[i].value != v0[f]) {
              below += e[i].value < v0[f];
              e[write++] = e[i];
            }
          }
          root.nnz[f] = write;
          root.below[f] = below;
        }
      }
      std::iota(rowList.get(), rowList.get() + n, 0u);
    }
  }
  std::vector<CutCandidate> cuts(F);
  std::vector<std::uint32_t> lefts(F * classes);
  while (!level.empty()) {
    const auto levelStart = Clock::now();
    std::vector<Node> next;
    for (Node &node : level) {
      const std::uint32_t count = node.count;
      const std::uint32_t *counts = node.total.data();
      if (rules->isTerminal(counts, count, node.depth)) {
        continue;
      }
      auto &features = node.features;
      std::erase_if(features, [&](std::uint32_t f) {
        if (node.cuts) {
          return node.cuts->constant[f] != 0;
        }
        const auto [first, last] = ends(node, f);
        return !isCut(first, last, gap);
      });
      if (features.empty()) {
        continue;
      }
      const std::uint32_t minChild = rules->minChildRows(count);
      const double parentWeighted =
          weightedImpurity(counts, K, count, rules->criterion(), rules->logTable());
      std::fill(cuts.begin(), cuts.end(), CutCandidate{});
      auto t0 = Clock::now();
      if (node.cuts) {
        for (const std::uint32_t f : features) {
          cuts[f] = node.cuts->cuts[f];
          std::copy_n(node.cuts->lefts.data() + f * classes, classes, lefts.data() + f * classes);
        }
        node.cuts.reset();
      } else {
        pool->parallelFor(features.size(), [&](std::size_t index) {
          const std::uint32_t f = features[index];
          cuts[f] = scan<Crit, HasGap>(node, f, counts, parentWeighted, minChild,
                                       lefts.data() + f * classes);
        });
        times.sweep += since(t0);
      }
      const SplitRules::Decision decision = rules->choose(cuts.data(), F, count);
      records.push_back({decision.feature, decision.leftCount, decision.threshold, cuts});
      if (decision.feature < 0) {
        continue;
      }
      const std::uint32_t w = static_cast<std::uint32_t>(decision.feature);
      const std::uint32_t leftCount = decision.leftCount;
      const std::uint32_t rightCount = count - leftCount;
      std::vector<std::uint32_t> childTotal[2] = {std::vector<std::uint32_t>(classes),
                                                  std::vector<std::uint32_t>(classes)};
      for (std::size_t k = 0; k < classes; ++k) {
        childTotal[0][k] = lefts[w * classes + k];
        childTotal[1][k] = counts[k] - childTotal[0][k];
      }
      const bool leftTerminal = rules->isTerminal(childTotal[0].data(), leftCount, node.depth + 1);
      const bool rightTerminal =
          rules->isTerminal(childTotal[1].data(), rightCount, node.depth + 1);
      if (leftTerminal && rightTerminal) {
        continue;
      }
      const Keep keep = leftTerminal ? Keep::Right : rightTerminal ? Keep::Left : Keep::Both;
      // Mark.
      t0 = Clock::now();
      const Entry *winner = slot(w, node.side[w]) + node.begin;
      const bool winnerSparse = isSparse(w);
      float leftValue;
      std::uint32_t winnerLeftNnz = 0;
      bool v0Left = false;
      if (winnerSparse) {
        const std::uint32_t m = count - node.nnz[w];
        // the logical entry leftCount - 1
        const std::uint32_t b = node.below[w];
        const std::uint32_t i = leftCount - 1;
        leftValue = i < b ? winner[i].value : i < b + m ? v0[w] : winner[i - m].value;
        v0Left = m > 0 && v0[w] <= leftValue;
        winnerLeftNnz = v0Left ? leftCount - m : leftCount;
      } else {
        leftValue = winner[leftCount - 1].value;
      }
      std::uint64_t *b = bits.data();
      if (count >= n / kRawMarkShare) {
        const float *values = train.column(w);
        const std::size_t words = n / 64 + 1;
        const std::size_t blocks = 4 * (pool->workerCount() + 1);
        pool->parallelFor(blocks, [&](std::size_t block) {
          markByValue(values, n, leftValue, b, words * block / blocks, words * (block + 1) / blocks);
        });
      } else if (!winnerSparse) {
        for (std::uint32_t index = 0; index < leftCount; ++index) {
          setBit(b, codec.row(winner[index].packed), true);
        }
        for (std::uint32_t index = leftCount; index < count; ++index) {
          setBit(b, codec.row(winner[index].packed), false);
        }
      } else {
        const std::uint32_t *list = rows(node.rowSide) + node.begin;
        for (std::uint32_t index = 0; index < count; ++index) {
          setBit(b, list[index], v0Left);
        }
        for (std::uint32_t index = 0; index < node.nnz[w]; ++index) {
          setBit(b, codec.row(winner[index].packed), index < winnerLeftNnz);
        }
      }
      times.mark += since(t0);
      // Children swept on the way (dense) or after (sparse).
      ChildSweep sweeps[2];
      ChildSweep *swept[2] = {nullptr, nullptr};
      std::shared_ptr<FeatureCuts> childCuts[2];
      for (int child = 0; child < 2; ++child) {
        const std::uint32_t r = child == 0 ? leftCount : rightCount;
        const std::uint32_t childMin = rules->minChildRows(r);
        if ((child == 0 ? leftTerminal : rightTerminal) || r < kSweptChildRows ||
            (K == 2 && r >= tables.size) || childMin + 64 > kStageEntries) {
          continue;
        }
        childCuts[child] = std::make_shared<FeatureCuts>(F, classes);
        sweeps[child] = {r, childTotal[child].data(),
                         weightedImpurity(childTotal[child].data(), K, r, rules->criterion(),
                                          rules->logTable()),
                         childMin, childCuts[child].get()};
        swept[child] = &sweeps[child];
      }
      Node children[2];
      for (int child = 0; child < 2; ++child) {
        Node &c = children[child];
        c.begin = node.begin + (child == 0 ? 0 : leftCount);
        c.count = child == 0 ? leftCount : rightCount;
        c.depth = node.depth + 1;
        c.total = childTotal[child];
        c.features = features;
        c.side = node.side;
        if (sparseMode) {
          c.nnz = node.nnz;
          c.below = node.below;
          c.rowSide = node.rowSide ^ 1;
        }
        c.cuts = childCuts[child];
      }
      // Sparse: per (child, sparse feature) the class counts of its entries.
      std::vector<std::uint32_t> sparseClasses;
      if (sparseMode) {
        sparseClasses.assign(F * 2 * classes, 0u);
      }
      t0 = Clock::now();
      const std::size_t tasks = features.size() + (sparseMode ? 1 : 0);
      pool->parallelFor(tasks, [&](std::size_t index) {
        if (index == features.size()) { // the row list
          moveRowList(rows(node.rowSide) + node.begin, count, rows(node.rowSide ^ 1) + node.begin,
                      leftCount, keep);
          _mm_sfence();
          return;
        }
        const std::uint32_t f = features[index];
        const bool isWinner = f == w;
        const Entry *source = slot(f, node.side[f]) + node.begin;
        if (isSparse(f)) {
          std::uint32_t *cls = sparseClasses.data() + f * 2 * classes;
          if (isWinner) {
            // in order: the right part moves to leftCount (its capacity range)
            const std::uint32_t nnzW = node.nnz[f];
            Entry *e = slot(f, node.side[f]) + node.begin;
            if (keep != Keep::Left) {
              std::memmove(e + leftCount, e + winnerLeftNnz,
                           (nnzW - winnerLeftNnz) * sizeof(Entry));
            }
            const std::uint32_t b0 = node.below[f];
            children[0].nnz[f] = winnerLeftNnz;
            children[1].nnz[f] = nnzW - winnerLeftNnz;
            children[0].below[f] = std::min(b0, winnerLeftNnz);
            children[1].below[f] = b0 - std::min(b0, winnerLeftNnz);
            for (int child = 0; child < 2; ++child) {
              const Entry *ce = e + (child == 0 ? 0 : leftCount);
              for (std::uint32_t i = 0; i < children[child].nnz[f]; ++i) {
                ++cls[2 * codec.cls(ce[i].packed) + child];
              }
            }
          } else {
            std::uint32_t childNnz[2], childBelow[2];
            Entry *target = slot(f, node.side[f] ^ 1) + node.begin;
            moveSparse(source, node.nnz[f], node.below[f], target, leftCount, keep, childNnz,
                       childBelow, cls);
            for (int child = 0; child < 2; ++child) {
              children[child].nnz[f] = childNnz[child];
              children[child].below[f] = childBelow[child];
              children[child].side[f] = node.side[f] ^ 1;
            }
            _mm_sfence();
          }
          return;
        }
        Entry *target = isWinner ? nullptr : slot(f, node.side[f] ^ 1) + node.begin;
        if (!isWinner) {
          children[0].side[f] = children[1].side[f] = node.side[f] ^ 1;
        }
        if (swept[0] || swept[1]) {
          if (K == 2) {
            partitionAndSweep<TwoClassSweep<Crit, HasGap>>(source, target, count, leftCount, keep,
                                                           isWinner, f, swept);
          } else {
            partitionAndSweep<KClassSweep<0, Crit>>(source, target, count, leftCount, keep,
                                                    isWinner, f, swept);
          }
        } else if (!isWinner) {
          moveRows(source, count, target, 0, leftCount, keep);
          _mm_sfence();
        }
      });
      times.partition += since(t0);
      // Sparse columns' sweeps for the children.
      if (sparseMode && (swept[0] || swept[1])) {
        t0 = Clock::now();
        std::vector<std::pair<int, std::uint32_t>> work;
        for (int child = 0; child < 2; ++child) {
          if (swept[child]) {
            for (const std::uint32_t f : features) {
              if (sparse[f]) {
                work.emplace_back(child, f);
              }
            }
          }
        }
        pool->parallelFor(work.size(), [&](std::size_t index) {
          const auto [child, f] = work[index];
          const Node &c = children[child];
          const ChildSweep &info = sweeps[child];
          const Entry *e = slot(f, c.side[f]) + c.begin;
          std::uint32_t runCounts[64];
          const std::uint32_t *cls = sparseClasses.data() + f * 2 * classes;
          for (std::size_t k = 0; k < classes; ++k) {
            runCounts[k] = info.total[k] - cls[2 * k + child];
          }
          FeatureCuts &out = *info.out;
          const auto [first, last] = ends(c, f);
          out.constant[f] = !isCut(first, last, gap);
          if (!out.constant[f]) {
            out.cuts[f] = scanCounted<Crit, HasGap>(e, c.count, c.nnz[f], c.below[f], f, runCounts,
                                                    info.total, info.parentWeighted, info.minChild,
                                                    out.lefts.data() + f * classes);
          }
        });
        times.postSweep += since(t0);
      }
      if (check) {
        // Every swept child's cuts against a fresh whole sweep of its column.
        for (int child = 0; child < 2; ++child) {
          if (!swept[child]) {
            continue;
          }
          const ChildSweep &info = sweeps[child];
          for (const std::uint32_t f : features) {
            if (info.out->constant[f]) {
              continue;
            }
            std::vector<std::uint32_t> l(classes);
            const CutCandidate fresh = scan<Crit, HasGap>(children[child], f, info.total,
                                                          info.parentWeighted, info.minChild,
                                                          l.data());
            const CutCandidate &got = info.out->cuts[f];
            if (std::bit_cast<std::uint64_t>(fresh.gain) != std::bit_cast<std::uint64_t>(got.gain) ||
                fresh.leftCount != got.leftCount ||
                (HasGap && fresh.tries != got.tries)) {
              if (++checkMismatches <= 20) {
                std::printf("check: depth %d child %d feature %u: fused gain %.17g at %u tries %u, "
                            "whole %.17g at %u tries %u\n",
                            node.depth, child, f, got.gain, got.leftCount, got.tries, fresh.gain,
                            fresh.leftCount, fresh.tries);
              }
            }
          }
        }
      }
      for (int child = 0; child < 2; ++child) {
        const bool terminal = child == 0 ? leftTerminal : rightTerminal;
        if (!terminal && children[child].count >= kOutOfPlaceRows &&
            (maxDepth < 0 || node.depth + 1 < maxDepth)) {
          next.push_back(std::move(children[child]));
        }
      }
    }
    levelTimes.push_back(since(levelStart));
    level = std::move(next);
  }
}

} // namespace

int main(int argc, char **argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: sparse_gate DATA.f32 [--rows N] [--c45] [--depth D] "
                         "[--threads T] [--share S] [--mode dense|sparse|both] [--check] "
                         "[--repeat R]\n");
    return 2;
  }
  Gate gate;
  std::string path = argv[1];
  std::size_t rowsLimit = 0;
  int depth = 10;
  unsigned threads = 48;
  double share = 0.6;
  std::string mode = "both";
  int repeat = 1;
  std::string sharesPath; // write every feature's v0 and share, then stop
  for (int i = 2; i < argc; ++i) {
    const std::string arg = argv[i];
    auto value = [&]() { return std::string(argv[++i]); };
    if (arg == "--rows") rowsLimit = std::stoull(value());
    else if (arg == "--c45") gate.options.algorithm = Algorithm::C45;
    else if (arg == "--depth") depth = std::stoi(value());
    else if (arg == "--threads") threads = static_cast<unsigned>(std::stoul(value()));
    else if (arg == "--share") share = std::stod(value());
    else if (arg == "--mode") mode = value();
    else if (arg == "--check") gate.check = true;
    else if (arg == "--repeat") repeat = std::stoi(value());
    else if (arg == "--shares") sharesPath = value();
  }
  ThreadPool pool(threads - 1);
  gate.pool = &pool;
  auto t0 = Clock::now();
  gate.train = loadDataset(path, &pool, rowsLimit);
  gate.n = gate.train.rowCount;
  gate.F = gate.train.featureCount();
  gate.K = static_cast<int>(gate.train.classCount());
  std::printf("loaded %s: %zu rows, %zu features, %d classes (%.1f s)\n", path.c_str(), gate.n,
              gate.F, gate.K, since(t0));
  gate.codec = makeEntryCodec(gate.train.classCount(), gate.n);
  gate.options.maxDepth = depth > 0 ? depth : -1;
  depth = gate.options.maxDepth;
  gate.rules = std::make_unique<SplitRules>(gate.options, gate.train.classCount(), gate.n);
  const bool gini = gate.rules->criterion() == Criterion::Gini;
  fillCountTables(gate.n + 1, gini ? nullptr : &gate.xlog, gini ? &gate.inverse : nullptr, &pool);
  gate.tables = {gate.xlog.data(), gate.inverse.data(), static_cast<std::uint32_t>(gate.n + 1)};
  gate.setup = {gate.codec, gate.tables.xlog, gate.tables.inverse, gate.rules->minValueGap(),
                gate.rules->logTable(), true, gate.K};
  gate.data.reset(new Entry[2 * gate.F * gate.n]);
  gate.rowList.reset(new std::uint32_t[2 * gate.n]);
  gate.bits.assign(gate.n / 64 + 1, 0);

  // Most frequent value of every feature (from the raw column: a sorted
  // copy would do too) and its share.
  gate.sparse.assign(gate.F, 0);
  gate.v0.assign(gate.F, 0.0f);
  std::vector<double> shares(gate.F);
  {
    SlotMap slots = presortColumns(gate.train, gate.codec, gate.data.get(), 2 * gate.F, &pool);
    pool.parallelFor(gate.F, [&](std::size_t f) {
      const Entry *e = gate.data.get() + std::size_t{slots[f]} * gate.n;
      std::size_t best = 0, bestAt = 0;
      for (std::size_t i = 0; i < gate.n;) {
        std::size_t j = i + 1;
        while (j < gate.n && e[j].value == e[i].value) {
          ++j;
        }
        if (j - i > best) {
          best = j - i;
          bestAt = i;
        }
        i = j;
      }
      gate.v0[f] = e[bestAt].value;
      shares[f] = static_cast<double>(best) / static_cast<double>(gate.n);
      gate.sparse[f] = shares[f] >= share && shares[f] < 1.0;
    });
    std::size_t sparseCount = 0;
    double removed = 0, removedActive = 0, active = 0;
    for (std::size_t f = 0; f < gate.F; ++f) {
      if (shares[f] < 1.0) {
        active += 1;
      }
      if (gate.sparse[f]) {
        ++sparseCount;
        removed += shares[f];
        removedActive += shares[f];
      }
    }
    if (!sharesPath.empty()) {
      FILE *out = std::fopen(sharesPath.c_str(), "w");
      std::fprintf(out, "feature,v0,share\n");
      for (std::size_t f = 0; f < gate.F; ++f) {
        std::fprintf(out, "%zu,%.9g,%.6f\n", f, gate.v0[f], shares[f]);
      }
      std::fclose(out);
      for (const double t : {0.5, 0.6, 0.8, 0.9}) {
        double omitted = 0, act = 0;
        std::size_t c = 0;
        for (std::size_t f = 0; f < gate.F; ++f) {
          act += shares[f] < 1.0;
          if (shares[f] >= t && shares[f] < 1.0) {
            ++c;
            omitted += shares[f];
          }
        }
        std::printf("share >= %.1f: %zu features, omit %.1f%% of the non-constant features' "
                    "entries\n", t, c, 100.0 * omitted / act);
      }
    }
    std::printf("share >= %.2f: %zu sparse features of %zu (%g non-constant); they omit %.1f%% of "
                "all entries, %.1f%% of the non-constant features' entries\n",
                share, sparseCount, gate.F, active, 100.0 * removed / gate.F,
                100.0 * removedActive / active);
  }

  if (mode == "stats") {
    return 0;
  }
  auto presort = [&]() {
    const auto start = Clock::now();
    SlotMap slots = presortColumns(gate.train, gate.codec, gate.data.get(), 2 * gate.F, &pool);
    const double seconds = since(start);
    // Each feature's column and a free slot as its partner (not timed).
    gate.home.assign(slots.begin(), slots.end());
    std::vector<bool> taken(2 * gate.F, false);
    for (const std::uint32_t s : slots) {
      taken[s] = true;
    }
    gate.partner.clear();
    for (std::uint32_t s = 0; s < 2 * gate.F; ++s) {
      if (!taken[s]) {
        gate.partner.push_back(s);
      }
    }
    return seconds;
  };

  std::vector<Record> dense, sparse;
  for (int round = 0; round < repeat; ++round) {
    for (int m = 0; m < 2; ++m) {
      const bool isSparse = (round % 2 == 0) ? m == 1 : m == 0; // alternate the order
      if ((isSparse && mode == "dense") || (!isSparse && mode == "sparse")) {
        continue;
      }
      gate.sparseMode = isSparse;
      const double presortSeconds = presort();
      Times times;
      std::vector<Record> records;
      std::vector<double> levels;
      const auto start = Clock::now();
      if (gini) {
        gate.build<Criterion::Gini, false>(depth, times, records, levels);
      } else {
        gate.build<Criterion::Entropy, true>(depth, times, records, levels);
      }
      times.total = since(start);
      std::printf("round %d %-6s: big nodes %.3f s (sweep %.3f, mark %.3f, partition %.3f, "
                  "post-sweep %.3f), %zu nodes, presort %.3f s; levels",
                  round, isSparse ? "sparse" : "dense", times.total, times.sweep, times.mark,
                  times.partition, times.postSweep, records.size(), presortSeconds);
      for (double l : levels) {
        std::printf(" %.3f", l);
      }
      std::printf("\n");
      std::fflush(stdout);
      (isSparse ? sparse : dense) = std::move(records);
    }
  }
  if (gate.check) {
    std::printf("check (fused vs whole sweeps): %zu mismatches\n", gate.checkMismatches);
  }
  if (!dense.empty() && !sparse.empty()) {
    // C4.5 uses `tries` (MDL cost), CART does not (its sweeps count them
    // only where they evaluate cuts).
    const bool c45 = gate.options.algorithm == Algorithm::C45;
    std::size_t decisions = 0, cutsBad = 0, triesMore = 0, triesLess = 0, compared = 0;
    if (dense.size() != sparse.size()) {
      std::printf("MISMATCH: %zu dense nodes, %zu sparse\n", dense.size(), sparse.size());
      ++decisions;
    }
    for (std::size_t i = 0; i < std::min(dense.size(), sparse.size()); ++i) {
      const Record &d = dense[i], &s = sparse[i];
      if (d.feature != s.feature || d.leftCount != s.leftCount ||
          std::bit_cast<std::uint64_t>(d.threshold) != std::bit_cast<std::uint64_t>(s.threshold)) {
        if (++decisions <= 10) {
          std::printf("MISMATCH node %zu: dense f%d L%u, sparse f%d L%u\n", i, d.feature,
                      d.leftCount, s.feature, s.leftCount);
        }
      }
      for (std::size_t f = 0; f < d.cuts.size(); ++f) {
        const CutCandidate &a = d.cuts[f], &b = s.cuts[f];
        ++compared;
        if (std::bit_cast<std::uint64_t>(a.gain) != std::bit_cast<std::uint64_t>(b.gain) ||
            (a.valid() && (a.leftCount != b.leftCount || a.leftValue != b.leftValue ||
                           a.rightValue != b.rightValue))) {
          if (++cutsBad <= 10) {
            std::printf("MISMATCH node %zu feature %zu: dense %.17g L%u, sparse %.17g L%u\n", i, f,
                        a.gain, a.leftCount, b.gain, b.leftCount);
          }
        } else if (c45 && a.valid() && a.tries != b.tries) {
          (a.tries > b.tries ? triesMore : triesLess) += 1;
          if (triesMore + triesLess <= 5) {
            std::printf("tries differ node %zu feature %zu: dense %u, sparse %u\n", i, f, a.tries,
                        b.tries);
          }
        }
      }
    }
    std::printf("identity: %zu nodes, %zu (node, feature) cuts compared: %zu decision mismatches, "
                "%zu cut mismatches; C4.5 tries dense > sparse %zu, dense < sparse %zu\n",
                dense.size(), compared, decisions, cutsBad, triesMore, triesLess);
  }
  return 0;
}
