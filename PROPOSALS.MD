# Proposals: faster and leaner C4.5 and CART (December 2026)

Ideas for the optimized C++ implementations (`--optimized`, `--parallel`,
`--gpu-only`, `--hybrid`), from a review of `src/`, the paper, the saved
profiles, `docs/PERFORMANCE.md`, `docs/CPU.md` and the git history (including
the archived `SUGGESTIONS.MD`, `git show 4a03c76f:SUGGESTIONS.MD`). Nothing
here is implemented yet. Each one is a separate experiment for a separate
agent.

Two reviews went into this file; each proposal names its source:
**GPT Astra** (proposals 1-5), **Gemini 4 Neon** (6-11), or both where the
two reviews found the same idea (4 and 5, with the details merged).

## Rules for every experiment

* **Do not touch the baseline implementation** (`--baseline`).
* **Byte-identical trees** on the golden tests and the full benchmark
  datasets. A proposal that changes a tree is rejected.
* **Memory must not grow much.** A memory saving is accepted only if training
  time stays the same within noise or improves.
* **Measure on mordor3** (see the `mordor` skill and memory notes):
  interleaved A/B of the two builds in one job, order reversed every round,
  on epyc (48-core EPYC) and dell (Xeon), plus hopper/ampere for GPU changes.
  Report train time and peak RSS (and GPU memory for GPU changes).
* One experiment per branch; ask the user before merging into `main`.

## Where the time goes

The arithmetic is already well tuned; memory traffic dominates. On epyc
(48 threads) the partition is 69% of CART's training on ECBDL and 44% on
HIGGS, the split search 11% and 25%
(`bench/cluster-profiling/BENCHMARK.md`). Proposals that cut bytes moved are
the most promising.

## Recommended order

**2 → 4 → 6 → 11 → 7 → 5 → 10 → 9 → 8 → 1 → 3.** The small, contained ones
first (2, 4, 6, 11, 7, 5, 10: each touches one function or one buffer); the
GPU kernel changes (9, 8) next; 1 and 3 promise the largest wins in both speed and memory but
are big redesigns.

---

## 1. Compact presorted entries (4 bytes instead of 8)

**By:** GPT Astra

**Applies to:** CART on all data; C4.5 on features where it is exact. CPU
first, GPU later.

Each presorted entry is 8 bytes: a `float` value and a packed `row << classBits
| class` (`struct Entry`, `src/algo/split_math.h`). During training CART does
not need the value itself, only whether two neighbouring entries differ
(whether a cut between them is a candidate). That fits in one bit next to the
row and class. The threshold of the winning cut is read from the raw column
(still kept by the CPU backends) when the split is chosen.

A stable partition keeps the information: when an entry moves to a child,
its "differs from the previous entry" bit is the OR of the bits of the
entries skipped since that child's previous entry. The bit is computed in
the same pass that moves the rows.

C4.5 needs the value gap rule (`distinct()`) and threshold counting; the
compact form is exact only on features where every two distinct values are
further apart than the gap (true for integer data; checkable on the distinct
values at presort time). Other features keep 8-byte entries, so sweeps,
partitions, kernels and hand-offs exist for both entry types.

**Evidence:** the archived SUGGESTIONS.MD (B1) prototyped `moveRows()` alone
on 4-byte words (November 2026, a column per thread): epyc 1.05x (11M x 28,
48 threads), 1.54x (11M x 48), 1.50x (15M x 96); dell 1.77x, 1.73x, 2.04x.
Microbenchmarks only; the full change was never built, and its GPU gate (G7)
was never measured.

**Memory:** about half of the presorted columns (`8 · (F + spare) · n` bytes,
`docs/CPU.md`) on eligible data, on the GPU twice the rows.

**Risk:** high (rows need ≤ 31 − classBits bits; two entry types everywhere).
Gate: first benchmark the whole fused partition + child sweep with the
boundary bit propagated, not just the move. Continue only if it is clearly
faster on epyc and dell.

---

## 2. Binary gain bound from two corners instead of four

**By:** GPT Astra

**Applies to:** both criteria, CPU and GPU, two-class data. Smallest change,
do it first.

The skip test of a block of cuts takes the maximum of the gain at four
corners of the class-count rectangle:
`src/build/cpu_sweep.h` (`estimateAt(l0lo,l1lo)`, `(l0hi,l1hi)`,
`(l0hi,l1lo)`, `(l0lo,l1hi)`) and `src/build/gpu_kernels.cuh` (`tileUpper`,
`gainAt` at four corners). For two classes the maximum over the rectangle is
always at one of the two "opposite" corners: `(l0hi, l1lo)` (most class 0
and least class 1 on the left) or `(l0lo, l1hi)`. For entropy and Gini,
once one class is over-represented on the left, more of it or less of the
other cannot lower the gain.

A numerical check over 21,451,250 rectangles (both criteria, class totals
1..25, every sub-rectangle) found no counterexample:
with `c[i][j]` the children's weighted impurity for `i` class-0 and `j`
class-1 rows on the left, `min(c[i][w], c[u][j]) <= min(c[i][j], c[u][w])`
for every `i<=u`, `j<=w` (lower impurity = higher gain, so the two
same-direction corners never beat the opposite ones). Before merging, write the short proof down and keep the existing
rounding slack (`boundSlack`, `kTieEps`) unchanged.

**Gain:** half the corner evaluations (divisions, table reads) in every
bounded block/tile.
**Memory:** unchanged.
**Risk:** low; check tree identity and that the skip rate does not change.

---

## 3. Exact histograms for low-cardinality features

**By:** GPT Astra

**Applies to:** both algorithms, data whose features have few distinct
values (MNIST8M: 784 pixels, values 0..255; chess; other integer/discrete
features).

Every pixel of MNIST8M takes an 8-byte presorted entry today
(`src/build/presort.cpp`). For such features:

* store each value as an exact 1-byte code (index into the feature's sorted
  distinct values);
* share one row order (or the node's row list) across these features instead
  of one presorted column each;
* build exact class histograms per node (count per code and class), sweep the
  ≤ 256 candidate cuts from the histogram;
* build the smaller child's histogram and get the larger one by subtraction
  from the parent's where practical.

This is **not** approximate binning: every distinct value is still a
candidate, and C4.5's threshold counting and gap rule must give the same
results (the codes map back to the same thresholds).

**Memory:** MNIST8M's feature payload could fall from 50.8 GB to 6.35 GB
(before the row lists and the raw dataset).

**Risk:** medium to high. Histogram set-up and small nodes could eat the
gain. Start with datasets where every feature qualifies (MNIST8M), CPU only;
mixed datasets later.

---

## 4. Smaller count tables

**By:** GPT Astra, Gemini 4 Neon

**Applies to:** CPU (`--optimized`, `--parallel`, the hybrid's CPU part),
very large datasets.

`countTables()` (`src/build/cpu_grower.cpp`) fills one double per training
row for the criterion in use (`x log2 x` for entropy, `1/x` for Gini): 800 MB
at 100M rows, 8 GB at 1B, 16 GB on chess 2B.

Earlier work: `b0f71802` fills only the criterion's table (-8.5% time,
-765 MiB on chess 100M); C2 (no table for multi-class data or `--parallel`
Gini) was within noise at 48 threads and not merged
(`docs/PERFORMANCE.md`, "four suggestions merged"). Given the memory goal,
revisit C2 and extend it to C4.5: a table bounded in size (e.g. a few million
entries) with direct `log2` above it, first on low-cardinality data, where
the block skip already avoids most evaluations. The specialised binary
sweeps must stay fast when the table no longer covers every count.

Where the tables are read (Gemini 4 Neon): only in `TwoClassSweep`'s block
bound (`estimateAt()`, `src/build/cpu_sweep.h`), never in the exact
`cutGain`. So above a bounded table (or the static 65,536-entry
`defaultCountTables()`), the bound can compute its values directly: for Gini
`1/x` is one division; for entropy `x·log2 x` can use the float exponent plus
a 4-8 KiB L1 table of `log2(1 + m)` with interpolation, its error bound added
to `boundSlack_`. The bound only decides which blocks are skipped, so a
slightly looser bound still gives the same tree (check that the skip rate
does not drop). Besides memory this removes random reads into an 84-120 MB
table on HIGGS and ECBDL C4.5.

Also worth checking here: the open issue "C4.5 on big chess runs at two
speeds" (`docs/PERFORMANCE.md`). The saved profiles put the extra time before
the first sweep, where the count table is filled. A suspect, not a proven
cause. Gemini 4 Neon's reading of `bench/cluster-profiling/cpu-epyc-chess_2b`
(C4.5, 10 runs): build 2.38-2.49 s with 7.6-7.8 thread-s of `other`, or
2.84-3.12 s with 23-31 thread-s; sweep and partition are the same in both.
`fillCountTables()` (`src/build/cpu_builder.cpp`) first-touches 16 GiB inside
the build in `kChunks = 64` chunks on 48 threads (16 threads take a second
chunk while 32 wait), so page-fault cost (THP, NUMA) lands directly on the
critical path. Dropping the big table removes it either way.

**Memory:** up to ~16 GB on chess 2B.
**Risk:** low to medium.

---

## 5. Reuse the upload staging buffers for hybrid hand-offs

**By:** GPT Astra, Gemini 4 Neon

**Applies to:** `--hybrid` host code.

`Staging` (`src/build/gpu_host.cuh`) page-locks four 32 MiB upload buffers
(`kBuffers`, `kBytes`) and, for `--hybrid`, two more 128 MiB hand-off
buffers (`kHandOffBuffers`, `kHandOffBytes`, `prepareHandOff()`). The phases
do not overlap: once the upload and presort finish, the upload buffers are
idle.

Allocate two contiguous 128 MiB buffers, use them as the four 32 MiB upload
regions, then as the two hand-off buffers. For shallow trees, also try making
the second hand-off buffer only when the first hand-off needs it.

The saved HIGGS profiles spend about 80-90 ms allocating the hand-off buffers
while the depth-10 runs hand off only ~3 MB (CART) and ~5.6 MB (C4.5).
(Gemini 4 Neon: `setup_buffers` is 48-66 ms with `--gpu-only` and 131 ms with
`--hybrid` on the H100's HIGGS; chess hands off nothing at depth 10.)

Also try (Gemini 4 Neon): allocate the staging buffers as 2 MiB-aligned
`mmap` + `MADV_HUGEPAGE` + `cudaHostRegister`, as `PinnedBuffer` in
`src/build/gpu_host.cuh` already does ("with huge pages 4x faster"), instead
of `cudaMallocHost` with 4 KiB pages. This also speeds up the 4×32 MiB upload
buffers that `--gpu-only` allocates.

**Memory:** 128 MiB less page-locked RAM, more for shallow trees.
**Risk:** low to medium: keep the synchronisation (`done` events), the
buffers' NUMA placement (GPU's node) and the large transfer sizes.

---

## 6. C4.5 training-value thresholds without the distinct values

**By:** Gemini 4 Neon

**Applies to:** C4.5 on the CPU backends first; `--gpu-only` and
`--hybrid` if their raw values are still available at the end.

`DistinctValues` (every feature's sorted distinct training values) is used
only by `c45UseTrainingValueThresholds()` (`src/algo/c45_pruning.cpp`),
which replaces each decision node's threshold by the largest training value
of its feature at or below it. Building it costs two extra passes over all
presorted columns (`distinctValues()`, `src/build/cpu_grower.cpp`; 8 bytes
per entry, all features) plus the values array itself. The saved profiles
show the cost as C4.5's presort minus CART's on the same data: ECBDL 15M
+1.90 s on dell (4.16 vs 2.26 s, against a 8.8 s build) and +0.35 s on epyc
(1.25 vs 0.90 s). On the GPU it is `presortDistinct` + `downloadDistinct`
(about 100 ms on ECBDL 15M, more on SOREL 4M, which downloads ~1G floats).

Instead, after the tree is grown (and pruned), group the decision nodes by
feature and read only the raw column (`train.column(f)`, 4 bytes per row) of
the features the tree uses (on ECBDL and SOREL most features are unused):

* few thresholds on a feature (say ≤ 16): one pass keeping the max below
  each threshold in registers;
* more: sort the thresholds, find each value's slot by binary search, then a
  prefix max over the slots. Same result as the binary search in the
  distinct values.

Fall back to the current path where it would be slower: very large trees
(millions of thresholds on one feature, e.g. unlimited-depth airline) or a
backend whose raw values were released. The thresholds must be bit-identical
(`--dump` against main on every C4.5 case, pruned and unpruned).

**Gain:** up to ~1.9 s (dell) and ~0.35 s (epyc) of C4.5 training on ECBDL
15M, less on narrow data.
**Memory:** the distinct values (up to 4 bytes per entry; GBs on SOREL and
chess) are no longer kept.
**Risk:** low to medium (threshold identity; the fallback rule).

---

## 7. Partition blocks: read each row's flag once

**By:** Gemini 4 Neon

**Applies to:** CPU `--multicore` big nodes (`partitionInBlocks()`,
`src/build/cpu_builder.cpp`), most of all narrow data with many rows (chess).

Each block of `kPartitionBlock` (16,384) entries first counts its left rows
(`leftBit(leftBits, ...)` per entry), then `moveRows()` looks up the same
16,384 flags again. The flags are indexed by row id, so in a deep node's
column they are random reads into a bitmap of `rows / 8` bytes (250 MB on
chess 2B, bigger than L3). Store the block's flags in a 2 KiB stack bitmap
while counting (`popcount` for `mine`), and let the move read them from there
in order. The second lookups may already hit L2/L3 (16K lines), so the gain
is not certain: measure it.

Partition is about half of `--multicore` training on chess 2B (epyc: 78
thread-s of `partition` against 20 of sweep per run).

**Gain:** unknown, possibly large on chess 500M-2B; small elsewhere.
**Memory:** 2 KiB of stack per thread.
**Risk:** low (same moves, same order). Keep the `Keep::Left/Right` paths and
the non-temporal stores.

---

## 8. GPU partition: write fewer bytes

**By:** Gemini 4 Neon

**Applies to:** `--gpu-only` and the GPU levels of `--hybrid`.

`partition` is the largest GPU kernel in the saved hopper profiles (CART,
depth 10): 1,414 ms of ECBDL 15M's build, 453 of chess 2B's 783 ms, 49 ms
of HIGGS's. Two ways to move less:

1. **Children that are leaves are not written.** `NodeDesc::partition`
   (`src/build/gpu_kernels.cuh`) is 0 only when both children are leaves; when
   one is, its rows are still written to every column. Send a two-bit
   keep mask instead (as the CPU's `Keep::Left/Right`) and skip the leaf
   side's writes (the histogram counts for it are not needed either). Helps
   lopsided splits (ECBDL, pure children) and deep trees.
2. **A column that is every split node's winner stays where it is.** In the
   winner's column a node's left rows are already a prefix of its range, so
   if feature f is the split feature of every partitioned node of a level
   (always at the root; often on chess, which has 2 features and 1-3 nodes
   per level), f's column does not move. On chess 2B that is half the bytes
   of those levels.

Check `ptxas -v`: the partition kernels must not gain registers (see the
register notes in `docs/PERFORMANCE.md`).

**Gain:** (2) up to ~half of chess's partition levels; (1) depends on how
many children are leaves, largest for unlimited depth.
**Memory:** unchanged.
**Risk:** medium (the slot bookkeeping in `GpuGrower`, the look-back
counts, the next level's tile histograms).

---

## 9. GPU split kernels specialised by criterion and for two classes

**By:** Gemini 4 Neon

**Applies to:** `tileExactKernel`, `tileExactSmallKernel`, `tileBoundKernel`
(`src/build/gpu_kernels.cuh`).

The criterion is a runtime value (`params.criterion`), so every kernel holds
both the Gini and the entropy (`log2`, double) code, and `isCut` compares in
double even for CART (gap 0). Make the criterion a template parameter (two
instantiations per kernel). For `MAXK == 2`, count only class 1 (class 0 is
`position - left[1]`): one ballot and one counter instead of two. In
`tileBoundKernel`, return early for a C4.5 tile with no allowed cut
(`tileTries == 0`).

`tileExact` takes 7.2 ms (CART) and 22.6 ms (C4.5) on the H100's HIGGS build
and ~155 ms on ECBDL 15M (about 9% of the build).

**Gain:** fewer registers and instructions in the exact sweep; size unknown.
**Memory:** unchanged.
**Risk:** medium: earlier kernel changes lost occupancy through registers
(`docs/PERFORMANCE.md`); keep each change only if `ptxas -v` and the A/B
agree.

---

## 10. GPU column slots aligned to 64 KiB instead of 2 MiB

**By:** Gemini 4 Neon

**Applies to:** `--gpu-only`, `--hybrid` on wide data.

Every column slot is `rows` entries rounded up to `kSlotAlign` = 2 MiB
(`src/build/gpu_grower.cu`). The rounding is the same for every slot, so the
waste is up to 2 MiB times the slot count: about 1.55 MB × 2,382 slots =
3.7 GB on SOREL 4M, 1.6 MB × 632 = 1.0 GB on ECBDL 15M. The alignment was
added because unaligned slots made airline's partition 5% slower (commit
5faed68a); a 64 KiB alignment keeps an old and a new place aligned alike for
every cache line, sector and DRAM burst.

**Gain:** none expected in time.
**Memory:** up to 3.7 GB VRAM on SOREL 4M (it uses ~78 of the H100's 80 GB),
~1 GB on ECBDL 15M.
**Risk:** low. Accept only if partition time is unchanged on airline, ECBDL
and HIGGS (hopper and ampere).

---

## 11. C4.5 pruning: a leaf as largest branch needs no routing

**By:** Gemini 4 Neon

**Applies to:** pruned C4.5, all backends (`C45Pruner::settle()`,
`src/algo/c45_pruning.cpp`).

`settle()` asks how many errors the largest branch makes with its sibling's
rows (`errorsWithExtraRows()`), routing every row of the sibling. When the
largest branch is a leaf, every row lands in it, so the answer is the leaf
estimate of the node's own counts (`tree_.counts(id)`) with the **leaf's**
label (`nodes[largest].label`, which may differ from the node's): O(classes)
instead of a pass over the sibling's rows. After bottom-up pruning of a full
tree this is the common case near the leaves. The result must be the same
double (same estimator call on the same counts).

**Gain:** a share of the pruning time (ECBDL full tree: 1.9 s,
`docs/CPU.md`); measure on the pruned accuracy benchmark.
**Memory:** unchanged.
**Risk:** low.

---

## Already tried and dropped (do not retry)

See `docs/PERFORMANCE.md` and `docs/FLOAT-VS-DOUBLE.md` for the numbers.

* **float instead of double in split scoring:** slower in many cases and
  changes trees.
* **Fewer spare column slots:** HIGGS CART 33-35% slower with 8 slots
  (`docs/CPU.md`).
* **Releasing the raw training values in the CPU backends:** up to 48%
  slower builds.
* **Cross-feature gain floor on the CPU (G2), tile bound for >2 classes (G3),
  per-thread left bitmaps (G4), no arena zero-fill for shallow trees (G9),
  `cutGain` reading the big `c log2 c` table (C3), per-node work by features
  (C4), SSE2 block counting (C5), larger log tables:** within noise or mixed.
* **Prefetching partition flags, skipping final-level writes, radix
  write-combining, `-march`-style compiler flags, ordinary stores instead of
  streaming stores:** no consistent gain.
* **Packed GPU uploads (PACK) and SORTBITS in their earlier form:** slower
  (extra host scans).
* **Faulting the arena in ahead of hand-offs (`MADV_POPULATE_WRITE`), chunked
  arena page-locking:** slower or no net win.
* **From the archived SUGGESTIONS.MD, looked at and not suggested:** the CPU
  for SOREL's long thin tails, a fused GPU last-level partition + sweep,
  2^k-way partitions or SLIQ class lists, dense row ids per subtree,
  `markGoesLeft` only over the winner's tiles, batched task submission, a
  cross-feature bound for C4.5.
* **Looked at by Gemini 4 Neon and not proposed:** a tile/block bound for
  more than two classes from superadditivity (`W(l) ≥ W(a)` for `l ≥ a`; valid
  but close to G3, which gained only 0.4%, and MNIST8M's columns have few
  cuts); cheaper `ThreadPool::parallelFor` wake-ups (no evidence that wake-ups,
  not load imbalance, are the idle time); the GPU memory pool's first
  `cudaMallocAsync` stall (already fixed in `gpuPrepare()`); not allocating
  `hostGoesLeft_` with `--gpu-only` (never touched, so no RSS); folding the
  presort's prefix count into its first pass (saves one 4-byte read of a
  ~40-byte-per-row presort).
