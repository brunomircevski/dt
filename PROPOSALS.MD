# Proposals: faster and leaner C4.5 and CART (December 2026)

Ideas for the optimized C++ implementations (`--optimized`, `--parallel`,
`--gpu-only`, `--hybrid`), from a review of `src/`, the paper, the saved
profiles, `docs/PERFORMANCE.md`, `docs/CPU.md` and the git history (including
the archived `SUGGESTIONS.MD`, `git show 4a03c76f:SUGGESTIONS.MD`). Nothing
here is implemented yet. Each one is a separate experiment for a separate
agent.

Three reviews went into this file; each proposal names its source:
**GPT Astra** (proposals 1-5), **Gemini 4 Neon** (6-11), **Gemini second pass**
(12-19, bolder architectural and hardware-level ideas), or both where the first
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

**2 → 4 → 6 → 11 → 7 → 5 → 18 → 10 → 9 → 8 → 17 → 16 → 14 → 15 → 1 → 3 → 13 → 12 → 19.**
The small, contained ones first (2, 4, 6, 11, 7, 5, 18, 10: each touches one
function, threshold or buffer); the GPU kernel and staging-copy changes next
(9, 8, 17, 14) alongside CPU SIMD/NUMA (16, 15); the major data-structure and
system redesigns last (1, 3, 13, 12, 19), which promise the largest wins in both
speed and memory.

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

## 12. Exact histogram-pruned CART (branch-and-bound over quantile bins)

**By:** Gemini second pass

**Applies to:** CART on all datasets (continuous and discrete, CPU and GPU);
generalizes proposal 3 to arbitrary continuous float32 features without losing
exactness.

Presorted columns move `16 · F · n` bytes per tree level (read + write 8-byte
entries across all `F` features), which is why partition is 69% of CPU time and
82% of GPU build time on ECBDL 15M and why full ECBDL'14 (32M × 631) and full
SOREL-20M (12.7M × 2,381) do not fit on an 80 GiB GPU. Histogram libraries
(LightGBM, XGBoost, cuML) avoid presorting and per-feature partitioning, but
give approximate splits. You can get **histogram speed and memory with 100%
exact CART trees**:

1. **Quantile binning once (no presort):** From a deterministic sample (e.g.
   65K rows per feature), pick up to 255 sorted split edges so each feature is
   stored as a `uint8_t` bin matrix (`1 · F · n` bytes, **8× smaller** than
   presorted columns). Heavy-hitter values (such as `0.0f` on sparse features)
   get their own exact singleton bin.
2. **Histogram + subtraction trick:** Each node owns only a slice of a single
   `4 · n` row-id array (no per-feature partitioning — **2F× less partition
   traffic**). Build 256-bin class histograms for the **smaller** child only
   (`<= 0.5 · F · n` bytes read per level, up to **32× less memory traffic**
   than presorted columns) and get the larger child's histogram by subtraction
   from the parent's.
3. **Exact branch-and-bound pruning of bins:** Because bin intervals are
   disjoint and ordered, every valid bin boundary is a real cut whose exact
   gain is a proven lower bound on the node's best gain:
   `nodeLower = max_{f, b} gain(f, b)` across all features. For every bin `b`
   of every feature `f`, compute the exact upper bound `binUpper(f, b)` from
   the counts before and after bin `b` (two-corner bound from proposal 2 for
   `K = 2`, or superadditivity `(W(total) - W(a) - W(total - z)) / n` for
   `K > 2`). Any bin with `binUpper + boundSlack < nodeLower - kTieEps`
   provably cannot beat or tie `nodeLower` and is eliminated — typically
   **95-99%+ of all features and >99% of bins** on wide CART datasets.
4. **Exact refinement of surviving bins only:** For the tiny fraction of
   surviving multi-value bins, gather their raw `(value, class)` pairs from
   `train.column(f)`, sort them in cache (or run a 2nd-level 256-way sub-bin
   filter if a surviving bin is large), and evaluate exact double-precision
   `cutGain` with the standard `kTieEps` tie rule. Singleton bins (and all
   features with ≤ 256 distinct values, like MNIST8M) need zero refinement. If
   the winning cut is a bin boundary, one pass over the single winning feature
   recovers the exact `(leftValue, rightValue)` midpoint.

On GPU, the `uint8_t` bin matrix for **full ECBDL'14 (20.2 GB)** and **full
SOREL-20M (30.2 GB)** fits comfortably in 80 GiB VRAM (with the ~0.5%
surviving bins refined on the host from raw host RAM when raw floats do not
fit on device). Note: for C4.5, exact MDL `tries` counting inside unrefined
continuous bins with `< 1e-5` gaps is harder; start with CART (which does not
use `tries`), plus C4.5 features whose bins are singletons or have all values
more than `1e-5` apart.

**Gain:** potentially 3-10× faster CART on wide datasets (ECBDL, SOREL,
MNIST8M) and enables full ECBDL'14 / full SOREL-20M on a single 80 GiB GPU.
**Memory:** replaces `8 · (F + spare) · n` presorted columns with `1 · F · n`
bin codes (~8× less working memory).
**Risk:** high (major redesign; must handle near-pure / zero-gain nodes where
many bins survive without regressing vs presorted; verify bit-identical CART
trees across all datasets and edge cases).

---

## 13. Sparse (default-value-omitted) presorted columns

**By:** Gemini second pass

**Applies to:** both **CART and C4.5**, CPU and GPU, on any continuous or
discrete feature where one dominant value `v0` (typically `0.0f`) makes up
≥ 50-60% of rows (MNIST8M ~81% zeros, SOREL-20M / SOREL 4M, sparse features of
ECBDL'14, one-hot features of covertype).

Unlike proposals 1, 3 and 12, this works cleanly for **continuous sparse C4.5
features** as well as CART:

* At presort time, if feature `f`'s most frequent value `v0` covers ≥ 60% of
  rows, **omit all `v0` rows from column `f`** — store only the sorted
  non-`v0` entries (each `(node, f)` tracks its own `[begin, end)` range, which
  the GPU's `Segment` struct already supports).
* During a sweep of `(node, f)`, the class counts of the omitted `v0` rows are
  exact by subtraction: `missing[k] = nodeTotal[k] - sum(non-v0 entries)`.
  Sweep entries `< v0`, inject the entire `missing[0..K-1]` vector in one O(K)
  step when crossing `v0` (handling the cuts just before and after `v0`, C4.5's
  `1e-5` gap around `v0`, and `isSkippableCut` for `missingCount == 1`), then
  sweep entries `> v0`.
* When a sparse column wins a split, **one side of the split contains zero `v0`
  rows** (all `v0` rows go left if `v0 <= threshold`, else right). Always mark
  the side that excludes `v0` directly from the compact sparse column and flip
  `marksRight` if needed — no dense column or raw values required on GPU. Keep
  one tiny `4 · n` dense row-id list only if C4.5 pruning needs `leafOfRow` for
  a node whose active features are all sparse.
* A node whose range in a sparse feature is empty immediately drops that
  feature as constant (`== v0`).

**Gain:** cuts presort, partition, and (with sparse upload) PCIe traffic
proportionally to density (~3-5× on MNIST8M and sparse SOREL features) for
**both** CART and C4.5.
**Memory:** 3-5× smaller presorted columns on sparse datasets (potentially
fitting much larger SOREL samples on 80 GiB GPUs).
**Risk:** medium to high (per-`(node, feature)` ranges on CPU, careful edge
cases for `v0` cuts, C4.5 `1e-5` gap and singleton boundary rule).

---

## 14. Folded SIMD packing, zero-compression and bit-range inside GPU staging copies

**By:** Gemini second pass

**Applies to:** `--gpu-only` and `--hybrid` upload + presort
(`uploadStaged()`, `gatherKernel`, `cub::DeviceRadixSort` in
`src/build/gpu_grower.cu`), which make up **31-40% of total GPU training time**
on ECBDL 15M (1.08 s), SOREL 4M (~1.1 s), MNIST8M (~0.7 s) and chess 2B
(0.50 s).

Earlier `PACK` and `SORTBITS` experiments (`docs/PERFORMANCE.md`, October 2026)
were slower because they ran a **separate** host scan over the dataset before
staging. As that note observed, *"a new try would have to fold the scan into
the staging copy."* In `uploadStaged()`, 16-24 CPU copier threads are already
reading every float from host RAM into the 32 MiB staging buffers while waiting
on PCIe DMA (~35-52 GB/s on H100, ~24 GB/s on A100 — far below host memory
bandwidth). Folding SIMD inspection and lossless packing into that copy loop
adds **zero extra host DRAM reads**:

* **Integer packing:** Detect chunks/features of integers in `[0, 255]` (all
  784 features of MNIST8M, binary/small-int features of ECBDL/SOREL) and pack
  into `uint8_t` (4× less PCIe) or `uint16_t` (2× less PCIe) directly into the
  staging buffer; `gatherKernel` unpacks on the fly at 2 TB/s.
* **Sparse zero-compression:** For chunks with >60% zeros (SOREL, ECBDL), emit
  a 1-bit-per-row mask plus only non-zero floats (up to 4× less PCIe), unpacked
  by `gatherKernel` (or kept sparse with proposal 13).
* **Exact `(begin_bit, end_bit)` for CUB radix sort:** Compute `all` (AND) and
  `any` (OR) of the float sort keys in registers during the staging copy, and
  pass the exact varying bit range to `cub::DeviceRadixSort::SortKeys`: 8 bits
  instead of 32 on byte features (4× fewer radix passes), ~26 bits on `chess`
  (-25% `presortSort`).

**Gain:** up to ~0.5 s on MNIST8M (-22% total GPU time), ~0.4-0.7 s on SOREL
4M and ECBDL 15M, ~50 ms on `chess_2b`.
**Memory:** unchanged (or slightly less temporary device space).
**Risk:** medium (staging protocol + unpack kernel; must keep upload
pipelining and overlap with presort).

---

## 15. Socket-affine column slots and NUMA-aware pool on multi-socket CPUs

**By:** Gemini second pass

**Applies to:** `--parallel` on 2-socket servers (`epyc`: 2× EPYC 9255;
`dell`: 2× Xeon Gold 6542Y), both CART and C4.5, wide datasets (ECBDL'14,
SOREL-20M, MNIST8M, HIGGS).

Currently `work_` (`174 GiB` on full ECBDL, `242 GiB` on full SOREL-20M) is
first-touched by whichever thread grabs each feature during `presortBig`, and
`partition()` moves features into arbitrary free slots from a global queue. On
2-socket servers, roughly **half of all column reads and writes cross the
inter-socket link (xGMI / UPI)** — moving ~680 GB across sockets on ECBDL 15M
alone. This is distinct from the dropped hybrid-GPU NUMA branch
(`docs/PERFORMANCE.md`, which only pinned tiny GPU hand-off subtrees) and from
single-socket `numactl --membind`.

Instead, partition features and spare slots evenly by NUMA node (Socket 0 owns
features `0 .. F/2 - 1` and `spare / 2` spare slots; Socket 1 owns the rest)
with a per-socket worker queue and per-socket free-slot list:

* During `presortBig` (`chunks == 1`), each socket presorts only its own
  features into its own slots (100% local first-touch).
* During big-node sweeps and out-of-place partitions (`partitionAndSweep`),
  each socket processes only its own features and moves them only into its own
  socket's spare slots (**100% local DRAM reads and writes, zero cross-socket
  column traffic**). Only the small `leftBits` bitmap (1.3-2.5 MB, cached in
  both sockets' L3) is read across sockets.
* For small depth-first subtrees (where one thread owns all features of a
  node), let work-stealing across sockets run as today once nodes fit in L3.

**Gain:** higher effective memory bandwidth and better 48-thread scaling on
wide datasets (especially `dell`, which currently scales only 24-28× on 48
cores, and `epyc` on full ECBDL'14 / SOREL-20M).
**Memory:** unchanged.
**Risk:** medium (per-socket `ThreadPool` queues + per-socket slot allocation;
must not hurt narrow datasets like `chess` with 2 features, where `chunks > 1`
keeps all cores busy).

---

## 16. Runtime-dispatched AVX-512 `VPCOMPRESSQ` partition and wide SIMD mark/sweep (CPU)

**By:** Gemini second pass

**Applies to:** `--optimized`, `--parallel`, and `--hybrid` CPU subtrees, both
CART and C4.5, on AVX-512 CPUs (`epyc` Zen 4, `dell` and `hopper` Sapphire
Rapids).

The Makefile compiles with baseline SSE2 only because global `-march=native`
regressed 1-thread EPYC C4.5 by 5-7% (`docs/PERFORMANCE.md`). However, all
cluster CPUs support native 512-bit AVX-512 with 1-cycle register
`VPCOMPRESSQ`. Compiling **only** the hot memory-compaction and counting loops
with `__attribute__((target("avx512f,avx512vl,popcnt")))` behind a runtime
`__builtin_cpu_supports("avx512f")` check avoids touching GCC's codegen on any
other function:

* **Vectorized 2-way stable partition (`partitionFeature`, `partitionAndSweep`,
  `moveRows`):** Load 8 entries (64 B = 1 cache line), form an 8-bit mask from
  `leftBits` (or load 1 byte directly from proposal 7's `blockBits`), emit both
  sides branchlessly with register `_mm512_maskz_compress_epi64` +
  `_mm512_storeu_si512` (1 instruction per side for 8 entries instead of 8-16
  scalar stores and loop-carried index updates), advance by `popcnt(mask)` and
  `8 - popcnt(mask)`. In `partitionAndSweep::flush()`, write full 64-byte cache
  lines with `_mm512_stream_si512` (8× fewer streaming stores than
  `_mm_stream_si64`).
* **`markByValue()` (`src/build/cpu_builder.cpp`):** Compare 16 floats at once
  via `_mm512_cmp_ps_mask` (4 instructions per 64-bit word vs 16 SSE2 passes).
* **`TwoClassSweep` block loops (`src/build/cpu_sweep.h`):** 16-entry
  `blockOnes` in 4 AVX-512 instructions and 8-wide double `blockTries` for
  C4.5 (4× wider than SSE2).

Biggest win is on L1/L2-resident in-place partitions (`partitionFeature` in
deep trees and `--hybrid` CPU subtrees, which are compute-bound) and on
1-thread `--optimized` builds.

**Gain:** potentially 2-4× faster in-place partitions (deep trees, `--hybrid`
CPU side) and faster `--optimized` / `markByValue` / `partitionAndSweep` on
Zen 4 and Sapphire Rapids.
**Memory:** unchanged (64-byte tail padding on staging buffers).
**Risk:** low to medium (no FP rounding changes; portable binary via runtime
CPUID dispatch; test on both `epyc` and `dell` for any AVX-512 frequency
downclocking on Intel).

---

## 17. GPU `partitionKernel` memory-subsystem and specialization overhaul

**By:** Gemini second pass

**Applies to:** `--gpu-only` and `--hybrid` (`partitionKernel` in
`src/build/gpu_kernels.cuh`). Orthogonal to proposal 8 (fewer bytes written)
and proposal 9 (split kernels).

On the H100 (2,000 GB/s HBM), `partitionKernel` takes **1,414 ms** (82% of
build) on ECBDL 15M and runs at only **~950 GB/s** (~48% of HBM bandwidth).
Four targeted fixes inside the kernel:

1. **Pin `goesLeft_` in L2 + streaming hints on `src`/`dst`:** Each level
   streams ~150 GB of `src` and `dst` through the 50 MB L2 cache, evicting
   `goesLeft_` (1.3-2 MB), which is reused 28-2,381 times per level. Set a
   CUDA L2 access policy window (`cudaAccessPropertyPersisting`) on `goesLeft_`
   and use `__ldcs` / `__stcs` streaming hints for `src` and `dst`.
2. **Specialize `partitionKernel` on `bool HasGap`:** CART currently runs FP64
   `isCut(previous, entry.value, 0.0)` on every entry (85B entries on ECBDL)
   instead of 1-cycle FP32 `previous < entry.value`.
3. **Two-class fast path for next-level histograms:** Replace
   `__match_any_sync` + per-32-entry shared `atomicAdd` (up to 256 shared
   atomics/block) with warp-local ballot counters flushed to shared memory once
   per warp for `classCount == 2` (covers HIGGS, SUSY, ECBDL, SOREL, chess).
4. **Pad `TileState` from 40 B to 64 B (`alignas(64)`):** Eliminates cache-line
   straddling and false sharing between adjacent tiles spinning on `volatile`
   lookback words.

**Gain:** directly attacks the 82%-of-build kernel on ECBDL, SOREL and HIGGS;
measure each sub-item and check `ptxas -v` so register count does not rise.
**Memory:** negligible (+24 B per tile for `TileState`).
**Risk:** medium (register pressure / occupancy must stay at 48 regs).

---

## 18. Cache-aware non-temporal store threshold on CPU

**By:** Gemini second pass

**Applies to:** `--optimized` (largest win) and `--parallel`
(`partitionAndSweep()`, `moveRows()` in `src/build/cpu_builder.cpp`).

Every out-of-place partition (`count >= 32,768`) unconditionally uses
non-temporal stores (`_mm_stream_si64`). Plain stores *everywhere* were tried
and dropped (`docs/PERFORMANCE.md`) because root-level columns (GBs) exceed L3
and suffer read-for-ownership traffic. However, on smaller nodes (e.g. a
32K-150K row HIGGS or SUSY node = 5-30 MB, well inside EPYC's 128 MB/socket L3
and Xeon's 60 MB/socket L3), non-temporal stores evict the children's columns
all the way to DRAM right before the next depth reads them right back.
`docs/PERFORMANCE.md` (October 2026) already flagged this as the leading
suspect for an uninvestigated **6-19% slowdown** on `--optimized` HIGGS and
SUSY when serial switched to out-of-place partitioning.

Gate non-temporal stores on working-set size (`count * features.size() *
sizeof(Entry) > kNtThreshold`, e.g. 16-32 MiB on 1 thread, scaled down by
concurrent active subtrees on `--parallel`): keep NT stores for huge nodes
that exceed L3, and use regular cacheable stores once a subtree fits in L3.
Also record `firstVal`/`lastVal` in registers during `partitionAndSweep`
instead of reading `target[0]` and `target[end - 1]` back from DRAM right
after `_mm_sfence()` (`src/build/cpu_builder.cpp:1117`).

**Gain:** recovers the 6-19% `--optimized` regression on HIGGS/SUSY and speeds
up mid-depth subtrees on deep trees.
**Memory:** unchanged.
**Risk:** low (two-line store dispatch; tune threshold on both `epyc` and
`dell`).

---

## 19. Feature-sharded multi-GPU (`--gpus N`, single-node 4× H100 / 4× A100)

**By:** Gemini second pass

**Applies to:** `--gpu-only` and `--hybrid` on multi-GPU servers (`hopper` has
4× H100 = 320 GiB VRAM; `ampere` has multiple A100 80 GiB), both CART and
C4.5. Keep `--gpus 1` as default for single-GPU comparisons.

As the paper notes, full ECBDL'14 (32M × 631) and full SOREL-20M (12.7M ×
2,381) do not fit on one 80 GiB GPU, and single-GPU training is bounded by one
PCIe link and one GPU's HBM bandwidth. Presorted tree growing shards cleanly
by **feature**:

* Assign each GPU `g` a disjoint slice of `F / G` features.
* **Upload + presort** run concurrently across all `G` GPUs on independent PCIe
  links (up to 4× aggregate upload bandwidth: ~200 GB/s on 4× H100).
* **Split search (steps 0-4)** runs independently per GPU with zero inter-GPU
  traffic; each GPU sends only its small `segmentBest` slice to the host, which
  runs `SplitRules::choose()` globally (**100% byte-identical tree**).
* **Partition (step 5):** Only the 1-bit-per-row `goesLeft` bitmap (`n / 8`
  bytes: 1.3 MB on HIGGS, 1.6 MB on full SOREL-20M, 4 MB on full ECBDL'14) is
  broadcast from the winning feature's GPU to the other GPUs (NVLink / PCIe
  P2P), then every GPU partitions its own `F / G` features at up to **4× HBM
  bandwidth (8 TB/s aggregate)**.

**Gain:** near-linear scaling (~3.3-3.8× on 4 GPUs for wide datasets like
ECBDL, SOREL, MNIST8M) and unlocks GPU training on **full ECBDL'14** and
**full SOREL-20M** without subsampling.
**Memory:** scales VRAM capacity linearly with `G` (up to 320 GiB on 4× H100).
**Risk:** high (multi-device stream/context management, P2P bitmap broadcast,
multi-GPU hand-off gathering for `--hybrid`).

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
