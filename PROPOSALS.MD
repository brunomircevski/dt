# Proposals: faster and leaner C4.5 and CART (December 2026)

Ideas for the optimized C++ implementations (`--optimized`, `--parallel`,
`--gpu-only`, `--hybrid`), from a review of `src/`, the paper, the saved
profiles, `docs/PERFORMANCE.md`, `docs/CPU.md` and the git history (including
the archived `SUGGESTIONS.MD`, `git show 4a03c76f:SUGGESTIONS.MD`). Nothing
here is implemented yet. Each one is a separate experiment for a separate
agent.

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

**2 → 4 → 5 → 1 → 3.** The first three are small and contained; 1 and 3
promise the largest wins in both speed and memory but are big redesigns.

---

## 1. Compact presorted entries (4 bytes instead of 8)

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

Also worth checking here: the open issue "C4.5 on big chess runs at two
speeds" (`docs/PERFORMANCE.md`). The saved profiles put the extra time before
the first sweep, where the count table is filled. A suspect, not a proven
cause.

**Memory:** up to ~16 GB on chess 2B.
**Risk:** low to medium.

---

## 5. Reuse the upload staging buffers for hybrid hand-offs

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

**Memory:** 128 MiB less page-locked RAM, more for shallow trees.
**Risk:** low to medium: keep the synchronisation (`done` events), the
buffers' NUMA placement (GPU's node) and the large transfer sizes.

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
