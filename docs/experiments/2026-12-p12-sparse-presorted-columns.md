# Proposal 12: sparse (default-value-omitted) presorted columns (December 2026)

Branch `t3/sparse-presorted-columns`. Scope of this round: the CPU backends
(`--parallel`, `--optimized`), depth 10 and unlimited. **GPU and `--hybrid`
are out of scope and unchanged** (their hand-offs build dense columns, so
the CPU builder takes its old path there).

## Result in one paragraph

On MNIST8M and SOREL the CPU training gets **27-42% faster at depth 10 and
26-60% faster at unlimited depth**, on epyc1 and dell2 at 48 threads and on
one thread (`--optimized`), with byte-identical trees in every case tried
(44 tree comparisons plus every timing run) and the same peak RSS (+0.1 GiB).
Datasets without dominant values (ECBDL'14, HIGGS, SUSY, chess) take the old
path and are unchanged. The price is code: about 730 lines in
`src/build/` (420 of them in `cpu_builder.cpp`, with comments).

## Premise: how sparse are the datasets?

Per feature, the share of its most frequent value v0 (exact, from the
sorted columns; `shares-*.csv`). "Omitted" = the share of all entries of
non-constant features that sparse columns leave out.

| dataset | features | v0 share >= 0.6 | omitted entries | note |
|---|---|---|---|---|
| MNIST8M | 784 (783 non-constant) | 545 | 62.8% | v0 = 0 in every pixel (the smallest value) |
| SOREL 4M | 2381 (2338) | 1704 | 67.6% | median share 92%; 371 features at >= 98.5% |
| covertype | 54 | 42 | 75.7% | one-hot features |
| ECBDL'14 15M | 631 | 0 | 0% | 14 features at 50-60%: 1.1% |
| HIGGS | 28 | 1 | 2.3% | |
| SUSY | 18 | 0 | 0% | |

(Shares at other thresholds: MNIST8M 65.8% omitted at >= 0.5, 52.9% at >= 0.8;
SOREL 4M 68.5% / 62.6%.) A run that holds more than half of a sorted column
covers its middle entry, so the presort finds v0 with two binary searches
around the middle entry, without a scan.

## Design (what was implemented)

* **Columns.** A feature whose v0 holds >= 60% of the rows (`kSparseShare`)
  keeps only its other entries, compacted after the presort (C4.5's distinct
  values are taken before). Only if the sparse features leave out >= 10% of
  all entries (`kSparseOmitted`); else everything stays dense (HIGGS: one
  sparse feature made the build 3-5% slower on epyc, see below).
* **Capacity layout.** A node still owns the same range `[begin, begin +
  count)` in every slot; a sparse column uses its first `nnz` places:
  `[0, below) < v0 < [below, nnz)`. So slots, slot rotation and the
  children's ranges are unchanged, and the partition knows where each child's
  entries go (the left child's at `begin`, the right one's at `begin + L`).
  Per node and sparse feature only `nnz` and `below` are kept
  (`SparseState`, shared by the node's children only as copies).
* **Sweep.** `sweepSparse()` (`cpu_sweep.h`) runs the existing
  `TwoClassSweep` / `KClassSweep` over the logical column: the entries below
  v0, then v0's rows as one run, then the entries above. The order of equal
  values changes no result, so the run is taken as its class-0 rows, then
  class-1, ... Two small hooks in the sweeps: `advanceUntil()` (take only the
  cuts below a position) and `jump()` (move over the run's cuts, adding their
  class counts). Around the run's two ends the sweep reads a stitched window
  of five entries, so the C4.5 gap rule (1e-5 around v0), threshold counting
  and the boundary-point shortcut (a run of one row is a singleton) see
  exactly the entries the dense sweep sees. v0's class counts are the node's
  minus the entries'.
* **Partition (big nodes, out of place).** A sparse column moves only its
  entries and counts each child's entries, those below v0 and their classes
  on the way (`moveSparse()`). The children's sparse columns are swept after
  the partition (the run's class counts need all entries counted first), so
  their reads are not fused into the partition; dense columns stay fused. A
  sparse winner stays in place; its right entries move to `begin + L`.
* **Row list.** A node's rows (packed row and class, 4 bytes) are partitioned
  along. They give a sparse winner's v0 rows to mark (nodes below 1/8 of the
  rows; larger ones mark from the raw values as before) and a sparse leaf's
  rows for C4.5 pruning (`leafOfRow`).
* **Small nodes.** Below 32768 rows (where main partitions in place) a node
  puts v0's rows back (`densify()`: a bit per row of its entries, then the
  row list's other rows fill the run) and everything below runs main's code.
  Not used for sweepInChunks / partitionInBlocks nodes (few features), nor
  for the CUDA backend's hand-offs.
* **Memory.** Same columns; plus the row lists, `8 · n` bytes (65 MB on
  MNIST8M) and `nnz`/`below` per big node. **No memory saving**: the capacity
  layout keeps every slot `n` entries long. A compact layout (slots sized to
  the entries) would need a counting pass per column before each partition
  (the children's entry counts are not known in advance) and per-(node,
  feature) offsets; not tried.

## Gate (before the implementation)

`docs/experiments/data/p12/sparse_gate.cpp`: a level-by-level build of the
big nodes (>= 32768 rows, depth 10), node by node with every column on 48
threads, once with main's code path (copied `partitionAndSweep()`, fused
sweeps) and once sparse; the same splits; every (node, feature) cut of the
sparse mode compared with the dense one. Sum of the levels' times (median of
3 rounds, alternating order; the presort and the compaction not included):

| node | case | dense s | sparse s | delta |
|---|---|---|---|---|
| epyc1 | MNIST8M CART | 2.388 | 1.556 | -35% |
| epyc1 | MNIST8M C4.5 | 2.380 | 1.521 | -36% |
| epyc1 | SOREL 4M CART | 3.377 | 1.454 | -57% |
| epyc1 | SOREL 4M C4.5 | 3.060 | 1.265 | -59% |
| dell4 | MNIST8M CART | 6.423 | 3.185 | -50% |
| dell4 | MNIST8M C4.5 | 5.961 | 2.938 | -51% |
| dell4 | SOREL 4M CART | 9.463 | 3.604 | -62% |
| dell4 | SOREL 4M C4.5 | 10.214 | 3.441 | -66% |

0 decision and 0 cut mismatches (gain bits, position, values) on all eight,
and on covertype, HIGGS (share >= 0.3 forced), MNIST 1M and SOREL 300k at
unlimited depth (`gate-*.log`). Clearly faster: the full implementation
followed.

## Tree identity

`--dump` SHA-256 of ref (main 8060d41b, `jobs/proposals/ref/tree_cpu`) and
new, all equal:

* `identity-dell3.csv` (job 731, 9dce14d7's parent be8d8227): covertype
  (parallel and optimized; CART and C4.5; d10, unlimited, C4.5 pruned 0.25,
  CART pruned 1e-5), HIGGS (parallel, CART/C4.5, d10/unl), MNIST 1M and SOREL
  300k (optimized, CART/C4.5, d10/unl), MNIST8M and SOREL 4M (parallel,
  CART/C4.5, d10/unl, C4.5 d10 pruned 0.25): **33/33 same**.
* Every timing run below (epyc1, dell2: 11 cases each; dell3: serial MNIST8M
  and SOREL 4M, full SOREL 12.7M d10 CART/C4.5; epyc: the controls): same.
* `tests/check.sh` with `tree_cpu`: all backends match the golden trees (the
  golden sets are below 32768 rows, so they exercise only the unchanged path).
* GPU / hybrid: not run (code not touched: `GpuGrower` builds no sparse
  columns; the shared `cpu_sweep.h` only gained methods).

## Timing (48 threads, interleaved A/B, `bench/tools/cluster/ab.sh`)

Median train time (presort + build), min-max, 3 rounds x `--repeat 2`
unless noted; peak RSS from `peak after training`.

**epyc1** (job 732, `times-epyc1.csv`):

| case | ref ms | new ms | delta | RSS ref / new GiB |
|---|---|---|---|---|
| MNIST8M CART d10 | 3232 (3144-3352) | 2345 (2234-2381) | **-27.4%** | 74.0 / 74.1 |
| MNIST8M C4.5 d10 | 3362 (3289-3399) | 2411 (2335-2469) | **-28.3%** | 74.0 / 74.1 |
| SOREL 4M CART d10 | 5058 (5001-5188) | 2966 (2857-3011) | **-41.3%** | 108.4 / 108.5 |
| SOREL 4M C4.5 d10 | 5027 (4964-5438) | 3076 (3005-3212) | **-38.8%** | 112.2 / 112.2 |
| MNIST8M CART unl | 14671 (14209-14856) | 10912 (10768-11180) | -25.6% | 74.1 / 74.1 |
| MNIST8M C4.5 unl | 17330 (17114-17618) | 12446 (12280-12795) | -28.2% | 74.1 / 74.1 |
| SOREL 4M CART unl | 47490 (47150-47788) | 24814 (24767-24982) | -47.7% | 108.4 / 108.4 |
| SOREL 4M C4.5 unl | 109052 (108820-110419) | 44039 (43912-44361) | -59.6% | 112.3 / 112.3 |
| covertype C4.5 unl | 80 (67-91) | 76 (70-89) | -5.2% (noise) | 0.5 / 0.5 |
| HIGGS CART d10 | 344 (323-384) | 356 (344-397) | +3.5% (be8d8227; see controls) | 5.6 / 5.7 |
| ECBDL'14 15M CART d10 | 4524 (4427-4669) | 4573 (4461-4720) | +1.1% (no sparse feature) | 111.4 / 111.4 |

**dell2** (job 733, `times-dell2.csv`):

| case | ref ms | new ms | delta | RSS ref / new GiB |
|---|---|---|---|---|
| MNIST8M CART d10 | 7619 (7481-7922) | 5054 (4952-5281) | **-33.7%** | 74.0 / 74.1 |
| MNIST8M C4.5 d10 | 8591 (8344-9924) | 6029 (5821-6175) | **-29.8%** | 74.0 / 74.1 |
| SOREL 4M CART d10 | 11801 (11344-11926) | 6864 (6789-7113) | **-41.8%** | 108.4 / 108.5 |
| SOREL 4M C4.5 d10 | 13548 (12801-13878) | 8148 (8060-8498) | **-39.9%** | 112.3 / 112.3 |
| MNIST8M CART unl | 31912 (31608-32670) | 22683 (22226-22777) | -28.9% | 74.1 / 74.1 |
| MNIST8M C4.5 unl | 38610 (38438-39204) | 25948 (25632-26376) | -32.8% | 74.1 / 74.1 |
| SOREL 4M CART unl | 117508 (116951-119008) | 61256 (60783-61535) | -47.9% | 108.4 / 108.5 |
| SOREL 4M C4.5 unl | 273573 (271955-279815) | 115138 (114292-115697) | -57.9% | 112.3 / 112.3 |
| covertype C4.5 unl | 104 (87-138) | 98 (87-109) | -5.9% (noise) | 0.5 / 0.5 |
| HIGGS CART d10 | 660 (638-794) | 658 (629-740) | -0.4% | 5.6 / 5.7 |
| ECBDL'14 15M CART d10 | 11184 (11045-11477) | 11366 (10958-11416) | +1.6% (no sparse feature) | 111.4 / 111.4 |

**dell3, one thread and full SOREL** (job 734, 2 rounds x 1,
`times-dell3-serial-sorelfull.csv`):

| case | ref ms | new ms | delta | RSS ref / new GiB |
|---|---|---|---|---|
| MNIST8M `--optimized` CART d10 | 209778 | 135514 | **-35.4%** | 71.1 / 71.2 |
| MNIST8M `--optimized` C4.5 d10 | 212338 | 132834 | **-37.4%** | 71.1 / 71.2 |
| SOREL 4M `--optimized` CART d10 | 295104 | 185010 | **-37.3%** | 106.6 / 106.6 |
| SOREL 4M `--optimized` C4.5 d10 | 294932 | 179831 | **-39.0%** | 110.5 / 110.5 |
| full SOREL (12.7M) parallel CART d10 | 36800 | 20702 | **-43.7%** | 345.5 / 345.5 |
| full SOREL (12.7M) parallel C4.5 d10 | 43359 | 26562 | **-38.7%** | 354.7 / 355.1 |

(Spread of each pair under 1.5%.)

**Controls with the final rule (9dce14d7, epyc, job 736):** `times-epyc1-controls.csv`; HIGGS now has no sparse columns (2% < 10%):

| case | ref ms | new ms | delta | RSS ref / new GiB |
|---|---|---|---|---|
| HIGGS CART d10 | 350 (326-433) | 354 (319-403) | +1.2% | 5.6 / 5.6 |
| HIGGS C4.5 d10 | 373 (341-411) | 380 (352-416) | +1.8% | 5.7 / 5.7 |
| HIGGS CART unl | 836 (821-867) | 829 (809-879) | -0.8% | 5.9 / 5.9 |
| HIGGS C4.5 unl | 920 (895-945) | 920 (901-941) | 0.0% | 5.9 / 5.9 |
| SUSY CART d10 | 152 (142-162) | 154 (141-168) | +1.5% | 1.6 / 1.6 |
| SUSY C4.5 unl | 283 (270-314) | 282 (273-313) | -0.3% | 1.7 / 1.7 |
| ECBDL'14 15M C4.5 d10 | 4762 (4667-5030) | 4771 (4684-5060) | +0.2% | 111.4 / 111.4 |
| chess 100M CART d10 | 238 (139-292) | 237 (214-266) | -0.4% | 4.1 / 4.1 |
| covertype C4.5 unl | 83 (77-98) | 75 (66-83) | -9.9% | 0.5 / 0.5 |
| MNIST8M CART d10 | 3394 (3116-3490) | 2224 (2211-2381) | **-34.5%** | 74.0 / 74.1 |

All within noise except the sparse sets; every tree the same; `tests/check.sh`
passes with this build.

## Where it helps and why

The big nodes are bound by memory bandwidth (main's partition moves every
entry of every column once per level). Sparse columns move 33-37% of the
entries of MNIST8M and SOREL; the children's sparse sweeps then read them
again (not fused), and the row list adds half a column, still far fewer bytes.
The sweeps also take fewer entries, and near-constant features (SOREL: 371
at >= 98.5% v0, MNIST8M: 197) cost almost nothing until they are dropped.
Unlimited depth gains more than depth 10 on SOREL (-48..-60%) because its
deep C4.5 trees keep many nodes above 32768 rows. One thread gains as much as
48 (-35..-39%).

## Interactions with other proposals

* **Proposal 3 (exact histograms for low-cardinality features)** targets the
  same dataset first (MNIST8M) by another route (1-byte codes, a histogram
  per node). Both replace main's presorted columns for MNIST8M's pixels; only
  one of them can own a feature. P12 also covers SOREL (continuous, many
  distinct values, where histograms do not apply) and keeps every cut exact
  with the existing sweeps. If both are merged, the simple rule would be:
  histogram features first (few distinct values), sparse columns for the rest.
* **Proposal 1 (4-byte entries)** is orthogonal in principle (a sparse column
  could hold 4-byte entries), but both change the partition and the sweeps'
  inputs; merging both means the sparse driver and `moveSparse()` get a
  4-byte variant too. Done together they would compound (fewer and smaller
  entries) at a high code cost.
* **Proposal 6 (C4.5 thresholds from raw columns)** touches `distinctValues()`,
  which this branch runs before the compaction (unchanged).

## A pre-existing quirk found on the way (main, not caused by this change)

C4.5's two-class sweep, when it runs in pieces (fused into the partition,
`TwoClassSweep::advance` with `available < count`), can count thresholds past
the last allowed cut (`lastCut = count - minChild`) into `tries`: after a
skipped bounded block the further skip is limited by `available - 1`, which
can exceed `lastCut + 1` in the last piece. The gate's check found fused
sweeps with 1-19 more `tries` than a whole sweep of the same column (HIGGS
2M: 4 columns; SOREL 300k: 358 (child, feature) sweeps; SOREL 4M d10: 312
cuts). `tries` is C4.5's MDL cost (`log2(tries) / n`), so in rare cases a
decision could differ from the unfused sweep and from the GPU (whose
`tileHistogramKernel` counts exactly the cuts in `[minChild, count -
minChild]`). No benchmark tree was seen to change (all decisions in the gate
matched). Fix (one line, changes no tree on our sets as far as checked, but
needs its own identity run): in `TwoClassSweep::advance`, limit the further
skip by `std::min(available < count ? available - 1 : lastCut + 1, lastCut + 1)`.
This branch leaves it as it is: its sparse columns are swept unfused (exact
`tries`), and the identity runs above show the same trees as main.

## Verdict

**Merge (CPU part)**, if the user accepts about 730 lines in `src/build/`
for 27-42% at depth 10 on the two largest sparse datasets (-35..-39% on one
thread, -39..-44% on full SOREL) and no change elsewhere. No memory saving
(+0.1 GiB). The GPU version (sparse uploads, `Segment` ranges per feature)
would be a separate, larger project.
