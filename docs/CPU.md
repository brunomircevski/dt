# Growing a tree on the CPU

Files: `src/build/cpu_builder.*` (the builder: split and partition),
`src/build/cpu_sweep.*` (the sweep that finds a column's best cut),
`src/build/presort.*` (the presort), `src/build/cpu_grower.cpp` (puts them
together), `src/build/node_store.*`,
`src/core/thread_pool.*`, `src/algo/split_math.h`, `src/algo/split_rules.cpp`.

## The expensive part

To find a node's split, every feature's rows must be in sorted order: then one
left-to-right sweep can try every threshold while updating the class counts of
the left side (`left[k]`) one row at a time. The previous version sorted every
feature again at every node — `O(F · n log n)` per node.

## Sort once: presorted columns

Each feature is sorted once at the start (`presortColumns`), stably by a key
of the float bits (or `int(v) − min` for an integer column whose range needs
fewer bits, `radixPlan`), so every way below gives the same columns.

* **Columns of 1M+ rows, with a pool** (`presortBig`): one read of each row
  chunk's raw values gives the range, "all integers" and the AND and OR of the
  keys, so the bits in which the keys differ (a loop written so that the
  compiler vectorizes it). A column whose keys differ in at
  most 12 bits is sorted by one counting pass. Otherwise the top 16 of those
  bits are counted per chunk (in two sets of counters for alternate rows, so
  equal values in a row do not wait for each other), consecutive prefixes are grouped into buckets of
  about 32K entries (float keys are skewed: a few exponents hold most rows, so
  equal digit widths would leave a few huge buckets), and the rows are
  scattered once, stably, into their buckets in the column's slot. Each bucket
  is then sorted where it lies, in cache, by LSD passes over the bits in which
  its own keys differ (insertion sort up to 32 entries). The chunks and the
  groups of buckets of all columns are tasks of one `parallelFor` each; with at
  least as many columns as threads a column is one task. Before, every big
  column took up to three LSD passes over the whole column, each a scatter to
  2,048-4,096 places out of the caches: the new presort is 1.3-1.5x as fast on
  48 threads (HIGGS 0.27 → 0.20 s, chess_100m 0.23 → 0.16 s, ECBDL'14
  2.8 → 2.2 s on dell).
* **Smaller columns, and one thread:** an LSD radix sort, 3 passes of 11 bits
  at most; a pass in which all keys share the digit is skipped. The
  histograms of all features are computed first, so that the features needing
  the most passes are sorted first, which balances the threads. One thread
  keeps it for big columns too: it does not saturate the memory, and the
  bucket sort was 3-8% slower there.

C4.5's thresholds then take each feature's distinct values from the sorted
columns (in parallel, per 1M-entry chunk). A run of equal values is crossed in
steps that double, then halve, so of a column with few distinct values only a
few entries are read. For feature `f` the builder keeps a column of entries

```
Entry { float value; uint32 packed = row << classBits | class }
```

in value order. Carrying the class inside the entry means the sweep never looks
anything up by row id.

A node owns the **same index range `[begin, end)` in every column**. When the
node splits at "feature w, first L entries go left":

1. mark the rows of the first `L` entries of column `w` (a bit per row id in
   the splitting thread's bitmap; one thread in place: a byte array
   `goesLeft[row]`);
2. *stable*-partition every other column's range by those marks: left rows to
   the front, right rows to the back, each keeping its order.

Both children again own one range in every column, still sorted. Nothing is
ever sorted twice, and each level of the tree costs `O(F · n)` (the SLIQ /
SPRINT idea). Small nodes are partitioned in place with a small per-thread
scratch buffer for one side's rows; if such a node still has 2^18+ entries
(rows × features: its columns together do not fit in the L2 cache, one does),
its children are swept column by column right after each column's partition.
Big nodes are partitioned out of place
instead, with `--optimized` as with `--parallel` (see Parallelism). The children's class counts come from the
sweep of column `w` (it returns the counts left of its best cut); when both
children are leaves anyway (pure, too small, at the depth limit — common at the
bottom of the tree), steps 1–2 are skipped, and when one of them is, only the
other child's rows are moved (in place, no buffer).

## The sweep (`scanFeatureK`, `scanTwoClasses`)

The result is defined by the simple loop

```
for cut in [minChild, n - minChild]:          # cut = rows going left
    left[class(entry[cut-1])] += 1
    if value[cut-1] and value[cut] are (nearly) equal: continue
    tries += 1                                # C4.5's MDL cost needs it
    if boundary-point shortcut applies: continue
    gain = cutGain(total, left, ...)          # shared with the GPU
    keep it if gain > best + 1e-12            # ties: earliest cut
```

and the sweep is that loop: every cut that the boundary-point shortcut
leaves gets `cutGain`, in double precision, as on the GPU. Until November
2026 the CPU first computed a cheap running estimate of every cut (no loop
over the classes, no division) and buffered only the cuts whose estimate
could beat the best for `cutGain`. Scoring every cut exactly costs little
(HIGGS up to 6% slower, MNIST8M up to 4% faster, see
[PERFORMANCE.md](PERFORMANCE.md#november-2026-one-exact-sweep-on-every-gpu-and-cpu)),
so the simpler sweep was kept.

Three more shortcuts never change the result:

* **Bounded blocks (two classes).** The cuts of a node of 64+ rows are taken
  in blocks of 16. Within a block the left class counts stay in a box
  `[l0lo, l0hi] × [l1lo, l1hi]`; both impurities are concave in a child's
  class counts, so the gain is convex in them and its maximum over the box is
  at one of the four corners. A block whose corners (with a rounding slack)
  cannot beat the best cut so far is skipped: its rows are only counted.
  The corners use a cheap estimate (tabled `1/n` and `c·log2 c`) within a
  proven rounding slack of `cutGain`. The GPU's `tileBoundKernel` is the same
  bound over a tile.
  Before that, a block whose first and last values are too close for a cut
  is skipped without the bound: the values are sorted, so none of its
  neighbours are far enough apart either (most blocks of C4.5's sweeps on
  HIGGS, where neighbours within its `1e-5` gap are common).
* **Runs of equal values** (most rows of discrete features, e.g. covertype)
  only update the class counts, with four interleaved sets of counters, so
  rows of the same class in a row do not wait for each other. A long run is
  crossed in steps that double while the entry a step ahead is still too
  close to the current one for a threshold (sorted values: then so is every
  pair between them), so most of its rows are counted without comparisons.
* **Skipping cuts that cannot win.** One more row moving left raises the
  Gini gain by less than `3/n` and the entropy gain by at most
  `(log2 n + log2 e)/n`. So after a cut whose gain is far below the best,
  the next `(best - gain)·n / bound` cuts are skipped: their rows are only
  counted (and, for C4.5, their thresholds). Only skips of at least 8 cuts are
  taken; shorter ones cost more than they save. After a skipped block the
  same bound skips further cuts without any table lookup (if it covers at
  least 32).

The boundary-point shortcut (Fayyad & Irani): if entries `cut-1` and `cut`
have the same class and each is the only entry with its value, and the cuts
on both sides are allowed, then this cut can never be the strict best, so it
is not a candidate. On continuous features this is a coin flip per cut, so it
is decided without a branch.

The sweep also returns the class counts left of its best cut, which gives the
children's class counts without another pass over the winning column.

## Constant features are dropped

A feature whose values are all equal in a node (for C4.5: within `1e-5`) has
no cut there, nor in any node below. The range is sorted, so comparing its
first and last entry tells in O(1). Such a feature is dropped from the node's
feature list (`Subtree::features`): it is neither scanned nor partitioned again
in the whole subtree. This matters a lot for one-hot / binary features: on
covertype (44 of 54 features binary) about half of all scanned entries used to
belong to such columns.

## Parallelism

One thread pool (`ThreadPool`), two kinds of work:

* **Big nodes** (≥ `featureParallelRows` = 32768 rows): `parallelFor` over
  features for the sweep, and the partition runs one column per thread. Each `parallelFor` wakes the
  other threads, and below this size that costs more than they save: with
  4096 (the old default) a 48-core server spent a third of the CPU time of a
  HIGGS build in the kernel (futex wake-ups), and 16K-64K rows were best on
  HIGGS and airline.
  Smaller machines and smaller datasets can prefer a lower value: C4.5's
  lopsided splits leave chains of mid-size nodes on the critical path (SUSY
  500k on 28 desktop threads: 140 → 110 ms with 4096 against 65536).
* **Big nodes out of place** (≥ 32768 rows; `--optimized` too, on its one
  thread, so both backends run the same algorithm): the columns live in
  *slots*, one per feature and a few spare ones (`Columns`), and such a node
  moves every column but the winner's (already in order) into a slot that
  holds none of its columns: the free ones first, then those the moved
  columns leave (a column waits until the one it replaces is done). The node's
  range is its own in every slot, so nodes never conflict; each subtree knows
  its columns' slots (`Subtree::slots`, shared by its descendants until the
  next move). Every entry moves once, written with non-temporal stores; the rows going
  left are marked in a bitmap (a bit per row, 1.3 MB on HIGGS) that stays in
  the caches while the columns stream through. Each thread has its own
  bitmap for the nodes it splits (a shared one had the rows of every node
  being split in each cache line: on 48 threads a mark cost 12-17x its
  one-thread time), and a node of at least 1/8 of all rows is marked from
  the winner's raw column (`value <= leftValue` for every row, sequential
  reads, on all threads). The row's side picks the
  target index with a mask, not a branch (an even split would mispredict
  every other row), and an entry moves as one 64-bit word. Children of
  4096+ rows are swept *during* the partition (`TwoClassSweep`, or
  `KClassSweep` for more classes with `--parallel`, both resumable in
  pieces): each column passes
  through a small staging buffer per child (in L1) where the child's sweep
  reads it, so a big node's columns are read once per level instead of
  twice. The entries go to the buffers in runs that cannot fill one, so the
  loop keeps the buffers' sizes in registers, and full buffers are flushed
  (written to the target, then swept) between runs. These nodes
  are bound by memory bandwidth, so this is where most of the parallel time
  goes. Their Gini sweeps (65536+ rows) divide instead of looking up `1/n` in
  the count tables, which are as large as the training set and cost more
  bandwidth than the entries when many threads read them.
* **Nodes of 2^20+ rows with fewer free slots than threads** (`--parallel`)
  are partitioned in blocks of 16K
  entries by all threads instead of a column per thread, so that the few
  slots do not idle the threads: a block counts its left rows, takes the count
  before it from the block before it (a chain) and writes. Their children are
  not swept on the way.
* **Two-class nodes of 2^20+ rows with fewer features than threads** whose
  sweeps were not fused (the root, children of nodes partitioned in blocks)
  are swept in chunks of 32K cuts by all threads instead of a feature per
  thread (`sweepInChunks()`; chess has 2 features, SUSY 18). Each chunk
  sweeps its cuts on its own, from a lower bound of the best gain at its
  start, and records the cuts it picks; then each column's chunks are joined
  in order, sweeping a chunk again only where its first pick above the best
  so far is within `kTieEps` of it, so ties go exactly where the sequential
  sweep puts them.
* **Subtrees**: after a split of a node with ≥ `nodeTaskRows` = 4096 rows, the
  left child becomes a pool task, and the current thread continues with the
  right child (an explicit stack, no recursion). Nobody waits for a task; the
  grower calls `waitIdle()` once at the end.

`parallelFor` lets the calling thread work too and only ever waits for items
that are already running on another thread, so it can be nested inside pool
tasks without deadlocks.

**Sockets.** On a machine with two or more sockets, `--parallel` pins its
threads by socket (in proportion to each socket's CPUs) and the slots go
round the sockets in proportion to their threads (`ThreadPool::slotDomain`:
with as many threads on each, slot s belongs to socket `s % sockets`; with
24 + 4 threads, 6 of every 7 slots to the first). The presort writes each column on the socket of
its slot. A big node's out-of-place partition moves a column into a free slot
of the same socket, and that socket's threads move it, unless only another
socket has a slot that is free now. The wide sweeps run on the socket of
their column (`ThreadPool::parallelForDomains`; threads take other sockets'
items when theirs are done). So the big nodes read and write their columns in
local memory. Small subtrees run on any thread. Trees 2–36% faster on epyc
and dell, the same trees and RAM
([experiment](experiments/2026-12-p14-numa-pool.md)). `DT_NUMA=0` turns it
off, `DT_NUMA=node` uses a domain per NUMA node.

## Memory

The columns take `8 · (F + spare) · n` bytes: a slot per feature and `spare`
more (see big nodes above). `--optimized` has one spare slot. `--parallel` has
`min(F − 1, threads)`: a big node then moves all
its columns at once, a column per thread, with the children's sweeps fused
in. Fewer spare slots save `8 · n` bytes each but make big nodes wait: on
epyc1 and dell1 (48 threads), 8 spare slots cut HIGGS from 5.7 to 4.1 GiB and
airline from 29.0 to 25.6 GiB, with HIGGS CART 33-35% slower (C4.5 5-8%,
airline 0-7%); 2 spare slots halve the speed. The presort sorts into the
slots too, a free slot as each sort's second buffer (columns of 1M+ rows on a
pool: each feature in its own slot, and a buffer per thread as big as the
largest bucket it sorts). Partitioning in place
(nodes below 2^15 rows, and the CUDA backend's hand-offs) needs a buffer for
the rows of one child: a per-thread buffer as big as the largest such node.
Until 2026-10-17 both backends kept a full second copy of
the columns (`8 · 2F · n`): serial HIGGS now peaks at 3.6 GiB instead of 5.7. Before that, `--optimized` partitioned every node in place, through a byte
per row (`goesLeft`). On airline's 115M rows the serial build then used 1.7× the CPU
time of a 2-thread parallel build on epyc1 (171 s against 103 s), probably
because the 115 MB byte array misses the caches where the parallel build's
14 MB bitmap does not. Making serial use the copy sped serial airline up 1.3–1.9×; on epyc1 it
slowed HIGGS and SUSY by 6–19% ([PERFORMANCE.md](PERFORMANCE.md)).
The sweep's
table of `c·log2 c` (C4.5) or `1/c` (CART) takes another `8 · n` bytes for
training sets of 65536 rows or more (smaller counts use shared tables), and
each thread that splits a big node a bitmap of `n / 8` bytes.

Nodes are created in a `NodeStore` (fixed-size chunks, an atomic counter, safe
for concurrent use). At the end the tree is copied into a `Tree`: flat arrays
of nodes and class counts in preorder, so the result does not depend on which
thread created which node, and serial and parallel builds give byte-identical
trees. The copy runs in parallel: the tree is cut into subtrees of at most
1/(8 · threads) of the rows, whose sizes are counted and whose nodes are copied
by one task each, into the place preorder gives them.

Every block of 2 MiB or more is allocated on transparent huge pages
(`src/core/memory.cpp` replaces `operator new`: 2 MiB aligned and
`madvise(MADV_HUGEPAGE)`, which most distributions require). The big arrays
are first written by many threads at once and later read at random rows; with
4 KiB pages that is a page fault per 4 KiB and a TLB miss on most reads. On
the cluster this saved 0.2 s of a HIGGS run on the 48-core EPYC (1.5-2.1 s)
and 0.3-0.5 s on the H100 node (CUDA, 1.4-2.4 s).

## Post-processing

`src/algo/c45_pruning.cpp`: C4.5 pruning needs every training row's leaf.
The growers record it while they build (a node's rows are known when it
becomes a leaf), and the ids follow the tree through its renumbering to
preorder and the collapse of useless splits, so no row is routed through the
whole tree. The rows are grouped by leaf in preorder (a parallel LSD radix
sort by leaf, in passes of at most 11 bits, 12 from 4M rows on, balanced so
the passes have equal digits) — every subtree then owns one contiguous slice
of rows — and only rows of raised subtrees are routed again.
With fewer than 32
features the rows are kept in that order in a
row-major copy (one row's values share a cache line), written straight from
the columns into leaf order and kept in the grower's memory that is free by
then, so a subtree's rows are one contiguous block. Wider rows are not
copied: the pruning keeps the training row of every position and reads the
columns through it (a walk touches one cache line per node either way), and
reordering moves 6 bytes per row (row and label) instead of the whole row. On ECBDL (631
features) that took the pruning from 33 s to 3.4 s; on HIGGS (28) the
row-major copy is still twice as fast. After a raise, only the smaller
branch's rows are routed through the raised subtree: the larger one's are
already grouped by its leaves, and the two are merged leaf by leaf in the
order a stable sort of all of them gives (ECBDL: 2.9M rows routed instead of
277M, prune 3.4 → 1.9 s). Routing walks 16 rows
side by side over compact 16-byte nodes (float thresholds rounded down, exact
for float data), without branches on the data. Pruning is idempotent on a
subtree whose rows did not change, so after a subtree is raised only the nodes
that gained rows are pruned again. The recursion runs on the pool without
blocking: a node's left branch becomes a task, the right one runs inline, and
whichever finishes last settles the node (prunes, raises or keeps it), so no
thread waits on a join. C4.5's training-value thresholds are found
by binary-searching each threshold among its feature's distinct training
values (a by-product of the presort). CART cost-complexity pruning only needs the
per-node class counts of the tree.

The passes over the whole tree run in parallel too, which matters for trees
of millions of nodes (airline's C4.5 tree has 19.6M before pruning):
`Tree::bottomUp` visits disjoint subtrees (contiguous id ranges in preorder)
on different threads and the few nodes above them last, which serves C4.5's
collapse of useless splits and the class counts of the first arrangement;
`Tree::compact` copies subtrees in parallel. Subtree raising asks how many
errors a branch would make with its sibling's rows; for big siblings those
rows are counted per leaf by all threads (each with a small cache of the
leaves it touched, flushed to the shared counters on eviction and at the end,
so they are rarely updated once per row), and the leaves' changes are summed in the order the serial loop
sums them, so the result is the same to the bit. `--profile` records where
the pruning time goes.
