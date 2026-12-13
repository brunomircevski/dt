# Proposal 11: C4.5 pruning, a leaf as largest branch needs no routing (December 2026)

**Verdict: correct and tree-identical, but no measurable gain. Do not merge (or
merge only as a harmless simplification); it does not make training faster.**

## Change

`C45Pruner::settle()` (`src/algo/c45_pruning.cpp`) estimates the errors of the
largest branch with the other branch's rows added (`errorsWithExtraRows()`), to
decide on subtree raising. That routes every row of the other branch through the
largest branch. When the largest branch is a leaf, the new
`largestWithAllRowsErrors()` skips the routing and computes

    errors_[leaf] + (leafErrors(counts(id), label(leaf)) - (count(leaf) > 0 ? errors_[leaf] : 0))

This is the same expression in the same order as the serial loop of
`errorsWithExtraRows()`. The parallel version (`errorsWithExtraRowsInParallel`)
gives the same result here, because only one leaf is reached. Commit `cabc1d67`.

### Why the double is the same

* **Every row lands in the leaf.** A leaf's `Hop` leads back to itself
  (`hopOf()`), so `routeRange()` sends every row started at the leaf to that
  leaf. `errorsWithExtraRows()` then has one reached leaf, whose counts are its
  own counts plus the class counts of the other branch's rows.
* **Those counts are `counts(id)`.** `arrange()` sets every leaf's counts from
  the labels of its rows. Every decision node gets the sum of its children,
  bottom-up (`setCounts`, `sumChildCounts`). Pruning never moves a row out of a
  subtree. `makeLeaf()` leaves the counts as they are. Subtree raising
  (`arrangeRaised()`) recounts the raised subtree from the rows it now holds and
  sums its decision nodes again, so a node's counts stay the label counts of its
  rows. So at `settle(id)`, `counts(id)[k] = counts(leaf)[k] + counts(other)[k]`,
  and the other branch's counts are the label counts of the rows at
  `[begin, begin + count)`. All of these are exact `uint32` sums.
* **The label does not matter, but it is kept.** `leafErrors()` takes
  `cases - counts[majorityClass(counts, label)]`. `majorityClass` returns a
  class with the maximum count (ties go to `label`), so the error count is
  `cases - max` whatever the label. The leaf's label is passed anyway, as in
  the routed call.
* **min-leaf** does not matter here. The pruner recounts every node from the
  rows it holds (`arrange()`), not from the grower's counts. A branch the
  grower left empty has count 0 and is skipped, as before (`count == 0` still
  returns `errors_[largest]`).
* **Same floating-point arithmetic.** The build uses `-std=c++20` (GCC
  contracts nothing into FMA in ISO mode) and has no `-march`, so it has no FMA
  instructions and no `-ffast-math`. The same function on the same counts gives
  the same bits.
* **One exception, handled.** If a *leaf* is ever raised, `arrangeRaised()`
  adds `counts(id)`, the node's old total, to the other branch's rows. That
  counts those rows twice in that node, which is a latent quirk of the existing
  code. It can only happen within rounding of the `+ 0.1` test: a leaf as
  largest branch has the node's own leaf estimate, so `settle()` makes a leaf or
  keeps the subtree. If it happens, the counts invariant no longer holds for
  that node's ancestors, so `settle()` clears `countsExact_` and every later
  call routes again, exactly as before. This never happened in any run below
  (0 leaf raises).

### Checked, not only argued

An instrumented build (`~/jobs/proposals/p11/check-src`, not on the branch)
computed both values on every shortcut, compared them bit for bit and counted
them. Every `--parallel` and `--optimized` pruned case below had **0
mismatches and 0 leaf raises**.

| dataset | depth | settles | leaf shortcuts | rows routed by ref | rows the shortcut skips |
|---|---|---|---|---|---|
| covertype | unlimited | 17,458 | 8,034 | 1,783,003 | 124,410 (7%) |
| SUSY | unlimited | 14,724 | 7,694 | 18,200,685 | 4,801,245 (26%) |
| HIGGS | unlimited | 708,411 | 290,563 | 57,152,001 | 4,297,659 (8%) |
| HIGGS | 10 | 509 | 290 | 13,142,557 | 1,207,030 (9%) |
| chess 100M | any | 8 | 3 | 133,331,865 | 33,319,170 (25%) |
| MNIST8M | unlimited | 132,718 | 52,181 | 38,182,875 | 2,420,148 (6%) |
| ECBDL'14 15M | unlimited | 277,640 | 131,275 | 91,847,056 | 11,315,032 (12%) |
| ECBDL'14 15M | 10 | 432 | 277 | 17,503,952 | 11,643,948 (67%) |
| SOREL 4M | unlimited | 57,921 | 22,572 | 34,221,628 | 2,135,727 (6%) |
| ECBDL'14 full | unlimited | 615,053 | 286,963 | 216,796,194 | 25,757,826 (12%) |

All depths are in `data/p11/ident-cpu.csv`, column `check`. About half of all
settles have a leaf as largest branch, but those leaves hold few rows: the
shortcut skips 2-26% of the routed rows at unlimited depth. Routing a row to a
leaf was already cheap, since it is a single hop.

## Tree identity

`tests/check.sh` passes with `./tree` (ampere, A100 GPU 3) and with
`TREE_BIN=./tree_cpu` (job 575): all backends match the golden trees.

`--dump` SHA-256 of `ref` (main 8060d41b, `~/jobs/proposals/ref`) against
`new` (cabc1d67, built the same way, job 509). The instrumented build was
compared too.

* **CPU** (dell3, job 521): SUSY, HIGGS, covertype, chess 100M, MNIST8M,
  ECBDL'14 15M and SOREL 4M, depth unlimited/10/15/20, C4.5 pruned
  (`--prune 0.25`, as in `bench/cluster-accuracy-pruned`) and unpruned
  (collapse only), `--parallel`. `--optimized` (serial) ran pruned at every
  depth on covertype, SUSY and HIGGS, and at depth 10 on the rest. ECBDL'14
  full (32M rows) ran pruned, unlimited, `--parallel`.
* **GPU:** `--gpu-only` unpruned (ref) and pruned (ref and new) on the same 7
  datasets and 4 depths, and `--hybrid` pruned unlimited (ref and new) on
  each. The small sets ran on hopper (job 522, shared busy H100). MNIST8M,
  ECBDL'14 15M and SOREL 4M ran on ampere's A100 80 GB GPU 0, which was free
  at the time (job 537). Hopper's H100s had only 13 GB free there.
* **Result:** 289 successful runs in 57 groups (dataset × depth × pruned).
  Within each group every backend and build gives **the same tree**. The
  unpruned trees, which are the pruner's input, are the same on the CPU and
  the GPU, and the pruned trees are the same for every backend and for ref and
  new. Script: `data/p11/compare.py`.

## Timing and memory

`bench/tools/cluster/ab.sh`, ref and new interleaved with the order rotating,
C4.5 `--prune 0.25`, unlimited depth, `--repeat 3`. Each of the n rounds gives
3 train times and one `prune` phase time (the last tree's; the phase includes
collapse and thresholds). Peak RSS is from `/usr/bin/time -f %M`, the maximum
over the rounds.

| node | case | backend | ref train ms | new train ms | Δ | ref range | new range | runs | ref prune ms | new prune ms | Δ prune | ref / new peak RSS MiB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| epyc (job 532) | HIGGS | --parallel | 1,086 | 1,087 | +0.1% | 1,067-1,117 | 1,064-1,134 | 15 | 193 | 190 | -1.2% | 6,198 / 6,199 |
| epyc | ECBDL'14 15M | --parallel | 44,726 | 44,718 | -0.0% | 44,386-45,367 | 44,529-45,502 | 15 | 1,204 | 1,220 | +1.4% | 115,061 / 115,047 |
| epyc | SOREL 4M | --parallel | 113,099 | 113,048 | -0.0% | 111,588-113,790 | 112,098-114,270 | 15 | 3,788 | 3,637 | -4.0% | 115,608 / 115,572 |
| epyc | MNIST8M | --parallel | 17,937 | 17,936 | -0.0% | 17,796-18,076 | 17,888-18,070 | 15 | 795 | 813 | +2.3% | 76,116 / 76,109 |
| dell2 (job 536) | HIGGS | --parallel | 1,837 | 1,793 | -2.4% | 1,779-1,930 | 1,760-1,830 | 15 | 308 | 308 | -0.1% | 6,199 / 6,199 |
| dell2 | ECBDL'14 15M | --parallel | 109,786 | 109,657 | -0.1% | 108,918-110,936 | 108,170-110,730 | 15 | 1,456 | 1,490 | +2.4% | 115,043 / 115,034 |
| dell2 | SOREL 4M | --parallel | 278,769 | 278,987 | +0.1% | 275,803-283,569 | 275,829-284,253 | 15 | 4,199 | 4,114 | -2.0% | 115,594 / 115,617 |
| dell2 | MNIST8M | --parallel | 39,634 | 39,615 | -0.0% | 39,091-39,948 | 38,822-40,241 | 15 | 1,020 | 1,063 | +4.2% | 76,110 / 76,114 |
| ampere (job 569) | HIGGS | --hybrid, 16 threads | 1,926 | 1,950 | +1.2% | 1,853-2,254 | 1,830-2,173 | 21 | 488 | 509 | +4.4% | 4,386 / 4,387 |

* The prune phase changes by -4% to +4% with no consistent sign. Train time
  changes by at most 0.1%, except HIGGS: -2.4% on dell and +1.2% on the
  hybrid, both inside the spread. The gain is lost in the noise. The
  shortcut skips 6-12% of the rows routed during raising, and those are
  one-hop walks. Arranging the rows and recursing over the nodes cost
  much more than they do.
* The hybrid ran on ampere's A100 40 GB GPU 2, with `-c 16 --oversubscribe`
  (CPUs shared with another user's job on GPU 1). Hopper's H100s were busy,
  so the hybrid was not timed there. At the start GPU 2 showed 423 MiB used
  and 0% load, an idle context from another process. A shared node gives
  only a rough time, but pruning runs on the host, so the CPU A/B above is
  what counts.
* Peak RSS is the same within 0.03%, as expected: the change allocates
  nothing.

## Data

`docs/experiments/data/p11/`: `times-{epyc,dell,hyb}.csv` (ab.sh),
`summary-*.csv`, `ident-{cpu,gpu,gpu2}.csv` (every identity run: SHA,
train/prune ms, RSS, check counts), and the scripts (`ident.sh`, `mklist.py`,
`compare.py`, `summ.py`). Logs are in `~/jobs/proposals/p11/` on mordor3.
