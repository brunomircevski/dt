# P06: C4.5 training-value thresholds without the distinct values (December 2026)

Proposal 6 of `PROPOSALS.MD`. Branch `t3/c45-training-value-thresholds-1`; reference main 8060d41b
(`/home/bmircevski/jobs/proposals/ref`). Final binaries: build 1ac90d3e.

## What changed

* `c45UseTrainingValueThresholds(tree, train, pool)` (`src/algo/c45_pruning.cpp`): after the
  pruning, each decision node's cut becomes the largest raw training value of its feature at or
  below it. The pass reads only the raw columns (`train.column(f)`) of the features the tree uses.
  The cuts are grouped by feature and compared as order-preserving int32 keys of
  `floatAtOrBelow(threshold)`. Each column is scanned in 64K-row chunks on the pool:
  * up to 8 cuts: the largest value at or below each cut, kept in registers (a vectorised SSE2 loop);
  * more: branch-free slot search (a bucket table on the key with at most 4 cuts per bucket, else
    a branch-free binary search), slot maxima merged with relaxed atomic maxima, then a prefix maximum.
  The result is the same value as the binary search in the sorted distinct values: the same value
  set, with -0.0 read as 0.0.
* No `DistinctValues` are built in the presort (CPU `distinctValues()`; GPU `presortDistinct` +
  `downloadDistinct`, plus the 64 MiB `--gpu` pool and the `Unique` temp storage) when the raw path is used.
* **Fallback (`c45ThresholdsFromDistinct()`):** the old path is kept when
  2^maxDepth > 2 x features or the depth is unlimited (big trees use most features). Per feature,
  the raw pass costs about twice the distinct pass on epyc. The old path is also kept for
  `--hybrid` when it releases the raw values (unpruned, one tree), and for `--baseline`, which is untouched.
  In the benchmark settings, the raw path is used at depth 10 on MNIST8M, ECBDL'14 and SOREL. The
  old path is used at depth 10 on SUSY, HIGGS and chess, and for every unlimited-depth tree.

## Tree identity (`--dump` SHA-256 vs ref)

All identical. Three binaries were compared with ref: `new` (first with a "< 64 features" rule,
then the final rule), `raw` (raw path forced everywhere) and the final binary.
* `--parallel`, epyc: SUSY, HIGGS, MNIST8M, ECBDL 15M, SOREL 4M, chess 100M, each at depth 10
  and unlimited, pruned (0.25) and unpruned; full ECBDL'14 at depth 10, pruned and unpruned.
  26 cases x {new, raw}: all same.
* `--optimized` (serial), dell: SUSY, HIGGS, ECBDL 15M, chess 100M at depth 10 (pruned and
  unpruned), SUSY unlimited (pruned and unpruned). 10 cases x {new, raw}: all same.
* Full SOREL (dell, 512 GB, one process at a time), depth 10, pruned and unpruned, final binary: same.
* `--gpu-only` and `--hybrid`, ampere A100 80 GB (GPU 0 was free; CPUs shared): SUSY, HIGGS,
  MNIST 4M, ECBDL 5M, SOREL 1.4M, chess 100M, each at depth 10 and unlimited, pruned and
  unpruned. 24 cases x {ref-hyb, new-gpu, new-hyb, raw-gpu, raw-hyb}: all same as ref-gpu.
  These used one tree, so unpruned `--hybrid` with the final binary takes the release path.
  Full MNIST8M, ECBDL 15M and SOREL 4M were not run on the GPU (prefixes only).
* `tests/check.sh` passed (`tree_cpu` on epyc and dell, `tree` on ampere).
* Epyc confirmation with the final binary: ECBDL 15M and MNIST8M unlimited, SOREL 4M depth 10: same.

## Timing (train ms, median [min-max]) and peak RSS

`--parallel` C4.5, 5 rounds x 3 trees (n=15), interleaved. The binary used the "< 64 features" rule;
at depth 10 it takes the same path as the final rule. Epyc = epyc2 (EPYC 9255, 48 cores);
dell = dell3 (2x Xeon 6542Y).

| node | case | ref | new | delta | peak RSS ref / new |
|---|---|---|---|---|---|
| epyc | ECBDL 15M d10 | 4709 [4628-4778] | 4385 [4311-4516] | -6.9% | 111.4 / 111.4 GiB |
| epyc | MNIST8M d10 | 3279 [3225-3343] | 3123 [3091-3157] | -4.8% | 74.0 / 74.0 |
| epyc | SOREL 4M d10 | 4991 [4896-5121] | 4626 [4544-4783] | -7.3% | 112.3 / 108.4 (-3.4%) |
| epyc | HIGGS d10 (old path in both) | 356 [328-369] | 346 [326-363] | -2.9% (noise) | 5.7 / 5.7 |
| dell | ECBDL 15M d10 | 13275 [12780-13419] | 11176 [10965-11515] | -15.8% | 111.4 / 111.4 |
| dell | MNIST8M d10 | 8358 [8250-8735] | 7436 [7306-7566] | -11.0% | 74.0 / 74.0 |
| dell | SOREL 4M d10 | 12924 [12661-13251] | 11255 [11068-11430] | -12.9% | 112.3 / 108.4 (-3.4%) |
| dell | HIGGS d10 (old path in both) | 710 [690-785] | 727 [703-757] | +2.3% (noise) | 5.7 / 5.7 |
| dell | full SOREL d10 (n=1) | 41776 | 35878 | -14.1% | 355.0 / 345.3 (-2.7%) |
| dell | full SOREL d10 pruned (n=1) | 43472 | 35921 | -17.4% | 355.2 / 345.4 |
| dell | `--optimized` ECBDL 15M d10 (n=3) | 268761 [263586-269224] | 260541 [257973-261141] | -3.1% | 106.1 / 106.1 |
| epyc (final binary, n=3) | SOREL 4M d10 | 5054 | 4670 | -7.6% | 112.2 / 108.4 |
| epyc (final binary, n=3) | ECBDL 15M unlimited | 43306 | 43380 | +0.2% | same |
| epyc (final binary, n=3) | MNIST8M unlimited | 17955 | 17577 | -2.1% (noise) | same |

Phases (`--profile`, median of 3, ms; ref -> new presort, new threshold pass):

| node | case | presort | thresholds pass |
|---|---|---|---|
| epyc | ECBDL 15M d10 | 1344 -> 1006 | 63 |
| epyc | MNIST8M d10 | 1028 -> 721 | 65 |
| epyc | SOREL 4M d10 | 1672 -> 1512 | 8 |
| dell | ECBDL 15M d10 | 4314 -> 2284 | 278 |
| dell | MNIST8M d10 | 2589 -> 1510 | 251 |
| dell | SOREL 4M d10 | 4406 -> 2686 | 39 |
| dell serial | ECBDL 15M d10 | 81771 -> 71119 | 2349 |

**Why unlimited depth keeps the distinct values.** With the raw path forced, unlimited trees
lost on epyc: ECBDL 15M +0.5% (presort -307 ms, pass +575 ms) and MNIST8M +1.3% (-320 ms, +445 ms).
SOREL 4M broke even (-339 ms, +333 ms). On dell, the same binary won at unlimited depth: ECBDL 15M
-1.8%, MNIST8M -1.8%, SOREL 4M -0.6%, because dell's distinct pass is twice as slow (presort -2.1 s,
pass +1.1 s). The final rule chooses no regression on either node. Using the raw path for every wide
dataset (`featureCount >= 64`, the previous commit) would gain 1-2% on dell and lose up to 1.3% on
epyc at unlimited depth. HIGGS (28 features) with the raw path forced, epyc: depth 10 presort
-8 ms vs pass +15 ms; unlimited -30 ms vs +79 ms (`epyc-quick-v2.csv`).

**GPU (ampere, A100 80 GB, 16 CPUs shared with another user's job, load 16-38; n=9-15 per case;
some runs in round 4 failed because another user's process took the GPU (OOM), ref and new alike):**

| case | ref-gpu | new-gpu | delta | ref-hyb | new-hyb | delta |
|---|---|---|---|---|---|---|
| SOREL 1.4M d10 | 2104 | 1877 | -10.8% (RSS -1.6 GiB) | 2135 | 1977 | -7.4% |
| ECBDL 5M d10 | 1765 | 1813 | +2.7% | 1836 | 1898 | +3.4% |
| MNIST 4M d10 | 1922 | 1985 | +3.3% | 2068 | 2044 | -1.1% |
| HIGGS d10 / unlimited, all unlimited cases | | | within +-0.5% (old path) | | | |

On the GPU the distinct values are cheap, except when they are many (SOREL: ~1G floats
downloaded). Then the CPU pass (94 ms on ECBDL 5M, 140 ms on MNIST 4M with 16 shared CPUs) costs
more than it saves. A whole free node (all CPUs) would shrink the pass; this was not measurable
here: hopper was busy, and ampere's CPUs were shared. GPU memory is unchanged, apart from the
64 MiB `--gpu` pool and the `Unique` temp storage.

## Verdict

CPU: **merge.** Depth-10 C4.5 on wide data is 5-8% faster on epyc and 11-16% on dell, and full
SOREL is 14-17% faster on dell. The distinct values (3.8 GiB on SOREL 4M, 9.7 GiB on full SOREL)
are no longer kept. Unlimited-depth trees and narrow data keep the old path (unchanged within
noise). Trees are byte-identical on everything tested.

GPU: mixed (SOREL -7..-11%, ECBDL/MNIST prefixes +3% on a shared node). If that is not wanted,
make `GpuGrower::distinct()` return `options_.algorithm == Algorithm::C45` (the old behaviour); the
CPU part is independent of it.

Raw data: `docs/experiments/data/p06/` (times.csv per run set, case and variant files,
`analyze.py`, `phases.py`); logs in `/home/bmircevski/jobs/proposals/p06/`.
