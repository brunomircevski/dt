# Proposal 4: smaller count tables (December 2026)

Branch `t3/bound-count-tables-cpu`, final commit b076bcd2, against main
8060d41b (`ref`). CPU backends only (`--optimized`, `--parallel`); the
hybrid's CPU part builds nodes below `--handoff-rows` (at most 16,384 rows),
which always read the static 65,536-count tables, so it is unchanged.

## What changed

`countTables()` (`src/build/cpu_grower.cpp`) used to fill one double per
training row for the criterion in use: `x·log2 x` (C4.5) or `1/x` (CART),
16 GB on chess 2B. Only `TwoClassSweep`'s block bound (`estimateAt()`,
`src/build/cpu_sweep.h`) reads it, never the exact `cutGain`.

* **CART:** no grower table. Gini nodes of 65,536 rows or more divide (one
  division a corner, as `--parallel` already did from 65,536 rows); smaller
  counts use the static 1/c table (65,536 counts, shared).
* **C4.5:** a `c·log2 c` table of at most `kMaxCountTable` = 2^24 counts
  (128 MiB) when the training set has more than 65,536 rows. Nodes of more
  rows compute the terms beyond the table with `approxXlog2x()`.
* `approxXlog2x(c)`: c = 2^e·x, x in [1, 2); x_i = 1 + i/256 the table point
  at or below x, s = x/x_i − 1 in [0, 2^-8); log2 x = log2 x_i + log2(1 + s),
  with log2(1 + s) from its series to s^5. The table (log2 x_i and 1/x_i,
  4 KiB) stays in L1.
* `TwoClassSweep` now runs for every two-class node (before, nodes at or
  beyond the table size fell back to `KClassSweep<2>`). The chunked sweep and
  the fused child sweeps no longer test the table size either.

### The error bound added to the slack, and why it is safe

The bound skips a block when `max(corner estimates) + boundSlack <= best +
kTieEps`. It is safe as long as `estimate + boundSlack` is at least the
exact gain at every corner (and the gain is convex, so its maximum over the
block's box is at a corner).

* **Error of `approxXlog2x`:** the series is alternating, so it is off by at
  most s^6/(6 ln 2) < 2^-50 (s < 2^-8). The table values come from
  `std::log2` and a division (within an ulp, 2^-52). s carries about two
  roundings (≤ 2^-51), the series a few roundings of terms below 2^-8,
  e + log2 x one half-ulp of 32 (2^-48), and the product with c one relative
  rounding of a value ≤ 33 (< 2^-47). So |approx − c·log2 c| ≤ c·2^-46 <
  c·2^-44 = c·`kXlogApproxError`. The emulation in Python over 200,000
  random counts in [2^16, 2^32) gave at most c·7.0e-15 (2^-44 = 5.7e-14).
* **Error of the corner estimate:** the estimate is (P − W_L − W_R)/n, and
  W_L, W_R are made of six `c·log2 c` terms whose counts are n_L, l0, l1,
  n_R, r0 and r1, which sum to 2n. Replacing tabled terms by approximated ones
  moves the estimate by at most 2n·2^-44/n = 2·2^-44 ≈ 1.1e-13.
* **The slack:** for an entropy node of at least `tableSize` rows (the only
  nodes where a term can be computed), `boundSlack_` gets
  `2·kXlogApproxError` on top of the existing rounding slack. The estimate
  plus slack therefore stays an upper bound on the exact gain. The bound
  only decides which blocks are skipped: a looser bound skips fewer blocks
  and never changes the chosen cut. CART's divided estimate was already
  covered by the existing slack, since `--parallel` used it from 65,536 rows.

A first version interpolated log2(1 + m) linearly in a 1,025-point table
(error 1.7e-7, slack 3.4e-7). It grew the same trees, but its looser bound
skipped 6% fewer blocks on HIGGS C4.5 and 28% fewer on chess. The series
replaced it.

### Skip rate (counters, ref vs new)

These come from a diagnostic build of each binary with bounded-block counters
(`stats.patch` in the job folder, not on the branch). The counters are bound
evaluations, blocks skipped, cuts skipped and exact `cutGain` calls, split
into nodes below and from 65,536 rows. They were taken with 2b5fd866, which
computes every count beyond 65,536, so it is stricter than the final code;
the final code's table makes every node of up to 2^24 rows identical to ref.

* CART: identical counters on every case.
* C4.5: identical counters on SUSY, HIGGS, ECBDL'14 15M, SOREL 4M and chess
  2B, at depth 10 and unlimited, `--parallel` and `--optimized`. The only
  differences are chess 100M (4 of 158,913 skipped blocks) and chess 500M
  (15 of 130,704).

Raw data: `data/p04/skip-counters-final.txt` and, for the interpolated first
version, `data/p04/skip-counters-v1.txt`.

## Tree identity

Every run's `--dump` SHA-256 equals ref's:

* the A/B runs (below): HIGGS (CART and C4.5, depth 10 and unlimited),
  ECBDL'14 15M, chess 500M and 2B at depth 10, `--parallel` 48 threads on
  epyc1 and dell4, and HIGGS `--optimized`;
* the identity job (`data/p04/identF-times.csv`, 34 cases, epyc1):
  * SUSY, MNIST8M, ECBDL'14 15M, SOREL 4M, chess 100M, 500M and 2B, each
    CART and C4.5 at depth 10 and unlimited (unpruned), `--parallel`;
  * full ECBDL'14, CART and C4.5 at depth 10;
  * `--optimized`: SUSY unlimited and chess 100M at depth 10, CART and C4.5.

  This job ran with 2613ebcc until 18:30 and with b076bcd2 after (all CART
  cases up to chess 2B unlimited on 2613ebcc, the rest on b076bcd2). The two
  commits compute the same values; b076bcd2 only moves code out of line;
* `tests/check.sh` with `./tree_cpu` passes in every A/B job;
  `./tree` (CUDA, b076bcd2) passes too, on hopper GPU 0 (H100, idle at the time; job 622).

Pruning is not affected (the change is in tree growth only), so pruned cases
were not rerun.

## Timing (train ms, medians; 5 rounds x 3 trees = 15 runs each)

`--parallel --threads 48`, both builds interleaved in one exclusive job.
epyc1 and dell4 (512 GB) are from final commit 2613ebcc (jobs 579 and 580). The
last column is b076bcd2 (job 609, epyc1), which differs from 2613ebcc only in
code layout.

| case | epyc1 ref | epyc1 new | Δ | dell4 ref | dell4 new | Δ | epyc1 b076bcd2 Δ |
|---|--:|--:|--:|--:|--:|--:|--:|
| HIGGS CART d10 | 311 | 303 | -2.6% | 613 | 594 | -3.0% | |
| HIGGS C4.5 d10 | 337 | 355 | +5.5% | 730 | 730 | +0.0% | +0.8% |
| HIGGS CART full | 801 | 798 | -0.4% | 1217 | 1241 | +2.0% | |
| HIGGS C4.5 full | 893 | 914 | +2.3% | 1481 | 1503 | +1.5% | +2.8% |
| ECBDL'14 15M CART d10 | 4451 | 4465 | +0.3% | 11124 | 11170 | +0.4% | |
| ECBDL'14 15M C4.5 d10 | 4712 | 4801 | +1.9% | 13429 | 13130 | -2.2% | +0.9% |
| chess 500M CART d10 | 807 | 773 | -4.1% | 1988 | 1942 | -2.3% | |
| chess 500M C4.5 d10 | 979 | 820 | -16.3% | 2267 | 2030 | -10.4% | -15.2% |
| chess 2B CART d10 | 3339 | 3182 | -4.7% | 8979 | 8878 | -1.1% | |
| chess 2B C4.5 d10 | 3718 | 3332 | -10.4% | 10063 | 9476 | -5.8% | -8.6% |
| HIGGS CART d10, `--optimized` | 7873 | 7582 | -3.7% | 12852 | 11856 | -7.7% | |
| HIGGS C4.5 d10, `--optimized` | 7432 | 7912 | +6.5% | 12472 | 12569 | +0.8% | +6.6% |

Spreads (min-max) are in `data/p04/abF-*-times.csv`. Ref's chess C4.5
spreads widely (epyc 2B: 3523-4384 ms, 500M: 848-1172 ms) and the new
build's does not (3251-3390 ms on 2B). HIGGS and ECBDL'14 C4.5 spread 3-8%
on both builds.

**The open regression: HIGGS C4.5 on epyc.** On one thread it is 6.5% slower
on epyc1 (+0.8% on dell4); at 48 threads depth 10 it is +0.8% to +5.5%
depending on the job, and unlimited depth +2.3% to +2.8%. It is not the
computed `c·log2 c`: HIGGS has 11M rows, so with the 2^24 table it never
computes one, and its skip counters equal ref's. Every variant tried was
slower on epyc's one-thread HIGGS C4.5 and not on dell:

| variant | epyc1 `--optimized` HIGGS C4.5 d10 |
|---|--:|
| every count from 65,536 computed, not inlined (68049558) | +8.1% |
| every count from 65,536 computed by the series, inlined (2b5fd866) | +11.2% (d10 at 48 threads +10.4%) |
| table of 2^22 counts, a test per term (9aeac116) | +9.7% |
| table of 2^24 counts, a test per term | +10.1% |
| table of 2^22 counts, one test per block (ff38d791) | +6.3% |
| table of 2^24 counts (2613ebcc) | +6.5% |
| beyond the table out of line (b076bcd2) | +6.6% |

The remaining 6% is likely code generation or alignment of
`TwoClassSweep<Entropy>::advance` (the Makefile notes an 8% C4.5 swing on
EPYC from function placement alone). It was not pinned down. A profile
(PROFILE=1, an early build) put the extra time in `sweep`: 17.6 → 19.5
thread-s on HIGGS C4.5 unlimited.

## Memory (peak RSS after training, GiB, medians)

| case | epyc1 ref | epyc1 new | Δ | dell4 |
|---|--:|--:|--:|--:|
| chess 2B C4.5 | 80.95 | 66.17 | -14.78 | -14.77 |
| chess 2B CART | 80.95 | 66.04 | -14.90 | -14.90 |
| chess 500M C4.5 | 20.31 | 16.71 | -3.60 | |
| chess 500M CART | 20.31 | 16.58 | -3.72 | |
| ECBDL'14 15M CART / C4.5 | 111.4 | 111.3 / 111.4 | -0.11 / 0.00 | |
| HIGGS CART | 5.64-5.85 | 5.56-5.77 | -0.08 | |
| HIGGS C4.5 | 5.67-5.86 | same | 0.00 | |

C4.5 keeps up to 128 MiB, so data sets under 16.7M rows (HIGGS, SUSY,
ECBDL'14 15M) save nothing on C4.5. CART saves `8·n` bytes everywhere.

## "C4.5 on big chess runs at two speeds"

Dropping the big table removes the slow mode. Profiles of chess 500M C4.5 at
depth 10 on epyc1 (3 runs each, `--profile`):

* ref: other 1.9, 7.2 and 1.9 thread-s, train 0.90-1.09 s;
* new: other 0.16 thread-s in every run, train 0.82-0.88 s.

That "other" is `fillCountTables()` first-touching 4 GB, 64 chunks on 48
threads, inside the build. The A/B spreads agree (ref chess 2B C4.5 3.5-4.4 s;
new 3.25-3.39 s). CART had a table too, but only `--optimized` read it, and
its fill was cheaper (1/x). Removing it gives CART 2-5% on chess.

## Verdict

**Merge for the memory and chess C4.5, but only after a look at the epyc HIGGS
C4.5 regression.**

* Gains: chess 2B C4.5 8-16% faster (epyc), 6-10% (dell); CART on chess and
  `--optimized` HIGGS CART 1-8% faster; up to 14.8 GiB less peak RSS on
  chess 2B; the two-speed issue on chess is gone.
* The cost: HIGGS C4.5 is up to 6.5% slower on one epyc thread and 1-5% at
  48 threads. That case does not use the new computation, so the user may
  prefer to look for its layout cause first.

## Raw data

* `data/p04/`: `times.csv` of every A/B job (abF = final, ab7 =
  b076bcd2, ab4 = the 2^22 and 2^24 tables, ab = first version), the
  identity job, the skip counters and peak RSS.
* Job folder `/home/bmircevski/jobs/proposals/p04/` (logs, profiles,
  `stats.patch`).
