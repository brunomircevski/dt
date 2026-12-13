# P17: non-temporal stores only for big nodes on one thread (December 2026)

Proposal 17 of `PROPOSALS.MD` (Gemini second pass). Branch
`t3/cache-aware-nt-store-threshold`; reference build: main 8060d41b
(`/home/bmircevski/jobs/proposals/ref`, `src/` unchanged up to bc6384e2).
Raw results: [data/p17](data/p17/) (`*.csv`: label, case, round, run, train ms,
tree SHA; `cases/`: the case and variant files; `table.py` makes the tables).

## Summary

* **Trees:** byte-identical in all 124 CPU dataset × setting cases and in all
  24 `--hybrid` ones (H100). `tests/check.sh` passes (`tree_cpu` and CUDA `tree`).
* **One thread (`--optimized`):** HIGGS and SUSY 0.9-1.7% faster on epyc2 and
  3.7-5.4% on dell2 (5 rounds, spreads mostly apart). ECBDL'14 15M 2.7-4.2%
  faster on epyc2 and 3-7% on dell2 (1-3 runs). MNIST8M and chess 500M within
  ±0.5% on epyc2, −3.1 to +1.3% on dell2 (single runs). On dell most of the gain comes without the threshold (`nt0`: 1.8-5.7%
  faster). The threshold adds 0-1.6% on HIGGS/SUSY on either node.
* **48 threads (`--parallel`):** the stores are unchanged (always non-temporal).
  HIGGS/SUSY 0-3% faster on both nodes (spreads overlap). ECBDL 15M and MNIST8M
  −2.7 to +0.7% (6 runs, spreads overlap); SOREL 4M −0.9 to +7.3% (single runs); chess (0.2-2.5 s runs, wide
  spreads) within noise. Per-thread thresholds of 0.5-2 MiB never apply: every
  out-of-place node of these sets is bigger. 16 MiB was neutral, and ordinary
  stores everywhere were 2-40% slower.
* **Memory:** peak RSS the same within ±60 MiB (4-115 GiB) in every case.
* **Why `nt0` is faster than ref on dell:** not established. It is the same
  stores; it differs in the first/last values (a few hundred reads per node,
  far too few for 4-7%), no fence for the winner's column, and the code GCC
  makes for `partitionAndSweep()`'s flush. That loop is known to be sensitive
  to code layout (PERFORMANCE.md: 15% from GCC inlining `flush()`), so part of
  this gain may be layout and could move with unrelated changes.

## What changed (`src/build/cpu_builder.cpp`, `cpu_builder.h`)

* `partition()` decides per out-of-place node whether its stores bypass the
  caches: `stream = rows × node features × sizeof(Entry) > streamBytes_`.
  `streamBytes_` is `kSerialStreamBytes` = 32 MiB on one thread
  (`--optimized`) and 0 on a pool (`--parallel` and the CPU side of
  `--hybrid`), where every out-of-place partition streams as before.
* `moveRows()` is a template on `Stream` (non-temporal `_mm_stream_si64` or
  an ordinary 64-bit store); a wrapper takes the flag and fences only after
  non-temporal stores. `partitionFeatureOutOfPlace()`, `partitionInBlocks()`
  and `partitionAndSweep()` pass the flag on. `partitionAndSweep()`'s stage
  flush streams entry by entry, or `memcpy`s the staged run with ordinary
  stores.
* `partitionAndSweep()` keeps each child's first and last value from the
  stage flushes (`firstValue`/`lastValue`) for `FeatureCuts::constant`
  instead of reading `target[0]` and `target[end - 1]` back after the fence,
  and does no fence for the winner's column (it writes nothing).

The threshold only matters where an out-of-place node (≥ 32768 rows) can be
under 32 MiB: 32768 × F × 8 B ≤ 32 MiB needs fewer than 128 node features.
So on one thread HIGGS (28), SUSY (18) and chess (2) get ordinary stores
for their nodes of up to 150K / 233K / 2M rows. MNIST8M (784), ECBDL'14 (631)
and SOREL (2381) always stream, as before. For them, and for `--parallel` and
`--hybrid`, only the last two bullets apply.

## Method

mordor3, whole nodes (`--exclusive`): epyc2 (2× EPYC 9255, 8 L3 of 32 MiB)
and dell2 (2× Xeon Gold 6542Y, 2 L3 of 60 MiB, a 512 GB node). Never
compared across nodes. `bench/tools/cluster/ab.sh`: variants interleaved,
order rotating every round, `--repeat` trees per load, 1 s warm-up. One thread
is `taskset -c 0 ./tree_cpu --optimized`, 48 threads `--parallel --threads 48`.
Train time is ./tree's `train` (presort + build). Peak RSS from
`/usr/bin/time -f %M`. Build: `bench/tools/cluster/build.sh` on hopper, the
same as ref.

1. **Sweep** (build 59ce8c9a with `DT_NT_MIB` / `DT_NT_PAR_MIB` environment
   overrides, since removed): one thread 0 (always non-temporal, the old
   behaviour), 8, 16, 32, 64 MiB and "never" (100000); 48 threads 0, 0.5, 2,
   16 MiB and never. 3 rounds × 2 or 3 trees. The 48-thread sweep was stopped
   after 1-2 rounds: its result was clear.
2. **A/B** of the final build (b23acb17, constants) against ref on both nodes,
   with `nt0` (the sweep build at threshold 0: the code change without the
   threshold) on the one-thread HIGGS/SUSY cases. HIGGS and SUSY: 5 rounds ×
   3 trees (48 threads) or × 2 (one thread). ECBDL'14 15M, MNIST8M, chess
   500M: 3 rounds × 2 trees (48 threads) or × 1 (one thread). The 8-hour job
   limit cut the one-thread big cases to 1-3 runs (dell mostly 1).

## Did the October slowdown come from the non-temporal stores?

The October 2026 note (docs/PERFORMANCE.md) compared serial's old in-place
partition (a byte per row) with the out-of-place one. The in-place serial
path no longer exists, so that 6-19% gap cannot be re-measured against
today's code. Instead the sweep tests the suspected cause directly. On epyc,
where the slowdown was seen, the store type is worth at most 1.8% of today's
one-thread HIGGS/SUSY time. Ordinary stores everywhere ("never") are no
faster than ref (−1.1 to +0.3%), and the 32 MiB threshold gains 0.1-1.6% over
`nt0`. **The non-temporal stores do not explain a 6-19% slowdown.** If the
gap still exists, it comes from something else (for example the second copy
of the columns: 8·F·n more bytes in the working set).

## Tree identity

ref vs new `--dump` SHA-256, every run of every case (sweep variants
included): **124 dataset × setting cases, 0 differences.**

* one thread and 48 threads, epyc and dell: SUSY, HIGGS, ECBDL'14 15M,
  MNIST8M, chess 500M; CART and C4.5; depth 10 and unlimited.
* 48 threads, epyc and dell: SOREL 4M and chess 100M, CART and C4.5, depth 10
  and unlimited. One thread (dell): SOREL 4M depth 10, chess 100M depth 10 and
  unlimited (SOREL 4M unlimited on one thread not run: hours, and SOREL always
  streams).
* `tests/check.sh` with `tree_cpu`: passed for the final build, and for the
  sweep build at thresholds 0, 16 MiB and never, on both nodes.
* GPU (`--hybrid`): 24 more cases, all identical (below).

## Timing: final A/B (median train ms, min-max, runs)

### One thread, epyc2: HIGGS, SUSY (5 rounds × 2; nt0 = the code change without the threshold)

| case | ref ms (min-max, n) | new ms (min-max, n) | nt0 ms (min-max, n) | new Δ | nt0 Δ | RSS ref → new MiB |
|---|--:|--:|--:|--:|--:|--:|
| higgs-cart-d10 | 7859 (7814-7875, 10) | 7742 (7714-7747, 10) | 7790 (7769-7806, 10) | -1.5% | -0.9% | 3567 → 3567 |
| higgs-cart-nd | 25600 (25546-25654, 10) | 25368 (25347-25446, 10) | 25508 (25488-25544, 10) | -0.9% | -0.4% | 3786 → 3786 |
| higgs-c45-d10 | 7422 (7412-7436, 10) | 7331 (7299-7338, 10) | 7338 (7322-7371, 10) | -1.2% | -1.1% | 3602 → 3602 |
| higgs-c45-nd | 27243 (27204-27280, 10) | 26967 (26927-27022, 10) | 27073 (27026-27160, 10) | -1.0% | -0.6% | 3742 → 3743 |
| susy-cart-d10 | 2580 (2566-2598, 10) | 2535 (2531-2550, 10) | 2577 (2560-2586, 10) | -1.7% | -0.1% | 1020 → 1020 |
| susy-cart-nd | 7245 (7232-7266, 10) | 7161 (7155-7198, 10) | 7216 (7204-7252, 10) | -1.2% | -0.4% | 1114 → 1114 |
| susy-c45-d10 | 2460 (2452-2471, 10) | 2438 (2431-2450, 10) | 2440 (2435-2454, 10) | -0.9% | -0.8% | 1109 → 1109 |
| susy-c45-nd | 5194 (5179-5275, 10) | 5128 (5118-5139, 10) | 5166 (5152-5192, 10) | -1.3% | -0.5% | 1112 → 1112 |

### One thread, dell2: HIGGS, SUSY

| case | ref ms (min-max, n) | new ms (min-max, n) | nt0 ms (min-max, n) | new Δ | nt0 Δ | RSS ref → new MiB |
|---|--:|--:|--:|--:|--:|--:|
| higgs-cart-d10 | 12624 (12478-13181, 10) | 12087 (11913-12362, 10) | 11963 (11825-12357, 10) | -4.3% | -5.2% | 3567 → 3567 |
| higgs-cart-nd | 34570 (34120-35427, 10) | 33126 (32953-33481, 10) | 33617 (33403-34290, 10) | -4.2% | -2.8% | 3786 → 3786 |
| higgs-c45-d10 | 12502 (12047-12672, 10) | 11856 (11539-12231, 10) | 11792 (11584-12120, 10) | -5.2% | -5.7% | 3602 → 3602 |
| higgs-c45-nd | 39408 (38745-40003, 10) | 37638 (37057-38310, 10) | 37942 (37194-38498, 10) | -4.5% | -3.7% | 3742 → 3742 |
| susy-cart-d10 | 3975 (3907-4025, 10) | 3801 (3743-3841, 10) | 3819 (3773-3884, 10) | -4.4% | -3.9% | 1020 → 1020 |
| susy-cart-nd | 9704 (9594-9735, 10) | 9345 (9234-9415, 10) | 9519 (9401-9604, 10) | -3.7% | -1.9% | 1114 → 1114 |
| susy-c45-d10 | 4030 (3974-4040, 10) | 3853 (3817-3897, 10) | 3861 (3825-3901, 10) | -4.4% | -4.2% | 1109 → 1109 |
| susy-c45-nd | 7871 (7761-7918, 10) | 7452 (7362-7488, 10) | 7600 (7515-7636, 10) | -5.3% | -3.4% | 1112 → 1112 |

### One thread, epyc2: ECBDL'14 15M, MNIST8M, chess 500M (cut by the job limit)

| case | ref ms (min-max, n) | new ms (min-max, n) | new Δ | RSS ref → new MiB |
|---|--:|--:|--:|--:|
| ecbdl15m-cart-d10 | 145845 (145821-146780, 3) | 140266 (140261-140288, 3) | -3.8% | 108606 → 108606 |
| ecbdl15m-cart-nd | 611285 (611062-615119, 3) | 594997 (594733-595260, 2) | -2.7% | 108651 → 108651 |
| ecbdl15m-c45-d10 | 149167 (149054-149281, 2) | 142878 (142795-142961, 2) | -4.2% | 108607 → 108607 |
| ecbdl15m-c45-nd | 1235975 (1231222-1240728, 2) | 1189085 (1188062-1190108, 2) | -3.8% | 108661 → 108657 |
| mnist-cart-d10 | 115482 (115444-115520, 2) | 114940 (114376-115503, 2) | -0.5% | 72831 → 72831 |
| mnist-cart-nd | 486476 (484277-488674, 2) | 486902 (485101-488704, 2) | +0.1% | 72874 → 72874 |
| mnist-c45-d10 | 114010 (113930-114089, 2) | 113923 (113791-114056, 2) | -0.1% | 72832 → 72832 |
| mnist-c45-nd | 584803 (584395-585212, 2) | 583365 (582282-584448, 2) | -0.2% | 72877 → 72877 |
| chess500m-cart-d10 | 18223 (18217-18230, 2) | 18166 (18133-18198, 2) | -0.3% | 20099 → 20099 |
| chess500m-cart-nd | 18213 (18202-18223, 2) | 18192 (18189-18195, 2) | -0.1% | 20099 → 20099 |
| chess500m-c45-d10 | 19863 (19853-19873, 2) | 19835 (19826-19844, 2) | -0.1% | 20100 → 20100 |
| chess500m-c45-nd | 19871 (19862-19880, 2) | 19817 (19813-19821, 2) | -0.3% | 20100 → 20100 |

### One thread, dell2: big sets (cut by the job limit: mostly 1 run)

| case | ref ms (min-max, n) | new ms (min-max, n) | new Δ | RSS ref → new MiB |
|---|--:|--:|--:|--:|
| ecbdl15m-cart-d10 | 243533 (240946-246119, 2) | 229649 (228961-230337, 2) | -5.7% | 108606 → 108606 |
| ecbdl15m-cart-nd | 1047509 (1047509-1047509, 1) | 1016130 (1016130-1016130, 1) | -3.0% | 108651 → 108651 |
| ecbdl15m-c45-d10 | 254344 (254344-254344, 1) | 236348 (236348-236348, 1) | -7.1% | 108606 → 108607 |
| ecbdl15m-c45-nd | 2086378 (2086378-2086378, 1) | 1951342 (1951342-1951342, 1) | -6.5% | 108657 → 108657 |
| mnist-cart-d10 | 203437 (203437-203437, 1) | 198908 (198908-198908, 1) | -2.2% | 72831 → 72831 |
| mnist-cart-nd | 811386 (811386-811386, 1) | 805929 (805929-805929, 1) | -0.7% | 72873 → 72874 |
| mnist-c45-d10 | 209256 (209256-209256, 1) | 210982 (210982-210982, 1) | +0.8% | 72832 → 72832 |
| mnist-c45-nd | 944044 (944044-944044, 1) | 956768 (956768-956768, 1) | +1.3% | 72877 → 72877 |
| chess500m-cart-d10 | 25363 (25363-25363, 1) | 25080 (25080-25080, 1) | -1.1% | 20099 → 20099 |
| chess500m-cart-nd | 25323 (25323-25323, 1) | 25099 (25099-25099, 1) | -0.9% | 20099 → 20099 |
| chess500m-c45-d10 | 33521 (33521-33521, 1) | 32478 (32478-32478, 1) | -3.1% | 20100 → 20100 |
| chess500m-c45-nd | 28629 (28629-28629, 1) | 28406 (28406-28406, 1) | -0.8% | 20100 → 20100 |

### 48 threads, epyc2: HIGGS, SUSY (5 rounds × 3)

| case | ref ms (min-max, n) | new ms (min-max, n) | new Δ | RSS ref → new MiB |
|---|--:|--:|--:|--:|
| higgs-cart-d10 | 297 (293-313, 15) | 294 (290-306, 15) | -1.1% | 5778 → 5779 |
| higgs-cart-nd | 790 (784-810, 15) | 788 (781-805, 15) | -0.3% | 5993 → 5992 |
| higgs-c45-d10 | 333 (326-340, 15) | 326 (320-339, 15) | -1.9% | 5806 → 5807 |
| higgs-c45-nd | 880 (872-890, 15) | 871 (866-891, 15) | -1.1% | 6003 → 6004 |
| susy-cart-d10 | 127 (122-134, 15) | 125 (122-137, 15) | -1.9% | 1613 → 1614 |
| susy-cart-nd | 260 (249-264, 15) | 252 (250-265, 15) | -3.1% | 1704 → 1703 |
| susy-c45-d10 | 139 (133-149, 15) | 135 (132-147, 15) | -3.0% | 1701 → 1699 |
| susy-c45-nd | 248 (240-255, 15) | 243 (236-260, 15) | -2.2% | 1714 → 1714 |

### 48 threads, dell2: HIGGS, SUSY

| case | ref ms (min-max, n) | new ms (min-max, n) | new Δ | RSS ref → new MiB |
|---|--:|--:|--:|--:|
| higgs-cart-d10 | 606 (571-656, 15) | 593 (572-683, 15) | -2.2% | 5780 → 5779 |
| higgs-cart-nd | 1239 (1193-1464, 15) | 1224 (1206-1274, 15) | -1.2% | 5992 → 5993 |
| higgs-c45-d10 | 715 (698-763, 15) | 709 (692-734, 15) | -0.9% | 5805 → 5806 |
| higgs-c45-nd | 1524 (1484-1567, 15) | 1496 (1450-1537, 15) | -1.9% | 6004 → 6004 |
| susy-cart-d10 | 208 (199-230, 15) | 204 (195-217, 15) | -2.4% | 1614 → 1614 |
| susy-cart-nd | 368 (358-384, 15) | 368 (358-390, 15) | +0.0% | 1705 → 1703 |
| susy-c45-d10 | 241 (230-257, 15) | 235 (228-254, 15) | -2.6% | 1699 → 1700 |
| susy-c45-nd | 398 (386-433, 15) | 392 (373-408, 15) | -1.7% | 1714 → 1713 |

### 48 threads, epyc2: big sets (3 rounds × 2)

| case | ref ms (min-max, n) | new ms (min-max, n) | new Δ | RSS ref → new MiB |
|---|--:|--:|--:|--:|
| ecbdl15m-cart-d10 | 4458 (4409-4471, 6) | 4490 (4466-4607, 6) | +0.7% | 114088 → 114086 |
| ecbdl15m-cart-nd | 22652 (22555-22769, 6) | 22608 (22552-22698, 6) | -0.2% | 114141 → 114141 |
| ecbdl15m-c45-d10 | 4704 (4637-4744, 6) | 4680 (4607-4775, 6) | -0.5% | 114071 → 114073 |
| ecbdl15m-c45-nd | 43383 (43094-43421, 6) | 43015 (42988-43288, 6) | -0.8% | 114154 → 114153 |
| mnist-cart-d10 | 3114 (3094-3140, 6) | 3105 (3070-3159, 6) | -0.3% | 75798 → 75798 |
| mnist-cart-nd | 14360 (14264-14462, 6) | 14337 (14211-14503, 6) | -0.2% | 75839 → 75841 |
| mnist-c45-d10 | 3287 (3257-3296, 6) | 3291 (3270-3320, 6) | +0.1% | 75786 → 75786 |
| mnist-c45-nd | 17156 (17094-17249, 6) | 17003 (16977-17122, 6) | -0.9% | 75849 → 75849 |
| chess500m-cart-d10 | 803 (768-878, 6) | 808 (777-933, 6) | +0.7% | 20797 → 20799 |
| chess500m-cart-nd | 806 (765-998, 6) | 902 (762-1092, 6) | +12.0% | 20797 → 20795 |
| chess500m-c45-d10 | 910 (834-1014, 6) | 922 (836-1143, 6) | +1.2% | 20797 → 20797 |
| chess500m-c45-nd | 922 (833-1040, 6) | 927 (841-1106, 6) | +0.5% | 20799 → 20800 |

### 48 threads, dell2: big sets

| case | ref ms (min-max, n) | new ms (min-max, n) | new Δ | RSS ref → new MiB |
|---|--:|--:|--:|--:|
| ecbdl15m-cart-d10 | 11131 (10916-11342, 6) | 11201 (10976-11512, 6) | +0.6% | 114088 → 114087 |
| ecbdl15m-cart-nd | 57109 (56698-57402, 6) | 57392 (56881-57600, 6) | +0.5% | 114141 → 114140 |
| ecbdl15m-c45-d10 | 13223 (12916-13807, 6) | 13213 (13113-13734, 6) | -0.1% | 114069 → 114067 |
| ecbdl15m-c45-nd | 108117 (107949-108730, 6) | 107987 (106516-108242, 6) | -0.1% | 114152 → 114155 |
| mnist-cart-d10 | 7544 (7437-7578, 6) | 7485 (7384-7882, 6) | -0.8% | 75797 → 75798 |
| mnist-cart-nd | 31554 (31341-32089, 6) | 31618 (31086-32122, 6) | +0.2% | 75840 → 75841 |
| mnist-c45-d10 | 8689 (8459-8954, 6) | 8456 (8368-8724, 6) | -2.7% | 75786 → 75786 |
| mnist-c45-nd | 38178 (37822-39208, 6) | 38112 (37811-38542, 6) | -0.2% | 75851 → 75849 |
| chess500m-cart-d10 | 2050 (1963-2175, 6) | 2010 (1986-2160, 6) | -2.0% | 20799 → 20799 |
| chess500m-cart-nd | 2080 (1964-2162, 6) | 2022 (1946-2168, 6) | -2.8% | 20799 → 20797 |
| chess500m-c45-d10 | 2276 (2154-2479, 6) | 2469 (2282-2684, 6) | +8.5% | 20800 → 20797 |
| chess500m-c45-nd | 2298 (2119-2458, 6) | 2336 (2114-2546, 6) | +1.6% | 20795 → 20799 |

### 48 threads, epyc2: identity extras (1 run each: timing not meaningful)

| case | ref ms (min-max, n) | new ms (min-max, n) | new Δ | RSS ref → new MiB |
|---|--:|--:|--:|--:|
| sorel4m-cart-d10 | 5232 (5232-5232, 1) | 5361 (5361-5361, 1) | +2.5% | 111028 → 111020 |
| sorel4m-cart-nd | 47650 (47650-47650, 1) | 47407 (47407-47407, 1) | -0.5% | 111013 → 111065 |
| sorel4m-c45-d10 | 4936 (4936-4936, 1) | 5296 (5296-5296, 1) | +7.3% | 114906 → 114948 |
| sorel4m-c45-nd | 109290 (109290-109290, 1) | 109553 (109553-109553, 1) | +0.2% | 114960 → 114920 |
| chess100m-cart-d10 | 300 (300-300, 1) | 304 (304-304, 1) | +1.3% | 4230 → 4238 |
| chess100m-cart-nd | 247 (247-247, 1) | 298 (298-298, 1) | +20.3% | 4243 → 4222 |
| chess100m-c45-d10 | 191 (191-191, 1) | 456 (456-456, 1) | +138.7% | 4245 → 4234 |
| chess100m-c45-nd | 249 (249-249, 1) | 178 (178-178, 1) | -28.6% | 4236 → 4247 |

### 48 threads, dell2: identity extras (1 run each)

| case | ref ms (min-max, n) | new ms (min-max, n) | new Δ | RSS ref → new MiB |
|---|--:|--:|--:|--:|
| sorel4m-cart-d10 | 11806 (11806-11806, 1) | 11748 (11748-11748, 1) | -0.5% | 110930 → 110991 |
| sorel4m-cart-nd | 116532 (116532-116532, 1) | 117033 (117033-117033, 1) | +0.4% | 111020 → 111025 |
| sorel4m-c45-d10 | 13248 (13248-13248, 1) | 13133 (13133-13133, 1) | -0.9% | 114892 → 114931 |
| sorel4m-c45-nd | 273012 (273012-273012, 1) | 272106 (272106-272106, 1) | -0.3% | 114943 → 114932 |
| chess100m-cart-d10 | 490 (490-490, 1) | 354 (354-354, 1) | -27.8% | 4238 → 4250 |
| chess100m-cart-nd | 466 (466-466, 1) | 460 (460-460, 1) | -1.1% | 4239 → 4242 |
| chess100m-c45-d10 | 503 (503-503, 1) | 480 (480-480, 1) | -4.5% | 4232 → 4235 |
| chess100m-c45-nd | 549 (549-549, 1) | 500 (500-500, 1) | -9.0% | 4239 → 4238 |

### One thread, dell2 (job 624): identity extras (1 run each; ref ran first on a cold page cache for SOREL)

| case | ref ms (min-max, n) | new ms (min-max, n) | new Δ | RSS ref → new MiB |
|---|--:|--:|--:|--:|
| sorel4m-cart-d10 | 391566 (391566-391566, 1) | 273641 (273641-273641, 1) | -30.1% | 109121 → 109121 |
| sorel4m-c45-d10 | 290218 (290218-290218, 1) | 271183 (271183-271183, 1) | -6.6% | 113108 → 113108 |
| chess100m-cart-d10 | 4089 (4089-4089, 1) | 4024 (4024-4024, 1) | -1.6% | 4027 → 4028 |
| chess100m-cart-nd | 4100 (4100-4100, 1) | 4076 (4076-4076, 1) | -0.6% | 4027 → 4027 |
| chess100m-c45-d10 | 4735 (4735-4735, 1) | 4706 (4706-4706, 1) | -0.6% | 4028 → 4029 |
| chess100m-c45-nd | 4790 (4790-4790, 1) | 4688 (4688-4688, 1) | -2.1% | 4028 → 4028 |

## Threshold sweep

ntX / pX: threshold X MiB of node columns (0: always non-temporal; 100000: never).

### Sweep: epyc, one thread (ref median ms; others Δ vs ref, runs in brackets)

| case | ref | nt0 | nt8 | nt16 | nt32 | nt64 | nt100000 |
|---|--:|--:|--:|--:|--:|--:|--:|
| higgs-cart-d10 | 7753 (6) | -0.7% (6) | -0.7% (6) | -0.7% (6) | -1.1% (6) | -1.3% (6) | +0.3% (6) |
| higgs-c45-d10 | 7339 (6) | -1.0% (6) | -1.1% (6) | -1.3% (6) | -1.3% (6) | -1.4% (6) | -0.6% (6) |
| higgs-cart-nd | 25393 (6) | -0.4% (6) | -0.5% (6) | -0.7% (6) | -0.8% (6) | -0.9% (6) | -0.3% (6) |
| higgs-c45-nd | 27008 (6) | -0.8% (6) | -0.8% (6) | -1.1% (6) | -1.2% (6) | -1.3% (6) | +0.1% (6) |
| susy-cart-nd | 7209 (6) | -0.3% (6) | -0.3% (6) | -0.7% (6) | -0.9% (6) | -1.2% (6) | -1.1% (6) |
| susy-c45-nd | 5164 (6) | -1.0% (6) | -1.0% (6) | -1.4% (6) | -1.7% (6) | -1.8% (6) | -0.9% (6) |

### Sweep: dell, one thread (ref median ms; others Δ vs ref, runs in brackets)

| case | ref | nt0 | nt8 | nt16 | nt32 | nt64 | nt100000 |
|---|--:|--:|--:|--:|--:|--:|--:|
| higgs-cart-d10 | 12834 (6) | -4.9% (6) | -5.9% (6) | -7.5% (6) | -6.8% (6) | -7.4% (6) | -2.7% (6) |
| higgs-c45-d10 | 12701 (6) | -5.4% (6) | -6.6% (6) | -6.0% (6) | -5.6% (6) | -6.5% (6) | -1.8% (6) |
| higgs-cart-nd | 34411 (6) | -1.4% (6) | -2.5% (6) | -3.9% (6) | -3.5% (6) | -3.9% (6) | -2.2% (6) |
| higgs-c45-nd | 39170 (6) | -3.6% (6) | -3.6% (6) | -4.6% (6) | -5.2% (6) | -4.5% (6) | -0.9% (6) |
| susy-cart-nd | 9697 (6) | -2.3% (6) | -2.9% (6) | -3.2% (6) | -3.4% (6) | -3.9% (6) | -3.6% (6) |
| susy-c45-nd | 7885 (6) | -3.5% (6) | -4.4% (6) | -5.4% (6) | -6.0% (6) | -5.8% (6) | -4.8% (6) |

### Sweep: epyc, 48 threads (ref median ms; others Δ vs ref, runs in brackets)

| case | ref | p0 | p0.5 | p2 | p16 | p100000 |
|---|--:|--:|--:|--:|--:|--:|
| higgs-cart-nd | 794 (3) | -0.5% (3) | -0.3% (3) | -0.7% (3) | +0.8% (3) | +2.5% (3) |
| higgs-c45-nd | 877 (3) | -0.3% (3) | -0.3% (3) | -0.5% (3) | +0.2% (3) | +4.4% (3) |
| susy-c45-nd | 249 (3) | -0.4% (3) | -0.0% (3) | +0.0% (3) | +1.2% (3) | +10.0% (3) |
| ecbdl15m-cart-d10 | 4452 (3) | -1.3% (3) | -0.3% (3) | +0.4% (3) | +0.2% (3) | +30.9% (3) |
| mnist-c45-d10 | 3278 (3) | -0.1% (3) | -0.2% (3) | -0.1% (3) | +0.7% (3) | - |

### Sweep: dell, 48 threads (ref median ms; others Δ vs ref, runs in brackets)

| case | ref | p0 | p0.5 | p2 | p16 | p100000 |
|---|--:|--:|--:|--:|--:|--:|
| higgs-cart-nd | 1266 (6) | -2.2% (6) | -4.5% (6) | -4.0% (6) | -2.3% (6) | +4.3% (6) |
| higgs-c45-nd | 1505 (3) | +0.3% (6) | -1.2% (3) | -0.8% (3) | +0.4% (3) | +11.3% (3) |
| susy-c45-nd | 401 (3) | -0.7% (3) | -2.2% (3) | +1.1% (3) | -1.7% (3) | +11.7% (3) |
| ecbdl15m-cart-d10 | 11037 (3) | +1.0% (3) | -0.6% (3) | -0.5% (3) | +1.3% (3) | +39.6% (3) |
| mnist-c45-d10 | 8582 (3) | -0.4% (3) | -1.5% (3) | +0.0% (3) | -2.9% (3) | +29.4% (3) |

## GPU node (`--hybrid`)

hopper, H100 PCIe 80 GB (GPU 0; all four GPUs were idle at the start of both
jobs, 634 and 635, 16 CPUs `--oversubscribe`): `tests/check.sh` with the CUDA
`./tree` passed, and the `--hybrid` trees of ref and new are byte-identical on
**24 of 24 cases**: SUSY, HIGGS, chess 100M, ECBDL'14 15M, SOREL 4M
(`--handoff-rows 16384`), MNIST8M; CART and C4.5; depth 10 and unlimited
(`data/p17/ab-hopper-hyb-ident*.csv`). The single runs' train times are within
±3% (MNIST C4.5 depth 10) and mostly within ±0.5%. `--hybrid`'s CPU subtrees
run on the pool, whose stores do not change.

