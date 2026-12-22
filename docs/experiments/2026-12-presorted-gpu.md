# Faster GPU kernels for presorted columns (December 2026)

Branch `perf/presorted-gpu`, from 17a41cbe (the reference, "ref"). Five ideas,
each measured on top of the ones kept before it.

| idea | what | verdict |
|---|---|---|
| N1 | tile bound for any number of classes | **kept** (GPU); no effect on the CPU, dropped there |
| M | `markGoesLeft` only on the tiles with rows to mark | **kept** |
| N2 | CART's partition does not count cuts | **kept** |
| N4 | partition loads warp-contiguously, ballots instead of `BlockScan` | dropped |
| N5 | presort launched by a thread of its own during the upload | dropped: SOREL faster on the H100, MNIST8M and ECBDL'14 slower |

## Result: N1 + M + N2 against ref

Train time in ms, median (min-max) of 6 trees each: 2 rounds x `--repeat 3
--repeat-warmup 1`, interleaved in one job, one timing job of mine at a time per node.
e = ECBDL'14 15M, s = SOREL 4M, m = MNIST8M 8.1M, h = HIGGS, cov = covertype;
10 = `--max-depth 10`, else no depth limit; p = `--prune 0.25`; hyb = `--hybrid`,
else `--gpu-only`.

### hopper (H100)

| case | ref | N1 + M + N2 | change | trees | dump |
|---|--:|--:|--:|--:|---|
| cov-c45p | 134 (129-150) | 134 (123-158) | -0.5% | 6/6 | same |
| cov-cart | 79 (73-94) | 79 (72-94) | -0.7% | 6/6 | same |
| e-c4510 | 2569 (2551-2604) | 2532 (2505-2556) | -1.4% | 6/6 | same |
| e-c4510-hyb | 2571 (2542-2625) | 2527 (2425-2564) | -1.7% | 6/6 | same |
| e-cart10 | 2378 (2310-2582) | 2183 (2166-2204) | -8.2% | 6/6 | same |
| e-cart10-hyb | 2559 (2363-2622) | 2183 (2165-2219) | -14.7% | 6/6 | same |
| h-c45-hyb | 700 (690-717) | 696 (686-712) | -0.6% | 6/6 | same |
| h-c4510 | 146 (141-147) | 142 (140-154) | -2.8% | 6/6 | same |
| h-c45p | 1785 (1770-1864) | 1768 (1712-1858) | -0.9% | 6/6 | same |
| h-cart | 1132 (1114-1143) | 1074 (1056-1081) | -5.1% | 6/6 | same |
| h-cart-hyb | 931 (864-974) | 934 (842-997) | +0.3% | 6/6 | same |
| h-cart10 | 126 (123-132) | 112 (111-112) | -11.6% | 6/6 | same |
| m-c4510 | 2016 (1994-2054) | 1914 (1879-1950) | -5.0% | 6/6 | same |
| m-c4510-hyb | 2010 (1870-2067) | 1890 (1839-1904) | -6.0% | 6/6 | same |
| m-cart10 | 1898 (1830-2004) | 1500 (1410-1638) | -21.0% | 6/6 | same |
| m-cart10-hyb | 2014 (1979-2064) | 1587 (1578-1597) | -21.2% | 6/6 | same |
| s-c4510 | 2984 (2888-3016) | 2953 (2786-2987) | -1.0% | 6/6 | same |
| s-c4510-hyb | 2926 (2904-2936) | 2870 (2555-2886) | -1.9% | 6/6 | same |
| s-cart10 | 2504 (2295-2650) | 1986 (1957-2347) | -20.7% | 6/6 | same |
| s-cart10-hyb | 2623 (2523-2642) | 2311 (2306-2323) | -11.9% | 6/6 | same |

### ampere (A100 80 GB)

| case | ref | N1 + M + N2 | change | trees | dump |
|---|--:|--:|--:|--:|---|
| cov-c45p | 169 (166-175) | 167 (164-176) | -0.9% | 6/6 | same |
| cov-cart | 83 (81-88) | 83 (82-88) | +0.4% | 6/6 | same |
| e-c4510 | 4568 (3938-4586) | 4503 (3879-4530) | -1.4% | 6/6 | same |
| e-c4510-hyb | 4563 (3923-4570) | 4505 (3866-4514) | -1.3% | 6/6 | same |
| e-cart10 | 4550 (3916-4563) | 3978 (3339-3989) | -12.6% | 6/6 | same |
| e-cart10-hyb | 4544 (3912-4560) | 3962 (3339-3976) | -12.8% | 6/6 | same |
| h-c45-hyb | 886 (882-888) | 885 (881-890) | -0.0% | 6/6 | same |
| h-c4510 | 196 (195-199) | 194 (194-196) | -1.1% | 6/6 | same |
| h-c45p | 1776 (1770-1782) | 1735 (1727-1748) | -2.3% | 6/6 | same |
| h-cart | 1353 (1349-1362) | 1233 (1229-1237) | -8.8% | 6/6 | same |
| h-cart-hyb | 1177 (1170-1178) | 1152 (1150-1158) | -2.1% | 6/6 | same |
| h-cart10 | 173 (171-174) | 155 (154-158) | -10.4% | 6/6 | same |
| m-c4510 | 2943 (2911-2952) | 2809 (2780-2814) | -4.5% | 6/6 | same |
| m-c4510-hyb | 2923 (2894-2927) | 2791 (2762-2820) | -4.5% | 6/6 | same |
| m-cart10 | 2944 (2911-2974) | 2369 (2340-2390) | -19.5% | 6/6 | same |
| m-cart10-hyb | 2939 (2909-2963) | 2364 (2336-2369) | -19.6% | 6/6 | same |
| s-c4510 | 4885 (4256-4920) | 4846 (4191-4854) | -0.8% | 6/6 | same |
| s-c4510-hyb | 4850 (4198-4858) | 4773 (4142-4801) | -1.6% | 6/6 | same |
| s-cart10 | 4557 (3909-4574) | 4020 (3376-4042) | -11.8% | 6/6 | same |
| s-cart10-hyb | 4522 (3881-4540) | 3986 (3348-3999) | -11.9% | 6/6 | same |

Two things widen the ranges, both the same with and without the change. On the
A100, ECBDL'14 and SOREL trees after the first of a `--repeat` process spend
about 640 ms in `setup allocate` (the first about 15 ms), so 4 of the 6 trees
carry it: on the first trees alone CART goes from 3918 to 3344 ms (ECBDL'14,
-15%) and from 3910 to 3377 ms (SOREL, -14%). On the H100 the upload has a fast
and a slow mode (SOREL 0.76 and 1.04-1.13 s). The kernel times below are not
affected.
C4.5 on ECBDL'14 and SOREL gains 1-2% (the mark kernel), inside the noise.

**Identity** (final binary): 72 of 72 `--dump` hashes equal ref's: prefixes of
covertype, ECBDL'14, MNIST8M, SOREL, HIGGS and SUSY x CART, C4.5, C4.5 with
pruning x depth 10, unlimited x `--gpu-only`, `--hybrid`; and every timed case
above. `tests/check.sh` passes (ampere, 920 checks).

## N1. A tile bound for any number of classes

**What.** `tileBoundKernel` ran for two classes only (corners of the box of left
class counts; K classes have 2^K corners). With `a` the class counts before a
tile and `z` after it, every cut `l` of the tile has a <= l <= z class by class,
and with W the weighted impurity, P the node's, T its counts:

    (P - W(z) - W(T - a)) / n  <=  gain(l)  <=  (P - W(a) - W(T - z)) / n

(`boxGain()` in `split_math.h`, O(K)). The upper bound is the brief's. The lower
one is new here: it gives every tile that has a cut a lower bound, not only the
tiles whose first entry is a cut.

**Why exact.** W never falls when a class count grows. Gini: dW/dc_k =
(1 - p_k)^2 + the sum of the other p_j^2 >= 0. Entropy: log2(n / c_k) >= 0. A
tile is skipped if its upper bound is 1e-8 below a gain that some cut of the
segment (CART: of the node) reaches; that is the rule the two-class bound had.

**Variants** (A100 80 GB, `tileExact`, ms, depth 10, 2 runs each: the median, for
MNIST8M C4.5 the faster one):

| | ref | upper bound only | + lower bound (kept) | lower bound instead of the exact gain of the first cut | ... and no two-class corners |
|---|--:|--:|--:|--:|--:|
| MNIST8M CART | 407 | 178 | **172** | 197 | 197 |
| MNIST8M C4.5 | 389 | 384 | **280** | 281 | 281 |
| HIGGS CART | 8.9 | 8.8 | **8.7** | 16.9 | 20.9 |
| HIGGS C4.5 | 27.0 | 27.0 | **26.3** | 35.5 | 37.3 |

(MNIST8M C4.5's slower runs of the second round, on a node shared with other jobs:
498 ms for "upper bound only", 297 for the kept variant, the others within 1 ms.
Separate runs gave 384 and 280 again.) `tileBound` itself takes
4-10 ms.

**On the CPU** the K-class sweep already skips cuts by a per-row bound
(`maxGainStep`). A second skip, 1x or 3x as long as the first and checked with
`boxGain()`, changed nothing (`--parallel`, 48 threads, whole nodes, 2 rounds x
3 trees, medians in ms, same trees):

| | epyc: main / 1x / 3x | dell2-4: main / 1x / 3x |
|---|--:|--:|
| MNIST8M CART d10 | 2967 / 2978 / 2974 | 6557 / 6509 / 6546 |
| MNIST8M C4.5 d10 | 3098 / 3112 / 3099 | 7392 / 7393 / 7364 |
| covertype CART | 36 / 35 / 35 | 51 / 51 / 50 |
| covertype C4.5 | 51 / 52 / 52 | 80 / 81 / 80 |

So the CPU code is unchanged.

## M. Mark only the tiles that hold rows to mark

`markGoesLeft` launched a block for every tile of the level, and all but those
of the winning columns returned at once. The host knows the winners, so it
lists the tiles that hold rows of the smaller side. The same rows are marked.
The mark part of `perf/gpu-tile-lists`, with the winner's segment taken from
`splitNodes()` instead of searched.

## N2. CART's partition does not count cuts

C4.5 needs the number of cuts ("tries") of every feature for its threshold
cost; CART only whether a tile has one, to skip it. A column is sorted and CART
has no minimum gap, so a tile has an allowed cut exactly if the values at its
first and last allowed position differ (`tileBoundKernel` compares them). The
partition of CART (`partitionKernel<UNITS, false>`) therefore no longer compares
neighbours, no longer publishes and waits for the last value of each side, and
its `TileState` is 8 bytes instead of 40. C4.5 (`<UNITS, true>`) works as before.

A first version kept C4.5's last values in an array of their own: its partition
went from 40 to 48 registers and MNIST8M's from 1247 to 1314 ms, so the state is
one struct per algorithm.

Kernel times, depth 10, `--gpu-only`, ms, ref -> N1 + M + N2 (A100 80 GB:
1 profiled run, HIGGS 2, before the launch bound, which changes no register count
there; H100: median of 2):

| | partition | tileExact | markGoesLeft | tileHistogram | tileBound |
|---|--:|--:|--:|--:|--:|
| A100 ECBDL'14 15M CART | 1876 -> 1364 | 193 -> 190 | 48 -> 1 | 54 -> 47 | 5.4 -> 4.3 |
| A100 ECBDL'14 15M C4.5 | 1913 -> 1914 | 186 -> 180 | 45 -> 1 | 54 -> 54 | 7.8 -> 4.4 |
| A100 SOREL 4M CART | 1831 -> 1361 | 181 -> 177 | 50 -> 0 | 54 -> 47 | 5.4 -> 4.7 |
| A100 SOREL 4M C4.5 | 1902 -> 1911 | 157 -> 154 | 46 -> 0 | 54 -> 54 | 9.0 -> 2.3 |
| A100 MNIST8M CART | 1220 -> 919 | 405 -> 176 | 33 -> 1 | 54 -> 47 | 0.0 -> 3.1 |
| A100 MNIST8M C4.5 | 1247 -> 1247 | 389 -> 284 | 32 -> 0 | 54 -> 55 | 0.0 -> 3.1 |
| A100 HIGGS CART | 66 -> 51 | 8.9 -> 7.9 | 1.8 -> 0.6 | 1.7 -> 1.5 | 0.3 -> 0.4 |
| A100 HIGGS C4.5 | 67 -> 67 | 27 -> 26 | 1.7 -> 0.4 | 1.7 -> 1.7 | 0.5 -> 0.5 |
| H100 MNIST8M CART | 828 -> 658 | 393 -> 166 | 27 -> 0 | 42 -> 36 | 0.0 -> 2.8 |
| H100 MNIST8M C4.5 | 844 -> 840 | 367 -> 266 | 26 -> 0 | 42 -> 42 | 0.0 -> 2.1 |

**Registers.** `partitionKernel<false, ...>` has `__launch_bounds__(256, 6)`: 40
registers for both algorithms on both GPUs, as before. Without the bound the
compiler gave C4.5's 48 on the H100 (partition 924 instead of 840 ms, ref 844),
and moving two lines of C4.5's branch gave both 56 (CART 766 instead of 659 ms).


## N4. Warp-contiguous load and ballots in the partition (dropped)

Each warp loads 256 consecutive entries in steps of 32 and finds the left rows
before each with ballots (as `partitionSmallTile` and the sweep do), instead of
`BLOCK_LOAD_WARP_TRANSPOSE` and `BlockScan`. On top of the first N2, partition
in ms, MNIST8M depth 10 (A100: 1 run, H100: median of 2):

| | N2 | N4 | N4, at least 5 blocks per SM | N4, at least 6 |
|---|--:|--:|--:|--:|
| A100 CART | 921 | 1356 | 1258 | 1155 |
| A100 C4.5 | 1314 | 1672 | 1478 | 1400 |
| H100 CART | 660 | 886 | 782 | 728 |
| H100 C4.5 | 924 | 1102 | 943 | 854 |

(C4.5's N2 column is the first N2, at 48 registers; the kept one takes 1247 ms on the
A100 and 840 ms on the H100, less than every N4.)

Slower in every form. The plain version needs 60-62 registers instead of 40
(4 blocks per SM instead of 6); capping it with a launch bound (5 or 6 blocks
per SM: 48 or 40 registers) wins back only part.

## N5. Presort launches on their own thread (dropped)

The upload's callback launches the presort of every finished column (CUB's radix
sort is many launches) on the thread that also copies into the staging buffers.
N5 moves those launches to a second host thread, which takes whatever columns
are uploaded so far. 3 rounds x 3 trees, ms:

hopper (H100)

| case | N1 + M + N2 | + N5 | change | trees | dump |
|---|--:|--:|--:|--:|---|
| cov-cart10 | 51 (45-62) | 47 (46-50) | -8.0% | 9/9 | same |
| e-cart10 | 1956 (1945-2227) | 2023 (1961-2089) | +3.4% | 9/9 | same |
| h-c4510 | 143 (137-147) | 142 (140-145) | -0.6% | 9/9 | same |
| h-cart10 | 112 (109-125) | 114 (109-124) | +2.2% | 9/9 | same |
| m-cart10 | 1417 (1408-1609) | 1472 (1448-1498) | +3.9% | 9/9 | same |
| s-c4510 | 2924 (2633-2955) | 2640 (2612-2657) | -9.7% | 9/9 | same |
| s-cart10 | 2317 (1960-2367) | 2007 (1985-2089) | -13.4% | 9/9 | same |

ampere (A100 80 GB)

| case | N1 + M + N2 | + N5 | change | trees | dump |
|---|--:|--:|--:|--:|---|
| cov-cart10 | 49 (48-54) | 49 (47-51) | +0.2% | 9/9 | same |
| e-cart10 | 3976 (3338-3996) | 3979 (3340-4001) | +0.1% | 9/9 | same |
| h-c4510 | 195 (193-198) | 195 (193-196) | -0.1% | 9/9 | same |
| h-cart10 | 155 (154-162) | 155 (154-157) | +0.0% | 9/9 | same |
| m-cart10 | 2369 (2342-2374) | 2371 (2343-2406) | +0.1% | 9/9 | same |
| s-c4510 | 4826 (4194-4848) | 4840 (4196-4858) | +0.3% | 9/9 | same |
| s-cart10 | 4023 (3378-4039) | 4024 (3378-4048) | +0.0% | 9/9 | same |

On the H100 it keeps SOREL (2,381 short columns, two per 32 MB chunk) out of the
upload's slow mode: over 11 profiled rounds of a depth-2 tree, 7 uploads took
1.08-1.16 s without it, and none more than 0.84 s with it. But MNIST8M and
ECBDL'14 (one column or less per chunk) are 3-4% slower, and the A100 does not
change. The rule was "nothing slower", so it is not in the branch.

**Open:** SOREL's slow uploads on the H100 (about 0.3 s of 2.3 s) are worth a
look of their own; the launches of the presort are part of the cause.

## Not done

- The tile list for `tileExact` (`perf/gpu-tile-lists`) is not included, as
  the brief asked. With N1 more tiles are skipped, so it may gain more on
  MNIST8M than it did against ref: measure it again on top of this branch.
- The 640 ms of `setup allocate` in repeated trees on the A100 (above) were not
  looked into; ref has them too.
- No runs on chess, on full ECBDL'14 or on full SOREL.

Raw data: `data/presorted-gpu/`.

