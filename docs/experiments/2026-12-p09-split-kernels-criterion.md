# Proposal 9: GPU split kernels specialised by criterion and for two classes (December 2026)

PROPOSALS.MD #9. Branch `t3/gpu-split-kernels-criterion`, against main 8060d41b
(`ref`). Measured on mordor3's ampere, A100-PCIE-40GB (GPU 2), `-c 16
--oversubscribe`. The 80 GB GPUs on hopper and ampere were held by another
user's jobs, so there are **no H100 numbers** and the timing ran on prefixes
that fit 40 GB (see "Not measured").

## What changed

Three steps, measured separately (builds `s1`, `s2`, `s3`), then a fix (`s4`,
the branch head 4a8b096e):

1. **Criterion as a template parameter** (3df89575). `tileBoundKernel`,
   `tileExactKernel` and `tileExactSmallKernel` get one instance per
   criterion. CART's cut test becomes a float compare `lower < upper`, which
   equals `isCut()`'s double compare with a gap of 0. The grower throws if
   Gini ever comes with a nonzero gap (or entropy with none). Today
   `SplitRules` ties both to the algorithm.
2. **Two classes count only class 1** (dc1905c5). In `loadTile`/`sweepTile`,
   `MAXK == 2` takes one ballot and keeps one counter per step. Class 0's left
   count is `position - left[1]`: every entry before a valid cut is class 0
   or 1, and the counts start at `tilePrefix`, which sums to the tile's start.
3. **`tileBoundKernel` returns early for a tile with `tileTries == 0`**
   (ba7df5a2). It does this for both criteria, not only C4.5. `tileExact`
   already skips such a tile, and the one cut `tileBound` scores (the tile's
   first) is counted in `tileTries` whenever it is allowed. So the segment's
   lower bound stays the same. `tileTries` is valid at that point: it comes
   from `tileHistogram` or from the previous level's partition, which counts
   with the same rule.
4. **Fix: runtime criterion for more than two classes** (4a8b096e). Step 1
   cost the multi-class Gini kernels registers, so only the two-class kernels
   keep the fixed criterion (`KernelCriterion::{Runtime, Gini, Entropy}`).
   The multi-class kernels are main's code again.

## Registers (`cuobjdump --dump-resource-usage`, 256 threads a block)

| kernel | sm_80 ref | sm_80 s1 | s2 | s3 = s4 | sm_90 ref | sm_90 s1 | s2 | s3 = s4 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| tileExactKernel<2> Gini | 64 | 60 | 58 | 58 | 62 | 58 | 58 | 58 |
| tileExactKernel<2> entropy | 64 | 56 | 54 | 54 | 62 | 56 | 54 | 54 |
| tileExactSmallKernel<2> Gini | 68 | 64 | 64 | 64 | 64 | 64 | 64 | 64 |
| tileExactSmallKernel<2> entropy | 68 | 58 | 56 | 56 | 64 | 60 | 58 | 58 |
| tileBoundKernel Gini | 48 | 56 | 56 | 54 | 50 | 56 | 56 | 54 |
| tileBoundKernel entropy | 48 | 48 | 48 | 48 | 50 | 48 | 48 | 48 |
| tileExactKernel<10> Gini (MNIST8M CART) | 64 | **73** | 73 | 73 → s4: 64 | 64 | **78** | 78 | 78 → s4: 64 |

For two classes no kernel crosses an occupancy step: 64 registers or fewer
still fit 4 blocks per SM, and 5 blocks would need 51 or fewer. The gain is
fewer instructions, not occupancy. In s1–s3 the multi-class Gini kernels
grew: `<10>` went from 64 to 73/78 registers, which is 3 blocks per SM
instead of 4 (MNIST8M CART); `<8>` went 68 → 72 and `<7>` 64 → 69. That is
the occupancy loss `docs/PERFORMANCE.md` warns about, so s4 keeps the runtime
criterion above two classes. In s4, all 28 multi-class tileExact and
tileExactSmall instances have exactly ref's register counts on sm_80 and
sm_90. Full list: `data/p09/regs.txt`.

Build cost (`gpu_grower.o` on hopper, 16 CPUs): ref 72.1 s and 11.9 MB
`./tree`. s1–s3 took 94 s and 16.5 MB (every MAXK times two criteria). s4
takes 73.5 s and 12.3 MB.

## Tree identity

All `--dump` SHA-256 equal to ref's, in every run:

* `tests/check.sh` with s4's `./tree` on ampere (all backends incl. hybrid and GPU-only): pass.
* A/B runs (every run's SHA): HIGGS and SUSY, `--gpu-only` and `--hybrid`, CART and C4.5, `-d 10` and
  unlimited, for s1, s2, s3 and s4 (15 runs each); ECBDL'14 first 6M rows and SOREL first 1.6M rows,
  the same 8 settings, s4 (3 runs each).
* Identity runs: MNIST8M first 5M rows (10 classes: the multi-class path), chess 100M, the same 8
  settings each, s4.
* Full-size ECBDL'14 15M, SOREL 4M and MNIST8M (`--rows 15000000` / `4000000` of the parents' `train.f32`,
  MNIST8M whole), the same 8 settings each, s4 vs ref, on an A100 80 GB that became free (ampere GPU 0,
  job 583, hybrid at ampere's swept `--handoff-rows`): all 48 trees equal
  (`data/p09/times-ident-full.csv`). These are single runs without warm-up, so their times are not an A/B.
  One of them, MNIST8M CART d10 GPU-only, took 3265 → 3793 ms. The difference is all in the host→GPU
  upload (1301 → 1767 ms), which this change does not touch, and the multi-class kernels are main's
  code, with identical register counts.

## Timing: train ms, ampere A100 40 GB, ref vs s4

`bench/tools/cluster/ab.sh`, interleaved, order rotating per round. HIGGS and
SUSY: 5 rounds × 3 trees. The prefixes: 3 rounds × 1 tree. Hybrid at
ampere's swept `--handoff-rows` (HIGGS 1024, SUSY 1024 at depth 10). The
prefixes and SUSY unlimited use the default formula. Median (min–max).

| case | mode | ref ms (min-max) | new ms (min-max) | delta | runs |
|---|---|--:|--:|--:|--:|
| ecbdl_6m-c45-d10 | GPU-only | 1901 (1871-1909) | 1843 (1821-1862) | -3.0% | 3 |
| ecbdl_6m-c45-d10 | hybrid | 1927 (1917-1999) | 1953 (1930-1979) | +1.3% | 3 |
| ecbdl_6m-c45-nodepth | GPU-only | 15281 (15262-15319) | 15036 (14968-15074) | -1.6% | 3 |
| ecbdl_6m-c45-nodepth | hybrid | 11847 (11805-11980) | 11750 (11732-11804) | -0.8% | 3 |
| ecbdl_6m-cart-d10 | GPU-only | 1885 (1836-1893) | 1864 (1846-1949) | -1.1% | 3 |
| ecbdl_6m-cart-d10 | hybrid | 1948 (1909-2086) | 1954 (1954-2021) | +0.3% | 3 |
| ecbdl_6m-cart-nodepth | GPU-only | 9658 (9510-9732) | 9308 (9212-9533) | -3.6% | 3 |
| ecbdl_6m-cart-nodepth | hybrid | 12112 (11864-12177) | 12009 (11890-12253) | -0.9% | 3 |
| higgs-c45-d10 | GPU-only | 328 (310-348) | 324 (293-364) | -1.1% | 15 |
| higgs-c45-d10 | hybrid | 428 (406-467) | 435 (408-492) | +1.6% | 15 |
| higgs-c45-nodepth | GPU-only | 1592 (1547-1686) | 1565 (1522-1781) | -1.7% | 15 |
| higgs-c45-nodepth | hybrid | 1453 (1369-1513) | 1463 (1406-1576) | +0.7% | 15 |
| higgs-cart-d10 | GPU-only | 290 (268-315) | 292 (268-339) | +0.5% | 15 |
| higgs-cart-d10 | hybrid | 404 (377-419) | 394 (382-432) | -2.5% | 15 |
| higgs-cart-nodepth | GPU-only | 1672 (1559-1846) | 1566 (1514-1771) | -6.4% | 15 |
| higgs-cart-nodepth | hybrid | 1888 (1848-1960) | 1879 (1836-2040) | -0.5% | 15 |
| sorel_1600k-c45-d10 | GPU-only | 2113 (2107-2125) | 2120 (2118-2124) | +0.3% | 3 |
| sorel_1600k-c45-d10 | hybrid | 2218 (2190-2220) | 2208 (2181-2214) | -0.5% | 3 |
| sorel_1600k-c45-nodepth | GPU-only | 30073 (29979-30353) | 29905 (29860-30198) | -0.6% | 3 |
| sorel_1600k-c45-nodepth | hybrid | 27822 (27787-27930) | 27913 (27774-27952) | +0.3% | 3 |
| sorel_1600k-cart-d10 | GPU-only | 1927 (1896-1940) | 1919 (1843-1954) | -0.4% | 3 |
| sorel_1600k-cart-d10 | hybrid | 1995 (1989-2044) | 1988 (1988-2015) | -0.4% | 3 |
| sorel_1600k-cart-nodepth | GPU-only | 11909 (11888-12044) | 11729 (11714-11747) | -1.5% | 3 |
| sorel_1600k-cart-nodepth | hybrid | 25002 (24754-25087) | 24659 (24538-24742) | -1.4% | 3 |
| susy-c45-d10 | GPU-only | 172 (167-195) | 170 (164-175) | -1.1% | 15 |
| susy-c45-d10 | hybrid | 283 (275-306) | 284 (276-296) | +0.6% | 15 |
| susy-c45-nodepth | GPU-only | 300 (284-314) | 301 (276-364) | +0.3% | 15 |
| susy-c45-nodepth | hybrid | 385 (375-409) | 388 (368-408) | +0.7% | 15 |
| susy-cart-d10 | GPU-only | 149 (145-163) | 151 (143-160) | +1.3% | 15 |
| susy-cart-d10 | hybrid | 266 (255-283) | 266 (255-279) | -0.1% | 15 |
| susy-cart-nodepth | GPU-only | 688 (671-738) | 683 (657-702) | -0.7% | 15 |
| susy-cart-nodepth | hybrid | 689 (675-721) | 694 (676-797) | +0.8% | 15 |

The steps s1, s2 and s3 on HIGGS and SUSY (`data/p09/times-small.csv`) are
within the same noise as s4: every median within ±4% of ref, and their
min–max ranges overlap. The train time does not separate the steps. Only
the kernel times below do.

### Where it comes from: the three kernels' GPU time (`--profile`)

GPU time summed over a training run. Prefixes: 1 profiled run. HIGGS and SUSY:
median of 2. Full table: `data/p09/kernels.md`.

| case | mode | ref ms | s4 ms | delta | of which tileBound ref → s4 |
|---|---|--:|--:|--:|--:|
| ecbdl_6m CART d10 | GPU-only | 101.0 | 93.8 | -7.1% | 2.6 → 1.1 |
| ecbdl_6m CART unlimited | GPU-only | 1785 | 1512 | -15.3% | 12.2 → 9.5 |
| ecbdl_6m CART unlimited | hybrid | 788 | 690 | -12.5% | 9.5 → 6.7 |
| ecbdl_6m C4.5 d10 | GPU-only | 92.4 | 88.3 | -4.4% | 3.2 → 1.8 |
| ecbdl_6m C4.5 unlimited | GPU-only | 2526 | 2301 | -8.9% | 31.2 → 24.4 |
| sorel_1600k CART d10 | GPU-only | 96.3 | 90.4 | -6.1% | 2.7 → 1.4 |
| sorel_1600k CART unlimited | GPU-only | 1334 | 1208 | -9.5% | 23.6 → 14.7 |
| sorel_1600k C4.5 d10 | GPU-only | 77.0 | 73.2 | -4.8% | 3.7 → 1.0 |
| sorel_1600k C4.5 unlimited | GPU-only | 2373 | 2262 | -4.7% | 88.7 → 31.6 |
| sorel_1600k C4.5 unlimited | hybrid | 1968 | 1895 | -3.7% | 89.2 → 32.2 |
| HIGGS CART unlimited | GPU-only | 288 | 237 | -17.7% | 2.6 → 2.4 |
| SUSY C4.5 unlimited | GPU-only | 46.5 | 34.6 | -25.6% | 1.3 → 1.0 |

The kernel savings match the train-time differences where those rise above
the noise. ECBDL 6M CART unlimited, GPU-only: kernels −273 ms, train −350
ms. SOREL 1.6M CART unlimited: −126 ms against −180 ms. But the split kernels
are only 1–15% of a GPU build: the GPU setup, the partition and the hand-off
take the rest. So a 5–15% kernel gain shows as 0–4% in train time.

Per step (HIGGS and SUSY profiles, 2 runs each, noisy: s3 and s4 run the
same two-class code yet differ by up to ±10%):

* **Step 1** (criterion) gives most of the exact-sweep gain: tileExact
  −10 to −30% on HIGGS and SUSY GPU-only (HIGGS CART unlimited 288 → 244
  ms).
* **Step 2** (class 1 only) adds a few percent more (HIGGS C4.5 d10 31.4 →
  26.4 ms, HIGGS CART d10 10.0 → 9.1 ms).
* **Step 3** (tileBound early return): the tileBound time falls in steps 1–3
  on the prefixes. With many tiles without a cut it falls the most: SOREL
  C4.5 unlimited, 89 → 32 ms.

All three steps help or are neutral in the kernels, and none adds registers
where it matters, so all three are kept.

## Memory

Peak RSS (`rusage`, one run per case, depth 10, ref vs s4): all within
±0.2% (`data/p09/rss.md`; e.g. ECBDL 6M 14.84 vs 14.84 GiB, MNIST8M 5M 15.37
vs 15.37 GiB). The `--profile` host↔device byte counts are equal in every
case. GPU memory: no allocation changed. The only new kernel argument
(`tileTries` for `tileBoundKernel`) is an existing buffer, so VRAM is
unchanged by construction. The profile JSON has no VRAM figure to confirm it
by measurement.

## Not measured

* **H100 (hopper):** all four 80 GB H100s were busy with another user's jobs for the whole experiment.
* **Full-size ECBDL 15M and SOREL 4M timing:** need an 80 GB card. Timing ran on the 6M and 1.6M prefixes
  instead. Identity ran on the full sets once an A100 80 GB became free (above).
* GPU 3 (the other 40 GB A100) was idle during the A/B, apart from a short use by another job (under
  0.5 GB) during the profile step. The node's CPUs were shared with other jobs (`--oversubscribe`).

## Verdict

Merge, with low expectations. The two-class split kernels lose 4–10
registers. Their GPU time is 3.7–18% lower on every larger case, and tileBound
up to 64% lower. Trees, RSS and VRAM are unchanged. But the kernels are a
small part of a training run, so train time improves 0–4% on GPU-only
(HIGGS CART unlimited −6%) and stays within noise on hybrid. Keep the
runtime criterion for more than two classes (s4): fixing it there costs
MNIST8M's CART kernel an occupancy step.
