# Proposal 7: partition blocks read each row's flag once (December 2026)

**Verdict: merge.** The change keeps every tree byte-identical. On dell it makes the
big chess sets 4–11% faster (the partition's thread-seconds fall by 18–23%). On epyc
it is neutral on chess, and it changes nothing on HIGGS, ECBDL'14 or the other wide
sets. Peak RSS does not change.

Branch `t3/partition-block-flags-once`, binaries b9a9792f4738 (new) vs main 8060d41b
(`ref`, `~/jobs/proposals/ref`), both built by `bench/tools/cluster/build.sh` on hopper.
CPU runs use `tree_cpu`: `./tree` does not start on the CPU nodes, which lack
libcudart.

## What changed

`partitionInBlocks()` (`src/build/cpu_builder.cpp`) moves the columns of a big node
(≥ 2^20 rows, few columns or few free slots) in blocks of 16,384 entries. Each block
first counts its left rows, then `moveRows()` writes them. Before this change, both
passes looked up each row's flag in the thread's `leftBits` bitmap. That bitmap is
indexed by row id: `rows / 8` bytes (250 MB on chess 2B), read at random.

Now the counting pass stores the block's flags in a 2 KiB stack bitmap. It counts
`mine` inline: `std::popcount` compiles to a libgcc call without `-mpopcnt`, which
the build does not use. The move then reads the flags in order from the stack bitmap.
`moveRows()` takes the flag source as a callable (block index, entry word), and
`partitionFeatureOutOfPlace()` passes the old `leftBit()` lookup. The `Keep::Left` and
`Keep::Right` paths and the non-temporal stores are unchanged.

**Other partition paths:**
* The fused partition + sweep (`partitionAndSweep()`), the single-column out-of-place
  move (`partitionFeatureOutOfPlace()`) and the in-place `partitionFeature()` already
  read each flag once per column entry, so the idea does not apply to them.
* `--serial`/`--optimized` never partitions in blocks (that needs the pool). It only
  goes through the refactored `moveRows()` for multi-class out-of-place nodes, with
  the same lookup as before.
* The hybrid's CPU part grows nodes below `--handoff-rows` (≤ 16,384). Those nodes
  are never out of place (≥ 32,768) or blocked (≥ 2^20), so it runs none of the
  changed code. `--gpu-only` has no CPU partition.
* Which datasets take the blocked path at all: on 48 threads, only nodes with
  ≤ 6 columns to move, or with fewer free slots than the columns to move, are
  blocked. In practice that is **chess** (2 features). HIGGS (28 features), SUSY,
  MNIST8M, ECBDL'14 and SOREL have enough spare slots (`spareSlots()`) and keep the
  fused per-column path. Their numbers below are no-regression controls.

## Tree identity

* `--dump` SHA-256 of `ref` vs `new`, `--parallel` (48 threads): chess 100M, 500M,
  1B, 2B, SUSY, HIGGS, MNIST8M, ECBDL'14 15M and SOREL 4M. Each with CART and C4.5,
  at depth 10 and unlimited (`-d -1`). That is 36 cases.
* `--optimized` (serial): SUSY and HIGGS × CART/C4.5 × depth 10/unlimited, chess 100M
  CART/C4.5 depth 10, and MNIST8M CART depth 10 (this one exercises the refactored
  `moveRows()` on multi-class data). That is 11 cases.
* Nodes: dell3 (512 GB) ran the chess sets, SUSY, HIGGS and the serial cases; epyc1
  ran MNIST8M, ECBDL'14 15M and SOREL 4M.

**All 47 cases are identical.** The A/B timing runs below also record each tree's
SHA, and every one of them matched as well.

`tests/check.sh` passed with `TREE_BIN=tree_cpu` on dell3 and with `./tree` on ampere
(A100 40 GB, GPU 2, idle): "All backends match the golden trees".

Single runs from the identity jobs (one process each, ref first, so the times are
indicative only), with peak RSS from `rusage`:

| case | ref train s | new train s | ref peak GiB | new peak GiB | tree |
|---|--:|--:|--:|--:|---|
| par-cart-d10-chess_100m | 0.4431 | 0.6927 | 4.1 | 4.1 | same f15d2c5d940b4350 |
| par-cart-nodepth-chess_100m | 0.5133 | 0.5698 | 4.1 | 4.1 | same f15d2c5d940b4350 |
| par-c45-d10-chess_100m | 0.4518 | 0.6456 | 4.1 | 4.1 | same 8dd00c86f12b3999 |
| par-c45-nodepth-chess_100m | 0.5491 | 0.6405 | 4.1 | 4.1 | same 8dd00c86f12b3999 |
| par-cart-d10-chess_500m | 1.9172 | 2.0175 | 20.3 | 20.3 | same 9dcf180e82499f77 |
| par-cart-nodepth-chess_500m | 2.0853 | 1.8689 | 20.3 | 20.3 | same 9dcf180e82499f77 |
| par-c45-d10-chess_500m | 2.4941 | 2.375 | 20.3 | 20.3 | same 129af62df29b6197 |
| par-c45-nodepth-chess_500m | 2.3651 | 2.1081 | 20.3 | 20.3 | same 129af62df29b6197 |
| par-cart-d10-chess_1b | 4.7087 | 4.1148 | 40.5 | 40.5 | same 56bb1724556db415 |
| par-cart-nodepth-chess_1b | 4.391 | 3.9792 | 40.6 | 40.5 | same 56bb1724556db415 |
| par-c45-d10-chess_1b | 5.285 | 5.0117 | 40.6 | 40.5 | same 927b90dc84a0b268 |
| par-c45-nodepth-chess_1b | 5.2024 | 4.4031 | 40.5 | 40.4 | same 927b90dc84a0b268 |
| par-cart-d10-chess_2b | 8.9155 | 8.4458 | 80.7 | 81.0 | same 1ce88f9fba818baf |
| par-cart-nodepth-chess_2b | 8.7439 | 8.2736 | 80.7 | 80.7 | same 1ce88f9fba818baf |
| par-c45-d10-chess_2b | 10.0512 | 8.8003 | 80.9 | 80.9 | same bc7490f06f24de30 |
| par-c45-nodepth-chess_2b | 10.6719 | 9.8664 | 81.0 | 80.9 | same bc7490f06f24de30 |
| par-cart-d10-susy | 0.2426 | 0.2984 | 1.6 | 1.6 | same b4b927530b8265bb |
| par-cart-nodepth-susy | 0.4494 | 0.4156 | 1.7 | 1.7 | same 285446957b7e4cf2 |
| par-c45-d10-susy | 0.343 | 0.3057 | 1.7 | 1.7 | same c4948bc23841a3fc |
| par-c45-nodepth-susy | 0.4584 | 0.4719 | 1.7 | 1.7 | same e46838ef85f55927 |
| par-cart-d10-higgs | 0.5975 | 0.6026 | 5.6 | 5.6 | same 4c01bec85a4914cd |
| par-cart-nodepth-higgs | 1.2541 | 1.3533 | 5.9 | 5.9 | same e3e0109b140f3f20 |
| par-c45-d10-higgs | 0.7321 | 0.7704 | 5.7 | 5.7 | same 0978d478e2f50bb7 |
| par-c45-nodepth-higgs | 1.5421 | 1.562 | 5.9 | 5.9 | same 56e2ccaf256795bc |
| ser-cart-d10-susy | 3.9722 | 5.2801 | 1.0 | 1.0 | same b4b927530b8265bb |
| ser-cart-nodepth-susy | 9.6201 | 9.5682 | 1.1 | 1.1 | same 285446957b7e4cf2 |
| ser-c45-d10-susy | 5.118 | 4.8255 | 1.1 | 1.1 | same c4948bc23841a3fc |
| ser-c45-nodepth-susy | 8.4778 | 8.5288 | 1.1 | 1.1 | same e46838ef85f55927 |
| ser-cart-d10-higgs | 14.8935 | 14.1216 | 3.5 | 3.5 | same 4c01bec85a4914cd |
| ser-cart-nodepth-higgs | 36.0774 | 35.4712 | 3.7 | 3.7 | same e3e0109b140f3f20 |
| ser-c45-d10-higgs | 14.6229 | 13.6254 | 3.5 | 3.5 | same 0978d478e2f50bb7 |
| ser-c45-nodepth-higgs | 40.2756 | 42.7279 | 3.7 | 3.7 | same 56e2ccaf256795bc |
| ser-cart-d10-chess_100m | 5.8329 | 5.5352 | 3.9 | 3.9 | same f15d2c5d940b4350 |
| ser-c45-d10-chess_100m | 4.8755 | 6.4654 | 3.9 | 3.9 | same 8dd00c86f12b3999 |
| ser-cart-d10-mnist8m | 205.172 | 206.717 | 71.1 | 71.1 | same 68704f653e0057e6 |
| par-cart-d10-mnist8m | 3.4245 | 3.7338 | 74.0 | 74.0 | same 68704f653e0057e6 |
| par-cart-nodepth-mnist8m | 14.9662 | 14.4965 | 74.1 | 74.1 | same d758bda6420b23c3 |
| par-c45-d10-mnist8m | 3.5692 | 3.3583 | 74.0 | 74.0 | same 5638c03fef59ad96 |
| par-c45-nodepth-mnist8m | 17.4968 | 18.2192 | 74.1 | 74.1 | same 3b450cfaf5634372 |
| par-cart-d10-ecbdl_15m | 4.5795 | 4.4326 | 111.4 | 111.4 | same fe35c128be1549b4 |
| par-cart-nodepth-ecbdl_15m | 22.8201 | 22.7627 | 111.5 | 111.5 | same 410cfa27463d21c1 |
| par-c45-d10-ecbdl_15m | 4.7948 | 4.8186 | 111.4 | 111.4 | same 5ca577a6f04e134e |
| par-c45-nodepth-ecbdl_15m | 43.5731 | 43.7206 | 111.5 | 111.5 | same 9aedb6ce1f588fc9 |
| par-cart-d10-sorel_4m | 5.1523 | 4.9241 | 108.4 | 108.3 | same b414ee6d9a5e1ab8 |
| par-cart-nodepth-sorel_4m | 47.4219 | 47.4267 | 108.4 | 108.4 | same 1345e05c257d39ee |
| par-c45-d10-sorel_4m | 5.1508 | 4.9262 | 112.3 | 112.2 | same 089479c66f0ad680 |
| par-c45-nodepth-sorel_4m | 109.576 | 108.868 | 112.3 | 112.3 | same b843d4fc0f5e5149 |

The chess 100M single runs looked slower in `new` (4 of 4). The interleaved A/B
below (21 runs each on two nodes) shows that this was noise or an order effect.

## Timing

`bench/tools/cluster/ab.sh` was used: interleaved, with the order rotating each
round, `--parallel` on 48 threads, whole nodes (`--exclusive`). Each round runs 3
trees per process (`--repeat 3`, with the 5 s warm-up). The big sets ran 5 rounds
(15 trees per variant per case), then 2 more rounds with `--profile`. All cases use
depth 10; chess reaches depth 4, so its depth-10 tree is the full tree. Train time is
in ms. Peak RSS is `peak after training` from the last tree of each process.

### Big sets (job 552 on epyc1, job 548 on dell3)
#### epyc1

| case | ref ms | new ms | delta % | runs | ref min-max | new min-max | peak RSS ref / new MiB |
|---|--:|--:|--:|--:|--:|--:|--:|
| cart-chess_500m | 816 | 790 | -3.2 | 15/15 | 765-31890 | 750-832 | 20834 / 20797 |
| cart-chess_2b | 3308 | 3318 | +0.3 | 15/15 | 3219-3412 | 3222-3724 | 82890 / 82888 |
| cart-higgs | 304 | 304 | -0.2 | 15/15 | 296-321 | 295-326 | 5778 / 5778 |
| cart-ecbdl_15m | 4464 | 4464 | +0.0 | 15/15 | 4414-4598 | 4397-4571 | 114087 / 114087 |
| c45-chess_500m | 1018 | 1006 | -1.2 | 15/15 | 869-1144 | 846-1288 | 20791 / 20794 |
| c45-chess_2b | 4122 | 3871 | -6.1 | 15/15 | 3610-4323 | 3552-4372 | 82889 / 82890 |
| c45-higgs | 343 | 344 | +0.5 | 15/15 | 327-394 | 334-365 | 5807 / 5807 |
| c45-ecbdl_15m | 4736 | 4717 | -0.4 | 15/15 | 4597-4923 | 4645-4804 | 114070 / 114070 |

epyc1 --profile thread-seconds (mean of 2 runs):

| case | ref train s | new train s | ref partition | new partition | ref partition_sweep | new partition_sweep | ref sweep | new sweep |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| c45-chess_2b | 4.42 | 3.79 | 80.43 | 79.46 | 0.00 | 0.00 | 22.16 | 24.28 |
| c45-chess_500m | 1.02 | 1.07 | 17.63 | 18.68 | 0.00 | 0.00 | 5.50 | 5.63 |
| c45-ecbdl_15m | 4.72 | 4.85 | 0.85 | 0.83 | 125.90 | 127.57 | 33.34 | 33.03 |
| c45-higgs | 0.39 | 0.39 | 0.09 | 0.09 | 4.79 | 4.94 | 3.09 | 3.01 |
| cart-chess_2b | 3.43 | 3.50 | 78.89 | 79.95 | 0.00 | 0.00 | 17.51 | 19.59 |
| cart-chess_500m | 0.98 | 0.90 | 22.01 | 18.98 | 0.00 | 0.00 | 5.91 | 5.64 |
| cart-ecbdl_15m | 4.55 | 4.69 | 1.98 | 2.05 | 134.40 | 134.45 | 32.88 | 32.59 |
| cart-higgs | 0.33 | 0.36 | 0.13 | 0.13 | 5.07 | 5.20 | 3.09 | 3.19 |

#### dell3

| case | ref ms | new ms | delta % | runs | ref min-max | new min-max | peak RSS ref / new MiB |
|---|--:|--:|--:|--:|--:|--:|--:|
| cart-chess_500m | 2059 | 1960 | -4.8 | 15/15 | 1936-2257 | 1756-2216 | 20799 / 20801 |
| cart-chess_2b | 8914 | 7954 | -10.8 | 15/15 | 8537-9754 | 7718-8792 | 82891 / 82891 |
| cart-higgs | 603 | 608 | +0.9 | 15/15 | 573-637 | 566-631 | 5778 / 5779 |
| cart-ecbdl_15m | 11123 | 11088 | -0.3 | 15/15 | 10939-11399 | 10929-11550 | 114088 / 114088 |
| c45-chess_500m | 2372 | 2267 | -4.4 | 15/15 | 2034-2686 | 2003-2654 | 20802 / 20800 |
| c45-chess_2b | 9933 | 9515 | -4.2 | 15/15 | 9204-10669 | 8704-10794 | 82891 / 82892 |
| c45-higgs | 725 | 742 | +2.4 | 15/15 | 696-775 | 710-778 | 5805 / 5804 |
| c45-ecbdl_15m | 13252 | 13356 | +0.8 | 15/15 | 13036-13584 | 12771-13863 | 114072 / 114065 |

dell3 --profile thread-seconds (mean of 2 runs):

| case | ref train s | new train s | ref partition | new partition | ref partition_sweep | new partition_sweep | ref sweep | new sweep |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| c45-chess_2b | 10.18 | 9.35 | 182.96 | 141.93 | 0.00 | 0.00 | 64.38 | 61.61 |
| c45-chess_500m | 2.38 | 2.23 | 32.16 | 25.62 | 0.00 | 0.00 | 19.14 | 16.70 |
| c45-ecbdl_15m | 13.17 | 13.28 | 2.00 | 2.02 | 350.02 | 350.99 | 62.44 | 62.33 |
| c45-higgs | 0.79 | 0.83 | 0.15 | 0.15 | 11.30 | 12.18 | 5.74 | 5.86 |
| cart-chess_2b | 8.84 | 8.37 | 177.73 | 144.00 | 0.00 | 0.00 | 58.67 | 59.56 |
| cart-chess_500m | 2.10 | 1.84 | 32.28 | 26.32 | 0.00 | 0.00 | 17.40 | 14.82 |
| cart-ecbdl_15m | 11.17 | 11.16 | 4.56 | 4.47 | 351.08 | 349.80 | 60.06 | 60.11 |
| cart-higgs | 0.72 | 0.65 | 0.30 | 0.27 | 12.95 | 11.66 | 5.89 | 5.30 |

### Chess 10M and 100M (job 574 on epyc1, job 571 on dell2; 7 rounds × 3)
#### epyc1-small

| case | ref ms | new ms | delta % | runs | ref min-max | new min-max | peak RSS ref / new MiB |
|---|--:|--:|--:|--:|--:|--:|--:|
| cart-chess_10m | 29 | 34 | +17.3 | 21/21 | 26-45 | 26-65 | 433 / 434 |
| cart-chess_100m | 159 | 131 | -17.9 | 21/21 | 118-228 | 120-216 | 4248 / 4248 |
| c45-chess_10m | 39 | 41 | +4.6 | 21/21 | 29-70 | 29-66 | 434 / 434 |
| c45-chess_100m | 188 | 212 | +12.7 | 21/21 | 142-258 | 141-326 | 4243 / 4245 |

epyc1-small --profile thread-seconds (mean of 2 runs):

| case | ref train s | new train s | ref partition | new partition | ref partition_sweep | new partition_sweep | ref sweep | new sweep |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| c45-chess_100m | 0.35 | 0.32 | 6.36 | 6.49 | 0.00 | 0.00 | 2.83 | 1.67 |
| c45-chess_10m | 0.06 | 0.06 | 0.84 | 1.17 | 0.00 | 0.00 | 0.29 | 0.23 |
| cart-chess_100m | 0.38 | 0.27 | 7.45 | 5.30 | 0.00 | 0.00 | 4.55 | 2.06 |
| cart-chess_10m | 0.05 | 0.05 | 0.90 | 0.83 | 0.00 | 0.00 | 0.07 | 0.13 |

#### dell2-small

| case | ref ms | new ms | delta % | runs | ref min-max | new min-max | peak RSS ref / new MiB |
|---|--:|--:|--:|--:|--:|--:|--:|
| cart-chess_10m | 62 | 63 | +0.6 | 21/21 | 54-72 | 55-85 | 433 / 434 |
| cart-chess_100m | 364 | 377 | +3.6 | 21/21 | 333-462 | 319-453 | 4244 / 4243 |
| c45-chess_10m | 70 | 70 | -0.7 | 21/21 | 60-84 | 61-91 | 434 / 434 |
| c45-chess_100m | 424 | 412 | -3.0 | 21/21 | 366-486 | 359-510 | 4250 / 4249 |

dell2-small --profile thread-seconds (mean of 2 runs):

| case | ref train s | new train s | ref partition | new partition | ref partition_sweep | new partition_sweep | ref sweep | new sweep |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| c45-chess_100m | 0.51 | 0.53 | 6.27 | 6.06 | 0.00 | 0.00 | 4.68 | 5.57 |
| c45-chess_10m | 0.10 | 0.10 | 0.72 | 1.03 | 0.00 | 0.00 | 0.88 | 0.88 |
| cart-chess_100m | 0.46 | 0.44 | 6.23 | 5.63 | 0.00 | 0.00 | 5.51 | 4.91 |
| cart-chess_10m | 0.09 | 0.08 | 1.07 | 1.03 | 0.00 | 0.00 | 0.85 | 0.49 |

## Reading

* **dell (Xeon 6542Y, 8 memory channels in use):**
  * Chess 2B: CART −10.8%, C4.5 −4.2%. Chess 500M: −4.8% and −4.4%. In the
    profiles, `partition` falls from 178–183 to 142–144 thread-seconds on chess 2B
    and from 32 to 26 on chess 500M, which is about the share of the second
    `leftBits` lookups.
  * Chess 100M and 10M are within noise (±4%, sub-second builds).
* **epyc (EPYC 9255):**
  * Chess 500M CART −3.2% and C4.5 −1.2%. Chess 2B CART +0.3% and C4.5 −6.1%.
  * The C4.5 chess 2B number should not be trusted: that case is known to run at
    two speeds (`docs/PERFORMANCE.md`), and its profiled `partition`
    thread-seconds are the same in both builds (80 vs 79).
  * On epyc the second lookups apparently still hit the caches, as the proposal
    suspected. The small chess sets swing ±13–18% both ways with 26–326 ms spreads,
    which is noise.
* **HIGGS and ECBDL'14 15M** (which never take the blocked path): −0.4% to +0.9%,
  except dell C4.5 HIGGS at +2.4%, whose ranges overlap (696–775 vs 710–778 ms).
  Their `partition_sweep` and `sweep` thread-seconds are unchanged. No regression.
* **Memory:** peak RSS is identical within 0.1% everywhere. The stack bitmap costs
  2 KiB per thread.

## Not measured

* Serial (`--optimized`) timing: it never runs the blocked path. Its identity
  single runs are within noise, for example MNIST8M CART at 205.2 vs 206.7 s.
* GPU and hybrid timing: their code is not touched (see above).
* dell1 (1 TB, 16 channels).

Raw data: `docs/experiments/data/p07/`.
* `times-<node>.csv`, `times-small-<node>.csv`, `times-profile-<node>.csv`:
  `ab.sh` output.
* `ident.csv`: identity runs.
* The case files and the scripts (`ident.sh`, `job-ab.sh`, `analyze.py`).
