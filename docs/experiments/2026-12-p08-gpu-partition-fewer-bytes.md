# Proposal 8: GPU partition, write fewer bytes (December 2026)

**Verdict: do not merge.** The trees are byte-identical, but the change saves no time
anywhere and makes the H100 runs 3-19% slower (ECBDL'14 15M depth 10: +8 to +10%).

## What was changed

Branch `t3/gpu-partition-fewer-bytes`, commit 9b1c96da (on main 8060d41b).
The experiment switch `DT_P08` (letters `k`, `s`; unset means both) selects
the parts at run time from one binary. The kernels are the same in every
mode, so the binary with `DT_P08=none` measures the code's own cost.

* **8.1 (`k`): a leaf child's rows are not written.** `NodeDesc::partition`
  became a two-bit keep mask (bit 0 left, bit 1 right, set only for children
  that are not leaves). `partitionKernel` and `partitionSmallTile` skip the
  global store of an entry whose side is not kept. The leaf's rows were
  already recorded from this level's columns (`launchLeafJobs()` runs before
  the partition), and nothing else reads a leaf's range later. The next
  level's histogram counts for leaf children were already skipped in ref,
  through `target.firstTile == kNoTarget`.
* **8.2 (`s`): a level's only split feature stays in its slot.** When every
  partitioned node of a level splits on the same feature f,
  `partitionLevel()` does not move f's column: shift 0, its slot stays
  occupied and nothing waits for it. The kernel still reads f's segments to
  count the next level's histograms and cuts, but writes nothing when the
  shift is 0.
* `--profile` records `partition_entries_read` and
  `partition_entries_written`.

## Registers (cuobjdump --dump-resource-usage, ref → new)

| kernel | sm_80 | sm_90 |
|---|---|---|
| `partitionKernel<false>` (block tiles) | 48 → 48 | **48 → 55** (5 → 4 blocks/SM) |
| `partitionKernel<true>` (small nodes) | 57 → 58 | 55 → 58 |
| `markGoesLeftKernel` | 18 → 18 | 18 → 18 |

Other encodings were tried with ptxas only (`-Xptxas -v`; none was built or
timed):

* Reading the mask in each thread: 48 registers but 12 bytes of spill on
  sm_90.
* Taking 8.1 from `PartitionTarget::count`: 61-64 registers.
* `__launch_bounds__(256, 5)` on the block kernel: 48 registers with 4 bytes
  of spill on sm_90. An explicit minBlocks of 1 on the small-node kernel
  raised that kernel to 64-68 registers.

The A100 code keeps ref's registers, so the A100 A/B measures the idea
itself, without the occupancy loss.

## Tree identity

Every pair below ran ref (`/home/bmircevski/jobs/proposals/ref/tree`) and new
(`DT_P08` unset, both parts on) on an A100 80 GB (ampere, full-size sets).
Every completed pair has the same `--dump` sha256:

* Datasets: SUSY, HIGGS, MNIST8M, ECBDL'14 15M, SOREL 4M, chess 100M, 500M
  and 2B.
* Settings: `--gpu-only` and `--hybrid` (benchmark `--handoff-rows`), CART
  and C4.5, depth 10 and no limit, plus C4.5 depth 10 pruned (`--prune 0.25`).

That is 78 pairs (`data/p08/identity-ampere*.csv`).

* Gaps filled by the A/B runs: seven ECBDL/SOREL cases first failed with "not
  enough GPU memory" because another job shared the card, and five of them
  were rerun to completion. The other two, ECBDL depth-10 C4.5 and CART
  `--hybrid`, were checked by the A/B runs instead. Every A/B case had one
  sha across ref and all variants (k, s, ks, off) on both GPUs.
* Golden tests: `tests/check.sh` passes for the new `./tree` with `DT_P08`
  unset, `k` and `s`, and for `./tree_cpu`.

## Timing

`bench/tools/cluster/ab.sh`, interleaved, order rotating each round, 3 trees
per invocation, `--threads 16`, `-c 16 --oversubscribe` (other agents' jobs
shared the node's CPUs, but not the GPU, which was idle at job start). Train
ms, medians:

* ampere: A100 80 GB GPU 0, job 604, 2 rounds (6 runs; chess 500M CART 9).
* hopper: H100 GPU 0, job 641, 3 rounds (9 runs).

Variants:

* ks: both parts on.
* k: 8.1 only.
* s: 8.2 only.
* off: the new binary with both parts off.

| node | case | backend | ref | ks | Δ ks | Δ k | Δ s | Δ off |
|---|---|---|--:|--:|--:|--:|--:|--:|
| A100 | chess 2B CART d10 | gpu-only | 2118 | 2124 | +0.3% | +0.1% | +0.3% | −0.5% |
| A100 | chess 2B C4.5 d10 | gpu-only | 2264 | 2241 | −1.0% | −0.4% | −0.7% | −0.1% |
| A100 | chess 2B CART d10 | hybrid | 2227 | 2227 | −0.0% | +0.7% | −0.2% | +0.8% |
| A100 | chess 500M CART d10 | gpu-only | 535 | 532 | −0.5% | +0.2% | +0.5% | +0.8% |
| A100 | ECBDL 15M CART d10 | gpu-only | 4169 | 4221 | +1.3% | +1.7% | +2.3% | +1.2% |
| A100 | ECBDL 15M C4.5 d10 | gpu-only | 4214 | 4280 | +1.6% | +1.3% | +1.4% | +1.2% |
| A100 | ECBDL 15M CART d10 | hybrid | 4272 | 4328 | +1.3% | +1.5% | +1.7% | +1.0% |
| A100 | HIGGS CART d10 | gpu-only | 223 | 225 | +0.7% | +1.1% | +1.3% | +1.3% |
| A100 | HIGGS CART no limit | gpu-only | 1446 | 1520 | +5.1% | +4.5% | +4.7% | +4.6% |
| A100 | HIGGS C4.5 no limit | gpu-only | 1452 | 1539 | +6.0% | +5.3% | +5.8% | +5.5% |
| H100 | chess 2B CART d10 | gpu-only | 1335 | 1343 | +0.6% | | | +0.9% |
| H100 | chess 2B C4.5 d10 | gpu-only | 1437 | 1444 | +0.5% | | | +0.9% |
| H100 | chess 500M CART d10 | gpu-only | 315 | 321 | +2.0% | | | +1.0% |
| H100 | ECBDL 15M CART d10 | gpu-only | 2463 | 2698 | +9.5% | | | +9.3% |
| H100 | ECBDL 15M C4.5 d10 | gpu-only | 2482 | 2709 | +9.1% | | | +8.8% |
| H100 | ECBDL 15M CART d10 | hybrid | 2530 | 2753 | +8.8% | | | +8.8% |
| H100 | HIGGS CART d10 | gpu-only | 147 | 156 | +6.2% | | | +5.0% |
| H100 | HIGGS C4.5 d10 | gpu-only | 166 | 175 | +5.4% | | | +5.7% |
| H100 | HIGGS CART no limit | gpu-only | 1193 | 1416 | +18.7% | | | +17.4% |

On hopper only ref, ks and off ran, so the k and s columns are empty there.
Full tables are in `data/p08/ab-*-summary.txt` and the raw runs in
`data/p08/times-*.csv`. Spread (min-max of 9 runs, H100 ECBDL CART gpu-only):
ref 2460-2465 ms, ks 2685-2860 ms. A100 spreads are 1-5%.

**The partition kernel (one `--profile` pass, ms):**

| node | case | ref | ks | k | s | off | entries written / read (ks, k, s) |
|---|---|--:|--:|--:|--:|--:|---|
| A100 | chess 2B CART d10 | 549 | 545 | 555 | 547 | 555 | 0.60, 0.87, 0.69 |
| A100 | ECBDL 15M CART d10 | 2046 | 2100 | 2101 | 2099 | 2098 | 1.00, 1.00, 1.00 |
| A100 | HIGGS CART no limit | 304 | 311 | 311 | 312 | 311 | 0.98, 0.98, 1.00 |
| H100 | chess 2B CART d10 | 454 | 462 | | | | 0.60 |
| H100 | ECBDL 15M CART d10 | 1429 | 1642 | | | | 1.00 |
| H100 | HIGGS CART d10 | 49 | 57 | | | | 1.00 |

## Why it does not help

* **Few bytes are skipped where the partition costs most.** On ECBDL, HIGGS
  and SUSY the partitioned nodes almost never have a leaf child or a shared
  split feature: 98-100% of the entries read are still written. A leaf child
  of a partitioned node is usually small, and the splits of a level use
  different features.
* **Where many bytes are skipped (chess), the partition is not
  write-bound.** On chess 2B the writes fall to 60% of the reads, saving
  about 27 GB of stores per tree, yet the kernel takes 549 → 545 ms on the
  A100 and gets slower on the H100. Its ~10.7G entries take 0.5 s, far above
  the DRAM time. The cost is elsewhere: the look-back chain over few, huge
  segments and the goesLeft bitmap's random reads (250 MB at 2B rows).
* **The code itself costs time.** On the A100, with ref's register counts,
  the off variant is 1-5% slower. On the H100 the block kernel's 55
  registers drop it from 5 to 4 blocks per SM: the partition is 9-16%
  slower, and training is up to 19% slower. A register-capped variant
  (`__launch_bounds__(256, 5)`) could remove the H100 loss, but the A100
  shows there is no gain left to keep.

## Memory

* GPU memory is the same in all 70 identity pairs (peak `used_memory` per
  process, sampled every 20 ms by `nvidia-smi`).
* Peak RSS differs by between −0.21 and +0.27 GiB, the usual run-to-run
  spread of the hybrid's arena; the code allocates nothing new.
