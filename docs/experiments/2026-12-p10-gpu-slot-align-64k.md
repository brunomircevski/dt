# Proposal 10: GPU column slots aligned to 64 KiB instead of 2 MiB (December 2026)

**Change** (`src/build/gpu_grower.cu`, commit fb244e96): `kSlotAlign` goes from 2 MiB
to 64 KiB (8,192 entries). Every column slot is `rows` entries rounded up to
`kSlotAlign`, so the padding falls from up to 2 MiB to under 64 KiB per slot.
No other code depends on the 2 MiB alignment:

* All other slot arithmetic is relative to `slotEntries_` and holds for any
  `slotEntries_ >= rows`: the partition's slot shift, the arrange buffer test,
  the C4.5 distinct-value batch buffer ("two rows per slot") and the presort's
  raw-value placement (`presortFeature()`). The presort always finds the two
  slots it needs: with `k = features - f` features still unsorted, `k + 1 -
  ceil(k/2) >= 1` free slots hold none of the raw values it still reads, even
  with no padding at all.
* The memory pool (`cudaMallocAsync`), the hand-off ring and its copies, and
  the kernels' vector loads do not use the slot alignment. A 64 KiB slot base
  is still aligned to every cache line, sector and DRAM burst, and a
  column's old and new place keep the same alignment (the reason for
  5faed68a).

`docs/CUDA.md` was updated to match. The CPU backends do not change
(`tree_cpu` builds the GPU stub).

## Where it ran (and what could not run)

During the whole experiment (2026-12-11/12), another user's unlimited jobs
held every 80 GB GPU: all four H100s on hopper at 67 GB and 97–100%
utilization, and ampere's two A100 80 GB at 65–75 GB and 96–100%. Only
ampere's two **A100 40 GB** were free. So:

* **Clean timing: ampere, A100 PCIe 40 GB** (GPU otherwise idle, 16 CPUs,
  `-c 16 --oversubscribe`). The large sets were cut with `--rows` to fit 40 GB,
  keeping the ref padding as in the full sets: MNIST8M 4M rows (the same row
  count as SOREL 4M, ref slot 4,194,304 entries), SOREL 1.4M, ECBDL 5M, and
  HIGGS full.
* **hopper: H100 shared with a co-running process at ~100%** (about 14 GB
  free). These numbers are noisy (±5% run to run) and are only a sanity check.
* **Not run:** full SOREL 4M, ECBDL'14 15M and MNIST8M (they need an 80 GB
  card), and the test of a larger SOREL prefix on 80 GB. These should be run
  once a card is free.

Binaries: ref = main 8060d41b (`~/jobs/proposals/ref`), new = fb244e96, both
built by `bench/tools/cluster/build.sh` on hopper. A/B with
`bench/tools/cluster/ab.sh`: interleaved runs, order rotating every round,
`--repeat 3 --repeat-warmup 2`, `--no-accuracy`, default `--handoff-rows`.
Then separate rounds of one tree with `--profile`, since `--profile` cannot
be combined with `--repeat`. GPU memory comes from `gpumem.sh`: nvidia-smi
samples the job's GPU every 10 ms, and the reported value is the peak minus
the idle reading before the run. Peak RSS comes from GNU time.

## Tree identity

`--dump` SHA-256 of ref vs new, `--gpu-only` and `--hybrid`, CART and C4.5:
**all 64 case × backend pairs are identical**, in every run.

| Where | Datasets × settings |
|---|---|
| A100 40 GB (5 rounds × 3 trees) | HIGGS d10 + unlimited, MNIST8M 4M d10 + unlimited, SOREL 1.4M d10, ECBDL 5M d10 |
| H100 shared (1 run) | SUSY d10 + unlimited, chess 100M d10 + unlimited, SOREL 500k unlimited, ECBDL 1.5M unlimited |
| H100 shared (5 rounds × 3) | HIGGS d10 + unlimited, MNIST8M 1M d10, SOREL 500k d10, ECBDL 1.5M d10 |

`tests/check.sh` passes for `./tree` on ampere (A100 40 GB) and for
`TREE_BIN=./tree_cpu` on epyc.

## Timing

### ampere, A100 40 GB, GPU free: train time (15 trees a case, median, min–max)

| Case | Backend | ref ms | new ms | Δ | ref range | new range |
|---|---|---|---|---|---|---|
| HIGGS CART d10 | gpu | 293.8 | 293.0 | −0.3% | 265–311 | 264–302 |
| HIGGS CART d10 | hybrid | 395.3 | 395.7 | +0.1% | 380–409 | 380–411 |
| HIGGS CART none | gpu | 1565.5 | 1569.3 | +0.2% | 1558–1608 | 1546–1602 |
| HIGGS CART none | hybrid | 1831.1 | 1829.7 | −0.1% | 1807–1881 | 1811–1855 |
| HIGGS C4.5 d10 | gpu | 313.7 | 309.9 | −1.2% | 294–331 | 291–332 |
| HIGGS C4.5 d10 | hybrid | 419.7 | 411.1 | −2.0% | 394–447 | 395–445 |
| HIGGS C4.5 none | gpu | 1565.5 | 1563.6 | −0.1% | 1547–1601 | 1544–1596 |
| HIGGS C4.5 none | hybrid | 1424.4 | 1421.9 | −0.2% | 1389–1443 | 1393–1466 |
| MNIST8M 4M CART d10 | gpu | 1742.6 | 1742.2 | −0.0% | 1734–1755 | 1723–1768 |
| MNIST8M 4M CART d10 | hybrid | 1847.6 | 1850.4 | +0.2% | 1830–1865 | 1832–1863 |
| MNIST8M 4M CART none | gpu | 8112.4 | 8128.9 | +0.2% | 8058–8134 | 8080–8161 |
| MNIST8M 4M CART none | hybrid | 11836.1 | 11816.9 | −0.2% | 11775–11904 | 11772–11870 |
| MNIST8M 4M C4.5 d10 | gpu | 1738.7 | 1732.7 | −0.3% | 1726–1756 | 1729–1750 |
| MNIST8M 4M C4.5 d10 | hybrid | 1832.4 | 1833.6 | +0.1% | 1813–1861 | 1817–1844 |
| MNIST8M 4M C4.5 none | gpu | 9915.0 | 9918.4 | +0.0% | 9867–9977 | 9863–9955 |
| MNIST8M 4M C4.5 none | hybrid | 12576.7 | 12564.0 | −0.1% | 12509–12643 | 12503–12618 |
| SOREL 1.4M CART d10 | gpu | 1646.4 | 1640.8 | −0.3% | 1639–1674 | 1634–1651 |
| SOREL 1.4M CART d10 | hybrid | 1738.1 | 1736.5 | −0.1% | 1727–1763 | 1717–1749 |
| SOREL 1.4M C4.5 d10 | gpu | 1844.1 | 1837.8 | −0.3% | 1834–1856 | 1828–1846 |
| SOREL 1.4M C4.5 d10 | hybrid | 1912.5 | 1904.6 | −0.4% | 1888–2077 | 1883–1921 |
| ECBDL 5M CART d10 | gpu | 1580.9 | 1579.0 | −0.1% | 1565–1599 | 1572–1600 |
| ECBDL 5M CART d10 | hybrid | 1681.3 | 1682.0 | +0.0% | 1670–1700 | 1654–1711 |
| ECBDL 5M C4.5 d10 | gpu | 1579.3 | 1579.6 | +0.0% | 1567–1590 | 1571–1593 |
| ECBDL 5M C4.5 d10 | hybrid | 1684.0 | 1685.8 | +0.1% | 1669–1716 | 1666–1698 |

### ampere, A100 40 GB: `partition` kernel time (3 profiled trees, median)

| Case | gpu ref → new | hybrid ref → new |
|---|---|---|
| ECBDL 5M CART d10 | 675.5 → 672.8 ms (−0.4%) | 672.6 → 673.0 (+0.1%) |
| ECBDL 5M C4.5 d10 | 689.2 → 689.2 (+0.0%) | 688.7 → 688.3 (−0.1%) |
| SOREL 1.4M CART d10 | 665.0 → 662.3 (−0.4%) | 657.3 → 655.9 (−0.2%) |
| SOREL 1.4M C4.5 d10 | 690.7 → 689.4 (−0.2%) | 689.8 → 688.3 (−0.2%) |
| MNIST8M 4M CART d10 | 648.7 → 648.5 (−0.0%) | 647.8 → 648.3 (+0.1%) |
| MNIST8M 4M C4.5 d10 | 661.9 → 661.1 (−0.1%) | 660.1 → 660.4 (+0.0%) |
| MNIST8M 4M CART none | 2914.9 → 2901.9 (−0.4%) | 2216.2 → 2215.5 (−0.0%) |
| MNIST8M 4M C4.5 none | 3448.9 → 3442.7 (−0.2%) | 2758.8 → 2758.8 (+0.0%) |
| HIGGS CART d10 | 72.0 → 72.0 (+0.0%) | 71.7 → 72.0 (+0.4%) |
| HIGGS C4.5 d10 | 72.5 → 72.7 (+0.3%) | 72.6 → 72.4 (−0.2%) |
| HIGGS CART none | 345.7 → 356.1 (+3.0%)* | 198.6 → 201.7 (+1.6%)* |
| HIGGS C4.5 none | 315.4 → 335.4 (+6.3%)* | 253.6 → 253.9 (+0.1%) |

\* Noise. HIGGS's unlimited trees run about 70 small partition launches, and
their totals spread over 290–345 ms (gpu) and 156–264 ms (hybrid) for both
builds. The 15-tree train times of the same cases are within 0.2%.

### hopper, H100 **shared with another process at ~100%**: train time (15 trees, median)

All cases are within −1.8% to +2.4% with mixed signs (the run-to-run spread
is 5–15%): HIGGS d10/none, MNIST8M 1M d10, SOREL 500k d10 and ECBDL 1.5M d10,
CART and C4.5, gpu and hybrid (`data/p10/timing-hopper-shared-summary.csv`).
`partition` over 10 profiled trees:

| Case | gpu ref → new | hybrid ref → new |
|---|---|---|
| ECBDL 1.5M CART d10 | 292.9 → 294.4 ms (+0.5%) | 293.4 → 293.6 (+0.1%) |
| ECBDL 1.5M C4.5 d10 | 313.5 → 314.7 (+0.4%) | 312.9 → 310.7 (−0.7%) |
| SOREL 500k CART d10 | 327.1 → 335.0 (+2.4%) | 325.9 → 326.1 (+0.0%) |
| SOREL 500k C4.5 d10 | 339.9 → 342.3 (+0.7%) | 334.0 → 340.2 (+1.8%) |

SOREL 500k's partition times are bimodal for both builds (about 320–325 or
335 ms, depending on the co-running process). new lands in the upper mode
somewhat more often (gpu CART: ref 5 of 10 at ≥ 329 ms, new 7 of 10). On a
shared GPU this cannot be told apart from noise. The clean A100 shows no
such effect on SOREL (−0.2% to −0.4%). **A clean H100 A/B (an 80 GB card
free) is still needed** before merging.

## Memory

GPU memory (nvidia-smi peak minus idle). The slot saving is exactly
`(features + 1) × (padding_ref − padding_new) × 8` bytes, and the measured
values match it within 2 MiB (nvidia-smi reports whole MiB):

| Case (measured) | ref MiB | new MiB | saved | computed |
|---|---|---|---|---|
| SOREL 1.4M d10, gpu (A100) | 29,363 | 26,237 | 3,126 | 3,126 |
| MNIST8M 4M d10, gpu (A100) | 25,903 | 24,775 | 1,128 | 1,128 |
| ECBDL 5M d10, gpu (A100) | 26,033 | 24,889 | 1,144 | 1,146 |
| HIGGS d10, gpu (A100) | 2,859 | 2,805 | 54 | 54 |
| SOREL 500k CART d10, gpu (H100, shared) | 10,248 | 9,952 | 296 | 298 |
| ECBDL 1.5M CART d10, gpu (H100, shared) | 8,148 | 7,832 | 316 | 316 |

Computed for the full benchmark sets (column slots only; the rest of the
VRAM does not change):

| Dataset | slots | ref slots | new slots | saved |
|---|---|---|---|---|
| SOREL 4M | 2,382 | 74.44 GiB | 71.09 GiB | **3,424 MiB** |
| ECBDL'14 15M | 632 | 71.59 GiB | 70.67 GiB | **948 MiB** |
| MNIST8M | 785 | 47.53 GiB | 47.39 GiB | 147 MiB |
| HIGGS | 29 | 2.32 GiB | 2.27 GiB | 54 MiB |
| SUSY | 19 | 0.67 GiB | 0.64 GiB | 31 MiB |
| chess 100M | 3 | 2.24 GiB | 2.24 GiB | 3 MiB |
| SOREL full (12.7M; does not fit any GPU) | 2,382 | 228.0 GiB | 225.5 GiB | 2,531 MiB |

Host RSS is unchanged (within ±0.1 GiB, the noise of `--hybrid`'s thread
arenas).

**What fits now (estimate, not run):** from the measured SOREL slope (about
18.0 GiB per million rows plus about 1 GiB fixed), on an 80 GB card ref fits
at most a 4,194,304-row SOREL prefix: its slots grow in steps of 262,144
rows, and the next step, 4,456,448 rows, needs about 79 GiB for the slots
alone. new fits about 4.4M rows, about 5% more. SOREL 4M at depth 10 or
unlimited already fits in both builds; the change mainly leaves room
(3.3 GiB) under the 80 GB limit.

## Full-size check on an A100 80 GB (2026-12-12/13)

Once an A100 80 GB came free (ampere GPU 1), `cases-timing.txt` ran at full
size (jobs 594 and 595): HIGGS, MNIST8M, SOREL 4M and ECBDL'14 15M, CART and
C4.5, d10 (and unlimited for HIGGS and MNIST8M), `--gpu-only` and `--hybrid`.
Timing used 5 rounds × 3 trees, then 3 profiled trees.

The node was shared: other agents' jobs held 16-32 of ampere's 48 CPUs
(load 21-26), and in some runs a second process was on the GPU
(`other_apps` 1 in `full-a80-summary.csv`). So the train times, the
hybrid's above all, spread more than on the 40 GB card.

**Tree identity:** all 48 case × backend pairs are identical, every run,
including the full SOREL 4M, ECBDL 15M and MNIST8M.

**`partition` kernel (3 profiled trees, median):** unchanged.

| Case | gpu ref → new | hybrid ref → new |
|---|---|---|
| SOREL 4M CART d10 | 1966.1 → 1965.1 ms (−0.0%) | 1967.4 → 1960.4 (−0.4%) |
| SOREL 4M C4.5 d10 | 2048.9 → 2047.6 (−0.1%) | 2048.0 → 2044.6 (−0.2%) |
| ECBDL 15M CART d10 | 2048.4 → 2048.1 (−0.0%) | 2045.4 → 2047.0 (+0.1%) |
| ECBDL 15M C4.5 d10 | 2089.5 → 2090.6 (+0.1%) | 2088.3 → 2087.9 (−0.0%) |
| MNIST8M CART d10 / none | 1321.7 → 1320.7 / 6408.2 → 6406.2 | 1320.6 → 1323.1 / 5330.0 → 5333.6 |
| MNIST8M C4.5 d10 / none | 1354.6 → 1352.6 / 7737.3 → 7742.9 | 1352.9 → 1351.8 / 6641.8 → 6641.3 |
| HIGGS CART d10 / none | 70.5 → 70.6 / 303.4 → 303.7 | 70.5 → 70.6 / 151.8 → 151.9 |
| HIGGS C4.5 d10 / none | 71.4 → 71.4 / 285.7 → 285.9 | 71.3 → 71.3 / 203.4 → 203.5 |

The GPU build phase (`build` in `--profile`) is within ±1% everywhere except
HIGGS C4.5 unlimited (−2.7% / −4.7%, new faster; host noise).

**Train time (15 trees, median, min–max):**

| Case | Backend | ref ms | new ms | Δ | ref range | new range |
|---|---|---|---|---|---|---|
| SOREL 4M CART d10 | gpu | 4277.8 | 4298.0 | +0.5% | 4160–4566 | 4191–4832 |
| SOREL 4M CART d10 | hybrid | 4414.6 | 4458.6 | +1.0% | 4258–4833 | 4290–4674 |
| SOREL 4M C4.5 d10 | gpu | 4792.9 | 4855.5 | +1.3% | 4677–5220 | 4661–5464 |
| SOREL 4M C4.5 d10 | hybrid | 4727.4 | 4716.8 | −0.2% | 4616–5373 | 4618–4981 |
| ECBDL 15M CART d10 | gpu | 4284.8 | 4266.2 | −0.4% | 4181–4805 | 4199–4302 |
| ECBDL 15M CART d10 | hybrid | 4391.4 | 4561.1 | +3.9% | 4293–4729 | 4352–4826 |
| ECBDL 15M C4.5 d10 | gpu | 4358.1 | 4338.6 | −0.4% | 4260–4586 | 4239–4667 |
| ECBDL 15M C4.5 d10 | hybrid | 4474.1 | 4436.9 | −0.8% | 4381–4864 | 4350–4831 |
| MNIST8M, d10 and none | both | | | −0.7% to +1.1% | | |
| HIGGS, d10 and none | both | | | −1.1% to +1.4% | | |

The one outlier, ECBDL 15M CART `--hybrid` +3.9%, falls within both ranges.
Its partition kernel (+0.1%) and GPU build (+0.0%) are unchanged, and in
that case another process was on the GPU during some runs. The other
ECBDL/SOREL cases have no common sign. The setup and upload phases, which
the change does not touch, carry the spread from the shared host.

**GPU memory, measured (nvidia-smi peak):**

| Case | ref MiB | new MiB | saved |
|---|---|---|---|
| SOREL 4M CART d10, gpu | 77,619 | 74,195 | 3,424 |
| SOREL 4M C4.5 d10, gpu | 77,685 | 74,182 | 3,503 |
| ECBDL 15M d10, gpu | 74,701 | 73,753 | 948 |
| MNIST8M d10, gpu | 49,853 | 49,707 | 146 |
| HIGGS CART d10, gpu | 2,863 | 2,809 | 54 |

These match the computed slot saving (3,424, 948, 147 and 54 MiB). Host RSS
is unchanged.

**Fit test, SOREL prefix of 4.4M rows, d10 (one run each):** ref refuses
every case up front ("Not enough GPU memory: need about 81,081–81,593 MiB,
80,756 MiB free"). new passes that check. C4.5 `--gpu-only` trains
(5.44 s, d10), but CART `--gpu-only` and both `--hybrid` runs run out of
memory later, when a level array is allocated (`gpu_host.cuh:164`). So 4.4M
rows is just past new's limit on an 80 GB card. The usable limit is roughly
4.3M rows against ref's 4,194,304: about 3% more SOREL rows, not the 5%
estimated above.

## Verdict

**Merge.** Trees are byte-identical in every case tested, including the
full SOREL 4M, ECBDL 15M and MNIST8M on an A100 80 GB. The partition kernel
is unchanged within ±0.4% on the full sets (A100 80 GB) and the cut sets
(A100 40 GB). Train time is unchanged within noise, and VRAM drops by
3.3-3.4 GiB on SOREL 4M and 0.9 GiB on ECBDL 15M.

Open: no clean H100 run. Every H100 was held by another user's jobs
throughout; the shared-H100 runs show no consistent cost. Optional before
merging: one clean H100 A/B of `cases-timing.txt`.

Raw data: `docs/experiments/data/p10/` (times.csv per run, summaries,
partition tables, the job and analysis scripts); logs and profiles in
`~/jobs/proposals/p10/runs/`.
