# Proposal 16: GPU `partitionKernel` memory subsystem and specialization (December 2026)

Branch `t3/gpu-partition-kernel-overhaul`. Reference: main at 8060d41b
(`/home/bmircevski/jobs/proposals/ref`, built by SLURM job 500). Every build
is from the same `build.sh` command line (nvcc 12.9, sm_75/80/90).

**Result:** one of the four sub-items is worth keeping. That is the streaming
part of item 1: the partition reads and writes its columns as 64-bit `__ldcs` /
`__stcs` (evict-first) words, where main used two 32-bit accesses. Every other
item, alone or combined, adds nothing on top of it or makes things slower.
Final commit 3ad18462 changes 42 lines of `src/build/gpu_kernels.cuh`. Trees are
byte-identical and GPU memory is unchanged.

* **Partition kernel:** −8 to −10% on the H100 (ECBDL'14 15M: 1416 → 1281 ms,
  about 963 → 1064 GB/s) and −7 to −9% on the A100 80 GB, on every full-size
  set.
* **Train time at depth 10, H100:** −4 to −7% on ECBDL'14 15M, SOREL 4M and
  MNIST8M, with two exceptions (MNIST8M CART GPU-Only +1.5%, wide spread;
  SOREL CART hybrid −0.7%). −2% on HIGGS, −0.3 to −1.7% on chess.

## The proposal's claims, checked

The saved hopper profile `bench/cluster-profiling/gpuonly-hopper-ecbdl_15m`
(CART, depth 10, GPU-Only) confirms both numbers:

* `partition` is 1,414 ms of the 1,719 ms build (82%).
* At 15M rows × 631 features × 16 bytes (read + write) for each of the 9
  partitioned levels, it moves about 1.36 TB at about 960 GB/s. That is 48% of
  the H100 PCIe's 2 TB/s.

Ref's own H100 profile in this experiment gives 1,416 ms.

The SASS of main's `partitionKernel<false>` (sm_80) explains part of the gap:

* `Entry` (float + uint32) is 4-byte aligned, so each column entry is loaded
  with two `LDG.E` and stored with two `STG.E`.
* The write loop reads `runStart[side]` and `target.*[side]` from local memory
  (40-byte stack).

## What was tried

Each sub-item was a compile-time switch (commits e45c4479 and 980c4bc0; the
final commit removes them). The variants were built in one job, and their
register counts come from `cuobjdump --dump-resource-usage` (sm_80 / sm_90).
The block kernel `partitionKernel<false>` has 48 registers on main.

| variant | what | regs (block kernel) |
|---|---|--:|
| wide | 64-bit entry loads/stores (no cache hint), 64-bit staging in shared memory | 48 |
| stream | wide + `.cs` (evict first) on the column reads and writes (item 1b) | **40** |
| l2win | persisting L2 access-policy window on `goesLeft_` around the partition (item 1a) | 48 |
| l2all | l2win + stream (item 1 as proposed) | 40 |
| l2fit | l2win only when goesLeft fits the persisting carve-out (not chess 1B) | 48 |
| gap | template on `minGap != 0`: CART compares in float (item 2; exactly `isCut` for gap 0) | 61 for CART |
| two | two classes: per-warp ballot counters, flushed once (item 3) | 48 |
| pad | `TileState` `alignas(64)` (item 4) | 48 |
| sel | no side-indexed local arrays in the write loop (selects) | 58 / 64 |
| st2 | stream + two | 56 |
| st2mb5 | st2 + `__launch_bounds__(256, 5)` | 48 |
| st2gap5, st2padmb5, st2l2, all | further combinations (all = every item, min 5 blocks) | 48 / 56 |

### Screening

A100 40 GB (ampere GPU 3, idle, 16 CPUs shared with other jobs), GPU-Only,
depth 10. Interleaved A/B, 5 rounds × 3 trees, plus 2 rounds with
`--profile`. Each cell is the partition kernel's change / the train time's
change against ref (medians).

| variant | ECBDL'14 5M CART | ECBDL'14 5M C4.5 | SOREL 1.25M CART | chess 1B CART | HIGGS CART full |
|---|--:|--:|--:|--:|--:|
| wide | −5.1 / −2.4% | −4.9 / −2.3% | −6.5 / −2.2% | −2.0 / −0.6% | −10.6 / −2.8% |
| stream | **−10.3 / −3.4%** | **−9.8 / −4.4%** | **−9.6 / −3.9%** | −2.4 / 0.0% | −7.2 / −2.1% |
| l2win | −4.5 / −1.6% | −4.4 / −1.8% | −4.7 / −2.0% | **+6.2 / +6.9%** | −3.1 / −1.5% |
| l2all | −10.5 / −4.2% | −10.0 / −4.3% | −9.7 / −3.6% | **+10.1 / +8.3%** | −9.2 / −2.5% |
| gap | +6.7 / +2.7% | −3.5 / −1.2% | +5.5 / +1.8% | −3.5 / −0.9% | +3.3 / −0.6% |
| two | −7.4 / −3.3% | −7.2 / −3.4% | −9.5 / −4.1% | −2.3 / −1.2% | −7.2 / −2.4% |
| pad | −1.6 / −0.4% | −0.8 / −0.7% | −3.0 / −1.1% | −0.6 / −0.3% | +0.8 / −1.2% |
| sel | +2.5 / +0.8% | +3.3 / +1.3% | +1.1 / +0.2% | −2.2 / −0.9% | +0.4 / +0.4% |

On HIGGS depth 10 the partition takes only about 100 ms, and two profile runs
there spread ±15%, so those cases are left out of the table (all variants are
within ±6% in train time).

### Combinations

Same node and setup, 5 rounds × 3 trees and 1 profile round, ampere load about
37 of 48 cores. Each cell is partition / train.

| variant | ECBDL'14 5M CART | ECBDL'14 5M C4.5 | SOREL 1.25M CART | chess 1B CART | hybrid ECBDL'14 5M CART |
|---|--:|--:|--:|--:|--:|
| stream | −10.1 / −5.0% | −10.0 / −1.8% | −9.5 / −5.2% | −2.3 / −4.7% | −9.8 / −3.6% |
| st2 (56 regs) | −2.1 / −2.6% | −1.5 / −0.5% | −2.9 / −1.6% | −1.5 / −1.6% | −2.2 / −2.0% |
| st2mb5 | −10.1 / −6.1% | −10.0 / −4.9% | −11.6 / −5.5% | −3.5 / −2.2% | −10.3 / −4.3% |
| st2gap5 | −10.5 / −6.8% | −10.0 / −4.0% | −12.4 / −4.6% | −3.5 / −2.0% | −10.1 / −2.8% |
| st2padmb5 | −7.5 / −5.9% | −6.8 / −2.1% | −9.2 / −2.9% | −2.6 / −1.9% | −7.4 / −2.0% |
| st2l2 (56 regs) | −2.1 / −3.2% | −1.5 / +2.7% | −3.0 / −1.3% | −1.5 / 0.0% | −2.2 / −0.5% |
| all | −7.9 / −5.1% | −6.8 / −3.2% | −9.7 / −4.1% | −2.6 / −0.3% | n/a / −0.8% |

### Why each item was kept or dropped

* **1b, streaming hints (kept).** Most of the gain comes from moving each
  entry as one 64-bit access: wide alone gives about −5%. The `.cs` hint
  doubles that, and the kernel also drops to 40 registers (6 blocks per SM
  instead of 5).
* **1a, L2 persisting window (dropped).** It gives nothing once the stream
  hints are in (l2all ≈ stream), and it costs 6-10% on chess 1B, whose 125 MB
  of goesLeft is larger than the 30 MB persisting carve-out. When goesLeft fits
  (≤ 2 MB for 15M rows), LRU keeps it in L2 already. Each tile touches a few
  thousand words of it per 32 KB streamed. It would also change a device-wide
  L2 setting on GPUs shared with other users.
* **2, `HasGap` template (dropped).** It does keep the trees identical:
  `(double)a < (double)b - 0.0` is `a < b` for floats. But the CART kernel goes
  to 61 registers (the compiler keeps the side-indexed arrays in registers
  once the FP64 compare is gone), and the partition is 3-14% slower. With a
  launch bound of 5 blocks (st2gap5) it matches st2mb5, so there is no gain.
* **3, two-class ballot counters (dropped).** Alone they give −7 to −10%. On
  top of stream they push the kernel to 56 registers (st2) and lose most of
  the gain. With a launch bound (st2mb5) they are equal to stream alone within
  noise (−0 to −2% more partition, mixed in train time). That does not justify
  the extra template parameter and about 60 lines.
* **4, `TileState` at 64 bytes (dropped).** −1 to −3% alone, and it makes the
  combinations slower (st2padmb5 vs st2mb5). The look-back words are written
  once per tile, so false sharing is rare.
* **No local arrays (sel, an extra idea).** 58-64 registers and slower.

## Final: `stream` alone (commit 3ad18462)

`partitionKernel<false>` has 40 registers (48 on main), sm_80 and sm_90.
`partitionKernel<true>` (warp units) has 56: 57 → 56 on sm_80 and 55 → 56 on
sm_90, the same 4 blocks per SM.

### Tree identity

* **A100 40 GB (job 637), 56 cases:** SUSY, HIGGS, chess 100M (`chess_2b.f32
  --rows 1e8`), chess 1B, ECBDL'14 `--rows 5000000`, SOREL `--rows 1250000` and
  MNIST8M `--rows 4000000`, each × {`--gpu-only`, `--hybrid`} × {CART, C4.5} ×
  {depth 10, unlimited}, all unpruned. Every case has the same `--dump` SHA-256
  for ref, final and `all` (the binary with every switch on). That covers all
  sub-items, including the float compare.
* **Timing runs:** every timing run also matched ref's SHA:
  * screening and combinations, 9 + 8 variants: HIGGS, ECBDL'14 5M, SOREL
    1.25M and chess 1B;
  * H100: HIGGS, chess 1B, chess 2B, and the full-size ECBDL'14 15M, SOREL 4M
    and MNIST8M, CART and C4.5 depth 10, GPU-Only and hybrid;
  * A100 80 GB: ECBDL'14 15M, SOREL 4M and MNIST8M, same settings.
* **Golden tests:** `tests/check.sh` passes with the final `./tree` (ampere
  A100) and with st2, st2mb5, st2padmb5 and all (hopper). The CPU code is
  unchanged, so `./tree_cpu` was not rebuilt for this.

### Timing

Train ms, medians, interleaved A/B with the order rotating every round.
"g" is `--gpu-only`, "h" is `--hybrid`, 16 CPU threads (`-c 16
--oversubscribe`). The partition column comes from one `--profile` round
(one tree per run).

**H100 PCIe (hopper GPU 3, idle; job 645, 3 rounds × 2 trees, node load about
30):**

| case | ref ms (min-max) | new ms (min-max) | delta | runs | partition ms ref → new |
|---|--:|--:|--:|--:|--:|
| g ECBDL'14 15M CART d10 | 2454 (2453-2457) | 2326 (2317-2418) | −5.2% | 6+6 | 1416 → 1281 (−9.5%) |
| g ECBDL'14 15M C4.5 d10 | 2486 (2478-2788) | 2390 (2334-2457) | −3.9% | 6+6 | 1446 → 1304 (−9.9%) |
| h ECBDL'14 15M CART d10 | 2577 (2523-2926) | 2403 (2396-2808) | −6.7% | 6+6 | 1416 → 1281 (−9.5%) |
| h ECBDL'14 15M C4.5 d10 | 2549 (2539-2602) | 2405 (2402-2528) | −5.6% | 6+6 | 1445 → 1302 (−9.9%) |
| g SOREL 4M CART d10 | 2437 (2427-2636) | 2318 (2310-2681) | −4.9% | 6+6 | 1360 → 1242 (−8.6%) |
| g SOREL 4M C4.5 d10 | 2820 (2772-2973) | 2667 (2634-2859) | −5.4% | 6+6 | 1428 → 1299 (−9.0%) |
| h SOREL 4M CART d10 | 2526 (2502-2675) | 2509 (2420-2668) | −0.7% | 6+6 | 1365 → 1239 (−9.2%) |
| h SOREL 4M C4.5 d10 | 2830 (2813-2896) | 2724 (2683-2802) | −3.7% | 6+6 | 1426 → 1290 (−9.6%) |
| g MNIST8M CART d10 | 1955 (1952-1964) | 1985 (1871-2141) | +1.5% | 6+6 | 905 → 822 (−9.1%) |
| g MNIST8M C4.5 d10 | 1961 (1950-2215) | 1870 (1862-1873) | −4.7% | 6+6 | 931 → 846 (−9.2%) |
| h MNIST8M CART d10 | 2038 (2028-2277) | 1959 (1949-2114) | −3.9% | 6+6 | 905 → 822 (−9.2%) |
| h MNIST8M C4.5 d10 | 2032 (2020-2064) | 1936 (1929-1956) | −4.7% | 6+6 | 930 → 845 (−9.2%) |
| g chess 2B CART d10 | 1336 (1334-1364) | 1331 (1326-1347) | −0.3% | 6+6 | 455 → 449 (−1.3%) |
| g chess 1B CART d10 | 649 (647-670) | 645 (643-648) | −0.6% | 6+6 | 209 → 206 (−1.7%) |
| h chess 1B CART d10 | 736 (725-1016) | 724 (720-725) | −1.7% | 6+6 | 209 → 206 (−1.6%) |
| g HIGGS CART d10 | 147 (146-152) | 144 (142-886)¹ | −2.0% | 6+6 | 49 → 45 (−7.6%) |
| h HIGGS CART d10 | 236 (225-240) | 232 (222-245) | −1.7% | 6+6 | 49 → 45 (−7.6%) |
| g HIGGS C4.5 d10 | 169 (167-174) | 164 (159-378)¹ | −2.7% | 6+6 | 50 → 46 (−7.7%) |

¹ Round 1's final runs on HIGGS were 2-6× slower (474-886 ms), once. Rounds 2
and 3 were normal.

**A100 80 GB (ampere GPU 1; job 655, 3 rounds × 2 trees, node load 15-40):**
another job used the same GPU for a few minutes around 10:00. Three MNIST8M
C4.5 runs in round 2 failed for lack of GPU memory and are missing (4+4 and
6+4 runs). Train times here spread ±5%.

| case | ref ms (min-max) | new ms (min-max) | delta | runs | partition ms ref → new |
|---|--:|--:|--:|--:|--:|
| g ECBDL'14 15M CART d10 | 4759 (4601-5007) | 4622 (4399-5102) | −2.9% | 6+6 | 2052 → 1879 (−8.4%) |
| g ECBDL'14 15M C4.5 d10 | 4716 (4608-5281) | 4768 (4522-5237) | +1.1% | 6+6 | 2089 → 1906 (−8.8%) |
| h ECBDL'14 15M CART d10 | 4936 (4677-5064) | 4690 (4529-4871) | −5.0% | 6+6 | 2046 → 1877 (−8.3%) |
| h ECBDL'14 15M C4.5 d10 | 5102 (4785-5306) | 4642 (4507-5362) | −9.0% | 6+6 | 2092 → 1904 (−9.0%) |
| g SOREL 4M CART d10 | 4748 (4497-5226) | 4650 (4454-4758) | −2.1% | 6+6 | 1965 → 1834 (−6.7%) |
| g SOREL 4M C4.5 d10 | 5258 (5116-5559) | 5399 (5186-5747) | +2.7% | 6+6 | 2046 → 1902 (−7.0%) |
| h SOREL 4M CART d10 | 4877 (4658-5132) | 4820 (4520-5331) | −1.2% | 6+6 | 1963 → 1829 (−6.8%) |
| h SOREL 4M C4.5 d10 | 5136 (5069-5147) | 5082 (4927-5264) | −1.1% | 6+6 | 2045 → 1901 (−7.1%) |
| g MNIST8M CART d10 | 3555 (3372-3774) | 3401 (3146-3856) | −4.3% | 6+6 | 1321 → 1221 (−7.6%) |
| g MNIST8M C4.5 d10 | 3653 (3502-3788) | 3346 (3330-3511) | −8.4% | 4+4 | 1351 → 1241 (−8.1%) |
| h MNIST8M CART d10 | 3578 (3444-4739) | 3596 (3314-4243) | +0.5% | 6+6 | 1319 → 1220 (−7.5%) |
| h MNIST8M C4.5 d10 | 3536 (3527-3703) | 3501 (3383-3582) | −1.0% | 6+4 | 1350 → 1240 (−8.1%) |

**A100 40 GB (ampere GPU 3, idle; job 637, 5 rounds × 3 trees, node load
15-30):**

| case | ref ms (min-max) | new ms (min-max) | delta | runs |
|---|--:|--:|--:|--:|
| g ECBDL'14 5M CART d10 | 1636 (1590-1661) | 1562 (1489-1656) | −4.5% | 15+15 |
| g ECBDL'14 5M C4.5 d10 | 1602 (1553-1671) | 1559 (1480-1941) | −2.6% | 15+15 |
| h ECBDL'14 5M CART d10 | 1720 (1699-1764) | 1667 (1621-2018) | −3.1% | 15+15 |
| h ECBDL'14 5M C4.5 d10 | 1706 (1665-1811) | 1668 (1599-1717) | −2.2% | 15+15 |
| g SOREL 1.25M CART d10 | 1572 (1514-1647) | 1522 (1461-1624) | −3.2% | 15+15 |
| h SOREL 1.25M CART d10 | 1662 (1580-1726) | 1630 (1567-2184) | −1.9% | 15+15 |
| g chess 1B CART d10 | 1167 (1138-1221) | 1188 (1131-1240) | +1.8% | 15+15 |
| h chess 1B CART d10 | 1280 (1262-1345) | 1301 (1249-1355) | +1.6% | 15+15 |
| g HIGGS CART d10 | 292 (273-304) | 295 (271-340) | +1.0% | 15+15 |
| g HIGGS C4.5 d10 | 326 (301-381) | 316 (293-365) | −2.9% | 15+15 |
| h HIGGS CART d10 | 420 (387-445) | 403 (381-717) | −4.1% | 15+15 |
| h HIGGS C4.5 d10 | 449 (417-467) | 438 (410-473) | −2.4% | 15+15 |
| g HIGGS CART unlimited | 1675 (1600-2029) | 1631 (1572-1692) | −2.7% | 15+15 |
| h HIGGS CART unlimited | 1918 (1855-2063) | 1884 (1855-1945) | −1.8% | 15+15 |

The chess 1B numbers on this card (+1.6 / +1.8%) are within run-to-run noise.
In the screening and combination jobs the same code measured −0.0% and −4.7%
there, and on the H100 −0.6 / −1.7%. Chess has 2 features, so half the bytes
are the split feature's own column, and the change is smallest there.

### Memory

Allocations are unchanged. On the A100 40 GB, peak `memory.used` (sampled
every 50 ms) was the same to the MiB for ref and final on all five cases:

| case | peak `memory.used` |
|---|--:|
| ECBDL'14 5M | 26,037 MiB |
| SOREL 1.25M | 24,571 MiB |
| chess 1B | 25,511 MiB |
| HIGGS unlimited | 3,791 MiB |
| hybrid ECBDL'14 5M | 26,549 MiB |

The host side is unchanged too.

## Verdict

**Merge the final commit.** It is a 42-line change in one file:
* the partition kernel is 7-10% faster on every large dataset, on both GPUs;
* train time at depth 10 is typically 3-6% faster on the H100;
* trees, memory and the host code are unchanged.

Do not merge the other three sub-items.

**Data:** `docs/experiments/data/p16/`:
* times.csv files of each job: screening, combinations, final on the A100
  40 GB, A100 80 GB and H100, and identity;
* `partition-ms.csv` from the profiles;
* `registers.txt`, `gpu-memory-a100-40gb.txt`;
* the job scripts, in `scripts/`.

The job logs are in `/home/bmircevski/jobs/proposals/p16/`.
