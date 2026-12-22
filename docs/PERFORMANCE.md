# Performance

What changed `./tree`'s speed and why, newest first: the numbers are from the commit each section names, so they are not current results. Those are in [bench/](../bench/README.md).

## December 2026: column slots by thread share

Measured against c4ed8dcb (the same tree code as the scaling runs) on 2026-12-18: epyc1 and dell2, whole nodes, `--parallel --threads N` pinned to the first N CPUs socket by socket (as `cluster-cpu-scaling`), the data in `/dev/shm`, three variants interleaved in 3 rounds × `--repeat 3`: the old code, the old code with `DT_NUMA=0`, and 34416acd. Every tree's hash is the same in every run.

**The problem.** `ThreadPool::slotDomain` gave slot s to socket `s % 2` whatever the threads per socket, so with 28 threads (24 on socket 0, 4 on socket 1) the 4 threads' socket owned half of MNIST8M's columns: its threads moved half the columns in the out-of-place partitions, and the other 24 read half the data from the other socket. MNIST8M's build was no faster at 28 threads than at 24 (4.43 → 4.45 s on epyc, CART), and `cluster-cpu-scaling` showed a dip at 28 threads (20.0× → 20.5×). Proposal 14 (0f89744d) had been measured at 48 threads only, where the sockets have 24 each.

**The fix (34416acd).** The slots go round the sockets in proportion to their threads (a smooth weighted round-robin: 24 + 4 threads give the order 0001000). With equal threads per socket it is `s % sockets` as before, so 1–24 and 48 threads run the same code.

Medians in ms (old / `DT_NUMA=0` / new):

| case | 28 threads | 32 | 36 | 40 | 44 | 48 |
|---|--:|--:|--:|--:|--:|--:|
| epyc MNIST8M CART | 5424 / 4830 / **4878** | 4637 / 4622 / **4256** | 4032 / 3921 / **3791** | 3525 / 3547 / **3446** | 3178 / 3290 / **3180** | 2973 / 3113 / **2966** |
| epyc MNIST8M C4.5 | 5745 / 5032 / **5063** | 4916 / 4794 / **4400** | 4234 / 4155 / **4002** | 3694 / 3718 / **3613** | 3310 / 3461 / **3298** | 3106 / 3279 / **3098** |
| epyc HIGGS CART | 423 / 432 / **413** | 378 / 391 / **375** | 342 / 353 / **341** | 321 / 344 / **322** | 310 / 326 / **308** | 297 / 311 / **297** |
| epyc HIGGS C4.5 | 444 / 427 / **414** | 408 / 403 / **384** | 366 / 378 / **357** | 346 / 358 / **349** | 339 / 355 / **339** | 333 / 346 / **332** |
| dell MNIST8M CART | 11686 / 10875 / **10379** | 10468 / 9873 / **9359** | 9794 / 9952 / **8905** | 8176 / 8734 / **7819** | 7105 / 7920 / **7023** | 6654 / 7366 / **6674** |
| dell MNIST8M C4.5 | 13008 / 12010 / **11465** | 11864 / 11247 / **10482** | 11234 / 11284 / **10114** | 9214 / 9906 / **8882** | 8070 / 9053 / **7977** | 7590 / 8493 / **7466** |
| dell HIGGS CART | 779 / 776 / **719** | 732 / 734 / **695** | 708 / 713 / **656** | 611 / 649 / **618** | 574 / 631 / **557** | 549 / 595 / **546** |
| dell HIGGS C4.5 | 896 / 852 / **810** | 853 / 827 / **783** | 805 / 818 / **769** | 732 / 785 / **708** | 684 / 738 / **682** | 666 / 729 / **663** |

* **28–36 threads up to 12% faster** (MNIST8M 5.5–12%, HIGGS 0–10%), 40–44 up to 4.4%, 48 the same (±1.6%). No case is slower beyond the run spread (the worst, dell HIGGS CART at 40 threads, +1.3%).
* **`DT_NUMA=0` is no answer:** at 28 threads on epyc it matches the fix, but from 32 threads on it is 2–12% slower than the fix, and at 48 threads 4–12% slower than the old code.
* **The rerun** of `cluster-cpu-scaling` at 28–44 threads (all three datasets, both nodes) confirms it: MNIST8M CART at 28 threads 22.6× on epyc (was 20.5×) and 20.0× on dell (17.7×); SOREL-20M on dell 23.8× at 36 threads (21.9×); every other point the same or faster.

## November 2026: `--hybrid`'s default `--handoff-rows` from every sweep

The default was `max(512, min(10 × features, 2^D, 16384))` (D: the depth limit). Against the fastest value of every hand-off sweep in `bench/tools/handoff/` (40 cases: all five GPU datasets at depth 10; HIGGS, MNIST8M and SOREL 4M at depths 15-30 and without a limit; H100 and A100; 5 runs of CART and C4.5 a value) it was 3.6% slower on average, more than 3% in 21 cases and up to 20.8% (HIGGS, depth 20, A100: 512 against 2048). Two parts were off:

* **512 is too small.** The narrow datasets were fastest at 1024 in most cases: 512 made SUSY (18 features) 3-5% and HIGGS on the A100 up to 21% slower; HIGGS on the H100 prefers 512, but by 0.7-1.9%.
* **The depth cap only acted at depth 10.** At depths 15-30 the cap 2^D no longer applied, so MNIST8M and SOREL 4M got 7840 and 16384, their no-limit values, while their fastest was 2048-8192: 2-15% slower. With a limit, the GPU stops at level D anyway, so an early hand-off saves it few levels and mostly moves work to the CPU.

Now: 10 × features between 1024 and 16384, and with a depth limit at most 2^D and 4096. On the same 40 cases it is 0.3% slower on average and 4.2% at most (the same HIGGS case, 1024 against 2048), more than 3% only there. The rule is fitted to these sweeps; depths 11-13 are between measurements. The trees do not change, and no benchmark result depends on the default: every `--hybrid` benchmark run takes its measured value from `handoff_rows.json`, except chess, which hands nothing off at depth 10.

## November 2026: less memory for `--hybrid` and `--gpu-only`

Measured against 1f55adb2 on 2026-11-21/22: hopper (H100 PCIe, GPU 2, NUMA node 1, 32 threads, node 1's CPUs first), the whole node, the old and new binaries interleaved, every hopper benchmark case (`--gpu-only` and `--hybrid`, the same flags and `--handoff-rows` as the benchmarks): the 48 depth-10 cases (SUSY, HIGGS, chess 1M-2B, MNIST8M, ECBDL'14 15M, SOREL 4M) 6 times each, the 72 cases of the depth sweep (HIGGS, MNIST8M, SOREL 4M, depth 5-30 and none) 3 times, the closest ones again 10 times. Peak RAM and the GPU's memory are sampled the way `run.py` does (one `nvidia-smi -lms 10`). Every tree's sha256 equals the old one's in every run and `tests/check.sh` passes. The CPU backends (`--optimized`, `--parallel`, `--baseline`) are unchanged.

What changed (CUDA.md, "Hand-offs" and "Memory"):

* **The hybrid's arena is only reserved.** Each hand-off takes a block of it (first fit, its children one after the other with only the columns that can still split them), and a child's block goes back when its CPU subtree is done. Before, the whole arena (8 bytes per value of every column) was touched in the background during the presort.
* **`--hybrid` gives the raw values back** to the OS once the GPU has presorted them (`madvise(MADV_DONTNEED)` on a background thread), when nothing reads them later: one tree, no C4.5 pruning.
* **`--gpu-only` has no 512 MB ring** (it hands nothing to the CPU), and C4.5's distinct values go through a 64 MB buffer, freed with `cudaFree` after the presort.
* **No device copy of the raw values for C4.5's pruning:** `arrangeRows` runs in the column buffer, and with fewer than 32 features the values are uploaded again in the background.

Peak memory, MiB (the GPU's: `memory.used`, with the CUDA context):

| | before | after |
|---|--:|--:|
| `--hybrid` RAM, HIGGS CART depth 10 | 4044 | 1746 |
| `--hybrid` RAM, HIGGS C4.5 no depth limit | 4294 | 1746 |
| `--hybrid` RAM, SUSY CART depth 10 | 1585 | 922 |
| `--hybrid` RAM, chess 1B CART depth 10 | 25447 | 10141 |
| `--hybrid` RAM, MNIST8M C4.5 no depth limit | 73446 | 24844 |
| `--hybrid` RAM, ECBDL'14 15M CART depth 10 | 109055 | 36740 |
| `--hybrid` RAM, SOREL 4M CART no depth limit | 109706 | 36942 |
| `--gpu-only` GPU, HIGGS CART depth 10 | 3413 | 2901 |
| `--gpu-only` GPU, SUSY C4.5 depth 10 | 1705 | 1257 |
| `--gpu-only` GPU, chess 100M CART depth 10 | 3525 | 3013 |
| `--gpu-only` GPU, HIGGS C4.5 with pruning | 4993 | 3519 |

`--gpu-only`'s RAM is unchanged, and so is `--hybrid`'s GPU memory, except with C4.5 pruning (HIGGS 4609 → 3487 MiB). Speed (median training time per case, the new binary against the old): `--gpu-only` +0.1%, `--hybrid` +0.1% (geomeans over the 60 cases of each). No case is more than about 3% slower. The closest are `--hybrid` HIGGS C4.5 at depth 25 and 30: +2.7% and +2.6% (medians of all 33 and 23 runs of each binary in four A/B jobs, 2026-11-22/23, 16-17 ms), each job's own median +1.9 to +5.0%; at depth 20 +0.6%. Keeping the raw values (not giving them back) gains about 1% of that, the rest is the arena's pages being faulted in by the hand-offs. With C4.5 pruning (not a benchmark case), HIGGS and SUSY are 1-7% faster.

The full rerun on 7f98876f (hopper, 2026-11-22/23, jobs 789-793; ampere, 2026-11-23, jobs 806-807; 10 runs a case) grows the same tree as the previous results in every case of every benchmark folder; against those runs of 2026-11-19/20 the times move by -12% to +7%, cuML's (unchanged) by -7% to +7%, so day-to-day changes of the short (0.1-0.3 s) cases are of that size; the same-node A/B above settles them (job 805: the eleven short `--gpu-only` cases that moved most are within ±3%).

On ampere (A100 80 GB, 48 threads; its older results were from f53347a9, so not comparable) a same-node A/B against 81bf6e6c settles it (job 813, 2026-11-23/24, whole node, the two builds interleaved, order reversed every round): every test-set case of `--gpu-only` and `--hybrid` at depth 10 (6 runs) and HIGGS and MNIST8M at depth 5-30 and no limit (3 runs), the same tree everywhere. Geometric mean `--gpu-only` +0.2%, `--hybrid` -2.3%. The four cases above +3% (HIGGS `--gpu-only` CART depth 5 +7.9%, C4.5 depth 5 +3.8%, C4.5 depth 10 +6.2% with two speeds in both builds, `--hybrid` C4.5 depth 25 +4.2%) were measured 10 times more (job 816): -4.1% to -0.1%, pooled with job 813 -0.9% to +1.0%.

Found on the way:

* **The arena's pages on one socket.** Without the background touch, the staging threads (pinned to the GPU's node) touch the arena first when they copy a hand-off in, so all of it lands on node 1 and the CPU subtrees on node 0 read it remotely: SOREL 4M CART at depth 30 was 15-20% slower, MNIST8M without a depth limit 5-8%. Interleaving the arena's pages over the nodes (`mbind(MPOL_INTERLEAVE)`, before any touch) brings both back to within 1-2%. Touching it all up front fixed it too, but kept the RAM; transparent huge pages alone did not.
* **Not for the CPU backends.** Releasing the raw values in `--optimized` and `--parallel` too means their big nodes mark their rows from the sorted entries instead of a scan of the winner's raw column: `--optimized` built chess 100M and 1B 28-48% slower (the whole training 10-27%), `--parallel` C4.5 on SUSY at depth 10 5-10%. They keep the values.
* **Faulting the arena in ahead of the hand-offs did not help.** A thread that populated the arena's pages (`MADV_POPULATE_WRITE`, which writes nothing, so it can run while copies land) ahead of the highest block in use, by 256 MB or 1 GB, or all of it, made hybrid HIGGS 2-113% slower (SUSY 19-50%): it competes with the hand-off copies for the same pages and memory bandwidth inside the timed build, while the old touch ran during the presort.
* **The measurement.** A first test harness polled `nvidia-smi --query-compute-apps` every 20 ms (a new process each time); that alone made hybrid MNIST8M at depth 10 look 3-4% slower (about 0.34 s of CPU time taken from the build). Without it the two binaries take the same time (2358 against 2360 ms).

## November 2026: the GPU setup's fixed cost (mordor3 cluster)

Measured against 2c688938 on 2026-11-16: hopper (H100 PCIe, GPU 2, NUMA node 1, 32 threads) and ampere (A100 80 GB, GPU 0, node 0, 48 threads), whole nodes, baseline and patched binaries interleaved, `--gpu-only`, depth 10, CART unless noted, `--profile` on every run; every tree equal to the baseline's.

**The stall.** Every GPU run idled 14–40 ms between the end of the presort and the first level, in the timed setup. Nsight Systems: the process's first `cudaMallocAsync` (the log table's 512 KB, in `prepareHost()`) blocks the host while the device's memory pool is set up: 27 ms on the H100 node, 9 ms on the RTX 2080 Ti node. `gpuPrepare()`, which already creates the context while the CSV loads, now also makes and frees one 2 MiB block from the pool (with the pool's release threshold set, so it keeps it). The gap is now 0.2–0.6 ms. Medians (runs):

| | before | after | |
|---|--:|--:|--:|
| hopper, chess 10M (10) | 60.7 ms | 25.0 ms | −59% |
| hopper, SUSY (8) | 62.9 ms | 47.3 ms | −25% |
| hopper, HIGGS CART / C4.5 (8) | 126 / 152 ms | 112 / 135 ms | −11% |
| ampere, chess 10M (10) | 35.3 ms | 18.6 ms | −47% |
| ampere, HIGGS (8) | 172 ms | 161 ms | −7% |
| turing (RTX 2080 Ti), chess 10M (5) | 38.2 ms | 30.7 ms | −20% |

The build is unchanged (the same kernels, 1.56 ms busy on chess 10M). On MNIST8M, SOREL 4M and ECBDL 15M the 20 ms is within the upload's spread (below).

**Not changed: putting the training values on the GPU's NUMA node.** The loader's threads on both sockets first-touch the columns, so about half of them sat on the other socket. Binding them to the GPU's node (`mbind`, or `numactl --membind`) gave 100% of the pages there and the same upload rates on hopper (MNIST8M 34–36 GB/s, one run in eight at 52) and 2–3% slower ones on ampere (MNIST8M setup 1.22 → 1.30 s), so it was dropped.

**The H100 upload runs at ~52 or ~35 GB/s: the presort it overlaps slows it, and the overlap still pays.** In the 2026-11-15/16 rerun about half of the MNIST8M and SOREL 4M runs were slow; on 2026-11-16 every MNIST8M run in two jobs was (14 of 14 and 4 of 4, 33–36 GB/s, steady within a job), while ECBDL 15M was fast in 5 of 6. In a slow run the GPU's copy engine is busy 90% of the upload and each 32 MB copy from a staging buffer takes 0.83–0.88 ms (fast: 0.61 ms).

* **The cause: the presort on the GPU at the same time.** `uploadAndPresort()` sorts each feature as soon as its values are up. MNIST8M, with the presort moved after the whole upload (a test build, 4 runs each, interleaved, same trees): the values upload at 42–55 GB/s instead of 37–38, but the setup takes 0.85–1.0 s instead of 0.68–0.70 s. The overlap stays.
* **The staged copy itself is not the limit:** `uploadStaged()` rebuilt outside ./tree (the same `ThreadPool`, 16 copiers on the GPU's node, 4 × 32 MB `cudaMallocHost` buffers, 12–25 GB pageable source on 4 KB or 2 MB pages, buffers made before or during the source's first touch) uploads at 51–54 GB/s in every process; the DMA alone from those buffers gives 55.5 GB/s in each of 50 processes, on either stream and from either socket's CPUs.
* **No setting helps:** in that rebuild 8 copiers give 34 GB/s and 4 give 22; 8 MB buffers 25 GB/s, 4 MB 15 (a fixed ~0.15 ms per chunk to start the copiers); non-temporal stores the same as `memcpy`. With 32 MB buffers the 45 MB L3 makes no difference.
* **Ruled out:** the PCIe link (Gen5 x16 on all four H100s); page placement and NUMA balancing (`numa_balancing` is 1 on both GPU nodes: during an upload only a few hundred pages take hinting faults or move, and binding the values to the GPU's node changed nothing, above); the IOMMU (it translates, DMA-FQ, but the rebuild's buffers on scattered or 2 MB pages upload alike).
* **Not explained:** why the slowdown varies between jobs (half the runs in one, all in another). In the rebuild, GPU work queued thousands of launches deep (sorts, device-to-device copies) also slows the CPU's copies into the staging buffers, even with no upload (36 instead of 57–78 GB/s), while one long kernel does not, whether compute-only (90 W) or memory-bound on 8–32 SMs (120–169 W). ./tree queues a few kernels per feature, so this need not be the same effect.

For the benchmarks: the H100's setup on wide datasets carries this spread; run such cases several times per job and report the spread.

## November 2026: open: C4.5 on big chess runs at two speeds (mordor3 cluster)

Found in the 5-run rerun of 2026-11-15/16 at f53347a9 (`src/` = d2957ff2), `--parallel` with 48 threads ([cluster-profiling](../bench/cluster-profiling/BENCHMARK.md#c45-on-big-chess-two-speeds)). C4.5 on chess 500M–2000M takes one of two times from run to run, on epyc1 and dell1 alike: epyc's build on chess 1000M 1.13–1.15 s or 1.40–1.47 s, on chess 2000M 2.42 s or 3.0 s (20–40% min to max). CART on the same data spreads at most 6%; the runs at ec77727 spread 5–8% on this case.

- **The same work:** every run grows the same tree, with the same sweep and partition time in `--profile`. The presort is steady.
- **Where the time goes:** the slow runs have more "other" and idle thread time (chess 2000M: 31.6 against 7.7 thread-seconds of other, 15.6 against 7.9 idle); on dell they also spend more system time (121 against 83 s), on epyc system time does not follow the slow runs.
- **Not yet known:** a C4.5-only step outside the sweeps and partitions (its distinct-value bookkeeping, or an allocation that page-faults in some runs), or scheduling. Even the slow runs are 2.5–3× faster than at ec77727.

## November 2026: four suggestions merged (mordor3 cluster)

The items of SUGGESTIONS.MD (written from main at a7990141), each on its own
branch, measured against a7990141 with `bench/tools/cluster/ab.sh` on whole nodes,
old and new binaries interleaved, 3 rounds x 3 trees (medians of 9 runs). Cases: `-d 10` unpruned ("d10") and full
depth (CART `--prune 1e-5`, C4.5 `--prune 0.25`) on HIGGS, SUSY,
chess_100m, covertype, MNIST8M, ECBDL'14 15M and SOREL-20M 4M; on the CPU
without SOREL 4M and ECBDL 15M C4.5 at full depth. One thread is
`taskset -c 0 --optimized` on HIGGS, SUSY, chess_100m and covertype. Every
tree's sha256 equals main's in every run, `tests/check.sh` passes for
`./tree` and `./tree_cpu`, and no existing kernel's register count changed.

Merged:

* **C1, the presort's big columns in cache** (CPU.md, "Sort once"): one
  scatter of the raw rows into buckets by the top key bits, then each bucket
  sorted where it lies. Presort on dell3, 48 threads: HIGGS 0.27 → 0.20 s,
  chess_100m 0.23 → 0.16 s, ECBDL 15M 2.8 → 2.2 s. Trees at 48 threads:
  epyc1 -5.9% to -6.9% geomean, dell1 -5.8% (chess -12 to -23%, HIGGS -4 to
  -11%, ECBDL, SOREL and MNIST8M -5 to -9% at depth 10). On one thread it was
  1-8% slower on the presort, so one thread keeps the LSD sort; that left the
  old code's column parts and chunked counts unreachable, and they were
  removed. Peak RSS (epyc1, 48 threads): +0.01 to +0.07 GiB on HIGGS, SUSY and
  covertype, +0.18 GiB on chess_100m (3.96 → 4.15 GiB, every feature in its
  own slot), +0.4 GiB on SOREL 4M (108 GiB), unchanged on MNIST8M and ECBDL.
* **G1, tiles without a cut** (CUDA.md, "One level"): `tileExactKernel`
  returns at once for a tile of a multi-tile segment whose `tileTries` is 0.
  Per item, hybrid / GPU-only: -10.3% / -10.3% geomean on the A100, -12.5% /
  -11.5% on the H100; MNIST8M -28 to -44%, ECBDL 15M -13 to -18%, SOREL 4M
  -10 to -16%.
* **G2, CART's tile bound against the node's best**: the lower bound of a
  segment is the best exact gain known for any feature of its node (two
  small kernels, an atomic max per node). Per item, hybrid / GPU-only: -2.5%
  / -2.9% on the A100, -3.2% / -3.8% on the H100; CART on HIGGS -8 to -17%,
  ECBDL 15M -12 to -17%, SOREL 4M -12 to -15%, SUSY -2 to -9%.
* **G10, kernels for 7 and 10 classes**: MNIST8M ran the 16-class kernels.
  `tileExactKernel<10>` has 64 registers (80 for 16). MNIST8M -16 to -27%,
  geomean -2.7% / -3.5% on the A100, -4.0% / -4.7% on the H100.

All four together against main (train ms, medians of 9 runs):

| case | epyc1 48 threads | dell1 48 threads | H100 hybrid | H100 GPU-only | A100 hybrid | A100 GPU-only |
|---|--:|--:|--:|--:|--:|--:|
| HIGGS CART d10 | 340 → 312 (-8%) | 525 → 480 (-9%) | 131 → 116 (-11%) | 124 → 108 (-13%) | 197 → 177 (-10%) | 188 → 167 (-11%) |
| HIGGS CART full | 562 → 541 (-4%) | 830 → 775 (-7%) | 308 → 288 (-7%) | 318 → 296 (-7%) | 424 → 388 (-9%) | 464 → 440 (-5%) |
| HIGGS C4.5 d10 | 371 → 346 (-7%) | 634 → 581 (-8%) | 135 → 130 (-3%) | 133 → 126 (-6%) | 205 → 199 (-3%) | 197 → 190 (-4%) |
| HIGGS C4.5 full | 1090 → 1072 (-2%) | 1584 → 1528 (-4%) | 1007 → 1127 (+12%)¹ | 1796 → 1858 (+3%) | 1030 → 1026 (-0%) | 1896 → 1885 (-1%) |
| SUSY CART d10 | 135 → 134 (-1%) | 186 → 184 (-1%) | 50 → 50 (+0%) | 49 → 46 (-7%) | 77 → 70 (-9%) | 71 → 65 (-9%) |
| SUSY CART full | 204 → 200 (-2%) | 273 → 266 (-3%) | 128 → 122 (-5%) | 137 → 134 (-2%) | 175 → 162 (-7%) | 194 → 191 (-1%) |
| SUSY C4.5 d10 | 152 → 147 (-3%) | 219 → 213 (-3%) | 58 → 56 (-4%) | 57 → 55 (-3%) | 85 → 82 (-4%) | 80 → 78 (-3%) |
| SUSY C4.5 full | 348 → 344 (-1%) | 472 → 462 (-2%) | 289 → 282 (-2%) | 326 → 337 (+3%) | 342 → 342 (+0%) | 369 → 367 (-1%) |
| chess_100m CART d10 | 167 → 159 (-5%) | 340 → 302 (-11%) | 61 → 63 (+3%) | 58 → 59 (+1%) | 101 → 102 (+1%) | 96 → 94 (-2%) |
| chess_100m CART full | 191 → 132 (-31%) | 336 → 294 (-12%) | 58 → 59 (+2%) | 60 → 57 (-5%) | 93 → 95 (+2%) | 94 → 94 (+0%) |
| chess_100m C4.5 d10 | 240 → 175 (-27%) | 379 → 360 (-5%) | 61 → 60 (-0%) | 58 → 55 (-4%) | 103 → 102 (-1%) | 96 → 94 (-2%) |
| chess_100m C4.5 full | 504 → 445 (-12%) | 962 → 897 (-7%) | 412 → 404 (-2%) | 432 → 438 (+1%) | 442 → 444 (+1%) | 443 → 444 (+0%) |
| covertype CART d10 | 24 → 26 (+11%) | 35 → 34 (-2%) | 28 → 28 (+0%) | 29 → 27 (-6%) | 41 → 40 (-1%) | 38 → 35 (-9%) |
| covertype CART full | 38 → 38 (-1%) | 48 → 50 (+2%) | 52 → 51 (-3%) | 46 → 44 (-5%) | 68 → 70 (+3%) | 61 → 59 (-3%) |
| covertype C4.5 d10 | 29 → 25 (-14%) | 40 → 43 (+8%) | 30 → 28 (-6%) | 30 → 28 (-9%) | 41 → 38 (-6%) | 41 → 36 (-12%) |
| covertype C4.5 full | 107 → 108 (+0%) | 128 → 124 (-3%) | 102 → 97 (-5%) | 109 → 106 (-3%) | 192 → 186 (-3%) | 193 → 191 (-1%) |
| MNIST8M CART d10 | 3315 → 3133 (-5%) | 5643 → 5333 (-5%) | 3639 → 1912 (-47%) | 3642 → 1911 (-48%) | 5177 → 3151 (-39%) | 5138 → 3080 (-40%) |
| MNIST8M CART full | 10260 → 10132 (-1%) | 16937 → 16711 (-1%) | 12253 → 6284 (-49%) | 12584 → 6384 (-49%) | 15120 → 8492 (-44%) | 15450 → 8666 (-44%) |
| MNIST8M C4.5 d10 | 3485 → 3308 (-5%) | 6222 → 5860 (-6%) | 3782 → 1897 (-50%) | 3814 → 1909 (-50%) | 5180 → 3050 (-41%) | 5198 → 3113 (-40%) |
| MNIST8M C4.5 full | 18181 → 18195 (+0%) | 29347 → 29402 (+0%) | 22113 → 11489 (-48%) | 27864 → 16351 (-41%) | 25596 → 14900 (-42%) | 30887 → 19573 (-37%) |
| ECBDL 15M CART d10 | 4744 → 4424 (-7%) | 7960 → 7497 (-6%) | 2946 → 2409 (-18%) | 2944 → 2407 (-18%) | 4958 → 4222 (-15%) | 4976 → 4181 (-16%) |
| ECBDL 15M CART full | 11481 → 11141 (-3%) | 18666 → 18290 (-2%) | 6744 → 5654 (-16%) | 6789 → 5701 (-16%) | 10252 → 8759 (-15%) | 10221 → 8756 (-14%) |
| ECBDL 15M C4.5 d10 | 5039 → 4639 (-8%) | 9066 → 8672 (-4%) | 2965 → 2423 (-18%) | 2969 → 2427 (-18%) | 4937 → 4241 (-14%) | 5023 → 4287 (-15%) |
| SOREL 4M CART d10 | 5415 → 4949 (-9%) | 8737 → 8227 (-6%) | 2776 → 2368 (-15%) | 2790 → 2373 (-15%) | 4791 → 4182 (-13%) | 4755 → 4197 (-12%) |
| SOREL 4M C4.5 d10 | 5485 → 4967 (-9%) | 9675 → 9000 (-7%) | 3255 → 2728 (-16%) | 3248 → 2731 (-16%) | 5193 → 4532 (-13%) | 5252 → 4493 (-14%) |
| **geomean** | **-6.5%** | **-4.2%** | **-14.5%** | **-15.2%** | **-12.7%** | **-13.0%** |

¹ Two modes on the H100 node, about 980 and 1,160 ms, for both binaries;
8 more rounds of this case alone: 1,162 → 1,156 ms (-0.5%, 24 runs each).

One thread (epyc2, dell2): +0.2% geomean on both, every case within ±1.3%
(C1 is off there, the GPU items do not run). Peak VRAM, sampled every 0.2 s:
the same for main and the merge on every case long enough to sample (the new
per-node array of G2 is 8 bytes per node of a level). The largest is SOREL 4M,
78,164 MiB of the H100's 81,559 MiB and 78,126 of the A100's 81,920 MiB;
MNIST8M C4.5 full 75,582 MiB, ECBDL 15M 75,246 MiB: the GPU samples still
fit on both nodes' 80 GB GPUs. Host peak RSS of the GPU runs: within 0.01 GiB.

Tried and dropped (same trees in every case):

* **G2 on the CPU** (the best gain of the features swept so far on one
  thread, minus 1e-8, as a floor in the sweeps' skip tests): 48 threads
  epyc1 +0.7% geomean (chess C4.5 d10 +14%), dell1 -1.4%; one thread epyc2
  +0.8% (HIGGS and SUSY +3-4%).
* **G3, a tile bound for more than two classes** (`maxGainStep / n` per row
  moved, launched on levels of 1M+ rows; a different, looser bound than the one
  for any number of classes in use since December 2026): MNIST8M d10 -2 to -4%, nothing
  else; geomean -0.4% / -0.5% (hybrid A100 / H100), -0.4% / -0.1% (GPU-only).
* **G4, per-thread left bitmaps for the hybrid's CPU subtrees**: -0.3% (A100)
  and +0.1% (H100) geomean, no case beyond noise.
* **G9, no arena zero-fill for depth-limited trees that hand off almost
  nothing**: -1.1% (A100; depth-10 HIGGS, SUSY and chess -4 to -7%) and +0.1%
  (H100).
* **C2, the count table only where it is read** (none for multi-class data
  or `--parallel` Gini): 48 threads -0.3% (epyc1) and -0.9% (dell1), one
  thread -1.3% (dell2; chess CART -6.6%).
* **C3, `cutGain` reading the big `c·log2 c` table**: 48 threads +0.5% and
  0.0%, one thread -0.9% (C4.5 1-4% faster on dell2).
* **C4, per-node work by the node's features**: +0.3% (epyc2) and -0.2%
  (dell1) at 48 threads, +0.2% on one thread, +0.1% / -0.2% hybrid.
* **C5, C4.5's skipped blocks counted with SSE2**: GCC already vectorized
  the loop (2-wide); +0.5%, -0.5%, +0.3%.

C2 and C3 were faster on one thread but within noise on 48; they were not
merged with the four above. B1's CPU gate (`moveRows()` on 4-byte words) is
in SUGGESTIONS.MD.

## November 2026: CUDA kernels for small nodes (mordor3 cluster)

The small-node work of `worktree-numa-gpu` (docs/CUDA.md, "Small nodes"):
a warp instead of a block per segment on levels whose segments have at most
32 tiles, one warp per tile and per partition unit for nodes of at most 256
rows (their tiles numbered last in the level, so the block kernels read no
list of tiles), the level loop's host work in parts on the pool with
page-locked buffers that grow in place, and the GPU code loaded with the
context. Its NUMA placement of the hybrid's CPU side was dropped (within
noise, see CUDA.md). Measured against main at dbc2b2a7 on GPU 2 of each node
(an H100 PCIe on socket 1, an A100 40 GB on socket 1; the A100 is too small
for SOREL and MNIST8M), 3 rounds x 3 trees, interleaved; train ms, medians;
unpruned everywhere, "d10" is `-d 10`. Every tree is main's.

| case | H100 hybrid | A100 hybrid | H100 GPU-only | A100 GPU-only |
|---|--:|--:|--:|--:|
| HIGGS CART d10 | 127 → 124 (-2%) | 260 → 259 (-0%) | 125 → 124 (-1%) | 257 → 243 (-6%) |
| HIGGS C4.5 d10 | 135 → 132 (-3%) | 268 → 272 (+2%) | 135 → 133 (-2%) | 272 → 258 (-5%) |
| HIGGS CART full | 710 → 707 (-0%) | 978 → 982 (+0%) | 3203 → 1138 (-64%) | 4031 → 1636 (-59%) |
| HIGGS C4.5 full | 607 → 611 (+1%) | 823 → 809 (-2%) | 2083 → 1271 (-39%) | 2901 → 1580 (-46%) |
| SUSY CART full | 220 → 219 (-0%) | 323 → 318 (-2%) | 819 → 464 (-43%) | 1204 → 654 (-46%) |
| SUSY C4.5 full | 110 → 106 (-4%) | 211 → 215 (+2%) | 129 → 121 (-6%) | 246 → 235 (-4%) |
| chess_100m CART d10 | 58 → 56 (-3%) | 119 → 121 (+1%) | 58 → 56 (-3%) | 119 → 116 (-2%) |
| chess_100m C4.5 d10 | 64 → 57 (-10%) | 131 → 123 (-6%) | 63 → 56 (-12%) | 129 → 117 (-9%) |
| covertype C4.5 full | 59 → 58 (-2%) | 91 → 96 (+6%)¹ | 73 → 64 (-12%) | 126 → 106 (-16%) |
| covertype CART full | 54 → 55 (+1%) | 85 → 88 (+3%)¹ | 70 → 55 (-21%) | 112 → 90 (-20%) |
| SOREL 4M C4.5 d10 | 3286 → 3451 (+5%)² | | 3284 → 3222 (-2%) | |
| SOREL 4M CART d10 | 2788 → 2759 (-1%) | | 2833 → 2780 (-2%) | |
| MNIST8M C4.5 d10 | 3733 → 3695 (-1%) | | 3773 → 3722 (-1%) | |
| MNIST8M CART d10 | 3600 → 3589 (-0%) | | 3606 → 3584 (-1%) | |

¹ Runs spread ±6%; 8 rounds x 5 trees of covertype alone: C4.5 93 → 94
(+2%), CART 89 → 88 (-1%).
² The GPU setup (the upload of the CSV's values) of single runs, 1.04-1.36 s
for both; the build was 2.18-2.19 s against main's 2.20-2.22 s.

Tried on the way:

* **The NUMA placement** of the branch (pool workers pinned by node with a
  queue per node, the level loop and CUDA's callback thread on the GPU's
  node, a hand-off arena per node), about 400 lines: hybrid -3.5..+2.2%
  (H100) and -1.5..+0.6% (A100) with against without; GPU-only HIGGS and
  SUSY full depth 5-8% faster with it on the A100 but 4-7% slower on the
  H100. Pinning only the level loop to the GPU's node: within noise.
* **A list of tiles** for the block kernels (the large nodes' tiles of a
  level with small ones): `tileExactKernel` 69 registers instead of 62 for
  two classes, and SOREL's depth-10 trees 3% (hybrid) and 7-10% (GPU-only)
  slower on the H100; taking the warp path only when small nodes hold half
  a level's tiles fixed SOREL but left MNIST8M's GPU-only CART 3% slower and
  SUSY C4.5 on the A100 9%. Numbering the small nodes' tiles last needs no
  list.

## November 2026: per-thread marks, multi-class fused sweeps, chunked sweeps (mordor3 cluster)

Four changes to the CPU builder, measured on whole nodes against main at
55d83a48 (2x EPYC 9255 "epyc", 2x Xeon Gold 6542Y "dell1", 48 threads; one
thread is `taskset -c 0 --optimized`). Every `--dump` equals main's, also with
the chunked sweep's thresholds lowered to 1K rows and 64-cut chunks (many
near-tie resweeps; HIGGS and SUSY full depth, chess, covertype), and
`tests/check.sh` passes for `./tree_cpu` and for `./tree` with CUDA
(turing).

* **Per-thread left bitmaps.** The rows going left of a node partitioned out
  of place were marked with atomics in one bitmap shared by all threads, so
  every 64-byte line held rows of all the nodes being split at once: on 48
  threads `mark` took 12-17x its one-thread time (HIGGS 2.3 thread-seconds
  per tree on epyc, 5.1 on dell). Now the splitting thread marks its node in
  its own bitmap with plain stores, and a node with at least 1/8 of all rows
  is marked from the winner's raw column (`value <= leftValue` for every row,
  sequential reads, all threads). In-place nodes use the bitmap too with a
  pool; one thread keeps the `goesLeft` bytes for them (a byte store does not
  load its line, a bit does: HIGGS full depth 1.7% slower on one thread with
  the bitmap). 4 to 32 for the 1/8 were the same within noise on HIGGS, SUSY
  and chess_100m; 1/2 left the second level's marks on one thread (dell
  chess_100m 20% slower).
* **Multi-class children swept during the partition** (`KClassSweep`, the
  resumable form of `scanFeatureK`'s loop): MNIST8M's children were swept
  after their parent's partition, reading every column twice per level.
  With the class count a member instead of a constant, the class loops did
  not unroll (cachegrind: 35% more instructions in covertype's sweeps, one
  thread 2-4% slower); it is a constant for `FixedK` now. Fused on one
  thread too, MNIST8M was 2-3% slower on epyc but 6% faster on dell3
  (covertype C4.5 +1.6% / -4.8%): one thread keeps main's separate sweeps,
  so that no case is slower than main.
* **Chunked sweeps for few features** (`sweepInChunks()`): unfused sweeps of
  two-class nodes of 2^20+ rows ran a feature per thread, so chess (2
  features) used 2 of 48 threads for its root, SUSY 18. Now every column is
  cut into chunks of 32K cuts for all threads, and the chunks are joined in
  order so that the result, near-ties included, is the sequential sweep's
  (see the comment there). Started at -inf, a chunk got no help from the
  sweep's bounds: chess spent 6x the sweep thread-seconds. Each chunk starts
  from a lower bound of the best gain so far instead (an earlier chunk's
  last cut, minus 2 kTieEps), which keeps the result and the bounds.
* **One count table**: the sweep's table of `c·log2 c` (entropy) or `1/c`
  (Gini), not both: on chess_100m 800 MB and 0.25 thread-seconds less
  (train -8.5% at 48 threads, peak RSS 4.68 -> 3.96 GiB).

Train ms, medians of interleaved runs in one job per node;
`-d 10`, unpruned, unless "full" (no depth limit, pruned: CART `--prune 1e-5`,
C4.5 `--prune 0.25`):

| case | epyc main | epyc new | dell1 main | dell1 new |
|---|--:|--:|--:|--:|
| chess_100m C4.5 48 threads | 405 | 269 (-33%) | 832 | 391 (-53%) |
| chess_100m C4.5 full 48 threads | 668 | 482 (-28%) | 1442 | 997 (-31%) |
| chess_100m CART 48 threads | 360 | 205 (-43%) | 641 | 306 (-52%) |
| chess_100m CART full 48 threads | 339 | 224 (-34%) | 654 | 353 (-46%) |
| covertype C4.5 48 threads | 34 | 28 (-19%) | 63 | 53 (-15%) |
| covertype CART 48 threads | 48 | 30 (-38%) | 62 | 51 (-18%) |
| higgs C4.5 48 threads | 485 | 366 (-25%) | 786 | 708 (-10%) |
| higgs C4.5 full 48 threads | 1428 | 1120 (-22%) | 2088 | 1806 (-14%) |
| higgs CART 48 threads | 481 | 338 (-30%) | 741 | 570 (-23%) |
| higgs CART full 48 threads | 889 | 566 (-36%) | 1175 | 925 (-21%) |
| susy C4.5 48 threads | 211 | 156 (-26%) | 312 | 272 (-13%) |
| susy C4.5 full 48 threads | 458 | 371 (-19%) | 704 | 593 (-16%) |
| susy CART 48 threads | 232 | 146 (-37%) | 306 | 235 (-23%) |
| susy CART full 48 threads | 388 | 210 (-46%) | 471 | 330 (-30%) |
| chess_100m CART 1 thread | 2868 | 2128 (-26%) | 5523 | 4128 (-25%) |
| higgs C4.5 full 1 thread | 29480 | 29122 (-1%) | 42389 | 41936 (-1%) |
| higgs CART 1 thread | 8048 | 7870 (-2%) | 13080 | 12606 (-4%) |
| susy C4.5 full 1 thread | 5690 | 5589 (-2%) | 8532 | 8443 (-1%) |
| susy CART 1 thread | 2648 | 2610 (-1%) | 3953 | 3910 (-1%) |
| covertype C4.5 1 thread (dell3) | 344 | 339 (-2%) | 601 | 615 (+2%) |
| covertype CART 1 thread (dell3) | 321 | 316 (-2%) | 516 | 518 (+0%) |
| mnist8m C4.5 1 thread (dell3) | 113989 | 113827 (-0%) | 204541 | 204555 (+0%) |
| mnist8m CART 1 thread (dell3) | 114934 | 115161 (+0%) | 201246 | 201188 (-0%) |
| ecbdl_15m C4.5 48 threads | 5010 | 5032 (+0%) | 9329 | 9285 (-0%) |
| ecbdl_15m CART 48 threads | 4800 | 4738 (-1%) | 8244 | 8156 (-1%) |
| mnist8m C4.5 48 threads | 4451 | 3480 (-22%) | 7839 | 6217 (-21%) |
| mnist8m CART 48 threads | 4271 | 3302 (-23%) | 7426 | 5730 (-23%) |

Rows marked dell3: their dell columns are from dell3 (half dell1's memory
channels), and they had 1-3 runs per node; the other rows 5 runs, MNIST8M
and ECBDL 15M at 48 threads 3.

ECBDL 15M has more features (631) than threads, and its marks were a small
share: nothing changed. Peak RSS: HIGGS 5.6 GiB as before (the bitmaps add
1.3 MB per thread), chess_100m 4.68 -> 3.96 GiB.

Tried and dropped:

* **Blocks for every 2^20+ node whose columns to move are at most the
  threads** (`kFewColumns` 8 -> 1, or 2), now that the children's sweeps
  would be chunked: HIGGS CART 7.5% slower (1), mixed and within noise (2).
* **Presort write-combining** in the radix scatter for 1M+ rows, with or
  without parts shared by idle threads for the last columns: HIGGS -6..+2%,
  SUSY -4..+9%, one thread up to +10% (epyc). The presort is now the largest
  part of a 48-thread HIGGS or chess tree (38% and 62%); its last 30 ms on
  HIGGS run on 2-4 threads.
* **`-march=x86-64-v3` / `-march=native`** (with `-ffp-contract=off`):
  one-thread C4.5 5-7% slower on epyc, 2-5% faster on dell; within noise on
  48 threads.

## November 2026: one exact sweep on every GPU and CPU

The CUDA grower had two ways to score cuts, picked from the GPU's FP32:FP64
ratio: one exact double-precision sweep (H100, A100: every result so far), or
a single-precision estimate of every cut followed by the exact gain of the
cuts within a proven error bound of the node's best (two-pass, for consumer
GPUs). Measured on the cluster with `--gpu-sweep` forcing each mode (main at
1e65506, 7 interleaved runs per case, `-d 10`, unpruned, hybrid and
`--gpu-only`; build time median, ms; the profiles' sweep kernels agree):

| Dataset | Algorithm | H100 one-pass | H100 two-pass | A100 one-pass | A100 two-pass |
|---|---|---:|---:|---:|---:|
| HIGGS | CART | 80 | 76 (−5%) | 113 | 105 (−7%) |
| HIGGS | C4.5 | 85 | 80 (−7%) | 117 | 110 (−5%) |
| MNIST8M | CART | 3086 | 3009 (−3%) | 3948 | 3847 (−3%) |
| MNIST8M | C4.5 | 3196 | 3567 (+12%) | 4076 | 4367 (+7%) |
| SOREL 4M | CART | 2107 | 2073 (−2%) | 2952 | 2876 (−3%) |
| SOREL 4M | C4.5 | 2235 | 2204 (−1%) | 3149 | 3078 (−2%) |
| ECBDL'14 15M | CART | 2259 | 2231 (−1%) | 3192 | 3114 (−2%) |
| ECBDL'14 15M | C4.5 | 2273 | 2242 (−1%) | 3227 | 3142 (−3%) |

(Hybrid; `--gpu-only` is within 1% of it.) The float pass saves 30–70 ms
of sweep kernels on the big two-class sets, but it keeps candidates only for
up to 8 classes: on MNIST8M (10 classes) the exact pass sweeps the surviving
tiles again, which costs C4.5 210–440 ms. Over all 16 cases one-pass was 1.3%
faster on the H100 and 0.4% slower on the A100. Two-pass was removed (its
kernels, buffers and `--gpu-sweep`), so every GPU runs the same, simpler
code.

The CPU sweep then went the same way: until 7a7aae20 it computed a cheap
running estimate of every cut (tabled reciprocals, running sums of
`c·log2 c`) and gave `cutGain` only to buffered candidates within a proven
error bound of the best. Now every cut that the boundary-point rule leaves
gets `cutGain` in double precision, as on the GPU; the two-class block bound
(the CPU's `tileBoundKernel`), blocks without a threshold and the
`maxGainStep` skip stay, since they only rule out cuts. Against main at
e1cb9498 (c45-perf merged), 5 interleaved runs per case, build ms median;
serial is `taskset -c 0 --optimized`, parallel `--parallel --threads 48`,
`-d 10`, unpruned, unless "full" (full depth, pruned: CART `--prune 1e-5`,
C4.5 `--prune 0.25`); all 20 trees
identical:

| case | epyc main | epyc exact | dell main | dell exact |
|---|--:|--:|--:|--:|
| HIGGS CART serial | 5933 | 6202 (+4.5%) | 9297 | 9481 (+2.0%) |
| HIGGS C4.5 serial | 5538 | 5564 (+0.5%) | 8806 | 8862 (+0.6%) |
| HIGGS CART parallel | 353 | 364 (+3.1%) | 523 | 523 (0.0%) |
| HIGGS C4.5 parallel | 329 | 333 (+1.4%) | 548 | 534 (−2.5%) |
| HIGGS CART full parallel | 740 | 761 (+2.8%) | 925 | 949 (+2.6%) |
| HIGGS C4.5 full parallel | 1053 | 1093 (+3.8%) | 1421 | 1504 (+5.8%) |
| MNIST8M CART serial | 87115 | 85308 (−2.1%) | 155099 | 148931 (−4.0%) |
| MNIST8M C4.5 serial | 83250 | 81562 (−2.0%) | 152741 | 146024 (−4.4%) |
| MNIST8M CART parallel | 3562 | 3547 (−0.4%) | 6049 | 5882 (−2.8%) |
| MNIST8M C4.5 parallel | 3494 | 3447 (−1.4%) | 5983 | 5815 (−2.8%) |

With two classes the estimate still paid a little (the exact Gini needs two
divisions per cut, entropy `log2` above 65,536), with more classes the
exact sweep is faster (no running sums to keep, no candidate copies). The
differences are small either way, so the simpler sweep was kept.

## November 2026: the CPU sweeps and partitions after the grower split (mordor3 cluster)

After a4d89adf (cpu_builder.cpp split into presort, cpu_sweep and
cpu_builder), one-thread C4.5 on HIGGS built in 19.1 s on dell against
16.6 s before (ebbea71); epyc and CART did not move. `--profile` put the
whole loss in the partition half of `partition_sweep` (8.65 → 11.33 s; the
sweeps, 7.6 s, unchanged). The two-class sweep compiled to the same code. But
`partitionAndSweep<Entropy, true>` grew from 2490 to 3382 bytes: with
`sweepSetup()` now out of line, GCC 13 inlined the staging buffers'
`flush()` into it. Its loop already kept the two buffers' sizes in memory
(a store and a reload per entry), and with the inlined flush that cost the
3 s on the Xeon 6542Y (no PMU counters there, so the exact stall is not
known). Marking `flush()` noinline gave back 16.5 s. The fix that went in
does not depend on what GCC inlines: entries go to the buffers in runs that
cannot fill one, with the sizes in registers, and full buffers are flushed
between runs (8dedb431). MNIST8M's one-thread C4.5 on epyc was also slower
after the split (sweep 48 → 60 s in `--profile`) with the same instructions in
`scanFeatureK`, so most likely code or data placement; the changes below
replace that code.

Every change keeps the trees: the `--dump` of every run below has the same
SHA-256 as ec77727's, `tests/check.sh` passes for `./tree_cpu` (dell3) and
`./tree` with the CUDA backend (hopper), and the CUDA build compiles for
sm_75/80/90. In the order of the commits, one-thread build on dell's HIGGS
C4.5 (interleaved runs in separate jobs):

* **Staging runs** (8dedb431): 19.17 → 16.10 s, back to ebbea71's 16.59 s.
* **Blocks without a threshold** (f94a9158). C4.5's 1e-5 gap makes most
  16-cut blocks of HIGGS's sweeps hold no allowed threshold; the values are
  sorted, so first-to-last of the block decides it, before the corner bound
  is computed: 16.10 → 9.92 s (SUSY C4.5 2.95 → 2.72 s). CART has no gap and
  is unaffected.
* **No branch on the row's side** in the out-of-place partition (41c2f03d,
  `moveRows()`, shared with `partitionInBlocks`): GCC made `isLeft ? left :
  right` a branch that an even split mispredicts on every other row; the
  target index is now a mask. With **galloping runs** in `scanFeatureK`
  (2c81e137: a run of values within the gap is crossed in doubling steps,
  so most of its rows are counted without comparisons) and **64-bit entry
  moves** (94f33242), MNIST8M one-thread build 236 → 156 s on dell and 188 →
  95 s on epyc (C4.5), CART 263 → 159 s and 205 → 97 s. HIGGS C4.5 on dell
  within noise of the step before; on epyc 8.9 s after the staging runs →
  6.6 s with the gap skip and these three.
* **A full block's class-1 count in a fixed-count loop** (f49ab9d4, which GCC
  vectorizes) and **four counter lanes for the rows of a run** (c444d72c):
  dell HIGGS C4.5 10.1 → 8.8 s, epyc 6.6 → 5.5 s, MNIST8M epyc C4.5 95 →
  83 s.

Final A/B, `-d 10`, unpruned, build ms, interleaved in one job per node
(HIGGS/SUSY 4 runs, MNIST8M/ECBDL 15M 3, ECBDL 15M one-thread 1); one thread
is `taskset -c 0 --optimized`, 48 is `--parallel --threads 48`; CV ≤ 1.3% for
one thread, ≤ 12% at 48 threads (SUSY):

Build seconds; the change is against f1fe270.

| case | threads | dell ec77727 | dell f1fe270 | dell c45-perf | epyc ec77727 | epyc f1fe270 | epyc c45-perf |
|---|--:|--:|--:|--:|--:|--:|--:|
| HIGGS C4.5 | 1 | 16.60 | 19.13 | **8.75** (-54%) | 9.97 | 10.11 | **5.54** (-45%) |
| HIGGS CART | 1 | 12.18 | 12.15 | **9.35** (-23%) | 8.62 | 8.58 | **5.94** (-31%) |
| SUSY C4.5 | 1 | 3.10 | 3.14 | **2.57** (-18%) | 2.42 | 2.48 | **1.79** (-28%) |
| SUSY CART | 1 | 2.94 | 2.92 | **2.68** (-8%) | 2.31 | 2.33 | **1.93** (-17%) |
| MNIST8M C4.5 | 1 | 238 | 239 | **154** (-36%) | 176 | 188 | **83.0** (-56%) |
| MNIST8M CART | 1 | 266 | 266 | **157** (-41%) | 204 | 205 | **87.3** (-57%) |
| ECBDL 15M C4.5 | 1 | 346 | 363 | **185** (-49%) | 235 | 235 | **108** (-54%) |
| ECBDL 15M CART | 1 | 283 | 285 | **185** (-35%) | 186 | 188 | **104** (-45%) |
| HIGGS C4.5 | 48 | 0.75 | 0.89 | **0.61** (-32%) | 0.48 | 0.45 | **0.34** (-26%) |
| HIGGS CART | 48 | 0.62 | 0.62 | **0.57** (-8%) | 0.48 | 0.47 | **0.35** (-25%) |
| SUSY C4.5 | 48 | 0.24 | 0.26 | **0.22** (-16%) | 0.19 | 0.17 | **0.16** (-7%) |
| SUSY CART | 48 | 0.25 | 0.25 | **0.23** (-6%) | 0.20 | 0.18 | **0.18** (-1%) |
| MNIST8M C4.5 | 48 | 9.88 | 9.72 | **9.38** (-3%) | 4.64 | 4.88 | **3.50** (-28%) |
| MNIST8M CART | 48 | 9.88 | 9.78 | **9.33** (-5%) | 5.15 | 5.16 | **3.54** (-31%) |
| ECBDL 15M C4.5 | 48 | 10.86 | 11.06 | **9.10** (-18%) | 6.28 | 6.30 | **3.44** (-45%) |
| ECBDL 15M CART | 48 | 9.81 | 9.87 | **9.01** (-9%) | 5.16 | 5.17 | **3.58** (-31%) |

Tried and dropped (same trees in every case):

* **`flush()` noinline** fixes the regression (16.53 s) but leaves the
  sizes in memory; superseded by the staging runs.
* **`sweepSetup()` inline again, `-falign-loops=64`**: no change.
* **Plain stores instead of non-temporal ones** in the partitions: slower on
  both nodes (dell HIGGS C4.5 10.1 → 11.4 s, epyc 6.6 → 7.0 s, MNIST8M 1-4%).
* **Bounding growing spans of blocks** (up to 256 cuts) before the 16-cut
  blocks: slower on SUSY.
* **A `scanFeatureK<10>` instantiation** for MNIST's 10 classes: slower
  (local, 6.57 vs 6.37 s on a 500K sample).
* **No zero-fill of the multi-class counters**: no change.

## November 2026: C4.5's GPU setup on SOREL 4M (CUDA hybrid)

C4.5's setup on SOREL 4M took 3.4 s on the A100 node against CART's 1.9 s
and 2.2 s with `--gpu-only`. Host-side timings showed where: the download of
the distinct values (1G values, 4 GB) took 1.5 s in the hybrid and 0.33 s
with `--gpu-only`. The hybrid started the arena's toucher (76 GB of memset on
24 threads) just before it, and both wrote to the GPU's socket at once. The
toucher now starts after the download; it still finishes early in the build
(0.05-0.08 s longer on SOREL 4M).

The features whose distinct values do not fit the device pool (most of them
on SOREL 4M, 8x its size) were also downloaded one at a time, about 2000
synchronous copies; they now go in batches (0.12-0.15 s of the setup).

Both, ampere, hybrid, `-d 10`, unpruned, 3 alternating runs each, the same
trees in every case: SOREL 4M C4.5 6.38 s → 5.33 s (the same as
`--gpu-only`), HIGGS C4.5 237 → 218 ms, SUSY C4.5 111 → 100 ms; airline
(C4.5 at depth 10 and 20, CART), chess 10M and every CART run within noise.

## November 2026: SOREL's --baseline and NUMA

One-thread runs on SOREL (121 GB of values) are sensitive to where the pages
land. The first `--baseline` runs (2026-10-27/28) were the only case on any
dataset where epyc was slower than dell: 14,124 s (CART) and 14,240 s (C4.5)
against 12,414 s and 12,712 s, 1.1×; elsewhere epyc's `--baseline` is 0.89–1.00×
dell. Those runs started with 159–185 GB free on epyc's node 0 (normally about
260 GB): run.py's data check still kept about 135 GiB of pyarrow memory in the
harness process, and the loader kept the 136 GB CSV in the page cache while
parsing it. ./tree ran on CPU 0, so part of the columns most likely went to
node 1, the other socket (the runs recorded no page placement, so this is not
proven). `--baseline` sorts row indices by `value(row, feature)`, a chain of
random reads into a 50 MB column that is bound by memory latency, and remote
memory hurts that most; `--optimized` streams presorted columns, the prefetcher
hides the latency, and its epyc runs (with the fixed harness) were 1.5× faster
than dell's, as on other data.

Fixes: the data check runs in a child process (8bdf641), and the loader drops
the CSV from the page cache as pass 2 parses it (da1f100), so a one-thread
SOREL load needs about max(136, 121) GB on its node instead of about 257. The
rerun on 32cf657 (2026-11-02, 261 GB free on node 0) took 12,501 s and
12,906 s on epyc, 11% and 9% less, and 13,325 s and 13,355 s on dell (5–7%
more than its first runs, one run each): epyc is now 0.94–0.97× dell.

## October 2026: what the benchmarks showed (mordor3 cluster)

Probes on ec77727 after the full rerun, 2026-10-30/31: the same binaries, in
alternating rounds on whole nodes. Their raw runs were not kept.

**Repeats.** Of 52 cases with under 10 runs under 10 minutes, 2 have a CV above
2% (the highest 2.9%), so more runs would not change the means. The exception
is a run with two modes: 3 fast runs hid the SOREL slowdown below, which hit 13
of 24. Run 8 or more on the big datasets after a change to the presort or to
allocation, and look at `--profile`'s idle time.

**dell at 2–12 threads is noisy, and the cause is unknown.** HIGGS at 4 threads
has a CV of 13–17% over 16 runs (epyc 0.3%); up to 48 threads and on one socket
the means hold, with a CV of 2–4% and 5–9%. Ruled out:

* **NUMA balancing:** `numactl --membind` on every node takes the migrations to
  0, with the same trees, the times within about 1% and the noise unchanged.
* **Pinning:** the first 2 of 4 rounds looked like the cure (CV 17% → 4%), but
  over all 4 pinned is worse (CV 26%): pinned runs get a slow mode of their own,
  1.5–1.65× the time at 4–12 threads. On epyc pinning changes nothing, except
  about 7% better at 48 threads on HIGGS.
* **Frequency:** a sampler at 200 ms shows the slow runs lose CPU time, not
  clock speed: user time stays flat and a CPU sits idle at 800 MHz. With
  spinners on the other 44 CPUs (3.6 GHz throughout) the CV falls from 9–11% to
  5–6%, but the mean is slower. Pinned slow runs differ: their user time rises.

So take small differences at low thread counts on dell as noise, use epyc for
them, and do A/B runs interleaved in one job. `perf` is unusable there
(`perf_event_paranoid` 4) and the governor is the admins'.

**Thread placement.** Threads take CPUs in `lscpu` order: dell's go round its 4
NUMA nodes (spread), epyc's fill the first 24 CPUs (compact), so the two curves
of `cluster-cpu-scaling` are not like for like. Compact is faster on both at low
thread counts, and equal at 48:

| HIGGS CART (s) | 2 threads | 4 | 24 |
|---|--:|--:|--:|
| dell spread | 9.0–10.6 | 5.6–5.7 | 1.22 |
| dell compact | 7.9 | 4.5–5.1 | 1.08–1.10 |
| epyc spread | 6.9 | 4.0 | 0.92 |
| epyc compact | 5.5 | 2.85 | 0.83 |

**Nodes.** dell2–4 have half dell1's memory channels and are 1.13× slower on
SUSY, 1.14× on HIGGS, 1.10–1.17× on airline, 1.30–1.34× on ECBDL 15M and
1.38–1.46× on MNIST8M, with the same single-thread speed; never mix them. From 2026-11-17 the final
runs use dell2–4 only (512 GB, as in the paper; STREAM triad 210–212 GB/s on
each, dell1 379 GB/s: bench/dell-nodes/). epyc1
and epyc2 are within 2%. dell's single thread is 1.47× slower than epyc's on
HIGGS and 1.6× on chess 10M, but equal on chess 1000M: core speed on small data,
memory on big data.

**`--optimized` on chess** costs 2.9× more per row from 10M to 1000M rows (34 → 99
ns: mark 5.6 → 41, partition 8 → 37), against 1.5× for `--baseline` (617 → 912
ns). That is why its lead over `--baseline` is smaller on the big sets.

**The A100 beats the H100 at chess 10M** because its fixed cost is lower (about
0.05 s against 0.07 s, 71–79% of its time). The H100 wins from 100M rows up.

**Depth.** CPU and both GPUs built identical trees at every depth below,
unlimited included. Depth 10 underfits, and it is C4.5's limit that makes it look weak:
gain ratio needs more levels, and unlimited it beats CART on all three.

| Test accuracy | depth 5 | 10 | 15 | 20 | unlimited (depth reached) |
|---|--:|--:|--:|--:|--:|
| HIGGS CART | 66.4% | 70.5% | 72.0% | 71.6% | 67.4% (69) |
| HIGGS C4.5 | 60.5% | 63.7% | 67.3% | 68.9% | 69.8% (71) |
| airline CART | 61.9% | 66.6% | 69.4% | 70.9% | 65.1% (66) |
| airline C4.5 | 61.8% | 66.2% | 68.8% | 70.4% | 68.4% (73) |
| MNIST8M CART | 61.7% | 84.5% | 91.1% | 92.6% | 92.7% (115) |
| MNIST8M C4.5 | 45.6% | 74.7% | 82.0% | 87.6% | 92.9% (147) |

The GPU's lead shrinks with depth, because small nodes go to the CPU:

| Training time (s), CART: epyc / H100 hybrid / H100 `--gpu-only` | depth 5 | 10 | 15 | 20 | unlimited |
|---|--:|--:|--:|--:|--:|
| HIGGS | 0.31 / 0.11 / 0.10 | 0.62 / 0.15 / 0.15 | 0.82 / 0.22 / 0.24 | 1.04 / 0.43 / 0.74 | 1.41 / 1.26 / 3.93 |
| airline | 1.82 / 0.32 / 0.32 | 2.87 / 0.49 / 0.49 | 4.15 / 0.69 / 0.70 | 5.06 / 0.98 / 1.33 | 6.30 / 4.51 / 21.67 |
| MNIST8M | 3.44 / 1.90 / 1.89 | 5.93 / 3.57 / 3.57 | 7.99 / 5.60 / 6.68 | 9.82 / 7.32 / 11.68 | 19.78 / 16.64 / 24.06 |

Unlimited, airline's CART has 44.7M nodes. So state the depth limit next to any
accuracy or GPU figure at depth 10.

## October 2026: SOREL's C4.5 presort on epyc

The presort took 7 s in some runs and 18 s in others, with the same tree: one
thread worked alone for 11.5 s while the other 47 waited. That was the
zero-fill of C4.5's distinct values, on one thread, between the two parallel
passes of `distinctValues()` (no reclaim: `pgscan` 0; why it is only sometimes
slow is not known). The values now stay uninitialised until those passes write
them. 24 runs of each binary, alternating, on epyc1 and epyc2 (48 threads):
13 slow before, none after; mean training 34.5 s → 28.5 s, the same trees and
peak memory, and 28.5 s is what the fast runs took before.

## October 2026: a faster presort, and experiments that did not help (mordor3 cluster)

Unpruned trees (`-d 10`); every run's `--dump` compared with the
base binary's. Two CPU presort changes are in `cpu_builder.cpp`
([CPU.md](CPU.md)): the digit histograms of big columns are counted in chunks
on all threads, and the radix sort covers only the key bits that vary
(integer columns keyed by `int(v) − min`, 12-bit digits, columns of 1M+ rows).
Same trees (`tests/check.sh`, 24 dumps). `--parallel` on dell (48 threads),
medians of 3 interleaved reps against main 8bdf641:

| | presort CART | train CART | presort C4.5 | train C4.5 |
|---|--:|--:|--:|--:|
| chess_1b | −62% | −32% | −49% | −20% |
| chess_100m | −52% | −24% | −49% | −19% |
| chess_10m | −37% | −17% | −42% | −6% |
| airline | −34% | −7% | −29% | −2% |
| ECBDL 15M | −25% | −4% | −19% | −6% |
| SUSY | −17% | −0% | −15% | −12% |
| covertype | −9% | −4% | −7% | −7% |
| mnist8m | −3% | −2% | −8% | +3% |
| HIGGS | +3% | +1% | +3% | −2% |

Build time is unchanged (dell noise ±8%). HIGGS's 28 columns of 11M rows keep
all threads busy without chunks, and its float columns save no pass. Serial:
covertype / SUSY / HIGGS presort −2 / −9 / −4% (CART), train within 2%.

Tried and dropped (same trees in every case):

* **Skipping the column writes of the last level** (fused child sweeps at depth
  max−1 write columns nobody reads again): build −5% to +3%, noise.
* **Prefetching the left/right flag** 32 rows ahead in the partition loops:
  within ±3%.
* **CUDA: packed upload** (integer columns sent as uint8/16 and unpacked by a
  kernel) and **cub radix over the varying bits only**: both slower on every
  dataset, train +28 to +105% on the H100 and +3 to +40% on the A100 (e.g.
  airline CART 530 → 1089 / 983 ms on the H100, 793 → 1068 / 1054 ms on the
  A100). Both went through an upload path that scans each staged chunk on the
  host before sending it (airline user time 33 → 58 s), which costs more than
  the saved bytes or radix passes. A new try would have to fold the scan into
  the staging copy.
* **Page-locking the hand-off arena in 1 GB chunks** (2026-10-18): ECBDL CART
  on the H100 23.0 → 18.6 s, but C4.5 on the A100 66.5 → 68.6 s and airline C4.5
  crashed in chunk mode. Superseded by the staged hand-offs below, which do not
  page-lock the arena at all.
* The `--parallel` hang (about 1 in 40 big runs on dell) was a lost wake-up in
  libstdc++ 13's `atomic::notify` after a release store; `waitNonZero()` in
  `cpu_builder.cpp` avoids `atomic::wait` (a `seq_cst` store also fixed it but
  made ECBDL C4.5 7% slower).
* **The waits of `partitionInBlocks`.** Spinning on `_mm_pause` without end kept
  a descheduled thread off its CPU: on epyc chess_10m, 13 of 50 runs took over
  twice the median. `atomic::wait` after 2,048 pauses made dell's chess about 2×
  slower in some node states, and brought the hang above. `waitNonZero()` does
  2,048 pauses, then `yield` for up to 2 ms, then 50 µs sleeps, with release
  stores and no notify. On dell chess 100M and 1B got about twice as fast.
* **Code alignment.** One build was 8% slower on epyc's ECBDL 15M C4.5 (7.80 →
  8.41 s) because C4.5's sweep landed on another offset mod 64;
  `-falign-functions=64 -falign-loops=32` in the Makefile restores it.

## October 2026: hand-offs without page-locking the arena (CUDA, mordor3 cluster)

The host arena that receives the hand-offs (75 GB for ECBDL'14's 15M sample)
is no longer page-locked. Its registration held the CUDA driver's lock for
1.2–1.9 s, and 4.8–11.5 s on ampere when the node's memory was busy, and the
GPU loop waited for it. Now each hand-off piece is downloaded into one of two
page-locked 128 MB buffers (one per copy stream), and a host function copies
it into the arena on the staging threads while the other stream downloads the
next piece ([CUDA.md](CUDA.md)). Same trees. Medians against e0a9106
(A/B logs: `bench/cluster-handoff-staging/` at 6f6cecb):

| Train total (s) | H100 before | H100 after | A100 before | A100 after |
|---|--:|--:|--:|--:|
| ECBDL 15M C4.5 | 52.73 | 51.25 | 74.68 | 65.73 |
| ECBDL 15M CART, no pruning | 18.73 | 17.60 | 31.73 | 23.89 |
| airline C4.5 | 6.19 | 6.08 | 5.95 | 5.65 |
| airline CART, no pruning | 4.19 | 3.31 | 3.79 | 3.65 |
| HIGGS C4.5 | 1.10 | 1.24 | 1.18 | 1.12 |

* The arena is still touched on all threads during the presort: without that,
  the copies faulted its pages in, and airline's levels on the H100 took
  1.8–2.0 s instead of 1.2 s. `MADV_POPULATE_WRITE` instead of the memset holds
  the process's mmap lock and stretched the presort from 0.5 to 4.2 s when the
  node's memory was low.
* 32 MB buffers (four times as many host functions, which run one at a time)
  left the levels 0.2–0.4 s slower than 128 MB ones.
* HIGGS C4.5 on the H100 lost 0.1 s: the pruning's arranged rows now go
  through the staging buffers too.

## October 2026: four CUDA changes measured on one commit (mordor3 cluster)

67495f9 added four changes ([CUDA.md](CUDA.md)): the goes-left bitmap marks
only the smaller side of each split, the split feature's own column is
partitioned by position, each feature is presorted as soon as its column is
uploaded, and the root's class counts come from a kernel during the presort.
They were measured on one commit and machine, switched by environment
variables, depth 10 without pruning, `train total` medians of 5 runs (3 for
chess_1b and ECBDL 15M). Every tree was byte-identical to the previous code.

| Dataset | H100 CART | H100 C4.5 | A100 CART | A100 C4.5 |
|---|--:|--:|--:|--:|
| airline (115M × 13) | 655 → 522 ms | 676 → 538 ms | 978 → 798 ms | 997 → 815 ms |
| chess_1b (1G × 2) | 969 → 620 ms | 969 → 670 ms | 1488 → 1055 ms | 1485 → 1127 ms |
| ECBDL 15M | 3508 → 2979 ms | 3602 → 3003 ms | 5720 → 5059 ms | 5884 → 5132 ms |
| HIGGS (10.5M × 28) | 174 → 162 ms | 202 → 178 ms | 238 → 207 ms | 255 → 244 ms |

* Without the overlap the other three change only the build: chess_1b CART
  654 → 350 ms on the H100, airline 392 → 328 ms; ECBDL and HIGGS barely move.
  On chess_1b the smaller side alone saved 0.07 s and the split column by
  position 0.12 s.
* The overlap hides the presort behind the upload: about 0.5 s on ECBDL (H100,
  0.7 s A100) and 0.07–0.09 s on airline. On chess_1b (2 features) only half
  of it, and the upload gets slower.
* The root counts on the GPU save 0.06 s on airline and 0.12 s on chess_1b
  (H100).

## October 2026: one copy of the columns (CUDA, serial, parallel)

The columns now live in **slots**, one per feature and a few spare ones, and a
partition moves each column into a free slot instead of ping-ponging between
two full copies ([CUDA.md](CUDA.md), [CPU.md](CPU.md)). The CUDA backend also
dropped its device mirror of the host arena (the hand-offs go through a
512 MB ring) and presorts in the slots. Same trees everywhere (`tests/check.sh`
for `./tree` and `./tree_cpu`, and every run below byte-identical). Means of
3 runs (GPU) or 2 (CPU parallel; serial 1), `train total`, depth 19, no pruning, the
mordor3 nodes; before = 66bd66c.

| CUDA | H100 before | H100 after | A100 before | A100 after |
|---|--:|--:|--:|--:|
| HIGGS CART | 0.39 s, 7.2 GiB | 0.40–0.42 s, 3.4 GiB | 0.49 s, 7.2 GiB | 0.49 s, 3.3 GiB |
| HIGGS C4.5 | 0.36 s, 7.2 GiB | 0.36 s, 3.3 GiB | 0.46 s, 7.1 GiB | 0.44 s, 3.3 GiB |
| airline CART | 1.33 s, 35.0 GiB | 1.38 s, 13.3 GiB | 1.94 s, 35.0 GiB | 1.98 s, 13.3 GiB |
| airline C4.5 | 1.30 s, 35.0 GiB | 1.33 s, 13.3 GiB | 1.87 s, 34.9 GiB | 1.91 s, 13.3 GiB |

* GPU memory: 53% less on HIGGS, 62% less on airline (cuML used 1.9 and
  9.5–10 GiB in the depth-19 run of cluster-gpu-vs-others, in the git history
  before 325039f).
* Airline is 2–3% slower: the partition is 3% slower (a column waits for the
  one before it to leave its slot, 3–5 ms of 500), and the GPU sometimes
  waits for the ring's copies to the host.
* Traps found on the way: tiles taken column by column instead of node by node
  made the partition 10% slower (the dependency is per segment, so the order
  could stay); a 64-bit field in `PartitionTarget`, indexed by side, pushed it
  to local memory (+5%); a move record read by every thread, or waited for by a
  second thread, +3%; growing CUB's temp buffer in the presort, or a sync per
  feature, put the presort behind the arena's page-locking (C4.5 airline
  presort 0.1 → 0.4 s), so the arena is now registered after the presort.

| CPU (48 threads) | epyc1 before | epyc1 after | dell1 before | dell1 after |
|---|--:|--:|--:|--:|
| HIGGS CART parallel | 1.04 s, 5.7 GiB | 1.06 s, 5.6 GiB | 1.28 s | 1.27 s |
| HIGGS C4.5 parallel | 1.06 s, 5.8 GiB | 1.01 s, 5.7 GiB | 1.50 s | 1.48 s |
| airline CART parallel | 7.05 s, 29.0 GiB | 7.09 s, 27.3 GiB | 7.81 s | 7.53 s |
| airline C4.5 parallel | 8.26 s, 29.0 GiB | 8.12 s, 27.3 GiB | 8.81 s | 8.94 s |
| HIGGS CART serial | 18.1 s, 5.7 GiB | 18.0 s, 3.6 GiB | 25.0 s | 24.8 s |
| HIGGS C4.5 serial | 22.3 s, 5.7 GiB | 20.7 s, 3.6 GiB | 34.1 s | 32.6 s |

* `--optimized` uses one spare slot: 37% less memory on HIGGS, and 0–7% faster
  (the winner's column is no longer copied).
* `--parallel` keeps `min(F − 1, threads)` spare slots by default, so that a
  big node moves all its columns at once, one per thread, with the children's
  sweeps fused in: memory drops only where the features outnumber the threads
  (airline: 6%; ECBDL's 631 features on 48 threads need 678 slots instead of
  1262). (`--spare-slots N`, which traded speed for memory, was removed in
  November 2026.)
* The cluster benchmarks were rerun on cd18717 (2026-10-17,
  [bench/](../bench/README.md)): the same trees everywhere,
  times within a few percent of the previous runs. Full ECBDL'14 on the CPU
  servers needs 237 GiB instead of 375 GiB; its GPU sample grew from 6M to 15M
  rows, which fill 73.5 GiB of the 80 GB GPUs as 6M did before. A same-job
  comparison on the A100 (old and new binary interleaved, 5 runs): pruned
  HIGGS CART 0.50 → 0.51 s, C4.5 1.19 → 1.16 s, airline CART 1.60 → 1.63 s,
  C4.5 5.91 → 5.90 s.

## October 2026: the serial backend runs the parallel algorithm

Until 2026-10-17 `--optimized` kept no second copy of the columns, so it
partitioned every node in place, through a byte per row, while `--parallel`
partitioned big nodes (≥ 32768 rows) out of place through a bitmap and swept
the big children during the partition. Now both do the latter (commit
4b1ced0); serial differs only in running on one thread (plain bit operations
instead of atomics). Same trees everywhere. One-thread `./tree` rows of the
benchmarks were rerun (median of 3, the same nodes):

| Serial | epyc1 | dell1 | desktop |
|---|--:|--:|--:|
| airline CART | 148.5 → 76.4 s (1.94×) | 204.7 → 128.1 s (1.60×) | – |
| airline C4.5 | 250.6 → 178.6 s (1.40×) | 338.3 → 264.1 s (1.28×) | – |
| HIGGS CART | 15.3 → 18.2 s (0.84×) | 29.3 → 25.7 s (1.14×) | – |
| HIGGS C4.5 | 30.5 → 37.8 s (0.81×) | 54.4 → 54.0 s (1.01×) | – |
| SUSY CART | 4.68 → 4.98 s (0.94×) | 7.97 → 6.84 s (1.16×) | 4.63 → 4.53 s (1.02×) |
| SUSY C4.5 | 5.83 → 6.77 s (0.86×) | 10.75 → 9.06 s (1.19×) | 5.99 → 5.90 s (1.01×) |

* Airline (115M rows) gains most: the old byte per row (115 MB) misses the
  caches, the bitmap (14 MB) does not.
* On epyc, HIGGS and SUSY got 6–19% slower (HIGGS CART's build 13.55 →
  16.25 s; three runs within 0.05 s). Not investigated; one candidate is the
  non-temporal stores of the out-of-place partition, tuned for many threads.
* Memory: a serial run now holds the second copy too (`8 · F · n` bytes):
  HIGGS 3.7 → 5.7 GiB, airline 20.4 → 29.0 GiB.

## October 2026: profiling airline with Nsight Systems (mordor3 cluster)

Commit `35cf315` (before) against this work (after), on airline, same nodes
and method as below: before and after in the same job, interleaved, 3 runs
each, medians of `train total` (presort + build + prune for C4.5, presort +
build for CART in brackets; on the GPU nodes the total also counts the GPU
setup). Every tree is byte-identical, and
`tests/check.sh` passes for `./tree` and `./tree_cpu`.

| Algorithm | Node, backend | Before | After | Speed-up |
|-----------|---------------|-------:|------:|--------:|
| C4.5 | hopper cuda | 7.29 s (0.54 + 3.29 + 3.22) | 5.19 s (0.09 + 2.88 + 2.02) | 1.40× |
| C4.5 | ampere cuda | 8.48 s (0.70 + 3.34 + 3.89) | 5.85 s (0.11 + 3.30 + 2.12) | 1.45× |
| C4.5 | epyc1 parallel | 12.34 s (0.72 + 10.28 + 1.36) | 11.87 s (0.47 + 10.09 + 1.33) | 1.04× |
| CART | hopper cuda | 1.18 s (0.09 + 0.92) | 1.11 s (0.09 + 0.81) | 1.06× |
| CART | ampere cuda | 1.89 s (0.10 + 1.23) | 1.59 s (0.10 + 1.17) | 1.19× |
| CART | epyc1 parallel | 7.31 s (0.67 + 6.64) | 7.11 s (0.45 + 6.66) | 1.03× |

GPU setup (upload) on ampere went from 0.56 to 0.32 s; on hopper it stays
at about 0.2 s. The time was found with Nsight Systems (`make NVTX=1`, see
below) and `perf` on ampere. What changed:
- **C4.5's distinct values on the device:** the GPU presort used to copy all
  sorted values back for the thresholds; now CUB's `DeviceSelect::Unique`
  keeps each feature's distinct values and only those are copied (presort
  0.54 → 0.09 s on hopper, 0.70 → 0.11 s on ampere). The CPU grower takes
  them from its sorted columns in parallel.
- **Copies on the GPU's NUMA node:** ampere has two sockets and its A100 on
  the first. Staging buffers and copy threads on the other socket ran at
  21 GB/s up and 16 GB/s down, against 25 and 24 on the GPU's own (hopper:
  about 55 GB/s either way). The staging buffers and a pool of copy threads
  are now pinned to the GPU's node (read from sysfs), for the upload, the
  leaves of the rows and the pruning's arrangement.
- **Asynchronous hand-off:** the level loop used to wait for each hand-off's
  copy to the host. With room on the device (airline on both GPUs) the
  columns are gathered into a device arena, copied on a second stream, and
  a host callback starts the CPU tasks; the GPU goes on with the next level.
  Buffer resizes use stream-ordered allocation, so they do not synchronize.
- **The pruning's first arrangement on the GPU:** C4.5 pruning starts by
  sorting the 115M rows by leaf and transposing their features to rows
  (0.4 s on 32-48 threads). When the device can keep a copy of the raw
  values, a radix sort and a gather kernel do it on the GPU and the result
  is copied into the pruning's workspace.
- **Leaf ids renumbered lazily:** the leaf of every row went through two
  renumberings (node store to tree, collapse of useless splits), each a pass
  over 115M ids. Now only a map from old to new ids (one per node) is
  composed, and the ids are read through it.
- **Parallel presort for few features:** with fewer features than threads
  each big column's radix sort is split across threads (digit counts per
  part, prefix over parts, stable parallel scatter): epyc1's presort 0.67 →
  0.45 s. Root class counts are counted in parallel too.

Tried and dropped:
- **Routing the pruning's extra rows on the GPU** (subtree raising counts a
  sibling's rows in the raised branch): the per-call uploads, the scan of
  changed nodes and the calls serialized on one device made the big routes
  slower (0.85 → 2.4 s on hopper).
- **More levels on the GPU** (`--handoff-rows` 512 or 1024 instead of 4096
  for C4.5 and 2048 for CART): slower on both GPU nodes (ampere C4.5 build
  3.3 → 5.9 s at 512). A level of many small nodes costs the GPU nearly as
  much as one of big nodes, and the CPU threads finish small subtrees fast.
  The defaults are best on hopper and on ampere, so the benchmarks need no
  per-node settings.
- **Tile sizes** of 4 or 16 entries per thread instead of 8: slower.

The CPU builder's sweep and partition (most of epyc1's 10 s C4.5 build) are
unchanged.

### Profiling with Nsight Systems

`make NVTX=1` builds `./tree` with NVTX ranges around the phases (load,
upload, presort, every GPU level, hand-off copies, CPU subtrees, merge,
pruning steps). Then, on a GPU node (not the
login node):

```
nsys profile -t cuda,nvtx,osrt -o airline-c45 ./tree --hybrid --c45 --prune 0.25 train.csv
nsys stats -r nvtx_sum,cuda_gpu_kern_sum,cuda_gpu_mem_time_sum airline-c45.nsys-rep
```

CPU sampling (`-s cpu`) needs `perf_event_paranoid` ≤ 2: on mordor3 only
ampere allows it. Without NVTX=1 the ranges compile to nothing.

## October 2026: C4.5 pruning, the GPU partition and the upload (mordor3 cluster)

Commit `93920b9` (before) against the merge of this work (after), on airline
(115M rows, 18 features), measured on hopper (H100 PCIe + 32 Xeon cores,
`--hybrid`), ampere (A100 80 GB + 48 EPYC 7402 cores, `--hybrid`) and epyc1
(2× EPYC 9255, 48 cores, `--parallel`). Before and after ran in the same job,
interleaved, 3 runs each; times are medians of `train total` (build and prune
in brackets). Every tree is byte-identical before and after, on all three
nodes.

| Algorithm | Node, backend | Before | After | Speed-up |
|-----------|---------------|-------:|------:|--------:|
| C4.5 | hopper cuda | 11.08 s (3.61 + 6.66) | 7.11 s (3.30 + 3.09) | 1.56× |
| C4.5 | ampere cuda | 11.72 s (3.89 + 6.65) | 8.59 s (3.39 + 3.88) | 1.37× |
| C4.5 | epyc1 parallel | 13.78 s (10.16 + 2.90) | 12.33 s (10.26 + 1.37) | 1.12× |
| CART | hopper cuda | 2.17 s (1.72) | 1.21 s (0.92) | 1.79× |
| CART | ampere cuda | 2.88 s (2.28) | 1.86 s (1.24) | 1.55× |
| CART | epyc1 parallel | 7.36 s (6.66) | 7.40 s (6.69) | – |

CART is `--cart --prune 1e-5`, C4.5 `--c45 --prune 0.25`. What changed:
- **The growers record each row's leaf.** C4.5 pruning needed every row's
  leaf and routed all 115M rows through the 19.6M-node tree for it. The
  builders know a node's rows when
  it becomes a leaf, and the ids now follow the tree through its renumbering
  and the collapse of useless splits.
- **C4.5 pruning without blocking joins:** a node is settled by whichever of
  its branches finishes last, so no thread waits. The rows are grouped by
  leaf with a radix sort whose passes have equal digits (two 12-bit passes
  for airline's 4.3M leaves instead of 11 + 11 + 1 bits), and the counts of a
  sibling's rows per leaf go through a small per-thread cache.
- **GPU goes-left flags as a bitmap:** one bit per row (14 MB for airline,
  in L2) instead of a byte (115 MB). The partition kernel runs at about
  1.2 TB/s on the H100; hopper's CART build went from 1.72 to 0.92 s with the
  hand-off below.
- **Staged upload:** with HMM (both GPU nodes) page-locking is slow, so the
  columns go through four page-locked 32 MB staging buffers instead: 6 GB in
  0.2 s instead of 0.35 s on the H100 node, the same 0.5 s on the A100 node.
- **Hand-off arena page-locked as needed:** CART with a fixed α hands only 2
  of airline's 12 GB to the CPU, so its arena is page-locked in 1 GB chunks
  ahead of the hand-offs instead of all at once (0.1-0.3 s). C4.5 keeps the
  single registration: chunks registered during the levels stall the GPU
  loop and made it 0.4 s slower.
- **`--handoff-rows` for CART:** rows / 8192, between 1024 and 2048 (airline:
  2048 instead of 4096). C4.5 keeps rows / 4096.
- **`chooseC45`** looks up `log2` in a table and allocates nothing.
- **`DT_PROFILE=1`** printed where C4.5 pruning spends its time (removed in
  November 2026: `--profile` records the same).

The parallel CPU build is unchanged (its code is the same; epyc1's C4.5 build
is 1% slower in every binary built after the pruning changes, which we put
down to code layout).

## October 2026: the first rounds of tuning (summary)

The oldest measurements, condensed: their per-dataset tables described code
that was reworked afterwards, and the conclusions live in [CPU.md](CPU.md) and
[CUDA.md](CUDA.md). Every tree was byte-identical before and after each
change. The tables are in git history (this file before November 2026).

- **Sweep, partition and pruning** (`d1cde64` → `be8b236`, desktop and
  laptop): 1.3-2.1× faster `train total` on SUSY and HIGGS. CPU sweep skips
  blocks of 16 cuts by a gain bound; `--parallel` partitions big nodes out of
  place and sweeps the big children while writing them; C4.5 pruning keeps
  the rows in leaf order in a row-major copy, routed 16 at a time; CUDA got a
  single-pass partition that also counts the next level's histograms and an
  exact pass over only the cuts the float pass kept (that float pass was
  removed in November 2026, see above). HIGGS CART on the laptop GPU is
  limited by the CPU threads finishing small subtrees (`wait cpu subtrees` in
  `--profile`).
- **Many-core servers** (`a8563b3` → `16cc93b`, epyc1 and hopper): 1.4-2.2×
  on epyc, 1.6-5.0× on hopper (airline CART 11.6 → 2.3 s). Changes: CART with
  a fixed α does not grow nodes pruning would cut ([ALGORITHMS.md](ALGORITHMS.md));
  `--feature-parallel-rows` 4096 → 32768 (a 48-core build had spent a third of
  its CPU time in the kernel waking threads); huge pages for large blocks
  (`src/core/memory.cpp`); `--handoff-rows` rows / 4096, at least 1024; a
  page-locked upload that works on the H100 node; the copy, compaction and
  C4.5 bookkeeping on all threads.
- **Node store and GPU hand-off** (`0475249`, `f495aed`, airline on
  hopper and ampere): threads took node ids in blocks of 64 from one chunk,
  all reached its end together and waited while one allocated the next; on
  hopper the wait let the clocks drop to about 0.9 GHz and CUDA's CPU threads
  ran half as fast on both sockets as on one. Now a thread takes a whole chunk
  (4096 nodes) and allocates it outside the lock. With the CPU subtrees
  faster, airline is fastest with nodes handed to the CPU at 2-4K rows instead
  of 28K, so the automatic `--handoff-rows` is capped at 4096. Hopper's
  unpruned CART went 14.6 → 5.0 → 3.9 s. Settings tried and left at their
  defaults (no consistent gain): `--task-rows` 16K-1G, `--feature-parallel-rows`
  8K and 128K, `--handoff-rows` 1024 and 16384 on HIGGS (the first two options
  were removed in November 2026).
