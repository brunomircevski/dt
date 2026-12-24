# Thread scaling on the mordor3 CPU servers: ./tree with 1 to 48 threads on HIGGS, MNIST8M and SOREL-20M

**Data:** ./tree 38f78b59, 2026-12-22 to 24. HIGGS and MNIST8M: 30 runs per point, each run's data in RAM (`/dev/shm`). SOREL-20M: 10 runs per point (one-thread runs of 9–17 min), the data from NFS (113 GiB, more than `/dev/shm` takes). Every run's CPUs were busy for 2 s right before it ([bench/tools/README.md](../tools/README.md#how-time-is-measured)). The chart's footnote gives the count.

- **epyc:** HIGGS on epyc2 (job 642); MNIST8M CART on epyc1 (630) and C4.5 on epyc2 (648); SOREL-20M in 20 parts of one run and one protocol each, eleven on epyc1 and nine on epyc2. The papers take their epyc Serial Optimized and Parallel CPU cells for these three datasets from the 1- and 48-thread points here, so the tables and the scaling figure are the same runs.
- **dell (512 GB nodes dell2–4, 8 of dell1's 16 memory channels; [bench/tools/cluster/README.md](../tools/cluster/README.md)):** HIGGS on dell2 (job 631); MNIST8M in four parts of 15 runs a point and one protocol each on dell2–4 (632, 633, 636, 638); SOREL-20M in 20 parts on dell2–4, as on epyc, the CPUs in node order ([below](#dell-the-noisy-low-thread-counts)).
- **All thread counts of a dataset ran on the same code, interleaved in each part.** The runs before (in git at 11028a41) were 76aaaabc and 8e83e7b0, with 28–44 threads rerun on 34416acd: since that commit each socket owns column slots in proportion to its threads (before, with 24 + 4 threads the 4 threads' socket held half the columns, and MNIST8M was no faster at 28 threads than at 24; the A/B is in [docs/PERFORMANCE.md](../../docs/PERFORMANCE.md#december-2026-column-slots-by-thread-share)). The runs of 2026-12-01 (81bf6e6c, 10 runs per point, page cache evicted first, [below](#epyc-the-rerun-with-the-page-cache-evicted)) are in git at 785f2f42^ (SOREL-20M) and bc69f7ed (HIGGS, MNIST8M). A HIGGS rerun on dell4 with a 0.25 s per-run CPU warm-up instead of every other benchmark's 2 s (2026-12-17, job 395, 30 runs a point: 16–20 threads 8.6–12.4% CV against 11–16%) is kept for reference only in [dell-warmup-0.25s-2026-12-17](dell-warmup-0.25s-2026-12-17/); the results use one warm-up everywhere.
- **Parts** are merged by `bench/tools/cluster/merge_parts.py` (each part's host, job and command in `machine.json`). Every job of the rerun is listed in [bench/tools/cluster/README.md](../tools/cluster/README.md#the-rerun-on-38f78b59-2026-12-22-to-24). Older runs: 2026-11-15/16 (f53347a9, 5 runs per point, dell on dell1) in git at 84b4c67e; 2026-11-09/10 (f1fe270, 10 runs per point) at 1e655067.

Every tree is grown to depth ≤ 10 without pruning, as in the test-set benchmarks; every thread count built the same tree on both nodes (`--hash-trees`: one tree hash per dataset and protocol).

![Speed-up over one thread on epyc and dell, HIGGS, MNIST8M and SOREL-20M, CART and C4.5](chart.png)

```bash
bench/tools/cluster/rerun.py --submit   # queues these runs with all the others (cpu-epyc-<data>, cpu-dell-<data>)
bench/tools/.venv/bin/python bench/tools/scaling_chart.py bench/cluster-cpu-scaling   # chart.png, <run>/scaling.csv
```

- **Protocols:** `cart_depth10` and `c45_depth10_unpruned`.
- **Threads:** 1, 2, 4, then every 4 up to 48.
  - **1 thread** is the serial backend (`--optimized`); more threads use `--parallel --threads N`. Speed-up is the serial time divided by the N-thread time, so it includes the parallel backend's own overhead. Efficiency is the speed-up divided by N.
  - **Pinning:** N threads are pinned to the first N CPUs of the node, socket by socket and NUMA node by node (`bench/tools/cluster/job.sh` since e129991e), memory first-touch. `run.log` in each run directory records that order. On epyc it is the kernel's (0–47); on dell it is node 0's CPUs (0, 4, …, 44), then node 1's (2, 6, …, 46: the same socket), then socket 1's.
- **Measurements:** as in every benchmark here: training time timed inside ./tree (presort, build; no file reading), and peak RSS up to the end of training, from the same process. `scaling.csv` in each run directory has every point with its min–max, speed-up, efficiency and peak RSS.

| Node | CPU | RAM | CPU order (`lscpu`) | Governor |
|---|---|---|---|---|
| epyc1, epyc2 | 2× EPYC 9255 (Zen 5), 24 cores each, no SMT | 512 GB DDR5-6400 (2 NUMA nodes of 251 GiB) | CPUs 0–23 on socket 0, 24–47 on socket 1 (one NUMA node each) | `performance` |
| dell2–4 | 2× Xeon Gold 6542Y (Emerald Rapids), 24 cores each, no SMT | 512 GB DDR5-5200 (8 × 64 GB) | the kernel numbers the CPUs round-robin over the sockets and their 4 NUMA nodes (CPU 0 node 0, 1 node 2, 2 node 1, 3 node 3, …; nodes 0–1 socket 0) | `powersave`, EPP `balance_performance` (intel_pstate HWP: the CPU picks its clock; root only) |

So on both nodes up to 24 threads stay on one socket, and the second socket joins from 28 on (the dotted line in the chart); on dell up to 12 threads stay on one NUMA node (sub-NUMA clustering: two per socket). dell2–4 number their CPUs differently (dell2 and dell3 round-robin over the nodes, dell4 node by node: 0–11 node 0), so the kernel's order put the same thread count on different CPUs; the node order is the same placement on all three.

## HIGGS

10.5M rows, 28 features. Training time, mean of 30 runs, and speedup over 1 thread:

| Threads | epyc CART | speedup | epyc C4.5 | speedup | dell CART | speedup | dell C4.5 | speedup |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 (serial) | 7.91 s | 1.0× | 7.42 s | 1.0× | 12.69 s | 1.0× | 12.38 s | 1.0× |
| 2 | 3.92 s | 2.0× | 3.88 s | 1.9× | 6.24 s | 2.0× | 6.64 s | 1.9× |
| 4 | 2.02 s | 3.9× | 2.00 s | 3.7× | 3.26 s | 3.9× | 3.52 s | 3.5× |
| 8 | 1.13 s | 7.0× | 1.11 s | 6.7× | 1.82 s | 7.0× | 1.96 s | 6.3× |
| 12 | 0.76 s | 10.4× | 0.76 s | 9.8× | 1.43 s | 8.9× | 1.54 s | 8.1× |
| 16 | 0.67 s | 11.9× | 0.67 s | 11.2× | 1.20 s | 10.6× | 1.25 s | 9.9× |
| 20 | 0.55 s | 14.3× | 0.57 s | 13.0× | 1.02 s | 12.5× | 1.15 s | 10.8× |
| 24 | 0.47 s | 16.8× | 0.49 s | 15.3× | 0.83 s | 15.3× | 0.90 s | 13.7× |
| 28 | 0.41 s | 19.2× | 0.41 s | 18.1× | 0.71 s | 17.8× | 0.78 s | 16.0× |
| 32 | 0.38 s | 20.9× | 0.39 s | 19.1× | 0.69 s | 18.4× | 0.75 s | 16.5× |
| 36 | 0.36 s | 22.0× | 0.37 s | 20.3× | 0.65 s | 19.5× | 0.73 s | 17.0× |
| 40 | 0.33 s | 24.2× | 0.36 s | 20.7× | 0.59 s | 21.6× | 0.66 s | 18.6× |
| 44 | 0.32 s | 24.9× | 0.35 s | 21.3× | 0.55 s | 23.1× | 0.64 s | 19.2× |
| 48 | 0.31 s | 25.4× | 0.34 s | 21.6× | 0.54 s | 23.7× | 0.63 s | 19.5× |

The trees are CART 2,029 nodes (training accuracy 70.63%) and C4.5 935 nodes (63.76%), depth 10, at every point on both nodes. `scaling.csv` in each run directory has every point with its min–max, efficiency and peak RSS.

- **With all 48 threads epyc is faster:** CART 0.31 against 0.54 s, C4.5 0.34 against 0.63 s.
- **On one thread dell is 1.6–1.7× slower** (CART 12.7 against 7.9 s, C4.5 12.4 against 7.4 s). At 48 threads epyc's speed-ups are 25.4× (CART) and 21.6× (C4.5), dell's 23.7× and 19.5×.
- **The second socket:** epyc 16.8× at 24 threads, 19.2× at 28, then up to 25.4× at 48 (CART); dell 15.3×, 17.8× and 23.7×.
- **Efficiency at 48 threads:** 53% (CART) and 45% (C4.5) on epyc, 49% and 41% on dell. The big nodes near the root are bound by memory bandwidth, and at 0.3–0.7 s the fixed costs show.
- **Spread** (min–max over the mean, `scaling.csv`): the sub-second points from 8 threads on spread most, up to 38% on epyc (36 threads, C4.5) and 54% on dell (20 threads, CART); the 30 runs keep their means within a few percent.
- **Memory:** 3.5 GiB serial, rising with the spare column slots to 5.6 GiB from 28 threads on (27 spare slots for 28 features).

## MNIST8M

8.1M rows, 784 features, 10 classes. Training time, mean of 30 runs, and speedup over 1 thread:

| Threads | epyc CART | speedup | epyc C4.5 | speedup | dell CART | speedup | dell C4.5 | speedup |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 (serial) | 111.0 s | 1.0× | 107.9 s | 1.0× | 200.9 s | 1.0× | 198.9 s | 1.0× |
| 2 | 52.72 s | 2.1× | 51.70 s | 2.1× | 84.83 s | 2.4× | 84.14 s | 2.4× |
| 4 | 26.56 s | 4.2× | 26.05 s | 4.1× | 44.37 s | 4.5× | 43.97 s | 4.5× |
| 8 | 13.65 s | 8.1× | 13.39 s | 8.1× | 26.37 s | 7.6× | 26.15 s | 7.6× |
| 12 | 9.42 s | 11.8× | 9.22 s | 11.7× | 21.63 s | 9.3× | 21.38 s | 9.3× |
| 16 | 7.28 s | 15.3× | 7.17 s | 15.1× | 15.53 s | 12.9× | 15.32 s | 13.0× |
| 20 | 6.03 s | 18.4× | 5.92 s | 18.2× | 12.60 s | 15.9× | 12.39 s | 16.1× |
| 24 | 5.32 s | 20.8× | 5.20 s | 20.8× | 11.42 s | 17.6× | 11.25 s | 17.7× |
| 28 | 4.68 s | 23.7× | 4.58 s | 23.6× | 9.94 s | 20.2× | 9.79 s | 20.3× |
| 32 | 4.08 s | 27.2× | 3.97 s | 27.2× | 9.00 s | 22.3× | 8.72 s | 22.8× |
| 36 | 3.67 s | 30.3× | 3.58 s | 30.2× | 8.56 s | 23.5× | 8.34 s | 23.8× |
| 40 | 3.32 s | 33.4× | 3.25 s | 33.2× | 7.51 s | 26.7× | 7.32 s | 27.2× |
| 44 | 3.07 s | 36.1× | 2.99 s | 36.1× | 6.89 s | 29.2× | 6.61 s | 30.1× |
| 48 | 2.89 s | 38.4× | 2.79 s | 38.8× | 6.52 s | 30.8× | 6.27 s | 31.7× |

The trees are CART 2,047 nodes (training accuracy 80.77%) and C4.5 1,453 nodes (70.96%), depth 10, at every point on both nodes.

- **Nearly linear to 48 threads on epyc:** 38.4× (CART) and 38.8× (C4.5), 80% and 81% efficiency. dell reaches 30.8× and 31.7× (64% and 66%).
- **dell takes 1.8× epyc's time on one thread and 2.3× at 48 threads** (CART 6.52 against 2.89 s).
- **The second socket helps from 28 threads on:** epyc 20.8× at 24 threads, 23.7× at 28, 38.4× at 48 (CART); dell 17.6×, 20.2× and 30.8×. Before 34416acd 28 threads gained almost nothing (20.5× on epyc, 17.7× on dell): the 4 threads on socket 1 owned half the columns.
- **Against the runs before (2026-12-16/19):** 48 threads on epyc take 2.89 s against 3.01 s (CART) and 2.79 s against 3.12 s (C4.5); one thread the same within 2%.
- **Against the first runs (f1fe270):** 2.1× faster serial on epyc (234 → 111 s CART), 2.0× at 48 threads (5.92 → 2.89 s).
- **Memory:** 71.1 GiB serial to 74.0 GiB at 48 threads: the spare slots are small against the data.

## SOREL-20M

12.7M rows, 2,381 features, 2 classes (the full set, as in Table I; the GPUs get the 4M subsample). Training time, mean of 10 runs, and speedup over 1 thread:

| Threads | epyc CART | speedup | epyc C4.5 | speedup | dell CART | speedup | dell C4.5 | speedup |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 (serial) | 599.6 s | 1.0× | 569.7 s | 1.0× | 1,011 s | 1.0× | 994.5 s | 1.0× |
| 2 | 262.8 s | 2.3× | 256.8 s | 2.2× | 466.6 s | 2.2× | 469.5 s | 2.1× |
| 4 | 133.7 s | 4.5× | 131.3 s | 4.3× | 246.2 s | 4.1× | 247.8 s | 4.0× |
| 8 | 71.76 s | 8.4× | 70.81 s | 8.0× | 143.0 s | 7.1× | 145.7 s | 6.8× |
| 12 | 50.58 s | 11.9× | 50.06 s | 11.4× | 114.4 s | 8.8× | 116.9 s | 8.5× |
| 16 | 38.31 s | 15.7× | 37.73 s | 15.1× | 86.76 s | 11.7× | 87.55 s | 11.4× |
| 20 | 32.06 s | 18.7× | 31.62 s | 18.0× | 70.98 s | 14.2× | 72.00 s | 13.8× |
| 24 | 28.62 s | 21.0× | 28.37 s | 20.1× | 61.29 s | 16.5× | 62.19 s | 16.0× |
| 28 | 22.94 s | 26.1× | 22.82 s | 25.0× | 52.02 s | 19.4× | 53.29 s | 18.7× |
| 32 | 19.58 s | 30.6× | 19.33 s | 29.5× | 45.05 s | 22.4× | 45.40 s | 21.9× |
| 36 | 17.41 s | 34.5× | 17.17 s | 33.2× | 42.03 s | 24.1× | 42.26 s | 23.5× |
| 40 | 15.70 s | 38.2× | 15.49 s | 36.8× | 36.85 s | 27.4× | 37.13 s | 26.8× |
| 44 | 14.49 s | 41.4× | 14.27 s | 39.9× | 33.42 s | 30.2× | 33.70 s | 29.5× |
| 48 | 13.81 s | 43.4× | 13.58 s | 41.9× | 32.43 s | 31.2× | 32.46 s | 30.6× |

The trees are CART 1,767 nodes (training accuracy 91.98%) and C4.5 379 nodes (81.73%), depth 10, at every point on both nodes.

- **The best scaling of the three:** 43.4× (CART) and 41.9× (C4.5) on epyc, 90% and 87% efficiency; dell 31.2× and 30.6× (65% and 64%).
- **The second socket helps on epyc:** 21.0× at 24 threads, 26.1× at 28 (CART), as its memory bandwidth joins.
- **dell takes 1.7× epyc's time on one thread and 2.3–2.4× at 48 threads** (CART 32.4 against 13.8 s, C4.5 32.5 against 13.6 s).
- **Spread:** at most 2.4% (min–max over the mean) on epyc, 5% on dell. The exception is one thread on epyc, CART: 5%, from one run of ten (623.5 s against 595–600 s, its presort 208 s against 184 s); it is kept.
- **Memory:** 338 GiB serial (CART) to 346 GiB at 48 threads, C4.5 348–355 GiB: more than one NUMA node (251 GiB on epyc), so every run fills node 0 and spills to node 1.
- **Parts:** epyc and dell twenty jobs each, one run and one protocol per job.

## epyc: the rerun with the page cache evicted

*History (2026-12-01): why every epyc job first evicts other jobs' page cache. The numbers here are from those runs, not the current ones.*

**2026-12-01.** The first SOREL-20M run on epyc (2026-11-30, the same plan on epyc1 and epyc2, jobs 227–264 with the dell parts) was 4–6% slower on one thread than the final runs of 2026-11-19 (`cluster-sorel/serial-epyc-sorel`): CART 632.7 s against 607.8 s, C4.5 623.9 s against 590.5 s (48 threads: 15.06 and 15.49 s, the same). It is kept as evidence in [epyc-sorel-compaction-2026-11-30](epyc-sorel-compaction-2026-11-30/) (its `machine.json` still names the run `cpu-epyc-sorel`).

- **Cause: memory compaction.** Each one-thread run had 63,000–98,000 compaction stalls (`vmstat_compact_stall` in `results.jsonl`), and presort took 211–245 s (CART) instead of 184 s. Other jobs' files filled 32–60 GB of page cache on the nodes; `run.py --drop-cache` drops only the dataset's own pages. SOREL-20M needs more than a NUMA node, so the kernel compacted the fragmented free memory for transparent huge pages. epyc also runs a newer kernel since its reboot on 2026-11-27 (7.0.0-44; the final runs were on -42).
- **The fix:** every job of the rerun first runs [`bench/tools/cluster/evict_cache.py`](../tools/cluster/evict_cache.py) (no root needed: for each NUMA node, a process bound to it touches anonymous memory until the node's page cache is gone, then exits). Both nodes then start with about 250 GiB free and under 2 GiB of page cache. Each job ran `evict_cache.py`, then `bench/tools/cluster/batch.sh` on a plan of one line, `- cluster-cpu-scaling-evict/cpu-epyc-<data>/parts p<n> <data> tree <runs> cart_depth10,c45_depth10_unpruned scaling 14400 RUN_EXTRA=--hash-trees,LONG_RUNS=0` (runs 10 for HIGGS, 5 for each MNIST8M part, 1 for each SOREL-20M part; merged into `cluster-cpu-scaling/cpu-epyc-<data>` afterwards; the dell SOREL-20M parts the same line into `cluster-cpu-scaling/cpu-dell-sorel/parts`, with one protocol and no eviction).
- **Result:** SOREL-20M on one thread 604.6 and 589.0 s (within 0.6% of the final runs), presort 184–202 s (CART). On kernel -44 a run that fills node 0 still stalls sometimes: 37 to 56,000 stalls per one-thread run, and the two runs per protocol with about 50,000 are the 2–3% slower ones. HIGGS and MNIST8M fit one node and had no stalls.
- **All three datasets were rerun, not only SOREL-20M,** so that the epyc panel and Table I are the same runs. Against the runs of 2026-11-19/20: HIGGS one thread 7.81/7.40 s against 7.90/7.49 s, 48 threads 0.357/0.388 s against 0.35/0.40 s; MNIST8M one thread 114.9/114.0 s against 115.1/113.9 s, 48 threads 3.16/3.35 s against 3.30/3.47 s.

## dell: the noisy low thread counts

*History (2026-11-20): why the CPUs are ordered by NUMA node. The numbers here are from those runs.*

**Fixed on 2026-11-20.** dell2's HIGGS run of 2026-11-19 spread 30–33% on one thread, 44–69% at 2–8 threads and 36–39% at 12, against at most 3% on epyc up to 12 threads; the same was seen on dell1 (2026-11-15/16, and 2026-10-30, [docs/PERFORMANCE.md](../../docs/PERFORMANCE.md)). There were two causes:

1. **The CPU clock.** The slow one-thread runs ran at 3.1–3.5 GHz instead of 4.0 GHz (`cpu_mhz_mean` in `results.jsonl`), with the same work: no NUMA misses, no page migrations, every huge page granted. dell runs intel_pstate with the `powersave` governor and EPP `balance_performance`, so the CPU picks its own clock, and in some stretches (minutes; 2026-11-19 13:52–14:12) it picked a lower one. The settings are root's (epyc runs `performance`), and the stretches came back neither in a 15-minute diagnostic on 2026-11-20 (job 546, [dell-clock-2026-11-20](dell-clock-2026-11-20/546-runs.txt), `bench/tools/cluster/dell-clock/diag.sh`: 30 one-thread runs, interleaved with 48- and 8-thread runs as in this benchmark, all 11.8–12.6 s at ~4.05 GHz, package temperatures 40–60 °C) nor in the rerun (job 548: one thread 2% spread at 4.05 GHz). Job accounting is off on mordor3, so what else ran then is unknown. A run's clock is in `results.jsonl`, so such a stretch shows.
2. **The CPU order.** dell numbers its CPUs round-robin over its two sockets and four NUMA nodes, so "the first N CPUs" put 2–12 threads on both sockets, and the kernel's NUMA balancing then migrated 0.1–0.8 million pages (0.4–3 GB) a run. With the CPUs in node order (`job.sh` since e129991e: socket by socket, node by node) no page moves, and in job 546 2 and 4 threads were 6–10% faster and steadier (4 threads: 3.69–3.87 s against 4.05–4.63 s). From 12 threads on the two orders are within a few percent (spread over both sockets, the round-robin order has two sockets' memory bandwidth earlier).

The rerun (job 548, node order) against the run of 2026-11-19 (kernel order), HIGGS:

| Threads | spread before (CART / C4.5; min–max over the mean) | spread now | mean before → now (CART) | page migrations a run, before → now |
|--:|--:|--:|--:|--:|
| 1 | 30% / 33% | 2% / 2% | 14.81 → 13.00 s | 0 → 0 |
| 2 | 51% / 54% | 12% / 11% | 8.61 → 6.62 s | 650–710 k → 0 |
| 4 | 69% / 49% | 7% / 10% | 5.03 → 3.79 s | 700–750 k → 0 |
| 8 | 44% / 45% | 12% / 11% | 2.43 → 2.09 s | 170–420 k → 0 |
| 12 | 36% / 39% | 7% / 5% | 1.65 → 1.63 s | 40–95 k → 0 |

MNIST8M (runs of 10–200 s) spread under 12% on dell already; it was rerun in node order too, so that both datasets and both nodes have the same placement (MNIST8M: 2–4 threads 8–11% faster, 12–36 threads 6–17% slower, since one node's memory bandwidth now serves up to 12 threads; [MNIST8M](#mnist8m)). dell2–4 also number their CPUs differently (dell4: 0–11 node 0, 12–23 node 1, …), which the kernel's order would have turned into different placements on different dells. The A/B runs of the earlier check are in git at 3354a8a (`dell-ab/`).
