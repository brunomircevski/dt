# Thread scaling on the mordor3 CPU servers: ./tree with 1 to 48 threads on HIGGS, MNIST8M and SOREL-20M

**Data:** HIGGS and MNIST8M: ./tree 76aaaabc, 30 runs per point (2026-12-16/17), each run's data in RAM (`/dev/shm`) and its CPUs busy for 2 s right before it ([bench/tools/README.md](../tools/README.md#how-time-is-measured)). SOREL-20M: 8e83e7b0 (the same tree code), 10 runs per point (2026-12-14/16, one-thread runs of 10–17 min), from NFS (113 GiB, more than `/dev/shm` takes) and without the per-run warm-up. The chart's footnote gives the count.

**28–44 threads rerun on 34416acd (2026-12-18/19),** the same commands with `--threads 28,32,36,40,44`: from that commit each socket owns column slots in proportion to its threads (before, socket `s % 2` owned every other slot, so with 24 + 4 threads the 4 threads' socket held half the columns and MNIST8M was no faster at 28 threads than at 24). Up to 24 threads (one socket) and at 48 (24 + 24) the code does the same as before, so those points stay. The same trees; HIGGS and MNIST8M on epyc1, dell4 and dell3 as before, SOREL-20M in one part per thread count (epyc1, epyc2 for 44; dell2 and dell3). A first dell 36-thread part ran on dell4 with dell2's CPU list, which dell4 numbers differently (18 + 18 threads instead of 24 + 12: 26.6× instead of 23.8×, CART); it was replaced by a rerun on dell2 (2026-12-19). The replaced rows are in each run's `logs/`. The A/B before the rerun (`DT_NUMA=0` too) is in [docs/PERFORMANCE.md](../../docs/PERFORMANCE.md#december-2026-column-slots-by-thread-share).

- **epyc:** HIGGS and MNIST8M on epyc1 (2026-12-17), SOREL-20M on epyc1 and epyc2 in ten parts of one run each. The papers take their epyc Serial Optimized and Parallel CPU cells for these three datasets from the 1- and 48-thread points here, so the tables and the scaling figure are the same runs. The runs before (2026-12-01, 81bf6e6c, 10 runs per point, page cache evicted first, [below](#epyc-the-rerun-with-the-page-cache-evicted)) are in git at 785f2f42^ (SOREL-20M) and bc69f7ed (HIGGS, MNIST8M).
- **dell (512 GB nodes dell2–4, 8 of dell1's 16 memory channels; [bench/tools/cluster/README.md](../tools/cluster/README.md)):** HIGGS on dell4 and MNIST8M on dell3 (2026-12-16/17), SOREL-20M in 20 parts on dell2 and dell3 (2026-12-14/16), the CPUs in node order ([below](#dell-the-noisy-low-thread-counts)). A HIGGS rerun on dell4 with a 0.25 s per-run CPU warm-up instead of every other benchmark's 2 s (2026-12-17, job 395, 30 runs a point: 16–20 threads 8.6–12.4% CV against 11–16%) is kept for reference only in [dell-warmup-0.25s-2026-12-17](dell-warmup-0.25s-2026-12-17/); the results use one warm-up everywhere.
- **Parts** are merged by `bench/tools/cluster/merge_parts.py` (each part's host, job and command in `machine.json`). The runs before (2026-11-15/16, f53347a9, 5 runs per point, dell on dell1) are in git at 84b4c67e; the ones before them (f1fe270, 10 runs per point, 2026-11-09/10) at 1e655067.

Every tree is grown to depth ≤ 10 without pruning, as in the test-set benchmarks; every thread count built the same tree on both nodes (`--hash-trees`: one tree hash per dataset and protocol).

![Speed-up over one thread on epyc and dell, HIGGS, MNIST8M and SOREL-20M, CART and C4.5](chart.png)

```bash
bench/tools/cluster/final.sh            # queues these runs with all the others (cpu-epyc-<data>, cpu-dell-<data>)
bench/tools/.venv/bin/python bench/tools/scaling_chart.py bench/cluster-cpu-scaling   # chart.png, <run>/scaling.csv
```

- **Protocols:** `cart_depth10` and `c45_depth10_unpruned`.
- **Threads:** 1, 2, 4, then every 4 up to 48.
  - **1 thread** is the serial backend (`--optimized`); more threads use `--parallel --threads N`. Speed-up is the serial time divided by the N-thread time, so it includes the parallel backend's own overhead. Efficiency is the speed-up divided by N.
  - **Pinning:** N threads are pinned to the first N CPUs of the node, socket by socket and NUMA node by node (`bench/tools/cluster/job.sh` since e129991e), memory first-touch. Each run log (`logs/` in each run directory) records that order. On epyc it is the kernel's (0–47); on dell it is node 0's CPUs (0, 4, …, 44), then node 1's (2, 6, …, 46: the same socket), then socket 1's.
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
| 1 (serial) | 7.80 s | 1.0× | 7.34 s | 1.0× | 12.57 s | 1.0× | 12.29 s | 1.0× |
| 2 | 3.97 s | 2.0× | 3.95 s | 1.9× | 6.38 s | 2.0× | 6.88 s | 1.8× |
| 4 | 2.05 s | 3.8× | 2.05 s | 3.6× | 3.33 s | 3.8× | 3.66 s | 3.4× |
| 8 | 1.15 s | 6.8× | 1.14 s | 6.4× | 1.86 s | 6.8× | 2.04 s | 6.0× |
| 12 | 0.77 s | 10.1× | 0.77 s | 9.5× | 1.46 s | 8.6× | 1.61 s | 7.7× |
| 16 | 0.68 s | 11.4× | 0.71 s | 10.4× | 1.19 s | 10.5× | 1.36 s | 9.1× |
| 20 | 0.57 s | 13.7× | 0.58 s | 12.6× | 1.07 s | 11.8× | 1.20 s | 10.3× |
| 24 | 0.48 s | 16.1× | 0.50 s | 14.5× | 0.86 s | 14.6× | 0.95 s | 12.9× |
| 28 | 0.42 s | 18.8× | 0.42 s | 17.5× | 0.72 s | 17.4× | 0.82 s | 15.0× |
| 32 | 0.39 s | 19.8× | 0.40 s | 18.4× | 0.70 s | 18.0× | 0.78 s | 15.7× |
| 36 | 0.36 s | 21.9× | 0.37 s | 19.6× | 0.67 s | 18.9× | 0.76 s | 16.1× |
| 40 | 0.34 s | 22.9× | 0.36 s | 20.3× | 0.64 s | 19.5× | 0.73 s | 16.8× |
| 44 | 0.32 s | 24.0× | 0.36 s | 20.5× | 0.57 s | 22.1× | 0.70 s | 17.6× |
| 48 | 0.32 s | 24.7× | 0.35 s | 21.2× | 0.55 s | 23.0× | 0.66 s | 18.5× |

The trees are CART 2,029 nodes (training accuracy 70.63%) and C4.5 935 nodes (63.76%), depth 10, at every point on both nodes. `scaling.csv` in each run directory has every point with its min–max, efficiency and peak RSS.

- **With all 48 threads epyc is faster:** CART 0.32 against 0.55 s, C4.5 0.35 against 0.66 s.
- **On one thread dell is 1.6–1.7× slower** (CART 12.6 against 7.8 s, C4.5 12.3 against 7.3 s). At 48 threads epyc's speed-ups are 24.7× (CART) and 21.2× (C4.5), dell's 23.0× and 18.5×.
- **The second socket:** epyc 16.1× at 24 threads, 18.8× at 28, then up to 24.7× at 48 (CART); dell 14.6×, 17.4× and 23.0×.
- **Efficiency at 48 threads:** 51% (CART) and 44% (C4.5) on epyc, 48% and 39% on dell. The big nodes near the root are bound by memory bandwidth, and at 0.3–0.7 s the fixed costs show.
- **Spread** (min–max over the mean, `scaling.csv`): the sub-second points from 12 threads on spread most, up to 34–41% at a few of them (tens of ms); the 30 runs keep their means within a few percent.
- **Memory:** 3.4–3.5 GiB serial, rising with the spare column slots to 5.6 GiB from 28 threads on (27 spare slots for 28 features).

## MNIST8M

8.1M rows, 784 features, 10 classes. Training time, mean of 30 runs, and speedup over 1 thread:

| Threads | epyc CART | speedup | epyc C4.5 | speedup | dell CART | speedup | dell C4.5 | speedup |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 (serial) | 111.0 s | 1.0× | 109.7 s | 1.0× | 202.5 s | 1.0× | 205.8 s | 1.0× |
| 2 | 56.00 s | 2.0× | 57.27 s | 1.9× | 89.63 s | 2.3× | 94.41 s | 2.2× |
| 4 | 28.21 s | 3.9× | 28.85 s | 3.8× | 46.66 s | 4.3× | 49.03 s | 4.2× |
| 8 | 14.46 s | 7.7× | 14.86 s | 7.4× | 27.26 s | 7.4× | 28.75 s | 7.2× |
| 12 | 9.91 s | 11.2× | 10.20 s | 10.8× | 21.99 s | 9.2× | 23.19 s | 8.9× |
| 16 | 7.68 s | 14.5× | 7.90 s | 13.9× | 15.87 s | 12.8× | 16.94 s | 12.1× |
| 20 | 6.34 s | 17.5× | 6.60 s | 16.6× | 12.90 s | 15.7× | 13.86 s | 14.9× |
| 24 | 5.56 s | 20.0× | 5.80 s | 18.9× | 11.63 s | 17.4× | 12.56 s | 16.4× |
| 28 | 4.91 s | 22.6× | 5.06 s | 21.7× | 10.11 s | 20.0× | 11.19 s | 18.4× |
| 32 | 4.28 s | 26.0× | 4.40 s | 25.0× | 9.13 s | 22.2× | 10.28 s | 20.0× |
| 36 | 3.81 s | 29.1× | 4.01 s | 27.4× | 8.66 s | 23.4× | 9.92 s | 20.8× |
| 40 | 3.48 s | 31.9× | 3.63 s | 30.2× | 7.65 s | 26.5× | 8.73 s | 23.6× |
| 44 | 3.19 s | 34.8× | 3.34 s | 32.9× | 6.95 s | 29.1× | 7.88 s | 26.1× |
| 48 | 3.01 s | 36.9× | 3.12 s | 35.2× | 6.60 s | 30.7× | 7.48 s | 27.5× |

The trees are CART 2,047 nodes (training accuracy 80.77%) and C4.5 1,453 nodes (70.96%), depth 10, at every point on both nodes.

- **Nearly linear to 48 threads on epyc:** 36.9× (CART) and 35.2× (C4.5), 77% and 73% efficiency. dell reaches 30.7× and 27.5× (64% and 57%).
- **dell takes 1.8–1.9× epyc's time on one thread and 2.2–2.4× at 48 threads** (CART 6.60 against 3.01 s).
- **The second socket helps from 28 threads on:** epyc 20.0× at 24 threads, 22.6× at 28, 36.9× at 48 (CART); dell 17.4×, 20.0× and 30.7×. Before 34416acd 28 threads gained almost nothing (20.5× on epyc, 17.7× on dell): the 4 threads on socket 1 owned half the columns.
- **Against the runs before (f1fe270):** 2.0× faster serial on epyc (234 → 115 s CART), 1.9× at 48 threads (5.92 → 3.16 s).
- **Memory:** 71.1 GiB serial to 74.0 GiB at 48 threads: the spare slots are small against the data.

## SOREL-20M

12.7M rows, 2,381 features, 2 classes (the full set, as in Table I; the GPUs get the 4M subsample). Training time, mean of 10 runs, and speedup over 1 thread:

| Threads | epyc CART | speedup | epyc C4.5 | speedup | dell CART | speedup | dell C4.5 | speedup |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 (serial) | 598.2 s | 1.0× | 577.8 s | 1.0× | 1,010 s | 1.0× | 1,017 s | 1.0× |
| 2 | 278.2 s | 2.2× | 283.3 s | 2.0× | 489.5 s | 2.1× | 517.6 s | 2.0× |
| 4 | 141.6 s | 4.2× | 145.2 s | 4.0× | 256.2 s | 3.9× | 271.4 s | 3.7× |
| 8 | 75.71 s | 7.9× | 78.23 s | 7.4× | 147.5 s | 6.8× | 157.9 s | 6.4× |
| 12 | 52.86 s | 11.3× | 54.95 s | 10.5× | 117.5 s | 8.6× | 125.9 s | 8.1× |
| 16 | 40.05 s | 14.9× | 41.33 s | 14.0× | 89.09 s | 11.3× | 95.56 s | 10.6× |
| 20 | 33.44 s | 17.9× | 34.77 s | 16.6× | 73.15 s | 13.8× | 78.95 s | 12.9× |
| 24 | 29.78 s | 20.1× | 31.26 s | 18.5× | 63.08 s | 16.0× | 68.87 s | 14.8× |
| 28 | 24.14 s | 24.8× | 24.90 s | 23.2× | 53.47 s | 18.9× | 60.09 s | 16.9× |
| 32 | 20.53 s | 29.1× | 21.24 s | 27.2× | 45.84 s | 22.0× | 52.09 s | 19.5× |
| 36 | 18.24 s | 32.8× | 18.87 s | 30.6× | 42.44 s | 23.8× | 48.88 s | 20.8× |
| 40 | 16.45 s | 36.4× | 17.00 s | 34.0× | 37.95 s | 26.6× | 44.19 s | 23.0× |
| 44 | 15.18 s | 39.4× | 15.77 s | 36.6× | 34.09 s | 29.6× | 39.54 s | 25.7× |
| 48 | 14.44 s | 41.4× | 14.95 s | 38.6× | 32.88 s | 30.7× | 37.75 s | 26.9× |

The trees are CART 1,767 nodes (training accuracy 91.98%) and C4.5 379 nodes (81.73%), depth 10, at every point on both nodes.

- **The best scaling of the three:** 41.4× (CART) and 38.6× (C4.5) on epyc, 86% and 80% efficiency; dell 30.7× and 26.9× (64% and 56%).
- **The second socket helps on epyc:** 20.1× at 24 threads, 24.8× at 28 (CART), as its memory bandwidth joins.
- **dell takes 1.7–1.8× epyc's time on one thread and 2.3–2.5× at 48 threads** (CART 32.9 against 14.4 s, C4.5 37.7 against 15.0 s).
- **Spread:** at most 2.2–2.6% (min–max over the mean) on epyc, 6–7% on dell.
- **Memory:** 338 GiB serial (CART) to 345 GiB at 48 threads, C4.5 352–355 GiB: more than one NUMA node (251 GiB on epyc), so every run fills node 0 and spills to node 1.
- **Parts:** epyc ten jobs of one run each (both protocols), dell twenty (one protocol each).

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
