# Thread scaling on the mordor3 CPU servers: ./tree with 1 to 48 threads on HIGGS, MNIST8M and SOREL-20M

**Final data:** one build of main (81bf6e6c, the same tree code as the final runs of 2026-11-17; `bench/tools/cluster/final.sh`), 10 runs per point (the chart's footnote gives the count).

- **epyc (2026-12-01):** all three datasets rerun on epyc1 and epyc2 with the page cache evicted at the start of each job ([below](#epyc-the-rerun-with-the-page-cache-evicted)): HIGGS in one job (272), MNIST8M in two (273, 274), SOREL-20M in ten parts of one run each (275, 276, 279, 280, 282–285, 446, 519). The paper's Table I takes its Serial Opt. and Parallel CPU cells for these three datasets from the 1- and 48-thread points here, so the table and Fig. scaling are the same runs. The epyc runs before (HIGGS and MNIST8M on epyc2, 2026-11-19/20) are in git at 1db9cd48.
- **dell (512 GB nodes dell2–4, 8 of dell1's 16 memory channels; [bench/tools/cluster/README.md](../tools/cluster/README.md)):** HIGGS rerun again on 2026-12-18 on dell4 (job 395, 30 runs a point, per-run CPU warm-up 0.25 s instead of 2 s: 1–12 threads 0.7–1.6% CV, 16–20 threads 8.6–12.4%, 40–44 threads 2.6–6.8%; the tables below predate it, `summary.csv` and `scaling.csv` have the current means). HIGGS and MNIST8M rerun on 2026-11-20 with the CPUs in node order ([below](#dell-the-noisy-low-thread-counts)): HIGGS on dell2 (job 548), MNIST8M in three parts at once on dell2, dell3 and dell4 (jobs 555, 553, 554; the three agree within 2% at every thread count). SOREL-20M on 2026-11-30/12-01 in 20 parts on dell2–4, one run of one protocol each (jobs 231–264). The 2026-11-19 runs (kernel order) are in git at 1c196c36.
- **Parts** are merged by `bench/tools/cluster/merge_parts.py` (each part's host, job and command in `machine.json`). The runs before (2026-11-15/16, f53347a9, 5 runs per point, dell on dell1) are in git at 84b4c67e; the ones before them (f1fe270, 10 runs per point, 2026-11-09/10) at 1e655067.

Every tree is grown to depth ≤ 10 without pruning, as in the test-set benchmarks; every thread count built the same tree on both nodes (`--hash-trees`: one tree hash per dataset and protocol).

![Speed-up over one thread on epyc and dell, HIGGS, MNIST8M and SOREL-20M, CART and C4.5](chart.png)

```bash
bench/tools/cluster/final.sh            # queues these runs with all the others (cpu-epyc-<data>, cpu-dell-<data>)
bench/tools/.venv/bin/python bench/tools/scaling_chart.py bench/cluster-cpu-scaling   # chart.png, <run>/scaling.csv
```

- **Protocols:** `cart_depth10` and `c45_depth10_unpruned`.
- **Threads:** 1, 2, 4, then every 4 up to 48.
  - **1 thread** is the serial backend (`--serial`); more threads use `--multicore --threads N`. Speed-up is the serial time divided by the N-thread time, so it includes the parallel backend's own overhead. Efficiency is the speed-up divided by N.
  - **Pinning:** N threads are pinned to the first N CPUs of the node, socket by socket and NUMA node by node (`bench/tools/cluster/job.sh` since e129991e), memory first-touch. `run.log` records that order. On epyc it is the kernel's (0–47); on dell it is node 0's CPUs (0, 4, …, 44), then node 1's (2, 6, …, 46: the same socket), then socket 1's.
- **Measurements:** as in every benchmark here: training time timed inside ./tree (presort, build; no file reading), and peak RSS up to the end of training, from the same process. `scaling.csv` in each run directory has every point with its min–max, speed-up, efficiency and peak RSS.

| Node | CPU | RAM | CPU order (`lscpu`) | Governor |
|---|---|---|---|---|
| epyc1, epyc2 | 2× EPYC 9255 (Zen 5), 24 cores each, no SMT | 512 GB DDR5-6400 (2 NUMA nodes of 251 GiB) | CPUs 0–23 on socket 0, 24–47 on socket 1 (one NUMA node each) | `performance` |
| dell2–4 | 2× Xeon Gold 6542Y (Emerald Rapids), 24 cores each, no SMT | 512 GB DDR5-5200 (8 × 64 GB) | the kernel numbers the CPUs round-robin over the sockets and their 4 NUMA nodes (CPU 0 node 0, 1 node 2, 2 node 1, 3 node 3, …; nodes 0–1 socket 0) | `powersave`, EPP `balance_performance` (intel_pstate HWP: the CPU picks its clock; root only) |

So on both nodes up to 24 threads stay on one socket, and the second socket joins from 28 on (the dotted line in the chart); on dell up to 12 threads stay on one NUMA node (sub-NUMA clustering: two per socket). dell2–4 number their CPUs differently (dell2 and dell3 round-robin over the nodes, dell4 node by node: 0–11 node 0), so the kernel's order put the same thread count on different CPUs; the node order is the same placement on all three.

## HIGGS

10.5M rows, 28 features. Training time, mean of 10 runs, and speedup over 1 thread:

| Threads | epyc CART | speedup | epyc C4.5 | speedup | dell CART | speedup | dell C4.5 | speedup |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 (serial) | 7.81 s | 1.0× | 7.40 s | 1.0× | 13.00 s | 1.0× | 12.77 s | 1.0× |
| 2 | 3.99 s | 2.0× | 3.98 s | 1.9× | 6.62 s | 2.0× | 7.20 s | 1.8× |
| 4 | 2.06 s | 3.8× | 2.06 s | 3.6× | 3.79 s | 3.4× | 4.13 s | 3.1× |
| 8 | 1.13 s | 6.9× | 1.15 s | 6.4× | 2.09 s | 6.2× | 2.27 s | 5.6× |
| 12 | 0.78 s | 10.0× | 0.78 s | 9.5× | 1.63 s | 8.0× | 1.76 s | 7.3× |
| 16 | 0.65 s | 12.0× | 0.63 s | 11.7× | 1.22 s | 10.7× | 1.41 s | 9.0× |
| 20 | 0.56 s | 14.0× | 0.57 s | 12.9× | 1.10 s | 11.9× | 1.25 s | 10.2× |
| 24 | 0.48 s | 16.4× | 0.50 s | 14.7× | 0.93 s | 14.0× | 1.03 s | 12.5× |
| 28 | 0.47 s | 16.8× | 0.44 s | 16.7× | 0.88 s | 14.8× | 0.94 s | 13.6× |
| 32 | 0.44 s | 17.8× | 0.45 s | 16.3× | 0.82 s | 15.8× | 0.95 s | 13.4× |
| 36 | 0.40 s | 19.5× | 0.42 s | 17.5× | 0.83 s | 15.7× | 0.92 s | 13.8× |
| 40 | 0.39 s | 20.3× | 0.42 s | 17.6× | 0.81 s | 16.1× | 0.90 s | 14.2× |
| 44 | 0.37 s | 21.4× | 0.42 s | 17.6× | 0.74 s | 17.5× | 0.84 s | 15.2× |
| 48 | 0.36 s | 21.9× | 0.39 s | 19.1× | 0.68 s | 19.1× | 0.81 s | 15.9× |

The trees are CART 2,029 nodes (training accuracy 70.63%) and C4.5 935 nodes (63.76%), depth 10, at every point on both nodes. `scaling.csv` in each run directory has every point with its min–max, efficiency and peak RSS.

- **With all 48 threads epyc is faster:** CART 0.36 against 0.68 s, C4.5 0.39 against 0.81 s (dell1 took 0.54 and 0.67 s; the runs before f53347a9: 0.63 and 0.80 s, 0.63 and 1.11 s).
- **On one thread dell is 1.7× slower** (CART 13.0 against 7.8 s, C4.5 12.8 against 7.4 s), and 1.7–2.3× with every thread count. dell's speed-ups at 48 threads are 19.1× (CART) and 15.9× (C4.5), epyc's 21.9× and 19.1×; up to 12 threads (one NUMA node) dell's speed-up is 2.0× at 2 threads and 8.0× (CART) and 7.3× (C4.5) at 12.
- **epyc's step at the second socket is small:** 16.4× at 24 threads, 16.8× at 28, then 17.8–21.9× to 48. C4.5 gains little from 28 threads (16.7×) to 44 (17.6×), 19.1× at 48.
- **Efficiency at 48 threads:** 46% (CART) and 40% (C4.5) on epyc, 40% and 33% on dell2 (dell1: 49% and 39%). The big nodes near the root are bound by memory bandwidth, and at 0.36–0.81 s the fixed costs show.
- **Spread** (min–max over the mean, `scaling.csv`): on epyc 0.5% on one thread, up to 21% at 2–24 threads and up to 43% from 28 threads on (0.30–0.48 s at 48 threads: a few tens of ms, so the 48-thread mean moves by a few percent between runs of 10: 0.35/0.40 s on 2026-11-19/20, 0.357/0.388 s here); on dell 2% on one thread, 5–12% at 2–12 threads (before the rerun 30–69%), 4–33% from 16 on ([below](#dell-the-noisy-low-thread-counts)).
- **Memory:** 3.5 GiB serial, rising with the spare column slots to 5.6–5.7 GiB from 28 threads on (27 spare slots for 28 features).

## MNIST8M

8.1M rows, 784 features, 10 classes. Training time, mean of 10 runs, and speedup over 1 thread:

| Threads | epyc CART | speedup | epyc C4.5 | speedup | dell CART | speedup | dell C4.5 | speedup |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 (serial) | 114.9 s | 1.0× | 114.0 s | 1.0× | 200.2 s | 1.0× | 203.1 s | 1.0× |
| 2 | 56.24 s | 2.0× | 57.37 s | 2.0× | 93.57 s | 2.1× | 98.20 s | 2.1× |
| 4 | 28.28 s | 4.1× | 28.91 s | 3.9× | 50.17 s | 4.0× | 52.42 s | 3.9× |
| 8 | 14.47 s | 7.9× | 14.87 s | 7.7× | 29.32 s | 6.8× | 30.70 s | 6.6× |
| 12 | 9.91 s | 11.6× | 10.20 s | 11.2× | 23.31 s | 8.6× | 24.55 s | 8.3× |
| 16 | 7.65 s | 15.0× | 7.87 s | 14.5× | 17.28 s | 11.6× | 18.23 s | 11.1× |
| 20 | 6.33 s | 18.1× | 6.57 s | 17.4× | 14.01 s | 14.3× | 14.82 s | 13.7× |
| 24 | 5.56 s | 20.7× | 5.80 s | 19.6× | 12.28 s | 16.3× | 13.17 s | 15.4× |
| 28 | 4.96 s | 23.2× | 5.13 s | 22.2× | 11.13 s | 18.0× | 12.16 s | 16.7× |
| 32 | 4.54 s | 25.3× | 4.78 s | 23.9× | 10.13 s | 19.8× | 11.55 s | 17.6× |
| 36 | 4.19 s | 27.4× | 4.29 s | 26.6× | 9.96 s | 20.1× | 11.22 s | 18.1× |
| 40 | 3.73 s | 30.8× | 3.92 s | 29.0× | 9.05 s | 22.1× | 10.34 s | 19.6× |
| 44 | 3.43 s | 33.5× | 3.70 s | 30.9× | 8.13 s | 24.6× | 9.13 s | 22.2× |
| 48 | 3.16 s | 36.4× | 3.35 s | 34.1× | 7.75 s | 25.9× | 8.63 s | 23.5× |

The trees are CART 2,047 nodes (training accuracy 80.77%) and C4.5 1,453 nodes (70.96%), depth 10, at every point on both nodes.

- **Nearly linear to 48 threads on epyc:** 36.4× (CART) and 34.1× (C4.5), 76% and 71% efficiency. dell reaches 25.9× and 23.5× (54% and 49%), against dell1's 36.2× and 33.6× with twice the memory channels: up to 4 threads dell keeps up (2.1× and 4.0× CART), from 8 threads on it falls behind. With 784 features there are many columns to share among the threads.
- **dell takes 1.7–1.8× epyc's time on one thread and 2.5–2.6× at 48 threads** (CART 7.75 against 3.16 s; dell1 took 5.53 s).
- **No step at the second socket on epyc; on dell memory bandwidth per NUMA node shows:** epyc keeps gaining at every thread count. dell's 12 threads share one NUMA node (8.6× CART, 8.3× C4.5), 24 threads one socket (16.3× and 15.4×), and the second socket adds 1.5–1.6× more (25.9× and 23.5× at 48). In the kernel's order of 2026-11-19 (threads spread over all four nodes from 4 threads on) 12–36 threads were 6–17% faster, 2–4 threads 8–11% slower, 48 threads the same. On dell every point spreads under 12% (CART at 48 threads 22%: one slow run); on epyc at most 2% up to 24 threads and up to 15% from 28 on.
- **Against the runs before (f1fe270):** 2.0× faster serial on epyc (234 → 115 s CART), 1.9× at 48 threads (5.92 → 3.16 s).
- **Memory:** 71.1 GiB serial to 74.0 GiB at 48 threads: the spare slots are small against the data.

## SOREL-20M

12.7M rows, 2,381 features, 2 classes (the full set, as in Table I; the GPUs get the 4M subsample). Training time, mean of 10 runs, and speedup over 1 thread:

| Threads | epyc CART | speedup | epyc C4.5 | speedup | dell CART | speedup | dell C4.5 | speedup |
|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 1 (serial) | 604.6 s | 1.0× | 589.0 s | 1.0× | 1,021 s | 1.0× | 1,029 s | 1.0× |
| 2 | 282.7 s | 2.1× | 290.3 s | 2.0× | 494.4 s | 2.1× | 523.8 s | 2.0× |
| 4 | 143.9 s | 4.2× | 149.0 s | 4.0× | 258.6 s | 3.9× | 272.4 s | 3.8× |
| 8 | 77.05 s | 7.8× | 80.17 s | 7.3× | 150.9 s | 6.8× | 160.5 s | 6.4× |
| 12 | 54.18 s | 11.2× | 56.53 s | 10.4× | 119.6 s | 8.5× | 127.4 s | 8.1× |
| 16 | 41.04 s | 14.7× | 42.63 s | 13.8× | 91.24 s | 11.2× | 97.78 s | 10.5× |
| 20 | 34.38 s | 17.6× | 35.98 s | 16.4× | 73.35 s | 13.9× | 79.25 s | 13.0× |
| 24 | 30.46 s | 19.9× | 32.18 s | 18.3× | 64.43 s | 15.8× | 70.09 s | 14.7× |
| 28 | 24.67 s | 24.5× | 25.77 s | 22.9× | 56.66 s | 18.0× | 64.28 s | 16.0× |
| 32 | 21.28 s | 28.4× | 22.25 s | 26.5× | 51.20 s | 19.9× | 58.75 s | 17.5× |
| 36 | 19.05 s | 31.7× | 19.66 s | 30.0× | 48.70 s | 21.0× | 55.93 s | 18.4× |
| 40 | 17.14 s | 35.3× | 17.66 s | 33.3× | 43.11 s | 23.7× | 49.26 s | 20.9× |
| 44 | 15.88 s | 38.1× | 16.32 s | 36.1× | 38.76 s | 26.3× | 45.07 s | 22.8× |
| 48 | 15.08 s | 40.1× | 15.50 s | 38.0× | 36.48 s | 28.0× | 42.82 s | 24.0× |

The trees are CART 1,767 nodes (training accuracy 91.98%) and C4.5 379 nodes (81.73%), depth 10, at every point on both nodes.

- **The best scaling of the three:** 40.1× (CART) and 38.0× (C4.5) on epyc, 84% and 79% efficiency; dell 28.0× and 24.0× (58% and 50%). With 2,381 features every thread has many columns to sweep, and at 15 s a run the fixed costs are small.
- **The second socket helps on epyc:** 19.9× at 24 threads, 24.5× at 28 (CART), as its memory bandwidth joins.
- **dell takes 1.7–1.75× epyc's time on one thread and 2.4–2.8× at 48 threads** (CART 36.5 against 15.1 s, C4.5 42.8 against 15.5 s).
- **Spread:** on epyc at most 4% on one thread (two of the ten runs per protocol 2–3% slower, with about 50,000 compaction stalls; [below](#epyc-the-rerun-with-the-page-cache-evicted)) and at most 5% elsewhere; on dell at most 10%.
- **Memory:** 338 GiB serial (CART) to 345 GiB at 48 threads, C4.5 352–355 GiB: more than one NUMA node (251 GiB on epyc), so every run fills node 0 and spills to node 1.
- **Parts:** epyc ten jobs of one run each (both protocols, about 1.9 h), dell twenty (one protocol each, 2.1–2.5 h).

## epyc: the rerun with the page cache evicted

**2026-12-01.** The first SOREL-20M run on epyc (2026-11-30, the same plan on epyc1 and epyc2, jobs 227–264 with the dell parts) was 4–6% slower on one thread than the final runs of 2026-11-19 (`cluster-sorel/serial-epyc-sorel`): CART 632.7 s against 607.8 s, C4.5 623.9 s against 590.5 s (48 threads: 15.06 and 15.49 s, the same). It is kept as evidence in [epyc-sorel-compaction-2026-11-30](epyc-sorel-compaction-2026-11-30/) (its `machine.json` still names the run `cpu-epyc-sorel`).

- **Cause: memory compaction.** Each one-thread run had 63,000–98,000 compaction stalls (`vmstat_compact_stall` in `results.jsonl`), and presort took 211–245 s (CART) instead of 184 s. Other jobs' files filled 32–60 GB of page cache on the nodes; `run.py --drop-cache` drops only the dataset's own pages. SOREL-20M needs more than a NUMA node, so the kernel compacted the fragmented free memory for transparent huge pages. epyc also runs a newer kernel since its reboot on 2026-11-27 (7.0.0-44; the final runs were on -42).
- **The fix:** every job of the rerun first runs [`bench/tools/cluster/evict_cache.py`](../tools/cluster/evict_cache.py) (no root needed: for each NUMA node, a process bound to it touches anonymous memory until the node's page cache is gone, then exits). Both nodes then start with about 250 GiB free and under 2 GiB of page cache. Each job ran `evict_cache.py`, then `bench/tools/cluster/batch.sh` on a plan of one line, `- cluster-cpu-scaling-evict/cpu-epyc-<data>/parts p<n> <data> tree <runs> cart_depth10,c45_depth10_unpruned scaling 14400 RUN_EXTRA=--hash-trees,LONG_RUNS=0` (runs 10 for HIGGS, 5 for each MNIST8M part, 1 for each SOREL-20M part; merged into `cluster-cpu-scaling/cpu-epyc-<data>` afterwards; the dell SOREL-20M parts the same line into `cluster-cpu-scaling/cpu-dell-sorel/parts`, with one protocol and no eviction).
- **Result:** SOREL-20M on one thread 604.6 and 589.0 s (within 0.6% of the final runs), presort 184–202 s (CART). On kernel -44 a run that fills node 0 still stalls sometimes: 37 to 56,000 stalls per one-thread run, and the two runs per protocol with about 50,000 are the 2–3% slower ones. HIGGS and MNIST8M fit one node and had no stalls.
- **All three datasets were rerun, not only SOREL-20M,** so that the epyc panel and Table I are the same runs. Against the runs of 2026-11-19/20: HIGGS one thread 7.81/7.40 s against 7.90/7.49 s, 48 threads 0.357/0.388 s against 0.35/0.40 s; MNIST8M one thread 114.9/114.0 s against 115.1/113.9 s, 48 threads 3.16/3.35 s against 3.30/3.47 s.

## dell: the noisy low thread counts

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
