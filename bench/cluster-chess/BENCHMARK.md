# Chess 3×3 on the mordor3 cluster: 1M to 1000M rows on two GPU and two CPU servers, CART and C4.5 at depth ≤ 10 without pruning

- **Runs:** every case on hopper and ampere (CUDA `--hybrid` and `--gpu-only`), and on epyc and dell (`--parallel` on both sockets, `--optimized`, `--baseline`). Each run a fresh process. 30 runs a case, 10 for `--optimized` at 1M–100M rows (the tables give the count in brackets, the charts on every bar or legend entry); the data staged in RAM (`/dev/shm`) and a 2 s CPU warm-up before every run ([bench/tools/README.md](../tools/README.md)). Only `--baseline` (one thread, the November runs, 10 runs a case) read from NFS with no warm-up.
- **Builds:** ./tree 38f78b59 for every case but `--baseline` (2026-12-22 to 24): hopper job 655, ampere 635; `--parallel` epyc1 job 1081 and dell4 1088; `--optimized` at 1M and 1000M epyc2 job 1094 and dell3 1092, at 10M and 100M epyc1 job 1081 and dell4 1088 ([which job ran what](../tools/cluster/README.md#the-rerun-on-38f78b59-2026-12-22-to-24)). The CUDA runs time ./tree's GPU setup (memory pool, staging buffers): only the bare CUDA context is untimed ([bench/tools/README.md](../tools/README.md#how-time-is-measured)). `--baseline` is from 2026-11-11/12 (f1fe270e on epyc, ce907ddf on dell): its code has not changed since 2026-11-02, so it stands. The results the December runs replace are in git at 11028a41 (76aaaabc, 2026-12-16/17); the 10-run results of November (CUDA 7f98876f, `--parallel` 82745fb5/81bf6e6c) at bc69f7ed; the CUDA runs before 7f98876f at 2c9ff876; the 2026-11-15 CPU runs at bae12944^; the runs before them (f1fe270e) at 1e655067.
- **Each node ran alone** and was reserved whole (`--exclusive`). The GPU runs use one GPU and every CPU of the node, the GPU's socket first: hopper's GPU 2 (NUMA node 1, CPUs 16–31, then 0–15), ampere's GPU 0 (NUMA node 0, CPUs 0–47), memory first-touch (`run.log`).
- **Same trees:** every case built the same tree on every node and backend (`--hash-trees`), the same as in the runs before: 17 nodes (9 leaves), depth 4, 100% training accuracy, at every size. That is the exact tree of a 3×3 board.
- **Settings:** ./tree's defaults. `cart_depth10` and `c45_depth10_unpruned`, like every other test-set benchmark: depth ≤ 10 without pruning. The tree stops at depth 4, so the limit never acts. Chess has no test set since f2a4f921: the tree is exact, and the training accuracy is reported.

How the runs are made, and where the data came from: [bench/tools/cluster/README.md](../tools/cluster/README.md).

The charts:
- `chart-chess_1m.png`, `chart-chess_10m.png`, `chart-chess_100m.png`, `chart-chess_1b.png`: one `testset_chart.py` chart per size. A bar is the mean of the runs, the whisker runs from the fastest to the slowest run, and its label gives the mean ± standard deviation and the number of runs.
- `chart-rows.png`: `rows_chart.py`, means against the rows, with whiskers from the fastest to the slowest run (without `--baseline`); the legend gives the runs per line.

**The dataset** is a 3×3 checkerboard: two features, x and y, uniform in [0, 3] with six decimals. The class alternates over the nine unit squares (on five of them: 55.5% of the rows), with no noise. Four sizes:

| Dataset | Training rows | CSV | Note |
|---|--:|--:|---|
| `chess_1m` | 1,000,000 | 20 MB | the first 1M rows of `chess_2b` (`./tree --rows`) |
| `chess_10m` | 10,000,000 | 200 MB | the first 10M rows of `chess_2b` |
| `chess_100m` | 100,000,000 | 2.0 GB | the first 100M rows of `chess_2b` |
| `chess_1b` | 1,000,000,000 | 20.8 GB | its own file: 100M distinct rows, each 10 times |

`chess_2b` (2,000M rows, 41.6 GB) and its other prefixes (50M, 500M) are used by [cluster-profiling](../cluster-profiling/BENCHMARK.md). The 1M, 10M and 100M trees hash as with the earlier copied files.

**What it measures.** The tree is tiny (4 levels, 8 splits), so a run is the presort plus a few full sweeps over all rows: time per row at the top levels, without the many small nodes of a deep tree. With two features, the CPU backend has only two columns to share among 48 threads.

| Run | Node | CPU | RAM | GPU | Backend |
|---|---|---|---|---|---|
| `cuda-hopper-*` | hopper | 2× Xeon Gold 6444Y, 32 cores | 1 TB DDR5-4800 | H100 PCIe 80 GB (GPU 2) | `--hybrid`, 32 CPU threads |
| `cuda-ampere-*` | ampere | 2× EPYC 7402, 48 cores | 1 TB DDR4-3200 | A100 80 GB PCIe (GPU 0) | `--hybrid`, 48 CPU threads |
| `gpuonly-hopper-*`, `gpuonly-ampere-*` | hopper, ampere | as above | | as above | `--gpu-only` (on the same CPUs) |
| `cpu-epyc-*` | epyc1 | 2× EPYC 9255 (Zen 5), 48 cores | 512 GB DDR5-6400 | – | `--parallel` (48 threads) |
| `cpu-dell-*` | dell4 | 2× Xeon Gold 6542Y, 48 cores | 512 GB DDR5-5200 (8 × 64 GB, 8 of the 16 channels) | – | `--parallel` (48 threads) |
| `serial-epyc-*`, `simple-epyc-*` | epyc2 (10M, 100M and `--baseline`: epyc1; the same hardware) | | | – | `--optimized`, `--baseline` (1 thread, the whole node reserved) |
| `serial-dell-*`, `simple-dell-*` | dell3 (10M and 100M: dell4; `--baseline` dell1; the same CPUs) | | | – | `--optimized`, `--baseline` (1 thread, the whole node reserved) |

## Time and memory against the rows

![time, RAM and VRAM against the training rows](chart-rows.png)

Training time (`train total`: presort and build, on CUDA also GPU setup and upload; not reading the data), mean of the runs (runs in brackets):

| CART, no pruning | 1M | 10M | 100M | 1000M |
|---|--:|--:|--:|--:|
| CUDA hybrid · hopper (H100 PCIe + 32 threads) | 50 ms (30) | 61 ms (30) | **89 ms** (30) | **600 ms** (30) |
| CUDA hybrid · ampere (A100 80GB PCIe + 48 threads) | 46 ms (30) | 56 ms (30) | 111 ms (30) | 951 ms (30) |
| GPU only · hopper | 49 ms (30) | 65 ms (30) | 89 ms (30) | 619 ms (30) |
| GPU only · ampere | 47 ms (30) | 55 ms (30) | 109 ms (30) | 977 ms (30) |
| Parallel · epyc (EPYC 9255, 48 threads) | **20 ms** (30) | **45 ms** (30) | 172 ms (30) | 1.50 s (30) |
| Parallel · dell (Xeon 6542Y, 48 threads) | 51 ms (30) | 72 ms (30) | 319 ms (30) | 3.77 s (30) |
| Optimized · epyc (1 thread) | 19 ms (10) | 224 ms (10) | 2.06 s (10) | 38.97 s (30) |
| Optimized · dell (1 thread) | 36 ms (10) | 388 ms (10) | 4.07 s (10) | 52.47 s (30) |
| Baseline · epyc (1 thread) | 481 ms (10) | 6.20 s (10) | 78.70 s (10) | 922 s (10) |
| Baseline · dell (1 thread) | 487 ms (10) | 6.23 s (10) | 80.98 s (10) | 965 s (10) |

| C4.5, no pruning | 1M | 10M | 100M | 1000M |
|---|--:|--:|--:|--:|
| CUDA hybrid · hopper | 50 ms (30) | 63 ms (30) | **96 ms** (30) | **672 ms** (30) |
| CUDA hybrid · ampere | 49 ms (30) | 59 ms (30) | 122 ms (30) | 1.06 s (30) |
| GPU only · hopper | 51 ms (30) | 68 ms (30) | 97 ms (30) | 694 ms (30) |
| GPU only · ampere | 48 ms (30) | 57 ms (30) | 121 ms (30) | 1.08 s (30) |
| Parallel · epyc | **23 ms** (30) | **53 ms** (30) | 200 ms (30) | 1.75 s (30) |
| Parallel · dell | 59 ms (30) | 86 ms (30) | 356 ms (30) | 4.10 s (30) |
| Optimized · epyc | 26 ms (10) | 285 ms (10) | 2.39 s (10) | 41.52 s (30) |
| Optimized · dell | 45 ms (10) | 464 ms (10) | 4.55 s (10) | 56.81 s (30) |
| Baseline · epyc | 598 ms (10) | 7.36 s (10) | 90.33 s (10) | 1,039 s (10) |
| Baseline · dell | 601 ms (10) | 7.32 s (10) | 91.90 s (10) | 1,075 s (10) |

Peak memory (the same for CART and C4.5 within 0.01 GiB):

| | 1M | 10M | 100M | 1000M |
|---|--:|--:|--:|--:|
| RAM, `--parallel` | 0.05 GiB | 0.43 GiB | 4.15 GiB | 40.6 GiB |
| RAM, `--optimized` | 0.05 GiB | 0.40 GiB | 3.93 GiB | 39.2 GiB |
| RAM, `--baseline` | 0.03 GiB | 0.26 GiB | 2.19 GiB | 21.4 GiB |
| RAM, CUDA hybrid (hopper / ampere) | 0.39 / 0.38 GiB | 0.45 / 0.44 GiB | 1.28 / 1.28 GiB | 9.67 / 9.66 GiB |
| RAM, GPU only (hopper / ampere) | 0.40 / 0.39 GiB | 0.48 / 0.48 GiB | 1.32 / 1.32 GiB | 9.71 / 9.71 GiB |
| VRAM, CUDA hybrid (hopper / ampere) | 0.53 / 0.49 GiB | 0.88 / 0.85 GiB | 3.44 / 3.41 GiB | 25.4 / 25.4 GiB |
| VRAM, GPU only (hopper / ampere) | 0.53 / 0.49 GiB | 0.80 / 0.76 GiB | 3.00 / 2.97 GiB | 24.9 / 24.9 GiB |

- **Up to 10M rows epyc's 48 threads are the fastest:** 20–23 ms at 1M, 2.0–2.5× faster than the fastest GPU run (46–51 ms on both GPUs), and 45–53 ms at 10M (1.1–1.3× faster than the A100, 1.2–1.5× than the H100). There a GPU run is mostly its timed setup (42–60 ms, against a build of 4–6 ms).
  - From 100M rows on the H100 leads: hybrid is 1.9× (CART) to 2.1× (C4.5) faster than epyc at 100M (89–96 ms) and **2.5–2.6× at 1000M** (0.60–0.67 s); GPU only is within 1% of hybrid at 100M and 3% slower at 1000M (0.62–0.69 s).
  - The A100 is 1.6–1.7× faster than epyc at 100M (109–122 ms) and 1.5–1.7× at 1000M (0.95–1.08 s), hybrid and GPU only within 3% of each other.
- **From 100M to 1000M** (10× the rows) the time grows 6.8–7.1× on the H100 (its fixed setup is a smaller share at 1000M), 8.6–8.9× on the A100, 8.7–8.8× on epyc and 11.5–11.8× on dell.
- **epyc is 1.8–1.9× faster than dell at 100M rows and 2.3–2.5× at 1000M**, where dell's 48 threads share 8 memory channels; 1.6× at 10M and 2.5–2.6× at 1M, where dell's fixed costs dominate.
- **Memory is linear in the rows:** 43 bytes per row with `--parallel` (40.6 GiB for 1000M rows, 2G values: 22 bytes per value) and 27 bytes per row of VRAM (25.4 GiB of the 80 GB). Every size fits on every GPU; the 40 GB A100s of ampere would hold the 1000M set too. A CUDA run needs about a quarter of the host RAM of a `--parallel` run (9.67 GiB hybrid, 9.71 GiB GPU only at 1000M; 24.9 GiB before 7f98876f), `--baseline` about half (21.4 GiB).
- **Against the runs of 2026-12-16/17 (76aaaabc, in git at 11028a41)**, the same trees: at 1000M `--parallel` is 3% (epyc, CART) to 6% (C4.5 on both nodes) faster, dell's CART the same, and CUDA the same to 6% faster. The smaller sets are a little slower: up to 5 ms at 1M and 10M on the GPUs, 5–9 ms at 10M with `--parallel` (epyc 38 → 45 ms, CART) and 11–15 ms at 100M on epyc.

## Serial (one thread)

Means of the runs; train total = presort + build (prune ≈ 0).

| | 1M | 10M | 100M | 1000M | 1000M / 100M |
|---|--:|--:|--:|--:|--:|
| epyc CART: presort | 9 ms | 121 ms | 1.21 s | 12.24 s | 10.1× |
| epyc CART: build | 10 ms | 103 ms | 848 ms | 26.73 s | 31.5× |
| dell CART: presort | 21 ms | 225 ms | 2.23 s | 21.80 s | 9.8× |
| dell CART: build | 15 ms | 163 ms | 1.83 s | 30.67 s | 16.7× |
| epyc C4.5: build | 15 ms | 137 ms | 1.11 s | 29.20 s | 26.2× |
| dell C4.5: build | 23 ms | 216 ms | 2.26 s | 34.91 s | 15.4× |

| Speed-up of 48 threads over 1 (train total) | 1M | 10M | 100M | 1000M |
|---|--:|--:|--:|--:|
| epyc CART / C4.5 | 1.0× / 1.1× | 5.0× / 5.4× | 12.0× / 12.0× | 26.0× / 23.7× |
| dell CART / C4.5 | 0.7× / 0.8× | 5.4× / 5.4× | 12.8× / 12.8× | 13.9× / 13.9× |

- **Up to 100M rows, the serial time grows with the rows** (8–12× per 10× rows), and epyc is 1.6–2.0× faster than dell.
- **At 1000M the serial build is 15–32× its 100M time**, while the presort stays at 10×: one thread moves a column of 1G rows, far beyond the caches ([the section below](#history-the-1000m-slowdown-and-its-fix-2026-10-19)). The blocked partition that fixed this needs more than one thread. d2957ff2 halved the build at 1000M (epyc CART 86.3 → 26.8 s, dell 77.9 → 30.6 s), and epyc leads at every size (1.3–1.4× dell at 1000M).
- **Parallelism pays off only with the rows.** At 1M rows, 48 threads are no faster than one (0.7–1.1×). The speed-up grows to 5× at 10M and 12–13× at 100M on both, and 24–26× on epyc and 14× on dell at 1000M (dell4's 8 memory channels; dell1, with 16, reached 18–19×).
- **`--baseline`**, the reference implementation, takes 23–25× `--optimized`'s time at 1M on epyc, 38× at 100M and 24–25× at 1000M; on dell 13–20×. `--baseline` itself is the same on epyc and dell within 5%, with about half the RAM of `--optimized`.

## GPU only

`--gpu-only`: every node is grown on the GPU, with no hand-offs to the CPU and no host arena for them, on the same CPUs as the hybrid runs. Means of the runs, CART (C4.5 the same within a few ms):

| | 1M | 10M | 100M | 1000M |
|---|--:|--:|--:|--:|
| hopper, hybrid: GPU setup / build | 45 / 4 ms | 55 / 5 ms | 74 / 14 ms | 280 / 319 ms |
| hopper, GPU only: GPU setup / build | 45 / 4 ms | 59 / 6 ms | 75 / 14 ms | 298 / 320 ms |
| ampere, hybrid: GPU setup / build | 42 / 4 ms | 51 / 5 ms | 92 / 18 ms | 532 / 419 ms |
| ampere, GPU only: GPU setup / build | 42 / 5 ms | 49 / 5 ms | 90 / 18 ms | 557 / 419 ms |

- **GPU only and hybrid are now alike here:** setups within 1–4 ms up to 100M rows (hybrid's 18–25 ms shorter at 1000M) and the same builds. Hybrid's setup no longer makes its own 256 MB of page-locked hand-off buffers (they share the upload block since 1f68e858; in November it was 100–145 ms slower), and this tree's 17 nodes are all far above the hand-off size, so the hybrid run hands nothing to the CPU.
- **Still the fastest on the big sets:** 2.4–2.5× (H100) and 1.5–1.6× (A100) faster than epyc's 48 threads at 1000M, and 60–63× (H100) faster than one epyc thread.
- **A quarter of the host RAM:** 9.71 GiB at 1000M against 9.67 GiB for hybrid and 40.6 GiB for `--parallel`. The VRAM is 0.5 GiB less than hybrid's (no 512 MB hand-off ring).
- **Reading the data is the cost:** a whole 1000M process (`wall_seconds`) takes 1.5–4.7 s on hopper and 1.8–3.7 s on ampere from `/dev/shm` (11–14 s from NFS in November). The training time above excludes it.

## History: the 1000M slowdown and its fix (2026-10-19)

**Before the fix**, the CPU time grew 13–41× from 100M to 1000M rows, 10× the rows. The times before and after, as measured on 2026-10-19 (medians of 3 runs, at 1000M on dell and dell512 of 10; the builds are in git, the run folders were replaced since):

| Before (2a9d64e) → after (d9da007) | 100M CART | 100M C4.5 | 1000M CART | 1000M C4.5 |
|---|--:|--:|--:|--:|
| epyc | 1.15 → 0.69 s | 1.35 → 0.66 s | 47.19 → **6.46 s** (7.3×) | 40.98 → **7.31 s** (5.6×) |
| dell | 2.43 → 1.21 s | 3.47 → 1.51 s | 34.20 → **9.95 s** (3.4×) | 43.33 → **12.32 s** (3.5×) |
| dell512 | 2.75 → 1.32 s | 3.18 → 1.63 s | 36.00 → **11.68 s** (3.1×) | 48.32 → **14.32 s** (3.4×) |

**The cause** was the partition of the big nodes.
- A node of the CPU builder is split by moving every column except the winner's into its children. Normally each column is moved by one thread, fused with the children's sweep.
- With two features, there is one column to move. So one thread moved all 1G rows of the root, and then of its children, while the other 47 waited.
- A single thread moving a column becomes much slower once the column is far beyond the caches: 3.5 ns per row at 100M rows, about 30 ns at 1000M.
- The builder already had a mode that partitions a node in blocks across all threads, but it used that mode only when spare memory ran short.

**The fix:** a node of at least 2^20 rows is also partitioned in blocks when its columns to move would keep at most one thread in 8 busy (48 threads: 1–6 columns).
- In blocks the node loses the fused sweep. Forcing the blocked mode on the other datasets cost airline (12 columns) 0–15%, and SUSY and HIGGS (17 and 27 columns) up to 50%. Those datasets are outside the new rule and keep the fused sweeps.
- The trees are unchanged: the golden tests pass, and so do checks of 3M synthetic rows with 2 and 3 features.

**Ruled out:**
- The TLB: the columns are on huge pages.
- The repeated rows of the 1000M set.
- Prefetching the partition bitmap: no gain at 1000M, and slower on airline.

**At 1M rows** (below 2^20) the code path is unchanged; the differences there (dell CART 70 → 78 ms) are run-to-run noise.

**At 10M rows** the new path is used, with mixed results:
- dell: 1.3–1.4× faster.
- dell512 C4.5: 1.4× faster.
- epyc, and dell512 CART: unchanged.

Some 10M cases had a single slow run (up to 0.77 s on epyc), which the median leaves out.

## One chart per size

![chess 3x3, 1M rows](chart-chess_1m.png)

![chess 3x3, 10M rows](chart-chess_10m.png)

![chess 3x3, 100M rows](chart-chess_100m.png)

![chess 3x3, 1000M rows](chart-chess_1b.png)

## Notes

- **Not timed:** reading the data (the binary `.f32` columns; `--baseline` read the CSV), the per-run warm-up, and the data check before each job (SHA-256 of every prepared file and every CSV row against the binary files). The runs read their input from `/dev/shm`; those of `--baseline` (November) over NFS (`--drop-cache`). A whole `chess_1b` process (`wall_seconds`) took 1.5–4.7 s on hopper and 1.8–3.7 s on ampere, 2.2–3.5 s with `--parallel` on epyc and 5.2–6.4 s on dell, 59–81 s with `--optimized` and 980–1,160 s with `--baseline` (whose runs of 2026-11-11/12 parsed the CSV).
- **Hopper's and ampere's 1M and 10M runs** are dominated by fixed costs (the timed GPU setup, 42–60 ms on both); their order there says little about the GPUs.
- **dell against dell512** (dell2, half the memory channels: 1.10–1.36× dell's time at 1000M with 58% of its bandwidth) and **one socket against both** were measured on ec77727 (2026-10-29/30); those runs are in git before 6bf6705a.
- **The originals** (C4.5 files from mordor3's `~/chess`) were deleted after the conversion; `datasets/chess/chess_*.csv` on mordor3 are the only copies.
