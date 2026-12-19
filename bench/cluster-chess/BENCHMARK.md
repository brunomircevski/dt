# Chess 3×3 on the mordor3 cluster: 1M to 1000M rows on two GPU and two CPU servers, CART and C4.5 at depth ≤ 10 without pruning

- **Runs:** every case on hopper and ampere (CUDA `--hybrid` and `--gpu-only`), and on epyc and dell (`--parallel` on both sockets, `--optimized`, `--baseline`). Each run a fresh process. Since 2026-12-16: 30 runs a case, the data staged in RAM (`/dev/shm`) and a 2 s CPU warm-up before every run ([bench/tools/README.md](../tools/README.md)); `--optimized` at 1M–100M rows and `--baseline` (one thread, the November runs, 10 runs a case) read from NFS with no warm-up (the tables give the count in brackets, the charts on every bar or legend entry).
- **Builds:** ./tree 76aaaabc (2026-12-16/17, the code of the papers) for every CUDA and `--parallel` case and for `--optimized` at 1000M: hopper job 341, ampere 344, epyc1 346 (`--parallel`), dell4 348 (`--parallel`), epyc2 347 and dell2 350 (`--optimized`). The CUDA runs time ./tree's GPU setup (memory pool, staging buffers): only the bare CUDA context is untimed ([bench/tools/README.md](../tools/README.md#how-time-is-measured)). `--optimized` at 1M–100M is from 2026-11-17 (82745fb5 on epyc2; dell3's rerun, job 320, recorded as 9c57bbd1, the same build): one thread, whose code at these sizes the December changes did not touch (its 1000M time moved by 0.5%). `--baseline` is from 2026-11-11/12 (f1fe270e on epyc, ce907ddf on dell): its code has not changed since 2026-11-02, so it stands. The 10-run results of November (CUDA 7f98876f, `--parallel` 82745fb5/81bf6e6c) are in git at bc69f7ed; the CUDA runs before 7f98876f at 2c9ff876; the 2026-11-15 CPU runs at bae12944^; the runs before them (f1fe270e) at 1e655067.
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
| `serial-epyc-*`, `simple-epyc-*` | epyc2 (`--baseline` epyc1; the same hardware) | | | – | `--optimized`, `--baseline` (1 thread, the whole node reserved) |
| `serial-dell-*`, `simple-dell-*` | dell3 (1000M: dell2; `--baseline` dell1; the same CPUs) | | | – | `--optimized`, `--baseline` (1 thread, the whole node reserved) |

## Time and memory against the rows

![time, RAM and VRAM against the training rows](chart-rows.png)

Training time (`train total`: presort and build, on CUDA also GPU setup and upload; not reading the data), mean of the runs (runs in brackets):

| CART, no pruning | 1M | 10M | 100M | 1000M |
|---|--:|--:|--:|--:|
| CUDA hybrid · hopper (H100 PCIe + 32 threads) | 48 ms (30) | 61 ms (30) | **94 ms** (30) | **618 ms** (30) |
| CUDA hybrid · ampere (A100 80GB PCIe + 48 threads) | 44 ms (30) | 54 ms (30) | 113 ms (30) | 1.01 s (30) |
| GPU only · hopper | 50 ms (30) | 62 ms (30) | 94 ms (30) | 630 ms (30) |
| GPU only · ampere | 44 ms (30) | 52 ms (30) | 112 ms (30) | 1.02 s (30) |
| Parallel · epyc (EPYC 9255, 48 threads) | **19 ms** (30) | **38 ms** (30) | 157 ms (30) | 1.54 s (30) |
| Parallel · dell (Xeon 6542Y, 48 threads) | 49 ms (30) | 67 ms (30) | 321 ms (30) | 3.77 s (30) |
| Optimized · epyc (1 thread) | 19 ms (10) | 225 ms (10) | 2.07 s (10) | 38.95 s (30) |
| Optimized · dell (1 thread) | 35 ms (10) | 384 ms (10) | 4.02 s (10) | 50.39 s (30) |
| Baseline · epyc (1 thread) | 481 ms (10) | 6.20 s (10) | 78.70 s (10) | 922 s (10) |
| Baseline · dell (1 thread) | 487 ms (10) | 6.23 s (10) | 80.98 s (10) | 965 s (10) |

| C4.5, no pruning | 1M | 10M | 100M | 1000M |
|---|--:|--:|--:|--:|
| CUDA hybrid · hopper | 49 ms (30) | 61 ms (30) | **100 ms** (30) | **670 ms** (30) |
| CUDA hybrid · ampere | 45 ms (30) | 55 ms (30) | 119 ms (30) | 1.09 s (30) |
| GPU only · hopper | 51 ms (30) | 64 ms (30) | 101 ms (30) | 693 ms (30) |
| GPU only · ampere | 46 ms (30) | 55 ms (30) | 120 ms (30) | 1.08 s (30) |
| Parallel · epyc | **22 ms** (30) | **46 ms** (30) | 189 ms (30) | 1.85 s (30) |
| Parallel · dell | 59 ms (30) | 77 ms (30) | 384 ms (30) | 4.37 s (30) |
| Optimized · epyc | 26 ms (10) | 267 ms (10) | 2.41 s (10) | 42.13 s (30) |
| Optimized · dell | 45 ms (10) | 458 ms (10) | 4.64 s (10) | 56.32 s (30) |
| Baseline · epyc | 598 ms (10) | 7.36 s (10) | 90.33 s (10) | 1,039 s (10) |
| Baseline · dell | 601 ms (10) | 7.32 s (10) | 91.90 s (10) | 1,075 s (10) |

Peak memory (the same for CART and C4.5 within 0.01 GiB):

| | 1M | 10M | 100M | 1000M |
|---|--:|--:|--:|--:|
| RAM, `--parallel` | 0.05 GiB | 0.43 GiB | 4.15 GiB | 40.6 GiB |
| RAM, `--optimized` | 0.05 GiB | 0.40 GiB | 3.93 GiB | 39.2 GiB |
| RAM, `--baseline` | 0.03 GiB | 0.26 GiB | 2.19 GiB | 21.4 GiB |
| RAM, CUDA hybrid (hopper / ampere) | 0.38 / 0.37 GiB | 0.43 / 0.43 GiB | 1.27 / 1.27 GiB | 9.65 / 9.65 GiB |
| RAM, GPU only (hopper / ampere) | 0.39 / 0.38 GiB | 0.47 / 0.46 GiB | 1.31 / 1.30 GiB | 9.70 / 9.69 GiB |
| VRAM, CUDA hybrid (hopper / ampere) | 0.53 / 0.49 GiB | 0.88 / 0.85 GiB | 3.44 / 3.41 GiB | 25.4 / 25.4 GiB |
| VRAM, GPU only (hopper / ampere) | 0.51 / 0.47 GiB | 0.73 / 0.70 GiB | 2.94 / 2.91 GiB | 24.9 / 24.9 GiB |

- **Up to 10M rows epyc's 48 threads are the fastest:** 19–22 ms at 1M, 2.0–2.6× faster than the fastest GPU run (the A100's 44–46 ms, the H100's 48–51 ms), and 38–46 ms at 10M (1.2–1.4× the A100, 1.3–1.6× the H100). There a GPU run is mostly its timed setup (39–56 ms, against a build of 4–6 ms).
  - From 100M rows on the H100 leads: hybrid is 1.7× (CART) to 1.9× (C4.5) faster than epyc at 100M (94–100 ms) and **2.5–2.8× at 1000M** (0.62–0.67 s); GPU only is within 1–3% of hybrid at 100M and 2–3% slower at 1000M (0.63–0.69 s).
  - The A100 is 1.4–1.6× faster than epyc at 100M (112–120 ms) and 1.5–1.7× at 1000M (1.01–1.09 s), hybrid and GPU only alike.
- **From 100M to 1000M** (10× the rows) the time grows 6.6–6.9× on the H100 (its fixed setup is a smaller share at 1000M), 9.0–9.2× on the A100, 9.8× on epyc and 11.4–11.7× on dell.
- **epyc is 2.0× faster than dell at 100M rows and 2.4× at 1000M**, where dell's 48 threads share 8 memory channels; 1.7–1.8× at 10M and 2.6–2.7× at 1M, where dell's fixed costs dominate.
- **Memory is linear in the rows:** 43 bytes per row with `--parallel` (40.6 GiB for 1000M rows, 2G values: 22 bytes per value) and 27 bytes per row of VRAM (25.4 GiB of the 80 GB). Every size fits on every GPU; the 40 GB A100s of ampere would hold the 1000M set too. A CUDA run needs about a quarter of the host RAM of a `--parallel` run (9.65 GiB hybrid, 9.70 GiB GPU only at 1000M; 24.9 GiB before 7f98876f), `--baseline` about half (21.4 GiB).
- **Against the November runs (10 a case, no warm-up, from NFS; in git at bc69f7ed)**, the same trees: the GPU setup fell from 84–273 ms to 39–89 ms up to 100M rows (hybrid most: its hand-off buffers share the upload block since 1f68e858), so the GPU runs are 1.7–5.2× faster at 1M–100M and 1.1–1.4× at 1000M; epyc's `--parallel` is 1.1–2.0× faster at 10M–1000M (the December partition and NUMA changes) and 1.1–1.3× slower at 1M. dell's `--parallel` moved from dell2 to dell4, so it is not compared.

## Serial (one thread)

Means of the runs; train total = presort + build (prune ≈ 0).

| | 1M | 10M | 100M | 1000M | 1000M / 100M |
|---|--:|--:|--:|--:|--:|
| epyc CART: presort | 9 ms | 121 ms | 1.21 s | 12.24 s | 10.1× |
| epyc CART: build | 10 ms | 103 ms | 857 ms | 26.71 s | 31.2× |
| dell CART: presort | 21 ms | 224 ms | 2.24 s | 20.38 s | 9.1× |
| dell CART: build | 15 ms | 161 ms | 1.78 s | 30.01 s | 16.8× |
| epyc C4.5: build | 15 ms | 137 ms | 1.13 s | 29.17 s | 25.9× |
| dell C4.5: build | 22 ms | 216 ms | 2.23 s | 34.20 s | 15.3× |

| Speed-up of 48 threads over 1 (train total) | 1M | 10M | 100M | 1000M |
|---|--:|--:|--:|--:|
| epyc CART / C4.5 | 1.0× / 1.1× | 6.0× / 5.8× | 13.2× / 12.8× | 25.3× / 22.7× |
| dell CART / C4.5 | 0.7× / 0.8× | 5.7× / 6.0× | 12.5× / 12.1× | 13.4× / 12.9× |

- **Up to 100M rows, the serial time grows with the rows** (about 10× per 10× rows), and epyc is 1.7–2.2× faster than dell.
- **At 1000M the serial build is 15–31× its 100M time**, while the presort stays at 10×: one thread moves a column of 1G rows, far beyond the caches ([the section below](#history-the-1000m-slowdown-and-its-fix-2026-10-19)). The blocked partition that fixed this needs more than one thread. d2957ff2 halved the build at 1000M (epyc CART 86.3 → 26.8 s, dell 77.9 → 30.6 s), and epyc leads at every size (1.3× dell at 1000M).
- **Parallelism pays off only with the rows.** At 1M rows, 48 threads are no faster than one (0.7–1.1×). The speed-up grows to 6× at 10M and 12–13× at 100M on both, and 23–25× on epyc and 13× on dell at 1000M (dell4's 8 memory channels; dell1, with 16, reached 18–19×).
- **`--baseline`**, the reference implementation, takes 23–27× `--optimized`'s time at 1M on epyc, 37–38× at 100M and 24–25× at 1000M; on dell 13–20×. `--baseline` itself is the same on epyc and dell within 5%, with about half the RAM of `--optimized`.

## GPU only

`--gpu-only`: every node is grown on the GPU, with no hand-offs to the CPU and no host arena for them, on the same CPUs as the hybrid runs. Means of the runs, CART (C4.5 the same within a few ms):

| | 1M | 10M | 100M | 1000M |
|---|--:|--:|--:|--:|
| hopper, hybrid: GPU setup / build | 43 / 4 ms | 55 / 6 ms | 77 / 17 ms | 276 / 343 ms |
| hopper, GPU only: GPU setup / build | 45 / 4 ms | 56 / 6 ms | 77 / 17 ms | 286 / 343 ms |
| ampere, hybrid: GPU setup / build | 39 / 4 ms | 48 / 6 ms | 89 / 23 ms | 553 / 453 ms |
| ampere, GPU only: GPU setup / build | 40 / 4 ms | 46 / 5 ms | 88 / 23 ms | 563 / 453 ms |

- **GPU only and hybrid are now alike here:** setups within 1–10 ms and the same builds. Hybrid's setup no longer makes its own 256 MB of page-locked hand-off buffers (they share the upload block since 1f68e858; in November it was 100–145 ms slower), and this tree's 17 nodes are all far above the hand-off size, so the hybrid run hands nothing to the CPU.
- **Still the fastest on the big sets:** 2.4–2.7× (H100) and 1.5–1.7× (A100) faster than epyc's 48 threads at 1000M, and 61–62× (H100) faster than one epyc thread.
- **A quarter of the host RAM:** 9.70 GiB at 1000M against 9.65 GiB for hybrid and 40.6 GiB for `--parallel`. The VRAM is 0.5 GiB less than hybrid's (no 512 MB hand-off ring).
- **Reading the data is the cost:** a whole 1000M process (`wall_seconds`) takes 1.5–4.5 s on hopper and 1.8–3.5 s on ampere from `/dev/shm` (11–14 s from NFS in November). The training time above excludes it.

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

- **Not timed:** reading the data (the binary `.f32` columns; `--baseline` read the CSV), the per-run warm-up, and the data check before each job (SHA-256 of every prepared file and every CSV row against the binary files). The December runs read their input from `/dev/shm`; the November ones (`--optimized` at 1M–100M, `--baseline`) again over NFS (`--drop-cache`). A whole `chess_1b` process (`wall_seconds`) took 1.5–4.5 s on hopper and 1.8–3.5 s on ampere, 2.3–3.6 s with `--parallel` on epyc and 5.1–6.8 s on dell, 58–80 s with `--optimized` and 980–1,160 s with `--baseline` (whose runs of 2026-11-11/12 parsed the CSV).
- **Hopper's and ampere's 1M and 10M runs** are dominated by fixed costs (the timed GPU setup, 39–56 ms on both); their order there says little about the GPUs.
- **dell against dell512** (dell2, half the memory channels: 1.10–1.36× dell's time at 1000M with 58% of its bandwidth) and **one socket against both** were measured on ec77727 (2026-10-29/30); those runs are in git before 6bf6705a.
- **The originals** (C4.5 files from mordor3's `~/chess`) were deleted after the conversion; `datasets/chess/chess_*.csv` on mordor3 are the only copies.
