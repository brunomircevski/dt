# Profiling: where CART and C4.5 spend their growing time

**Status:** every run on 2026-12-22 to 24 at ./tree 38f78b59 (the code of the papers), 30 runs a case, the data staged in RAM (`/dev/shm`) and a 2 s CPU warm-up before every run ([bench/tools/README.md](../tools/README.md)): epyc jobs 1094 (profiled, epyc2) and 1087 (plain, epyc1), dell 1092 (dell3; the plain HIGGS and ECBDL runs 1089 on dell2), hopper 709 and 1074 ([which job ran what](../tools/cluster/README.md#the-rerun-on-38f78b59-2026-12-22-to-24)); the hash is in `machine.json` and on the chart. The CUDA runs time ./tree's GPU setup (memory pool, staging buffers): only the bare CUDA context is untimed ([bench/tools/README.md](../tools/README.md#how-time-is-measured)). The runs of 2026-12-16/17 (76aaaabc) are in git at 11028a41, the 10-run results of 2026-11-19/23 (CPU 81bf6e6c, CUDA 7f98876f) at bc69f7ed.
- **Machines:**
  - CUDA: hopper: H100 PCIe (GPU 2) and every CPU of the node (32 threads, the GPU's socket first, memory first-touch), as in the test-set benchmarks.
  - Parallel CPU: an epyc and a dell node (512 GB), 48 threads each (2× EPYC 9255, 2× Xeon Gold 6542Y).
- **Repetition:** every case ran 30 times profiled (`./tree --profile FILE`) and 30 times without (`plain/`), in jobs of their own (on epyc on the other node of the pair). The chart and table use the average of the profiled runs (the time and every step); `without --profile s` is the average of the plain runs. The chart's footnote gives the runs.
- **Chess only:** `chart-chess.png` is the same chart with the chess sets alone.
- **Earlier runs:** the versions of 2026-10-22 and the previous one (CART with α = 1e-5, C4.5 with CF 0.25 pruning, C4.5 unpruned, no depth limit) are in git; the second at 08c4235.

![chart](chart.png)

Columns: `--parallel` on epyc, `--parallel` on dell, CUDA `--hybrid`, CUDA `--gpu-only`. Rows: CART, C4.5.
- **Bars:** each bar is the average of the case's training runs. 100% is `train_seconds`, the total shown above the bar; reading the data is not included. The bar is split into five steps, and hatched segments ran on the GPU.
- **Under each bar:** the dataset, rows × features, the training accuracy, the node count and the depth. A fact that is the same for every bar of a panel would be shown once in the panel's subtitle; none is here, because chess stops at depth 4 and the other sets reach depth 10.
- **Divider:** the dashed line separates the six chess sets from HIGGS and ECBDL.

## What runs

```bash
bench/tools/cluster/rerun.py --submit         # with all the others: cluster-profiling/<run> (--profile) and cluster-profiling/plain/<run>, on epyc, dell and hopper
d=bench/cluster-profiling
bench/tools/.venv/bin/python bench/tools/profile_share_chart.py $d --out $d/chart.png
bench/tools/.venv/bin/python bench/tools/profile_share_chart.py $d --chess --out $d/chart-chess.png
```

**Datasets:**
- `chess_10m`, `chess_50m`, `chess_100m`, `chess_500m`, `chess_1b`, `chess_2b`: the 3×3 checkerboard, 2 features, 10M–2000M rows (all but `chess_1b` the first rows of `chess_2b`, read with `./tree --rows`).
- `higgs`: 10.5M rows × 28.
- `ecbdl_15m`: the 15M-row ECBDL'14 sample, 631 features.

**Memory:** chess 2000M fits everywhere. On hopper it uses about 53 GB of the H100's 80 GB and about 20 GB of RAM in both modes (the hybrid took 53 GB of RAM before 7f98876f). On epyc it uses about 87 GB of 512 GB.

**Protocols:**
- **CART** = `cart_depth10`: `--cart -d 10` (Gini).
- **C4.5** = `c45_depth10_unpruned`: `--c45 -d 10` (gain ratio). Pruning is off; only C4.5's tidy-up after growing runs, which collapses splits that do not reduce the training errors and moves cuts onto training values. The chart counts the tidy-up as other.
- Every mode grows the same trees.

## The five steps

| Step | What it measures | From which trace data |
|---|---|---|
| **Presort** | Sorting every feature column once, before growing. On the CPU this is a parallel sort of each column; on the GPU it is a gather, a radix sort and the distinct values. After it, every node reads its rows already in order. | GPU kernels `presort*`; CPU work `presort` |
| **Split search** | Finding the best threshold of every feature at every node: walking the sorted values, keeping the class counts on both sides of each cut, scoring it (Gini, or gain then gain ratio), and picking the winning feature. On the GPU: per-tile histograms, prefix sums and cut scans. | kernels `tile*`, `segment*`; CPU `sweep`, `build` |
| **Partition** | Applying the chosen split: marking the rows that go left, then moving every other column so that each child's rows are contiguous and still sorted. On the GPU this also gathers the columns of the small nodes handed to the CPU (hybrid). | kernels `markGoesLeft`, `partition`, `handOffGather`; CPU `mark`, `partition`, `partition_sweep`, `leaves` |
| **CPU↔GPU transfer** | Moving data between RAM and the GPU: the upload of the dataset, the hand-off columns, the per-level lists and cuts, and the host copies through page-locked buffers. | copy-lane spans; CPU `staging`, `page_lock` |
| **Other** | Everything else: GPU context and memory allocation, the host launching kernels or waiting while the GPU is idle, node bookkeeping, assembling the final tree, C4.5's tidy-up after growing, and untracked time. | the rest, including CPU `prune*` |

**How each millisecond is assigned** ([profile_share_chart.py](../tools/profile_share_chart.py)):
1. Running GPU kernels come first. Time when kernels of two steps overlap is shared between them.
2. Then a host↔GPU copy with no kernel running counts as transfer.
3. Then the training thread's phase decides. While it drives the GPU (gpu setup, upload, grow setup, gpu levels), the time is transfer if threads are staging or page-locking, and other otherwise.
4. Elsewhere, the time is shared among the busy CPU threads by their kind of work, taken from the 5 ms samples. If every thread is idle, it goes to the phase's step.

In hybrid mode, CPU subtree growth that hides behind the GPU is therefore not counted; it shows only when the GPU waits for it.

## Results

| Mode | Algorithm | Dataset | runs | train s | without --profile s | train acc % | nodes | depth | Presort % | Split search % | Partition % | CPU↔GPU transfer % | Other % | GPU share % |
|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| Parallel CPU (--parallel), epyc | CART | chess 10M | 30 | 0.04 | 0.04 | 100.00 | 17 | 4 | 45.0 | 11.0 | 29.0 | 0.0 | 14.9 | 0.0 |
| Parallel CPU (--parallel), epyc | CART | chess 50M | 30 | 0.11 | 0.11 | 100.00 | 17 | 4 | 40.9 | 10.0 | 40.3 | 0.0 | 8.8 | 0.0 |
| Parallel CPU (--parallel), epyc | CART | chess 100M | 30 | 0.17 | 0.16 | 100.00 | 17 | 4 | 41.6 | 13.7 | 37.6 | 0.0 | 7.1 | 0.0 |
| Parallel CPU (--parallel), epyc | CART | chess 500M | 30 | 0.75 | 0.75 | 100.00 | 17 | 4 | 33.0 | 12.0 | 50.9 | 0.0 | 4.1 | 0.0 |
| Parallel CPU (--parallel), epyc | CART | chess 1000M | 30 | 1.51 | 1.49 | 100.00 | 17 | 4 | 32.6 | 12.0 | 51.4 | 0.0 | 3.9 | 0.0 |
| Parallel CPU (--parallel), epyc | CART | chess 2000M | 30 | 3.21 | 3.21 | 100.00 | 17 | 4 | 31.6 | 11.7 | 53.1 | 0.0 | 3.5 | 0.0 |
| Parallel CPU (--parallel), epyc | CART | HIGGS | 30 | 0.31 | 0.30 | 70.63 | 2,029 | 10 | 25.6 | 25.9 | 46.1 | 0.0 | 2.3 | 0.0 |
| Parallel CPU (--parallel), epyc | CART | ECBDL'14 15M | 30 | 3.95 | 3.90 | 97.92 | 1,863 | 10 | 18.6 | 13.7 | 67.4 | 0.0 | 0.3 | 0.0 |
| Parallel CPU (--parallel), epyc | C4.5 | chess 10M | 30 | 0.06 | 0.05 | 100.00 | 17 | 4 | 47.5 | 13.6 | 25.5 | 0.0 | 13.4 | 0.0 |
| Parallel CPU (--parallel), epyc | C4.5 | chess 50M | 30 | 0.13 | 0.12 | 100.00 | 17 | 4 | 40.5 | 10.5 | 38.2 | 0.0 | 10.8 | 0.0 |
| Parallel CPU (--parallel), epyc | C4.5 | chess 100M | 30 | 0.19 | 0.19 | 100.00 | 17 | 4 | 39.4 | 12.8 | 35.0 | 0.0 | 12.8 | 0.0 |
| Parallel CPU (--parallel), epyc | C4.5 | chess 500M | 30 | 0.87 | 0.87 | 100.00 | 17 | 4 | 29.0 | 11.2 | 45.5 | 0.0 | 14.3 | 0.0 |
| Parallel CPU (--parallel), epyc | C4.5 | chess 1000M | 30 | 1.78 | 1.77 | 100.00 | 17 | 4 | 28.0 | 12.5 | 44.2 | 0.0 | 15.3 | 0.0 |
| Parallel CPU (--parallel), epyc | C4.5 | chess 2000M | 30 | 3.62 | 3.68 | 100.00 | 17 | 4 | 28.2 | 12.6 | 46.8 | 0.0 | 12.3 | 0.0 |
| Parallel CPU (--parallel), epyc | C4.5 | HIGGS | 30 | 0.34 | 0.33 | 63.76 | 935 | 10 | 27.5 | 25.5 | 43.8 | 0.0 | 3.1 | 0.0 |
| Parallel CPU (--parallel), epyc | C4.5 | ECBDL'14 15M | 30 | 3.80 | 3.77 | 97.92 | 725 | 10 | 19.5 | 12.8 | 67.4 | 0.0 | 0.3 | 0.0 |
| Parallel CPU (--parallel), dell | CART | chess 10M | 30 | 0.07 | 0.07 | 100.00 | 17 | 4 | 58.2 | 12.0 | 18.2 | 0.0 | 11.6 | 0.0 |
| Parallel CPU (--parallel), dell | CART | chess 50M | 30 | 0.18 | 0.18 | 100.00 | 17 | 4 | 45.2 | 18.8 | 28.0 | 0.0 | 8.0 | 0.0 |
| Parallel CPU (--parallel), dell | CART | chess 100M | 30 | 0.32 | 0.32 | 100.00 | 17 | 4 | 41.2 | 20.9 | 30.8 | 0.0 | 7.0 | 0.0 |
| Parallel CPU (--parallel), dell | CART | chess 500M | 30 | 1.70 | 1.70 | 100.00 | 17 | 4 | 37.7 | 18.8 | 37.8 | 0.0 | 5.7 | 0.0 |
| Parallel CPU (--parallel), dell | CART | chess 1000M | 30 | 3.77 | 3.77 | 100.00 | 17 | 4 | 35.0 | 17.8 | 42.3 | 0.0 | 4.9 | 0.0 |
| Parallel CPU (--parallel), dell | CART | chess 2000M | 30 | 7.61 | 7.60 | 100.00 | 17 | 4 | 34.7 | 16.3 | 44.3 | 0.0 | 4.7 | 0.0 |
| Parallel CPU (--parallel), dell | CART | HIGGS | 30 | 0.54 | 0.54 | 70.63 | 2,029 | 10 | 27.8 | 21.4 | 48.5 | 0.0 | 2.3 | 0.0 |
| Parallel CPU (--parallel), dell | CART | ECBDL'14 15M | 30 | 9.39 | 9.35 | 97.92 | 1,863 | 10 | 20.9 | 11.2 | 67.7 | 0.0 | 0.2 | 0.0 |
| Parallel CPU (--parallel), dell | C4.5 | chess 10M | 30 | 0.08 | 0.08 | 100.00 | 17 | 4 | 58.1 | 12.2 | 16.6 | 0.0 | 13.1 | 0.0 |
| Parallel CPU (--parallel), dell | C4.5 | chess 50M | 30 | 0.20 | 0.19 | 100.00 | 17 | 4 | 42.5 | 20.1 | 24.0 | 0.0 | 13.4 | 0.0 |
| Parallel CPU (--parallel), dell | C4.5 | chess 100M | 30 | 0.35 | 0.35 | 100.00 | 17 | 4 | 38.8 | 20.1 | 27.2 | 0.0 | 13.8 | 0.0 |
| Parallel CPU (--parallel), dell | C4.5 | chess 500M | 30 | 1.85 | 1.87 | 100.00 | 17 | 4 | 34.9 | 18.7 | 34.4 | 0.0 | 12.0 | 0.0 |
| Parallel CPU (--parallel), dell | C4.5 | chess 1000M | 30 | 4.03 | 4.09 | 100.00 | 17 | 4 | 33.1 | 17.2 | 39.0 | 0.0 | 10.8 | 0.0 |
| Parallel CPU (--parallel), dell | C4.5 | chess 2000M | 30 | 8.21 | 8.32 | 100.00 | 17 | 4 | 32.3 | 15.4 | 41.0 | 0.0 | 11.3 | 0.0 |
| Parallel CPU (--parallel), dell | C4.5 | HIGGS | 30 | 0.64 | 0.64 | 63.76 | 935 | 10 | 27.4 | 21.9 | 48.4 | 0.0 | 2.2 | 0.0 |
| Parallel CPU (--parallel), dell | C4.5 | ECBDL'14 15M | 30 | 9.03 | 9.08 | 97.92 | 725 | 10 | 21.8 | 11.0 | 67.0 | 0.0 | 0.2 | 0.0 |
| Hybrid (--hybrid) | CART | chess 10M | 30 | 0.07 | 0.06 | 100.00 | 17 | 4 | 1.8 | 5.6 | 1.3 | 7.8 | 83.5 | 8.7 |
| Hybrid (--hybrid) | CART | chess 50M | 30 | 0.08 | 0.07 | 100.00 | 17 | 4 | 6.4 | 5.4 | 4.8 | 13.3 | 70.1 | 16.6 |
| Hybrid (--hybrid) | CART | chess 100M | 30 | 0.09 | 0.09 | 100.00 | 17 | 4 | 11.2 | 6.2 | 8.6 | 19.4 | 54.6 | 26.0 |
| Hybrid (--hybrid) | CART | chess 500M | 30 | 0.29 | 0.28 | 100.00 | 17 | 4 | 17.8 | 6.2 | 37.6 | 26.6 | 11.8 | 61.6 |
| Hybrid (--hybrid) | CART | chess 1000M | 30 | 0.60 | 0.60 | 100.00 | 17 | 4 | 17.1 | 5.2 | 48.0 | 24.2 | 5.6 | 70.3 |
| Hybrid (--hybrid) | CART | chess 2000M | 30 | 1.26 | 1.26 | 100.00 | 17 | 4 | 16.3 | 4.7 | 52.9 | 23.0 | 3.1 | 73.9 |
| Hybrid (--hybrid) | CART | HIGGS | 30 | 0.13 | 0.12 | 70.63 | 2,029 | 10 | 13.8 | 7.9 | 26.5 | 8.3 | 43.6 | 48.1 |
| Hybrid (--hybrid) | CART | ECBDL'14 15M | 30 | 2.16 | 2.09 | 97.92 | 1,863 | 10 | 26.4 | 9.5 | 44.9 | 15.1 | 4.1 | 80.7 |
| Hybrid (--hybrid) | C4.5 | chess 10M | 30 | 0.07 | 0.06 | 100.00 | 17 | 4 | 2.0 | 6.3 | 1.7 | 9.7 | 80.3 | 10.0 |
| Hybrid (--hybrid) | C4.5 | chess 50M | 30 | 0.09 | 0.08 | 100.00 | 17 | 4 | 6.5 | 6.5 | 5.6 | 14.7 | 66.8 | 18.5 |
| Hybrid (--hybrid) | C4.5 | chess 100M | 30 | 0.10 | 0.09 | 100.00 | 17 | 4 | 11.2 | 5.0 | 9.8 | 21.7 | 52.3 | 26.0 |
| Hybrid (--hybrid) | C4.5 | chess 500M | 30 | 0.33 | 0.32 | 100.00 | 17 | 4 | 17.7 | 6.2 | 36.2 | 29.2 | 10.7 | 60.1 |
| Hybrid (--hybrid) | C4.5 | chess 1000M | 30 | 0.67 | 0.67 | 100.00 | 17 | 4 | 17.2 | 4.9 | 45.5 | 27.2 | 5.2 | 67.6 |
| Hybrid (--hybrid) | C4.5 | chess 2000M | 30 | 1.41 | 1.40 | 100.00 | 17 | 4 | 16.5 | 4.7 | 50.1 | 25.8 | 2.8 | 71.3 |
| Hybrid (--hybrid) | C4.5 | HIGGS | 30 | 0.16 | 0.16 | 63.76 | 935 | 10 | 13.0 | 16.4 | 27.3 | 7.7 | 35.7 | 56.4 |
| Hybrid (--hybrid) | C4.5 | ECBDL'14 15M | 30 | 2.53 | 2.46 | 97.92 | 725 | 10 | 26.4 | 7.9 | 51.3 | 10.8 | 3.7 | 85.5 |
| GPU only (--gpu-only) | CART | chess 10M | 30 | 0.06 | 0.06 | 100.00 | 17 | 4 | 2.2 | 5.1 | 1.5 | 8.8 | 82.4 | 8.8 |
| GPU only (--gpu-only) | CART | chess 50M | 30 | 0.08 | 0.08 | 100.00 | 17 | 4 | 6.4 | 6.5 | 4.9 | 13.2 | 69.1 | 17.8 |
| GPU only (--gpu-only) | CART | chess 100M | 30 | 0.09 | 0.09 | 100.00 | 17 | 4 | 10.9 | 7.3 | 8.3 | 19.6 | 53.9 | 26.5 |
| GPU only (--gpu-only) | CART | chess 500M | 30 | 0.29 | 0.28 | 100.00 | 17 | 4 | 17.9 | 6.0 | 37.8 | 26.4 | 11.9 | 61.7 |
| GPU only (--gpu-only) | CART | chess 1000M | 30 | 0.62 | 0.62 | 100.00 | 17 | 4 | 16.5 | 5.1 | 46.3 | 26.3 | 5.8 | 67.9 |
| GPU only (--gpu-only) | CART | chess 2000M | 30 | 1.29 | 1.27 | 100.00 | 17 | 4 | 16.0 | 4.6 | 51.9 | 24.4 | 3.1 | 72.5 |
| GPU only (--gpu-only) | CART | HIGGS | 30 | 0.13 | 0.13 | 70.63 | 2,029 | 10 | 13.7 | 8.0 | 26.2 | 8.6 | 43.5 | 47.8 |
| GPU only (--gpu-only) | CART | ECBDL'14 15M | 30 | 2.29 | 2.23 | 97.92 | 1,863 | 10 | 25.0 | 9.1 | 42.5 | 18.7 | 4.7 | 76.6 |
| GPU only (--gpu-only) | C4.5 | chess 10M | 30 | 0.06 | 0.07 | 100.00 | 17 | 4 | 2.1 | 6.8 | 1.8 | 9.9 | 79.5 | 10.6 |
| GPU only (--gpu-only) | C4.5 | chess 50M | 30 | 0.08 | 0.08 | 100.00 | 17 | 4 | 7.0 | 6.3 | 6.0 | 14.8 | 65.9 | 19.3 |
| GPU only (--gpu-only) | C4.5 | chess 100M | 30 | 0.10 | 0.10 | 100.00 | 17 | 4 | 11.5 | 5.8 | 10.1 | 22.3 | 50.3 | 27.4 |
| GPU only (--gpu-only) | C4.5 | chess 500M | 30 | 0.32 | 0.32 | 100.00 | 17 | 4 | 17.9 | 6.0 | 36.5 | 29.0 | 10.7 | 60.4 |
| GPU only (--gpu-only) | C4.5 | chess 1000M | 30 | 0.70 | 0.70 | 100.00 | 17 | 4 | 16.5 | 4.8 | 43.7 | 29.7 | 5.3 | 65.0 |
| GPU only (--gpu-only) | C4.5 | chess 2000M | 30 | 1.42 | 1.40 | 100.00 | 17 | 4 | 16.3 | 4.7 | 49.5 | 26.5 | 2.9 | 70.6 |
| GPU only (--gpu-only) | C4.5 | HIGGS | 30 | 0.17 | 0.16 | 63.76 | 935 | 10 | 12.8 | 15.7 | 27.0 | 7.5 | 37.0 | 55.5 |
| GPU only (--gpu-only) | C4.5 | ECBDL'14 15M | 30 | 2.61 | 2.56 | 97.92 | 725 | 10 | 25.4 | 7.8 | 49.6 | 13.1 | 4.2 | 82.7 |

`runs` is the number of profiled runs; each row shows their average. `without --profile s` is the average of the plain runs (`plain/`). GPU share is the share of segments that ran on the GPU.

**Run-to-run noise and profiling overhead.**
- **The CPU runs above 0.5 s:** profiled and plain averages agree within ±1.5%; C4.5 on chess 500M–2000M has two speeds from run to run, in profiled and plain runs alike ([below](#c45-on-big-chess-two-speeds)).
- **hopper, runs above 0.5 s:** within 3.4% (ECBDL, where the profiled runs are the slower ones).
- **Small runs (≤ 0.5 s):** they differ by up to 0.011 s.

## Findings

- **CPU growing is partition-bound on the big sets, presort-bound on the smaller chess sets.** On epyc, partition is 29–67% of CART and 26–67% of C4.5 (the most on ECBDL).
  - Split search takes 10–26% on epyc, the most on HIGGS (26%); 11–22% on dell.
  - Presort is 28–48% on epyc's chess sets, 26–28% on HIGGS; on dell's chess sets up to 100M it is the largest step (39–58%), at 500M level with partition, at 1000M–2000M partition (39–44%).
  - Other stays under 16%, under 4% outside chess; the most is chess 10M (12–15%) and C4.5 on chess (11–15%), with its two-speed build.
- **The GPU's work is mostly partition and transfer, once the set is big.** On hopper, chess 500M–2000M and the non-chess sets spend 26–53% on partition and 8–30% on transfer. The GPU's share of the time grows with size: 9–11% at chess 10M, 60–62% at 500M, 71–74% at 2000M, and 77–86% on ECBDL.
- **Small runs are fixed cost.** CUDA chess 10M–100M take 0.06–0.10 s in both modes: 50–84% of that is other (the timed GPU setup: memory pool and staging buffers; launches) and 8–22% transfer.
- **Time scales linearly with chess size.**
  - CART on epyc: 0.75 s at 500M, 1.51 s at 1000M, 3.21 s at 2000M (76aaaabc: 0.77, 1.53, 3.27 s; 81bf6e6c: 0.86, 1.65, 3.44 s; f53347a9: 0.80, 1.54, 3.25 s; ec77727: 2.20, 4.44, 9.10 s).
  - CART on hopper, GPU only: 0.29, 0.62 and 1.29 s; hybrid 0.29, 0.60 and 1.26 s (76aaaabc: GPU only 0.29, 0.65 and 1.33 s, hybrid 0.29, 0.62 and 1.31 s; 7f98876f: GPU only 0.40, 0.72 and 1.55 s, hybrid 0.51, 0.86 and 1.61 s).
  - So the H100 is 2.5× faster than epyc for CART on chess 2000M (GPU only and hybrid) and 2.6× for C4.5.
  - On HIGGS both CUDA modes are 2.0–2.3× faster than epyc; on ECBDL GPU only 1.5–1.7×, hybrid 1.5–1.8×.
- **dell takes 2.1–2.5× epyc's time** at 48 threads from chess 500M on and on ECBDL (chess 2000M CART 7.61 s against 3.21 s, C4.5 8.21 s against 3.62 s; ECBDL 9.39 s against 3.95 s), 1.8–1.9× on HIGGS and 1.5–1.9× on chess 10M–100M. dell1, with twice the memory channels, took 1.6–2.5× (2026-11-15).
- **`--hybrid` and `--gpu-only` take the same time on these trees** (hybrid up to 6% faster from chess 500M on, HIGGS and ECBDL). Since 1f68e858 the hybrid's hand-off buffers share GPU only's upload block, so the setups are the same; before, the hybrid's setup cost about 0.1 s more and GPU only was 1.6–1.8× faster on chess 10M–100M.
- **C4.5 costs 5–14% more than CART on the GPU** on chess from 50M rows on, 14–17% on ECBDL and 24–25% on HIGGS. On epyc, C4.5 is 13–18% slower on chess 50M–2000M, 10% on HIGGS and 4% faster on ECBDL.
- **The trees differ by algorithm.**
  - On chess, both reach 100% at depth 4 (17 nodes), well before depth 10.
  - On the other sets, C4.5's trees are half the size or smaller: HIGGS 935 nodes against 2,029, ECBDL 725 against 1,863. Its training accuracy is lower on HIGGS (63.8% against 70.6%) and equal on ECBDL (97.92%).

## C4.5 on big chess: two speeds

C4.5 on chess 500M–2000M takes one of two times from run to run on both CPU nodes, while CART on the same data spreads at most 11% (2000M: 3–6%). On epyc chess 1000M the build takes 1.06–1.18 s or 1.34–1.50 s, on chess 2000M 2.29–2.50 s or 2.89–3.08 s, on dell chess 2000M 5.04–5.20 s or 5.63–6.16 s; the spread of a case is 14–29% (min to max), in the plain runs too (2026-12-16/17: 11–29%; 2026-11-19/20: 15–39%). Every run grows the same tree with the same sweep and partition work; in the 2026-11-15 runs the extra time was in "other" and idle (the slow chess 2000M run: 31.6 against 7.7 thread-seconds of other, 15.6 against 7.9 idle), and on dell it came with more system time (121 against 83 s). It is not a measurement error and not the profiler (the plain runs have it too). The runs of ec77727 spread 5–8% on this case, so the two speeds came with the newer code; even the slow runs are 2.5–3× faster than then. Not fixed yet: [docs/PERFORMANCE.md](../../docs/PERFORMANCE.md).
