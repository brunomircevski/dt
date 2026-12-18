# Profiling: where CART and C4.5 spend their growing time

**Status:** every run on 2026-12-16/17 at ./tree 76aaaabc (the code of the papers), 30 runs a case, the data staged in RAM (`/dev/shm`) and a 2 s CPU warm-up before every run ([bench/tools/README.md](../tools/README.md)): epyc2 job 347, dell2 job 350, hopper job 343, by `bench/tools/cluster/final.sh`; the hash is in `machine.json` and on the chart. The CUDA runs time ./tree's GPU setup (memory pool, staging buffers): only the bare CUDA context is untimed ([bench/tools/README.md](../tools/README.md#how-time-is-measured)). The 10-run results of 2026-11-19/23 (CPU 81bf6e6c, CUDA 7f98876f) are in git at bc69f7ed.
- **Machines:**
  - CUDA: hopper: H100 PCIe (GPU 2) and every CPU of the node (32 threads, the GPU's socket first, memory first-touch), as in the test-set benchmarks.
  - Parallel CPU: epyc2 and dell2 (a 512 GB node), 48 threads each (2× EPYC 9255, 2× Xeon Gold 6542Y).
- **Repetition:** every case ran 30 times profiled (`./tree --profile FILE`) and 30 times without (`plain/`), in the same job, one after the other. The chart and table use the average of the profiled runs (the time and every step); `without --profile s` is the average of the plain runs. The chart's footnote gives the runs.
- **Chess only:** `chart-chess.png` is the same chart with the chess sets alone.
- **Earlier runs:** the versions of 2026-10-22 and the previous one (CART with α = 1e-5, C4.5 with CF 0.25 pruning, C4.5 unpruned, no depth limit) are in git; the second at 08c4235.

![chart](chart.png)

Columns: `--parallel` on epyc, `--parallel` on dell, CUDA `--hybrid`, CUDA `--gpu-only`. Rows: CART, C4.5.
- **Bars:** each bar is the average of the case's training runs. 100% is `train_seconds`, the total shown above the bar; reading the data is not included. The bar is split into five steps, and hatched segments ran on the GPU.
- **Under each bar:** the dataset, rows × features, the training accuracy, the node count and the depth. A fact that is the same for every bar of a panel would be shown once in the panel's subtitle; none is here, because chess stops at depth 4 and the other sets reach depth 10.
- **Divider:** the dashed line separates the six chess sets from HIGGS and ECBDL.

## What runs

```bash
bench/tools/cluster/final.sh -k profiling     # cluster-profiling/<run> (--profile) and cluster-profiling/plain/<run>, on epyc, dell and hopper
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
| Parallel CPU (--parallel), epyc | CART | chess 10M | 30 | 0.04 | 0.04 | 100.00 | 17 | 4 | 40.3 | 8.8 | 31.7 | 0.0 | 19.2 | 0.0 |
| Parallel CPU (--parallel), epyc | CART | chess 50M | 30 | 0.11 | 0.11 | 100.00 | 17 | 4 | 42.4 | 10.2 | 39.8 | 0.0 | 7.6 | 0.0 |
| Parallel CPU (--parallel), epyc | CART | chess 100M | 30 | 0.17 | 0.17 | 100.00 | 17 | 4 | 41.1 | 14.2 | 38.0 | 0.0 | 6.8 | 0.0 |
| Parallel CPU (--parallel), epyc | CART | chess 500M | 30 | 0.77 | 0.78 | 100.00 | 17 | 4 | 34.3 | 11.7 | 50.0 | 0.0 | 4.0 | 0.0 |
| Parallel CPU (--parallel), epyc | CART | chess 1000M | 30 | 1.53 | 1.54 | 100.00 | 17 | 4 | 34.1 | 11.4 | 50.7 | 0.0 | 3.8 | 0.0 |
| Parallel CPU (--parallel), epyc | CART | chess 2000M | 30 | 3.27 | 3.27 | 100.00 | 17 | 4 | 33.0 | 11.7 | 51.8 | 0.0 | 3.5 | 0.0 |
| Parallel CPU (--parallel), epyc | CART | HIGGS | 30 | 0.31 | 0.30 | 70.63 | 2,029 | 10 | 26.2 | 25.1 | 46.2 | 0.0 | 2.5 | 0.0 |
| Parallel CPU (--parallel), epyc | CART | ECBDL'14 15M | 30 | 4.07 | 4.02 | 97.92 | 1,863 | 10 | 20.8 | 13.4 | 65.5 | 0.0 | 0.2 | 0.0 |
| Parallel CPU (--parallel), epyc | C4.5 | chess 10M | 30 | 0.04 | 0.04 | 100.00 | 17 | 4 | 42.1 | 14.9 | 28.0 | 0.0 | 15.0 | 0.0 |
| Parallel CPU (--parallel), epyc | C4.5 | chess 50M | 30 | 0.12 | 0.12 | 100.00 | 17 | 4 | 41.8 | 12.1 | 36.1 | 0.0 | 10.1 | 0.0 |
| Parallel CPU (--parallel), epyc | C4.5 | chess 100M | 30 | 0.18 | 0.20 | 100.00 | 17 | 4 | 43.7 | 12.6 | 30.2 | 0.0 | 13.5 | 0.0 |
| Parallel CPU (--parallel), epyc | C4.5 | chess 500M | 30 | 0.94 | 0.95 | 100.00 | 17 | 4 | 31.7 | 10.4 | 41.6 | 0.0 | 16.3 | 0.0 |
| Parallel CPU (--parallel), epyc | C4.5 | chess 1000M | 30 | 1.85 | 1.83 | 100.00 | 17 | 4 | 32.1 | 11.9 | 42.3 | 0.0 | 13.7 | 0.0 |
| Parallel CPU (--parallel), epyc | C4.5 | chess 2000M | 30 | 3.89 | 3.95 | 100.00 | 17 | 4 | 31.2 | 12.1 | 43.6 | 0.0 | 13.1 | 0.0 |
| Parallel CPU (--parallel), epyc | C4.5 | HIGGS | 30 | 0.34 | 0.34 | 63.76 | 935 | 10 | 28.4 | 26.1 | 42.6 | 0.0 | 2.9 | 0.0 |
| Parallel CPU (--parallel), epyc | C4.5 | ECBDL'14 15M | 30 | 4.30 | 4.26 | 97.92 | 725 | 10 | 28.3 | 10.9 | 60.4 | 0.0 | 0.3 | 0.0 |
| Parallel CPU (--parallel), dell | CART | chess 10M | 30 | 0.07 | 0.07 | 100.00 | 17 | 4 | 56.4 | 14.4 | 17.7 | 0.0 | 11.5 | 0.0 |
| Parallel CPU (--parallel), dell | CART | chess 50M | 30 | 0.18 | 0.18 | 100.00 | 17 | 4 | 45.1 | 18.7 | 28.3 | 0.0 | 7.9 | 0.0 |
| Parallel CPU (--parallel), dell | CART | chess 100M | 30 | 0.32 | 0.32 | 100.00 | 17 | 4 | 41.4 | 19.8 | 31.1 | 0.0 | 7.7 | 0.0 |
| Parallel CPU (--parallel), dell | CART | chess 500M | 30 | 1.71 | 1.70 | 100.00 | 17 | 4 | 38.1 | 18.6 | 37.6 | 0.0 | 5.8 | 0.0 |
| Parallel CPU (--parallel), dell | CART | chess 1000M | 30 | 3.81 | 3.82 | 100.00 | 17 | 4 | 35.0 | 18.2 | 41.9 | 0.0 | 5.0 | 0.0 |
| Parallel CPU (--parallel), dell | CART | chess 2000M | 30 | 7.64 | 7.65 | 100.00 | 17 | 4 | 35.2 | 16.0 | 44.2 | 0.0 | 4.6 | 0.0 |
| Parallel CPU (--parallel), dell | CART | HIGGS | 30 | 0.54 | 0.54 | 70.63 | 2,029 | 10 | 27.7 | 21.6 | 48.6 | 0.0 | 2.0 | 0.0 |
| Parallel CPU (--parallel), dell | CART | ECBDL'14 15M | 30 | 9.60 | 9.57 | 97.92 | 1,863 | 10 | 21.5 | 11.0 | 67.3 | 0.0 | 0.2 | 0.0 |
| Parallel CPU (--parallel), dell | C4.5 | chess 10M | 30 | 0.08 | 0.08 | 100.00 | 17 | 4 | 56.4 | 14.0 | 15.7 | 0.0 | 14.0 | 0.0 |
| Parallel CPU (--parallel), dell | C4.5 | chess 50M | 30 | 0.21 | 0.21 | 100.00 | 17 | 4 | 44.4 | 18.1 | 22.8 | 0.0 | 14.7 | 0.0 |
| Parallel CPU (--parallel), dell | C4.5 | chess 100M | 30 | 0.37 | 0.37 | 100.00 | 17 | 4 | 42.2 | 19.2 | 26.0 | 0.0 | 12.7 | 0.0 |
| Parallel CPU (--parallel), dell | C4.5 | chess 500M | 30 | 2.00 | 2.00 | 100.00 | 17 | 4 | 38.6 | 18.7 | 32.3 | 0.0 | 10.4 | 0.0 |
| Parallel CPU (--parallel), dell | C4.5 | chess 1000M | 30 | 4.35 | 4.32 | 100.00 | 17 | 4 | 36.3 | 16.6 | 36.1 | 0.0 | 10.9 | 0.0 |
| Parallel CPU (--parallel), dell | C4.5 | chess 2000M | 30 | 8.72 | 8.69 | 100.00 | 17 | 4 | 36.4 | 15.0 | 38.7 | 0.0 | 10.0 | 0.0 |
| Parallel CPU (--parallel), dell | C4.5 | HIGGS | 30 | 0.66 | 0.67 | 63.76 | 935 | 10 | 28.6 | 21.9 | 46.8 | 0.0 | 2.6 | 0.0 |
| Parallel CPU (--parallel), dell | C4.5 | ECBDL'14 15M | 30 | 11.29 | 11.30 | 97.92 | 725 | 10 | 33.2 | 11.8 | 54.8 | 0.0 | 0.2 | 0.0 |
| Hybrid (--hybrid) | CART | chess 10M | 30 | 0.06 | 0.06 | 100.00 | 17 | 4 | 1.9 | 1.8 | 1.8 | 8.0 | 86.5 | 5.5 |
| Hybrid (--hybrid) | CART | chess 50M | 30 | 0.07 | 0.07 | 100.00 | 17 | 4 | 6.9 | 2.6 | 6.9 | 13.5 | 70.0 | 16.5 |
| Hybrid (--hybrid) | CART | chess 100M | 30 | 0.09 | 0.09 | 100.00 | 17 | 4 | 10.9 | 3.8 | 11.1 | 19.0 | 55.2 | 25.8 |
| Hybrid (--hybrid) | CART | chess 500M | 30 | 0.29 | 0.29 | 100.00 | 17 | 4 | 17.4 | 5.4 | 40.7 | 25.5 | 11.0 | 63.5 |
| Hybrid (--hybrid) | CART | chess 1000M | 30 | 0.62 | 0.62 | 100.00 | 17 | 4 | 16.5 | 5.0 | 49.8 | 23.5 | 5.3 | 71.3 |
| Hybrid (--hybrid) | CART | chess 2000M | 30 | 1.31 | 1.30 | 100.00 | 17 | 4 | 15.8 | 4.8 | 54.4 | 22.2 | 2.9 | 74.9 |
| Hybrid (--hybrid) | CART | HIGGS | 30 | 0.14 | 0.14 | 70.63 | 2,029 | 10 | 13.0 | 6.6 | 31.7 | 8.3 | 40.4 | 51.3 |
| Hybrid (--hybrid) | CART | ECBDL'14 15M | 30 | 2.50 | 2.47 | 97.92 | 1,863 | 10 | 22.8 | 8.3 | 52.8 | 12.6 | 3.5 | 83.9 |
| Hybrid (--hybrid) | C4.5 | chess 10M | 30 | 0.06 | 0.06 | 100.00 | 17 | 4 | 2.0 | 2.2 | 1.7 | 9.9 | 84.1 | 5.9 |
| Hybrid (--hybrid) | C4.5 | chess 50M | 30 | 0.08 | 0.08 | 100.00 | 17 | 4 | 7.1 | 3.2 | 6.3 | 15.5 | 67.9 | 16.6 |
| Hybrid (--hybrid) | C4.5 | chess 100M | 30 | 0.10 | 0.10 | 100.00 | 17 | 4 | 11.6 | 4.1 | 10.5 | 21.7 | 52.1 | 26.1 |
| Hybrid (--hybrid) | C4.5 | chess 500M | 30 | 0.32 | 0.32 | 100.00 | 17 | 4 | 18.0 | 5.4 | 37.3 | 29.1 | 10.1 | 60.7 |
| Hybrid (--hybrid) | C4.5 | chess 1000M | 30 | 0.68 | 0.67 | 100.00 | 17 | 4 | 17.1 | 4.6 | 45.8 | 27.3 | 5.1 | 67.5 |
| Hybrid (--hybrid) | C4.5 | chess 2000M | 30 | 1.41 | 1.40 | 100.00 | 17 | 4 | 16.5 | 4.6 | 50.5 | 25.8 | 2.7 | 71.5 |
| Hybrid (--hybrid) | C4.5 | HIGGS | 30 | 0.16 | 0.16 | 63.76 | 935 | 10 | 13.1 | 15.0 | 27.9 | 7.2 | 36.8 | 55.9 |
| Hybrid (--hybrid) | C4.5 | ECBDL'14 15M | 30 | 2.51 | 2.49 | 97.92 | 725 | 10 | 26.3 | 8.0 | 53.5 | 8.7 | 3.5 | 87.8 |
| GPU only (--gpu-only) | CART | chess 10M | 30 | 0.06 | 0.06 | 100.00 | 17 | 4 | 1.9 | 1.8 | 1.8 | 7.8 | 86.7 | 5.5 |
| GPU only (--gpu-only) | CART | chess 50M | 30 | 0.08 | 0.08 | 100.00 | 17 | 4 | 6.4 | 2.5 | 6.5 | 13.5 | 71.0 | 15.4 |
| GPU only (--gpu-only) | CART | chess 100M | 30 | 0.09 | 0.09 | 100.00 | 17 | 4 | 11.3 | 3.9 | 11.6 | 19.8 | 53.5 | 26.8 |
| GPU only (--gpu-only) | CART | chess 500M | 30 | 0.29 | 0.29 | 100.00 | 17 | 4 | 17.4 | 5.4 | 40.5 | 25.6 | 11.2 | 63.2 |
| GPU only (--gpu-only) | CART | chess 1000M | 30 | 0.65 | 0.64 | 100.00 | 17 | 4 | 15.8 | 4.8 | 47.8 | 26.3 | 5.4 | 68.4 |
| GPU only (--gpu-only) | CART | chess 2000M | 30 | 1.33 | 1.33 | 100.00 | 17 | 4 | 15.5 | 4.7 | 53.5 | 23.4 | 2.9 | 73.7 |
| GPU only (--gpu-only) | CART | HIGGS | 30 | 0.14 | 0.13 | 70.63 | 2,029 | 10 | 12.7 | 6.6 | 31.6 | 7.9 | 41.2 | 50.9 |
| GPU only (--gpu-only) | CART | ECBDL'14 15M | 30 | 2.63 | 2.59 | 97.92 | 1,863 | 10 | 21.7 | 8.1 | 50.2 | 16.1 | 4.1 | 79.9 |
| GPU only (--gpu-only) | C4.5 | chess 10M | 30 | 0.07 | 0.06 | 100.00 | 17 | 4 | 1.9 | 2.1 | 1.6 | 9.7 | 84.7 | 5.6 |
| GPU only (--gpu-only) | C4.5 | chess 50M | 30 | 0.08 | 0.08 | 100.00 | 17 | 4 | 7.1 | 3.2 | 6.3 | 15.6 | 67.8 | 16.6 |
| GPU only (--gpu-only) | C4.5 | chess 100M | 30 | 0.10 | 0.10 | 100.00 | 17 | 4 | 11.9 | 4.2 | 10.7 | 22.5 | 50.6 | 26.8 |
| GPU only (--gpu-only) | C4.5 | chess 500M | 30 | 0.32 | 0.32 | 100.00 | 17 | 4 | 17.9 | 5.3 | 37.1 | 29.4 | 10.3 | 60.4 |
| GPU only (--gpu-only) | C4.5 | chess 1000M | 30 | 0.71 | 0.69 | 100.00 | 17 | 4 | 16.4 | 4.5 | 44.0 | 30.0 | 5.1 | 64.9 |
| GPU only (--gpu-only) | C4.5 | chess 2000M | 30 | 1.44 | 1.44 | 100.00 | 17 | 4 | 16.1 | 4.5 | 49.4 | 27.2 | 2.7 | 70.0 |
| GPU only (--gpu-only) | C4.5 | HIGGS | 30 | 0.17 | 0.16 | 63.76 | 935 | 10 | 12.9 | 15.0 | 27.7 | 8.0 | 36.5 | 55.5 |
| GPU only (--gpu-only) | C4.5 | ECBDL'14 15M | 30 | 2.67 | 2.63 | 97.92 | 725 | 10 | 24.4 | 7.7 | 50.1 | 13.7 | 4.1 | 82.1 |

`runs` is the number of profiled runs; each row shows their average. `without --profile s` is the average of the plain runs (`plain/`). GPU share is the share of segments that ran on the GPU.

**Run-to-run noise and profiling overhead.**
- **The CPU runs above 0.5 s:** profiled and plain averages agree within ±2%; C4.5 on chess 500M–2000M has two speeds from run to run, in profiled and plain runs alike ([below](#c45-on-big-chess-two-speeds)).
- **hopper, runs above 0.5 s:** within 2.2%.
- **Small runs (≤ 0.5 s):** they differ by up to 0.025 s.

## Findings

- **CPU growing is partition-bound on the big sets, presort-bound on dell's smaller chess sets.** On epyc, partition is 32–66% of CART and 28–60% of C4.5 (the most on ECBDL).
  - Split search takes 9–26% on epyc, the most on HIGGS (25–26%); 11–22% on dell.
  - Presort is 31–44% on epyc's chess sets, 26–28% on HIGGS; on dell's chess sets up to 500M it is the largest step (38–56%), at 1000M–2000M partition (36–44%, C4.5 at 1000M level with presort).
  - Other stays under 20%, under 3% outside chess; the most is chess 10M (12–19%) and C4.5 on chess on epyc (10–16%), with its two-speed build.
- **The GPU's work is mostly partition and transfer, once the set is big.** On hopper, chess 500M–2000M and the non-chess sets spend 28–54% on partition and 7–30% on transfer. The GPU's share of the time grows with size: 5–6% at chess 10M, 60–64% at 500M, 70–75% at 2000M, and 80–88% on ECBDL.
- **Small runs are fixed cost.** CUDA chess 10M–100M take 0.06–0.10 s in both modes: 51–87% of that is other (the timed GPU setup: memory pool and staging buffers; launches) and 8–23% transfer.
- **Time scales linearly with chess size.**
  - CART on epyc: 0.77 s at 500M, 1.53 s at 1000M, 3.27 s at 2000M (81bf6e6c: 0.86, 1.65, 3.44 s; f53347a9: 0.80, 1.54, 3.25 s; ec77727: 2.20, 4.44, 9.10 s).
  - CART on hopper, GPU only: 0.29, 0.65 and 1.33 s; hybrid 0.29, 0.62 and 1.31 s (7f98876f: GPU only 0.40, 0.72 and 1.55 s, hybrid 0.51, 0.86 and 1.61 s).
  - So the H100 is 2.5× faster than epyc for CART on chess 2000M (GPU only and hybrid) and 2.7–2.8× for C4.5.
  - On HIGGS both CUDA modes are 2.0–2.2× faster than epyc; on ECBDL GPU only 1.5–1.6×, hybrid 1.6–1.7×.
- **dell2 takes 2.1–2.6× epyc's time** at 48 threads from chess 500M on and on ECBDL (chess 2000M CART 7.64 s against 3.27 s, C4.5 8.72 s against 3.89 s; ECBDL 9.60 s against 4.07 s), 1.7–1.9× on HIGGS and 1.6–2.1× on chess 10M–100M. dell1, with twice the memory channels, took 1.6–2.5× (2026-11-15).
- **`--hybrid` and `--gpu-only` now take the same time on these trees** (hybrid up to 6% faster: ECBDL 5–6%, chess 1000M 4–5%). Since 1f68e858 the hybrid's hand-off buffers share GPU only's upload block, so the setups are the same; before, the hybrid's setup cost about 0.1 s more and GPU only was 1.6–1.8× faster on chess 10M–100M.
- **C4.5 costs about the same as CART on the GPU** (within 8%; on HIGGS 14–21% more). On epyc, C4.5 is 19–22% slower on chess 500M–2000M, 6% on chess 100M, 10% on HIGGS and 6% on ECBDL.
- **The trees differ by algorithm.**
  - On chess, both reach 100% at depth 4 (17 nodes), well before depth 10.
  - On the other sets, C4.5's trees are half the size or smaller: HIGGS 935 nodes against 2,029, ECBDL 725 against 1,863. Its training accuracy is lower on HIGGS (63.8% against 70.6%) and equal on ECBDL (97.92%).

## C4.5 on big chess: two speeds

C4.5 on chess 500M–2000M takes one of two times from run to run on both CPU nodes, while CART on the same data spreads at most 10% (2000M: 4–6%). In the 2026-12-16/17 runs, on epyc chess 1000M the build takes 1.07–1.15 s or 1.37–1.45 s, on chess 2000M 2.29–2.47 s or 2.99–3.07 s, on dell2 chess 2000M 5.07–5.21 s or 5.73–5.97 s; the spread of a case is 11–29% (min to max), in the plain runs too (2026-11-19/20: 15–39%). Every run grows the same tree with the same sweep and partition work; in the 2026-11-15 runs the extra time was in "other" and idle (the slow chess 2000M run: 31.6 against 7.7 thread-seconds of other, 15.6 against 7.9 idle), and on dell it came with more system time (121 against 83 s). It is not a measurement error and not the profiler (the plain runs have it too). The runs of ec77727 spread 5–8% on this case, so the two speeds came with the newer code; even the slow runs are 2.5–3× faster than then. Not fixed yet: [docs/PERFORMANCE.md](../../docs/PERFORMANCE.md).
