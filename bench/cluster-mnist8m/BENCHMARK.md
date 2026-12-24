# MNIST8M (784 features, 10 classes): training set and test set

./tree only, trained on the training rows and scored on the test rows
([bench/tools/cluster/README.md](../tools/cluster/README.md#test-set-benchmarks)).

- **Training rows:** infinite MNIST's 8,100,000 distorted digits (LIBSVM `mnist8m`), 784 pixel features (0–255).
- **Test rows:** the original MNIST test set, 10,000 rows (LIBSVM `mnist.t`).
- **Protocols:** depth ≤ 10, CART (gini) and C4.5 (gain ratio), both without pruning.
- **Runs:** CUDA `--hybrid` and `--gpu-only` on hopper (H100) and ampere (A100 80 GB), with every CPU of the node; on epyc (2× EPYC 9255) and dell (2× Xeon Gold 6542Y): `--parallel` on both sockets (48 threads), `--optimized` and `--baseline` (one thread). Each run is a fresh process; the cases run in a shuffled, interleaved order. 30 runs a case, 10 for the one-thread runs that take minutes to hours. Since 2026-12-16 each run reads its dataset from RAM (`/dev/shm`) and its CPUs are kept busy for 2 s right before it, untimed ([bench/tools/README.md](../tools/README.md#how-time-is-measured)).
- **The papers' epyc and hopper numbers** come from [cluster-final-2026-12](../cluster-final-2026-12/BENCHMARK.md) where it has the case (hopper's GPU runs measured together with cuML and XGBoost; epyc's one- and 48-thread times from [cluster-cpu-scaling](../cluster-cpu-scaling/BENCHMARK.md)), else from here.
- **Builds:** ./tree 38f78b59 for every case but `--baseline` (2026-12-22 to 24: CUDA on hopper, job 641, and ampere, job 635; `--parallel` and `--optimized` on epyc2, job 1094 (measured in [cluster-cpu-vs-others](../cluster-cpu-vs-others/BENCHMARK.md), copied here, `FROM.txt`), and dell4, job 716; [which job ran what](../tools/cluster/README.md#the-rerun-on-38f78b59-2026-12-22-to-24)). `--baseline` is from 2026-11-10/11 (f1fe270e on epyc, ce907ddf on dell): its code has not changed since 2026-11-02, so it stands. The results the December runs replace are in git at 11028a41. GPU runs time ./tree's GPU setup (kernel loading, memory pool, page-locked staging buffers, copy threads, and for `--hybrid` its hand-off buffers); only the bare CUDA context is untimed, as for every GPU tool.
- **Measured:** ./tree's training time (presort, build; not reading the CSV), peak RAM while training, peak VRAM; the tree's test and training accuracy, nodes, depth and SHA-256.
- **Chart:** `chart.png`, `bench/tools/testset_chart.py` (log scale).

## Results

Every run of a case grew the same tree (the same `tree_sha256`), the same as in the runs before. The table gives the mean of ./tree's training time (`bench/tools/testset_chart.py --table`); "runs" is the number of runs of the case, also on the chart.

![chart](chart.png)

- **Speed:** GPU only on the H100 takes 1.62 s (CART) and 1.95 s (C4.5), 1.4–1.8× faster than epyc's `--parallel` (2.86 and 2.77 s); hybrid 1.51 and 1.81 s. The A100 takes 2.32 s (CART, 1.2× faster than epyc) and 2.76–2.77 s (C4.5, as fast as epyc). dell's `--parallel` on a 512 GB node takes 6.49 and 6.27 s, 2.3× epyc. 784 features keep the CPU close to the GPUs. On hopper each mode ran on its own, one after the other, and hopper's upload has a fast and a slow mode, so the gap between hybrid and GPU only here is mostly the upload (0.56–0.58 against 0.66–0.69 s); measured interleaved, the two take the same time at depth 10 within 5% ([cluster-final-2026-12](../cluster-final-2026-12/BENCHMARK.md), the papers' source).
- **Optimized and baseline:** `--optimized` takes 112 s (CART) and 108 s (C4.5) on epyc, 39× `--parallel`, and 202 s and 199 s on dell. `--baseline` takes 1,896–2,166 s: 17–18× `--optimized` on epyc, 11× on dell.
- **Accuracy:** CART 84.5% on the test set, C4.5 74.7%. Test accuracy is above training accuracy: the training digits are distorted copies, harder than the original test digits.
- **Memory:** VRAM 48.5–48.8 GB. GPU only and hybrid need 24 GB of RAM, `--parallel` 74 GB, `--optimized` 71 GB, `--baseline` 24 GB.

| Protocol | test acc | train acc | nodes | depth |
|---|---|---|---|---|
| CART, no pruning | 84.51% | 80.77% | 2,047 | 10 |
| C4.5, no pruning | 74.65% | 70.96% | 1,453 | 10 |

| Run | runs | CART | C4.5 | RAM GB (peak) | VRAM GB (peak) |
|---|---|---|---|---|---|
| epyc, --baseline, one thread | 10 | 1,896 s | 1,980 s | 23.8 | – |
| dell, --baseline, one thread | 10 | 2,130 s | 2,166 s | 23.8 | – |
| epyc, --optimized, one thread | 10 | 112 s | 108 s | 71.1 | – |
| dell, --optimized, one thread | 10 | 202 s | 199 s | 71.1 | – |
| epyc, parallel, both sockets | 30 | 2.86 s | 2.77 s | 74.0 | – |
| dell, parallel, both sockets | 30 | 6.49 s | 6.27 s | 74.0 | – |
| hopper, CUDA hybrid | 30 | 1.51 s | 1.81 s | 24.0 | 48.7 |
| ampere, CUDA hybrid | 30 | 2.32 s | 2.76 s | 24.1 | 48.8 |
| hopper, CUDA, GPU only | 30 | 1.62 s | 1.95 s | 24.1 | 48.5 |
| ampere, CUDA, GPU only | 30 | 2.32 s | 2.77 s | 24.1 | 48.5 |
