# MNIST8M (784 features, 10 classes): training set and test set

./tree only, trained on the training rows and scored on the test rows
([bench/tools/cluster/README.md](../tools/cluster/README.md#test-set-benchmarks)).

- **Training rows:** infinite MNIST's 8,100,000 distorted digits (LIBSVM `mnist8m`), 784 pixel features (0–255).
- **Test rows:** the original MNIST test set, 10,000 rows (LIBSVM `mnist.t`).
- **Protocols:** depth ≤ 10, CART (gini) and C4.5 (gain ratio), both without pruning.
- **Runs:** CUDA `--hybrid` and `--gpu-only` on hopper (H100) and ampere (A100 80 GB), with every CPU of the node; on epyc (2× EPYC 9255) and dell (2× Xeon Gold 6542Y): `--parallel` on both sockets (48 threads), `--optimized` and `--baseline` (one thread). Each run is a fresh process; the cases run in a shuffled, interleaved order. 30 runs a case, 10 for the one-thread runs that take minutes to hours. Since 2026-12-16 each run reads its dataset from RAM (`/dev/shm`) and its CPUs are kept busy for 2 s right before it, untimed ([bench/tools/README.md](../tools/README.md#how-time-is-measured)).
- **The papers' epyc and hopper numbers** come from [cluster-final-2026-12](../cluster-final-2026-12/BENCHMARK.md) where it has the case (hopper's GPU runs measured together with cuML and XGBoost; epyc's one- and 48-thread times from [cluster-cpu-scaling](../cluster-cpu-scaling/BENCHMARK.md)), else from here.
- **Builds:** ./tree 76aaaabc for the 30-run cases (2026-12-16/17: CUDA on hopper, job 341, and ampere, job 344; `--parallel` on epyc2 (measured in [cluster-cpu-vs-others](../cluster-cpu-vs-others/BENCHMARK.md), copied here, `FROM.txt`) and dell4, job 348). `--optimized` is from 2026-11-17 (82745fb5, epyc2 job 295 and dell2 job 296, 10 runs, the data from NFS, no per-run warm-up); the CPU code changed since (December proposals 7 and 14), so the papers take epyc's one-thread time from [cluster-cpu-scaling](../cluster-cpu-scaling/BENCHMARK.md) (76aaaabc: 111 s against 115 s here). `--baseline` is from 2026-11-10/11 (f1fe270e on epyc, ce907ddf on dell): its code has not changed since 2026-11-02, so it stands. The 10-run results the December runs replace are in git at bc69f7ed. GPU runs time ./tree's GPU setup (kernel loading, memory pool, page-locked staging buffers, copy threads, and for `--hybrid` its hand-off buffers); only the bare CUDA context is untimed, as for every GPU tool.
- **Measured:** ./tree's training time (presort, build; not reading the CSV), peak RAM while training, peak VRAM; the tree's test and training accuracy, nodes, depth and SHA-256.
- **Chart:** `chart.png`, `bench/tools/testset_chart.py` (log scale).

## Results

Every run of a case grew the same tree (the same `tree_sha256`), the same as in the runs before. The table gives the mean of ./tree's training time (`bench/tools/testset_chart.py --table`); "runs" is the number of runs of the case, also on the chart.

![chart](chart.png)

- **Speed:** GPU only on the H100 takes 2.05 s (CART) and 2.08 s (C4.5), 1.45–1.50× faster than epyc's `--parallel` (2.97 and 3.10 s); hybrid 1.93 and 1.95 s. The A100 takes 2.88–2.92 s, as fast as epyc. dell's `--parallel` on a 512 GB node takes 6.65 and 7.54 s, 2.2–2.4× epyc. 784 features keep the CPU close to the GPUs.
- **Optimized and baseline:** `--optimized` takes 115 s (CART) and 114 s (C4.5) on epyc, 37–39× `--parallel`, and 205 s and 207 s on dell. `--baseline` takes 1,896–2,166 s: 16–17× `--optimized` on epyc, 10× on dell.
- **Accuracy:** CART 84.5% on the test set, C4.5 74.7%. Test accuracy is above training accuracy: the training digits are distorted copies, harder than the original test digits.
- **Memory:** VRAM 48.5–48.9 GB. GPU only and hybrid need 24 GB of RAM, `--parallel` 74 GB, `--optimized` 71 GB, `--baseline` 24 GB.

| Protocol | test acc | train acc | nodes | depth |
|---|---|---|---|---|
| CART, no pruning | 84.51% | 80.77% | 2,047 | 10 |
| C4.5, no pruning | 74.65% | 70.96% | 1,453 | 10 |

| Run | runs | CART | C4.5 | RAM GB (peak) | VRAM GB (peak) |
|---|---|---|---|---|---|
| epyc, --baseline, one thread | 10 | 1,896 s | 1,980 s | 23.8 | – |
| dell, --baseline, one thread | 10 | 2,130 s | 2,166 s | 23.8 | – |
| epyc, --optimized, one thread | 10 | 115 s | 114 s | 71.1 | – |
| dell, --optimized, one thread | 10 | 205 s | 207 s | 71.1 | – |
| epyc, parallel, both sockets | 30 | 2.97 s | 3.1 s | 74.0 | – |
| dell, parallel, both sockets | 30 | 6.65 s | 7.54 s | 74.0 | – |
| hopper, CUDA hybrid | 30 | 1.93 s | 1.95 s | 24.0 | 48.7 |
| ampere, CUDA hybrid | 30 | 2.91 s | 2.88 s | 24.1 | 48.9 |
| hopper, CUDA, GPU only | 30 | 2.05 s | 2.08 s | 24.1 | 48.6 |
| ampere, CUDA, GPU only | 30 | 2.92 s | 2.91 s | 24.1 | 48.5 |
