# SUSY (18 features): training set and test set

./tree only, trained on the training rows and scored on the test rows
([bench/tools/cluster/README.md](../tools/cluster/README.md#test-set-benchmarks)).

- **Training rows:** the first 4,500,000 rows.
- **Test rows:** the last 500,000, UCI's test set.
- **Protocols:** depth ≤ 10, CART (gini) and C4.5 (gain ratio), both without pruning.
- **Runs:** CUDA `--hybrid` and `--gpu-only` on hopper (H100) and ampere (A100 80 GB), with every CPU of the node; on epyc (2× EPYC 9255) and dell (2× Xeon Gold 6542Y): `--parallel` on both sockets (48 threads), `--optimized` and `--baseline` (one thread). Each run is a fresh process; the cases run in a shuffled, interleaved order. 30 runs a case, 10 for the one-thread runs that take minutes to hours. Since 2026-12-16 each run reads its dataset from RAM (`/dev/shm`) and its CPUs are kept busy for 2 s right before it, untimed ([bench/tools/README.md](../tools/README.md#how-time-is-measured)).
- **The papers' epyc and hopper numbers** come from [cluster-final-2026-12](../cluster-final-2026-12/BENCHMARK.md) where it has the case (hopper's GPU runs measured together with cuML and XGBoost), else from here.
- **Builds:** ./tree 76aaaabc for the 30-run cases (2026-12-16/17: CUDA on hopper, job 341, and ampere, job 344; `--parallel` on epyc1, job 346, and dell4, job 348; `--optimized` on epyc2, job 347, and dell2, job 350). `--baseline` is from 2026-11-17 (8fe0c73d): its code has not changed since 2026-11-02, so it stands. The 10-run results the December runs replace are in git at bc69f7ed. GPU runs time ./tree's GPU setup (kernel loading, memory pool, page-locked staging buffers, copy threads, and for `--hybrid` its hand-off buffers); only the bare CUDA context is untimed, as for every GPU tool.
- **Measured:** ./tree's training time (presort, build; not reading the CSV), peak RAM while training, peak VRAM; the tree's test and training accuracy, nodes, depth and SHA-256.
- **Chart:** `chart.png`, `bench/tools/testset_chart.py` (log scale).

## Results

Every run of a case grew the same tree (the same `tree_sha256`). The tables give the mean of ./tree's training time (`bench/tools/testset_chart.py --table`); "runs" is the number of runs of the case, also on the chart.

![chart](chart.png)

- **Speed:** GPU only on the H100 takes 72.9 ms (CART) and 88.3 ms (C4.5), 1.7–1.9× faster than epyc's `--parallel` (136 and 149 ms); hybrid 80.2 and 89.5 ms. The A100 takes 86.6 and 100 ms (hybrid 88.6 and 99.7 ms). At 4.5M rows the GPU's fixed setup is a large part of its time. dell (a 512 GB node) takes 205 and 239 ms, 1.5–1.6× epyc.
- **Optimized and baseline:** `--optimized` takes 2.61 s (CART) and 2.49 s (C4.5) on epyc, 17–19× `--parallel`, and 3.96 s and 4.01 s on dell. `--baseline`, the reference, takes 70.3–79.7 s: 27–31× `--optimized` on epyc, 19–20× on dell.
- **Accuracy:** CART reaches 79.0% on the test set, C4.5 78.7%.
- **Memory:** VRAM 1.2 GB for GPU only, 1.6 GB for hybrid (its hand-off buffers); RAM at most 1.6 GB everywhere (`--parallel` 1.6 GB, `--optimized` 1.0 GB, GPU only and hybrid 0.7 GB, `--baseline` 0.5 GB).

| Protocol | test acc | train acc | nodes | depth |
|---|---|---|---|---|
| CART, no pruning | 79.01% | 79.16% | 1,959 | 10 |
| C4.5, no pruning | 78.65% | 78.74% | 743 | 10 |

| Run | runs | CART | C4.5 | RAM GB (peak) | VRAM GB (peak) |
|---|---|---|---|---|---|
| epyc, --baseline, one thread | 10 | 70.3 s | 76.9 s | 0.5 | – |
| dell, --baseline, one thread | 10 | 75.1 s | 79.7 s | 0.5 | – |
| epyc, --optimized, one thread | 30 | 2.61 s | 2.49 s | 1.0 | – |
| dell, --optimized, one thread | 30 | 3.96 s | 4.01 s | 1.0 | – |
| epyc, parallel, both sockets | 30 | 136 ms | 149 ms | 1.6 | – |
| dell, parallel, both sockets | 30 | 205 ms | 239 ms | 1.6 | – |
| hopper, CUDA hybrid | 30 | 80.2 ms | 89.5 ms | 0.7 | 1.6 |
| ampere, CUDA hybrid | 30 | 88.6 ms | 99.7 ms | 0.6 | 1.6 |
| hopper, CUDA, GPU only | 30 | 72.9 ms | 88.3 ms | 0.7 | 1.2 |
| ampere, CUDA, GPU only | 30 | 86.6 ms | 100 ms | 0.7 | 1.1 |
