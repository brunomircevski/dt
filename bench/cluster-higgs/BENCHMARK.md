# HIGGS (28 features): training set and test set

./tree only, trained on the training rows and scored on the test rows
([bench/tools/cluster/README.md](../tools/cluster/README.md#test-set-benchmarks)).

- **Training rows:** the first 10,500,000 rows.
- **Test rows:** the last 500,000, UCI's test set.
- **Protocols:** depth ≤ 10, CART (gini) and C4.5 (gain ratio), both without pruning.
- **Runs:** CUDA `--hybrid` and `--gpu-only` on hopper (H100) and ampere (A100 80 GB), with every CPU of the node; on epyc (2× EPYC 9255) and dell (2× Xeon Gold 6542Y): `--parallel` on both sockets (48 threads), `--optimized` and `--baseline` (one thread). Each run is a fresh process; the cases run in a shuffled, interleaved order. 30 runs a case, 10 for the one-thread runs that take minutes to hours. Since 2026-12-16 each run reads its dataset from RAM (`/dev/shm`) and its CPUs are kept busy for 2 s right before it, untimed ([bench/tools/README.md](../tools/README.md#how-time-is-measured)).
- **The papers' epyc and hopper numbers** come from [cluster-final-2026-12](../cluster-final-2026-12/BENCHMARK.md) where it has the case (hopper's GPU runs measured together with cuML and XGBoost; epyc's one- and 48-thread CART and C4.5 from [cluster-cpu-scaling](../cluster-cpu-scaling/BENCHMARK.md), so the table and the scaling figure match), else from here.
- **Builds:** ./tree 38f78b59 for every case but `--baseline` (2026-12-22 to 24: CUDA on hopper, job 641, and ampere, job 635; `--parallel` on epyc2, job 1094 (measured in [cluster-cpu-vs-others](../cluster-cpu-vs-others/BENCHMARK.md), copied here, `FROM.txt`), and dell2, job 715; `--optimized` on epyc1, job 1063, and dell2, job 715; [which job ran what](../tools/cluster/README.md#the-rerun-on-38f78b59-2026-12-22-to-24)). `--baseline` is from 2026-11-17 (8fe0c73d): its code has not changed since 2026-11-02, so it stands. The results the December runs replace are in git at 11028a41. GPU runs time ./tree's GPU setup (kernel loading, memory pool, page-locked staging buffers, copy threads, and for `--hybrid` its hand-off buffers); only the bare CUDA context is untimed, as for every GPU tool.
- **Measured:** ./tree's training time (presort, build; not reading the CSV), peak RAM while training, peak VRAM; the tree's test and training accuracy, nodes, depth and SHA-256.
- **Chart:** `chart.png`, `bench/tools/testset_chart.py` (log scale).

## Results

Every run of a case grew the same tree (the same `tree_sha256`). The tables give the mean of ./tree's training time (`bench/tools/testset_chart.py --table`); "runs" is the number of runs of the case, also on the chart.

![chart](chart.png)

- **Speed:** GPU only on the H100 takes 130 ms (CART) and 157 ms (C4.5), 2.1–2.4× faster than epyc's `--parallel` (304 and 335 ms); hybrid 129 and 160 ms, as fast at depth 10. The A100 takes 165 and 204 ms (hybrid 166 and 204 ms). dell (a 512 GB node) takes 537 and 640 ms, 1.8–1.9× epyc.
- **Optimized and baseline:** `--optimized` takes 7.82 s (CART) and 7.34 s (C4.5) on epyc, 22–26× `--parallel`, and 12.9 s and 12.5 s on dell. `--baseline` takes 237–259 s on both: 30–35× `--optimized` on epyc, 19–21× on dell.
- **Accuracy:** CART reaches 70.5% on the test set, C4.5 63.7%.
- **Memory:** VRAM 2.8 GB for GPU only, 3.2–3.3 GB for hybrid (its hand-off buffers). GPU only and hybrid need 1.5 GB of RAM, `--parallel` 5.7 GB, `--optimized` 3.5 GB, `--baseline` 1.4 GB.

| Protocol | test acc | train acc | nodes | depth |
|---|---|---|---|---|
| CART, no pruning | 70.52% | 70.63% | 2,029 | 10 |
| C4.5, no pruning | 63.73% | 63.76% | 935 | 10 |

| Run | runs | CART | C4.5 | RAM GB (peak) | VRAM GB (peak) |
|---|---|---|---|---|---|
| epyc, --baseline, one thread | 10 | 237 s | 259 s | 1.4 | – |
| dell, --baseline, one thread | 10 | 241 s | 258 s | 1.4 | – |
| epyc, --optimized, one thread | 30 | 7.82 s | 7.34 s | 3.5 | – |
| dell, --optimized, one thread | 30 | 12.9 s | 12.5 s | 3.5 | – |
| epyc, parallel, both sockets | 30 | 304 ms | 335 ms | 5.7 | – |
| dell, parallel, both sockets | 30 | 537 ms | 640 ms | 5.7 | – |
| hopper, CUDA hybrid | 30 | 129 ms | 160 ms | 1.5 | 3.3 |
| ampere, CUDA hybrid | 30 | 166 ms | 204 ms | 1.5 | 3.2 |
| hopper, CUDA, GPU only | 30 | 130 ms | 157 ms | 1.5 | 2.8 |
| ampere, CUDA, GPU only | 30 | 165 ms | 204 ms | 1.5 | 2.8 |
