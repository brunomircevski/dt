# HIGGS (28 features): training set and test set

./tree only, trained on the training rows and scored on the test rows
([bench/tools/cluster/README.md](../tools/cluster/README.md#test-set-benchmarks)).

- **Training rows:** the first 10,500,000 rows.
- **Test rows:** the last 500,000, UCI's test set.
- **Protocols:** depth ≤ 10, CART (gini) and C4.5 (gain ratio), both without pruning.
- **Runs:** CUDA `--hybrid` and `--gpu-only` on hopper (H100) and ampere (A100 80 GB), with every CPU of the node; on epyc (2× EPYC 9255) and dell (2× Xeon Gold 6542Y): `--parallel` on both sockets (48 threads), `--optimized` and `--baseline` (one thread). Each run is a fresh process; the cases run in a shuffled, interleaved order. 30 runs a case, 10 for the one-thread runs that take minutes to hours. Since 2026-12-16 each run reads its dataset from RAM (`/dev/shm`) and its CPUs are kept busy for 2 s right before it, untimed ([bench/tools/README.md](../tools/README.md#how-time-is-measured)).
- **The papers' epyc and hopper numbers** come from [cluster-final-2026-12](../cluster-final-2026-12/BENCHMARK.md) where it has the case (hopper's GPU runs measured together with cuML and XGBoost; epyc's one- and 48-thread CART and C4.5 from [cluster-cpu-scaling](../cluster-cpu-scaling/BENCHMARK.md), so the table and the scaling figure match), else from here.
- **Builds:** ./tree 76aaaabc for the 30-run cases (2026-12-16/17: CUDA on hopper, job 341, and ampere, job 344; `--parallel` on epyc2 (measured in [cluster-cpu-vs-others](../cluster-cpu-vs-others/BENCHMARK.md), copied here, `FROM.txt`) and dell4, job 348; `--optimized` on epyc2, job 347, and dell2, job 350). `--baseline` is from 2026-11-17 (8fe0c73d): its code has not changed since 2026-11-02, so it stands. The 10-run results the December runs replace are in git at bc69f7ed. GPU runs time ./tree's GPU setup (kernel loading, memory pool, page-locked staging buffers, copy threads, and for `--hybrid` its hand-off buffers); only the bare CUDA context is untimed, as for every GPU tool.
- **Measured:** ./tree's training time (presort, build; not reading the CSV), peak RAM while training, peak VRAM; the tree's test and training accuracy, nodes, depth and SHA-256.
- **Chart:** `chart.png`, `bench/tools/testset_chart.py` (log scale).

## Results

Every run of a case grew the same tree (the same `tree_sha256`). The tables give the mean of ./tree's training time (`bench/tools/testset_chart.py --table`); "runs" is the number of runs of the case, also on the chart.

![chart](chart.png)

- **Speed:** GPU only on the H100 takes 135 ms (CART) and 157 ms (C4.5), 2.2–2.3× faster than epyc's `--parallel` (305 and 341 ms); hybrid 138 and 161 ms, as fast at depth 10. The A100 takes 179 and 203 ms (hybrid 181 and 205 ms). dell (a 512 GB node) takes 540 and 665 ms, 1.8–2.0× epyc.
- **Optimized and baseline:** `--optimized` takes 7.89 s (CART) and 7.43 s (C4.5) on epyc, 22–26× `--parallel`, and 12.8 s and 12.6 s on dell. `--baseline` takes 237–259 s on both: 30–35× `--optimized` on epyc, 19–20× on dell.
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
| epyc, --optimized, one thread | 30 | 7.89 s | 7.43 s | 3.5 | – |
| dell, --optimized, one thread | 30 | 12.8 s | 12.6 s | 3.5 | – |
| epyc, parallel, both sockets | 30 | 305 ms | 341 ms | 5.7 | – |
| dell, parallel, both sockets | 30 | 540 ms | 665 ms | 5.7 | – |
| hopper, CUDA hybrid | 30 | 138 ms | 161 ms | 1.5 | 3.3 |
| ampere, CUDA hybrid | 30 | 181 ms | 205 ms | 1.4 | 3.2 |
| hopper, CUDA, GPU only | 30 | 135 ms | 157 ms | 1.5 | 2.8 |
| ampere, CUDA, GPU only | 30 | 179 ms | 203 ms | 1.5 | 2.8 |
