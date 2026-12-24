# ECBDL'14 (631 features): training set and test set

./tree only, trained on the training rows and scored on the test rows
([bench/tools/cluster/README.md](../tools/cluster/README.md#test-set-benchmarks)).

- **Training rows:** `ecbdl`: all 31,992,921 training rows, on the CPU nodes only (the GPUs would need about 160 GB); `ecbdl_15m`: the first 15,000,000 (`./tree --rows`), on every node.
- **Test rows:** the competition's labelled test set, 2,897,917 rows.
- **Protocols:** depth ≤ 10, CART (gini) and C4.5 (gain ratio), both without pruning.
- **Runs:** CUDA `--hybrid` and `--gpu-only` on hopper (H100) and ampere (A100 80 GB), with every CPU of the node; on epyc (2× EPYC 9255) and dell (2× Xeon Gold 6542Y): `--parallel` on both sockets (48 threads), `--optimized` and `--baseline` (one thread). Each run is a fresh process; the cases run in a shuffled, interleaved order. 30 runs a case, 10 for the one-thread runs that take minutes to hours. Since 2026-12-16 each run reads its dataset from RAM (`/dev/shm`; the full set, 75 GiB, from NFS, as it would take over 20% of `/dev/shm`), and its CPUs are kept busy for 2 s right before it, untimed ([bench/tools/README.md](../tools/README.md#how-time-is-measured)).
- **The papers' epyc and hopper numbers** come from [cluster-final-2026-12](../cluster-final-2026-12/BENCHMARK.md) where it has the case (hopper's GPU runs measured together with cuML and XGBoost and epyc's `--optimized`), else from here.
- **Builds:** ./tree 38f78b59 for every case but `--baseline` (2026-12-22 to 24: CUDA on hopper, job 655, and ampere, job 635; `--parallel` on epyc2, job 1080, and dell3, job 1064; `--optimized` on epyc2, job 629 (measured in [cluster-final-2026-12](../cluster-final-2026-12/BENCHMARK.md), copied here, `FROM.txt`), and on dell3, job 1072 (`ecbdl_15m`), and dell4 and dell2, jobs 1066 and 1067 (the full set, in two parts); [which job ran what](../tools/cluster/README.md#the-rerun-on-38f78b59-2026-12-22-to-24)). `--baseline` is from 2026-11-10/12 (f1fe270e on epyc, ce907ddf on dell; on the full set 7 more runs a case on 81bf6e6c, 2026-11-21/26): its code has not changed since 2026-11-02, so it stands. The results the December runs replace are in git at 11028a41. GPU runs time ./tree's GPU setup (kernel loading, memory pool, page-locked staging buffers, copy threads, and for `--hybrid` its hand-off buffers); only the bare CUDA context is untimed, as for every GPU tool.
- **Measured:** ./tree's training time (presort, build; not reading the CSV), peak RAM while training, peak VRAM; the tree's test and training accuracy, nodes, depth and SHA-256.
- **Chart:** `chart-ecbdl.png` (full) and `chart-ecbdl_15m.png`, `bench/tools/testset_chart.py` (log scale).

## Results

Every run of a case grew the same tree (the same `tree_sha256`). The tables give the mean of ./tree's training time (`bench/tools/testset_chart.py --table`); "runs" is the number of runs of the case, also on the chart.

![ECBDL'14, all training rows](chart-ecbdl.png)

![ECBDL'14, first 15M training rows](chart-ecbdl_15m.png)

- **Accuracy is not informative:** only about 1.7% of the test rows are contacts, so the majority class alone scores 98.32%. The trees match or barely miss that score. A class-weighted or AUC measure would be needed to compare them.
- **15M sample:** GPU only on the H100 takes 2.22 s (CART) and 2.56 s (C4.5), 1.5–1.8× faster than epyc's `--parallel` (3.90 and 3.78 s); hybrid 2.14 and 2.47 s. The A100 takes 3.30–3.31 s (CART) and 3.82–3.84 s (C4.5, as fast as epyc). dell (a 512 GB node) takes 9.36 and 9.06 s, 2.4× epyc. GPU only and hybrid need 36 GB of RAM, `--parallel` 111 GB; VRAM 71.8–72.3 GB. On hopper each mode ran on its own, one after the other, and hopper's upload has a fast and a slow mode, so the gap between hybrid and GPU only here is mostly the upload (0.88–0.90 against 0.95–0.97 s); measured interleaved, the two take the same time at depth 10 within 5% ([cluster-final-2026-12](../cluster-final-2026-12/BENCHMARK.md), the papers' source).
- **Full set (CPU only):** epyc takes 8.31 s (CART) and 8.06 s (C4.5) with 238 GB of RAM: 2.1× the 15M sample's time for 2.13× the rows. dell takes 20.1 s and 19.5 s, 2.4× epyc.
- **Optimized and baseline:** on the 15M sample `--optimized` takes 148 s (CART) and 145 s (C4.5) on epyc and 246 s on dell; on the full set 318 s and 313 s on epyc and 535 s and 532 s on dell. `--baseline` takes 2,316–2,820 s on the 15M sample and 5,914–7,294 s on the full set, with a third of `--optimized`'s RAM (76 GB on the full set).
- **The 15M tree's hash changed, not the tree:** `ecbdl_15m` is now `ecbdl`'s first 15M rows read with `./tree --rows` instead of a copied CSV (f2a4f921). The new runs hash fe35c128 (CART) and 5ca577a6 (C4.5), `--baseline` (run on the copy) f45a02bf and be533fee, with the same rows, nodes, depth and accuracies; the full set's hashes are the same as before. Checked 2026-11-19 (dell1, job 498, 23436041): `./tree_cpu --optimized` and `--baseline`, `--cart`/`--c45 -d 10 --rows 15000000 ~/datasets/ecbdl/train.f32 --dump`, grow the same tree as the new runs (both hash the new values above), and only the names in the dump differ from the copy's: the copy's Arrow-written header was `"f0",...,"class"` (quoted, and `./tree` keeps the quotes) with labels `c0`/`c1`, the parent's the CSV's names (`separation`, ...) and `0`/`1`. Renaming feature i to `"f<i>"` and `0`/`1` to `c0`/`c1` in those dumps gives the copy's hashes exactly, for both backends; on the copy all backends had those hashes too.

### ecbdl

| Protocol | test acc | train acc | nodes | depth |
|---|---|---|---|---|
| CART, no pruning | 98.30% | 97.86% | 1,917 | 10 |
| C4.5, no pruning | 98.32% | 97.86% | 785 | 10 |

| Run | runs | CART | C4.5 | RAM GB (peak) | VRAM GB (peak) |
|---|---|---|---|---|---|
| epyc, --baseline, one thread | 10 | 5,914 s | 6,969 s | 75.8 | – |
| dell, --baseline, one thread | 10 | 6,414 s | 7,294 s | 75.8 | – |
| epyc, --optimized, one thread | 10 | 318 s | 313 s | 226.2 | – |
| dell, --optimized, one thread | 10 | 535 s | 532 s | 226.2 | – |
| epyc, parallel, both sockets | 30 | 8.31 s | 8.06 s | 237.6 | – |
| dell, parallel, both sockets | 30 | 20.1 s | 19.5 s | 237.6 | – |

### ecbdl_15m

| Protocol | test acc | train acc | nodes | depth |
|---|---|---|---|---|
| CART, no pruning | 98.31% | 97.92% | 1,863 | 10 |
| C4.5, no pruning | 98.32% | 97.92% | 725 | 10 |

| Run | runs | CART | C4.5 | RAM GB (peak) | VRAM GB (peak) |
|---|---|---|---|---|---|
| epyc, --baseline, one thread | 10 | 2,316 s | 2,628 s | 35.6 | – |
| dell, --baseline, one thread | 10 | 2,541 s | 2,820 s | 35.6 | – |
| epyc, --optimized, one thread | 10 | 148 s | 145 s | 106.1 | – |
| dell, --optimized, one thread | 10 | 246 s | 246 s | 106.1 | – |
| epyc, parallel, both sockets | 30 | 3.9 s | 3.78 s | 111.4 | – |
| dell, parallel, both sockets | 30 | 9.36 s | 9.06 s | 111.4 | – |
| hopper, CUDA hybrid | 30 | 2.14 s | 2.47 s | 35.6 | 72.3 |
| ampere, CUDA hybrid | 30 | 3.3 s | 3.84 s | 35.7 | 72.3 |
| hopper, CUDA, GPU only | 30 | 2.22 s | 2.56 s | 35.7 | 71.8 |
| ampere, CUDA, GPU only | 30 | 3.31 s | 3.82 s | 35.7 | 71.8 |
