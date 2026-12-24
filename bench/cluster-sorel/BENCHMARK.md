# SOREL-20M (malware, 2381 features): training set and test set

./tree only, trained on the training rows and scored on the test rows
([bench/tools/cluster/README.md](../tools/cluster/README.md#test-set-benchmarks)).

- **Training rows:** `sorel`: SOREL-20M's training set, 12,699,013 rows of EMBER v2 features (2381, float32), label malware/benign, on the CPU nodes only. The CSV is 136 GB; as float32 about 120 GB, so it does not fit an 80 GB GPU. `sorel_4m`: the first 4,000,000 training rows (`./tree --rows`; 9.52G values, about `ecbdl_15m`'s 9.47G), the most that fits an 80 GB GPU with room to spare, on every node.
- **Test rows:** SOREL-20M's test set, 4,195,042 rows, for both.
- **Protocols:** depth ≤ 10, CART (gini) and C4.5 (gain ratio), both without pruning.
- **Runs:** CUDA `--hybrid` and `--gpu-only` on hopper (H100) and ampere (A100 80 GB), with every CPU of the node; on epyc (2× EPYC 9255) and dell (2× Xeon Gold 6542Y): `--parallel` on both sockets (48 threads), `--optimized` and `--baseline` (one thread). Each run is a fresh process; the cases run in a shuffled, interleaved order. 30 runs a case, 10 for the one-thread runs that take minutes to hours. Since 2026-12-16 each run reads its dataset from RAM (`/dev/shm`; the full set, 113 GiB, from NFS, as it would take over 20% of `/dev/shm`), and its CPUs are kept busy for 2 s right before it, untimed ([bench/tools/README.md](../tools/README.md#how-time-is-measured)).
- **The papers' epyc and hopper numbers** come from [cluster-final-2026-12](../cluster-final-2026-12/BENCHMARK.md) where it has the case (hopper's GPU runs measured together with cuML and XGBoost, epyc's `--optimized` on `sorel_4m`; the full set's one- and 48-thread times from [cluster-cpu-scaling](../cluster-cpu-scaling/BENCHMARK.md)), else from here.
- **Builds:** ./tree 38f78b59 for every case but `--baseline` (2026-12-22 to 24: CUDA on hopper, job 655, and ampere, job 635; `--parallel` on epyc2, job 1086, and dell4, job 1070; `--optimized` on `sorel_4m` on epyc2, job 642 (measured in [cluster-final-2026-12](../cluster-final-2026-12/BENCHMARK.md), copied here, `FROM.txt`), and dell4, job 1088; on the full set, in parts, on epyc1, jobs 1069 and 1081, and on dell3 and dell2, jobs 1073, 1082, 1083 and 1085; [which job ran what](../tools/cluster/README.md#the-rerun-on-38f78b59-2026-12-22-to-24)). `--baseline` is from 2026-11 (`sorel_4m`: 2026-11-10/11, f1fe270e on epyc, ce907ddf on dell; the full set: 81bf6e6c, 2026-11-19/26, in parts, see below): its code has not changed since 2026-11-02, so it stands. The results the December runs replace are in git at 11028a41. GPU runs time ./tree's GPU setup (kernel loading, memory pool, page-locked staging buffers, copy threads, and for `--hybrid` its hand-off buffers); only the bare CUDA context is untimed, as for every GPU tool.
- **Measured:** ./tree's training time (presort, build; not reading the CSV), peak RAM while training, peak VRAM; the tree's test and training accuracy, nodes, depth and SHA-256.
- **Chart:** `chart-sorel.png` (full) and `chart-sorel_4m.png`, `bench/tools/testset_chart.py` (log scale).

## Results

Every run of a case grew the same tree (the same `tree_sha256`). The tables give the mean of ./tree's training time (`bench/tools/testset_chart.py --table`); "runs" is the number of runs of the case, also on the chart.

![SOREL-20M, all training rows](chart-sorel.png)

![SOREL-20M, first 4M training rows](chart-sorel_4m.png)

- **4M sample:** GPU only on the H100 takes 2.35 s (CART) and 2.96 s (C4.5), 1.4–1.9× faster than epyc's `--parallel` (4.36 and 4.19 s); hybrid 2.28 and 2.86 s. The A100 takes 3.31–3.40 s (CART) and 4.11–4.21 s (C4.5, as fast as epyc). dell (a 512 GB node) takes 10.1 and 10.0 s, 2.3–2.4× epyc. GPU only and hybrid need 36–38 GB of RAM, `--parallel` 110 GB; VRAM 72.0–72.4 GB. On hopper each mode ran on its own, one after the other, and hopper's upload has a fast and a slow mode, so the gap between hybrid and GPU only here is mostly the upload (1.02–1.07 against 1.06–1.11 s); measured interleaved, the two take the same time at depth 10 within 5% ([cluster-final-2026-12](../cluster-final-2026-12/BENCHMARK.md), the papers' source).
- **Full set (CPU only):** epyc takes 13.8 s (CART) and 13.6 s (C4.5), with 350 GB of RAM, about 12 bytes for each of the 30 billion values. dell takes 32.3 s and 32.4 s, 2.3–2.4× epyc.
- **Optimized:** on the 4M sample 177 s (CART) and 169 s (C4.5) on epyc, 285 s and 278 s on dell; on the full set 599 s and 568 s on epyc, 1,012 s and 994 s on dell.
- **Baseline:** on the full set 12,527 s (CART) and 12,903 s (C4.5) on epyc, 13,345 s and 13,392 s on dell, with 118 GB of RAM, 10 runs a case. The 7 newer runs on epyc are within −0.5 to +0.4% of the first 3. On dell the node shows: dell2 is 1.9–2.6% faster than dell4 (CART 13,054 against 13,401 s, C4.5 13,185 against 13,453 s), dell3 about 0.6%; the runs are pooled, as for every dell result. On epyc the first run of each is the rerun of 2026-11-02, with the data check in a child process (8bdf641) and the loader dropping the CSV from the page cache (da1f100): the first runs had part of the values on the other socket and were 9–11% slower on epyc ([docs/PERFORMANCE.md](../../docs/PERFORMANCE.md#november-2026-sorels---simple-and-numa)).
- **Accuracy:** CART 92.7% on the test set, C4.5 78.1% (4M sample: 92.6% and 78.3%).
- **The 4M tree's hash changed, not the tree:** `sorel_4m` is now `sorel`'s first 4M rows read with `./tree --rows` instead of a copied CSV (f2a4f921). The new runs hash b414ee6d (CART) and 089479c6 (C4.5), `--baseline` (run on the copy) 4bf06cac and a4461fb4, with the same rows, nodes, depth and accuracies; the full set's hashes are the same as before. Checked 2026-11-19 (dell1, job 498, 23436041): `./tree_cpu --optimized` and `--baseline`, `--cart`/`--c45 -d 10 --rows 4000000 ~/datasets/sorel/train.f32 --dump`, grow the same tree as the new runs (both hash the new values above), and only the names in the dump differ from the copy's: the copy's Arrow-written header was `"f0",...,"class"` (quoted, and `./tree` keeps the quotes) with labels `c0`/`c1`, the parent's `f<i>` and `0`/`1`. Renaming feature i to `"f<i>"` and `0`/`1` to `c0`/`c1` in those dumps gives the copy's hashes exactly, for both backends; on the copy all backends had those hashes too.

### sorel

| Protocol | test acc | train acc | nodes | depth |
|---|---|---|---|---|
| CART, no pruning | 92.65% | 91.98% | 1,767 | 10 |
| C4.5, no pruning | 78.11% | 81.73% | 379 | 10 |

| Run | runs | CART | C4.5 | RAM GB (peak) | VRAM GB (peak) |
|---|---|---|---|---|---|
| epyc, --baseline, one thread | 10 | 12,527 s | 12,903 s | 118.0 | – |
| dell, --baseline, one thread | 10 | 13,345 s | 13,392 s | 118.0 | – |
| epyc, --optimized, one thread | 10 | 599 s | 568 s | 346.1 | – |
| dell, --optimized, one thread | 10 | 1,012 s | 994 s | 346.1 | – |
| epyc, parallel, both sockets | 30 | 13.8 s | 13.6 s | 350.1 | – |
| dell, parallel, both sockets | 30 | 32.3 s | 32.4 s | 350.1 | – |

### sorel_4m

| Protocol | test acc | train acc | nodes | depth |
|---|---|---|---|---|
| CART, no pruning | 92.57% | 91.92% | 1,619 | 10 |
| C4.5, no pruning | 78.30% | 81.92% | 299 | 10 |

| Run | runs | CART | C4.5 | RAM GB (peak) | VRAM GB (peak) |
|---|---|---|---|---|---|
| epyc, --baseline, one thread | 10 | 2,939 s | 3,127 s | 37.6 | – |
| dell, --baseline, one thread | 10 | 3,415 s | 3,492 s | 37.6 | – |
| epyc, --optimized, one thread | 10 | 177 s | 169 s | 108.5 | – |
| dell, --optimized, one thread | 10 | 285 s | 278 s | 108.5 | – |
| epyc, parallel, both sockets | 30 | 4.36 s | 4.19 s | 110.3 | – |
| dell, parallel, both sockets | 30 | 10.1 s | 10 s | 110.3 | – |
| hopper, CUDA hybrid | 30 | 2.28 s | 2.86 s | 35.8 | 72.4 |
| ampere, CUDA hybrid | 30 | 3.31 s | 4.11 s | 35.9 | 72.4 |
| hopper, CUDA, GPU only | 30 | 2.35 s | 2.96 s | 37.9 | 72.0 |
| ampere, CUDA, GPU only | 30 | 3.4 s | 4.21 s | 37.9 | 72.0 |
