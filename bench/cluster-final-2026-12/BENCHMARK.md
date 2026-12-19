# The papers' final runs (2026-12-18/19)

One set of runs that the papers' remaining cells come from, with the December protocol: one fresh process per run, the data staged in RAM (`/dev/shm`, freed after each run folder) and a 2 s CPU warm-up before every process ([bench/tools/README.md](../tools/README.md)). Full ECBDL'14 (75 GiB) is read from NFS: staged, its copy would add its whole size to the run's peak.

| Folder | Node, job | What | Runs |
|---|---|---|--:|
| `vs-hopper-{susy,higgs,mnist8m,ecbdl_15m,sorel_4m}` | hopper (H100, GPU 2), 507 (2026-12-19) | ./tree `--gpu-only` and `--hybrid` (CART and C4.5), cuML and XGBoost (CART), one `run.py` per dataset, interleaved in a new shuffled order each repetition | 30 |
| `vs-hopper-higgs-depth30` | hopper, 507 | the same four tools, CART at depth ≤ 30 | 30 |
| `serial-epyc-ecbdl` | epyc2, 422 (2026-12-18) | ./tree `--optimized` (one thread), CART and C4.5 | 10 |
| `serial-epyc-{ecbdl_15m,sorel_4m}` | epyc2, 423 | the same | 10 |
| `../cluster-cpu-vs-others/vs-epyc-susy` (part p2, merged) | epyc2, 423 | rpart (`cp=-1`) on SUSY | 10 |

Each node was reserved whole (`--exclusive`). The GPU runs follow [cluster-gpu-vs-others](../cluster-gpu-vs-others/BENCHMARK.md#the-protocol): every tool uploads through the same code (./tree's staging), its phases timed, VRAM sampled from outside and taken within its training window. Job 507 ran ./tree built at 700de5b7 (rows `78835ff2`, the same `src/`): ./tree's training time is one continuous interval since then, the libraries' uploader uses ./tree's staging, XGBoost its default histogram cache. It replaced jobs 420–421 (2026-12-18, ./tree 76aaaabc, in git at 9ca7d60d), whose libraries had 35–40 ms more set-up. Plans: `bench/tools/cluster/final.sh -k gpulibs` writes them (`- cluster-final-2026-12 vs-hopper-susy susy tree_gpu_only,tree_cuda,cuml,xgboost 30 cart_depth10,c45_depth10_unpruned all 14400 ACCURACY=--test-accuracy,RUN_EXTRA=--hash-trees`), submitted with `bench/tools/cluster/batch.sh` and `TREE_GIT_DESCRIBE` set.

**Checks:** every run finished `ok`; within each case every ./tree run built the same tree (`--hash-trees`), the same as in jobs 420–421 and in the test-set benchmarks (`cluster-<data>/gpuonly-hopper-*`, `serial-epyc-*`); test accuracies as there; the libraries' accuracies and node counts as in jobs 420–421. The peak VRAM within the training window equals the whole process's for every tool. `/dev/shm` was empty after the jobs.

## GPU: ./tree against cuML and XGBoost

Mean ± standard deviation of 30 runs, seconds (× slower than `./tree --gpu-only`); the phases, the deep tree and the libraries' settings: [cluster-gpu-vs-others](../cluster-gpu-vs-others/BENCHMARK.md#all-five-datasets).

| CART, depth ≤ 10 | ./tree --gpu-only | ./tree --hybrid | cuML | XGBoost | VRAM (GiB): ./tree, cuML, XGBoost | test accuracy: ./tree, cuML, XGBoost |
|---|--:|--:|--:|--:|--:|--:|
| SUSY | **0.082** ± 0.012 | 0.083 ± 0.011 | 0.242 ± 0.005 (3.0×) | 0.305 ± 0.008 (3.7×) | 1.1, 0.9, 1.9 | 79.01, 79.09, 79.07 |
| HIGGS | **0.141** ± 0.010 | 0.141 ± 0.010 | 0.456 ± 0.011 (3.2×) | 0.424 ± 0.014 (3.0×) | 2.8, 1.9, 2.7 | 70.52, 70.48, 70.53 |
| MNIST8M | **1.89** ± 0.095 | 1.92 ± 0.105 | 5.38 ± 0.081 (2.8×) | 6.57 ± 0.119 (3.5×) | 48.6, 24.8, 73.4 | 84.51, 84.55, 84.51 |
| ECBDL'14 15M | **2.38** ± 0.121 | 2.40 ± 0.134 | 4.52 ± 0.100 (1.9×) | 4.57 ± 0.066 (1.9×) | 72.1, 36.3, 53.7 | 98.31, 98.23, 98.30 |
| SOREL 4M | 2.49 ± 0.199 | **2.44** ± 0.206 | 4.90 ± 0.082 (2.0×) | 5.62 ± 0.077 (2.3×) | 72.5, 36.2, 53.8 | 92.57, 92.63, 92.75 |

| C4.5, depth ≤ 10 | ./tree --gpu-only | ./tree --hybrid |
|---|--:|--:|
| SUSY | 0.097 ± 0.013 | 0.093 ± 0.012 |
| HIGGS | 0.163 ± 0.012 | 0.162 ± 0.009 |
| MNIST8M | 1.93 ± 0.115 | 1.97 ± 0.115 |
| ECBDL'14 15M | 2.40 ± 0.132 | 2.46 ± 0.140 |
| SOREL 4M | 2.86 ± 0.191 | 2.84 ± 0.167 |

## `--optimized`, one thread on epyc2

| | CART | C4.5 | November (10 runs, `cluster-<data>/serial-epyc-*`) |
|---|--:|--:|--:|
| ECBDL'14 (full, from NFS) | 318.0 ± 0.4 s | 319.2 ± 1.0 s | 316 / 323 s |
| ECBDL'14 15M | 147.5 ± 0.2 s | 148.2 ± 0.4 s | 148 / 149 s |
| SOREL 4M | 177.3 ± 0.3 s | 171.8 ± 0.4 s | 177 / 173 s |

Peak RAM 226 GiB (ECBDL'14), 106 GiB (15M), 107–111 GiB (SOREL 4M). The one-thread code did not change in December: within 1% of November.

## Where the papers' numbers come from

Every cell, spread and ratio of both time tables: `paper/tools/time_table.py`.

**Short paper, Table 2** (CART, depth ≤ 10):
- Serial Baseline: `cluster-<data>/simple-epyc-<data>` (10 runs, 2026-11-10/12, code unchanged since 2026-11-02).
- Serial Optimized and Parallel CPU: HIGGS, MNIST8M, SOREL-20M the 1- and 48-thread points of `cluster-cpu-scaling/cpu-epyc-<data>/scaling.csv` (so Table 2 and Fig. 2b match); SUSY `cluster-susy/{serial,cpu}-epyc-susy`; ECBDL'14, its 15M and SOREL 4M Serial Optimized here (`serial-epyc-*`), Parallel CPU `cluster-<data>/cpu-epyc-*`.
- Parallel GPU, cuML, XGBoost: `vs-hopper-<data>` here (job 507).
- scikit-learn: `cluster-cpu-vs-others/vs-epyc-<data>` (10 runs); rpart: `cluster-cpu-vs-others/vs-epyc-{susy,higgs}` (10 runs).

**Short paper, Fig. 2a** (MNIST8M): Serial Baseline `cluster-mnist8m/simple-epyc-mnist8m`; Serial Optimized and Parallel CPU `cluster-cpu-scaling/cpu-epyc-mnist8m`; Parallel GPU, cuML, XGBoost `vs-hopper-mnist8m` here; scikit-learn `cluster-cpu-vs-others/vs-epyc-mnist8m` (`short-paper/tools/charts.py`). Fig. 2b: `cluster-cpu-scaling`.

**Main paper:** Table 1 (training time) as Table 2 above, with GPU-Only and Hybrid for CART and C4.5 from `vs-hopper-<data>` here, CHESS 1B from `cluster-chess`; the H100/A100 ratios against `cluster-<data>/gpuonly-ampere-<data>`; Table 5 (test accuracy) rpart on SUSY from `cluster-cpu-vs-others/vs-epyc-susy`; Fig. libs (HIGGS, MNIST8M) Serial Optimized and Parallel CPU from `cluster-cpu-scaling` (as Table 1; until 2026-12-19 from `cluster-cpu-vs-others`, 1–4% off Table 1), the CPU libraries from `cluster-cpu-vs-others`, the GPU tools from `vs-hopper-<data>` here (`paper/tools/charts.py`); the 10-tree comparison from `cluster-gpu-vs-others/identical-forest/{higgs,mnist8m}` (job 508) against `vs-hopper-<data>` here.

The GPU runs from before job 507 that the papers use (the A100 runs, CHESS 1B, hybrid-vs-gpu-only, cluster-profiling) were timed as the sum of their phases; their continuous training time comes from their recorded timelines (`bench/tools/continuous_train.py`, [cluster-timer-gap](../cluster-timer-gap/BENCHMARK.md)). The CPU runs keep the sum of their phases, 0.3–1 ms (at most 0.35% of a paper cell) short of the continuous interval.

## Runs and warm-up

30 runs a case with the 2 s warm-up, except (all on epyc):

| Cells | Runs | Warm-up |
|---|--:|---|
| Serial Baseline, every dataset (`cluster-<data>/simple-epyc-*`, November) | 10 | none |
| Serial Optimized on ECBDL'14, its 15M, SOREL 4M (`serial-epyc-*` here) | 10 | 2 s |
| Serial Optimized and Parallel CPU on SOREL-20M (`cluster-cpu-scaling/cpu-epyc-sorel`, 8e83e7b0) | 10 | none |
| scikit-learn: SUSY, SOREL-20M | 10 | 2 s |
| scikit-learn: HIGGS, MNIST8M (81bf6e6c) | 10 | none |
| scikit-learn: ECBDL'14 15M, SOREL 4M (ECBDL'14: some runs) | 10 | 0.25 s |
| rpart: SUSY / HIGGS | 10 | 2 s / none |
| J48 and YaDT one thread, HIGGS and MNIST8M (Fig. libs) | 10 | none |
| YaDT 48 threads (Fig. libs) | 30 | 2 s |

The shortest of the runs without the 2 s warm-up is Parallel CPU on SOREL-20M (14 s); the others take a minute or more.

The test-set benchmarks (`cluster-<data>/{gpuonly,cuda}-hopper-*`, job 341, 2026-12-16) measured the same ./tree GPU cases three days earlier; their means differ from these by up to 11% on the shortest runs (SUSY 73 against 82 ms) and up to 9% on the others (ECBDL'14 15M C4.5 `--gpu-only` 2.62 against 2.40 s, MNIST8M 2.05 against 1.89 s), most likely hopper's bimodal upload.
