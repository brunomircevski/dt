# The papers' final runs (2026-12-22 to 24)

One set of runs that the papers' remaining cells come from, with the December protocol: one fresh process per run, the data staged in RAM (`/dev/shm`, freed after each run folder) and a 2 s CPU warm-up before every process ([bench/tools/README.md](../tools/README.md)). Full ECBDL'14 (75 GiB) is read from NFS: staged, its copy would add its whole size to the run's peak.

| Folder | Node, job | What | Runs |
|---|---|---|--:|
| `vs-hopper-{higgs,mnist8m,ecbdl_15m}`, `vs-hopper-{susy,sorel_4m}` | hopper (H100, GPU 2), 634 and 641 (2026-12-22) | ./tree `--gpu-only` and `--hybrid` (CART and C4.5), cuML and XGBoost (CART), one `run.py` per dataset, interleaved in a new shuffled order each repetition | 30 |
| `vs-hopper-higgs-depth30` | hopper, 634 | the same four tools, CART at depth ≤ 30 | 30 |
| `serial-epyc-ecbdl`, `serial-epyc-ecbdl_15m` | epyc2, 629 (2026-12-22) | ./tree `--optimized` (one thread), CART and C4.5 | 10 |
| `serial-epyc-sorel_4m` | epyc2, 642 | the same | 10 |
| `../cluster-cpu-vs-others/vs-epyc-susy` (part p2, merged) | epyc2, 423 (2026-12-18) | rpart (`cp=-1`) on SUSY | 10 |

Each node was reserved whole (`--exclusive`). The GPU runs follow [cluster-gpu-vs-others](../cluster-gpu-vs-others/BENCHMARK.md#the-protocol): every tool uploads through the same code (./tree's staging), its phases timed, VRAM sampled from outside and taken within its training window. ./tree is 38f78b59 (faster presort and split search, the same trees, [docs/experiments](../../docs/experiments/2026-12-presorted-joined.md)). Its training time is one continuous interval, the libraries' uploader uses ./tree's staging, XGBoost its default histogram cache. The runs replace those of 2026-12-18/19 (hopper job 507, ./tree 78835ff2; epyc2 jobs 422 and 423, 76aaaabc), in git at 11028a41; before them jobs 420–421 (./tree 76aaaabc, in git at 9ca7d60d), whose libraries had 35–40 ms more set-up. The plans came from `bench/tools/cluster/rerun.py` ([which job ran what](../tools/cluster/README.md#the-rerun-on-38f78b59-2026-12-22-to-24)).

**Checks:** every run finished `ok`; within each case every ./tree run built the same tree (`--hash-trees`), the same as in the replaced runs and in the test-set benchmarks (`cluster-<data>/gpuonly-hopper-*`, `serial-epyc-*`); test accuracies as there; the libraries' accuracies and node counts as in the replaced runs. The peak VRAM within the training window equals the whole process's for every tool. `/dev/shm` was empty after the jobs.

## GPU: ./tree against cuML and XGBoost

Mean ± standard deviation of 30 runs, seconds (× slower than `./tree --gpu-only`); the phases, the deep tree and the libraries' settings: [cluster-gpu-vs-others](../cluster-gpu-vs-others/BENCHMARK.md#all-five-datasets).

| CART, depth ≤ 10 | ./tree --gpu-only | ./tree --hybrid | cuML | XGBoost | VRAM (GiB): ./tree, cuML, XGBoost | test accuracy: ./tree, cuML, XGBoost |
|---|--:|--:|--:|--:|--:|--:|
| SUSY | **0.082** ± 0.011 | 0.084 ± 0.011 | 0.234 ± 0.026 (2.8×) | 0.300 ± 0.009 (3.6×) | 1.1, 0.9, 1.9 | 79.01, 79.09, 79.07 |
| HIGGS | 0.132 ± 0.009 | **0.131** ± 0.009 | 0.439 ± 0.013 (3.3×) | 0.422 ± 0.013 (3.2×) | 2.8, 2.0, 2.7 | 70.52, 70.48, 70.53 |
| MNIST8M | **1.49** ± 0.106 | 1.52 ± 0.119 | 5.32 ± 0.076 (3.6×) | 6.58 ± 0.108 (4.4×) | 48.4, 24.8, 73.4 | 84.51, 84.55, 84.51 |
| ECBDL'14 15M | **2.05** ± 0.122 | 2.07 ± 0.143 | 4.48 ± 0.098 (2.2×) | 4.54 ± 0.075 (2.2×) | 71.6, 36.2, 53.7 | 98.31, 98.23, 98.30 |
| SOREL 4M | 2.22 ± 0.191 | **2.14** ± 0.203 | 4.96 ± 0.101 (2.2×) | 5.70 ± 0.060 (2.6×) | 72.1, 36.3, 53.8 | 92.57, 92.63, 92.75 |

| C4.5, depth ≤ 10 | ./tree --gpu-only | ./tree --hybrid |
|---|--:|--:|
| SUSY | 0.102 ± 0.010 | 0.100 ± 0.009 |
| HIGGS | 0.163 ± 0.011 | 0.162 ± 0.010 |
| MNIST8M | 1.83 ± 0.129 | 1.82 ± 0.119 |
| ECBDL'14 15M | 2.32 ± 0.109 | 2.43 ± 0.148 |
| SOREL 4M | 2.78 ± 0.166 | 2.78 ± 0.175 |

## `--optimized`, one thread on epyc2

| | CART | C4.5 | Before: 76aaaabc, 2026-12-18 |
|---|--:|--:|--:|
| ECBDL'14 (full, from NFS) | 318.0 ± 0.5 s | 312.8 ± 1.4 s | 318.0 / 319.2 s |
| ECBDL'14 15M | 147.7 ± 0.4 s | 145.0 ± 0.4 s | 147.5 / 148.2 s |
| SOREL 4M | 177.2 ± 0.2 s | 169.0 ± 0.4 s | 177.3 / 171.8 s |

Peak RAM 226 GiB (ECBDL'14), 106 GiB (15M), 107–110 GiB (SOREL 4M). On one thread CART did not change; C4.5 is 2% faster.

## Where the papers' numbers come from

Every cell, spread and ratio of both time tables: `paper/tools/time_table.py`.

**Short paper, Table 2** (CART, depth ≤ 10):
- Serial Baseline: `cluster-<data>/simple-epyc-<data>` (10 runs, 2026-11-10/12, code unchanged since 2026-11-02).
- Serial Optimized and Parallel CPU: HIGGS, MNIST8M, SOREL-20M the 1- and 48-thread points of `cluster-cpu-scaling/cpu-epyc-<data>/scaling.csv` (so Table 2 and Fig. 2b match); SUSY `cluster-susy/{serial,cpu}-epyc-susy`; ECBDL'14, its 15M and SOREL 4M Serial Optimized here (`serial-epyc-*`), Parallel CPU `cluster-<data>/cpu-epyc-*`.
- Parallel GPU, cuML, XGBoost: `vs-hopper-<data>` here (jobs 634 and 641).
- scikit-learn: `cluster-cpu-vs-others/vs-epyc-<data>` (10 runs); rpart: `cluster-cpu-vs-others/vs-epyc-{susy,higgs}` (10 runs).

**Short paper, Fig. 2a** (MNIST8M): Serial Baseline `cluster-mnist8m/simple-epyc-mnist8m`; Serial Optimized and Parallel CPU `cluster-cpu-scaling/cpu-epyc-mnist8m`; Parallel GPU, cuML, XGBoost `vs-hopper-mnist8m` here; scikit-learn `cluster-cpu-vs-others/vs-epyc-mnist8m` (`short-paper/tools/charts.py`). Fig. 2b: `cluster-cpu-scaling`.

**Main paper:** Table 1 (training time) as Table 2 above, with GPU-Only and Hybrid for CART and C4.5 from `vs-hopper-<data>` here, CHESS 1B from `cluster-chess`; the H100/A100 ratios against `cluster-<data>/gpuonly-ampere-<data>`; Table 5 (test accuracy) rpart on SUSY from `cluster-cpu-vs-others/vs-epyc-susy`; Fig. libs (HIGGS, MNIST8M) Serial Optimized and Parallel CPU from `cluster-cpu-scaling` (as Table 1; until 2026-12-19 from `cluster-cpu-vs-others`, 1–4% off Table 1), the CPU libraries from `cluster-cpu-vs-others`, the GPU tools from `vs-hopper-<data>` here (`paper/tools/charts.py`); the 10-tree comparison from `cluster-gpu-vs-others/identical-forest/{higgs,mnist8m}` (job 508) against `vs-hopper-<data>` here.

Every ./tree time but Serial Baseline's is the continuous training interval ([cluster-timer-gap](../cluster-timer-gap/BENCHMARK.md)), measured by the timer itself. Serial Baseline's runs (November) are the sum of its phases, which is under 1 ms less.

## Runs and warm-up

30 runs a case with the 2 s warm-up, except (all on epyc):

| Cells | Runs | Warm-up |
|---|--:|---|
| Serial Baseline, every dataset (`cluster-<data>/simple-epyc-*`, November) | 10 | none |
| Serial Optimized on ECBDL'14, its 15M, SOREL 4M (`serial-epyc-*` here) | 10 | 2 s |
| Serial Optimized and Parallel CPU on SOREL-20M (`cluster-cpu-scaling/cpu-epyc-sorel`) | 10 | 2 s |
| scikit-learn: SUSY, SOREL-20M | 10 | 2 s |
| scikit-learn: HIGGS, MNIST8M (81bf6e6c) | 10 | none |
| scikit-learn: ECBDL'14 15M, SOREL 4M (ECBDL'14: some runs) | 10 | 0.25 s |
| rpart: SUSY / HIGGS | 10 | 2 s / none |
| J48 and YaDT one thread, HIGGS and MNIST8M (Fig. libs) | 10 | none |
| YaDT 48 threads (Fig. libs) | 30 | 2 s |

The runs without the 2 s warm-up take 70 s or more.

The test-set benchmarks (`cluster-<data>/{gpuonly,cuda}-hopper-*`, jobs 641 and 655, 2026-12-22/23) measured the same ./tree GPU cases again; their means differ from these by up to 10% (ECBDL'14 15M C4.5 `--gpu-only` 2.56 against 2.32 s), most likely hopper's bimodal upload.
