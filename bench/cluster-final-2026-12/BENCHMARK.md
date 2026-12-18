# The papers' final runs (2026-12-18)

One set of runs that the papers' remaining cells come from, on ./tree 76aaaabc (the code of every other December run), with the December protocol: one fresh process per run, the data staged in RAM (`/dev/shm`, freed after each run folder) and a 2 s CPU warm-up before every process ([bench/tools/README.md](../tools/README.md)). Full ECBDL'14 (75 GiB) is read from NFS: staged, its copy would add its whole size to the run's peak.

| Folder | Node, job | What | Runs |
|---|---|---|--:|
| `vs-hopper-{susy,higgs,mnist8m,ecbdl_15m}` | hopper (H100, GPU 2), 420 | ./tree `--gpu-only` and `--hybrid` (CART and C4.5), cuML and XGBoost (CART), one `run.py` per dataset, interleaved in a new shuffled order each repetition | 30 |
| `vs-hopper-sorel_4m` | hopper, 421 | the same | 30 |
| `serial-epyc-ecbdl` | epyc2, 422 | ./tree `--optimized` (one thread), CART and C4.5 | 10 |
| `serial-epyc-{ecbdl_15m,sorel_4m}` | epyc2, 423 | the same | 10 |
| `../cluster-cpu-vs-others/vs-epyc-susy` (part p2, merged) | epyc2, 423 | rpart (`cp=-1`) on SUSY | 10 |

Each node was reserved whole (`--exclusive`). The GPU runs follow [cluster-gpu-vs-others](../cluster-gpu-vs-others/BENCHMARK.md#the-protocol): every tool uploads through the same code, its phases timed, VRAM sampled from outside. Plans: `bench/tools/cluster/plans/final-2026-12-*.txt` (git-ignored), e.g. `- cluster-final-2026-12 vs-hopper-susy susy tree_gpu_only,tree_cuda,cuml,xgboost 30 cart_depth10,c45_depth10_unpruned all 14400 ACCURACY=--test-accuracy,RUN_EXTRA=--hash-trees`, submitted with `bench/tools/cluster/batch.sh` and `TREE_GIT_DESCRIBE` set.

**Checks:** every run finished `ok`; within each case every ./tree run built the same tree (`--hash-trees`), and the same as in the test-set benchmarks (`cluster-<data>/gpuonly-hopper-*`, `serial-epyc-*`); test accuracies as there. `/dev/shm` was empty after the jobs on both nodes.

## GPU: ./tree against cuML and XGBoost

Mean ± standard deviation of 30 runs, seconds (× slower than `./tree --gpu-only`):

| CART, depth ≤ 10 | ./tree --gpu-only | ./tree --hybrid | cuML | XGBoost | VRAM (GiB): ./tree, cuML, XGBoost | test accuracy: ./tree, cuML, XGBoost |
|---|--:|--:|--:|--:|--:|--:|
| SUSY | **0.081** ± 0.011 | 0.082 ± 0.011 | 0.279 ± 0.016 (3.5×) | 0.331 ± 0.010 (4.1×) | 1.1, 1.1, 1.9 | 79.01, 79.09, 79.07 |
| HIGGS | **0.137** ± 0.012 | 0.140 ± 0.012 | 0.513 ± 0.047 (3.7×) | 0.457 ± 0.017 (3.3×) | 2.8, 2.0, 2.7 | 70.52, 70.48, 70.53 |
| MNIST8M | **1.89** ± 0.089 | 1.92 ± 0.101 | 5.36 ± 0.102 (2.8×) | 7.35 ± 0.110 (3.9×) | 48.6, 24.7, 67.0 | 84.51, 84.55, 84.51 |
| ECBDL'14 15M | **2.41** ± 0.129 | 2.42 ± 0.130 | 4.65 ± 0.106 (1.9×) | 4.67 ± 0.078 (1.9×) | 72.1, 36.2, 53.7 | 98.31, 98.23, 98.30 |
| SOREL 4M | **2.50** ± 0.214 | 2.46 ± 0.202 | 5.08 ± 0.086 (2.0×) | 5.76 ± 0.078 (2.3×) | 72.5, 36.2, 53.8 | 92.57, 92.63, 92.75 |

| C4.5, depth ≤ 10 | ./tree --gpu-only | ./tree --hybrid |
|---|--:|--:|
| SUSY | 0.091 ± 0.013 | 0.089 ± 0.011 |
| HIGGS | 0.161 ± 0.011 | 0.162 ± 0.010 |
| MNIST8M | 1.91 ± 0.107 | 1.92 ± 0.120 |
| ECBDL'14 15M | 2.40 ± 0.129 | 2.48 ± 0.134 |
| SOREL 4M | 2.84 ± 0.179 | 2.86 ± 0.144 |

## `--optimized`, one thread on epyc2

| | CART | C4.5 | November (10 runs, `cluster-<data>/serial-epyc-*`) |
|---|--:|--:|--:|
| ECBDL'14 (full, from NFS) | 318.0 ± 0.4 s | 319.2 ± 1.0 s | 316 / 323 s |
| ECBDL'14 15M | 147.5 ± 0.2 s | 148.2 ± 0.4 s | 148 / 149 s |
| SOREL 4M | 177.3 ± 0.3 s | 171.8 ± 0.4 s | 177 / 173 s |

Peak RAM 226 GiB (ECBDL'14), 106 GiB (15M), 107–111 GiB (SOREL 4M). The one-thread code did not change in December: within 1% of November.

## Where the papers' numbers come from

**Short paper, Table 2** (CART, depth ≤ 10):
- Serial Baseline: `cluster-<data>/simple-epyc-<data>` (10 runs, 2026-11-10/12, code unchanged since 2026-11-02).
- Serial Optimized and Parallel CPU: HIGGS, MNIST8M, SOREL-20M the 1- and 48-thread points of `cluster-cpu-scaling/cpu-epyc-<data>/scaling.csv` (so Table 2 and Fig. 2b match); SUSY `cluster-susy/{serial,cpu}-epyc-susy`; ECBDL'14, its 15M and SOREL 4M Serial Optimized here (`serial-epyc-*`), Parallel CPU `cluster-<data>/cpu-epyc-*`.
- Parallel GPU, cuML, XGBoost: `vs-hopper-<data>` here.
- scikit-learn: `cluster-cpu-vs-others/vs-epyc-<data>` (10 runs).

**Short paper, Fig. 2a** (MNIST8M): Serial Baseline `cluster-mnist8m/simple-epyc-mnist8m`; Serial Optimized and Parallel CPU `cluster-cpu-scaling/cpu-epyc-mnist8m`; Parallel GPU, cuML, XGBoost `vs-hopper-mnist8m` here; scikit-learn `cluster-cpu-vs-others/vs-epyc-mnist8m` (`short-paper/tools/charts.py`). Fig. 2b: `cluster-cpu-scaling`.

**Main paper:** Table 1 (training time) as Table 2 above, with GPU-Only and Hybrid for CART and C4.5 from `vs-hopper-<data>` here, CHESS 1B from `cluster-chess`; Table 5 (test accuracy) rpart on SUSY from `cluster-cpu-vs-others/vs-epyc-susy`; Fig. libs (HIGGS, MNIST8M) the CPU tools from `cluster-cpu-vs-others`, the GPU tools from `vs-hopper-<data>` here (`paper/tools/charts.py`).

The test-set benchmarks (`cluster-<data>/{gpuonly,cuda}-hopper-*`, job 341, 2026-12-16) and `cluster-gpu-vs-others/one-tree` (the same job) measured the same GPU cases two days earlier; their means differ from these by up to 12% on the shortest runs (SUSY 72 against 81 ms) and up to 8% on the others (MNIST8M `--gpu-only` 2.05 against 1.89 s), most likely hopper's bimodal upload.
