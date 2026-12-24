# CPU vs others: ./tree against scikit-learn, rpart, XGBoost, Weka J48 and YaDT on HIGGS and MNIST8M

One tree per run, grown to depth ≤ 10 without pruning on every training row and feature, scored on the dataset's test set, on epyc (2× EPYC 9255, 48 cores, 512 GB DDR5-6400).

**./tree and the libraries ran in the same settings, not at the same time.** Until 2026-12-22 each `vs-epyc-<data>` was one `run.py` with ./tree and the libraries interleaved; ./tree's rows are now from a later job of its own on the same hardware (`--optimized` and `--parallel` on 38f78b59), the libraries' runs were kept: their code did not change. `--baseline`, whose code has not changed since 2026-11-02, comes from the test-set benchmarks (`cluster-<data>/simple-epyc-<data>`).

**Data:** ./tree 38f78b59, 2026-12-24 (epyc2, job 1094, [which job ran what](../tools/cluster/README.md#the-rerun-on-38f78b59-2026-12-22-to-24)), the data in `/dev/shm`, a 2 s CPU warm-up before every run: 30 runs a case, 10 for `--optimized` on MNIST8M. The libraries: 2026-11-19/20, 10 runs a case (J48 on MNIST8M, 4.7 hours a run: 3 runs from 2026-11-19/20 plus 7 from 2026-11-21/24, epyc1 jobs 674–823, the same tree, within 0.3%). HIGGS on epyc2 in two parts; MNIST8M in six parts of under 4 h each (`bench/tools/cluster/merge_parts.py`): scikit-learn and YaDT on epyc2, J48's runs on epyc1, one job each (the same hardware; `machine.json` lists the parts). `--baseline` from 2026-11-17 (HIGGS, 8fe0c73d) and 2026-11-11 (MNIST8M, f1fe270e). The libraries' runs before (HIGGS 2026-11-17, MNIST8M 2026-11-18, separate from ./tree's) are in git at 84b4c67e; they agree within 1%. rpart (now `cp=-1`) and XGBoost CPU were added on 2026-11-30/12-01 in their own jobs (epyc1 job 247: HIGGS rpart and XGBoost, ./tree dcae0de6; epyc2 job 265: MNIST8M XGBoost, 05374851; the same `run.py` settings), merged in as part p3 (HIGGS) and p14 (MNIST8M); the old rpart rows (`cp=0`, 1,181 nodes) were dropped. Additional 10-run scikit-learn 1.9.1 CART (`cart_depth10`, 1 thread, exclusive `epyc1`/`epyc2`, `--drop-cache`, fresh process per run) timings for SUSY (`vs-epyc-susy`, job 353), ECBDL'14 (`vs-epyc-ecbdl`, 5 parts × 2 reps, jobs 355 and 360–363), ECBDL'14 15M (`vs-epyc-ecbdl_15m`, 2 parts × 5 reps, jobs 364–365), SOREL-20M (`vs-epyc-sorel`, 5 parts × 2 reps, jobs 354 and 356–359), and SOREL-20M 4M (`vs-epyc-sorel_4m`, 2 parts × 5 reps, jobs 366–367) were added on 2026-12-16/18 using the same `run.py` protocol (with `/dev/shm` dataset staging where space allows and per-run CPU clock stabilization; multi-part folders merged with `merge_parts.py`). XGBoost CPU and YaDT on 48 threads (HIGGS and MNIST8M) again on 2026-12-16, 30 runs a case (epyc2 jobs 347 and 351, the data in `/dev/shm`, a 2 s CPU warm-up before every run), in place of their November rows (kept in `logs/*-replaced.jsonl`). ./tree's rows before 38f78b59 are in git at 11028a41. Every label gives its number of runs.

![./tree against scikit-learn and Weka J48, HIGGS and MNIST8M, CART and C4.5](chart.png)

```bash
bench/tools/cluster/final.sh            # queues vs-epyc-<data> on epyc2 (every library in one run.py) with all the other runs
bench/tools/.venv/bin/python bench/tools/vs_chart.py cpu     # chart.png
```

## What runs

| Bar | Command | Threads | From |
|---|---|--:|---|
| ./tree --baseline | `tree_cpu --baseline --cart -d 10` / `--c45 -d 10` | 1 | `cluster-<data>/simple-epyc-<data>` |
| ./tree --optimized | `tree_cpu --optimized ...` | 1 | `vs-epyc-<data>` here |
| ./tree --parallel | `tree_cpu --parallel --threads 48 ...` (both sockets) | 48 | `vs-epyc-<data>` here |
| scikit-learn 1.9.1 | `DecisionTreeClassifier(max_depth=10)`, gini, CART only | 1 | `vs-epyc-<data>` here |
| rpart 4.1.27 (R 4.6.1) | `rpart(method="class")`, gini, `maxdepth=10, cp=-1, minsplit=2, minbucket=1, maxcompete=0, maxsurrogate=0, xval=0`, CART only | 1 | `vs-epyc-<data>` here |
| XGBoost 3.4.1 CPU | [xgboost_fit.py](../tools/adapters/xgboost_fit.py): `tree_method=hist`, 256 bins, `reg:squarederror`, eta 1, lambda/alpha/gamma 0, `min_child_weight=1`, one round, `max_depth=10` (MNIST8M: one `multi_output_tree` on one-hot labels, `max_cached_hist_node=1024`); timed: `QuantileDMatrix` and `train`, CART only | 48 | `vs-epyc-<data>` here |
| Weka J48 3.8.7 | `-U -M 2` with the adapter's depth limit 10, C4.5 only | 1 | `vs-epyc-<data>` here |
| YaDT 2.3.0 | `dTcmd -np -m 2 -depth 10` (only pre-pruning, its own depth limit, root at depth 0), C4.5 only | 1 and 48 | `vs-epyc-<data>` here (threads 1 and 48) |

- **Protocols:** `cart_depth10` and `c45_depth10_unpruned` from [benchlib.py](../tools/benchlib.py), the same as the test-set benchmarks.
- **YaDT is not Quinlan's C4.5 on continuous features:** on HIGGS (2026-11-17, `bench/tools/cluster/plans/f25-gain.py`) C4.5 Release 8's rule (each feature's threshold by information gain with the MDL cost, features by gain ratio) puts the root at `f25 <= 1.8379` (94% / 6% of the rows): ./tree does (it matches Quinlan's binary node by node, [docs/ALGORITHMS.md](../../docs/ALGORITHMS.md)) and J48 nearly so (63.75% test accuracy, 923 nodes against 935). YaDT 2.3.0 with `-np -m 2` puts it at `f25 <= 1.0777` (72% / 28%), which is neither the gain maximum nor the gain-ratio maximum (2.19), and grows a more CART-like tree: 1,045 nodes, 70.09% test accuracy. Its times are for that tree, so YaDT is a fast parallel C4.5-family baseline, not a reference for C4.5's trees.
- **scikit-learn and rpart have no C4.5**, so they are in the CART comparison only (an entropy tree is information gain, not C4.5's gain ratio); J48 and YaDT have no CART.
- **J48 has no depth limit.** [J48Fit](../tools/adapters/J48Fit.java) adds one: `DepthLimitedTree` grows J48's own `C45PruneableClassifierTree`, and at depth 10 it makes a leaf (`NoSplit`) instead of choosing a split. `-U` turns off J48's pruning and collapsing. Weka has no CART in its core, so CART has no Weka bar.
- **Order:** the libraries of a dataset (until 2026-12-22 with ./tree) ran in one `run.py` (`--impls tree,sklearn,rpart,yadt,j48 --threads 1,all`; MNIST8M without rpart), every repetition a new shuffled order of all their cases, so slow drift spreads over every tool. 10 runs a case (until 2026-11-21 a case whose first run took over an hour stopped at 3: `run.py --long-runs`). A long run is split into parts of under 4 h, each its own `run.py` and SLURM job, merged afterwards (`merge_parts.py`, which renumbers the repetitions).
- **Nodes:** every job owns its node (`--exclusive`). The one-thread runs are pinned to the node's first CPU, memory first-touch, as ./tree's `--optimized` and `--baseline`. epyc1 and epyc2 are the same hardware (within 2%; `machine.json` records the host of every part).
- **Time:** the training time, which does not include reading the data. Every run is a fresh process that fits one tree, with no warm-up fit (the warm-up code was removed on 2026-11-16; the runs before gave Python and Java an untimed warm-up fit on 50,000 rows): a run's time is the time of running the tool once. JIT compilation inside J48's build is timed. YaDT's time is its `total time` minus its `load time` (parsing the CSV); its indexing of the data, its counterpart of ./tree's presort, is timed.
- **Memory:** the peak resident memory (RSS) right after training: loading and training.
- **rpart `cp=-1`, not 0:** with `cp=0` rpart still drops every split whose subtree does not lower the training error (complexity ≤ cp): on HIGGS a 1,181-node tree with the same predictions (70.52%) instead of the full 2,029 nodes. `cp=-1` grows the full tree, ./tree's and scikit-learn's.
- **XGBoost CPU** grows the tree that `cluster-gpu-vs-others` grows on the GPU: squared error on the labels with eta 1 and no regularisation makes the split gain proportional to the drop in Gini impurity, on the 256 bins. Its tree differs from the exact one only where the best threshold falls inside a bin (HIGGS 2,033 nodes, 70.51%; MNIST8M ./tree's 2,047 nodes, 84.51%). The adapter sets `OMP_NUM_THREADS` itself (run.py gives every process 1; with it the binning ran on one core). The default histogram cache (65,536 nodes) filled the node's 503 GB on MNIST8M (job 247, cancelled); 1,024, as the accuracy benchmark's CPU fits, changes only speed and memory. XGBoost has no footprint run (`report.md`'s RSS above the footprint is empty for it).
- **rpart cannot fit MNIST8M:** 8.1M rows × 784 features are 6.3 billion values, over 2^31 − 1. The adapter's single `readBin` overflowed R's integers first (job 383); reading in chunks (75faf449) gets past that, but `rpart()` itself then segfaults in its C code (dell2, 2026-11-18). The chart marks the bar "failed"; the adapter now stops with that reason. The chunked reader gives the same trees on covertype and HIGGS at the same speed and lowers rpart's peak on HIGGS from 10.2 to 8.8 GB (8.2 GiB, the HIGGS bar).
- **Same trees:** `run.py --hash-trees` records the SHA-256 of every ./tree tree; each label shows the tree's nodes and test accuracy, so a tool that grew a different tree shows it.

## Results

Means of the runs (runs in brackets); peak RSS after training. scikit-learn, rpart and XGBoost (CART), J48 and YaDT (C4.5).

| Dataset | Algorithm | ./tree --baseline | --optimized | --parallel 48 | Libraries | Nodes, test accuracy |
|---|---|--:|--:|--:|--:|---|
| HIGGS | CART | 237 s (10) | 7.91 s (30) | 0.304 s (30) | scikit-learn 216 s (10), 1.6 GiB; rpart 155 s (10), 8.2 GiB; XGBoost 48 threads 1.63 s (30), 2.5 GiB | 2,029 nodes, 70.52% (scikit-learn and rpart the same; XGBoost 2,033 nodes, 70.51%) |
| HIGGS | C4.5 | 259 s (10) | 7.42 s (30) | 0.335 s (30) | J48 771 s (10), 12.5 GiB; YaDT 96.5 s (10), 48 threads 19.8 s (30) | ./tree 935 nodes, 63.73%; J48 923, 63.75%; YaDT 1,045, 70.09% |
| MNIST8M | CART | 1,896 s (10) | 112 s (10) | 2.86 s (30) | scikit-learn 1,008 s (10), 24.1 GiB; rpart cannot fit it; XGBoost 48 threads 34.5 s (30), 68.8 GiB | 2,047 nodes, 84.51% (scikit-learn and XGBoost the same) |
| MNIST8M | C4.5 | 1,980 s (10) | 108 s (10) | 2.77 s (30) | J48 16,823 s (10), 81.6 GiB; YaDT 265 s (10), 48 threads 9.90 s (30) | 1,453 nodes, 74.65% (J48 and YaDT the same) |

- **Against scikit-learn (CART, the same tree):** `--optimized` is 27× faster on HIGGS and 9.0× on MNIST8M on one thread; `--parallel` 710× and 350×. `--baseline`, the textbook algorithm, is 1.1× scikit-learn's time on HIGGS and 1.9× on MNIST8M.
- **Against rpart (CART, HIGGS, the same tree):** `--optimized` 20× faster, `--parallel` 510×.
- **Against XGBoost CPU (CART, 48 threads each, binned tree):** `--parallel` is 5.4× faster on HIGGS and 12.1× on MNIST8M.
- **Against J48 (C4.5):** `--optimized` is 104× faster on HIGGS and 155× on MNIST8M; `--parallel` 2,300× and 6,100×. J48 grows the same tree on MNIST8M and a slightly different one on HIGGS (923 against 935 nodes, 63.75% against 63.73% test accuracy; the cause was not investigated).
- **Against YaDT:** on MNIST8M YaDT grows ./tree's tree; `--optimized` is 2.5× faster than YaDT on one thread and `--parallel` 3.6× faster than YaDT on 48. On HIGGS YaDT grows a different tree (above): 13× and 59×.
- **Memory:** ./tree `--optimized` needs 3.5 GiB on HIGGS and 71 GiB on MNIST8M (presorted columns), `--parallel` 5.6–5.7 and 74 GiB; scikit-learn 1.6 and 24 GiB; rpart 8.2 GiB on HIGGS; XGBoost 2.5 and 69 GiB; J48 12.5 and 82 GiB; YaDT 3.2 and 12.7 GiB (48 threads 4.8 and 19.7 GiB).

### Additional scikit-learn (and rpart) CART runs (10 reps, 1 thread, `epyc`)

| Dataset | Folder | Mean training time | Stdev | Peak RSS | Nodes, test accuracy |
|---|---|--:|--:|--:|---|
| SUSY | `vs-epyc-susy` | 86.15 s (10) | 0.06 s | 0.60 GiB | 1,959 nodes, 79.01% |
| ECBDL'14 | `vs-epyc-ecbdl` | 4,985 s (10) | 4.72 s | 76.5 GiB | 1,917 nodes, 98.30% |
| ECBDL'14 15M | `vs-epyc-ecbdl_15m` | 2,197 s (10) | 6.46 s | 36.0 GiB | 1,863 nodes, 98.24% |
| SOREL-20M | `vs-epyc-sorel` | 7,049 s (10) | 7.25 s | 113.2 GiB | 1,847 nodes, 93.15% |
| SOREL-20M 4M | `vs-epyc-sorel_4m` | 2,163 s (10) | 2.83 s | 35.8 GiB | 1,637 nodes, 92.73% |

rpart on SUSY (`cp=-1`, one thread, 10 runs, 2026-12-18, epyc2 job 423, merged into `vs-epyc-susy` as part p2): 43.2 s ± 0.46 s, 2.6 GiB, 1,959 nodes, 79.01%: the size and test accuracy of ./tree's tree, like scikit-learn's. ./tree `--optimized` takes 2.60 s on SUSY (`cluster-susy`), 17× faster.
