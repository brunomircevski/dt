# Decision trees: CART and C4.5 on CPU and GPU

Grows **CART** and **C4.5** decision trees on numeric data with five
interchangeable backends, the paper's five implementations, that produce the
*same* tree (byte for byte):

| Backend (paper) | Flag | How |
|-----------------|------|-----|
| Serial Baseline | `--baseline` | One thread, the textbook algorithm with no optimizations: the reference to compare the others against. |
| Serial Optimized | `--optimized` | One thread, the optimized algorithm (presorted columns). |
| Parallel CPU | `--parallel` | Thread pool: features of a big node in parallel, subtrees as tasks. The default. |
| GPU-Only | `--gpu-only` | The GPU grows every node level by level; the CPU threads feed it and prune. |
| Hybrid | `--hybrid` | The GPU grows the large nodes level by level; small subtrees go to the CPU pool. |

* [docs/ALGORITHMS.md](docs/ALGORITHMS.md) — what exactly CART and C4.5 do
  here and how it was verified against scikit-learn and Quinlan's C4.5.
* [docs/CPU.md](docs/CPU.md) — presorted columns and the CPU builder.
* [docs/CUDA.md](docs/CUDA.md) — the GPU builder, kernel by kernel.
* [docs/SIMPLE.md](docs/SIMPLE.md) — every difference between `--baseline`
  and `--optimized`, and why the tree is the same.
* [docs/GPU-LIBRARIES.md](docs/GPU-LIBRARIES.md) — how `--gpu-only` and `--hybrid`
  are compared with cuML and XGBoost: what is timed, fairness, caveats.
* [bench/tools/README.md](bench/tools/README.md) — CPU benchmark against scikit-learn,
  rpart, Weka J48 and YaDT (time and memory).
* [docs/PERFORMANCE.md](docs/PERFORMANCE.md) — timings of the serial,
  multicore and GPU backends before and after the latest optimizations.

## Build

```bash
make          # ./tree      (CPU + CUDA; nvcc in /opt/cuda/bin, override with NVCC=..., CUDA_LIB=...)
make cpu      # ./tree_cpu  (no CUDA needed; --gpu-only and --hybrid are unavailable)
```

`make` compiles the kernels for the GPU of the build machine. For other GPUs
(e.g. a cluster with A100 and H100):

```bash
make CUDA_ARCH="-gencode arch=compute_80,code=sm_80 -gencode arch=compute_90,code=sm_90"
```

## Run

```bash
./tree tests/data/iris.csv                           # smoke test: CART, multicore, unpruned
./tree datasets/covertype.csv                        # CART (Gini), grown to pure leaves, no pruning
./tree --prune 1e-5 datasets/covertype.csv           # CART with cost-complexity pruning, alpha 1e-5
./tree --c45 --prune 0.25 datasets/covertype.csv     # C4.5 as in Quinlan's c4.5: -m 2, CF 0.25
./tree --c45 --test-last 500000 datasets/higgs.csv   # official split: the last 500k rows are the test set
./tree --c45 --test test.csv train.csv               # test set in its own CSV (same header)
./tree --c45 --test bench/tools/data/higgs/test.f32 bench/tools/data/higgs/train.f32  # binary input
./tree --c45 --hybrid --holdout 0.2 datasets/higgs.csv  # GPU + CPU; a random 20% of the rows as the test set
./tree --help
```

`datasets/` is not in the repository (the examples below use CSVs you put
there); `tests/data/` has three small ones.

The CSV needs a header; the last column is the class, a first column called
`Id` is ignored, every other column must be numeric.

A path ending in `.f32` is read as a binary dataset instead, the format
`bench/tools/prepare.py` writes (and the Python baselines read): `X.f32` holds the
features as row-major little-endian float32, `X.y.i32` the class index of
each row as little-endian int32, and `meta.json` in the same folder the
names (`csv_features` and `csv_classes` when the dataset's CSV uses names
of its own, else `features` and `classes`, the features quoted as in the
header Arrow writes: `"f0"`). It gives exactly the tree its CSV gives (the
same float32 values, feature names and class names) and, with nothing to
parse, loads 3-5 times faster from the page cache (from a network file system
the bytes decide: a dataset of small integers, such as MNIST8M, has a smaller
CSV).

The dataset is required. Without other flags `./tree` grows an unpruned CART
tree with `--parallel`. The algorithms follow the published ones: CART as
described by Breiman et al. (1984) and C4.5 as in Quinlan's program
(Release 8). Defaults live in `src/core/options.h`.

### Options

A flag that the chosen backend would ignore (`--handoff-rows` without
`--hybrid`) or that contradicts another one (two backends, `--cart` with
`--c45`) is an error.

**Backend and algorithm**

| Flag | Default | Meaning |
|------|---------|---------|
| `--baseline` / `--optimized` / `--parallel` / `--gpu-only` / `--hybrid` | `--parallel` | Where the tree is grown (see the table at the top). All five grow the same tree. |
| `--cart` / `--c45` | `--cart` | Algorithm. |
| `--threads N` | 0 = every CPU it may run on (all cores, or those `taskset`/`numactl` allow) | CPU threads for `--parallel`, the CPU side of `--gpu-only` and `--hybrid`, loading and evaluation. |

**Pre-pruning** (stop growing early; the same two rules for both algorithms)

| Flag | Default | Meaning |
|------|---------|---------|
| `-d N`, `--max-depth N` | -1 = unlimited | Nodes at depth N become leaves. |
| `--min-leaf N` | CART 1, C4.5 2 | A split is only allowed if both children keep at least N rows. For C4.5 this is the c4.5 program's `-m`; C4.5 also raises the limit by itself on big nodes (to 10% of the average class size, at most 25), as the original does. |

**Post-pruning** (grow the full tree, then cut branches back; off by default)

| Flag | Default | Meaning |
|------|---------|---------|
| `--prune X` | off | Prune the grown tree. X is the algorithm's one pruning parameter: CART's alpha, C4.5's confidence factor (see below). |

**Test set** (at most one of the three; without one, only the training accuracy is reported)

| Flag | Default | Meaning |
|------|---------|---------|
| `--test FILE` | off | The test set is another CSV or `.f32` file with the same features in the same order (a CSV: the same header, label last); the two files may differ in format. A class the training file lacks is reported, and its rows count as misclassified. |
| `--test-last N` | 0 | The last N rows of the file are the test set, the others the training set (both in file order): the published split of HIGGS and SUSY is `--test-last 500000` on `datasets/higgs.csv` and `datasets/supersymmetry.csv`. |
| `--holdout F` | 0 | Put a random fraction F of the rows aside, train on the rest and report the accuracy on the put-aside rows. Tested once, on one split. |
| `--seed N` | 1 | Random seed for `--holdout`. The same seed gives the same split on every machine and backend; change it to see how much the result depends on the split. |

**Other**

| Flag | Default | Meaning |
|------|---------|---------|
| `--rows N` | all | Use only the first N rows of the dataset file (an error if it has fewer). Only those rows are read, so a dataset's first N rows need no file of their own (the benchmark's `sorel_4m`, `ecbdl_15m`, `chess_500m`). `--test-last` and `--holdout` then split these N rows. |
| `--repeat N` | 0 | Train N trees in a row on the data loaded once, printing each one's training time and Unix start and end (`repeat i/N: train X ms, unix START END`; the window ends when training ends, before the memory is freed). With N > 1 every tree is trained in a forked child process, so each one runs as a single run's tree would; the last tree is evaluated. Not with `--profile`. For energy measurements ([bench/cluster-power](bench/cluster-power/BENCHMARK.md)). |
| `--repeat-warmup S` | 0 | With `--repeat`: each tree's child keeps its threads busy for S seconds before its timer starts, as a single run's CSV load does, so an idle socket's power state does not slow the tree (the energy benchmark uses 2 to 15 s). |
| `--dump FILE` | off | Write the tree as text. |
| `--profile FILE` | off | Write where the training time goes as JSON: the training thread's phases, every thread's time per kind of work (sweep, partition, waiting, ...) with a 5 ms timeline, and every GPU kernel and copy (`--gpu-only`, `--hybrid`). Its cost was within −1.5% to +2.0% of the run time; `bench/tools/profile_chart.py` draws it. |

**CART post-pruning** (splits always use the Gini index, as in Breiman et al.)

| Flag | Common value | Meaning |
|------|--------------|---------|
| `--prune X` | 0.00001 (the benchmarks' alpha) | Cost-complexity pruning with this fixed alpha (>= 0) (one tree on all rows, as with scikit-learn's `ccp_alpha` and rpart's `cp`, but not the same numbers: alpha here weighs the misclassification rate as in Breiman et al., `ccp_alpha` the Gini impurity, and `cp` = alpha / root error rate). Larger prunes more: each leaf must classify about X × rows more training rows correctly to be kept (covertype: `1e-6` 44k nodes, `1e-5` 10k, `1e-4` 0.9k, `1e-3` 37). |

**C4.5 post-pruning**

| Flag | Common value | Meaning |
|------|--------------|---------|
| `--prune X` | 0.25 (the c4.5 program's default `-c 25`) | Error-based pruning with this confidence factor, in (0, 1); smaller prunes more. |

Subtree raising is always on, as in the original program. Without `--prune`,
C4.5 still collapses splits that do not reduce the training errors (as the
c4.5 program's unpruned tree does).

**Performance tuning** (the tree does not change; only the speed)

| Flag | Default | Meaning |
|------|---------|---------|
| `--handoff-rows N` | 10 × features, between 1024 and 16384; with a depth limit D at most 2^D and 4096 | `--hybrid` only: nodes with fewer rows are handed off to the CPU pool, which finishes their subtrees while the GPU grows the big ones. (`--gpu-only` hands nothing off: the CPU threads only count the classes, stage the copies to and from the GPU and run C4.5's pruning.) |

The best values depend on the hardware and the data (`docs/CPU.md`,
`docs/CUDA.md` explain what each threshold does). The defaults were tuned on
48-core servers and an H100 with HIGGS (10.5M rows) and airline (115M rows); what changed is in
[docs/PERFORMANCE.md](docs/PERFORMANCE.md).

### CART's pruning strength

A grown CART tree fits the training data too closely, so CART prunes it.
Pruning has one parameter, alpha: the higher it is, the smaller the tree.
`./tree` grows one tree on all training rows and prunes it at a fixed alpha
(`--prune X`; the benchmarks use 0.00001), as scikit-learn and rpart do. These are the
same steps as C4.5 (grow one tree, prune it), so the timings compare directly.
Breiman et al. also describe choosing alpha by cross-validation; that is left
to the caller (run `./tree` with several `--prune` values and a test set).

On covertype and SUSY with `--holdout 0.2` (the accuracy is on rows used for
neither growing nor pruning; `--parallel`, 28 threads, i7-14700KF):

| Run | Nodes | Test accuracy | train total |
|-----|------:|--------------:|------------:|
| covertype CART (unpruned) | 48,089 | 93.85% | 0.14 s |
| covertype CART `--prune 1e-4` | 987 | 81.52% | 0.14 s |
| covertype CART `--prune 1e-5` | 9,721 | 91.61% | 0.14 s |
| covertype C4.5 `--prune 0.25` | 26,631 | 94.20% | 0.29 s |
| SUSY CART (unpruned) | 1,063,237 | 71.64% | 0.89 s |
| SUSY CART `--prune 1e-4` | 101 | 78.79% | 0.87 s |
| SUSY CART `--prune 1e-5` | 769 | 79.58% | 0.89 s |
| SUSY C4.5 `--prune 0.25` | 13,889 | 79.63% | 1.03 s |

### Timings

Every run prints:

| Line | What it measures |
|------|------------------|
| `load` | Reading the CSV or `.f32` file (not part of training). |
| `gpu setup` | `--gpu-only`, `--hybrid`: allocating and uploading to the GPU. |
| `presort` | Sorting every feature column once (needed by all backends). |
| `build` | Growing the tree. |
| `prune` | Pruning. CART: cost-complexity pruning at the fixed alpha. C4.5: its threshold and collapse passes and error-based pruning. |
| `train total` | Sum of the training lines above. |
| `evaluate` | Computing the accuracies (not part of training). |

### Comparing CART and C4.5 timings

Both algorithms do the same steps: presort, grow one tree on all rows, prune
it. `train total` and each line can be compared directly.

## Tests and benchmarks

```bash
make test                     # every backend must grow the verified trees in tests/golden/
TREE_BIN=./tree_cpu tests/check.sh
python3 tools/compare_reference.py cart datasets/diabetes.csv           # vs scikit-learn
python3 tools/compare_reference.py c45 datasets/diabetes.csv --c45 PATH # vs original c4.5
bench/tools/setup.sh && bench/tools/.venv/bin/python bench/tools/run.py --dry-run          # CPU benchmark (bench/tools/README.md)
```

`tests/golden/` holds the trees of the version that was checked node by node
against scikit-learn and Quinlan's C4.5 (iris, diabetes and `zero_gain`, a
covertype node C4.5 must not split, are in `tests/data/`; covertype and SUSY
samples are used when `datasets/` has them).

The original C4.5 (Release 8) source is available from Ross Quinlan's site
(`http://www.rulequest.com/Personal/c4.5r8.tar.gz`). With a modern gcc, build
it from `R8/Src` with the standard headers forced in (the K&R code relies on
implicit declarations, which silently breaks `atof` and `-c`):

```bash
gcc -std=gnu89 -O2 -w -fcommon -Dcfree=free -include stdlib.h -include math.h -include string.h -include stdio.h -o c4.5 c4.5.c besttree.c build.c info.c discr.c contin.c subset.c prune.c stats.c st-thresh.c classify.c confmat.c sort.c getnames.c getdata.c trees.c getopt.c header.c -lm
```

c4.5 keeps the file stem of `-f` in a 100-character buffer: run it from the
data's directory with a short stem (a longer one ends in "stack smashing
detected" and an incomplete `.tree` file).

## Code map

| Path | Role |
|------|------|
| `src/app/main.cpp` | Command line: load the data and the test set, train, report. |
| `src/app/trainer.*` | Puts it together: backend, growing, post-processing. |
| `src/app/repeat.*` | `--repeat`: one tree per forked child, for energy measurements. |
| `src/core/options.*` | All settings, grouped by algorithm and backend. |
| `src/core/dataset.*` | Column-major dataset, parallel CSV and `.f32` loaders. |
| `src/core/json.*` | The little JSON reader for a `.f32` dataset's `meta.json`. |
| `src/core/tree.*` | The tree (flat arrays in preorder), prediction, printing. |
| `src/core/memory.cpp` | Large blocks on 2 MiB transparent huge pages (replaces global `operator new`). |
| `src/core/trace.*`, `nvtx.h` | `--profile`: where the training time goes; NVTX ranges (`make NVTX=1`). |
| `src/core/thread_pool.*` | Work queue with deadlock-free nested `parallelFor`. |
| `src/algo/split_math.h` | Impurity / gain / tie rules shared by CPU and GPU. |
| `src/algo/split_rules.*` | CART vs C4.5: stopping, minimum child size, feature choice. |
| `src/algo/cart_pruning.*` | Cost-complexity pruning at a fixed alpha. |
| `src/algo/c45_pruning.*` | C4.5 collapse, training-value thresholds, error-based pruning. |
| `src/build/grower.h` | Backend interface: grow the tree of the training rows. |
| `src/build/presort.*` | Radix presort of the feature columns. |
| `src/build/cpu_builder.*`, `cpu_grower.cpp` | CPU tree growing (serial and parallel): split, partition. |
| `src/build/cpu_sweep.*` | The threshold sweeps of the CPU builder. |
| `src/build/simple_grower.cpp` | Textbook tree growing without optimizations (`--baseline`). |
| `src/build/gpu_grower.cu` | GPU tree growing (host side), with `gpu_kernels.cuh` (the kernels) and `gpu_host.cuh` (device memory, staging, kernel timing). |
| `src/build/gpu_grower_stub.cpp` | Stands in for the GPU grower in `./tree_cpu`. |
| `src/build/node_store.*` | Thread-safe node storage used while growing. |
| `tests/`, `bench/`, `tools/` | Golden-tree tests, CPU benchmark and reference comparison. |
