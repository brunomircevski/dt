# GPU vs others: ./tree against cuML and XGBoost on the H100 (CART)

Training time of one depth-limited CART tree (depth ≤ 10, and on HIGGS also depth ≤ 30; no pruning, every training row and feature) per fresh process, on hopper's H100 PCIe 80 GB (GPU 2) with every CPU of the node: ./tree `--gpu-only` and `--hybrid` (exact: every distinct value is a candidate split), cuML (128 quantile bins) and XGBoost (256 bins). The trees are comparable, not identical. The four tools run in one `bench/tools/run.py` per dataset, their runs interleaved in a new shuffled order each repetition; every run is a fresh process that trains exactly one tree (no warm-up fit; since 2026-12-16 the data staged in `/dev/shm` and a 2 s CPU warm-up before every process), so this is cold, one-tree latency, not the time per tree of repeated training. Every tool uploads its data through the same code, pinned to the GPU's NUMA node. Every run records a timeline: when each phase of its timed training started and ended.

**Data (2026-12-16, hopper job 341, 30 runs a case, ./tree at 76aaaabc, the libraries unchanged):** `one-tree/vs-hopper-{higgs,mnist8m,higgs-depth30}`, the protocol below. **The papers' numbers** come from a second set of runs of the same protocol on all five GPU datasets, CART and (for ./tree) C4.5: [cluster-final-2026-12](../cluster-final-2026-12/BENCHMARK.md) (2026-12-18, jobs 420–421); [below](#all-five-datasets-2026-12-18). **`--hybrid`** at the hand-off size measured best for hopper, dataset and depth limit (`bench/tools/handoff/handoff_rows.json`, run.py's default): 512 rows on HIGGS at depth ≤ 10 and ≤ 30, 2,048 on MNIST8M. Since 1f68e858 (proposal 5) its hand-off buffers share the upload block, so its set-up is `--gpu-only`'s. The runs of 2026-11-30 (jobs 240 and 248, 10 and 20 runs, ./tree 6febb630; the libraries' RAM since then counts their data once) are in git at bc69f7ed; job 789 of 2026-11-23 at dcae0de6; jobs 397 and 410 of 2026-11-18 at 2c9ff876. The earlier protocol (each library uploading in its own way, a warm variant, forests of 10, the A100 node) is in git history up to 8ba60fae.

![One CART tree per fresh process on the H100: each tool's phases, ./tree, cuML and XGBoost, HIGGS and MNIST8M at depth ≤ 10, HIGGS at depth ≤ 30](chart.png)

```bash
bench/tools/cluster/final.sh -k gpulibs   # queues the runs on hopper (needs ~/gpu-dt-bench/venv and bench/tools/.tools/libuploader.so)
bench/tools/cluster/charts.sh             # among them gpu_steps_chart.py: chart.png, summary.csv
```

## Results

**The totals are the comparison.** Mean of 30 runs, in seconds (× slower than `./tree --gpu-only`; ± standard deviation):

| | ./tree --gpu-only (exact) | ./tree --hybrid (exact) | cuML 26.10 (128 bins) | XGBoost 3.4.1 (256 bins) |
|---|--:|--:|--:|--:|
| HIGGS | **0.136** ± 0.011 | 0.137 ± 0.011 | 0.599 ± 0.065 (4.4×) | 0.477 ± 0.027 (3.5×) |
| MNIST8M | **1.851** ± 0.054 | 1.859 ± 0.063 | 5.459 ± 0.125 (2.9×) | 7.419 ± 0.105 (4.0×) |
| test accuracy, nodes, VRAM, RAM: HIGGS | 70.52%, 2,029, 2.8 GiB, 1.5 GiB | 70.52%, 2,029, 3.3 GiB, 1.5 GiB | 70.48%, 2,039, 1.9 GiB, 2.2 GiB | 70.53%, 2,031, 2.7 GiB, 2.0 GiB |
| MNIST8M | 84.51%, 2,047, 49 GiB, 24.1 GiB | 84.51%, 2,047, 49 GiB, 24.0 GiB | 84.55%, 2,047, 25 GiB, 24.7 GiB | 84.51%, 2,047, 67 GiB, 25.4 GiB |

**The phases explain the totals; they are not equal components.** Each tool's phases have its own boundaries: ./tree allocates all its device memory in its set-up and presorts in its prepare phase, the libraries allocate theirs inside their later phases, and cuML computes its bins inside its build. Each recorded section from its start to its end, in milliseconds since the timer started; sections that overlap ran at the same time (`summary.csv` has every section):

| HIGGS | ./tree --gpu-only | ./tree --hybrid | cuML | XGBoost |
|---|--:|--:|--:|--:|
| staging buffers, copy threads | 0–18 | 0–18 | 0–57 | 0–52 |
| device memory | 18–24 | 18–24 | | |
| upload | 24–52 | 24–52 | 57–106 | 52–85 |
| presort (GPU kernels) | 28–52 | 28–52 | | |
| x·log x table, its copy | 52–53, 53–75 | 52–53, 53–77 | | |
| input checks / quantile binning | | | 106–292 | 85–228 |
| build | 76–137 | 77–138 | 292–599 | 228–477 |
| CPU build (subtrees) | | 123–137 | | |

| MNIST8M | ./tree --gpu-only | ./tree --hybrid | cuML | XGBoost |
|---|--:|--:|--:|--:|
| staging buffers, copy threads | 0–17 | 0–17 | 0–58 | 0–52 |
| device memory | 17–23 | 17–23 | | |
| upload | 23–505 | 23–515 | 58–659 | 52–573 |
| presort (GPU kernels) | 26–506 | 26–516 | | |
| x·log x table, its copy | 505–506, 506–519 | 515–515, 515–530 | | |
| input checks / quantile binning | | | 659–883 | 573–2,909 |
| build | 519–1,851 | 530–1,859 | 883–5,450 | 2,909–7,416 |
| CPU build (subtrees) | | 1,445–1,811 | | |

**The chart** draws the same phase names for every tool, each with that tool's boundaries: set-up, upload, prepare, build; `--hybrid` also its CPU build. ./tree's sections are merged into them: set-up = staging buffers + device memory; prepare = the presort + the x·log x table and its copy (and the presort's finish). A phase in pieces that do not touch would be drawn in pieces, labelled with their sum. The depth ≤ 30 panel's axis skips the stretches where nothing ends (// on the axis, ··· in the bars that cross them): 0–1.1 s at full scale, then short windows around cuML's end (4.3 s) and XGBoost's (24.1 s).

- **Totals:** `./tree --gpu-only` trains its exact tree 2.9–4.4× faster than cuML and 3.5–4.0× faster than XGBoost, from the same host data through the same upload (on all five datasets of [cluster-final-2026-12](../cluster-final-2026-12/BENCHMARK.md): 1.9–3.9×).
- **Where the time goes:** most of the libraries' time is in their build (cuML 307 ms and 4.57 s, XGBoost 249 ms and 4.51 s, against ./tree's 61 ms and 1.33 s) and in XGBoost's binning. These phases are not like for like: cuML's build also allocates its working memory, and ./tree's build starts from columns already presorted.
- **./tree's set-up is the shortest:** 18 ms of staging buffers and copy threads against the libraries' 52–58 ms (the same uploader, called through `ctypes` from Python), then 6 ms of device memory.
- **The presort hides inside the upload:** its first kernel starts 3–4 ms after the upload starts (the first attribute has to arrive), and its last one ends within 1 ms of the upload's end. On MNIST8M ./tree's upload takes 0.48–0.49 s (52 GB/s for the 25.4 GB) against the libraries' 0.52–0.60 s. Without the overlap the presort would come after the upload.
- **The x·log x table's copy costs 13–24 ms** (16% of HIGGS `--gpu-only`), computing it about 1 ms: a 512 KB `cudaMemcpyAsync` from pageable memory, which the host waits for. Small enough to leave as it is.
- **--hybrid against --gpu-only:** the same set-up and upload (since 1f68e858), and at depth 10 the same total within 1%. Its CPU build runs during the last levels (HIGGS for 14 ms, MNIST8M for 366 ms) and ends before the GPU build does: at depth 10 it gains nothing on these datasets.
- **cuML's prepare (186–224 ms)** is its input checks: the NaN/inf scan, the classes and the lazy loading of the kernels it uses. Its binning is inside its build: `nsys` shows that cuML computes its 128 quantiles from a row sample in about 0.2 ms of GPU time, and 98% of its build's GPU time is `buildHistogramsKernel`.
- **XGBoost's prepare is its quantile binning** (`QuantileDMatrix`, then freeing the raw device copy): 143 ms on HIGGS, 2.34 s on MNIST8M (784 attributes).
- **Similar trees, not identical:** XGBoost's tree on MNIST8M is ./tree's tree (2,047 nodes, the same test accuracy); cuML's has the same size. On HIGGS the libraries' trees differ in a few nodes because of their bins (2,039 and 2,031 against 2,029). Test accuracy is within 0.05 points.
- **VRAM:** ./tree keeps presorted 8-byte entries for every value (49 GiB on MNIST8M). cuML keeps its bins and needs half as much. XGBoost needs the most (67 GiB) for its multi-output histograms (10 classes × 784 attributes × 256 bins per node), even with its histogram cache limited to 128 nodes.
- **RAM:** every tool holds the training data once, float32 column-major (MNIST8M 25.4 GB, 23.7 GiB): there ./tree needs 24.0–24.1 GiB, cuML 24.7 GiB and XGBoost 25.4 GiB; on HIGGS ./tree 1.5 GiB, the libraries 2.0–2.2 GiB. Until 6febb630 the libraries' numbers counted the data twice (47.4 GiB on MNIST8M).

## All five datasets (2026-12-18)

The papers' GPU numbers: [cluster-final-2026-12](../cluster-final-2026-12/BENCHMARK.md), the same protocol on hopper's H100 (jobs 420–421, ./tree 76aaaabc, 30 runs a case), one `run.py` per dataset with ./tree `--gpu-only` and `--hybrid` (CART and C4.5) and cuML and XGBoost (CART). Mean ± standard deviation in seconds (× slower than `./tree --gpu-only`):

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

- **./tree `--gpu-only` is 1.9–4.1× faster than cuML and XGBoost** on every dataset: 3.3–4.1× on SUSY and HIGGS, 2.8–3.9× on MNIST8M, 1.9–2.3× on ECBDL'14 15M and SOREL 4M (35 GiB of data each). `--hybrid` is within 3% of `--gpu-only` at depth 10.
- **The runs spread** up to 14% (standard deviation over mean) on SUSY and HIGGS, whose runs take 0.06–0.18 s, and up to 9% on the others; the libraries 1.4–9%. hopper's upload from host memory is bimodal (fast or slow from run to run), the likely cause of most of ./tree's spread.
- **VRAM:** ./tree needs about twice cuML's on ECBDL'14 15M and SOREL 4M (72 against 36 GiB) and more than XGBoost (54 GiB); on MNIST8M XGBoost needs the most (67 GiB).

## A deep tree: HIGGS, depth ≤ 30

Where `--hybrid`'s CPU subtrees pay off: the tree has 2.2M nodes, most of them small. Mean of 30 runs, in seconds (× slower than `./tree --gpu-only`; ± standard deviation):

| HIGGS, depth ≤ 30 | ./tree --gpu-only (exact) | ./tree --hybrid (exact) | cuML 26.10 (128 bins) | XGBoost 3.4.1 (256 bins) |
|---|--:|--:|--:|--:|
| total | 0.879 ± 0.021 | **0.617** ± 0.023 (0.70×) | 4.31 ± 0.30 (4.9×) | 24.05 ± 0.08 (27.4×) |
| test accuracy, nodes, VRAM, RAM | 68.77%, 2,158,499, 3.7 GiB, 2.0 GiB | 68.77%, 2,158,499, 3.3 GiB, 2.2 GiB | 68.19%, 2,609,289, 1.9 GiB, 3.2 GiB | 68.19%, 2,340,295, 2.9 GiB, 2.4 GiB |

| HIGGS, depth ≤ 30 (ms) | ./tree --gpu-only | ./tree --hybrid | cuML | XGBoost |
|---|--:|--:|--:|--:|
| staging buffers, copy threads | 0–18 | 0–18 | 0–57 | 0–51 |
| device memory | 18–24 | 18–25 | | |
| upload | 24–51 | 25–54 | 57–95 | 51–82 |
| presort (GPU kernels) | 28–51 | 29–54 | | |
| x·log x table, its copy | 51–52, 52–72 | 54–55, 55–82 | | |
| input checks / quantile binning | | | 95–268 | 82–224 |
| build | 73–880 | 82–618 | 268–4,309 | 224–24,051 |
| CPU build (subtrees) | | 128–601 | | |

- **--hybrid is 1.42× faster than --gpu-only:** its build takes 536 ms against 807 ms, because its CPUs grow the small subtrees from 46 ms into the build to 17 ms before its end while the GPU goes on with the large nodes. Its set-up is now the same as `--gpu-only`'s (before 1f68e858 its hand-off buffers took back about 100 ms of the gain: 1.15×). (hybrid-vs-gpu-only measures 1.34× at this depth on hopper, 30 runs, with the same hand-off size.)
- **The libraries fall far behind on a deep tree:** cuML 4.9× and XGBoost 27.4× slower than `--gpu-only`, against 2.9–4.4× at depth 10. Their build works per node (histograms of every node's rows over every attribute's bins), and this tree has a thousand times more nodes; ./tree's level costs grow with rows, not nodes. XGBoost's 23.8 s build is almost all of its time.
- **Their trees differ more:** with only 128 or 256 candidate splits per attribute, cuML grows 21% and XGBoost 8% more nodes than the exact tree, and both test 0.58 points lower (68.19% against 68.77%).

## Best case for the libraries: 10 identical trees

Both libraries are built for ensembles, where their set-up (input checks, binning, allocation, loading kernels) is paid once for many trees and cuML grows several trees at the same time. To measure what one more tree costs them, each library grows 1 tree and, in the same call, 10 identical trees (no bootstrap, all rows, all features): cuML `n_estimators=10, bootstrap=False, max_samples=1.0, max_features=1.0` with its default `n_streams=4` (1 for the one tree, as above); XGBoost `num_parallel_tree=10` in ONE boosting round. Everything else is as in the one-tree runs (bins 128/256, the depth limit, MNIST8M's multi-output tree with `max_cached_hist_node=128`), with the same protocol: a fresh process per run, no warm-up, the CUDA context before the timer, the same staged upload. T1 and T10 are `train_seconds` from the same job, interleaved in a new shuffled order each repetition. Every forest was checked after its fit (not timed): all 10 trees give the same output on every test row (`identical_trees`, by treelite's per-tree prediction), and its test predictions are those of the one tree (equal `test_pred_sha1`, agreement 1.0).

**Data (2026-12-01, job 735 on hopper, GPU 2, gpubench.py at 944571d7 = 041d2353 after the rebase, 10 runs a case, every case fit in 80 GB with 4 streams):** `identical-forest/{higgs,mnist8m,higgs-depth30}/`. Means in seconds; the marginal cost of a tree is (T10 − T1)/9; GPU-Only's build is the "build" section of `./tree --gpu-only` in `summary.csv` (its tree building without its set-up, upload and presort, the fair comparison when the libraries' set-up is shared):

| Case | Library | T1 | T10 | T10/10 | per extra tree | GPU-Only build | per extra tree ÷ GPU-Only build |
|---|---|--:|--:|--:|--:|--:|--:|
| HIGGS, depth ≤ 10 | cuML | 0.574 | 2.817 | 0.282 | 0.249 | 0.065 | 3.8× |
| | XGBoost | 0.507 | 0.817 | 0.082 | **0.034** | 0.065 | **0.53×** |
| MNIST8M, depth ≤ 10 | cuML | 5.383 | 45.72 | 4.572 | 4.482 | 1.419 | 3.2× |
| | XGBoost | 7.444 | 41.93 | 4.193 | 3.832 | 1.419 | 2.7× |
| HIGGS, depth ≤ 30 | cuML | 4.316 | 30.47 | 3.047 | 2.906 | 0.829 | 3.5× |
| | XGBoost | 24.09 | 235.2 | 23.52 | 23.46 | 0.829 | 28× |

- **cuML:** an extra tree costs 3.2–3.8× GPU-Only's tree building, even with 4 streams; its 10 trees take 4.9–8.5× its one tree, so the streams overlap little.
- **XGBoost:** on HIGGS at depth ≤ 10 its extra tree (34 ms) is cheaper than GPU-Only's build (65 ms): most of its one-tree time is set-up, and 10 trees on 256 one-byte bins of 28 attributes are cheap. On MNIST8M (784 attributes, multi-output histograms) an extra tree costs 2.7× GPU-Only's build, on the deep HIGGS tree 28×: its per-node histograms grow with the 2.3M nodes.
- VRAM with 10 trees: cuML 2.6 GiB (HIGGS), 26.3 GiB (MNIST8M), 2.6 GiB (HIGGS depth ≤ 30); XGBoost unchanged from one tree (2.7, 67.0, 3.3 GiB).

Rerun it (after `bench/tools/cluster/build.sh` has built `bench/tools/.tools/libuploader.so` and `rusage`; protocols `cart_depth<d>_trees10` in `bench/tools/benchlib.py`), a plan for `bench/tools/cluster/batch.sh`, submitted with `sbatch -p hopper -w hopper --exclusive -t 5:00:00 -o <log> bench/tools/cluster/batch.sh <plan>` (job 735 took 2 h):

```
- cluster-gpu-vs-others/identical-forest higgs higgs cuml,xgboost 10 cart_depth10,cart_depth10_trees10 all 3600 ACCURACY=--test-accuracy
- cluster-gpu-vs-others/identical-forest mnist8m mnist8m cuml,xgboost 10 cart_depth10,cart_depth10_trees10 all 3600 ACCURACY=--test-accuracy
- cluster-gpu-vs-others/identical-forest higgs-depth30 higgs cuml,xgboost 10 cart_depth30,cart_depth30_trees10 all 3600 ACCURACY=--test-accuracy
```

## The sections

| Section | ./tree (its `span` lines, `src/core/timeline.h`) | cuML, XGBoost (`bench/tools/cluster/gpubench.py`) |
|---|---|---|
| staging buffers, copy threads | `Staging::prepare` | `uploader.cpp`'s buffers and copy threads |
| hand-off buffers | `--hybrid`: `prepareHandOff` (2 × 128 MB page-locked) | |
| device memory | streams, events, the memory pool, `allocateDevice` | (inside the libraries' later sections) |
| upload | labels and columns through the staging buffers, to the last copy's end | the same, through `uploader.cpp` |
| presort (GPU kernels) | CUDA events: the first presort kernel's start to the last one's end, on the host's clock (an event synchronized before the upload) | |
| x·log x table, its copy | `xlog2xTable()`, then its copy to the GPU | |
| input checks | | cuML `_prepare_fit_inputs` |
| quantile binning | | XGBoost `QuantileDMatrix(max_bin=256)`, then the raw copy freed |
| build the tree | `grow()`: all levels, the hand-offs, waiting for the CPU tasks, the host tree | cuML `_fit_forest` and the rest of `fit`; XGBoost `xgb.train`, one round |
| CPU build (subtrees) | `--hybrid`: the first CPU task's start to the last one's end | |

Sections of ./tree under 2 ms (the wait for the presort's end, the host arena, the grow's set-up, assembling the tree) are not recorded on their own; they are in the gaps or in the build. Every library section ends with `cudaDeviceSynchronize`, so its GPU work is inside it. ./tree's host sections wait for their own GPU work where the code does (the upload ends with the last copy).

## What is compared

**CART only.** No public GPU implementation of C4.5 exists, and an entropy (information-gain) tree is not C4.5, so ./tree's C4.5 has no GPU competitor here. Both libraries split only at the edges of a fixed number of quantile bins per feature; ./tree tests every distinct value.

| Implementation | Version | Settings |
|---|---|---|
| **./tree --gpu-only** and **--hybrid** | the commit under test | `--cart -d 10` (exact Gini), no pruning, every CPU of the node (`--hybrid` finishes small subtrees on them: nodes under 512 rows, MNIST8M 2,048) |
| **cuML** `RandomForestClassifier` | 26.10 | `n_estimators=1, bootstrap=False, max_samples=1.0, max_features=1.0, n_bins=128, max_depth=10` (30), ` split_criterion="gini", n_streams=1` |
| **XGBoost** | 3.4.1, `device="cuda", tree_method="hist"` | `reg:squarederror`, `eta=1, lambda=0, alpha=0, gamma=0, min_child_weight=1`, `max_bin=256`, `max_depth=10` (30), `grow_policy="depthwise"`, one round. On 0/1 labels the gain is n/2 × the drop in Gini impurity, so this is CART on the bins. MNIST8M (10 classes): one multi-output tree (`multi_strategy="multi_output_tree"`, `max_cached_hist_node=128`) on one-hot labels, whose summed squared error is again n/2 × the Gini drop. |

## The protocol

The same for every tool:

- **Not timed:** reading the files into host RAM as float32, column-major (./tree's loader holds its data column-major; gpubench.py reads the file straight into a column-major array, ~64 MB of rows at a time, so the data is held once), and the labels (XGBoost's float32 or one-hot labels are made here); importing the library; the CUDA context alone (`cudaFree(0)`; ./tree makes it on a thread while the input loads). `CUDA_MODULE_LOADING=LAZY`, CUDA's default: each tool loads the kernels it uses inside the timed part.
- **Timed:** from the host arrays to the finished tree, in the sections above. ./tree's `train total` and the libraries' `train_seconds` are the totals; run.py also keeps the step sums (./tree's `setup_buffers/allocate/upload/finish_seconds`, `build_seconds`; gpubench's `buffers/upload/prepare/build_seconds`) next to each row's `timeline`.
- **The upload:** one 128 MiB block of host memory on the GPU's NUMA node (2 MiB huge pages, registered with CUDA: `src/build/pinned_host.h`), used as 4 staging buffers of 32 MiB, and up to 32 copy threads pinned to that node's CPUs (16 on hopper; the calling thread copies too): each 32 MiB chunk is copied in parallel into a free buffer, then copied asynchronously to the GPU; a column of at most 32 MiB is copied directly. cuML and XGBoost call the same code through `ctypes` (`bench/tools/.tools/libuploader.so`, built by `bench/tools/cluster/build.sh` from `bench/tools/adapters/uploader.cpp`, which includes ./tree's `pinned_host.h`), so neither library is slowed by its own pageable copy and ./tree gets no advantage from its upload. (Until 2026-12-19 the uploader allocated its 4 buffers with `cudaMallocHost`, 52–58 ms against ./tree's 18 ms since 1f68e858: the runs before then gave the libraries 35–40 ms more set-up.) Each library row records `uploader_cpus` (16), and gpubench.py stops if the copies are unpinned on a machine with several NUMA nodes.
- **Not timed, after the tree:** prediction, accuracy, the tree walk (nodes, depth, root split).
- **Runs:** one `bench/tools/run.py` per dataset with `--impls tree_gpu_only,tree_cuda,cuml,xgboost`; each repetition runs every tool once in a new shuffled order. Every process runs on all CPUs of the node, the GPU's NUMA node first; the job owns the node (`--exclusive`).
- **VRAM:** peak GPU memory in use above idle, sampled from outside every 10 ms with `nvidia-smi` (each sample time-stamped), within the tool's training window (`train_start_unix` to `train_end_unix`, recorded by ./tree and gpubench.py; `gpu_peak_train_bytes`), the same for every tool. Evaluation after the tree is outside it. Until 2026-12-19 the peak of the whole process (`gpu_peak_bytes`, still recorded), which could include the libraries' prediction.
- **RAM:** peak resident memory up to the finished tree (`peak_rss_train_bytes`: `VmHWM`, read by ./tree and by gpubench.py right after the tree is built, before evaluation; since 6febb630 for the libraries, before it their whole process).
- **GPU:** hopper's GPU 2 (H100 PCIe 80 GB), by rule (`bench/tools/cluster/job.sh`); a run on another GPU is marked out of date.
- **Test sets:** SUSY and HIGGS the last 500,000 rows (UCI's split), MNIST8M the original MNIST test set (10,000), ECBDL'14 the competition's (2.9M), SOREL-20M its own (4.2M); the libraries read their test set again every run (not timed).

## Run it by hand

cuML needs its own venv (`GPU_PYTHON`, default `~/gpu-dt-bench/venv/bin/python`; the pinned versions are in [`bench/tools/cluster/gpubench-requirements-freeze.txt`](../tools/cluster/gpubench-requirements-freeze.txt)):

```bash
# on the mordor3 login node, once
/usr/bin/virtualenv -p python3 ~/gpu-dt-bench/venv       # python3-venv is missing on mordor3
~/gpu-dt-bench/venv/bin/pip install -r bench/tools/cluster/gpubench-requirements-freeze.txt \
  --extra-index-url=https://pypi.nvidia.com
# a plan line for bench/tools/cluster/batch.sh (final.sh writes these)
- cluster-gpu-vs-others/one-tree vs-hopper-higgs higgs tree_gpu_only,tree_cuda,cuml,xgboost 10 cart_depth10 all 14400 ACCURACY=--test-accuracy,RUN_EXTRA=--hash-trees
- cluster-gpu-vs-others/one-tree vs-hopper-higgs-depth30 higgs tree_gpu_only,tree_cuda,cuml,xgboost 10 cart_depth30 all 14400 ACCURACY=--test-accuracy,RUN_EXTRA=--hash-trees
```

## Files

| File | Content |
|---|---|
| `chart.png` | HIGGS and MNIST8M at depth ≤ 10, HIGGS at depth ≤ 30: each tool's phases (set-up, upload, prepare, build, CPU build) on a timeline, with total, test accuracy, nodes, VRAM and spread (`bench/tools/gpu_steps_chart.py`) |
| `summary.csv` | one row per dataset, depth limit, tool and recorded section (with the bar it is drawn in): mean start, end and length and the tool's total (mean, standard deviation, min, max), VRAM, test accuracy, nodes, commit |
| `identical-forest/{higgs,mnist8m,higgs-depth30}/` | cuML and XGBoost, 1 tree and 10 identical trees in one fit (the libraries' best case, above): the same files from `run.py` and `report.py` (`report.md` shows medians; the table above means) |
| `one-tree/vs-hopper-<dataset>[-depth30]/` | the run folders: `results.jsonl` (every run of every tool, each step's time), `plan.json`, `machine.json`, `run.log`, and `report.md`, `runs.csv`, `summary.csv` from `bench/tools/report.py` |

The libraries' runner is in bench/tools/cluster/: `gpubench.py` (one cuML or XGBoost run, called by `bench/tools/run.py`) and `gpubench-requirements-freeze.txt` (the venv's pinned versions).
