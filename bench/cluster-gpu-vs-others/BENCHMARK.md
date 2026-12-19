# GPU vs others: ./tree against cuML and XGBoost on the H100 (CART)

Training time of one depth-limited CART tree (depth ≤ 10, and on HIGGS also depth ≤ 30; no pruning, every training row and feature) per fresh process, on hopper's H100 PCIe 80 GB (GPU 2) with every CPU of the node: ./tree `--gpu-only` and `--hybrid` (exact: every distinct value is a candidate split), cuML (128 quantile bins) and XGBoost (256 bins). The trees are comparable, not identical. The four tools run in one `bench/tools/run.py` per dataset, their runs interleaved in a new shuffled order each repetition; every run is a fresh process that trains exactly one tree (no warm-up fit; the data staged in `/dev/shm` and a 2 s CPU warm-up before every process), so this is cold, one-tree latency, not the time per tree of repeated training. Every tool uploads its data through the same code (./tree's staging, pinned to the GPU's NUMA node). Every run records a timeline: when each phase of its timed training started and ended.

**Data (2026-12-19, hopper job 507, 30 runs a case, ./tree built at 700de5b7, rows `78835ff2`):** [cluster-final-2026-12](../cluster-final-2026-12/BENCHMARK.md)`/vs-hopper-<data>`, all five GPU datasets (CART and, for ./tree, C4.5) and HIGGS at depth ≤ 30 (`vs-hopper-higgs-depth30`); the papers' GPU numbers. This folder holds the chart, its `summary.csv`, the 10-tree runs (`identical-forest/`, job 508) and this description. What changed on 2026-12-19: ./tree's training time is one continuous interval (before: the sum of its phases, 0.4–2 ms less on the GPU; [cluster-timer-gap](../cluster-timer-gap/BENCHMARK.md)); the libraries' uploader allocates its staging as ./tree does (18–26 ms of set-up on the five datasets, ./tree's 17–18 ms, instead of 52–58 ms); XGBoost runs with its default histogram cache on MNIST8M; VRAM is the peak within each tool's training window. **`--hybrid`** at the hand-off size measured best for hopper, dataset and depth limit (`bench/tools/handoff/handoff_rows.json`, run.py's default): 512 rows on HIGGS at depth ≤ 10 and ≤ 30, 2,048 on MNIST8M. Since 1f68e858 (proposal 5) its hand-off buffers share the upload block, so its set-up is `--gpu-only`'s. Earlier runs: jobs 420–421 (2026-12-18) and `one-tree/` (job 341, 2026-12-16) at 9ca7d60d; 2026-11-30 (jobs 240 and 248) at bc69f7ed; job 789 of 2026-11-23 at dcae0de6; jobs 397 and 410 of 2026-11-18 at 2c9ff876. The earlier protocol (each library uploading in its own way, a warm variant, forests of 10, the A100 node) is in git history up to 8ba60fae.

![One CART tree per fresh process on the H100: each tool's phases, ./tree, cuML and XGBoost, HIGGS and MNIST8M at depth ≤ 10, HIGGS at depth ≤ 30](chart.png)

```bash
bench/tools/cluster/final.sh -k gpulibs   # queues the runs on hopper (needs ~/gpu-dt-bench/venv and bench/tools/.tools/libuploader.so)
bench/tools/cluster/charts.sh             # among them gpu_steps_chart.py: chart.png, summary.csv
```

## Results

**The totals are the comparison.** Mean of 30 runs, in seconds (× slower than `./tree --gpu-only`; ± standard deviation):

| | ./tree --gpu-only (exact) | ./tree --hybrid (exact) | cuML 26.10 (128 bins) | XGBoost 3.4.1 (256 bins) |
|---|--:|--:|--:|--:|
| HIGGS | **0.141** ± 0.010 | 0.141 ± 0.010 | 0.456 ± 0.011 (3.2×) | 0.424 ± 0.014 (3.0×) |
| MNIST8M | **1.893** ± 0.095 | 1.919 ± 0.105 | 5.375 ± 0.081 (2.8×) | 6.572 ± 0.119 (3.5×) |
| test accuracy, nodes, VRAM, RAM: HIGGS | 70.52%, 2,029, 2.8 GiB, 1.5 GiB | 70.52%, 2,029, 3.3 GiB, 1.5 GiB | 70.48%, 2,039, 1.9 GiB, 2.2 GiB | 70.53%, 2,031, 2.7 GiB, 2.0 GiB |
| MNIST8M | 84.51%, 2,047, 49 GiB, 24.1 GiB | 84.51%, 2,047, 49 GiB, 24.0 GiB | 84.55%, 2,047, 25 GiB, 24.7 GiB | 84.51%, 2,047, 73 GiB, 25.4 GiB |

**The phases explain the totals; they are not equal components.** Each tool's phases have its own boundaries: ./tree allocates all its device memory in its set-up and presorts in its prepare phase, the libraries allocate theirs inside their later phases, and cuML computes its bins inside its build. Each recorded section from its start to its end, in milliseconds since the timer started (means of 30 runs); sections that overlap ran at the same time (`summary.csv` has every section):

| HIGGS | ./tree --gpu-only | ./tree --hybrid | cuML | XGBoost |
|---|--:|--:|--:|--:|
| staging buffers, copy threads | 0–18 | 0–18 | 0–18 | 0–19 |
| device memory | 18–23 | 18–24 | | |
| upload | 23–52 | 24–53 | 18–48 | 19–46 |
| presort (GPU kernels) | 28–53 | 29–53 | | |
| x·log x table, its copy | 52–53, 53–79 | 53–54, 54–80 | | |
| input checks / quantile binning | | | 48–164 | 46–181 |
| build | 80–141 | 80–141 | 164–456 | 182–424 |
| CPU build (subtrees) | | 126–140 | | |

| MNIST8M | ./tree --gpu-only | ./tree --hybrid | cuML | XGBoost |
|---|--:|--:|--:|--:|
| staging buffers, copy threads | 0–17 | 0–17 | 0–21 | 0–19 |
| device memory | 17–23 | 17–24 | | |
| upload | 23–542 | 24–567 | 21–588 | 19–537 |
| presort (GPU kernels) | 26–543 | 27–568 | | |
| x·log x table, its copy | 542–543, 543–559 | 568–568, 568–587 | | |
| input checks / quantile binning | | | 588–802 | 537–2,864 |
| build | 560–1,893 | 588–1,919 | 802–5,366 | 2,864–6,569 |
| CPU build (subtrees) | | 1,504–1,872 | | |

**The chart** draws the same phase names for every tool, each with that tool's boundaries: set-up, upload, prepare, build; `--hybrid` also its CPU build. ./tree's sections are merged into them: set-up = staging buffers + device memory; prepare = the presort + the x·log x table and its copy (and the presort's finish). A phase in pieces that do not touch would be drawn in pieces, labelled with their sum. The depth ≤ 30 panel's axis skips the stretches where nothing ends (// on the axis, ··· in the bars that cross them).

- **Totals:** `./tree --gpu-only` trains its exact tree 2.8–3.2× faster than cuML and 3.0–3.5× faster than XGBoost on HIGGS and MNIST8M, from the same host data through the same upload (on all five datasets: 1.9–3.7×, [below](#all-five-datasets)).
- **Where the time goes:** most of the libraries' time is in their build (cuML 291 ms and 4.56 s, XGBoost 242 ms and 3.70 s, against ./tree's 61 ms and 1.33 s) and in XGBoost's binning (135 ms and 2.32 s). These phases are not like for like: cuML's build also allocates its working memory, and ./tree's build starts from columns already presorted.
- **The same set-up for every tool:** 17–21 ms of staging buffers and copy threads (one 128 MiB huge-page block registered with CUDA, the same code), then ./tree's 6 ms of device memory. Until 2026-12-19 the libraries' uploader took 52–58 ms for its 4 `cudaMallocHost` buffers.
- **The presort hides inside the upload:** its first kernel starts 3–5 ms after the upload starts (the first attribute has to arrive), and its last one ends within 1 ms of the upload's end. On MNIST8M the upload takes 0.52–0.57 s for every tool (25.4 GB; hopper's upload is bimodal from run to run, 0.47–0.51 s or about 1.5 s). Without the overlap the presort would come after the upload.
- **The x·log x table's copy costs 16–26 ms** (18% of HIGGS `--gpu-only`), computing it about 1 ms: a 512 KB `cudaMemcpyAsync` from pageable memory, which the host waits for. Small enough to leave as it is.
- **--hybrid against --gpu-only:** the same set-up and upload, and at depth 10 the same total within 5% on every dataset. Its CPU build runs during the last levels (HIGGS for 14 ms, MNIST8M for 368 ms) and ends before the GPU build does: at depth 10 it gains nothing on these datasets.
- **cuML's prepare (117–214 ms)** is its input checks: the NaN/inf scan, the classes and the lazy loading of the kernels it uses. Its binning is inside its build: `nsys` shows that cuML computes its 128 quantiles from a row sample in about 0.2 ms of GPU time, and 98% of its build's GPU time is `buildHistogramsKernel`.
- **XGBoost's prepare is its quantile binning** (`QuantileDMatrix`, then freeing the raw device copy): 135 ms on HIGGS, 2.33 s on MNIST8M (784 attributes).
- **Similar trees, not identical:** XGBoost's tree on MNIST8M is ./tree's tree (2,047 nodes, the same test accuracy); cuML's has the same size. On HIGGS the libraries' trees differ in a few nodes because of their bins (2,039 and 2,031 against 2,029). Test accuracy is within 0.05 points.
- **VRAM (peak within the training window):** ./tree keeps presorted 8-byte entries for every value (49 GiB on MNIST8M). cuML keeps its bins and needs half as much. XGBoost needs the most (73 GiB) for its multi-output histograms (10 classes × 784 attributes × 256 bins per node) and its default histogram cache; limiting the cache to 128 nodes (until 2026-12-19) saved 6 GiB and cost it 0.8 s of build.
- **RAM:** every tool holds the training data once, float32 column-major (MNIST8M 25.4 GB, 23.7 GiB): there ./tree needs 24.0–24.1 GiB, cuML 24.7 GiB and XGBoost 25.4 GiB; on HIGGS ./tree 1.5 GiB, the libraries 2.0–2.2 GiB. Until 6febb630 the libraries' numbers counted the data twice (47.4 GiB on MNIST8M).

## All five datasets

The papers' GPU numbers: [cluster-final-2026-12](../cluster-final-2026-12/BENCHMARK.md), job 507 (2026-12-19), 30 runs a case. Mean ± standard deviation in seconds (× slower than `./tree --gpu-only`; VRAM: the peak within the training window):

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

- **./tree `--gpu-only` is 1.9–3.7× faster than cuML and XGBoost** on every dataset: 3.0–3.7× on SUSY and HIGGS, 2.8–3.5× on MNIST8M, 1.9–2.3× on ECBDL'14 15M and SOREL 4M (35 GiB of data each). `--hybrid` is within 5% of `--gpu-only` at depth 10.
- **Against the runs of 2026-12-18** (jobs 420–421, the libraries' old staging): the libraries are 26–56 ms faster on SUSY and HIGGS (7–13%), 2–4% on ECBDL'14 15M and SOREL 4M; MNIST8M cuML within noise, XGBoost 0.78 s faster with its default histogram cache. ./tree's means moved by −1.2% to +6.9% (the continuous timer adds 0.6–1.5 ms; the rest is run-to-run spread, largest on SUSY), every tree the same (`--hash-trees`).
- **The runs spread** up to 15% (standard deviation over mean) on SUSY and HIGGS, whose runs take 0.06–0.18 s, and up to 8.4% on the others; the libraries 1.4–3.4%. hopper's upload from host memory is bimodal (fast or slow from run to run), the likely cause of most of ./tree's spread.
- **VRAM:** ./tree needs about twice cuML's on ECBDL'14 15M and SOREL 4M (72 against 36 GiB) and more than XGBoost (54 GiB); on MNIST8M XGBoost needs the most (73 GiB). Within the training window and over the whole process the peaks are the same for every tool (evaluation needs no more GPU memory).

## A deep tree: HIGGS, depth ≤ 30

Where `--hybrid`'s CPU subtrees pay off: the tree has 2.2M nodes, most of them small. `cluster-final-2026-12/vs-hopper-higgs-depth30` (job 507), mean of 30 runs, in seconds (× slower than `./tree --gpu-only`; ± standard deviation):

| HIGGS, depth ≤ 30 | ./tree --gpu-only (exact) | ./tree --hybrid (exact) | cuML 26.10 (128 bins) | XGBoost 3.4.1 (256 bins) |
|---|--:|--:|--:|--:|
| total | 0.883 ± 0.013 | **0.605** ± 0.023 (0.69×) | 3.75 ± 0.41 (4.3×) | 24.01 ± 0.08 (27.2×) |
| test accuracy, nodes, VRAM | 68.77%, 2,158,499, 3.7 GiB | 68.77%, 2,158,499, 3.3 GiB | 68.19%, 2,609,289, 1.9 GiB | 68.19%, 2,340,295, 2.9 GiB |

| HIGGS, depth ≤ 30 (ms) | ./tree --gpu-only | ./tree --hybrid | cuML | XGBoost |
|---|--:|--:|--:|--:|
| staging buffers, copy threads | 0–18 | 0–18 | 0–20 | 0–21 |
| device memory | 18–24 | 18–24 | | |
| upload | 24–51 | 24–51 | 20–50 | 21–50 |
| presort (GPU kernels) | 28–52 | 29–52 | | |
| x·log x table, its copy | 51–52, 52–75 | 52–53, 53–74 | | |
| input checks / quantile binning | | | 50–171 | 50–186 |
| build | 76–883 | 74–605 | 171–3,753 | 186–24,008 |
| CPU build (subtrees) | | 120–589 | | |

- **--hybrid is 1.46× faster than --gpu-only:** its build takes 531 ms against 807 ms, because its CPUs build the small subtrees from 45 ms into the build to 17 ms before its end while the GPU goes on with the large nodes. (hybrid-vs-gpu-only measures 1.34× at this depth on hopper, 30 runs, with the same hand-off size.)
- **The libraries fall far behind on a deep tree:** cuML 4.3× and XGBoost 27.2× slower than `--gpu-only`, against 2.8–3.5× at depth 10. Their build works per node (histograms of every node's rows over every attribute's bins), and this tree has a thousand times more nodes; ./tree's level costs grow with rows, not nodes. XGBoost's 23.8 s build is almost all of its time. cuML's runs spread by 11% here (3.4–4.5 s).
- **Their trees differ more:** with only 128 or 256 candidate splits per attribute, cuML builds 21% and XGBoost 8% more nodes than the exact tree, and both test 0.58 points lower (68.19% against 68.77%).

## Best case for the libraries: 10 identical trees

Both libraries are built for ensembles, where their set-up (input checks, binning, allocation, loading kernels) is paid once for many trees and cuML builds several trees at the same time. To measure what one more tree costs them, each library builds 1 tree and, in the same call, 10 identical trees (no bootstrap, all rows, all features): cuML `n_estimators=10, bootstrap=False, max_samples=1.0, max_features=1.0` with its default `n_streams=4` (1 for the one tree, as above); XGBoost `num_parallel_tree=10` in ONE boosting round. Everything else is as in the one-tree runs (bins 128/256, the depth limit, MNIST8M's multi-output tree with XGBoost's default histogram cache), with the same protocol: a fresh process per run, no warm-up, the CUDA context before the timer, the same staged upload. T1 and T10 are `train_seconds` from the same job, interleaved in a new shuffled order each repetition. Every forest was checked after its fit (not timed): all 10 trees give the same output on every test row (`identical_trees`, by treelite's per-tree prediction), and its test predictions are those of the one tree (equal `test_pred_sha1`).

**Data (2026-12-19, job 508 on hopper, GPU 2, after job 507 on the same node, gpubench.py as job 507, 10 runs a case; every case fit in 80 GB):** `identical-forest/{higgs,mnist8m}/`. HIGGS at depth ≤ 30 (`identical-forest/higgs-depth30/`) is from job 735 (2026-12-01, the libraries' old staging, 35–40 ms more set-up: under 1% of its 4–235 s). Means in seconds; T10/10 is the time per tree of the forest, the marginal cost of a tree (T10 − T1)/9; ./tree `--gpu-only`'s total and its "build" section from `cluster-final-2026-12/vs-hopper-<data>` (job 507):

| Case | Library | T1 | T10 | T10/10 | per extra tree | ./tree --gpu-only total | its build | GPU-Only total ÷ T10/10 |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| HIGGS, depth ≤ 10 | cuML | 0.473 | 2.725 | 0.272 | 0.250 | 0.141 | 0.061 | 0.52 |
| | XGBoost | 0.439 | 0.749 | 0.075 | **0.034** | 0.141 | 0.061 | **1.88** |
| MNIST8M, depth ≤ 10 | cuML | 5.283 | 45.66 | 4.566 | 4.486 | 1.893 | 1.333 | 0.41 |
| | XGBoost | 6.584 | 34.13 | 3.413 | 3.061 | 1.893 | 1.333 | 0.55 |
| HIGGS, depth ≤ 30 (job 735) | cuML | 4.316 | 30.47 | 3.047 | 2.906 | 0.883 | 0.807 | 0.29 |
| | XGBoost | 24.09 | 235.2 | 23.52 | 23.46 | 0.883 | 0.807 | 0.04 |

- **Per tree of a 10-tree forest against ./tree's whole one-tree run:** ./tree `--gpu-only` is 1.8–2.4× faster than cuML on both datasets and than XGBoost on MNIST8M; on HIGGS at depth ≤ 10 XGBoost's tree costs 75 ms, 1.9× less than ./tree's 141 ms (the papers' comparison).
- **cuML:** an extra tree costs 3.4–4.1× ./tree's tree building, even with 4 streams; its 10 trees take 5.8–8.6× its one tree, so the streams overlap little.
- **XGBoost:** on HIGGS at depth ≤ 10 its extra tree (34 ms) is cheaper than ./tree's build (61 ms): most of its one-tree time is set-up, and 10 trees on 256 one-byte bins of 28 attributes are cheap. On MNIST8M (784 attributes, multi-output histograms) an extra tree costs 2.3× ./tree's build (3.06 s; 3.83 s with the 128-node cache of job 735), on the deep HIGGS tree 29×: its per-node histograms grow with the 2.3M nodes.
- VRAM with 10 trees: cuML 2.6 GiB (HIGGS), 26.3 GiB (MNIST8M), 2.6 GiB (HIGGS depth ≤ 30); XGBoost unchanged from one tree (2.7, 73.4, 3.3 GiB).

Rerun it (after `bench/tools/cluster/build.sh` has built `bench/tools/.tools/libuploader.so` and `rusage`; protocols `cart_depth<d>_trees10` in `bench/tools/benchlib.py`), a plan for `bench/tools/cluster/batch.sh`, submitted with `sbatch -p hopper -w hopper --exclusive -t 4:00:00 -o <log> bench/tools/cluster/batch.sh <plan>` (job 508 took 47 min for HIGGS and MNIST8M; job 735 with depth ≤ 30 2 h):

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
| **XGBoost** | 3.4.1, `device="cuda", tree_method="hist"` | `reg:squarederror`, `eta=1, lambda=0, alpha=0, gamma=0, min_child_weight=1`, `max_bin=256`, `max_depth=10` (30), `grow_policy="depthwise"`, one round. On 0/1 labels the gain is n/2 × the drop in Gini impurity, so this is CART on the bins. MNIST8M (10 classes): one multi-output tree (`multi_strategy="multi_output_tree"`, XGBoost's default histogram cache since 2026-12-19, until then `max_cached_hist_node=128`) on one-hot labels, whose summed squared error is again n/2 × the Gini drop. |

### The libraries' settings (audit, 2026-12-19)

Each library runs at its defaults except where one tree of the protocol needs a setting (one tree, no sampling, the depth limit, CART's Gini or its equivalent), so that each is represented as its users would run it. Checked on hopper's GPU 2 with `gpubench.py` alone (jobs 503 and 504, the node shared, `-c 32 --oversubscribe`, no evaluation, 4–5 runs per variant in shuffled order; switches `GPU_MR`, `XGB_LAYOUT`, `XGB_HIST_CACHE`, kept in gpubench.py for reruns):

| Setting | Tried | Result | Kept |
|---|---|---|---|
| staging (`uploader.cpp`) | ./tree's one huge-page block (since 1f68e858) against the old 4 × `cudaMallocHost` | buffers and copy threads 17–30 ms, about ./tree's, against 52–58 ms | ./tree's (the uploader now includes `src/build/pinned_host.h`) |
| RMM memory resource | cuML's default against `CudaAsyncMemoryResource` for all device memory (cuML, CuPy, XGBoost `use_rmm`), its set-up timed | no gain: cuML the same (SUSY 0.24 against 0.25 s, the same build on MNIST8M); XGBoost's set-up and upload longer (buffers 33–97 ms) | the default |
| XGBoost, MNIST8M: `max_cached_hist_node` | 128 (used until 2026-12-19) against 256, 512, 1,024, 65,536 (XGBoost's default) | 128: build 4.50–4.53 s, 67.0 GiB; every larger value: build 3.64–3.79 s, 73.4 GiB, which fits in 80 GB. The limit was never needed | XGBoost's default |
| XGBoost: the device array's layout | column-major (the shared host data) against a row-major device copy first | row-major binning 23–171 ms slower on SUSY and HIGGS, no gain on MNIST8M | column-major |
| cuML: `n_streams` | not probed: its default 4 builds up to 4 trees at the same time, and one tree has nothing for a second stream | | 1 (the default 4 for 10 trees) |
| bins | cuML's 128, XGBoost's 256 (their defaults) | | the defaults |

hopper's upload from host memory is bimodal on a shared node as well (MNIST8M 0.47–0.51 or 1.4–1.6 s from run to run, any setting): single probe runs differ by up to 1 s in total for that reason alone; the comparison above uses each section's own time.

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
- cluster-final-2026-12 vs-hopper-higgs higgs tree_gpu_only,tree_cuda,cuml,xgboost 30 cart_depth10,c45_depth10_unpruned all 14400 ACCURACY=--test-accuracy,RUN_EXTRA=--hash-trees
- cluster-final-2026-12 vs-hopper-higgs-depth30 higgs tree_gpu_only,tree_cuda,cuml,xgboost 30 cart_depth30 all 14400 ACCURACY=--test-accuracy,RUN_EXTRA=--hash-trees
```

## Files

| File | Content |
|---|---|
| `chart.png` | HIGGS and MNIST8M at depth ≤ 10, HIGGS at depth ≤ 30: each tool's phases (set-up, upload, prepare, build, CPU build) on a timeline, with total, test accuracy, nodes, VRAM and spread (`bench/tools/gpu_steps_chart.py`) |
| `summary.csv` | one row per dataset, depth limit, tool and recorded section (with the bar it is drawn in): mean start, end and length and the tool's total (mean, standard deviation, min, max), VRAM, test accuracy, nodes, commit |
| `identical-forest/{higgs,mnist8m,higgs-depth30}/` | cuML and XGBoost, 1 tree and 10 identical trees in one fit (the libraries' best case, above): the same files from `run.py` and `report.py` (`report.md` shows medians; the table above means) |
| `../cluster-final-2026-12/vs-hopper-<dataset>[-depth30]/` | the run folders: `results.jsonl` (every run of every tool, each step's time), `plan.json`, `machine.json`, `run.log`, and `report.md`, `runs.csv`, `summary.csv` from `bench/tools/report.py` |

The libraries' runner is in bench/tools/cluster/: `gpubench.py` (one cuML or XGBoost run, called by `bench/tools/run.py`) and `gpubench-requirements-freeze.txt` (the venv's pinned versions).
