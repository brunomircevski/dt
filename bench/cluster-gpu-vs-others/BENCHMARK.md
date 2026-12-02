# GPU vs others: ./tree against cuML and XGBoost on HIGGS and MNIST8M (CART)

Training time of one depth-limited CART tree (depth ≤ 10, and on HIGGS also depth ≤ 30; no pruning, every training row and feature) per fresh process, on hopper's H100 PCIe 80 GB (GPU 2) with every CPU of the node: ./tree `--gpu` and `--hybrid` (exact: every distinct value is a candidate split), cuML (128 quantile bins) and XGBoost (256 bins). The trees are comparable, not identical. The four tools run in one `bench/tools/run.py` per dataset, their runs interleaved in a new shuffled order each repetition; every run is a fresh process that trains exactly one tree with no warm-up, so this is cold, one-tree latency, not the time per tree of repeated training. Every tool uploads its data through the same code, pinned to the GPU's NUMA node. Every run records a timeline: when each phase of its timed training started and ended.

**Data (2026-11-30, job 240, 10 runs a case, ./tree at 6febb630; HIGGS at depth ≤ 10 20 runs: job 248 ran 10 more the same day, merged into the folder):** the protocol below. Since 6febb630 gpubench.py reads the libraries' data straight into a column-major array and records their peak RAM up to the finished tree (before: a row-major read and `np.asfortranarray`, two copies at the peak, which their RAM counted, 47.4 GiB against ./tree's 24.1 GiB on MNIST8M; and the whole process's peak, evaluation included). Every tool grew the same tree as before (./tree's hashes; the libraries' nodes, root split and accuracy). The runs before, job 789 of 2026-11-23 (./tree at 7f98876f), are in git at dcae0de6; jobs 397 and 410 of 2026-11-18 at 2c9ff876. Until 7c39d6a3 the libraries' copy threads were not pinned to the GPU's NUMA node (gpubench.py's lookup failed silently; jobs 395 and 396); pinned, their HIGGS upload took 39 ms instead of 45–65 ms then. **cuML on HIGGS differs between the two jobs:** 0.757 s mean in job 240 (its first run 1.40 s, the others 0.58–0.72 s; its import 8.5 s against 6.8 s, its input checks 276 ms against 204 ms) and 0.624 s in job 248; both are kept. **`--hybrid`** at the hand-off size measured best for hopper, dataset and depth limit (`bench/tools/handoff/handoff_rows.json`, run.py's default): 512 rows on HIGGS at depth ≤ 10 and ≤ 30, 2,048 on MNIST8M (job 789 ran the same sizes; at depth ≤ 30 as ./tree's default `--handoff-rows`, 512 then too). The earlier protocol (each library uploading in its own way, a warm variant, forests of 10, the A100 node) is in git history up to 8ba60fae.

![One CART tree per fresh process on the H100: each tool's phases, ./tree, cuML and XGBoost, HIGGS and MNIST8M at depth ≤ 10, HIGGS at depth ≤ 30](chart.png)

```bash
bench/tools/cluster/final.sh -k gpulibs   # queues the runs on hopper (needs ~/gpu-dt-bench/venv and bench/tools/.tools/libuploader.so)
bench/tools/cluster/charts.sh             # among them gpu_steps_chart.py: chart.png, summary.csv
```

## Results

**The totals are the comparison.** Mean of 10 runs (HIGGS 20), in seconds (× slower than `./tree --gpu`; ± standard deviation):

| | ./tree --gpu (exact) | ./tree --hybrid (exact) | cuML 26.10 (128 bins) | XGBoost 3.4.1 (256 bins) |
|---|--:|--:|--:|--:|
| HIGGS | **0.218** ± 0.009 | 0.324 ± 0.006 | 0.690 ± 0.175 (3.2×) | 0.529 ± 0.021 (2.4×) |
| MNIST8M | **2.253** ± 0.026 | 2.361 ± 0.014 | 5.454 ± 0.073 (2.4×) | 7.454 ± 0.032 (3.3×) |
| test accuracy, nodes, VRAM, RAM: HIGGS | 70.52%, 2,029, 2.8 GiB, 1.5 GiB | 70.52%, 2,029, 3.3 GiB, 1.7 GiB | 70.48%, 2,039, 1.9 GiB, 2.2 GiB | 70.53%, 2,031, 2.7 GiB, 2.0 GiB |
| MNIST8M | 84.51%, 2,047, 49 GiB, 24.1 GiB | 84.51%, 2,047, 49 GiB, 24.3 GiB | 84.55%, 2,047, 25 GiB, 24.7 GiB | 84.51%, 2,047, 67 GiB, 25.4 GiB |

**The phases explain the totals; they are not equal components.** Each tool's phases have its own boundaries: ./tree allocates all its device memory in its set-up and presorts in its prepare phase, the libraries allocate theirs inside their later phases, and cuML computes its bins inside its build. Each recorded section from its start to its end, in milliseconds since the timer started; sections that overlap ran at the same time (`summary.csv` has every section):

| HIGGS | ./tree --gpu | ./tree --hybrid | cuML | XGBoost |
|---|--:|--:|--:|--:|
| staging buffers, copy threads | 0–59 | 0–60 | 0–59 | 0–59 |
| hand-off buffers | | 60–162 | | |
| device memory | 59–73 | 162–177 | | |
| upload | 73–119 | 177–224 | 59–120 | 59–109 |
| presort (GPU kernels) | 82–120 | 186–225 | | |
| x·log x table, its copy | 119–121, 121–152 | 224–226, 226–259 | | |
| input checks / quantile binning | | | 120–360 | 109–266 |
| build | 153–219 | 260–325 | 360–690 | 266–529 |
| CPU build (subtrees) | | 309–325 | | |

| MNIST8M | ./tree --gpu | ./tree --hybrid | cuML | XGBoost |
|---|--:|--:|--:|--:|
| staging buffers, copy threads | 0–59 | 0–60 | 0–60 | 0–61 |
| hand-off buffers | | 60–161 | | |
| device memory | 59–81 | 161–186 | | |
| upload | 81–806 | 186–918 | 60–618 | 61–586 |
| presort (GPU kernels) | 87–807 | 193–919 | | |
| x·log x table, its copy | 806–807, 807–834 | 918–920, 920–947 | | |
| input checks / quantile binning | | | 618–862 | 586–2,925 |
| build | 834–2,254 | 947–2,362 | 862–5,445 | 2,925–7,450 |
| CPU build (subtrees) | | 1,932–2,347 | | |

**The chart** draws the same phase names for every tool, each with that tool's boundaries: set-up, upload, prepare, build; `--hybrid` also its CPU build. ./tree's sections are merged into them: set-up = staging buffers + device memory (`--hybrid`: + its hand-off buffers, the whole difference between its set-up and `--gpu`'s); prepare = the presort + the x·log x table and its copy. A phase in pieces that do not touch would be drawn in pieces, labelled with their sum. The depth ≤ 30 panel's axis skips the stretches where nothing ends (// on the axis, ··· in the bars that cross them): 0–1.1 s at full scale, then short windows around cuML's end (4.4 s) and XGBoost's (24.1 s).

- **Totals:** `./tree --gpu` trains its exact tree 2.4–3.2× faster than cuML (HIGGS 2.9× in job 248 alone) and 2.4–3.3× faster than XGBoost, from the same host data through the same upload. The libraries' upload reaches 46–49 GB/s on MNIST8M (HIGGS's 1.2 GB is too short a copy for full speed).
- **Where the time goes:** most of the libraries' time is in their build (cuML 329 ms and 4.58 s, XGBoost 262 ms and 4.52 s, against ./tree's 65 ms and 1.42 s) and in XGBoost's binning. These phases are not like for like: cuML's build also allocates its working memory, and ./tree's build starts from columns already presorted.
- **The presort hides inside the upload:** its first kernel starts 7–10 ms after the upload starts (the first attribute has to arrive), and its last one ends within 1 ms of the upload's end. On MNIST8M ./tree's upload takes 0.72–0.73 s against the libraries' 0.53–0.56 s for the same 25.4 GB: the presort kernels running at the same time slow the copies. Without the overlap the 0.7 s of presort would come after the upload.
- **The x·log x table's copy costs 26–33 ms** (15% of HIGGS `--gpu`), computing it 1.6–1.8 ms: a 512 KB `cudaMemcpyAsync` from pageable memory, which the host waits for. Small enough to leave as it is.
- **--hybrid against --gpu:** its 256 MB of page-locked hand-off buffers take 101–102 ms, most of the difference between the two (107 and 108 ms). Its CPU build runs during the last levels (HIGGS for 15 ms, MNIST8M for 415 ms) and ends before the GPU build does: at depth 10 it gains nothing on these datasets.
- **cuML's prepare (207–244 ms)** is its input checks: the NaN/inf scan, the classes and the lazy loading of the kernels it uses. Its binning is inside its build: `nsys` shows that cuML computes its 128 quantiles from a row sample in about 0.2 ms of GPU time, and 98% of its build's GPU time is `buildHistogramsKernel`.
- **XGBoost's prepare is its quantile binning** (`QuantileDMatrix`, then freeing the raw device copy): 157 ms on HIGGS, 2.34 s on MNIST8M (784 attributes).
- **Similar trees, not identical:** XGBoost's tree on MNIST8M is ./tree's tree (2,047 nodes, the same test accuracy); cuML's has the same size. On HIGGS the libraries' trees differ in a few nodes because of their bins (2,039 and 2,031 against 2,029). Test accuracy is within 0.05 points.
- **VRAM:** ./tree keeps presorted 8-byte entries for every value (49 GiB on MNIST8M). cuML keeps its bins and needs half as much. XGBoost needs the most (67 GiB) for its multi-output histograms (10 classes × 784 attributes × 256 bins per node), even with its histogram cache limited to 128 nodes.
- **RAM:** every tool holds the training data once, float32 column-major (MNIST8M 25.4 GB, 23.7 GiB): there ./tree needs 24.1–24.3 GiB, cuML 24.7 GiB and XGBoost 25.4 GiB; on HIGGS ./tree 1.5–1.7 GiB, the libraries 2.0–2.2 GiB. Until 6febb630 the libraries' numbers counted the data twice (47.4 GiB on MNIST8M).

## A deep tree: HIGGS, depth ≤ 30

Where `--hybrid`'s CPU subtrees pay off: the tree has 2.2M nodes, most of them small. Mean of 10 runs, in seconds (× slower than `./tree --gpu`; ± standard deviation):

| HIGGS, depth ≤ 30 | ./tree --gpu (exact) | ./tree --hybrid (exact) | cuML 26.10 (128 bins) | XGBoost 3.4.1 (256 bins) |
|---|--:|--:|--:|--:|
| total | 0.974 ± 0.047 | **0.846** ± 0.022 (0.87×) | 4.45 ± 0.19 (4.6×) | 24.12 ± 0.07 (24.8×) |
| test accuracy, nodes, VRAM, RAM | 68.77%, 2,158,499, 3.7 GiB, 2.0 GiB | 68.77%, 2,158,499, 3.4 GiB, 2.2 GiB | 68.19%, 2,609,289, 1.9 GiB, 3.2 GiB | 68.19%, 2,340,295, 2.9 GiB, 2.4 GiB |

| HIGGS, depth ≤ 30 (ms) | ./tree --gpu | ./tree --hybrid | cuML | XGBoost |
|---|--:|--:|--:|--:|
| staging buffers, copy threads | 0–59 | 0–59 | 0–59 | 0–59 |
| hand-off buffers | | 59–162 | | |
| device memory | 59–71 | 162–176 | | |
| upload | 71–114 | 176–221 | 59–105 | 59–99 |
| presort (GPU kernels) | 81–114 | 186–222 | | |
| x·log x table, its copy | 114–115, 115–145 | 222–223, 223–257 | | |
| input checks / quantile binning | | | 105–313 | 99–248 |
| build | 145–975 | 258–847 | 313–4,449 | 248–24,119 |
| CPU build (subtrees) | | 307–816 | | |

- **--hybrid is 1.15× faster than --gpu:** its build takes 589 ms against 829 ms, because its CPUs grow the small subtrees from 50 ms into the build to 30 ms before its end while the GPU goes on with the large nodes. Its hand-off buffers (103 ms) take back part of the gain. (hybrid-vs-gpu-only measures 1.16× at this depth on hopper, 10 runs, with the same hand-off size.)
- **The libraries fall far behind on a deep tree:** cuML 4.6× and XGBoost 24.8× slower than `--gpu`, against 2.4–3.3× at depth 10. Their build works per node (histograms of every node's rows over every attribute's bins), and this tree has a thousand times more nodes; ./tree's level costs grow with rows, not nodes. XGBoost's 23.9 s build is almost all of its time.
- **Their trees differ more:** with only 128 or 256 candidate splits per attribute, cuML grows 21% and XGBoost 8% more nodes than the exact tree, and both test 0.58 points lower (68.19% against 68.77%).

## Best case for the libraries: 10 identical trees

Both libraries are built for ensembles, where their set-up (input checks, binning, allocation, loading kernels) is paid once for many trees and cuML grows several trees at the same time. To measure what one more tree costs them, each library grows 1 tree and, in the same call, 10 identical trees (no bootstrap, all rows, all features): cuML `n_estimators=10, bootstrap=False, max_samples=1.0, max_features=1.0` with its default `n_streams=4` (1 for the one tree, as above); XGBoost `num_parallel_tree=10` in ONE boosting round. Everything else is as in the one-tree runs (bins 128/256, the depth limit, MNIST8M's multi-output tree with `max_cached_hist_node=128`), with the same protocol: a fresh process per run, no warm-up, the CUDA context before the timer, the same staged upload. T1 and T10 are `train_seconds` from the same job, interleaved in a new shuffled order each repetition. Every forest was checked after its fit (not timed): all 10 trees give the same output on every test row (`identical_trees`, by treelite's per-tree prediction), and its test predictions are those of the one tree (equal `test_pred_sha1`, agreement 1.0).

**Data (2026-12-01, job 735 on hopper, GPU 2, gpubench.py at 944571d7 = 041d2353 after the rebase, 10 runs a case, every case fit in 80 GB with 4 streams):** `identical-forest/{higgs,mnist8m,higgs-depth30}/`. Means in seconds; the marginal cost of a tree is (T10 − T1)/9; GPU-Only's build is the "build" section of `./tree --gpu` in `summary.csv` (its tree building without its set-up, upload and presort, the fair comparison when the libraries' set-up is shared):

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
| **./tree --gpu** and **--hybrid** | the commit under test | `--cart -d 10` (exact Gini), no pruning, every CPU of the node (`--hybrid` finishes small subtrees on them: nodes under 512 rows, MNIST8M 2,048) |
| **cuML** `RandomForestClassifier` | 26.10 | `n_estimators=1, bootstrap=False, max_samples=1.0, max_features=1.0, n_bins=128, max_depth=10` (30), ` split_criterion="gini", n_streams=1` |
| **XGBoost** | 3.4.1, `device="cuda", tree_method="hist"` | `reg:squarederror`, `eta=1, lambda=0, alpha=0, gamma=0, min_child_weight=1`, `max_bin=256`, `max_depth=10` (30), `grow_policy="depthwise"`, one round. On 0/1 labels the gain is n/2 × the drop in Gini impurity, so this is CART on the bins. MNIST8M (10 classes): one multi-output tree (`multi_strategy="multi_output_tree"`, `max_cached_hist_node=128`) on one-hot labels, whose summed squared error is again n/2 × the Gini drop. |

## The protocol

The same for every tool:

- **Not timed:** reading the files into host RAM as float32, column-major (./tree's loader holds its data column-major; gpubench.py reads the file straight into a column-major array, ~64 MB of rows at a time, so the data is held once), and the labels (XGBoost's float32 or one-hot labels are made here); importing the library; the CUDA context alone (`cudaFree(0)`; ./tree makes it on a thread while the input loads). `CUDA_MODULE_LOADING=LAZY`, CUDA's default: each tool loads the kernels it uses inside the timed part.
- **Timed:** from the host arrays to the finished tree, in the sections above. ./tree's `train total` and the libraries' `train_seconds` are the totals; run.py also keeps the step sums (./tree's `setup_buffers/allocate/upload/finish_seconds`, `build_seconds`; gpubench's `buffers/upload/prepare/build_seconds`) next to each row's `timeline`.
- **The upload:** 4 page-locked 32 MB buffers on the GPU's NUMA node, up to 32 copy threads pinned to that node's CPUs (16 on hopper; the calling thread copies too), each 32 MB chunk copied in parallel into a free buffer, then an asynchronous copy to the GPU. cuML and XGBoost call the same code through `ctypes` (`bench/tools/.tools/libuploader.so`, built by `bench/tools/cluster/build.sh`; it finds the GPU's node with a copy of ./tree's `gpuNodeCpus()`), so neither library is slowed by its own pageable copy and ./tree gets no advantage from its upload. Each library row records `uploader_cpus` (16), and gpubench.py stops if the copies are unpinned on a machine with several NUMA nodes.
- **Not timed, after the tree:** prediction, accuracy, the tree walk (nodes, depth, root split).
- **Runs:** one `bench/tools/run.py` per dataset with `--impls tree_gpu_only,tree_cuda,cuml,xgboost`; each repetition runs every tool once in a new shuffled order. Every process runs on all CPUs of the node, the GPU's NUMA node first; the job owns the node (`--exclusive`).
- **VRAM:** peak GPU memory in use above idle, sampled from outside every 20 ms with `nvidia-smi`, for the whole process, the same for every tool.
- **RAM:** peak resident memory up to the finished tree (`peak_rss_train_bytes`: `VmHWM`, read by ./tree and by gpubench.py right after the tree is built, before evaluation; since 6febb630 for the libraries, before it their whole process).
- **GPU:** hopper's GPU 2 (H100 PCIe 80 GB), by rule (`bench/tools/cluster/job.sh`); a run on another GPU is marked out of date.
- **Test sets:** HIGGS the last 500,000 rows (UCI's split), MNIST8M the original MNIST test set (10,000).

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
