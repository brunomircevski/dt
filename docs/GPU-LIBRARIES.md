# ./tree against GPU tree libraries

How `./tree --gpu-only` and `--hybrid` are compared with cuML and XGBoost, what is
timed on each side and where the comparison is still not even. Results,
settings and the scripts are in
[bench/cluster-gpu-vs-others](../bench/cluster-gpu-vs-others/BENCHMARK.md)
(one CART tree per fresh process, depth ≤ 10, no pruning, hopper's H100;
2026-12-22, jobs 634 and 641, 30 runs a case, all five GPU datasets and HIGGS at
depth ≤ 30, the runs in
[cluster-final-2026-12](../bench/cluster-final-2026-12/BENCHMARK.md)).

## The result in one sentence

In a fresh process, `./tree --gpu-only` trains an **exact** CART tree (every
distinct value tested, byte-identical to the CPU backends) of depth ≤ 10 on
one H100 **2.2–3.6× faster than cuML 26.10** and **2.2–4.4× faster than
XGBoost 3.4.1** on SUSY, HIGGS, MNIST8M, ECBDL'14 15M and SOREL 4M, from the
same host data through the same upload code. cuML and XGBoost split only at 128 and 256 histogram bins: their
trees are comparable, not identical, and their test accuracy is within 0.18
points. The totals are the comparison; each tool's phases have its own
boundaries and only explain where its time goes.

On a deep tree the gap widens: HIGGS at depth ≤ 30 (2.2M nodes) takes
`./tree --hybrid` 0.60 s and `--gpu-only` 0.85 s, cuML 3.6 s (4.2× `--gpu-only`) and
XGBoost 24.0 s (28.1×). There the libraries' trees are 8–21% larger and test
0.58 points lower.

## Why the design is faster

Each feature is presorted once into 8-byte `(value, row | class)` entries, the
tree grows level by level, and every node's rows stay contiguous in every
column ([CUDA.md](CUDA.md)). A level costs about three streaming passes over
`8·n·F` bytes (sweep: read; partition: read and write), ~24 bytes per value,
with no row-index gathers, no binning and no per-node histograms: the cost
grows with rows, not with nodes × bins.

Histogram libraries bin first and then build per-node class × bin × feature
histograms. XGBoost's binning is a separate, measured step
(`QuantileDMatrix`: 0.13 s on HIGGS, 2.3 s on MNIST8M). cuML computes its
128 quantiles from a row sample inside its fit (about 0.2 ms of GPU time,
`nsys`), so its time is almost all tree construction. A per-kernel comparison
of the libraries' tree construction with ./tree's has not been made.

## What is timed

The same for every tool (`bench/tools/cluster/gpubench.py` for the libraries, ./tree's
`train total`):

- **Not timed:** reading the data into host RAM as column-major float32 (and
  the labels; XGBoost's float32 or one-hot labels are made here), importing
  the library, and the bare CUDA context (`cudaFree(0)`; ./tree makes it on a
  thread while the input loads, printed as `gpu startup`).
  `CUDA_MODULE_LOADING=LAZY`, CUDA's default, so each tool loads the kernels
  it uses inside the timed part.
- **Timed:** from the host arrays to the finished tree, as a timeline: when
  each section started and ended (BENCHMARK.md, "The sections").

| Category | ./tree | cuML | XGBoost |
|---|---|---|---|
| set-up | staging buffers (one 128 MiB block, also `--hybrid`'s first hand-off buffer; the second only when a hand-off needs it), copy threads; device memory; the x·log x table and its copy | staging buffers, copy threads | the same |
| upload | labels and columns through the staging buffers | the same code (`bench/tools/adapters/uploader.cpp`) | the same |
| prepare | the presort: its GPU kernels' span (CUDA events), during the upload | input checks: NaN/inf scan, classes, lazy kernel loading | `QuantileDMatrix(max_bin=256)`, then the raw device copy is freed |
| build | all levels, the hand-offs, the host tree; `--hybrid`'s CPU subtrees as their own span | `_fit_forest`: row-sample quantiles, then the tree | `xgb.train`, one round |

  ./tree records its sections always (`src/core/timeline.h`, a clock read per
  section and three CUDA events) and prints them as `span` lines; every
  library section ends with `cudaDeviceSynchronize`.

- One fresh process per run, no warm-up, exactly one tree. The tools'
  runs are interleaved in a new shuffled order each repetition (one
  `bench/tools/run.py` per dataset).
- VRAM: peak `nvidia-smi` memory above idle, sampled from outside every
  10 ms for every tool, within its training window (the same as the whole
  process's peak in every case measured).
- Prediction, accuracy and the tree walk run after the timer.

## Fairness

**Matched:** the same rows, features and depth limit, no sampling, no pruning;
the same GPU (hopper's H100, GPU 2) on an exclusive node; the same host data
in the same layout (column-major float32); the same upload code (one
128 MiB huge-page block registered with CUDA on the GPU's NUMA node, used as
4 buffers of 32 MiB, up to 32 copy threads pinned to its CPUs, asynchronous
copies; `src/build/pinned_host.h` since 2026-12-19, before which the
libraries' copy allocated 4 `cudaMallocHost` buffers, 35–40 ms slower; each library row records
`uploader_cpus`, and gpubench.py stops if they are unpinned); the same untimed start-up (import and bare
context) and the same lazy kernel loading; every tool pays its own
preprocessing (presort against binning) and allocations inside the timer.

**Still in ./tree's favour:**

1. **CPU threads:** `--hybrid` finishes small subtrees on every CPU of the
   node (32 on hopper) while the GPU goes on. `--gpu-only`, the bar the ratios are
   taken against, uses the CPUs only to drive the GPU and for the upload, as
   the libraries do with `uploader.cpp`. cuML's tree uses about one host
   thread; XGBoost's binning runs on the GPU.
2. **Overlap of upload and presort:** ./tree presorts each feature while the
   next ones upload. The libraries cannot start before their whole input is on
   the GPU. This is part of ./tree's design and is drawn as two lanes on the
   chart.

**In the libraries' favour:**

1. **Bins:** 128 (cuML) and 256 (XGBoost) candidate splits per feature against
   every distinct value. Their trees differ from the exact tree in a few nodes
   on HIGGS (2,039 and 2,031 against 2,029) and are the same size on MNIST8M.
2. **VRAM:** cuML needs half of ./tree's memory (25 against 48 GiB on
   MNIST8M). XGBoost needs more (73 GiB with its default histogram cache).

**What changed on 2026-11-18:** until then each library uploaded its input its
own way inside its fit (cuML from pageable row-major NumPy, which on MNIST8M
made its first fit 18 s), ./tree had the only staged upload, and the bench
also ran a warm variant (a process's second fit), forests of 10 and the A100
node. Those results are in git history up to 8ba60fae.

**C4.5 has no GPU competitor.** No public GPU C4.5 exists, and an entropy
(information-gain) tree is a different algorithm (no gain ratio, MDL threshold
cost or MinSplit), so the libraries run CART only.

## Caveats to state

* **One exact sweep, no mixed precision:** the grower scores every cut the
  boundary-point rule and the tile bound leave in double precision
  (the H100 runs FP64 at half the FP32 rate). Consumer GPUs (FP64 about 64×
  slower) are not a target.
* **./tree --hybrid is a CPU + GPU hybrid:** nodes below `--handoff-rows`
  (10 × features within [1024, 16384], with a depth limit D at most 2^D and
  4096) go to the CPU.
  At depth 10 on these datasets it takes the same time as `--gpu-only`
  (within 5%; its hand-off buffers share the upload block since 1f68e858);
  at depth 30 on HIGGS its build is 0.25 s shorter, 1.42× faster in all.
* **Memory cost of exactness:** ./tree keeps presorted 8-byte entries for every
  value: more VRAM than cuML on every dataset, less than XGBoost on MNIST8M.
* **Depth:** against the GPU libraries the lead grows with depth (HIGGS:
  3.2–3.3× at depth 10, 4.2× and 28.1× at depth 30), because their build
  works per node. Against ./tree's own CPU backend it shrinks (HIGGS CART
  against epyc: 2.4× at depth 10; about 1.1× without a limit, on the older code), and depth 10 underfits
  ([PERFORMANCE.md](PERFORMANCE.md#october-2026-what-the-benchmarks-showed-mordor3-cluster)).
  State the depth with every figure.
* **Single tree:** cuML is designed for forests, XGBoost for boosting; the
  target here is one exact tree.

## Experiments still missing

1. **Per-kernel profile of tree construction** for all three tools (`nsys`),
   to compare the libraries' histogram kernels with ./tree's sweep and
   partition.
2. **Clean ablation** on one commit: a `--handoff-rows` sweep and a
   `--threads` sweep; the bitmap, fused next-level histograms, tile bound
   and asynchronous hand-off ring would need compile-time switches.
