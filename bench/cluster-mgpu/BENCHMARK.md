# Multi-GPU ./tree on hopper (4× H100 80 GB): MNIST8M, ECBDL'14, SOREL-20M

How ./tree's multi-GPU backends scale from 1 to 4 GPUs on the three largest training sets, against
one GPU (`--gpu-only`) and against epyc's 48-thread `--parallel`, and whether they all build the same tree.

**Optimized run (2026-12-21).** Every number below is from the rerun with the optimized multi-GPU backends
(`--mgpu`, `--mgpu-stream`, `--mgpu-compact`; 216/216 golden bit-identity checks, the dropped backend included, before
the run). The first run, before the optimizations (2026-12-20, jobs 37–39), is kept as `results.baseline.jsonl`,
`summary.baseline.csv`, `tables.baseline.md`, `BENCHMARK.baseline.md`, `chart-<dataset>.baseline.png` and
`logs.baseline/`; [Before and after the optimizations](#before-and-after-the-optimizations) compares the two.

- **Data:** the full training sets, `datasets/<name>/train.f32`: MNIST8M (8.1M × 784, 10 classes, 24 GiB as float32,
  ~49 GiB presorted on the GPU), ECBDL'14 (32.0M × 631, 2 classes, 75 GiB / ~151 GiB), SOREL-20M (12.7M × 2,381,
  2 classes, 113 GiB / ~226 GiB). No test set (`--no-accuracy`).
- **Protocols:** CART (`--cart -d 10`) and C4.5 (`--c45 -d 10`), depth ≤ 10, unpruned.
- **Backends:** `--gpu-only` (1 GPU); `--mgpu N` (features sharded over N GPUs, presorted columns in VRAM);
  `--mgpu-stream N` (as `--mgpu`, the columns that do not fit stream from host RAM every level; when all fit it
  is `--mgpu`'s in-VRAM path); `--mgpu-compact N` (4-byte raw columns in VRAM, sorted on the GPU per node). N = 1–4.
  Every combination was started; one that does not fit stops at once with ./tree's own
  "Not enough GPU memory" error and is recorded as `oom`.
- **Dropped backend:** both runs also had a fourth multi-GPU backend, `--mgpu-subtree`, removed on 2026-12-22 because it
  was slower than `--mgpu` in every case; its results are in [docs/experiments](../../docs/experiments/2026-12-mgpu-subtree.md).
  The job logs (`logs*/job-*.out`) still list its cases.
- **Runs:** 3 per case. Each case is one `./tree <backend> --<algo> -d 10 --repeat 3 --repeat-warmup 2.0
  --no-accuracy --dump <tmp>` process: it loads the data once and forks 3 fresh children, each with its own CUDA
  context (untimed) and a 2 s load on all 32 CPUs right before its timed tree. The time is ./tree's continuous
  training time (GPU setup with page-locked staging and upload, presort, build). The last child's phase breakdown
  (`setup buffers / allocate / upload`, `build`) is in `results.jsonl` (`phases_last`) and `summary.csv` (`last_*`).
- **Machine:** hopper, whole node (`--exclusive -c 32`), 2× Xeon Gold 6444Y, 1 TiB, 4× H100 PCIe 80 GB, all GPUs
  visible. Each dataset was staged once into `/dev/shm` (removed at the end of its job). Jobs 58 (MNIST8M),
  59 (ECBDL'14), 60 (SOREL-20M), 2026-12-21 01:44–02:33, one after the other (baseline: jobs 37–39, 2026-12-20).
- **Build:** ./tree (sm_75/sm_80/sm_90) from the working tree of 17a41cbe with the uncommitted, optimized multi-GPU
  code (`src/build/mgpu_*.cu*`, options), built 2026-12-21 01:35 (`COMMIT`: SHA-256 of the binary starts
  `49883be8470fa50f`; the baseline binary started `c43cd2205382fdd3`).
- **CPU reference:** epyc (2× EPYC 9255) `--parallel`, 48 threads, on the same training sets, the numbers the
  papers' Table I uses: MNIST8M and SOREL-20M from [cluster-cpu-scaling](../cluster-cpu-scaling/BENCHMARK.md)
  (48-thread point; 30 and 10 runs), ECBDL'14 from [cluster-ecbdl](../cluster-ecbdl/BENCHMARK.md) (30 runs);
  build 76aaaabc, 2026-12. Another machine, build and date: the speed-ups below compare servers, not code.
- **Tree check:** the SHA-256 of every case's `--dump` (the last child's tree) against every other case of the
  same dataset and algorithm, and against the trees of the epyc reference runs (`tree_sha256` in their `results.jsonl`).

## Results

Mean ± standard deviation of 3 runs (s); "vs epyc": epyc's mean divided by this one (> 1: faster than epyc).
OOM: does not fit in the GPUs' memory (./tree refuses before training).

### MNIST8M (8.1M rows × 784 features, 10 classes)

| Backend | GPUs | CART mean ± std (s) | CART vs epyc | C4.5 mean ± std (s) | C4.5 vs epyc |
|---|--:|--:|--:|--:|--:|
| epyc `--parallel` (48 threads) | – | 3.005 ± 0.044 | 1.00× | 3.118 ± 0.041 | 1.00× |
| `--gpu-only` | 1 | 1.850 ± 0.010 | 1.62× | 1.833 ± 0.009 | 1.70× |
| `--mgpu` | 1 | 2.087 ± 0.184 | 1.44× | 1.847 ± 0.032 | 1.69× |
| `--mgpu-stream` | 1 | 1.860 ± 0.037 | 1.62× | 1.836 ± 0.006 | 1.70× |
| `--mgpu-compact` | 1 | 7.082 ± 0.050 | 0.42× | 6.858 ± 0.016 | 0.45× |
| `--mgpu` | 2 | 1.070 ± 0.016 | 2.81× | 1.117 ± 0.119 | 2.79× |
| `--mgpu-stream` | 2 | 1.058 ± 0.020 | 2.84× | 1.114 ± 0.082 | 2.80× |
| `--mgpu-compact` | 2 | 3.773 ± 0.027 | 0.80× | 3.853 ± 0.043 | 0.81× |
| `--mgpu` | 3 | 0.906 ± 0.030 | 3.32× | 0.902 ± 0.046 | 3.46× |
| `--mgpu-stream` | 3 | 0.898 ± 0.015 | 3.35× | 0.945 ± 0.040 | 3.30× |
| `--mgpu-compact` | 3 | 2.691 ± 0.039 | 1.12× | 2.931 ± 0.007 | 1.06× |
| `--mgpu` | 4 | 0.774 ± 0.070 | 3.88× | 0.780 ± 0.022 | 4.00× |
| `--mgpu-stream` | 4 | 0.746 ± 0.052 | 4.03× | 0.736 ± 0.022 | 4.23× |
| `--mgpu-compact` | 4 | 2.211 ± 0.055 | 1.36× | 2.410 ± 0.015 | 1.29× |

CART (depth ≤ 10): 13 GPU cases, identical, same as epyc (SHA-256 `68704f653e0057e6…`).

C4.5 (depth ≤ 10): 13 GPU cases, identical, same as epyc (SHA-256 `5638c03fef59ad96…`).

### ECBDL'14 (32.0M rows × 631 features, 2 classes)

| Backend | GPUs | CART mean ± std (s) | CART vs epyc | C4.5 mean ± std (s) | C4.5 vs epyc |
|---|--:|--:|--:|--:|--:|
| epyc `--parallel` (48 threads) | – | 8.555 ± 0.054 | 1.00× | 9.137 ± 0.043 | 1.00× |
| `--gpu-only` | 1 | OOM |  | OOM |  |
| `--mgpu` | 1 | OOM |  | OOM |  |
| `--mgpu-stream` | 1 | 27.032 ± 0.109 | 0.32× | 27.452 ± 0.056 | 0.33× |
| `--mgpu-compact` | 1 | 25.434 ± 0.024 | 0.34× | 20.148 ± 0.007 | 0.45× |
| `--mgpu` | 2 | 2.850 ± 0.245 | 3.00× | 2.857 ± 0.247 | 3.20× |
| `--mgpu-stream` | 2 | 2.833 ± 0.236 | 3.02× | 2.864 ± 0.230 | 3.19× |
| `--mgpu-compact` | 2 | 12.955 ± 0.046 | 0.66× | 10.342 ± 0.264 | 0.88× |
| `--mgpu` | 3 | 2.261 ± 0.019 | 3.78× | 2.279 ± 0.050 | 4.01× |
| `--mgpu-stream` | 3 | 2.187 ± 0.046 | 3.91× | 2.173 ± 0.026 | 4.20× |
| `--mgpu-compact` | 3 | 8.972 ± 0.033 | 0.95× | 7.270 ± 0.021 | 1.26× |
| `--mgpu` | 4 | 1.820 ± 0.118 | 4.70× | 1.751 ± 0.068 | 5.22× |
| `--mgpu-stream` | 4 | 1.794 ± 0.058 | 4.77× | 1.778 ± 0.062 | 5.14× |
| `--mgpu-compact` | 4 | 6.903 ± 0.064 | 1.24× | 5.795 ± 0.047 | 1.58× |

CART (depth ≤ 10): 11 GPU cases, identical, same as epyc (SHA-256 `a32d4652c7aee236…`).

C4.5 (depth ≤ 10): 11 GPU cases, identical, same as epyc (SHA-256 `afff578b474ee0b2…`).

### SOREL-20M (12.7M rows × 2,381 features, 2 classes)

| Backend | GPUs | CART mean ± std (s) | CART vs epyc | C4.5 mean ± std (s) | C4.5 vs epyc |
|---|--:|--:|--:|--:|--:|
| epyc `--parallel` (48 threads) | – | 14.445 ± 0.098 | 1.00× | 14.954 ± 0.058 | 1.00× |
| `--gpu-only` | 1 | OOM |  | OOM |  |
| `--mgpu` | 1 | OOM |  | OOM |  |
| `--mgpu-stream` | 1 | 49.973 ± 0.106 | 0.29× | 50.317 ± 0.072 | 0.30× |
| `--mgpu-compact` | 1 | OOM |  | OOM |  |
| `--mgpu` | 2 | OOM |  | OOM |  |
| `--mgpu-stream` | 2 | 19.059 ± 0.400 | 0.76× | 19.143 ± 0.318 | 0.78× |
| `--mgpu-compact` | 2 | 17.714 ± 0.024 | 0.82× | 14.583 ± 0.194 | 1.03× |
| `--mgpu` | 3 | 3.363 ± 0.106 | 4.30× | 3.566 ± 0.068 | 4.19× |
| `--mgpu-stream` | 3 | 3.388 ± 0.068 | 4.26× | 3.560 ± 0.094 | 4.20× |
| `--mgpu-compact` | 3 | 12.260 ± 0.067 | 1.18× | 10.174 ± 0.083 | 1.47× |
| `--mgpu` | 4 | 2.688 ± 0.010 | 5.37× | 2.736 ± 0.075 | 5.47× |
| `--mgpu-stream` | 4 | 2.578 ± 0.036 | 5.60× | 2.798 ± 0.080 | 5.34× |
| `--mgpu-compact` | 4 | 9.261 ± 0.055 | 1.56× | 7.679 ± 0.018 | 1.95× |

CART (depth ≤ 10): 9 GPU cases, identical, same as epyc (SHA-256 `2121eba4ef674bd1…`).

C4.5 (depth ≤ 10): 9 GPU cases, identical, same as epyc (SHA-256 `c37f682cd50646e8…`).

**Every case that fits builds the same tree as epyc's `--parallel`** (33 CART and 33 C4.5 cases; the dumps are byte-identical).

![MNIST8M](chart-mnist8m.png)
![ECBDL'14](chart-ecbdl.png)
![SOREL-20M](chart-sorel.png)

## Before and after the optimizations

Mean of 3 runs (s), first run (2026-12-20, before) against this one (2026-12-21, after); "gain": before ÷ after
(> 1: the optimized code is faster). Same machine, same protocol, same trees.

### MNIST8M: before → after

| Backend | GPUs | CART before | CART after | CART gain | C4.5 before | C4.5 after | C4.5 gain |
|---|--:|--:|--:|--:|--:|--:|--:|
| `--gpu-only` | 1 | 1.835 | 1.850 | 0.99× | 1.854 | 1.833 | 1.01× |
| `--mgpu` | 1 | 1.884 | 2.087 | 0.90× | 1.840 | 1.847 | 1.00× |
| `--mgpu-stream` | 1 | 1.863 | 1.860 | 1.00× | 2.115 | 1.836 | 1.15× |
| `--mgpu-compact` | 1 | 10.712 | 7.082 | 1.51× | 9.778 | 6.858 | 1.43× |
| `--mgpu` | 2 | 1.058 | 1.070 | 0.99× | 1.062 | 1.117 | 0.95× |
| `--mgpu-stream` | 2 | 1.139 | 1.058 | 1.08× | 1.083 | 1.114 | 0.97× |
| `--mgpu-compact` | 2 | 5.613 | 3.773 | 1.49× | 5.095 | 3.853 | 1.32× |
| `--mgpu` | 3 | 0.905 | 0.906 | 1.00× | 0.918 | 0.901 | 1.02× |
| `--mgpu-stream` | 3 | 0.961 | 0.898 | 1.07× | 0.924 | 0.945 | 0.98× |
| `--mgpu-compact` | 3 | 3.920 | 2.691 | 1.46× | 3.599 | 2.931 | 1.23× |
| `--mgpu` | 4 | 0.775 | 0.774 | 1.00× | 0.822 | 0.780 | 1.05× |
| `--mgpu-stream` | 4 | 0.796 | 0.746 | 1.07× | 0.811 | 0.736 | 1.10× |
| `--mgpu-compact` | 4 | 3.074 | 2.211 | 1.39× | 2.820 | 2.410 | 1.17× |

### ECBDL'14: before → after

| Backend | GPUs | CART before | CART after | CART gain | C4.5 before | C4.5 after | C4.5 gain |
|---|--:|--:|--:|--:|--:|--:|--:|
| `--mgpu-stream` | 1 | 33.451 | 27.032 | 1.24× | 33.423 | 27.452 | 1.22× |
| `--mgpu-compact` | 1 | 28.733 | 25.434 | 1.13× | 22.718 | 20.148 | 1.13× |
| `--mgpu` | 2 | 2.817 | 2.850 | 0.99× | 2.718 | 2.857 | 0.95× |
| `--mgpu-stream` | 2 | 2.832 | 2.833 | 1.00× | 2.847 | 2.864 | 0.99× |
| `--mgpu-compact` | 2 | 14.162 | 12.955 | 1.09× | 11.066 | 10.342 | 1.07× |
| `--mgpu` | 3 | 2.167 | 2.261 | 0.96× | 2.178 | 2.279 | 0.96× |
| `--mgpu-stream` | 3 | 2.202 | 2.187 | 1.01× | 2.181 | 2.173 | 1.00× |
| `--mgpu-compact` | 3 | 9.836 | 8.972 | 1.10× | 7.794 | 7.270 | 1.07× |
| `--mgpu` | 4 | 1.785 | 1.820 | 0.98× | 1.798 | 1.751 | 1.03× |
| `--mgpu-stream` | 4 | 1.768 | 1.794 | 0.99× | 1.782 | 1.778 | 1.00× |
| `--mgpu-compact` | 4 | 7.518 | 6.903 | 1.09× | 5.980 | 5.795 | 1.03× |

### SOREL-20M: before → after

| Backend | GPUs | CART before | CART after | CART gain | C4.5 before | C4.5 after | C4.5 gain |
|---|--:|--:|--:|--:|--:|--:|--:|
| `--mgpu-stream` | 1 | 62.487 | 49.973 | 1.25× | 66.184 | 50.317 | 1.32× |
| `--mgpu-stream` | 2 | 19.067 | 19.059 | 1.00× | 23.359 | 19.143 | 1.22× |
| `--mgpu-compact` | 2 | 19.659 | 17.714 | 1.11× | 21.643 | 14.583 | 1.48× |
| `--mgpu` | 3 | 3.419 | 3.363 | 1.02× | 7.195 | 3.566 | 2.02× |
| `--mgpu-stream` | 3 | 3.552 | 3.388 | 1.05× | 7.966 | 3.560 | 2.24× |
| `--mgpu-compact` | 3 | 13.450 | 12.260 | 1.10× | 15.351 | 10.174 | 1.51× |
| `--mgpu` | 4 | 2.647 | 2.688 | 0.98× | 7.054 | 2.736 | 2.58× |
| `--mgpu-stream` | 4 | 2.700 | 2.578 | 1.05× | 6.739 | 2.798 | 2.41× |
| `--mgpu-compact` | 4 | 10.276 | 9.261 | 1.11× | 12.616 | 7.679 | 1.64× |
- **Where the optimizations pay off:** SOREL-20M C4.5 on 3–4 GPUs, 2.0–2.6× faster (`--mgpu 4` 7.05 → 2.74 s,
  `--mgpu-stream 4` 6.74 → 2.80 s); `--mgpu-compact` everywhere, 1.03–1.64× (MNIST8M 1.17–1.51×, SOREL-20M 1.10–1.64×,
  ECBDL'14 1.03–1.13×); streaming from host RAM, 1.22–1.32× (ECBDL'14 on 1 GPU 33.4 → 27.0–27.5 s, SOREL-20M on 1 GPU
  62.5–66.2 → 50.0–50.3 s, SOREL-20M C4.5 on 2 GPUs 23.4 → 19.1 s; SOREL-20M CART on 2 GPUs unchanged at 19.1 s).
- **Unchanged within noise:** `--gpu-only` and the in-VRAM `--mgpu` / `--mgpu-stream` paths on MNIST8M, ECBDL'14 and
  SOREL-20M CART (0.95–1.10×, plus the two below; the last run's build is +1% to −9% of the baseline's, mostly
  −0–5%). MNIST8M C4.5 `--mgpu-stream 1` is 1.15× only because its baseline had two slow runs. The largest drops
  are upload, not build:
  MNIST8M CART `--mgpu 1` 0.90× (runs 2–3 uploaded in 0.79 s against 0.48 s, build 1.35 s both times; run 1 1.88 s
  equals the baseline) and ECBDL'14 `--mgpu 3` 0.96× (upload 0.90–0.94 against 0.86–0.87 s, build 1.22 s both times).
  hopper's upload is known to vary between runs.

## Observations

- **`--mgpu` scales with the GPU count.** At 4 GPUs: MNIST8M 0.77–0.78 s (2.4× `--gpu-only`, 3.9–4.0× epyc),
  ECBDL'14 1.75–1.82 s (4.7–5.2× epyc), SOREL-20M 2.69–2.74 s (5.4–5.5× epyc, now for C4.5 as well as CART).
  From 2 to 4 GPUs ECBDL'14 gains 1.6×. On MNIST8M the build scales (1.35 → 0.44 s, CART) but the upload stays at
  about 0.24–0.30 s from 2 GPUs on, so 4 GPUs gain 2.4× over one, not 4×.
- **`--mgpu-stream N` runs `--mgpu N`'s in-VRAM path whenever that fits** and takes about the same time: means within
  −5.5% to +4.8% of `--mgpu N` in 17 of the 18 pairs; the outlier (MNIST8M CART on one GPU, −11%) is `--mgpu 1`'s slow
  upload above. Where `--mgpu N` does not fit, streaming is the only backend that runs on few GPUs, and still slow:
  ECBDL'14 on one GPU 27.0–27.5 s (0.32–0.33× epyc), SOREL-20M on one GPU 50.0–50.3 s (0.29–0.30×) and on two
  19.1 s (0.76–0.78×).
- **`--mgpu-compact` fits where `--mgpu` does not, at 2.8–4.5× `--mgpu`'s time.** ECBDL'14 on one GPU fits
  (25.4 s CART, 20.1 s C4.5, faster than streaming); SOREL-20M needs 2 GPUs (17.7 s CART, 14.6 s C4.5, both now faster
  than `--mgpu-stream 2`). Its build (the per-node GPU sort) still dominates. It beats epyc on 4 GPUs everywhere
  (MNIST8M 1.29–1.36×, ECBDL'14 1.24–1.58×, SOREL-20M 1.56–1.95×) and on 3 GPUs except ECBDL'14 CART (0.95×);
  SOREL-20M C4.5 on 2 GPUs matches epyc (1.03×).
- **The SOREL-20M C4.5 slowdown of the first run is gone.** `--mgpu 4`: C4.5 2.74 s against CART 2.69 s (was
  7.05 s against 2.65 s), build 1.51 s against 1.38 s (was 5.1 s), runs 2.67–2.82 s (was 6.49–8.06 s), host RAM
  114 GiB like CART (was 143 GiB). On epyc C4.5 takes 3.5% longer than CART; on 4 H100s now 2%.
- **One GPU:** `--mgpu 1` and `--mgpu-stream 1` on MNIST8M match `--gpu-only` (1.83–1.86 s, except `--mgpu 1` CART's
  two slow uploads), so the multi-GPU code costs nothing on one GPU.
- **Memory:** host RAM per process (peak, the parent with the loaded data): MNIST8M 24–25 GiB, ECBDL'14 76–77 GiB,
  SOREL-20M 114 GiB for both algorithms (C4.5 was 133–143 GiB); streaming holds the spilled columns in host RAM as
  well (ECBDL'14 one GPU 153 GiB; SOREL-20M 265 GiB on one GPU, 190 GiB on two).

## Files and how to rerun

- `run_mgpu.py` runs one dataset (every case, CART then C4.5) and appends one JSON line per case to `results.jsonl`;
  `job.sh` is its SLURM job (hopper, whole node, `-c 32`, `/dev/shm` staging removed on exit). From the repository root:

      echo "$(git describe --always --dirty) tree-sha256 $(sha256sum tree | cut -c1-16)" > bench/cluster-mgpu/COMMIT
      j1=$(sbatch --parsable -J mgpu-mnist8m bench/cluster-mgpu/job.sh mnist8m)
      j2=$(sbatch --parsable -J mgpu-ecbdl -d afterany:$j1 bench/cluster-mgpu/job.sh ecbdl)
      sbatch -J mgpu-sorel -d afterany:$j2 bench/cluster-mgpu/job.sh sorel

  (`run_mgpu.py <dataset> --only REGEX` reruns some cases; the last line of a case in `results.jsonl` wins.)
- `chart_mgpu.py` writes `summary.csv` (every case, with mean/std/min/max, speed-up vs epyc, tree hash checks and the last
  run's phases), `tables.md` (the tables above) and `chart-<dataset>.png`:

      bench/tools/.venv/bin/python bench/cluster-mgpu/chart_mgpu.py

- `logs/<dataset>/<case>.log`: each case's full ./tree output; `logs/job-<id>.out`: the jobs' progress.
