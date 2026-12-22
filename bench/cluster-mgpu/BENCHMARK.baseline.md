# Multi-GPU ./tree on hopper (4× H100 80 GB): MNIST8M, ECBDL'14, SOREL-20M

How ./tree's multi-GPU backends scale from 1 to 4 GPUs on the three largest training sets, against
one GPU (`--gpu-only`) and against epyc's 48-thread `--parallel`, and whether they all build the same tree.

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
  visible. Each dataset was staged once into `/dev/shm` (removed at the end of its job). Jobs 37 (MNIST8M),
  38 (ECBDL'14), 39 (SOREL-20M), 2026-12-20 19:10–20:08, one after the other.
- **Build:** ./tree from the working tree of 17a41cbe with the uncommitted multi-GPU code
  (`src/build/mgpu_*.cu*`, options), built 2026-12-20 19:06 (`COMMIT`: SHA-256 of the binary starts `c43cd2205382fdd3`).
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
| `--gpu-only` | 1 | 1.836 ± 0.005 | 1.64× | 1.854 ± 0.014 | 1.68× |
| `--mgpu` | 1 | 1.884 ± 0.009 | 1.60× | 1.840 ± 0.007 | 1.69× |
| `--mgpu-stream` | 1 | 1.863 ± 0.010 | 1.61× | 2.115 ± 0.196 | 1.47× |
| `--mgpu-compact` | 1 | 10.712 ± 0.010 | 0.28× | 9.778 ± 0.021 | 0.32× |
| `--mgpu` | 2 | 1.058 ± 0.013 | 2.84× | 1.062 ± 0.015 | 2.94× |
| `--mgpu-stream` | 2 | 1.139 ± 0.142 | 2.64× | 1.083 ± 0.030 | 2.88× |
| `--mgpu-compact` | 2 | 5.613 ± 0.040 | 0.54× | 5.095 ± 0.030 | 0.61× |
| `--mgpu` | 3 | 0.905 ± 0.027 | 3.32× | 0.918 ± 0.031 | 3.40× |
| `--mgpu-stream` | 3 | 0.961 ± 0.027 | 3.13× | 0.924 ± 0.021 | 3.37× |
| `--mgpu-compact` | 3 | 3.920 ± 0.024 | 0.77× | 3.599 ± 0.015 | 0.87× |
| `--mgpu` | 4 | 0.775 ± 0.027 | 3.87× | 0.822 ± 0.063 | 3.79× |
| `--mgpu-stream` | 4 | 0.796 ± 0.025 | 3.77× | 0.811 ± 0.042 | 3.85× |
| `--mgpu-compact` | 4 | 3.074 ± 0.053 | 0.98× | 2.820 ± 0.038 | 1.11× |

CART (depth ≤ 10): 13 GPU cases, identical, same as epyc (SHA-256 `68704f653e0057e6…`).

C4.5 (depth ≤ 10): 13 GPU cases, identical, same as epyc (SHA-256 `5638c03fef59ad96…`).

### ECBDL'14 (32.0M rows × 631 features, 2 classes)

| Backend | GPUs | CART mean ± std (s) | CART vs epyc | C4.5 mean ± std (s) | C4.5 vs epyc |
|---|--:|--:|--:|--:|--:|
| epyc `--parallel` (48 threads) | – | 8.555 ± 0.054 | 1.00× | 9.137 ± 0.043 | 1.00× |
| `--gpu-only` | 1 | OOM |  | OOM |  |
| `--mgpu` | 1 | OOM |  | OOM |  |
| `--mgpu-stream` | 1 | 33.451 ± 0.195 | 0.26× | 33.423 ± 0.199 | 0.27× |
| `--mgpu-compact` | 1 | 28.733 ± 0.220 | 0.30× | 22.718 ± 0.056 | 0.40× |
| `--mgpu` | 2 | 2.817 ± 0.221 | 3.04× | 2.718 ± 0.229 | 3.36× |
| `--mgpu-stream` | 2 | 2.832 ± 0.243 | 3.02× | 2.847 ± 0.215 | 3.21× |
| `--mgpu-compact` | 2 | 14.161 ± 0.072 | 0.60× | 11.066 ± 0.041 | 0.83× |
| `--mgpu` | 3 | 2.167 ± 0.024 | 3.95× | 2.178 ± 0.030 | 4.20× |
| `--mgpu-stream` | 3 | 2.202 ± 0.023 | 3.89× | 2.181 ± 0.042 | 4.19× |
| `--mgpu-compact` | 3 | 9.836 ± 0.028 | 0.87× | 7.794 ± 0.050 | 1.17× |
| `--mgpu` | 4 | 1.785 ± 0.065 | 4.79× | 1.797 ± 0.048 | 5.08× |
| `--mgpu-stream` | 4 | 1.768 ± 0.053 | 4.84× | 1.782 ± 0.032 | 5.13× |
| `--mgpu-compact` | 4 | 7.518 ± 0.055 | 1.14× | 5.980 ± 0.050 | 1.53× |

CART (depth ≤ 10): 11 GPU cases, identical, same as epyc (SHA-256 `a32d4652c7aee236…`).

C4.5 (depth ≤ 10): 11 GPU cases, identical, same as epyc (SHA-256 `afff578b474ee0b2…`).

### SOREL-20M (12.7M rows × 2,381 features, 2 classes)

| Backend | GPUs | CART mean ± std (s) | CART vs epyc | C4.5 mean ± std (s) | C4.5 vs epyc |
|---|--:|--:|--:|--:|--:|
| epyc `--parallel` (48 threads) | – | 14.445 ± 0.098 | 1.00× | 14.954 ± 0.058 | 1.00× |
| `--gpu-only` | 1 | OOM |  | OOM |  |
| `--mgpu` | 1 | OOM |  | OOM |  |
| `--mgpu-stream` | 1 | 62.487 ± 0.230 | 0.23× | 66.184 ± 0.049 | 0.23× |
| `--mgpu-compact` | 1 | OOM |  | OOM |  |
| `--mgpu` | 2 | OOM |  | OOM |  |
| `--mgpu-stream` | 2 | 19.066 ± 0.101 | 0.76× | 23.359 ± 0.540 | 0.64× |
| `--mgpu-compact` | 2 | 19.659 ± 0.075 | 0.73× | 21.643 ± 0.253 | 0.69× |
| `--mgpu` | 3 | 3.419 ± 0.048 | 4.23× | 7.195 ± 0.283 | 2.08× |
| `--mgpu-stream` | 3 | 3.552 ± 0.057 | 4.07× | 7.966 ± 0.992 | 1.88× |
| `--mgpu-compact` | 3 | 13.451 ± 0.033 | 1.07× | 15.351 ± 0.145 | 0.97× |
| `--mgpu` | 4 | 2.647 ± 0.065 | 5.46× | 7.054 ± 0.870 | 2.12× |
| `--mgpu-stream` | 4 | 2.700 ± 0.088 | 5.35× | 6.739 ± 0.406 | 2.22× |
| `--mgpu-compact` | 4 | 10.276 ± 0.028 | 1.41× | 12.615 ± 0.460 | 1.19× |

CART (depth ≤ 10): 9 GPU cases, identical, same as epyc (SHA-256 `2121eba4ef674bd1…`).

C4.5 (depth ≤ 10): 9 GPU cases, identical, same as epyc (SHA-256 `c37f682cd50646e8…`).

**Every case that fits builds the same tree as epyc's `--parallel`** (33 CART and 33 C4.5 cases; the dumps are byte-identical).

![MNIST8M](chart-mnist8m.png)
![ECBDL'14](chart-ecbdl.png)
![SOREL-20M](chart-sorel.png)

## Observations

- **`--mgpu` scales with the GPU count.** At 4 GPUs: MNIST8M 0.78–0.82 s (2.4× its 1-GPU time, 3.8–3.9× epyc),
  ECBDL'14 1.79–1.80 s (4.8–5.1× epyc), SOREL-20M CART 2.65 s (5.5× epyc). From 2 to 4 GPUs ECBDL'14 gains
  1.5–1.6×. On MNIST8M the build scales (1.36 → 0.46 s, CART) but the upload stays at about 0.25 s from 2 GPUs on,
  so 4 GPUs gain 2.2–2.4× over one, not 4×.
- **`--mgpu-stream N` runs `--mgpu N`'s in-VRAM path whenever that fits** and takes about the same time: means within
  −4.5% to +7.7% of `--mgpu N` in 16 of the 18 pairs; the two outliers are MNIST8M C4.5 on one GPU (+15%: runs 1.89,
  2.22, 2.24 s against 1.83–1.85 s) and SOREL-20M C4.5 on 3 GPUs (+11%, the noisiest case). With 3 runs this may
  be noise; worth a longer rerun before calling it a difference. Where `--mgpu N` does not fit, it is
  the only backend that runs on few GPUs, but streaming every level from host RAM is slow: ECBDL'14 on one GPU
  33.4 s (0.26× epyc), SOREL-20M on one GPU 62.5–66.2 s (0.23×) and on two 19.1–23.4 s (0.64–0.76×).
- **`--mgpu-compact` fits where `--mgpu` does not, at 3.3–5.7× `--mgpu`'s time** (SOREL-20M C4.5: 1.8×). ECBDL'14 on one GPU fits
  (28.7 s CART, 22.7 s C4.5, faster than streaming); SOREL-20M needs 2 GPUs (19.7–21.6 s, slightly slower
  than `--mgpu-stream 2` for CART, faster for C4.5). Its build (the per-node GPU sort) dominates; it beats epyc on
  4 GPUs (ECBDL'14 1.14–1.53×, SOREL-20M 1.19–1.41×, MNIST8M C4.5 1.11×; MNIST8M CART 0.98×) and on 3 GPUs only for
  ECBDL'14 C4.5 (1.17×) and SOREL-20M CART (1.07×).
- **C4.5 on SOREL-20M is 2.1–2.7× slower than CART on 3–4 GPUs** (`--mgpu 4`: 7.05 s against 2.65 s;
  build 5.1 s against 1.5 s; host RAM 143 against 114 GiB), and its runs vary more (`--mgpu 4`: 6.49–8.06 s).
  On epyc C4.5 takes only 3.5% longer than CART, and on one H100 with SOREL 4M (`--gpu-only`,
  [cluster-sorel](../cluster-sorel/BENCHMARK.md)) 14% longer. SOREL's C4.5 tree is small and lopsided (379 nodes against CART's 1,767). Not
  investigated here; a candidate for profiling the multi-GPU C4.5 path.
- **One GPU:** `--mgpu 1` on MNIST8M matches `--gpu-only` (1.84–1.88 s against 1.84–1.85 s), so the multi-GPU code
  costs nothing on one GPU.
- **Memory:** host RAM per process (peak, the parent with the loaded data): MNIST8M 24–25 GiB, ECBDL'14 76–77 GiB,
  SOREL-20M 114 GiB (CART) / 133–143 GiB (C4.5); streaming holds the spilled columns in host RAM as well
  (ECBDL'14 one GPU 154 GiB; SOREL-20M 266–295 GiB on one GPU, 192–221 GiB on two).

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
