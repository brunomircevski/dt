# hybrid-vs-gpu-only: ./tree's CUDA hybrid against GPU only, by depth

![ampere](chart-ampere.png)

![hopper](chart-hopper.png)

**What.** ./tree `--hybrid` (a node with fewer rows than `--handoff-rows` is
copied to the host and its subtree grown by the CPU threads while the GPU goes
on with the next level) against `--gpu-only` (every node, down to the leaves, on
the GPU). CART and C4.5 without pruning, grown to depth 5, 10, 15, 20, 25, 30
and without a depth limit, 30 runs a case on both nodes, on three of the paper's datasets, chosen by a screen of five
([below](#earlier-measurements-95b6d77)): HIGGS (10.5M rows × 28 features),
where the hybrid's lead was the largest; SOREL-20M's 4M sample (4M × 2,381),
where it was the smallest; and MNIST8M (8.1M × 784) in between. The trees are
the same in both modes (node counts under each group). The hybrid runs at the
fastest `--handoff-rows` of a sweep on the same node, dataset and depth
limit, stored in `bench/tools/handoff/handoff_rows.json`: depths 5 and 10
take the depth-10 sweep's value, depths 15–30 and no limit their own
([the 2026-11-24 re-sweep](../tools/handoff/RESWEEP-2026-11.md), SOREL 4M below 4096 on 2026-11-25; before it,
depths 15–30 ran at the no-limit value, see [the sweep](#--handoff-rows-the-sweep))
([bench/tools/README.md](../tools/README.md#the-hybrids-hand-off-size)).

**Where.** The whole node (`--exclusive`), one GPU, every CPU of the node:
ampere, A100 80 GB PCIe (GPU 0, NUMA node 0), 48 threads (CPUs 0–23, then
24–47); hopper, H100 PCIe (GPU 2, NUMA node 1), 32 threads (16–31, then 0–15).
The GPU's socket's CPUs come first and the memory is not bound
([bench/tools/cluster/README.md](../tools/cluster/README.md#settings-specific-to-the-cluster)).

**When.** ./tree 76aaaabc (the code of the papers, the same trees),
2026-12-17, 30 runs a case, the data staged in RAM (`/dev/shm`) and a 2 s CPU
warm-up before every run ([bench/tools/README.md](../tools/README.md)):
hopper jobs 342 (MNIST8M, SOREL 4M) and 343 (HIGGS), ampere job 345. Each
dataset is one `run.py` with both modes, their runs interleaved (each
repetition a new shuffled order), so a slow stretch of the node hits both
alike; the hybrid at the `--handoff-rows` of
`bench/tools/handoff/handoff_rows.json` (unchanged since the 2026-11-24/25
re-sweep). The CUDA runs time ./tree's GPU setup (memory pool, staging
buffers): only the bare CUDA context is untimed
([bench/tools/README.md](../tools/README.md#how-time-is-measured)). Since
1f68e858 (proposal 5) the hybrid's hand-off buffers share GPU only's upload
block, so the two setups are the same. hopper is shared with other users'
jobs on its other GPUs, and its upload from host memory is bimodal (fast or
about 0.2–0.3 s slower on MNIST8M, run to run); its runs spread more than
ampere's. The MNIST8M profile is from 2026-12-15 (./tree 8e83e7b0, `src/` as
76aaaabc; 10 runs a case, no warm-up, from NFS). The sweep (both nodes) is
from 2026-11-15/16; SOREL 4M's was cut short to save time: ampere skipped
1024 and 2048, hopper 2048 (the curve falls steadily from 512 to 16384, so
they could not have won); the job was resubmitted with the remaining values
and kept the ones already measured. The 10-run results of 2026-11-23/25
(7f98876f, 0b6ff509, cfd18321; the hybrid's setup then 0.10–0.23 s longer
than GPU only's) are in git at bc69f7ed; hopper 81bf6e6c (2026-11-19) and
ampere f53347a9 (2026-11-15/16, GPU setup untimed) at 2c9ff876; hopper's
f53347a9 runs at 84b4c67e; the runs before (95b6d77, 3 runs a case,
2026-11-06/08) at 1e655067.

## Results

Mean training time of the runs (GPU setup, presort, build and the steps
between them, from the timeline: the continuous interval of 2026-12-19,
`bench/tools/continuous_train.py`; not reading the data), 30 a case on both nodes. Hybrid / GPU only, GPU only / hybrid in
brackets (above 1: the hybrid is faster).

### ampere

| Depth | HIGGS CART | HIGGS C4.5 | MNIST8M CART | MNIST8M C4.5 | SOREL 4M CART | SOREL 4M C4.5 |
|---|---|---|---|---|---|---|
| 5 | 0.135 / 0.133 s (0.98×) | 0.146 / 0.145 s (1.00×) | 1.89 / 1.88 s (1.00×) | 1.91 / 1.90 s (0.99×) | 2.70 / 2.65 s (0.98×) | 3.01 / 3.04 s (1.01×) |
| 10 | 0.181 / 0.179 s (0.99×) | 0.206 / 0.205 s (1.00×) | 2.91 / 2.88 s (0.99×) | 2.88 / 2.89 s (1.00×) | 3.91 / 3.88 s (0.99×) | 4.21 / 4.20 s (1.00×) |
| 15 | 0.276 / 0.281 s (1.02×) | 0.279 / 0.295 s (1.06×) | 4.29 / 4.75 s (1.11×) | 3.98 / 4.22 s (1.06×) | 5.15 / 5.37 s (1.04×) | 5.39 / 5.43 s (1.01×) |
| 20 | 0.394 / 0.531 s (1.35×) | 0.357 / 0.465 s (1.30×) | 5.26 / 7.02 s (1.33×) | 5.03 / 5.99 s (1.19×) | 6.31 / 7.02 s (1.11×) | 6.56 / 6.67 s (1.02×) |
| 25 | 0.541 / 0.878 s (1.62×) | 0.459 / 0.699 s (1.52×) | 5.97 / 8.66 s (1.45×) | 5.93 / 7.80 s (1.32×) | 7.29 / 8.64 s (1.18×) | 7.71 / 7.91 s (1.03×) |
| 30 | 0.658 / 1.20 s (1.82×) | 0.495 / 0.925 s (1.87×) | 6.62 / 9.82 s (1.48×) | 6.71 / 9.46 s (1.41×) | 8.28 / 10.0 s (1.21×) | 8.86 / 9.12 s (1.03×) |
| none | 0.758 / 1.56 s (2.05×) | 0.644 / 1.49 s (2.31×) | 9.91 / 14.4 s (1.45×) | 11.6 / 17.4 s (1.50×) | 27.3 / 31.8 s (1.17×) | 69.5 / 75.1 s (1.08×) |

### hopper

| Depth | HIGGS CART | HIGGS C4.5 | MNIST8M CART | MNIST8M C4.5 | SOREL 4M CART | SOREL 4M C4.5 |
|---|---|---|---|---|---|---|
| 5 | 0.126 / 0.129 s (1.03×) | 0.136 / 0.138 s (1.02×) | 1.12 / 1.25 s (1.12×) | 1.14 / 1.30 s (1.14×) | 1.74 / 1.75 s (1.00×) | 2.07 / 2.06 s (1.00×) |
| 10 | 0.162 / 0.156 s (0.96×) | 0.181 / 0.180 s (1.00×) | 1.89 / 2.04 s (1.08×) | 1.87 / 2.06 s (1.11×) | 2.60 / 2.56 s (0.99×) | 2.87 / 2.89 s (1.01×) |
| 15 | 0.223 / 0.232 s (1.04×) | 0.237 / 0.248 s (1.05×) | 2.93 / 3.69 s (1.26×) | 2.71 / 3.16 s (1.17×) | 3.40 / 3.60 s (1.06×) | 3.66 / 3.77 s (1.03×) |
| 20 | 0.382 / 0.429 s (1.12×) | 0.312 / 0.392 s (1.26×) | 3.82 / 5.80 s (1.52×) | 3.52 / 4.73 s (1.34×) | 4.25 / 4.91 s (1.15×) | 4.54 / 4.61 s (1.02×) |
| 25 | 0.548 / 0.676 s (1.24×) | 0.405 / 0.596 s (1.47×) | 4.44 / 7.30 s (1.64×) | 4.24 / 6.59 s (1.56×) | 4.99 / 6.06 s (1.22×) | 5.31 / 5.49 s (1.03×) |
| 30 | 0.662 / 0.884 s (1.34×) | 0.490 / 0.795 s (1.62×) | 4.93 / 8.19 s (1.66×) | 4.93 / 8.29 s (1.68×) | 5.67 / 7.12 s (1.26×) | 6.11 / 6.40 s (1.05×) |
| none | 0.759 / 1.17 s (1.54×) | 0.648 / 1.39 s (2.14×) | 7.39 / 11.8 s (1.60×) | 8.77 / 14.9 s (1.70×) | 18.6 / 22.3 s (1.20×) | 48.1 / 52.2 s (1.09×) |

- **Up to depth 10 the two modes are alike.** Both time their GPU setup,
  now the same (ampere: HIGGS 0.09–0.10 s, MNIST8M 1.10–1.14 s, SOREL 4M
  1.6–2.0 s in both modes), and the builds are the same: GPU only / hybrid
  0.96–1.03× on ampere and on hopper's HIGGS and SOREL 4M. hopper's MNIST8M
  hybrid is 1.08–1.14× faster at depths 5 and 10 only by its setup (0.53–0.58
  against 0.70–0.74 s): its upload was more often the fast one (the
  [profile](#who-is-working-mnist8m-profiled) times both setups at 0.84 s).
  Before 1f68e858 GPU only won these trees by the hybrid's longer setup
  (HIGGS 0.57–0.69×).
- **Deeper, the hybrid leads**, from depth 15 on nearly everywhere: HIGGS
  1.02–1.06× at 15 and 1.12–1.35× at 20; MNIST8M 1.06–1.26× at 15 and
  1.19–1.52× at 20; SOREL 4M's CART 1.04–1.06× at 15, its C4.5 within 1–5% of
  GPU only up to depth 30. Without a depth limit, on hopper HIGGS 1.54×
  (CART) and 2.14× (C4.5), MNIST8M 1.60× and 1.70×, SOREL 4M 1.20× and 1.09×;
  on ampere HIGGS 2.05× and 2.31×, MNIST8M 1.45× and 1.50×, SOREL 4M 1.17×
  and 1.08×. Before d2957ff2 (95b6d77) HIGGS was 4.3–4.9×.
- **The runs spread** (slowest over fastest) up to 10% on ampere (HIGGS
  20%, in runs of 0.13–1.6 s) and up to 36% on hopper (HIGGS 66%: a few slow
  runs of the shallow trees, 0.12–0.2 s), mostly its bimodal upload.
- **GPU only got faster in the deep trees since 95b6d77**: at no limit
  HIGGS CART 3.97 → 1.56 s on ampere and 4.01 → 1.17 s on hopper, MNIST8M
  CART 29.6 → 14.4 s and 24.5 → 11.8 s; the hybrid HIGGS CART 0.82 → 0.76 s
  on both. The deep levels of a few small nodes were GPU only's weakness (a
  whole level's kernels and synchronisation for a few rows); d2957ff2 skips
  the tiles without a cut and the earlier small-node kernels (bc9ea314)
  shorten those levels. HIGGS's unlimited trees have 2.9M (CART) and 1.3M
  (C4.5) nodes over 69–71 levels; the hybrid's CPU threads still grow those
  subtrees in one go.
- **SOREL 4M gains least (0.98–1.26×).** Its trees are small (88k CART
  nodes, 70k C4.5) and long and thin: no limit means depth 231 (CART) and
  572 (C4.5), the levels past 30 peeling a few rows a time off nodes that
  stay above `--handoff-rows`. Those nodes, and every level's 2,381
  features, stay on the GPU in both modes. C4.5 stays at 1.01–1.05× from
  depth 15 to 30; CART gains more (1.04–1.26×).
- **Past the setup, the gap is all in the build.** Build at no depth limit on
  hopper: HIGGS CART 0.66 s hybrid, 1.07 s GPU only (C4.5 0.53 and 1.25 s);
  MNIST8M CART 6.8 s, 11.1 s; SOREL 4M CART 17.6 s, 21.3 s. On ampere: HIGGS
  CART 0.66 s, 1.46 s; MNIST8M CART 8.8 s, 13.3 s; SOREL 4M CART 25.6 s, 30.2 s.
- **hopper against ampere:** where the GPU does the work the H100 is
  about 1.4–1.5× faster (MNIST8M depth 10: 1.86–2.06 against 2.88–2.91 s;
  SOREL 4M at no limit 18.6 / 48.0 s against 27.3 / 69.5 s). HIGGS's hybrid
  at no limit is CPU bound: 0.66 s of build on hopper with 32 threads, 0.66 s
  on ampere with 48.
- **VRAM:** the two modes need about the same (hybrid against GPU only, both
  nodes: HIGGS 3.2–3.3 GiB against 2.7–3.7, MNIST8M 48.7–49.0 against
  48.2–50.5, SOREL 4M 72.5–72.6 against 72.0–72.6 of the 80 GB). The hybrid's
  arena is host memory, not counted here.

## Who is working (MNIST8M, profiled)

![profile, ampere](chart-profile-ampere-mnist8m.png)

![profile, hopper](chart-profile-hopper-mnist8m.png)

The MNIST8M depth runs once more with `./tree --profile`, 10 runs a case on
both nodes, 2026-12-15 (8e83e7b0, `src/` as 76aaaabc; no warm-up, from NFS;
hopper job 12, ampere job 15), in
`profile/{cuda,gpuonly}-<node>-mnist8m/`. Profiling costs little: on ampere
every profiled mean is within 3% of the plain run's. On hopper the profiled
runs are 1–28% slower, nearly all of it in the setup (0.83–0.88 s in both
modes, against 0.53–0.74 s in the plain runs): hopper's upload is bimodal and
these runs had more of the slow ones.

Each millisecond of training goes to one segment
([hybrid_profile_chart.py](../tools/hybrid_profile_chart.py)):
- **Setup:** before growing: GPU context and memory, upload, presort.
- **GPU alone:** a GPU kernel runs and no CPU thread grows a subtree.
- **GPU + CPU at once:** a kernel runs while CPU threads grow subtrees (hybrid only).
- **CPU alone:** no kernel or copy runs, CPU threads grow subtrees.
- **Transfer:** a host↔GPU copy runs with no kernel, or the host stages copies.
- **Host:** none of these: launching kernels, waiting, assembling the tree, C4.5's tidy-up.

CPU subtree work is the threads sampled (every 5 ms) in sweep, partition,
mark, build or leaves; under each bar its thread-seconds.

- **Setup:** the same in both modes (since 1f68e858; it was 0.13–0.21 s
  longer for the hybrid): 1.12–1.16 s on ampere, 0.83–0.88 s on hopper.
  59–60% of a depth-5 tree, 6–12% at no limit.
- **The CPU's subtree work grows with depth.** On ampere CART 0 → 0 → 32 →
  103 → 136 → 158 → 300 thread-seconds (depth 5 → no limit), C4.5 0 → 1 →
  10 → 47 → 85 → 115 → 305; on hopper CART 178 and C4.5 187 at no limit.
  At no limit that is 29–34 of ampere's 48 threads and 23–26 of hopper's 32
  busy on average while growing.
- **Most of it runs alongside the GPU:** the GPU + CPU segment grows to 62%
  (CART) and 73% (C4.5) of the hybrid's time on ampere at no limit, 62% and
  74% on hopper. **CPU alone**, the GPU waiting for the threads, is at most
  0.35 s (4%, CART, no limit) on ampere and 0.62–0.89 s (11–15%) on hopper
  for CART from depth 20: with its 32 threads, hopper's GPU waits for the
  CPU most.
- **GPU only does that work on the GPU instead:** its GPU segment at no
  limit is 11.4 s (CART) and 13.6 s (C4.5) on ampere, against the hybrid's
  7.4 s and 9.5 s of GPU time (alone + with CPU). Its host time (launching and
  synchronising many short levels) is 1.2–2.0 s (8–12%) at no limit on
  ampere and 1.7–2.7 s (14–18%) on hopper, where the hybrid's is under 0.1 s.
- **The hybrid pays 0.4–0.9 s of transfer** on ampere for CART from depth
  15 on (the small nodes' columns copied to the host; C4.5 0.07–0.7 s),
  0.04–0.3 s on hopper, against 0.03–0.8 s for GPU only.
- Up to depth 10 the two modes' bars are the same.

The hybrid alone on ampere, in seconds on a linear axis shared by both panels,
and as shares of each bar:

![hybrid profile, seconds](chart-profile-hybrid-seconds-ampere-mnist8m.png)

![hybrid profile, percent](chart-profile-hybrid-percent-ampere-mnist8m.png)

Table, ampere (seconds, share of the training time in brackets;
`hybrid_profile_chart.py` prints it):

| Algorithm | Depth | Mode | runs | train s | without --profile s | nodes | Setup (GPU init, upload, presort) s (%) | GPU working alone s (%) | GPU + CPU working at once s (%) | CPU working alone s (%) | CPU↔GPU transfer s (%) | Host: launching, waiting, finishing s (%) | CPU subtree thr·s |
|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| CART | 5 | hybrid | 10 | 1.94 | 1.89 | 63 | 1.16 (60) | 0.75 (39) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.03 (1) | 0 |
| CART | 5 | GPU only | 10 | 1.93 | 1.88 | 63 | 1.14 (59) | 0.75 (39) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.03 (1) | 0 |
| CART | 10 | hybrid | 10 | 2.93 | 2.91 | 2,047 | 1.14 (39) | 1.70 (58) | 0.03 (1) | 0.00 (0) | 0.02 (1) | 0.05 (2) | 0 |
| CART | 10 | GPU only | 10 | 2.92 | 2.88 | 2,047 | 1.12 (38) | 1.73 (59) | 0.00 (0) | 0.00 (0) | 0.02 (1) | 0.05 (2) | 0 |
| CART | 15 | hybrid | 10 | 4.31 | 4.29 | 44,359 | 1.11 (26) | 1.91 (44) | 0.82 (19) | 0.06 (1) | 0.36 (8) | 0.04 (1) | 32 |
| CART | 15 | GPU only | 10 | 4.80 | 4.75 | 44,359 | 1.15 (24) | 3.24 (67) | 0.00 (0) | 0.00 (0) | 0.14 (3) | 0.28 (6) | 0 |
| CART | 20 | hybrid | 10 | 5.28 | 5.26 | 168,241 | 1.15 (22) | 1.48 (28) | 1.83 (35) | 0.16 (3) | 0.63 (12) | 0.04 (1) | 103 |
| CART | 20 | GPU only | 10 | 7.10 | 7.02 | 168,241 | 1.14 (16) | 5.06 (71) | 0.00 (0) | 0.00 (0) | 0.40 (6) | 0.51 (7) | 0 |
| CART | 25 | hybrid | 10 | 6.02 | 5.97 | 231,991 | 1.18 (20) | 1.49 (25) | 2.48 (41) | 0.17 (3) | 0.65 (11) | 0.05 (1) | 136 |
| CART | 25 | GPU only | 10 | 8.73 | 8.66 | 231,991 | 1.13 (13) | 6.34 (73) | 0.00 (0) | 0.00 (0) | 0.56 (6) | 0.70 (8) | 0 |
| CART | 30 | hybrid | 10 | 6.63 | 6.62 | 257,021 | 1.13 (17) | 1.61 (24) | 2.97 (45) | 0.19 (3) | 0.67 (10) | 0.05 (1) | 158 |
| CART | 30 | GPU only | 10 | 9.91 | 9.82 | 257,021 | 1.15 (12) | 7.28 (73) | 0.00 (0) | 0.00 (0) | 0.62 (6) | 0.87 (9) | 0 |
| CART | none | hybrid | 10 | 9.93 | 9.91 | 301,939 | 1.15 (12) | 1.29 (13) | 6.15 (62) | 0.35 (4) | 0.94 (9) | 0.06 (1) | 300 |
| CART | none | GPU only | 10 | 14.50 | 14.39 | 301,939 | 1.15 (8) | 11.36 (78) | 0.00 (0) | 0.00 (0) | 0.82 (6) | 1.18 (8) | 0 |
| C4.5 | 5 | hybrid | 10 | 1.95 | 1.91 | 61 | 1.15 (59) | 0.76 (39) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.04 (2) | 0 |
| C4.5 | 5 | GPU only | 10 | 1.95 | 1.90 | 61 | 1.15 (59) | 0.76 (39) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.04 (2) | 0 |
| C4.5 | 10 | hybrid | 10 | 2.92 | 2.88 | 1,453 | 1.14 (39) | 1.64 (56) | 0.08 (3) | 0.00 (0) | 0.01 (0) | 0.05 (2) | 1 |
| C4.5 | 10 | GPU only | 10 | 2.93 | 2.89 | 1,453 | 1.13 (38) | 1.73 (59) | 0.00 (0) | 0.00 (0) | 0.01 (0) | 0.06 (2) | 0 |
| C4.5 | 15 | hybrid | 10 | 4.04 | 3.97 | 12,313 | 1.15 (28) | 2.19 (54) | 0.56 (14) | 0.03 (1) | 0.07 (2) | 0.05 (1) | 10 |
| C4.5 | 15 | GPU only | 10 | 4.26 | 4.22 | 12,313 | 1.13 (26) | 2.90 (68) | 0.00 (0) | 0.00 (0) | 0.06 (1) | 0.18 (4) | 0 |
| C4.5 | 20 | hybrid | 10 | 5.11 | 5.02 | 42,915 | 1.16 (23) | 1.44 (28) | 2.15 (42) | 0.06 (1) | 0.24 (5) | 0.05 (1) | 47 |
| C4.5 | 20 | GPU only | 10 | 6.03 | 5.99 | 42,915 | 1.12 (19) | 4.29 (71) | 0.00 (0) | 0.00 (0) | 0.15 (2) | 0.47 (8) | 0 |
| C4.5 | 25 | hybrid | 10 | 5.99 | 5.92 | 84,917 | 1.14 (19) | 1.34 (22) | 3.05 (51) | 0.09 (2) | 0.32 (5) | 0.05 (1) | 85 |
| C4.5 | 25 | GPU only | 10 | 7.89 | 7.80 | 84,917 | 1.16 (15) | 5.73 (73) | 0.00 (0) | 0.00 (0) | 0.29 (4) | 0.72 (9) | 0 |
| C4.5 | 30 | hybrid | 10 | 6.79 | 6.71 | 123,289 | 1.15 (17) | 1.39 (21) | 3.71 (55) | 0.12 (2) | 0.36 (5) | 0.05 (1) | 115 |
| C4.5 | 30 | GPU only | 10 | 9.52 | 9.46 | 123,289 | 1.13 (12) | 7.02 (74) | 0.00 (0) | 0.00 (0) | 0.39 (4) | 0.98 (10) | 0 |
| C4.5 | none | hybrid | 10 | 11.72 | 11.59 | 218,325 | 1.15 (10) | 0.90 (8) | 8.57 (73) | 0.34 (3) | 0.69 (6) | 0.08 (1) | 305 |
| C4.5 | none | GPU only | 10 | 17.53 | 17.37 | 218,325 | 1.12 (6) | 13.58 (77) | 0.00 (0) | 0.00 (0) | 0.81 (5) | 2.02 (12) | 0 |

Table, hopper:

| Algorithm | Depth | Mode | runs | train s | without --profile s | nodes | Setup (GPU init, upload, presort) s (%) | GPU working alone s (%) | GPU + CPU working at once s (%) | CPU working alone s (%) | CPU↔GPU transfer s (%) | Host: launching, waiting, finishing s (%) | CPU subtree thr·s |
|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| CART | 5 | hybrid | 10 | 1.40 | 1.12 | 63 | 0.84 (60) | 0.54 (38) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.03 (2) | 0 |
| CART | 5 | GPU only | 10 | 1.41 | 1.25 | 63 | 0.84 (60) | 0.54 (38) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.03 (2) | 0 |
| CART | 10 | hybrid | 10 | 2.20 | 1.89 | 2,047 | 0.85 (39) | 1.14 (52) | 0.15 (7) | 0.00 (0) | 0.02 (1) | 0.04 (2) | 2 |
| CART | 10 | GPU only | 10 | 2.20 | 2.04 | 2,047 | 0.85 (38) | 1.30 (59) | 0.00 (0) | 0.00 (0) | 0.01 (0) | 0.05 (2) | 0 |
| CART | 15 | hybrid | 10 | 3.28 | 2.93 | 44,359 | 0.85 (26) | 1.22 (37) | 0.90 (27) | 0.07 (2) | 0.21 (7) | 0.04 (1) | 24 |
| CART | 15 | GPU only | 10 | 3.87 | 3.69 | 44,359 | 0.85 (22) | 2.56 (66) | 0.00 (0) | 0.00 (0) | 0.08 (2) | 0.39 (10) | 0 |
| CART | 20 | hybrid | 10 | 4.28 | 3.82 | 168,241 | 0.83 (19) | 0.91 (21) | 1.65 (38) | 0.62 (15) | 0.25 (6) | 0.03 (1) | 71 |
| CART | 20 | GPU only | 10 | 5.98 | 5.80 | 168,241 | 0.85 (14) | 4.05 (68) | 0.00 (0) | 0.00 (0) | 0.22 (4) | 0.87 (14) | 0 |
| CART | 25 | hybrid | 10 | 4.95 | 4.44 | 231,991 | 0.84 (17) | 0.91 (18) | 2.18 (44) | 0.73 (15) | 0.26 (5) | 0.03 (1) | 92 |
| CART | 25 | GPU only | 10 | 7.43 | 7.30 | 231,991 | 0.85 (11) | 5.11 (69) | 0.00 (0) | 0.00 (0) | 0.24 (3) | 1.23 (17) | 0 |
| CART | 30 | hybrid | 10 | 5.37 | 4.93 | 257,021 | 0.85 (16) | 0.91 (17) | 2.68 (50) | 0.63 (12) | 0.27 (5) | 0.04 (1) | 104 |
| CART | 30 | GPU only | 10 | 8.37 | 8.19 | 257,021 | 0.85 (10) | 5.89 (70) | 0.00 (0) | 0.00 (0) | 0.28 (3) | 1.36 (16) | 0 |
| CART | none | hybrid | 10 | 7.82 | 7.39 | 301,939 | 0.84 (11) | 0.92 (12) | 4.82 (62) | 0.89 (11) | 0.31 (4) | 0.04 (1) | 178 |
| CART | none | GPU only | 10 | 11.99 | 11.84 | 301,939 | 0.85 (7) | 9.13 (76) | 0.00 (0) | 0.00 (0) | 0.37 (3) | 1.65 (14) | 0 |
| C4.5 | 5 | hybrid | 10 | 1.46 | 1.14 | 61 | 0.87 (60) | 0.55 (38) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.03 (2) | 0 |
| C4.5 | 5 | GPU only | 10 | 1.46 | 1.29 | 61 | 0.88 (60) | 0.55 (38) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.03 (2) | 0 |
| C4.5 | 10 | hybrid | 10 | 2.19 | 1.86 | 1,453 | 0.87 (39) | 1.00 (46) | 0.28 (13) | 0.01 (0) | 0.01 (0) | 0.04 (2) | 2 |
| C4.5 | 10 | GPU only | 10 | 2.23 | 2.06 | 1,453 | 0.87 (39) | 1.29 (58) | 0.00 (0) | 0.00 (0) | 0.01 (0) | 0.05 (2) | 0 |
| C4.5 | 15 | hybrid | 10 | 3.07 | 2.71 | 12,313 | 0.87 (28) | 1.30 (42) | 0.80 (26) | 0.03 (1) | 0.04 (1) | 0.05 (2) | 11 |
| C4.5 | 15 | GPU only | 10 | 3.32 | 3.16 | 12,313 | 0.88 (26) | 2.24 (68) | 0.00 (0) | 0.00 (0) | 0.03 (1) | 0.17 (5) | 0 |
| C4.5 | 20 | hybrid | 10 | 3.88 | 3.52 | 42,915 | 0.88 (23) | 0.91 (23) | 1.87 (48) | 0.06 (1) | 0.13 (3) | 0.04 (1) | 32 |
| C4.5 | 20 | GPU only | 10 | 4.89 | 4.73 | 42,915 | 0.87 (18) | 3.40 (69) | 0.00 (0) | 0.00 (0) | 0.09 (2) | 0.54 (11) | 0 |
| C4.5 | 25 | hybrid | 10 | 4.61 | 4.24 | 84,917 | 0.87 (19) | 0.87 (19) | 2.54 (55) | 0.13 (3) | 0.16 (3) | 0.05 (1) | 55 |
| C4.5 | 25 | GPU only | 10 | 6.76 | 6.59 | 84,917 | 0.88 (13) | 4.59 (68) | 0.00 (0) | 0.00 (0) | 0.17 (2) | 1.13 (17) | 0 |
| C4.5 | 30 | hybrid | 10 | 5.29 | 4.93 | 123,289 | 0.85 (16) | 0.92 (17) | 3.07 (58) | 0.24 (5) | 0.16 (3) | 0.05 (1) | 77 |
| C4.5 | 30 | GPU only | 10 | 8.46 | 8.29 | 123,289 | 0.88 (10) | 5.67 (67) | 0.00 (0) | 0.00 (0) | 0.23 (3) | 1.68 (20) | 0 |
| C4.5 | none | hybrid | 10 | 9.15 | 8.77 | 218,325 | 0.86 (9) | 0.60 (7) | 6.79 (74) | 0.59 (6) | 0.24 (3) | 0.06 (1) | 187 |
| C4.5 | none | GPU only | 10 | 15.02 | 14.89 | 218,325 | 0.87 (6) | 11.03 (73) | 0.00 (0) | 0.00 (0) | 0.42 (3) | 2.70 (18) | 0 |

## --handoff-rows: the sweep

The no-limit sweep of 2026-11-15/16 (f53347a9), below. Since the
[2026-11-24 re-sweep](../tools/handoff/RESWEEP-2026-11.md) on 7f98876f's code,
depths 15–30 have their own values, and HIGGS without a limit takes 512 on
hopper and 1024 on ampere (MNIST8M and SOREL 4M kept 8192 and 16,384).

Before the depth runs, each job runs the hybrid at no depth limit, CART and
C4.5, at ./tree's default (CART rows/8192 clamped to 1,024–2,048, C4.5
rows/4096 clamped to 1,024–4,096) and at fixed values, 5 runs a value, not
interleaved (`hybrid_vs_gpu_only.sh`). The value taken has the smallest mean,
over CART and C4.5, of its time over that algorithm's fastest. Results:
`sweep/cuda-<node>-<dataset>-mr<value>/`, summary `sweep/<node>-<dataset>.json`.

ampere (48 threads):

| HIGGS | default | 256 | **512** | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 |
|---|---|---|---|---|---|---|---|---|---|
| CART (s) | 0.785 | 0.848 | **0.767** | 0.805 | 0.815 | 0.906 | 1.06 | 1.25 | 1.44 |
| C4.5 (s) | 0.719 | 0.749 | **0.659** | 0.657 | 0.656 | 0.714 | 0.822 | 0.986 | 1.19 |

| MNIST8M | default | 256 | 512 | 1024 | 2048 | 4096 | **8192** | 16384 | 32768 |
|---|---|---|---|---|---|---|---|---|---|
| CART (s) | 11.9 | 13.3 | 12.6 | 11.9 | 11.4 | 10.9 | **10.4** | 13.6 | 19.4 |
| C4.5 (s) | 13.3 | 16.1 | 15.0 | 14.0 | 13.3 | 12.6 | **12.2** | 14.6 | 20.1 |

| SOREL 4M | default | 256 | 512 | 4096 | 8192 | **16384** | 32768 |
|---|---|---|---|---|---|---|---|
| CART (s) | 31.2 | 32.3 | 31.7 | 29.5 | 29.2 | **28.7** | 46.7 |
| C4.5 (s) | 76.2 | 77.0 | 76.5 | 74.9 | 74.3 | **73.6** | 73.1 |

hopper (32 threads):

| HIGGS | default | **256** | 512 | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 |
|---|---|---|---|---|---|---|---|---|---|
| CART (s) | 0.813 | **0.790** | 0.794 | 0.808 | 0.822 | 0.901 | 1.02 | 1.17 | 1.29 |
| C4.5 (s) | 0.682 | **0.619** | 0.640 | 0.643 | 0.671 | 0.714 | 0.795 | 0.925 | 1.06 |

| MNIST8M | default | 256 | 512 | 1024 | 2048 | 4096 | **8192** | 16384 | 32768 |
|---|---|---|---|---|---|---|---|---|---|
| CART (s) | 8.96 | 10.1 | 9.51 | 9.10 | 8.67 | 8.21 | **7.76** | 9.87 | 14.1 |
| C4.5 (s) | 10.2 | 12.4 | 11.5 | 10.9 | 10.2 | 9.79 | **9.35** | 9.79 | 13.1 |

| SOREL 4M | default | 256 | 512 | 1024 | 4096 | 8192 | **16384** | 32768 |
|---|---|---|---|---|---|---|---|---|
| CART (s) | 21.6 | 22.3 | 21.9 | 21.6 | 20.5 | 20.2 | **19.6** | 26.2 |
| C4.5 (s) | 54.0 | 54.7 | 54.3 | 53.9 | 53.2 | 52.6 | **52.1** | 52.6 |

- **HIGGS takes 512 on ampere and 256 on hopper**, and its minimum is flat:
  512–2,048 are within 6% of each other on ampere, 256–1,024 within 4% on
  hopper; ./tree's default (1,281 / 2,563) is 2–10% slower than the best. Before, both nodes took 512.
- **MNIST8M takes 8,192 on both nodes** (16,384 before, with the older GPU
  code): 16,384 is now 27–31% slower for CART. 8,192 is 13–15% (CART) and
  9% (C4.5) faster than the default (1,024 / 1,977).
- **SOREL 4M takes 16,384 on both nodes, as before.** It moves little (CART
  9–10%, C4.5 4% against the default, 1,024), as most of its work never
  reaches `--handoff-rows`; C4.5 alone would take 32,768 on ampere (under 1%
  faster), where CART is 34–63% slower.
- **The default here is 6–12% slower than the best** on every dataset. So
  after this run ./tree's default became 10 × features, between 512 and
  16,384 (HIGGS 512, MNIST8M 7,840, SOREL 4M 16,384): within 2% of the best on
  all three datasets and both nodes, judging by the sweep above (not rerun).
  The "default" columns and the depth runs here are the old rows-based default
  or the sweep's pick, so none of these numbers change.

## Earlier measurements (95b6d77)

The sections below were measured on 95b6d77 (2026-11-03/08, before d2957ff2
and the small-node kernels) with `--gpu-min-rows`, the flag's old name, and
were not rerun. The folders `sweep-one-socket/` and `screen-both-sockets/` hold
their runs, and `*-both-sockets.log`, `*-higgs-sorel.log` and
`hopper-one-socket.log` are those jobs' logs.

### Both sockets against one

Until 2026-11-06 every CUDA run of the cluster had only the CPUs and memory
of the GPU's socket (ampere 24 threads, hopper 16). MNIST8M's depth 15 and
deeper were then run again on both sockets; the hybrid's time, one socket /
both (above 1: both faster), with each placement's own swept
`--gpu-min-rows`:

| Depth | ampere MNIST8M CART | C4.5 | hopper MNIST8M CART | C4.5 |
|---|--:|--:|--:|--:|
| 15 | 1.05 | 1.03 | 1.04 | 0.95 |
| 20 | 1.13 | 1.06 | 1.18 | 1.00 |
| 25 | 1.18 | 1.08 | 1.22 | 1.04 |
| 30 | 1.14 | 1.07 | 1.21 | 1.04 |
| none | 1.11 | 1.06 | 1.12 | 1.04 |

- **The second socket pays off where the CPU grows many subtrees:** MNIST8M
  CART from depth 20 (1.11–1.22×); its C4.5 gains 0–8%. airline, in the
  benchmark until 9af6148, gained 1.15–1.37× from depth 25.
- **GPU only barely changes** (ampere 0.97–1.03×, hopper 0.94–1.02×), so the
  hybrid's lead over it grows.
- **The sweep moves up:** with more threads the CPU takes bigger nodes well,
  so MNIST8M's best `--gpu-min-rows` doubles (8,192 → 16,384 on both nodes).
- A test before these runs (ampere, HIGGS, SUSY, airline and MNIST8M, 3 runs,
  not kept) found both sockets 1.2–1.5× faster at no depth limit on HIGGS,
  SUSY and airline CART, and tried both sockets' CPUs with the memory bound
  to the GPU's node: slower than not binding it in every deep case.

### The one-socket sweeps of MNIST8M

The first, one-socket sweeps of MNIST8M (the value of its depth 5 and 10
runs) are in `sweep-one-socket/`: ampere by hand through `tune.sh`,
interleaved (`numactl --membind=0 taskset -c 0-23`, `--threads 24`;
`ampere-mnist8m.csv`, `ampere-mnist8m.json`), hopper by
`hybrid_vs_gpu_only.sh` (job 60, `cuda-hopper-mnist8m-*` and
`hopper-mnist8m.json`). Both took 8,192, half of the both-socket value: with
twice the threads the CPU keeps up with bigger nodes.

| one socket | default | 256 | 512 | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 |
|---|---|---|---|---|---|---|---|---|---|
| ampere MNIST8M CART (s) | 21.4 | – | 22.3 | 21.2 | 20.5 | 20.0 | **19.0** | 20.5 | 27.0 |
| ampere MNIST8M C4.5 (s) | 25.3 | – | 27.7 | 26.3 | 25.5 | 24.2 | **23.4** | 22.7 | 26.9 |
| hopper MNIST8M CART (s) | 16.6 | 18.7 | 17.4 | 16.6 | 16.0 | 15.5 | **14.5** | 17.0 | 23.7 |
| hopper MNIST8M C4.5 (s) | 19.6 | 23.5 | 22.1 | 20.6 | 19.6 | 18.9 | **17.9** | 17.7 | 23.2 |

### Datasets: the screen

A screen on ampere, both sockets, no depth limit, unpruned, ./tree's default
`--gpu-min-rows`, one run each (job 214, 2026-11-07,
`screen-both-sockets/`), over the paper's datasets that fit in the A100's
80 GB. GPU-only time / hybrid time:

| Dataset | CART hybrid / GPU only | ratio | C4.5 hybrid / GPU only | ratio | nodes (CART / C4.5) |
|---|---|--:|---|--:|---|
| **HIGGS** | 0.86 / 4.15 s | **4.8×** | 0.67 / 2.99 s | **4.5×** | 2.86M / 1.32M |
| SUSY | 0.35 / 1.26 s | 3.6× | 0.17 / 0.20 s | 1.2× | 1.19M / 25k |
| ECBDL'14 15M | 19.8 / 30.4 s | 1.53× | 36.0 / 47.7 s | 1.32× | 553k / 389k |
| MNIST8M | 21.1 / 29.4 s | 1.40× | 24.9 / 35.3 s | 1.42× | 302k / 218k |
| **SOREL 4M** | 38.2 / 41.6 s | **1.09×** | 98.2 / 102.6 s | **1.04×** | 88k / 70k |

HIGGS has the largest lead for both algorithms and SOREL 4M the smallest;
MNIST8M, already in the benchmark, stays as the middle case. An earlier
screen on one socket (`sweep-one-socket/ampere-screen.csv`) also had airline
(5.4× / 4.1×) and Covertype (too short to count, 0.1 s); airline is not one
of the paper's datasets.

## Commands

`bench/tools/cluster/final.sh -k hybrid` queues `hybrid_vs_gpu_only.sh` on hopper
and ampere after their test-set runs. By hand, from the repository root after
`bench/tools/cluster/build.sh` (hopper has no git, so the version comes along;
`RUNS` defaults to 3):

```bash
for n in ampere hopper; do
  TREE_GIT_DESCRIBE="$(git describe --always --abbrev=12)" RUNS=30 \
    sbatch -J hvg-$n -p $n -w $n --exclusive -t 4-00:00:00 -o bench/hybrid-vs-gpu-only/$n.log \
      bench/tools/cluster/hybrid_vs_gpu_only.sh $n
done
```

Set the variables in the environment, not with `sbatch --export=...` (on
mordor3 that can hold the job). `DATASETS`, `PROTOCOLS` and
`PROFILE_DATASETS` narrow a run.

Charts and the profile tables:

```bash
d=bench/hybrid-vs-gpu-only
for n in ampere hopper; do
  bench/tools/.venv/bin/python bench/tools/hybrid_chart.py $d --node $n --datasets higgs,mnist8m,sorel_4m
  bench/tools/.venv/bin/python bench/tools/hybrid_profile_chart.py $d --node $n --dataset mnist8m
done
bench/tools/.venv/bin/python bench/tools/hybrid_profile_chart.py $d --node ampere --dataset mnist8m --hybrid-only --seconds
bench/tools/.venv/bin/python bench/tools/hybrid_profile_chart.py $d --node ampere --dataset mnist8m --hybrid-only
```
