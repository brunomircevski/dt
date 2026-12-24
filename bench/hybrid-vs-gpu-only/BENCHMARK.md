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

**When.** ./tree 38f78b59 (the code of the papers, the same trees),
2026-12-22 to 24, 30 runs a case, the data staged in RAM (`/dev/shm`) and a 2 s
CPU warm-up before every run ([bench/tools/README.md](../tools/README.md)).
- **hopper:** jobs 1095 (HIGGS, MNIST8M) and 1096 (SOREL 4M), 2026-12-24. Each
  dataset is one `run.py` with both modes, their runs interleaved (each
  repetition a new shuffled order), so a slow stretch of the node hits both
  alike. The first runs of this rerun (jobs 655, 666 and 675) had one job per
  mode; the GPU-only jobs met hopper's slow memory state (staging buffers 25
  instead of 17 ms, slower uploads), so the hybrid looked 8–16% faster at
  depths 5 and 10, where both modes do the same work. They were replaced by
  the interleaved runs. The December runs of MNIST8M and SOREL 4M (76aaaabc)
  had the same fault.
- **ampere:** jobs 635, 637, 647 and 652, one job per mode and dataset. Its
  runs spread little and have no such two states: both modes take the same
  time at depth 5 and 10 (within 3%).

The hybrid runs at the `--handoff-rows` of
`bench/tools/handoff/handoff_rows.json` (unchanged since the 2026-11-24/25
re-sweep). Every job is listed in
[bench/tools/cluster/README.md](../tools/cluster/README.md#the-rerun-on-38f78b59-2026-12-22-to-24).
The CUDA runs time ./tree's GPU setup (memory pool, staging
buffers): only the bare CUDA context is untimed
([bench/tools/README.md](../tools/README.md#how-time-is-measured)). Since
1f68e858 (proposal 5) the hybrid's hand-off buffers share GPU only's upload
block, so the two setups are the same. hopper is shared with other users'
jobs on its other GPUs, and its upload from host memory is bimodal (fast or
about 0.2–0.3 s slower on MNIST8M, run to run); its runs spread more than
ampere's. The MNIST8M profile is from 2026-12-23 (jobs 661 and 662 on
ampere, 702 and 706 on hopper, one per mode; 10 runs a case).
The sweep (both nodes) is
from 2026-11-15/16; SOREL 4M's was cut short to save time: ampere skipped
1024 and 2048, hopper 2048 (the curve falls steadily from 512 to 16384, so
they could not have won); the job was resubmitted with the remaining values
and kept the ones already measured. The 30-run results of 2026-12-17 (76aaaabc)
are in git at 11028a41. The 10-run results of 2026-11-23/25
(7f98876f, 0b6ff509, cfd18321; the hybrid's setup then 0.10–0.23 s longer
than GPU only's) are in git at bc69f7ed; hopper 81bf6e6c (2026-11-19) and
ampere f53347a9 (2026-11-15/16, GPU setup untimed) at 2c9ff876; hopper's
f53347a9 runs at 84b4c67e; the runs before (95b6d77, 3 runs a case,
2026-11-06/08) at 1e655067.

## Results

Mean training time of the runs (GPU setup, presort, build and the steps
between them, one continuous interval; not reading the data), 30 a case on both nodes. Hybrid / GPU only, GPU only / hybrid in
brackets (above 1: the hybrid is faster).

### ampere

| Depth | HIGGS CART | HIGGS C4.5 | MNIST8M CART | MNIST8M C4.5 | SOREL 4M CART | SOREL 4M C4.5 |
|---|---|---|---|---|---|---|
| 5 | 0.128 / 0.126 s (0.99×) | 0.146 / 0.145 s (0.99×) | 1.64 / 1.66 s (1.01×) | 1.82 / 1.85 s (1.01×) | 2.37 / 2.40 s (1.01×) | 2.95 / 3.05 s (1.03×) |
| 10 | 0.164 / 0.164 s (1.00×) | 0.204 / 0.205 s (1.01×) | 2.32 / 2.35 s (1.01×) | 2.75 / 2.79 s (1.01×) | 3.32 / 3.39 s (1.02×) | 4.11 / 4.21 s (1.02×) |
| 15 | 0.254 / 0.257 s (1.01×) | 0.276 / 0.293 s (1.06×) | 3.53 / 3.99 s (1.13×) | 3.82 / 4.09 s (1.07×) | 4.32 / 4.65 s (1.08×) | 5.28 / 5.37 s (1.02×) |
| 20 | 0.385 / 0.490 s (1.27×) | 0.352 / 0.459 s (1.30×) | 4.39 / 6.14 s (1.40×) | 4.82 / 5.85 s (1.21×) | 5.28 / 6.07 s (1.15×) | 6.41 / 6.56 s (1.02×) |
| 25 | 0.523 / 0.817 s (1.56×) | 0.444 / 0.683 s (1.54×) | 5.06 / 7.64 s (1.51×) | 5.72 / 7.65 s (1.34×) | 6.13 / 7.40 s (1.21×) | 7.52 / 7.76 s (1.03×) |
| 30 | 0.640 / 1.11 s (1.74×) | 0.498 / 0.898 s (1.80×) | 5.62 / 8.67 s (1.54×) | 6.47 / 9.30 s (1.44×) | 6.97 / 8.64 s (1.24×) | 8.63 / 8.98 s (1.04×) |
| none | 0.751 / 1.49 s (1.99×) | 0.646 / 1.47 s (2.27×) | 8.80 / 12.5 s (1.42×) | 11.1 / 17.0 s (1.53×) | 23.4 / 26.2 s (1.12×) | 67.5 / 73.2 s (1.08×) |

### hopper

| Depth | HIGGS CART | HIGGS C4.5 | MNIST8M CART | MNIST8M C4.5 | SOREL 4M CART | SOREL 4M C4.5 |
|---|---|---|---|---|---|---|
| 5 | 0.111 / 0.115 s (1.04×) | 0.127 / 0.130 s (1.03×) | 1.02 / 1.01 s (1.00×) | 1.15 / 1.17 s (1.01×) | 1.56 / 1.59 s (1.02×) | 2.05 / 2.08 s (1.01×) |
| 10 | 0.141 / 0.140 s (0.99×) | 0.171 / 0.172 s (1.01×) | 1.54 / 1.53 s (0.99×) | 1.86 / 1.86 s (1.00×) | 2.20 / 2.27 s (1.03×) | 2.84 / 2.94 s (1.03×) |
| 15 | 0.203 / 0.207 s (1.02×) | 0.227 / 0.235 s (1.04×) | 2.50 / 3.04 s (1.22×) | 2.66 / 2.93 s (1.10×) | 2.90 / 3.23 s (1.11×) | 3.59 / 3.74 s (1.04×) |
| 20 | 0.357 / 0.401 s (1.12×) | 0.299 / 0.381 s (1.27×) | 3.54 / 5.05 s (1.43×) | 3.49 / 4.46 s (1.28×) | 3.64 / 4.26 s (1.17×) | 4.39 / 4.57 s (1.04×) |
| 25 | 0.523 / 0.640 s (1.22×) | 0.393 / 0.586 s (1.49×) | 4.21 / 6.42 s (1.52×) | 4.15 / 6.34 s (1.53×) | 4.49 / 5.36 s (1.19×) | 5.16 / 5.44 s (1.06×) |
| 30 | 0.633 / 0.829 s (1.31×) | 0.474 / 0.772 s (1.63×) | 4.57 / 7.28 s (1.59×) | 4.80 / 7.93 s (1.65×) | 5.01 / 6.23 s (1.24×) | 5.89 / 6.32 s (1.07×) |
| none | 0.737 / 1.10 s (1.50×) | 0.632 / 1.38 s (2.18×) | 7.10 / 10.3 s (1.45×) | 8.33 / 14.1 s (1.69×) | 15.7 / 19.1 s (1.21×) | 46.3 / 50.5 s (1.09×) |

- **Up to depth 10 the two modes are alike.** Both time their GPU setup,
  the same (ampere: HIGGS 0.10 s, MNIST8M 1.11–1.14 s, SOREL 4M 1.6–2.1 s in
  both modes; hopper: 0.09, 0.62–0.68 and 0.98–1.47 s), and the builds are the
  same: GPU only / hybrid 0.99–1.04×. Before 1f68e858 GPU only won these trees
  by the hybrid's longer setup (HIGGS 0.57–0.69×).
- **Deeper, the hybrid leads**, from depth 15 on nearly everywhere: HIGGS
  1.01–1.06× at 15 and 1.12–1.30× at 20; MNIST8M 1.07–1.22× at 15 and
  1.21–1.43× at 20; SOREL 4M's CART 1.08–1.11× at 15, its C4.5 within 2–7% of
  GPU only up to depth 30. Without a depth limit, on hopper HIGGS 1.50×
  (CART) and 2.18× (C4.5), MNIST8M 1.45× and 1.69×, SOREL 4M 1.21× and 1.09×;
  on ampere HIGGS 1.99× and 2.27×, MNIST8M 1.42× and 1.53×, SOREL 4M 1.12×
  and 1.08×. Before d2957ff2 (95b6d77) HIGGS was 4.3–4.9×.
- **The runs spread** (slowest over fastest) up to 9% on ampere (HIGGS
  28%, in runs of 0.13–1.5 s) and up to 40% on hopper (HIGGS 70%: a few slow
  runs of the shallow trees, 0.1–0.2 s), mostly its bimodal upload.
- **GPU only got faster in the deep trees since 95b6d77**: at no limit
  HIGGS CART 3.97 → 1.49 s on ampere and 4.01 → 1.10 s on hopper, MNIST8M
  CART 29.6 → 12.5 s and 24.5 → 10.3 s; the hybrid HIGGS CART 0.82 → 0.75 and
  0.74 s. The deep levels of a few small nodes were GPU only's weakness (a
  whole level's kernels and synchronisation for a few rows); d2957ff2 skips
  the tiles without a cut and the earlier small-node kernels (bc9ea314)
  shorten those levels. HIGGS's unlimited trees have 2.9M (CART) and 1.3M
  (C4.5) nodes over 69–71 levels; the hybrid's CPU threads still grow those
  subtrees in one go.
- **SOREL 4M gains least (1.01–1.24×).** Its trees are small (88k CART
  nodes, 70k C4.5) and long and thin: no limit means depth 231 (CART) and
  572 (C4.5), the levels past 30 peeling a few rows a time off nodes that
  stay above `--handoff-rows`. Those nodes, and every level's 2,381
  features, stay on the GPU in both modes. C4.5 stays at 1.02–1.07× from
  depth 15 to 30; CART gains more (1.08–1.24×).
- **Past the setup, the gap is all in the build.** Build at no depth limit on
  hopper: HIGGS CART 0.64 s hybrid, 1.02 s GPU only (C4.5 0.52 and 1.25 s);
  MNIST8M CART 6.4 s, 9.7 s; SOREL 4M CART 14.7 s, 18.1 s. On ampere: HIGGS
  CART 0.65 s, 1.40 s; MNIST8M CART 7.7 s, 11.4 s; SOREL 4M CART 21.7 s, 24.5 s.
- **hopper against ampere:** where the GPU does the work the H100 is
  about 1.4–1.5× faster (MNIST8M depth 10: 1.53–1.86 against 2.32–2.79 s;
  SOREL 4M at no limit 15.7 / 46.3 s against 23.4 / 67.5 s). HIGGS's hybrid
  at no limit is CPU bound: 0.64 s of build on hopper with 32 threads, 0.65 s
  on ampere with 48.
- **VRAM:** the two modes need about the same (hybrid against GPU only, both
  nodes: HIGGS 3.2–3.3 GiB against 2.7–3.6, MNIST8M 48.6–48.9 against
  48.1–50.5, SOREL 4M 72.3–72.5 against 71.8–72.5 of the 80 GB). The hybrid's
  arena is host memory, not counted here.

## Who is working (MNIST8M, profiled)

![profile, ampere](chart-profile-ampere-mnist8m.png)

![profile, hopper](chart-profile-hopper-mnist8m.png)

The MNIST8M depth runs once more with `./tree --profile`, 10 runs a case on
both nodes, 2026-12-23 (38f78b59; ampere jobs 661 and 662, hopper jobs 702 and
706, one per mode), in `profile/{cuda,gpuonly}-<node>-mnist8m/`. Profiling costs
little: on ampere every profiled mean is within 3% of the plain run's. On hopper
the two profile jobs met different upload states: the hybrid's setup takes
0.55–0.69 s, GPU only's 0.73–0.78 s (0.62–0.72 s in both modes in the plain,
interleaved runs), so there compare the modes' other segments, not their totals.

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
  longer for the hybrid): 1.10–1.15 s on ampere; on hopper see above. 56–68%
  of a depth-5 tree, 5–13% at no limit.
- **The CPU's subtree work grows with depth.** On ampere CART 0 → 0 → 27 →
  96 → 130 → 151 → 292 thread-seconds (depth 5 → no limit), C4.5 0 → 1 →
  8 → 40 → 73 → 104 → 288; on hopper CART 170 and C4.5 178 at no limit.
  At no limit that is 29–38 of ampere's 48 threads and 23–27 of hopper's 32
  busy on average while growing.
- **Most of it runs alongside the GPU:** the GPU + CPU segment grows to 55%
  (CART) and 73% (C4.5) of the hybrid's time on ampere at no limit, 58% and
  75% on hopper. **CPU alone**, the GPU waiting for the threads, is at most
  0.97 s (11%, CART, no limit) on ampere and 0.66–1.38 s (16–20%) on hopper
  for CART from depth 20: with its 32 threads, hopper's GPU waits for the
  CPU most.
- **GPU only does that work on the GPU instead:** its GPU segment at no
  limit is 9.4 s (CART) and 13.1 s (C4.5) on ampere, against the hybrid's
  5.8 s and 8.9 s of GPU time (alone + with CPU). Its host time (launching and
  synchronising many short levels) is 1.3–2.1 s (10–12%) at no limit on
  ampere and 1.6–2.8 s (15–19%) on hopper, where the hybrid's is under 0.1 s.
- **The hybrid pays 0.4–1.0 s of transfer** on ampere for CART from depth
  15 on (the small nodes' columns copied to the host; C4.5 0.07–0.7 s),
  0.03–0.3 s on hopper, against 0.03–0.7 s for GPU only.
- Up to depth 10 the two modes' bars are the same but for hopper's setup.

The hybrid alone on ampere, in seconds on a linear axis shared by both panels,
and as shares of each bar:

![hybrid profile, seconds](chart-profile-hybrid-seconds-ampere-mnist8m.png)

![hybrid profile, percent](chart-profile-hybrid-percent-ampere-mnist8m.png)

Table, ampere (seconds, share of the training time in brackets;
`hybrid_profile_chart.py` prints it):

| Algorithm | Depth | Mode | runs | train s | without --profile s | nodes | Setup (GPU init, upload, presort) s (%) | GPU working alone s (%) | GPU + CPU working at once s (%) | CPU working alone s (%) | CPU↔GPU transfer s (%) | Host: launching, waiting, finishing s (%) | CPU subtree thr·s |
|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| CART | 5 | hybrid | 10 | 1.67 | 1.64 | 63 | 1.13 (68) | 0.51 (30) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.03 (2) | 0 |
| CART | 5 | GPU only | 10 | 1.65 | 1.66 | 63 | 1.11 (67) | 0.51 (31) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.03 (2) | 0 |
| CART | 10 | hybrid | 10 | 2.33 | 2.32 | 2,047 | 1.11 (48) | 1.14 (49) | 0.02 (1) | 0.00 (0) | 0.01 (1) | 0.05 (2) | 0 |
| CART | 10 | GPU only | 10 | 2.38 | 2.35 | 2,047 | 1.15 (48) | 1.16 (49) | 0.00 (0) | 0.00 (0) | 0.02 (1) | 0.05 (2) | 0 |
| CART | 15 | hybrid | 10 | 3.57 | 3.53 | 44,359 | 1.14 (32) | 1.30 (36) | 0.66 (19) | 0.06 (2) | 0.36 (10) | 0.04 (1) | 27 |
| CART | 15 | GPU only | 10 | 3.97 | 3.99 | 44,359 | 1.12 (28) | 2.46 (62) | 0.00 (0) | 0.00 (0) | 0.10 (3) | 0.29 (7) | 0 |
| CART | 20 | hybrid | 10 | 4.43 | 4.39 | 168,241 | 1.12 (25) | 0.89 (20) | 1.53 (35) | 0.23 (5) | 0.62 (14) | 0.04 (1) | 96 |
| CART | 20 | GPU only | 10 | 6.12 | 6.14 | 168,241 | 1.12 (18) | 4.13 (67) | 0.00 (0) | 0.00 (0) | 0.36 (6) | 0.51 (8) | 0 |
| CART | 25 | hybrid | 10 | 5.08 | 5.06 | 231,991 | 1.13 (22) | 0.84 (17) | 2.15 (42) | 0.27 (5) | 0.65 (13) | 0.04 (1) | 130 |
| CART | 25 | GPU only | 10 | 7.56 | 7.64 | 231,991 | 1.11 (15) | 5.29 (70) | 0.00 (0) | 0.00 (0) | 0.46 (6) | 0.71 (9) | 0 |
| CART | 30 | hybrid | 10 | 5.66 | 5.62 | 257,021 | 1.14 (20) | 0.93 (16) | 2.60 (46) | 0.27 (5) | 0.67 (12) | 0.05 (1) | 151 |
| CART | 30 | GPU only | 10 | 8.65 | 8.67 | 257,021 | 1.12 (13) | 6.12 (71) | 0.00 (0) | 0.00 (0) | 0.56 (6) | 0.87 (10) | 0 |
| CART | none | hybrid | 10 | 8.86 | 8.80 | 301,939 | 1.13 (13) | 0.86 (10) | 4.89 (55) | 0.97 (11) | 0.95 (11) | 0.06 (1) | 292 |
| CART | none | GPU only | 10 | 12.48 | 12.50 | 301,939 | 1.12 (9) | 9.44 (76) | 0.00 (0) | 0.00 (0) | 0.66 (5) | 1.26 (10) | 0 |
| C4.5 | 5 | hybrid | 10 | 1.87 | 1.82 | 61 | 1.13 (60) | 0.70 (37) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.04 (2) | 0 |
| C4.5 | 5 | GPU only | 10 | 1.84 | 1.85 | 61 | 1.10 (60) | 0.70 (38) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.03 (2) | 0 |
| C4.5 | 10 | hybrid | 10 | 2.80 | 2.75 | 1,453 | 1.15 (41) | 1.51 (54) | 0.08 (3) | 0.00 (0) | 0.01 (0) | 0.05 (2) | 1 |
| C4.5 | 10 | GPU only | 10 | 2.80 | 2.79 | 1,453 | 1.13 (40) | 1.60 (57) | 0.00 (0) | 0.00 (0) | 0.01 (0) | 0.06 (2) | 0 |
| C4.5 | 15 | hybrid | 10 | 3.86 | 3.82 | 12,313 | 1.13 (29) | 2.09 (54) | 0.49 (13) | 0.02 (1) | 0.07 (2) | 0.06 (1) | 8 |
| C4.5 | 15 | GPU only | 10 | 4.10 | 4.09 | 12,313 | 1.12 (27) | 2.74 (67) | 0.00 (0) | 0.00 (0) | 0.05 (1) | 0.19 (5) | 0 |
| C4.5 | 20 | hybrid | 10 | 4.88 | 4.82 | 42,915 | 1.13 (23) | 1.38 (28) | 2.01 (41) | 0.06 (1) | 0.24 (5) | 0.05 (1) | 40 |
| C4.5 | 20 | GPU only | 10 | 5.85 | 5.85 | 42,915 | 1.12 (19) | 4.12 (70) | 0.00 (0) | 0.00 (0) | 0.14 (2) | 0.48 (8) | 0 |
| C4.5 | 25 | hybrid | 10 | 5.75 | 5.72 | 84,917 | 1.13 (20) | 1.25 (22) | 2.92 (51) | 0.09 (2) | 0.32 (5) | 0.05 (1) | 73 |
| C4.5 | 25 | GPU only | 10 | 7.68 | 7.65 | 84,917 | 1.14 (15) | 5.54 (72) | 0.00 (0) | 0.00 (0) | 0.26 (3) | 0.75 (10) | 0 |
| C4.5 | 30 | hybrid | 10 | 6.52 | 6.47 | 123,289 | 1.13 (17) | 1.29 (20) | 3.58 (55) | 0.12 (2) | 0.35 (5) | 0.05 (1) | 104 |
| C4.5 | 30 | GPU only | 10 | 9.31 | 9.30 | 123,289 | 1.12 (12) | 6.83 (73) | 0.00 (0) | 0.00 (0) | 0.36 (4) | 1.00 (11) | 0 |
| C4.5 | none | hybrid | 10 | 11.17 | 11.09 | 218,325 | 1.13 (10) | 0.81 (7) | 8.11 (73) | 0.36 (3) | 0.68 (6) | 0.09 (1) | 288 |
| C4.5 | none | GPU only | 10 | 17.03 | 16.97 | 218,325 | 1.13 (7) | 13.10 (77) | 0.00 (0) | 0.00 (0) | 0.69 (4) | 2.11 (12) | 0 |

Table, hopper:

| Algorithm | Depth | Mode | runs | train s | without --profile s | nodes | Setup (GPU init, upload, presort) s (%) | GPU working alone s (%) | GPU + CPU working at once s (%) | CPU working alone s (%) | CPU↔GPU transfer s (%) | Host: launching, waiting, finishing s (%) | CPU subtree thr·s |
|---|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| CART | 5 | hybrid | 10 | 0.95 | 1.02 | 63 | 0.57 (59) | 0.36 (38) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.02 (2) | 0 |
| CART | 5 | GPU only | 10 | 1.13 | 1.01 | 63 | 0.74 (65) | 0.36 (32) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.03 (2) | 0 |
| CART | 10 | hybrid | 10 | 1.48 | 1.54 | 2,047 | 0.56 (38) | 0.82 (55) | 0.05 (3) | 0.00 (0) | 0.02 (1) | 0.04 (3) | 1 |
| CART | 10 | GPU only | 10 | 1.67 | 1.53 | 2,047 | 0.74 (44) | 0.88 (52) | 0.00 (0) | 0.00 (0) | 0.01 (0) | 0.05 (3) | 0 |
| CART | 15 | hybrid | 10 | 2.44 | 2.50 | 44,359 | 0.58 (24) | 0.92 (38) | 0.63 (26) | 0.09 (4) | 0.19 (8) | 0.03 (1) | 20 |
| CART | 15 | GPU only | 10 | 3.19 | 3.04 | 44,359 | 0.74 (23) | 1.98 (62) | 0.00 (0) | 0.00 (0) | 0.07 (2) | 0.39 (12) | 0 |
| CART | 20 | hybrid | 10 | 3.42 | 3.54 | 168,241 | 0.56 (16) | 0.61 (18) | 1.32 (39) | 0.66 (19) | 0.23 (7) | 0.03 (1) | 63 |
| CART | 20 | GPU only | 10 | 5.15 | 5.05 | 168,241 | 0.73 (14) | 3.38 (66) | 0.00 (0) | 0.00 (0) | 0.19 (4) | 0.85 (16) | 0 |
| CART | 25 | hybrid | 10 | 4.05 | 4.21 | 231,991 | 0.56 (14) | 0.61 (15) | 1.80 (44) | 0.79 (20) | 0.25 (6) | 0.03 (1) | 83 |
| CART | 25 | GPU only | 10 | 6.61 | 6.42 | 231,991 | 0.77 (12) | 4.37 (66) | 0.00 (0) | 0.00 (0) | 0.25 (4) | 1.22 (19) | 0 |
| CART | 30 | hybrid | 10 | 4.45 | 4.57 | 257,021 | 0.58 (13) | 0.62 (14) | 2.25 (51) | 0.72 (16) | 0.26 (6) | 0.03 (1) | 95 |
| CART | 30 | GPU only | 10 | 7.45 | 7.28 | 257,021 | 0.77 (10) | 5.08 (68) | 0.00 (0) | 0.00 (0) | 0.26 (3) | 1.35 (18) | 0 |
| CART | none | hybrid | 10 | 6.95 | 7.10 | 301,939 | 0.56 (8) | 0.62 (9) | 4.03 (58) | 1.38 (20) | 0.32 (5) | 0.04 (1) | 170 |
| CART | none | GPU only | 10 | 10.53 | 10.31 | 301,939 | 0.76 (7) | 7.84 (74) | 0.00 (0) | 0.00 (0) | 0.32 (3) | 1.62 (15) | 0 |
| C4.5 | 5 | hybrid | 10 | 1.18 | 1.15 | 61 | 0.66 (56) | 0.49 (42) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.03 (2) | 0 |
| C4.5 | 5 | GPU only | 10 | 1.29 | 1.17 | 61 | 0.76 (59) | 0.50 (38) | 0.00 (0) | 0.00 (0) | 0.00 (0) | 0.03 (2) | 0 |
| C4.5 | 10 | hybrid | 10 | 1.84 | 1.86 | 1,453 | 0.65 (35) | 1.06 (58) | 0.09 (5) | 0.00 (0) | 0.00 (0) | 0.04 (2) | 1 |
| C4.5 | 10 | GPU only | 10 | 2.00 | 1.86 | 1,453 | 0.77 (39) | 1.16 (58) | 0.00 (0) | 0.00 (0) | 0.01 (0) | 0.05 (3) | 0 |
| C4.5 | 15 | hybrid | 10 | 2.63 | 2.66 | 12,313 | 0.61 (23) | 1.41 (54) | 0.52 (20) | 0.02 (1) | 0.03 (1) | 0.04 (2) | 8 |
| C4.5 | 15 | GPU only | 10 | 3.03 | 2.93 | 12,313 | 0.76 (25) | 2.07 (68) | 0.00 (0) | 0.00 (0) | 0.03 (1) | 0.17 (6) | 0 |
| C4.5 | 20 | hybrid | 10 | 3.33 | 3.49 | 42,915 | 0.55 (17) | 1.00 (30) | 1.56 (47) | 0.05 (1) | 0.12 (4) | 0.04 (1) | 27 |
| C4.5 | 20 | GPU only | 10 | 4.63 | 4.46 | 42,915 | 0.78 (17) | 3.20 (69) | 0.00 (0) | 0.00 (0) | 0.09 (2) | 0.56 (12) | 0 |
| C4.5 | 25 | hybrid | 10 | 4.04 | 4.15 | 84,917 | 0.57 (14) | 0.91 (22) | 2.27 (56) | 0.11 (3) | 0.15 (4) | 0.05 (1) | 49 |
| C4.5 | 25 | GPU only | 10 | 6.46 | 6.34 | 84,917 | 0.76 (12) | 4.38 (68) | 0.00 (0) | 0.00 (0) | 0.17 (3) | 1.15 (18) | 0 |
| C4.5 | 30 | hybrid | 10 | 4.71 | 4.80 | 123,289 | 0.57 (12) | 0.97 (21) | 2.77 (59) | 0.21 (4) | 0.15 (3) | 0.05 (1) | 69 |
| C4.5 | 30 | GPU only | 10 | 8.18 | 7.93 | 123,289 | 0.78 (10) | 5.45 (67) | 0.00 (0) | 0.00 (0) | 0.24 (3) | 1.71 (21) | 0 |
| C4.5 | none | hybrid | 10 | 8.37 | 8.33 | 218,325 | 0.69 (8) | 0.50 (6) | 6.30 (75) | 0.57 (7) | 0.25 (3) | 0.06 (1) | 178 |
| C4.5 | none | GPU only | 10 | 14.41 | 14.10 | 218,325 | 0.76 (5) | 10.45 (73) | 0.00 (0) | 0.00 (0) | 0.43 (3) | 2.77 (19) | 0 |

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

`bench/tools/cluster/final.sh -k hybrid` (`rerun.py` for the last rerun) queues `hybrid_vs_gpu_only.sh` on hopper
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
