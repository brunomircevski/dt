# Proposal 5: reuse the upload staging buffers for hybrid hand-offs (December 2026)

Branch `t3/reuse-upload-staging-handoff`; final code 758fe122 (`src/build/gpu_host.cuh`
`Staging`, `src/build/gpu_grower.cu` `setup()` / `handOff()`); reference: main
8060d41b (`~/jobs/proposals/ref`). Raw data: `docs/experiments/data/p05/`
(`<node>-<stage>.times.csv`, `analysis.md` made by `analyze.py`).

## What changed

Before: `Staging` page-locked four 32 MiB upload buffers (`cudaMallocHost`, 4 KiB
pages) and, for `--hybrid`, two more 128 MiB hand-off buffers in the timed set-up:
384 MiB page-locked, 160-210 ms of `setup_buffers` with `--hybrid`, 55-70 ms with
`--gpu-only`.

Two parts, measured alone and together (an experiment build, 20bf7188, with env
switches; the final code has both, no switches):

* **(a) share:** the four upload buffers are one 128 MiB block, which is also
  hand-off buffer 0 (the upload and presort end before the first hand-off).
  Hand-off buffer 1 is made only by the first hand-off with more than one piece
  (more than 128 MiB); until then the hand-offs use buffer 0 on copy stream 0, one
  after the other. Ordering: a hand-off's copy stream 0 waits on the four upload
  `done` events first and records them after its last drain, so later staged
  uploads and downloads (C4.5's leaf merge and `arrangeRows()`) wait for it.
* **(b) huge pages:** every staging buffer is 2 MiB-aligned `mmap` +
  `MADV_HUGEPAGE` + `cudaHostRegister` (as `PinnedBuffer`), allocated by a thread
  pinned to the GPU's NUMA node (as before), falling back to `cudaMallocHost` if
  registering fails. Transfer sizes (32 MiB chunks, 128 MiB hand-off pieces) are
  unchanged.

## Method

`bench/tools/cluster/ab.sh` (interleaved, order rotating per round), `-c 16
--oversubscribe --threads 16`, one idle 80 GB GPU per job (hopper H100 GPU 1,
ampere A100 80 GB GPU 0 or 1), `REPEAT_WARMUP=1`, `--no-accuracy`, the
`handoff_rows.json` values per node for `--hybrid`. Each run is a fresh process
(`--repeat` forks), so the set-up is in every train time.

* Experiment (ref, a, b, a+b × `--hybrid`, `--gpu-only`): SUSY, HIGGS, chess
  100M at depth 10 and SUSY/HIGGS unlimited, 5 rounds × 3; chess 100M unlimited
  (hybrid) 3 × 1; ECBDL'14 15M and SOREL 4M depth 10 (ref vs a+b, both backends)
  3 × 3 and unlimited (hybrid) 1 × 1. Ampere and hopper (big sets: ampere only
  with this build).
* Final binary vs ref: small sets 3 × 3 on both nodes; ECBDL 15M / SOREL 4M depth
  10 3 × 3 and unlimited hybrid 1 × 1 on hopper.
* One `--profile` run per case and variant (`setup_buffers`, hand-off facts,
  `staging_pinned_bytes`, `peak_rss_train_kib`).

Other agents' jobs shared the nodes' CPUs at times (hopper: up to 3 other jobs;
the GPUs we used were idle at job start). One ref `--hybrid` chess run on ampere
failed because another process had filled the shared GPU; its 3 repeats are
missing (7 instead of 10 runs).

## Tree identity

Every run's `--dump` SHA-256: 108 node × case × backend groups (5 datasets ×
CART/C4.5 × depth 10/unlimited × hybrid/GPU-only, both nodes, experiment
variants and the final binary): one SHA per group, ref = new everywhere.
`tests/check.sh` passes with the experiment build (all four switch settings) and
the final binary on hopper and ampere. (`tree_cpu` is not affected: `gpu_host.cuh`
is CUDA-only.)

## Results: final binary vs ref (median train ms, 9 runs, min-max)

Hopper (H100):

| case | backend | ref | new | delta |
|---|---|---|---|---|
| SUSY CART d10 | hybrid | 233 (227-389) | 89 (69-99) | -61.8% |
| SUSY C4.5 d10 | hybrid | 246 (241-254) | 94 (91-106) | -61.8% |
| HIGGS CART d10 | hybrid | 299 (289-303) | 146 (143-150) | -51.1% |
| HIGGS C4.5 d10 | hybrid | 314 (265-343) | 169 (145-546) | -46.3% |
| chess 100M CART d10 | hybrid | 249 (241-277) | 99 (93-138) | -60.2% |
| chess 100M C4.5 d10 | hybrid | 248 (240-282) | 99 (93-143) | -60.1% |
| ECBDL 15M CART d10 | hybrid | 2875 (2866-2886) | 2679 (2662-2695) | -6.8% |
| ECBDL 15M C4.5 d10 | hybrid | 2904 (2890-2914) | 2708 (2702-2716) | -6.7% |
| SOREL 4M CART d10 | hybrid | 2975 (2950-2988) | 2769 (2752-2778) | -6.9% |
| SOREL 4M C4.5 d10 | hybrid | 3268 (3258-3276) | 3070 (3064-3085) | -6.0% |
| SUSY CART d10 | GPU-only | 120 (87-126) | 89 (77-103) | -25.5% |
| HIGGS CART d10 | GPU-only | 180 (177-186) | 146 (144-151) | -19.1% |
| HIGGS C4.5 d10 | GPU-only | 202 (198-209) | 171 (165-181) | -15.5% |
| chess 100M CART d10 | GPU-only | 129 (101-162) | 97 (86-141) | -24.4% |
| ECBDL 15M CART d10 | GPU-only | 2755 (2726-2814) | 2689 (2678-2705) | -2.4% |
| ECBDL 15M C4.5 d10 | GPU-only | 2787 (2778-2795) | 2724 (2711-2736) | -2.2% |
| SOREL 4M CART d10 | GPU-only | 2852 (2836-2858) | 2791 (2775-2809) | -2.2% |
| SOREL 4M C4.5 d10 | GPU-only | 3187 (3181-3193) | 3126 (3109-3138) | -1.9% |
| HIGGS CART unlimited | hybrid | 1322 | 1165 | -11.9% |
| HIGGS C4.5 unlimited | hybrid | 1081 | 921 | -14.8% |
| SUSY CART unlimited | hybrid | 600 | 412 | -31.4% |
| ECBDL 15M CART / C4.5 unlimited | hybrid (1 run) | 17449 / 21249 | 17392 / 20960 | -0.3% / -1.4% |
| SOREL 4M CART / C4.5 unlimited | hybrid (1 run) | 21102 / 52993 | 20964 / 52676 | -0.7% / -0.6% |

Ampere (A100 80 GB), same pattern: `--hybrid` depth 10 -46% (HIGGS C4.5) to
-68% (SUSY CART), chess 100M -60/-62%; `--gpu-only` depth 10 -20% to -43%;
unlimited HIGGS hybrid -9.5/-14.3%, GPU-only -3.5/-4.2%. ECBDL 15M / SOREL 4M depth
10 (experiment build a+b, 9 runs, wide spread on ampere's slower and noisier
loads): -1.5% to -6.9%; unlimited (1 run): -1.0% to -3.9%. Full tables:
`data/p05/analysis.md`.

### The two parts alone (experiment build, depth 10, median delta vs ref)

| node | backend | (a) share | (b) huge pages | (a)+(b) |
|---|---|---|---|---|
| hopper | hybrid | -36% to -51% | -29% to -40% | -49% to -63% |
| hopper | GPU-only | -2% to +7% (noise) | -14% to -25% | -12% to -26% |
| ampere | hybrid | -32% to -48% | -38% to -56% | -45% to -67% |
| ampere | GPU-only | -2% to 0% | -20% to -36% | -20% to -38% |

(a) helps only `--hybrid` (it drops 256 MiB of page-locking from the set-up);
(b) helps both. They add up.

### Set-up and memory (`--profile`)

| | ref | new |
|---|---|---|
| `setup_buffers`, hybrid (HIGGS/SUSY/chess, both nodes) | 163-215 ms (one 340 ms outlier) | 14-17 ms (ampere), 26-29 ms (hopper) |
| `setup_buffers`, GPU-only | 57-74 ms | 13-15 ms (ampere), 27 ms (hopper) |
| page-locked staging, GPU-only | 128 MiB | 128 MiB |
| page-locked staging, hybrid, no hand-off > 128 MiB (all depth-10 cases, HIGGS/SUSY C4.5 unlimited) | 384 MiB | 128 MiB |
| page-locked staging, hybrid, a multi-piece hand-off (HIGGS CART, ECBDL, SOREL unlimited) | 384 MiB | 256 MiB |
| peak RSS train, hybrid depth 10 (HIGGS / SUSY / chess 100M, hopper) | 1746 / 912 / 1558 MiB | 1490 / 666 / 1302 MiB (-256 MiB) |
| peak RSS train, GPU-only | unchanged (within 1 MiB) | |

The page-locked staging memory is part of the RSS in both versions, so peak
RSS falls by exactly the page-locked memory saved. GPU memory is not touched.

The single hand-off buffer did not slow the deep trees: HIGGS C4.5 unlimited
hands off 2.2 GB in 55 hand-offs, every one under 128 MiB, all through buffer 0,
and is 14-15% faster; ECBDL/SOREL unlimited (36-48 GB handed off) make the
second buffer at their first big hand-off and are not slower.

## Verdict

Merge. Trees are identical everywhere; the change removes 150-190 ms of
`--hybrid` set-up and 30-45 ms of `--gpu-only` set-up on both GPU nodes, which is
6-7% of the depth-10 hybrid builds on ECBDL'14 15M and SOREL 4M, about half of the
small ones, and 256 MiB less page-locked RAM for every shallow hybrid tree, for
about 50 more lines in two files (the huge-page allocation, the lazy second buffer
and the event ordering of the shared buffer).
