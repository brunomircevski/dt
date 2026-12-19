# PROPOSALS.MD experiments: results and recommendations (December 2026)

All 17 proposals in `PROPOSALS.MD` (GPT Astra 1-5, Gemini 4 Neon 6-11, Gemini
second pass 12-17) were implemented, or prototyped to a gate, by one agent
each, on their own branch from main 8060d41b (`src/` unchanged up to
bc6384e2). Every agent measured on mordor3 under the same rules:

- **Trees:** byte-identical `--dump` trees against a reference build of main
  (`~/jobs/proposals/ref`, built the same way, `bench/tools/cluster/build.sh`
  on hopper).
- **Timing:** interleaved A/B (`bench/tools/cluster/ab.sh`), with whole-node
  `--exclusive` jobs on epyc and dell, and shared GPU nodes.
- **Memory:** peak RSS, plus GPU memory for GPU changes.

Each proposal's own report (method, full tables, spreads) is
`docs/experiments/2026-12-pNN-*.md`, with raw results in
`docs/experiments/data/pNN/`. Its code was on the branch named below (never
pushed). The merged ones are in main (see "Final merge decisions"); all the
branches were deleted on 2026-12-19, so the dropped proposals' code is gone and
these write-ups, their data and the drop reasons below are the record.

**How the verdicts are weighted** (the user's rules, 2026-12-13):
- results at depth 10 count more than at unlimited depth;
- large datasets (ECBDL'14, SOREL, MNIST8M, chess 500M-2B) count more than
  small ones (SUSY, HIGGS, covertype);
- simple code has value, so a small gain that adds a lot of code is not
  recommended.

"Δ" is the change in median train time, new vs main (negative = faster).
"Lines" is the change to `src/`, `Makefile` and `tests/`.

## Summary

| # | Proposal | Verdict | Depth 10, large datasets | Memory | Lines (+/−) | Branch @ commit |
|---|---|---|---|---|---|---|
| 3 | Exact histograms, low-cardinality features (CPU) | **Merge** | MNIST8M 2.5-3.4× faster (epyc −59/−67%, dell1 −65/−71%) | MNIST8M RSS −58% (74 → 31 GiB) | +859/−3 | `t3/exact-low-cardinality-histograms-1` @ d2d5ceb1 |
| 12 | Sparse presorted columns (CPU) | **Merge** | MNIST8M −27..−34%, SOREL 4M −39..−42%, full SOREL −39..−44% (epyc, dell) | none (same RSS) | +729/−23 | `t3/sparse-presorted-columns` @ 62d811f5 |
| 14 | Socket-affine column slots, NUMA-aware pool | **Merge** | ECBDL'14 15M −9..−16%, SOREL 4M −7..−11%, MNIST8M −5..−10%, chess 500M −4..−10%, full ECBDL −6..−8%; nothing slower | same | +385/−37 | `t3/proposal-14-socket-affine-numa` @ 1b3c2e06 |
| 6 | C4.5 thresholds from raw columns (CPU part) | **Merge** | C4.5: ECBDL'14 15M −7/−16%, SOREL 4M −7/−13%, MNIST8M −5/−11% (epyc/dell); full SOREL −14% | SOREL 4M −3.9 GiB, full SOREL −9.7 GiB | +341/−15 | `t3/c45-training-value-thresholds-1` @ 4d0c6661 |
| 5 | Shared upload/hand-off staging, huge pages | **Merge** | `--hybrid` ECBDL'14 15M and SOREL 4M −6..−7%, `--gpu` −2% (H100); small sets −46..−62% | pinned 384 → 128 MiB, RSS −256 MiB | +97/−44 | `t3/reuse-upload-staging-handoff` @ 28596be4 |
| 16 | GPU partition: 64-bit streamed loads/stores (only this sub-item) | **Merge** | partition kernel −7..−10% on every large set; H100 train ECBDL'14 −4..−7%, SOREL −5%, MNIST8M C4.5 −5% | same | +42/−9 | `t3/gpu-partition-kernel-overhaul` @ 185dbb53 |
| 7 | Partition blocks read each flag once | **Merge** | chess 500M/2B dell −4..−11%, epyc neutral; others unchanged | same | +34/−16 | `t3/partition-block-flags-once` @ 8d62ef59 |
| 10 | GPU column slots aligned to 64 KiB | **Merge** | time unchanged (partition ±0.4%) | VRAM SOREL 4M −3.4 GiB, ECBDL'14 15M −0.9 GiB; ~3% more SOREL rows fit | +6/−4 | `t3/gpu-slot-align-64k` @ b5d39b60 |
| 4 | Bounded count tables | **Lean merge (user's call)** | chess 2B C4.5 −10/−6%, chess 500M C4.5 −16/−10%; ECBDL ±2% | chess 2B −14.8 GiB, chess 500M −3.6 GiB | +174/−85 | `t3/bound-count-tables-cpu` @ 185cd30b |
| 9 | GPU split kernels specialised (criterion, two classes) | **Optional** | train 0..−4% (A100 40 GB, prefixes); split kernels −5..−18% | same | +96/−26 | `t3/gpu-split-kernels-criterion` @ 9637c1e9 |
| 15 | AVX-512 partition (runtime dispatch) | **Not now** (only if `--optimized` matters) | 48 threads: MNIST8M/ECBDL −1..−2%; chess 500M −1..−12%. One thread: −7..−20% | same | +399/−0 | `t3/avx512-compress-partition-sweep` @ 86a0c5ef |
| 17 | Cache-aware non-temporal store threshold | **Not now** | 48 threads: neutral to −3%; one thread −1..−7% | same | +91/−33 | `t3/cache-aware-nt-store-threshold` @ 70bbe92b |
| 2 | Binary gain bound from two corners | **Do not merge** | within noise (proof holds, same skip counts) | same | +20/−9 | `t3/binary-gain-bound-corners` @ b15ef1fc |
| 11 | C4.5 pruning: leaf as largest branch | **Do not merge** | within noise (shortcut skips 2-26% of routed rows) | same | +31/−2 | `t3/c45-prune-largest-leaf-shortcut` @ fceec447 |
| 8 | GPU partition writes fewer bytes | **Do not merge** | slower: H100 ECBDL'14 +8..+10%, HIGGS +6..+19% | same | +74/−7 | `t3/gpu-partition-fewer-bytes` @ 6490dcbc |
| 13 | Packing / bit range in GPU staging copy | **Do not merge** | H100 +2..+17% (MNIST8M +17%), A100 MNIST8M −14%, others +2..+8% | same | +261/−17 | `t3/gpu-staging-pack-bit-range` @ 27aff5ea |
| 1 | Compact 4-byte presorted entries | **Rejected at gate** | gate: epyc 1.23-1.29× slower (HIGGS, ECBDL), dell 0.64-0.91× | (would save ~41 GB on ECBDL'14 15M) | gate only | `t3/compact-presorted-entries` @ e80f6edf |

## Recommendation

**Merge, in this order (smallest first):**

1. **P10.** One constant; saves GPU memory, no time cost.
2. **P16.** 42 lines in one kernel; the GPU partition, 82% of a GPU build
   on ECBDL'14, runs 7-10% faster.
3. **P5.** About 100 lines; set-up time falls by 150-190 ms (`--hybrid`) and
   by 30-45 ms (`--gpu`).
4. **P7.** 34 lines; large chess on dell.
5. **P6, CPU part only.** Depth-10 C4.5 on wide data, plus GBs of RAM on
   SOREL. Drop its GPU part, which was mixed on a shared node; the one-line
   switch is in its doc.
6. **P14.** The broadest CPU win, on both node types and every large set.
   About 400 lines, used by `--parallel` only, with a `DT_NUMA=0` off
   switch.
7. **P12.** The largest win on SOREL; also MNIST8M and covertype.
8. **P3.** MNIST8M 2.5-3.4× faster with 58% less RAM, but it is the
   largest change and helps one benchmark dataset.

**P3 and P12 overlap on MNIST8M.** P3 is much faster there and saves
memory; P12 gives no memory saving, but also covers SOREL. To merge both,
P3's grower takes the datasets where every feature qualifies (it already
checks this at start) and P12 takes the rest. Together they add about 1,600
lines; on the large datasets at depth 10 that buys 27-70%.

**The user's call:**
- **P4.** It saves 14.8 GiB on chess 2B and speeds up large-chess C4.5.
  The cost is HIGGS C4.5 on epyc: +0.8..+5.5% at 48 threads, +6.5% on one
  thread. HIGGS never reaches the new code and skips the same blocks as
  main, so this is most likely code placement; it was not resolved.
- **P9.** It gains only 0-4% at depth 10, was timed on an A100 40 GB with
  prefixes only (no H100), and adds kernel templates. If wanted, time it on
  an H100 first.

**Not now:**
- **P15.** On one thread it is a large win (−7..−20%). At 48 threads on the
  large depth-10 sets it gains 1-2%, for about 400 lines of intrinsics, and
  it edits the same lines as P7.
- **P17.** Near-neutral at 48 threads, and part of its one-thread gain is
  unexplained (possibly code layout).

**Do not merge:** P1, P2, P8, P11, P13.

## Bugs and quirks found in main (not fixed on main)

- **C4.5 `tries` over-count on the CPU** (found by P12). When C4.5's
  two-class sweep runs fused into the partition, it can count thresholds past
  the last allowed cut into `tries`, the count behind C4.5's threshold-cost
  penalty. This happens after a skipped block in the last piece of the sweep.
  - The counts were 1-19 too high in up to 358 child/feature sweeps per tree
    on SOREL and HIGGS.
  - The GPU counts exactly, so CPU and GPU could disagree in rare cases. No
    benchmark tree was seen to change.
  - The one-line fix is in `2026-12-p12-sparse-presorted-columns.md`. It
    needs its own identity run on every C4.5 case.
- **Pruning: raising a leaf would double-count rows** (found by P11). In
  `C45Pruner::arrangeRaised()`, raising a leaf would count the other branch's
  rows twice. It can only happen within rounding of the +0.1 test, and it
  never happened in any run.

## Interactions to handle when merging

- **CPU builder.** P7 and P15 edit the same lines of `partitionInBlocks()`.
  P14, P12, P17 and P15 all change `cpu_builder.cpp`, and P4 changes
  `cpu_sweep.h` and `cpu_grower.cpp`. Each was measured alone against main,
  so the gains need not add up.
- **GPU host code.** P5 and P13 both edit `uploadStaged()`. P16 and P9 touch
  different kernels in `gpu_kernels.cuh`.
- **Before trusting the numbers for the paper,** one combined branch of the
  chosen proposals should get a full identity check and one A/B run against
  main on epyc, dell2-4, hopper and ampere.

## Caveats

- **GPU nodes.** For the first ~1.5 days another user's jobs held every
  80 GB GPU. P2, P9 and P11 were therefore timed on a free A100 40 GB with
  `--rows` prefixes of ECBDL'14, SOREL and MNIST8M. P8, P10, P13, P16 and P5
  have full-size numbers on the A100 80 GB and/or the H100. P9 has no H100
  timing. All GPU jobs used `-c 16 --oversubscribe` beside other agents'
  jobs, so `--hybrid` times have wider spreads.
- **dell1 vs dell2-4.** P3's dell numbers come from dell1 (1 TB, twice the
  memory channels); the other proposals' dell numbers come from dell2-4.
  Never compare across the two.
- **Single runs.** Full SOREL and full ECBDL'14 timings are 1-3 runs each.
- **The P1 gate** simulates the top tree levels; it is not the real
  task-based builder.

## Final merge decisions (2026-12-14)

In addition to the performance and simplicity rules above, two methodological
requirements from the paper governed the final merge set:

1. **Same core algorithm across CPU and GPU** so hardware comparisons remain
   apples-to-apples (no CPU-only or GPU-only algorithmic shortcuts that skew
   device comparisons).
2. **No dataset-specific special casing** (avoid large code paths that exist
   only for one benchmark dataset).

### Merged into `main` (5 proposals + 1 bugfix, 0 conflicts, ~560 net lines)

| # | Proposal | Scope | Reason merged |
|---|---|---|---|
| **P10** | GPU column slots aligned to 64 KiB | GPU / Hybrid | Pure alignment constant (+6/−4 lines); saves 3.4 GiB VRAM on SOREL 4M and 0.9 GiB on ECBDL'14 15M at zero time cost. |
| **P16** | GPU partition: 64-bit streamed (`.cs`) loads/stores (`stream` sub-item only) | GPU / Hybrid | Clean 42-line kernel change; reduces registers (48→40), speeds up GPU partition by 7–10% and H100 d10 training by 4–7% on large datasets. |
| **P5** | Shared huge-page upload and first hand-off staging buffer | GPU / Hybrid | Cuts host pinned staging from 384 to 128 MiB (−256 MiB RSS) and cuts `--hybrid` setup by 150–190 ms (`--gpu` by 30–45 ms), closing the shallow-tree `--hybrid` vs `--gpu` gap. |
| **P7** | Partition blocks read each row flag once into a stack bitmap | Parallel CPU | 34 lines inside `partitionInBlocks()`; cuts random `leftBits` misses on narrow, very large datasets (chess 500M/2B −4..−11% on dell), neutral elsewhere. |
| **P14** | Socket-affine column slots and NUMA-aware `ThreadPool` | Parallel CPU | Broadest CPU win across both EPYC and Xeon and every large dataset (ECBDL −9..−16%, SOREL −7..−11%, MNIST8M −5..−10%, chess −4..−10%) with zero regressions and same presorted algorithm. |
| **Fix** | Clamp `TwoClassSweep::advance` fused further-skip limit to `lastCut + 1` (found during P12) | CPU C4.5 | 1-line bugfix matching `KClassSweep::advance` and the GPU's exact threshold count (`tries`). |

### Dropped (12 proposals) and why

| # | Proposal | Reason dropped |
|---|---|---|
| **P3** | Exact 1-byte histograms for low-cardinality features (CPU) | CPU-only and effectively targets a single benchmark dataset (MNIST8M, +859 lines); would give CPU an algorithmic advantage not shared with GPU and skew the device comparison. |
| **P12** | Sparse (mode-omitted) presorted columns (CPU) | CPU-only (+729 lines, conflicts with P14); causes 48T CPU to tie/beat H100 on SOREL 4M and MNIST8M solely because the GPU still moves dense columns. Kept as a candidate for future cross-device work. |
| **P6** | C4.5 thresholds from raw columns (skip upfront `DistinctValues`) | Moderate C4.5-only gain on CPU (+341 lines), but on GPU the post-build host scan regresses ECBDL'14 15M and MNIST8M by ~1–3% while helping only SOREL 4M; dropped to keep the codebase simple and regression-free across both devices. |
| **P4** | Bounded count tables (CPU) | Unresolved +0.8..+6.5% regression on HIGGS C4.5 (epyc) despite never entering the new code path; main wins are synthetic chess only. |
| **P9** | GPU split kernel criterion/2-class specialization | Small gain (0–4% on A100 prefixes, untested on H100) for partial-template kernel duplication (+96 lines). |
| **P15** | AVX-512 partition sweep (runtime dispatch) | Only −1..−2% at 48 threads on large d10 sets for +399 lines of x86-only intrinsics; conflicts with P7. |
| **P17** | Cache-aware non-temporal store threshold | Neutral at 48 threads; modest 1-thread gain partly unexplained; conflicts with P7. |
| **P2** | Binary gain bound from two corners | Within measurement noise (same block skip counts). |
| **P11** | C4.5 pruning: leaf as largest branch shortcut | Within measurement noise; only affects pruning (not depth-10 unpruned training). |
| **P8** | GPU partition writes fewer bytes | Slower on H100 (+6..+19%). |
| **P13** | Packing / bit range in GPU staging copy | Slower on H100 (+2..+17%). |
| **P1** | Compact 4-byte presorted entries | Rejected at gate (1.23–1.29× slower on epyc). |
