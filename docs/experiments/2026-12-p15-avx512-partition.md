# Proposal 15: AVX-512 partition moves with runtime dispatch (CPU)

Branch `t3/avx512-compress-partition-sweep`, final code 4ab68547 (binary
"v3"); reference: main 8060d41b (`ref`). December 2026, mordor3.

## What changed

Only the CPU partition moves get AVX-512 code. Each of these functions has
`__attribute__((target("avx512f,avx512vl,avx512bw,avx512dq,popcnt")))`
(`src/build/cpu_simd.h`), and a check at startup
(`__builtin_cpu_supports`, `kSimd` in `src/build/cpu_simd.cpp`) decides
whether they are used. Everything else keeps the baseline x86-64 code: the
Makefile's flags are unchanged, and CPUs without AVX-512 (ampere's Zen 2)
take the old scalar code. The environment variable `DT_AVX512=none|part|stream`
turns either path off for A/B runs.

Eight entries (one 64-byte line) at a time:

* **The 8-bit left mask.** On the bitmap path, one `vpgatherqq` reads the
  eight rows' bitmap words, then a variable shift and a test build the mask
  (`BitmapMask`). On the `goesLeft_` byte path (one-thread in place) the
  mask is built from eight byte loads (`ByteMask`).
* **"part": moves into the caches.** In-place `partitionFeature()` (all
  four `Keep` cases) and `partitionAndSweep()`'s staging loops use
  `_mm512_maskz_compress_epi64`, with one plain or masked store per side.
  `partitionInBlocks()` counts its left rows with mask popcounts. Every
  store stays inside entries that are already read, or inside the
  stage's/buffer's slack.
* **"stream": out-of-place moves to memory.** `moveRows()` packs each side
  into a small L1 stage (256 + 16 entries per side, thread-local, 4.3 KB) and
  writes it out in whole 64-byte lines with `_mm512_stream_si512`.
  `partitionAndSweep()`'s `flush()` also writes whole lines. Partial lines at
  the ends keep the per-entry `_mm_stream_si64`, so lines shared with other
  threads' blocks are written exactly as before.

The moves are the same moves in the same order, so trees cannot change.
There is no floating-point code.

### Variants that were dropped

* **markByValue() with `_mm512_cmp_ps_mask` ("mark")** and **AVX-512 counts
  over TwoClassSweep's skipped ranges ("sweep"):** within noise in the
  screen (dell4, 12 runs; mark −1.3% to +5.5%, sweep −2.8% to +1.6%).
  Removed.
* **Writing lines straight from registers in `moveRows()` (v2).** The
  `LineWriter` used `vpexpandq` and a "line full?" branch per group, which
  was mispredicted about half the time. Serial MNIST8M CART d10 got 28%
  slower on epyc (partition 56 s → 89 s; profile in
  `data/p15/ab-epyc1-diag.csv`). v3's branch-free L1 stage fixed it
  (partition 41 s, −13%).
* The 16-entry `blockOnes` in the sweep's bounded blocks was not touched.
  Calling a separate AVX-512 function per 16 entries costs more than it
  saves, and C5 (SSE2) already showed nothing to gain.

### Interaction with proposal 7 (`t3/partition-block-flags-once`)

Proposal 7 reads each flag once into a 2 KiB stack bitmap in
`partitionInBlocks()`. Here, `countLeftAvx512()` and `moveRowsAvx512()` each
gather the flags, so the flags are read twice, as in main. The two changes
fit together: `moveRowsAvx512` could take its 8-bit mask straight from p07's
block bitmap (one byte load per 8 entries instead of a gather). That needs a
small change to `moveRowsAvx512`'s mask argument when both are merged. Both
touch the same lines, so merging them will need a conflict fix by hand.

## Tree identity (`--dump` SHA-256, ref vs new)

| set | node | backend | cases | result |
|---|---|---|---|---|
| v1, all 4 paths | dell4 | `--parallel` 48 thr. | SUSY, HIGGS, MNIST8M, ECBDL 15M, SOREL 4M, chess 100M, chess 500M × CART/C4.5 × d10/unlimited (28) | 28/28 identical |
| v1 | hopper (Sapphire Rapids) | `--optimized` | same 28 | 27 identical; C4.5 unlimited SOREL 4M timed out (1 h) on both builds, not compared |
| v1 | hopper | `--hybrid` (H100) | SUSY, HIGGS, chess 100M × CART/C4.5 × d10/unlimited (12) | 12/12 identical |
| v3 (final) | epyc1 | `--parallel` | same 28 | 28/28 identical |
| v3 | epyc1 | `--optimized` | 20 (all but the unlimited MNIST8M/ECBDL/SOREL and SOREL d10) | 20/20 identical |
| v3 | epyc1, dell3 | A/B runs below | 29 cases × 2 nodes, every run | one SHA per case |

`tests/check.sh` passed with v1 `tree_cpu` (dell4), with v1 `./tree` (hopper),
and with v3 `tree_cpu` (epyc1). `--hybrid`'s CPU subtrees are at most 16,384
rows, below `kOutOfPlaceRows`, so v3's only change after v1 (the
out-of-place stage) does not run in them.

## Timing (v3 vs ref, `bench/tools/cluster/ab.sh`, interleaved, both builds in one job)

Median train ms of ref; delta = median new vs median ref. Runs per build:
15 (5 rounds × 3) for multicore, 10 (5 × 2) for serial, 3 (3 × 1) for the
long cases. Peak RSS is equal within 4 MiB in every case (`RSS` columns in
the raw data). epyc1 = EPYC Zen 5, 48 threads; dell3 = Xeon Gold 6542Y
(Emerald Rapids), 48 threads.

| case | epyc1 ref ms | epyc1 Δ | dell3 ref ms | dell3 Δ |
|---|--:|--:|--:|--:|
| par CART d10 SUSY | 136 | −5.5% | 216 | −7.3% |
| par CART unl. SUSY | 263 | −4.2% | 372 | −6.7% |
| par C4.5 d10 SUSY | 148 | −7.7% | 246 | −8.5% |
| par C4.5 unl. SUSY | 261 | −11.1% | 396 | −5.5% |
| par CART d10 HIGGS | 307 | −10.0% | 605 | −5.0% |
| par CART unl. HIGGS | 796 | −6.6% | 1222 | −8.0% |
| par C4.5 d10 HIGGS | 345 | −11.3% | 719 | −4.7% |
| par C4.5 unl. HIGGS | 890 | −9.3% | 1498 | −8.6% |
| par CART d10 chess 500M | 790 | −12.1% | 2079 | −5.5% |
| par CART unl. chess 500M | 807 | −13.7% | 1964 | −3.4% |
| par C4.5 d10 chess 500M | 912 | −10.6% | 2258 | −0.8% |
| par C4.5 unl. chess 500M | 1047 | −12.2% | 2229 | +4.6% (IQR 2124-2360) |
| par CART d10 MNIST8M | 3123 | −1.7% | 7403 | −1.2% |
| par C4.5 d10 MNIST8M | 3287 | −1.0% | 8422 | −1.3% |
| par CART d10 ECBDL 15M | 4477 | −1.6% | 11176 | −0.9% |
| par C4.5 d10 ECBDL 15M | 4718 | −1.0% | 13315 | −0.0% |
| par CART unl. MNIST8M | 14852 | −5.7% | 32251 | −1.8% |
| par C4.5 unl. MNIST8M | 17423 | −4.3% | 38936 | −2.8% |
| par CART unl. ECBDL 15M | 22754 | −0.0% | 57520 | −1.6% |
| ser CART d10 SUSY | 2572 | −9.3% | 3954 | −9.9% |
| ser CART unl. SUSY | 7253 | −7.1% | 9608 | −6.5% |
| ser C4.5 d10 SUSY | 2480 | −11.1% | 4006 | −10.3% |
| ser C4.5 unl. SUSY | 5190 | −11.5% | 7754 | −10.3% |
| ser CART d10 HIGGS | 7803 | −14.2% | 12669 | −15.4% |
| ser CART unl. HIGGS | 25496 | −8.0% | 34162 | −8.5% |
| ser C4.5 d10 HIGGS | 7410 | −15.6% | 12490 | −17.7% |
| ser C4.5 unl. HIGGS | 27178 | −11.1% | 38715 | −11.6% |
| ser CART d10 MNIST8M | 114314 | −12.7% | 205581 | −9.1% |
| ser C4.5 d10 ECBDL 15M | 149478 | −19.2% | 255548 | −20.3% |

The full medians, IQRs and RSS are in `data/p15/ab-*.csv`; run
`analyze.py <dir>` to rebuild the tables.

**Where the time goes** (`--profile` thread-seconds, mean of 2 runs, ref →
new):

* Serial C4.5 d10 HIGGS: `partition_sweep` epyc 3.66 → 2.47 s, dell
  6.13 → 3.67 s. The sweep is unchanged. This is the staging loop plus the
  whole-line flush.
* Multicore C4.5 unlimited HIGGS (epyc): `partition_sweep` 12.3 → 8.6 s,
  `partition` 4.35 → 3.70 s.

On dell, the multicore chess case is dominated by `partition` and `mark`,
and its run-to-run spread (±10%) is as large as the effect. I saw no sign of
AVX-512 frequency loss on dell: the serial gains there are as large as on
epyc, and the multicore gains are smaller but are not losses outside the
noisy chess cases.

**Screen of the four parts** (v1, dell4, 12 runs; Δ vs ref): `part` gave
−2% to −11%, `stream` −0% to −7%, both together (`all`) −2% to −17%, `mark`
and `sweep` within noise. `none` (all paths off) matched ref within noise, so
the dispatch costs nothing. Data: `data/p15/ab-dell4-screen.csv`.

## Memory

Peak RSS is unchanged: at most 4 MiB difference in every A/B case, which is
run-to-run variation. The only new memory is 2 × 272 entries (4.3 KB) of
thread-local stage per thread.

## Verdict

**Merge.** On both AVX-512 nodes, the change is faster in every serial case
(−7% to −20%) and in nearly every 48-thread case: −1% to −14% on epyc and
−1% to −9% on dell. The one exception is dell's noisy C4.5 unlimited
chess 500M (+4.6%, IQR overlapping). Trees are byte-identical and memory is
unchanged. The large, memory-bound depth-10 sets (MNIST8M, ECBDL'14) gain
only 1-2% on 48 threads. The code is ~300 lines in one place, behind a
runtime check, and the scalar path is kept.

## Caveats

* The full ECBDL'14/SOREL sets and chess 1B/2B were not run. Serial C4.5
  unlimited SOREL 4M did not finish within 1 h with either build, so it is
  not compared.
* ampere (Zen 2, no AVX-512) takes the old code. I did not time it there.
* The GPU code is not touched. `--hybrid` timing was not measured, since its
  CPU subtrees run only the in-place path.
