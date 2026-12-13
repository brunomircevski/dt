# P03: exact histograms for low-cardinality features (CPU)

Proposal 3 of `PROPOSALS.MD`. Branch `t3/exact-low-cardinality-histograms-1`.
Reference: `ref` (main 8060d41b; `src/` unchanged since). Measured 2026-12-13.

## What changed

`src/build/hist_grower.cpp` (new, ~840 lines with comments), wired in
`makeCpuGrower()` (`src/build/cpu_grower.cpp`), docs/CPU.md section "Low-cardinality
datasets: exact histograms", and `tests/check.sh` (two more backends forcing
the dense path). Nothing else in `src/` changed; `--baseline`, `--simple`
and the CUDA backends are untouched.

When **every** feature of the training set has at most 256 distinct values,
`--optimized` and `--parallel` grow without presorting:

* **Codes.** Every value becomes a one-byte code (its index among the
  feature's sorted distinct values, `value + 0.0f`, the presort's key order),
  stored row-major: `rows × features` bytes (MNIST8M 6.35 GB instead of 50.8 GB
  of presorted columns plus 48 spare slots). Integers in [0, 65536) go
  through bitmaps and direct tables, other values through sorted lists. A
  column with more than 256 values stops the scan and the grower falls back to
  the presorted path (it keeps the presorted grower and only calls it then).
* **Rows.** A node owns a range of a row-id list (two `uint32` buffers, depth
  parity); a split stably partitions it by the winner's raw values
  (`value <= leftValue`), in 64K-row blocks on the pool for big nodes.
* **Histograms.** Counts per (feature, code, class), `uint32`, built from the
  rows' codes in blocks of features (512 KB of counts each, so the counters
  stay in L2; on the pool, blocks × chunks of rows, chunks summed), with
  software prefetch of the rows ahead. The larger child that is grown further
  takes the parent's buffer minus the counts of its sibling's rows (the
  sibling keeps them if it is grown too); children below 8192 rows build their
  own when split. Nodes below 2048 rows without a histogram copy their codes
  feature by feature and count only the present codes (a dense 256 × classes
  histogram's zeroing and scan cost more there).
* **Sweep.** Walks the present codes in value order and reproduces
  `KClassSweep`'s simple loop exactly: the same cut positions in
  `[minChild, n - minChild]`, the C4.5 gap rule (`isCut` on adjacent present
  values), `tries` counting every allowed threshold, the Fayyad–Irani
  boundary-point shortcut (singleton codes of the same class, distinct
  neighbours), `cutGain()` with the same `LogTable`, `kTieEps` first-best
  rule, and `leftValue` / `rightValue` from the code values. The presorted
  sweep's skips (bound blocks, `maxGainStep`) provably never change its
  result, so they are not needed. Constant features are dropped per subtree
  as before. `rules.choose()`, the node store, leaf ids for C4.5 pruning and
  `DistinctValues` (C4.5's training-value thresholds) are the same.

Every distinct value stays a candidate: this is not binning.

**Scope (as agreed):** CPU only, datasets where every feature qualifies.
Of the benchmark sets only **MNIST8M** qualifies. **chess does not** (two
continuous features), nor HIGGS, SUSY, ECBDL'14, SOREL or covertype (mixed).
Mixed datasets (histograms for the qualifying features, presorted columns for
the rest) and the GPU backends were not attempted.

## Gate (prototype, before the full implementation)

Prototype v1 (dense histograms on every node, no prefetch, enabled by an
environment variable) against `ref`, MNIST8M, 48 threads, same trees:

| node | case | ref ms | v1 ms | v1 build-only | notes |
|---|---|---|---|---|---|
| epyc2 | CART d10 | 3110 | 3592 (+15%) | 2964 vs 2546 | root histogram 1.4 s wall |
| epyc2 | C4.5 d10 | 3281 | 3128 (−5%) | | |
| epyc2 | CART full | 14380 | 9291 (−35%) | | |
| epyc2 | C4.5 full | 17172 | 8897 (−48%) | | |
| dell4 | CART d10 | 7482 | 4744 (−37%) | | |
| dell4 | C4.5 d10 | 8454 | 4166 (−51%) | | |

Per-node stats showed (1) large nodes' histogram builds stalling on the
784-byte row stride (no prefetch), and (2) small nodes paying for zeroing and
scanning 256 × 10 counters per feature. v3 (prefetch + sparse small nodes +
keeping already-built child histograms) gave, on dell4 (1 round × 2 trees):
CART d10 7.4 → 3.1 s, C4.5 d10 8.4 → 2.8 s, CART full 31.7 → 8.6 s, C4.5 full
38.1 → 8.4 s; on epyc1 (v4, + direct-table code build): CART d10 3.13 →
1.20 s, C4.5 d10 3.29 → 1.03 s, CART full 14.4 → 5.3 s. The gate passed
clearly, so the full version followed. A block-size sweep on dell1
(128/256/512/1024 KB; CART d10 2.66/2.19/1.96/2.06 s) chose 512 KB.
Raw: `data/p03/gate-*-times.csv`.

## Tree identity

* `tests/check.sh` passes with the final `tree_cpu` on epyc2 and dell1, and
  with the final `./tree` (CPU + CUDA, all GPU backends) on ampere. During the
  gate it also passed with every node forced dense
  (`DT_HIST_SPARSE_ROWS=0`) and every node forced sparse; the dense-forced
  backends are now part of `check.sh`. iris and zero_gain take the histogram
  path; diabetes, covertype and SUSY samples fall back.
* MNIST8M, ref vs new, SHA-256 of `--dump`, every run of every case equal
  (174 trees per node): CART and C4.5 at depth 10, 15, 20 and unlimited;
  C4.5 `--prune 0.25` at depth 10 and unlimited; `--parallel` (48 threads) on
  epyc2 and dell1 and `--optimized` (one thread) at depth 10.
* Fallback datasets (HIGGS CART d10, ECBDL'14 15M CART d10): same trees (they
  run the unchanged presorted code).

## Timing and memory

Interleaved A/B (`bench/tools/cluster/ab.sh`, order rotating), whole node
(`--exclusive`), both binaries in the same job: epyc2 (2× EPYC 9255, job 716)
and dell1 (1 TB, 2× Xeon Gold 6542Y, job 715; not comparable with dell2-4).
Train ms = presort (code build) + build. Median (min–max); runs = trees per
variant (depth 10: 5 rounds × 2; deeper: 3 rounds × 1; serial 1). Peak RSS in
GiB (`/usr/bin/time` max RSS of the run, dataset included: 23.7 GiB of it is
the raw float values).

| node | case | ref ms | new ms | Δ | runs | ref RSS | new RSS |
|---|---|---|---|---|---|---|---|
| epyc | MNIST8M CART d10 | 3115 (3092–3139) | 1267 (1253–1276) | **−59.3%** | 10 | 74.0 | 31.0 |
| epyc | MNIST8M C4.5 d10 | 3299 (3274–3337) | 1103 (1097–1125) | **−66.6%** | 10 | 74.0 | 30.3 |
| epyc | MNIST8M CART d15 | 5255 (4856–5357) | 2081 (2063–2170) | −60.4% | 3 | 74.0 | 31.4 |
| epyc | MNIST8M C4.5 d15 | 4815 (4790–5152) | 1557 (1543–1770) | −67.7% | 3 | 74.0 | 30.8 |
| epyc | MNIST8M CART d20 | 6734 (6681–6848) | 2957 (2896–3181) | −56.1% | 3 | 74.0 | 31.4 |
| epyc | MNIST8M C4.5 d20 | 6294 (6279–6354) | 2135 (2081–2279) | −66.1% | 3 | 74.0 | 30.9 |
| epyc | MNIST8M CART full | 14616 (14583–14693) | 4957 (4884–5030) | −66.1% | 3 | 74.1 | 31.4 |
| epyc | MNIST8M C4.5 full | 17388 (17287–17478) | 5100 (5060–5200) | −70.7% | 3 | 74.1 | 31.0 |
| epyc | MNIST8M C4.5 d10 pruned | 3474 (3388–3481) | 1238 (1228–1321) | −64.4% | 3 | 74.2 | 30.5 |
| epyc | MNIST8M C4.5 full pruned | 18464 (18291–18573) | 6036 (5639–6101) | −67.3% | 3 | 74.3 | 31.2 |
| epyc | MNIST8M CART d10 `--optimized` | 114501 | 31580 | −72.4% | 1 | 71.1 | 29.7 |
| epyc | MNIST8M C4.5 d10 `--optimized` | 113315 | 27354 | −75.9% | 1 | 71.1 | 29.7 |
| epyc | HIGGS CART d10 (fallback) | 305 (300–331) | 306 (296–322) | +0.3% | 10 | 5.6 | 5.6 |
| epyc | ECBDL'14 15M CART d10 (fallback) | 4462 (4396–4655) | 4486 (4390–4550) | +0.5% | 10 | 111.4 | 111.4 |
| dell1 | MNIST8M CART d10 | 5368 (5295–5415) | 1892 (1854–1994) | **−64.7%** | 10 | 74.0 | 31.0 |
| dell1 | MNIST8M C4.5 d10 | 5923 (5823–6028) | 1722 (1682–1754) | **−70.9%** | 10 | 74.0 | 30.3 |
| dell1 | MNIST8M CART d15 | 8421 (8294–8443) | 3208 (3119–3210) | −61.9% | 3 | 74.0 | 31.4 |
| dell1 | MNIST8M C4.5 d15 | 8548 (8437–8894) | 2389 (2347–2454) | −72.1% | 3 | 74.0 | 30.8 |
| dell1 | MNIST8M CART d20 | 11328 (10993–11548) | 4727 (4709–4730) | −58.3% | 3 | 74.0 | 31.4 |
| dell1 | MNIST8M C4.5 d20 | 11122 (10980–11440) | 3238 (3097–3316) | −70.9% | 3 | 74.0 | 30.9 |
| dell1 | MNIST8M CART full | 23934 (23825–24074) | 7243 (7182–7477) | −69.7% | 3 | 74.1 | 31.4 |
| dell1 | MNIST8M C4.5 full | 28666 (28473–29380) | 7198 (7147–7408) | −74.9% | 3 | 74.1 | 31.0 |
| dell1 | MNIST8M C4.5 d10 pruned | 6431 (6355–6448) | 2006 (1975–2114) | −68.8% | 3 | 74.2 | 30.5 |
| dell1 | MNIST8M C4.5 full pruned | 29660 (29542–29778) | 8477 (8172–8619) | −71.4% | 3 | 74.3 | 31.2 |
| dell1 | MNIST8M CART d10 `--optimized` | 208174 | 49139 | −76.4% | 1 | 71.1 | 29.7 |
| dell1 | MNIST8M C4.5 d10 `--optimized` | 209600 | 45742 | −78.2% | 1 | 71.1 | 29.7 |
| dell1 | HIGGS CART d10 (fallback) | 478 (461–500) | 484 (458–511) | +1.2% | 10 | 5.6 | 5.6 |
| dell1 | ECBDL'14 15M CART d10 (fallback) | 7524 (7392–7672) | 7564 (7488–7660) | +0.5% | 10 | 111.4 | 111.4 |

Phase split at depth 10 (medians, ms; presort = the code build for new):

| node | case | ref presort | ref build | new presort | new build |
|---|---|---|---|---|---|
| epyc | CART | 584 | 2534 | 519 | 755 |
| epyc | C4.5 | 824 | 2489 | 521 | 587 |
| dell1 | CART | 1073 | 4230 | 818 | 1046 |
| dell1 | C4.5 | 1686 | 4172 | 836 | 861 |

Peak RSS: 74.0 → 31.0 GiB (−58%), i.e. the presorted columns (50.8 GB of
features plus spare slots) replaced by 6.35 GB of codes, two 32 MB row lists
and the histogram buffers (7.2 MiB each; at most 136 live in the gate's
CART d10 run on 48 threads, ~1 GB). With the 23.7 GiB of raw values that stay (the partition reads them),
the CPU now needs about as much RAM as the GPU backends (24 GiB) plus 7 GiB.

Why it is faster: a presorted level reads and writes 8-byte entries for every
(row, feature); here a level reads at most the smaller children's codes
(1 byte per (row, feature), plus the subtraction of 7 MB per split) and moves
4-byte row ids once, not once per feature. C4.5 gains a little more, partly
because the code build (which yields the distinct values as a by-product) is
cheaper than C4.5's presort plus its distinct-value pass (0.52 vs 0.82 s on
epyc).

## Verdict

**Merge** (user decision). On MNIST8M at depth 10, the setting that matters
most, training is 2.5–3.4× as fast on epyc and dell (−59% to −71%), deeper
trees −56% to −75%, one thread −72% to −78%, with 58% less peak RAM and
byte-identical trees everywhere. Datasets that do not qualify are unchanged
(within noise). The cost is one new file of ~840 lines (with comments) next
to the presorted builder; for a 3× speed-up and less than half the memory on
the qualifying dataset that seems worth it, but it helps only datasets whose
every feature has ≤ 256 values.

## Notes and caveats

* Only MNIST8M among the benchmark datasets qualifies; chess has continuous
  features. A mixed design (histograms for qualifying features, presorted
  columns for the rest) would reach covertype/ECBDL'14/SOREL's discrete
  features but is a larger change; not attempted. GPU not attempted.
* The qualification scan costs one partial pass for datasets that fail: it
  stops as soon as any column chunk exceeds 256 values (HIGGS/ECBDL within
  noise above). A dataset whose only wide column is last would scan the
  others fully once (~0.1–0.5 s per 25 GB) before falling back.
* `--hybrid` / `--gpu-only` and `--baseline` / `--simple` are unchanged.
* `DT_HIST_SPARSE_ROWS` is a test knob (dense/sparse forcing in `check.sh`).
* Serial runs are 1 tree per variant (ref takes 2–3.5 min a tree).
* dell1 has twice dell2–4's memory channels; its numbers are not comparable
  with dell2–4's (the gate's dell4 numbers are).

Data: `docs/experiments/data/p03/` (`*-times.csv` per node and part,
`summary-rows.md`, the job script, cases and variants).
