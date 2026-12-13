# P02: binary gain bound from two corners instead of four (December 2026)

Proposal 2 of `PROPOSALS.MD`. Branch `t3/binary-gain-bound-corners`, code
commit da72bbdd on main 8060d41b. Reference: `~/jobs/proposals/ref` (main
8060d41b, job 500); new: build job 503 (copies in `~/jobs/proposals/p02/bin/new`).

**Verdict: correct, tree-identical, skip rate unchanged, no measurable speed-up
(all within noise). Safe to merge as a simplification. Do not expect a time
gain.**

## Change

* CPU, `TwoClassSweep::advance()` (`src/build/cpu_sweep.h`): the block bound
  is `max(estimateAt(l0hi, l1lo), estimateAt(l0lo, l1hi)) + boundSlack`
  instead of the max over all four corners.
* GPU, `tileBoundKernel` (`src/build/gpu_kernels.cuh`):
  `tileUpper = fmax(gainAt(after0, before1), gainAt(before0, after1))`.
* `boundSlack_`, `kMargin`, `kTieEps` and `kTileBoundGap` are unchanged. The
  proof is in the `kBoundBlock` comment.

## What the bound bounds

Both bounds bound the **raw impurity decrease** of one feature's cuts. For
C4.5 that is the information gain (`cutGain`, entropy). The gain ratio and the
MDL threshold cost enter only when features are compared (`chooseC45`,
`src/algo/split_rules.cpp`). Within a feature, C4.5 picks the threshold by raw
gain (`split_math.h`, "Both algorithms pick the threshold of a feature by raw
gain"). Split information never enters the bound. The CPU skip test compares
it with the best raw gain so far in the same sweep. The GPU test compares it
with an exact raw gain of the same segment (C4.5) or of the node (CART,
`nodeLower`). So the proof below covers both criteria as the code uses them.

## Proof

Let the node have class totals A (class 0) and B (class 1), n = A + B. Let
h(x, y) = (x + y)·φ(x / (x + y)), with h(0, 0) = 0, be the weighted impurity of
a child with class counts (x, y):

* Gini: φ(p) = 2p(1 − p);
* entropy: φ(p) = −p log2 p − (1 − p) log2(1 − p).

φ is concave, so h, its perspective, is concave and positively homogeneous of
degree 1 on the closed quadrant (and continuous, with h → 0 at the origin).
The weighted child impurity of the left counts (a, b) is

  W(a, b) = h(a, b) + h(A − a, B − b),   (a, b) ∈ [0, A] × [0, B],

and gain = (h(A, B) − W(a, b)) / n. W is a sum of concave functions, so it is
concave, and the gain is convex.

1. **The gain is ≥ 0, and it is 0 on the diagonal** {(tA, tB)}. A concave
   1-homogeneous h is superadditive: h(u + v) = 2h((u + v)/2) ≥ h(u) + h(v).
   So W ≤ h(A, B). On the diagonal, W = t·h(A, B) + (1 − t)·h(A, B) = h(A, B).
2. **Restricted to a horizontal or vertical line, the gain is convex and has
   its minimum where the line meets the diagonal.** On b = b1 (B > 0) that is
   a* = b1·A/B ∈ [0, A]. On a = a1 (A > 0) it is b* = a1·B/A ∈ [0, B]. A convex
   function of one variable does not decrease to the right of its minimum.
3. **The lower-left corner.** Take the box [a1, a2] × [b1, b2] ⊆ [0, A] × [0, B].
   If a1 ≥ a*, the gain does not decrease along b = b1 from a1 to a2, so
   gain(a1, b1) ≤ gain(a2, b1). Otherwise a1 < b1·A/B, so b1 > a1·B/A = b*.
   Then the gain does not decrease along a = a1 from b1 to b2, so
   gain(a1, b1) ≤ gain(a1, b2).
4. **The upper-right corner.** The map (a, b) → (A − a, B − b) keeps W, so it
   keeps the gain. It maps the box to [A − a2, A − a1] × [B − b2, B − b1].
   The corner (a2, b2) becomes that box's lower-left corner, and the two
   opposite corners map to each other. Step 3 then gives gain(a2, b2) ≤
   max(gain(a2, b1), gain(a1, b2)).
5. **Degenerate cases.** If A = 0 or B = 0, the box is a segment, and its two
   ends are the two opposite corners.

So the maximum over the box (by convexity, over its four corners) equals the
maximum over (a2, b1) and (a1, b2): (l0hi, l1lo) and (l0lo, l1hi) on the CPU,
(after0, before1) and (before0, after1) on the GPU. The GPU's `gainAt`
returns 0 for an empty side. That is the continuous extension (W = h(A, B)
at (0, 0) and (A, B)), so the proof covers it too.

**Rounding.** The new bound is the maximum of a subset of the same computed
values as before, so in floating point it is ≤ the old one. In exact
arithmetic the two are equal. `boundSlack` (CPU) covers |estimate − exact| at
*any* count vector. So est(opposite corner) + slack ≥ exact max over the box,
and the CPU argument is unchanged. On the GPU, `kTileBoundGap` = 1e-8 covers
`cutGain`'s rounding, which is the same at any corner. A same-direction
corner can exceed both opposite corners only by rounding, and only when it
ties with them in exact arithmetic. That is far inside the slack and the gap.

## Skip rate

Temporary counters (`docs/experiments/data/p02/add_stats.py`, applied to
copies of the ref and new source trees, built in job 504, run in hopper job
517). CPU: bounded blocks, blocks skipped, cuts skipped (block + further), and
cuts reaching the bounded loop. GPU: tiles that a bound could skip, and tiles
it skipped. Cases: SUSY, HIGGS (depth 10 and unlimited), ECBDL'14 15M, SOREL
4M, chess 100M (depth 10). Each with CART and C4.5 × `--parallel`,
`--gpu-only`, `--hybrid` (GPU and CPU parts).

**Every counter is identical, ref vs new, in every case**
(`data/p02/skip-stats.csv`). For example, HIGGS CART unlimited, `--parallel`:
348,085,431 bounded blocks, 262,779,997 skipped; `--gpu-only`: 41,303,285
tiles, 1,373,633 skipped. On SOREL 4M CART `--parallel`, 339,338,165 of
418,123,029 blocks were skipped. The GPU's ECBDL/SOREL runs in that job did
not fit: another user had 67 GB of each H100. Their CPU counters are
identical.

## Tree identity

`--dump` SHA-256, ref vs new, from the ab.sh runs (every run of a case has
the same hash). **0 mismatches** in:

| Node | Backend | Datasets x settings |
|---|---|---|
| epyc1 | `--parallel` | SUSY, HIGGS (d10, unlimited), ECBDL'14 15M (d10, unlimited), **full ECBDL'14 (d10)**, SOREL 4M (d10, unlimited), chess 1M/10M/50M/100M/500M/1B/2B (d10; 2B also unlimited); CART and C4.5 |
| dell2 | `--parallel` | same as epyc |
| dell2 | `--optimized` (serial) | SUSY, HIGGS (d10, unlimited), ECBDL 15M d10, SOREL 4M d10, chess 100M; CART and C4.5 |
| ampere (A100 40 GB) | `--gpu-only`, `--hybrid` | SUSY (d10, unlimited), HIGGS (d10, unlimited), chess 1M/10M/100M/500M/1B; CART and C4.5 |
| hopper (H100, shared: 67 GB used by another user) | `--gpu-only`, `--hybrid` (real binaries, job 535) | SUSY (d10, unlimited), HIGGS (d10, unlimited), chess 100M; CART and C4.5 |
| hopper | stats builds, all three | SUSY, HIGGS, chess 100M (GPU); all cases (CPU) |

`tests/check.sh` passed with the new `./tree` (hopper, job 517) and
`./tree_cpu` (epyc 514, dell 518).

**Not checked on the GPU:** ECBDL'14 15M, SOREL 4M and chess 2B with
`--gpu-only` / `--hybrid`. They need an 80 GB card, and during these runs
another user's open-ended jobs held every 80 GB GPU (hopper: 67 GB of each
H100 used at 100%; ampere: 74.5 GB of both 80 GB A100s). Their CPU paths and
the GPU kernel are covered by the cases above, and the change is the same
two lines of the kernel for every dataset.

## Timing

Interleaved ab.sh, order rotating, 5 rounds × 3 trees (`--repeat 3`,
5 s warm-up). Medians of 15 trees, ms, with [min-max]. Raw:
`data/p02/times-*.csv`, all rows: `data/p02/summary.txt`.

`--parallel`, 48 threads, whole node (`--exclusive`):

| Node | Case | ref ms | new ms | Δ % |
|---|---|--:|--:|--:|
| epyc1 | SUSY CART d10 | 134.1 [125-207] | 133.2 [121-156] | −0.7 |
| epyc1 | SUSY C4.5 d10 | 147.7 [143-170] | 148.8 [138-174] | +0.7 |
| epyc1 | HIGGS CART d10 | 306.9 [298-326] | 298.9 [294-323] | −2.6 |
| epyc1 | HIGGS C4.5 d10 | 336.6 [329-357] | 338.8 [335-367] | +0.7 |
| epyc1 | HIGGS CART unl. | 797.5 [786-805] | 786.3 [773-804] | −1.4 |
| epyc1 | HIGGS C4.5 unl. | 887.1 [875-908] | 884.0 [878-900] | −0.4 |
| epyc1 | ECBDL 15M CART d10 | 4448 [4393-4497] | 4453 [4395-4554] | +0.1 |
| epyc1 | ECBDL 15M C4.5 d10 | 4693 [4586-4774] | 4691 [4620-5028] | −0.0 |
| epyc1 | SOREL 4M CART d10 | 4985 [4921-5076] | 4964 [4876-5000] | −0.4 |
| epyc1 | SOREL 4M C4.5 d10 | 5009 [4955-5102] | 5009 [4925-5092] | 0.0 |
| epyc1 | chess 1B CART d10 | 1585 [1549-1721] | 1571 [1542-1943] | −0.9 |
| epyc1 | chess 1B C4.5 d10 | 1850 [1704-2142] | 2060 [1705-2126] | (two-speed) |
| dell2 | SUSY CART d10 | 219.5 [197-241] | 210.3 [199-223] | −4.2 |
| dell2 | SUSY C4.5 d10 | 246.3 [230-261] | 241.5 [226-257] | −2.0 |
| dell2 | HIGGS CART d10 | 603.3 [582-631] | 598.6 [578-632] | −0.8 |
| dell2 | HIGGS C4.5 d10 | 722.4 [695-755] | 727.3 [698-762] | +0.7 |
| dell2 | HIGGS CART unl. | 1231 [1197-1272] | 1246 [1217-1277] | +1.2 |
| dell2 | HIGGS C4.5 unl. | 1508 [1470-1564] | 1500 [1460-1565] | −0.5 |
| dell2 | ECBDL 15M CART d10 | 11065 [10850-11200] | 11127 [10911-11461] | +0.6 |
| dell2 | ECBDL 15M C4.5 d10 | 13353 [12921-13716] | 13153 [13008-13541] | −1.5 |
| dell2 | SOREL 4M CART d10 | 11488 [11316-11924] | 11485 [11324-11670] | −0.0 |
| dell2 | SOREL 4M C4.5 d10 | 13052 [12751-13279] | 13022 [12722-13165] | −0.2 |
| dell2 | chess 1B CART d10 | 4222 [4037-4412] | 4391 [4073-4539] | +4.0 |
| dell2 | chess 1B C4.5 d10 | 4784 [4447-5486] | 4760 [4447-5454] | −0.5 |

Chess 100M (and the chess rows above) swing by ±10-25% between runs on both
nodes, for ref and new alike. That is the known two-speed behaviour of big
chess builds (`docs/PERFORMANCE.md`). The bound does little there: few
distinct values, so most blocks hold no threshold.

GPU, ampere, idle A100 **40 GB** (GPU 3), `-c 16` shared node, 5 × 3:

| Case | `--gpu-only` ref / new ms | Δ % | `--hybrid` ref / new ms | Δ % |
|---|---|--:|---|--:|
| SUSY CART d10 | 145.0 / 144.5 | −0.3 | 249.5 / 252.4 | +1.2 |
| SUSY C4.5 d10 | 167.2 / 167.6 | +0.2 | 268.0 / 271.5 | +1.3 |
| HIGGS CART d10 | 292.1 / 286.7 | −1.9 | 397.2 / 383.3 | −3.5 |
| HIGGS C4.5 d10 | 325.2 / 335.5 | +3.2 | 410.5 / 411.5 | +0.2 |
| HIGGS CART unl. | 1560.0 / 1559.6 | −0.0 | 1835.7 / 1807.5 | −1.5 |
| HIGGS C4.5 unl. | 1562.7 / 1560.9 | −0.1 | 1415.7 / 1393.8 | −1.5 |
| chess 100M CART d10 | 177.5 / 177.1 | −0.2 | 283.3 / 283.2 | −0.0 |
| chess 100M C4.5 d10 | 189.0 / 188.6 | −0.2 | 293.3 / 294.3 | +0.3 |
| chess 1B CART d10 | 1184.0 / 1181.3 | −0.2 | 1285.1 / 1291.5 | +0.5 |
| chess 1B C4.5 d10 | 1252.9 / 1255.8 | +0.2 | 1358.1 / 1364.6 | +0.5 |

(Ranges are in `summary.txt`. The HIGGS spread is about ±5%; HIGGS hybrid
unlimited and CART d10 are 1.5-3.5% faster, but within the ranges.)

**Not measured:** hopper timing, and GPU timing on ECBDL 15M / SOREL 4M /
chess 2B. No 80 GB GPU was free, and running beside another user's jobs at
100% GPU use would not give comparable numbers. The `tileBound` kernel is a
few ms per build (one thread per tile), so even a large relative gain in it
cannot move a GPU build by more than noise.

**Registers** (`cuobjdump --dump-resource-usage`, `data/p02/registers.diff`):
only `tileBoundKernel` changed: sm_75 52 → 50, sm_80 48 → 48, sm_90 50 → 48.
Every other kernel is unchanged.

## Memory

Peak RSS (`/usr/bin/time %M`, median per case, `data/p02/rss.txt`) is the
same within ±0.1% in every case on epyc, dell and ampere. The largest
difference is −0.6% (HIGGS C4.5 unlimited, `--hybrid`). GPU memory is
unchanged by construction (no allocation was touched; the bound still writes
one double per tile).

## Why there is no speed-up

The bound runs once per 16 cuts (CPU) or once per tile (GPU). On the CPU the
four corners shared their `xlog`/`inverse` table reads (the compiler could
reuse `xlog[l0lo]` etc.), so two corners save fewer than half the loads. The
work per bounded block is dominated by counting the block's classes and
checking `distinct()`, not by the corners. The split search itself is only
10-25% of `--parallel` training (`bench/cluster-profiling`).
