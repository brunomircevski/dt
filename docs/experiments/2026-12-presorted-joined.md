# Faster presorted path, joined (December 2026)

Branch `perf/presorted`, from 17a41cbe ("ref"); merged into main as 2585fa81 (2026-12-22). It joins the parts of the
[GPU](2026-12-presorted-gpu.md) and [CPU](2026-12-presorted-cpu.md) reports that are worth merging:

1. GPU: tile bound for any number of classes (N1)
2. GPU: CART's partition does not count cuts (N2)
3. GPU: rows are marked only in the winning columns' tiles (M)
4. CPU: C4.5's distinct values collected in steps over runs
5. CPU: vectorized column statistics, two sets of counters in the presort

**Left out:**

* **N3, sweeping the children right after an in-place partition** (kept in the CPU report,
  reverted here). In `--hybrid` on the H100 without a depth limit it makes CART
  1-6% faster (ECBDL'14 10209 → 9576 ms, MNIST8M 6676 → 6295, SOREL 15926 → 15715), C4.5 not, and
  depth 10 not. Not enough for 61 lines.
* **Launching the split search only on the tiles the bound left** (on top of
  1-3): usually 1-7% more on ECBDL'14, MNIST8M and SOREL at depth 10, but it needs a second
  CPU-GPU round trip per level.

## Results

Depth 10, `--gpu-only`, train time in ms, medians of 6 (2 rounds of `--repeat 3
--repeat-warmup 1`, interleaved). "new" still contains N3, which only runs on the CPU.

| Set | Tree | H100 ref | new | change | A100 ref | new | change |
|---|---|--:|--:|--:|--:|--:|--:|
| ECBDL'14 15M | CART | 2456 | 2206 | -10% | 4422 | 3872 | -12% |
| ECBDL'14 15M | C4.5 | 2591 | 2532 | -2% | 4506 | 4426 | -2% |
| MNIST8M | CART | 2050 | 1639 | -20% | 2980 | 2337 | -22% |
| MNIST8M | C4.5 | 2020 | 1904 | -6% | 2927 | 2773 | -5% |
| SOREL 4M | CART | 2632 | 2344 | -11% | 4449 | 3885 | -13% |
| SOREL 4M | C4.5 | 2989 | 2946 | -1% | 4820 | 4741 | -2% |
| HIGGS | CART | 144 | 130 | -10% | 180 | 166 | -8% |
| HIGGS | C4.5 | 156 | 165 | +6% | 201 | 203 | +1% |
| SUSY | CART | 91 | 76 | -17% | 82 | 80 | -3% |
| SUSY | C4.5 | 78 | 79 | +1% | 99 | 101 | +2% |

HIGGS and SUSY ranges overlap between ref and new. The CPU's gains of 4 and 5 are in
the CPU report ("+ presort" column): C4.5 -9 to -19%, CART 0 to -4% on the wide sets.

**Trees** are the same as ref's, byte for byte, in every run. This branch without N3: 24 of 24
prefix cases with `--hybrid`, and `tests/check.sh` with `./tree` and `./tree_cpu`. With N3: the same
and 24 of 24 with `--gpu-only`.

Data: [data/presorted-joined](data/presorted-joined) (`pd10h`/`pd10a`: depth 10 on the H100 / A100,
`pfullh`: no limit, `pliteh`: with (`pres`) and without (`plite`) N3).

## Checks before and after the merge

An independent review proved each part exact and compared the branch with ref on
random inputs: 16,772 GPU datasets (up to 185M rows, up to 16 classes and more
tiles than one per node; A100, H100, RTX 2080 Ti) and 7,788 CPU datasets, no
difference; the address, undefined-behavior and thread sanitizers and CUDA's memcheck
found nothing; deliberately broken copies were all caught. On main after the merge,
`--parallel` built the published trees (`tree_sha256`) on every full set, ECBDL'14 and
SOREL-20M included, CART and C4.5 at depth 10.

**Theoretical limit:** near-ties are gains within 1e-12, and that relation is not
transitive. With thousands of attributes whose gains form a ladder of smaller
steps, the winner can depend on which of them a bound removed. Not seen in any test.

**Found on the way, in ref too, fixed in b203b2eb:**
- C4.5 on more than 65,536 rows: two columns with the same gain ratio and a small
  split information (a column and its negation; yes/no columns that each hold one
  rare class) could be chosen differently by the CPU and the GPU. Their gains
  differ in the last bits, and the division magnified that past the tolerance, which
  now follows the split information.
- Infinite feature values: the threshold next to one is infinite or NaN, so
  `--baseline` built another tree. Both loaders now refuse them, like NaN. No
  dataset here has any.

`tests/check.sh` covers both.
