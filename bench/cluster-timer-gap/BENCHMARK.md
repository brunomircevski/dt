# What the continuous training timer adds (2026-12-19)

Until 2026-12-19 ./tree's `train total` was the sum of its phases (GPU setup, presort, build, prune). Since then it is one interval: from `trainTree()`'s start, with the input in memory and validated, to the finished tree, C4.5's pruning included; the process start, the CUDA context, loading, evaluation and freeing the tree's working memory stay outside ([src/app/trainer.h](../../src/app/trainer.h)). The phases are still reported; what lies between them is printed as `other` (the grower's construction and allocations, the split rules' tables, the steps between phases), and the phases plus `other` make the total (checked by `tests/check.sh`). The unix window that `--repeat` prints for the energy measurement is the same interval.

**History since 2026-12-24:** every ./tree result but `--baseline`'s was measured again on 38f78b59 with the continuous timer ([bench/README.md](../README.md)), so the papers' numbers no longer rest on the bound below or on converted timelines (`--baseline` keeps the sum of its phases; its runs take over a minute).

This folder measures `other` on the CPU, to decide which CPU results the change affects. ./tree 78835ff2, the papers' CPU protocol (fresh process per run, data in `/dev/shm`, 2 s CPU warm-up, interleaved, `--hash-trees`), 30 runs each, CART and C4.5 at depth ≤ 10:

| Folder | Node, job | Threads | `other`, CART | `other`, C4.5 | share of the training time, CART / C4.5 |
|---|---|--:|--:|--:|--:|
| `cpu-epyc-susy` | epyc1, 501 | 1 | 0.30 ms | 0.50 ms | 0.01% / 0.02% |
| `cpu-epyc-susy` | epyc1, 501 | 48 | 0.30 ms | 0.52 ms | 0.21% / 0.35% |
| `cpu-epyc-higgs` | epyc1, 501 | 48 | 0.31 ms | 0.52 ms | 0.10% / 0.15% |
| `cpu-epyc-chess_1m` | epyc1, 501 | 48 | 0.30 ms | 0.58 ms | 1.56% / 2.48% |
| `cpu-epyc-chess_10m` | epyc1, 501 | 48 | 0.30 ms | 0.51 ms | 0.82% / 1.17% |
| `cpu-dell-susy` | dell2, 502 | 1 | 0.40 ms | 0.71 ms | 0.01% / 0.02% |
| `cpu-dell-susy` | dell2, 502 | 48 | 0.62 ms | 0.98 ms | 0.30% / 0.41% |
| `cpu-dell-higgs` | dell2, 502 | 48 | 0.52 ms | 1.03 ms | 0.10% / 0.16% |

`other` is a fixed cost of about 0.3–1 ms, independent of the data size (SUSY and HIGGS alike), so it matters only for the shortest runs. On every CPU result in the papers it is at most 0.35% (epyc, SUSY, C4.5, 48 threads), far below the runs' spread; on CHESS 1M and 10M (docs only) it is up to 2.5%, within their 7–8% spread. **The CPU results are therefore not rerun**: the old sum of phases understates them by the amounts above, which the papers state as the bound. Later CPU runs (`run.py` records `other_seconds`) use the continuous timer.

## The GPU results

On the GPU the same gap is larger (the GPU-side setup, 0.4–0.7 ms for CART and 1.0–2.0 ms for C4.5, up to 1.9% on SUSY), and every GPU run since 2026-11-21 recorded its timeline: the `build` span ends at the finished tree before C4.5's pruning, on the same clock that the continuous timer uses (origin at `trainTree()`'s start). For those runs the continuous time is `build` span end + `prune_seconds`, which [bench/tools/continuous_train.py](../tools/continuous_train.py) writes into `train_seconds` (keeping the old value as `train_seconds_phase_sum`, marking the row `train_seconds_from`). Validation on hopper with the new binary (job 500 and the checks of job 506, SUSY, `--gpu-only` and `--hybrid`, CART and C4.5): the timer's `train total` equals `build` end + prune within 0.1 ms. The papers' GPU comparison (`cluster-final-2026-12/vs-hopper-*`) was rerun instead, since the libraries' upload changed as well.
