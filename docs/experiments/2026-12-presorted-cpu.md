# Faster CPU path for presorted columns (December 2026)

> N3 (3 below) was left out in the end: [joined report](2026-12-presorted-joined.md).

Branch `perf/presorted-cpu`, base 17a41cbe. `./tree --parallel` on 48 threads,
and `--optimized` on one.

Kept, a commit each:

1. **C4.5's distinct values** are collected in steps, not entry by entry.
2. **Presort:** the first read of a column is vectorized, and the key counts
   use two sets of counters.
3. **N3:** the children of wide nodes that are partitioned in place are swept
   column by column, right after each column's partition. The commit also forces
   the per-entry helpers inline.

Dropped: N6 (counting the keys during the first read), F (more threads for
narrow data), and write-combining in the presort's scatter.

## Method

* Slurm jobs on whole nodes (`--exclusive`): epyc1-2 (2 x EPYC 9255) and dell2-4
  (2 x Xeon Gold 6542Y, 512 GB). Data in `/dev/shm`.
* The variants are interleaved in one job and their order rotates from round to
  round: `--repeat 2..3 --repeat-warmup 1`, 2-3 rounds.
* Tables: median train time in ms, [min-max], number of runs, change against
  the reference (`tree_cpu` built from 17a41cbe).
* ECBDL is the first 15M rows, SOREL the first 4M; MNIST8M and HIGGS are the
  full training sets. "MNIST 500k" and "HIGGS 2M" are prefixes.
* Raw times and trees' hashes: `data/presorted-cpu/<job>.csv`.

## Where the time went

`--profile`, reference, depth 10, epyc. Shares of the 48 threads' time:

| Case | Partition + fused sweep | Presort | Sweep | Idle | Partition in place |
|---|--:|--:|--:|--:|--:|
| ECBDL CART | 57.6% | 20.1% | 16.4% | 4.9% | 0.8% |
| ECBDL C4.5 | 53.6% | 27.7% | 14.6% | 3.7% | 0.3% |
| SOREL CART | 50.5% | 24.7% | 20.4% | 2.0% | 2.4% |
| SOREL C4.5 | 49.9% | 32.3% | 13.6% | 3.4% | 0.7% |
| MNIST8M CART | 50.2% | 18.6% | 24.8% | 3.7% | 2.4% |
| MNIST8M C4.5 | 49.1% | 24.8% | 21.5% | 3.7% | 0.7% |
| HIGGS CART | 33.4% | 22.7% | 18.6% | 22.9% | 0.8% |
| HIGGS C4.5 | 28.5% | 22.6% | 16.9% | 30.4% | 0.5% |

Two things follow. C4.5's presort is much longer than CART's: it reads every
sorted column twice more for the distinct values. And nodes partitioned in place
take under 3% at depth 10, so N3 cannot gain much there (SOREL CART without a
depth limit: 11.5%).

## Results

Depth 10, 48 threads. The commits are added one after the other, and every change
is against the reference.

| Case | Node | Reference | + distinct values | + presort | + N3 (all) | Runs |
|---|---|--:|--:|--:|--:|--:|
| ECBDL CART | epyc | 4002 [3994-4041] | 4024 [4002-4072] +0.5% | 3917 [3904-3970] -2.1% | 3921 [3888-3944] -2.0% | 6 |
| ECBDL CART | dell | 9299 [9256-9398] | 9373 [9239-9592] +0.8% | 9308 [9251-9447] +0.1% | 9229 [9043-9315] -0.7% | 6 |
| ECBDL C4.5 | epyc | 4248 [4240-4300] | 3886 [3865-3907] -8.5% | 3781 [3748-3812] -11.0% | 3790 [3759-3817] -10.8% | 6 |
| ECBDL C4.5 | dell | 11013 [10881-11213] | 9057 [8917-9120] -17.8% | 8946 [8852-9018] -18.8% | 8834 [8727-9016] -19.8% | 6 |
| SOREL CART | epyc | 4527 [4500-4536] | 4567 [4495-4590] +0.9% | 4336 [4301-4400] -4.2% | 4300 [4260-4330] -5.0% | 6 |
| SOREL CART | dell | 10016 [9880-10199] | 10063 [9928-10178] +0.5% | 9964 [9834-10109] -0.5% | 9723 [9629-9939] -2.9% | 6 |
| SOREL C4.5 | epyc | 4639 [4566-4703] | 4381 [4364-4482] -5.6% | 4209 [4146-4260] -9.3% | 4170 [4126-4233] -10.1% | 6 |
| SOREL C4.5 | dell | 11288 [11126-11648] | 9998 [9766-10155] -11.4% | 9923 [9757-10085] -12.1% | 9778 [9699-9883] -13.4% | 6 |
| MNIST8M CART | epyc | 2968 [2955-3008] | 2963 [2952-3009] -0.2% | 2864 [2839-2892] -3.5% | 2828 [2820-2865] -4.7% | 6 |
| MNIST8M CART | dell | 6548 [6497-6673] | 6532 [6489-6629] -0.3% | 6489 [6351-6635] -0.9% | 6347 [6294-6453] -3.1% | 6 |
| MNIST8M C4.5 | epyc | 3106 [3099-3143] | 2889 [2876-2921] -7.0% | 2765 [2749-2776] -11.0% | 2756 [2745-2780] -11.3% | 6 |
| MNIST8M C4.5 | dell | 7342 [7314-7374] | 6291 [6161-6439] -14.3% | 6172 [6146-6200] -15.9% | 6141 [6072-6170] -16.4% | 6 |

Small data (depth 10 unless stated):

| Case | Node | Reference | + distinct values | + presort | + N3 (all) | Runs |
|---|---|--:|--:|--:|--:|--:|
| HIGGS CART | epyc | 293 [291-298] | 293 [292-301] +0.1% | 290 [286-297] -1.0% | 289 [287-298] -1.2% | 6 |
| HIGGS CART | dell | 536 [526-542] | 532 [520-545] -0.6% | 536 [525-548] -0.0% | 533 [531-537] -0.5% | 6 |
| HIGGS C4.5 | epyc | 330 [324-337] | 326 [320-345] -1.1% | 321 [318-330] -2.8% | 325 [320-332] -1.5% | 6 |
| HIGGS C4.5 | dell | 651 [641-661] | 630 [625-640] -3.3% | 627 [622-633] -3.7% | 630 [621-638] -3.3% | 6 |
| SUSY CART | epyc | 125 [121-129] | 123 [120-127] -2.0% | 124 [121-127] -1.4% | 122 [121-127] -2.9% | 6 |
| SUSY CART | dell | 192 [189-200] | 190 [187-195] -1.4% | 192 [192-195] +0.1% | 192 [191-197] -0.2% | 6 |
| HIGGS CART, no limit | epyc | 788 [783-791] | 784 [782-791] -0.5% | 782 [780-789] -0.8% | 777 [774-779] -1.4% | 6 |
| HIGGS CART, no limit | dell | 1152 [1143-1165] | 1152 [1142-1169] -0.1% | 1153 [1149-1155] +0.0% | 1145 [1140-1151] -0.7% | 6 |
| MNIST 500k CART, no limit | epyc | 1868 [1832-2051] | 1852 [1834-1915] -0.8% | 1847 [1834-1878] -1.1% | 1714 [1691-1770] -8.2% | 6 |
| MNIST 500k CART, no limit | dell | 3799 [3780-4030] | 3796 [3739-4103] -0.1% | 3938 [3782-4072] +3.7% | 3186 [3158-4152] -16.1% | 6 |
| covertype CART, no limit | epyc | 35 [34-36] | 36 [35-37] +4.0% | 35 [35-35] +1.6% | 35 [34-37] +1.0% | 6 |
| covertype CART, no limit | dell | 51 [50-52] | 51 [50-52] +0.0% | 51 [50-56] +0.9% | 50 [50-51] -1.1% | 6 |

No depth limit, 48 threads:

| Case | Node | Reference | Branch | Runs |
|---|---|--:|--:|--:|
| MNIST8M CART | epyc | 13949 [13932-13965] | 12678 [12619-12715] -9.1% | 4 |
| MNIST8M CART | dell | 29840 [29613-29907] | 26511 [26362-26717] -11.2% | 4 |
| MNIST8M C4.5 | epyc | 16658 [16576-16723] | 15463 [15447-15541] -7.2% | 4 |
| MNIST8M C4.5 | dell | 35639 [35309-35858] | 31509 [31370-32014] -11.6% | 4 |
| SOREL CART | epyc | 42935 [42853-43018] | 41023 [41006-41041] -4.5% | 2 |
| SOREL CART | dell | 102353 [98941-105765] | 94894 [92858-96929] -7.3% | 2 |

One thread (`--optimized`):

| Case | Node | Reference | Branch | Runs |
|---|---|--:|--:|--:|
| HIGGS 2M CART, no limit | epyc | 4375 [4371-4391] | 4329 [4309-4354] -1.1% | 6 |
| HIGGS 2M CART, no limit | dell | 5634 [5625-5662] | 5593 [5584-5602] -0.7% | 6 |
| HIGGS 2M C4.5, depth 10 | epyc | 1445 [1435-1458] | 1463 [1452-1482] +1.2% | 6 |
| HIGGS 2M C4.5, depth 10 | dell | 2338 [2306-2366] | 2307 [2288-2325] -1.3% | 6 |
| MNIST 500k CART, depth 10 | epyc | 7793 [7678-8084] | 7381 [7359-7435] -5.3% | 4 |
| MNIST 500k CART, depth 10 | dell | 12667 [12548-12703] | 11915 [11890-12024] -5.9% | 4 |
| MNIST 500k C4.5, depth 10 | epyc | 7292 [7285-7320] | 7077 [7031-7110] -3.0% | 4 |
| MNIST 500k C4.5, depth 10 | dell | 12495 [12387-12728] | 11749 [11697-11881] -6.0% | 4 |

Chess, two features, depth 10, 48 threads (the final commit):

| Case | Node | Reference | Branch | Runs |
|---|---|--:|--:|--:|
| chess 500M CART | epyc | 750 [745-785] | 757 [736-796] +1.0% | 9 |
| chess 500M CART | dell | 1709 [1682-1788] | 1688 [1677-1761] -1.2% | 9 |
| chess 500M C4.5 | epyc | 966 [830-1062] | 843 [783-1013] -12.8% | 9 |
| chess 500M C4.5 | dell | 2043 [1886-2145] | 1976 [1758-2017] -3.3% | 9 |

## 1. C4.5's distinct values in steps

**What.** `distinctValues()` read every sorted column twice (count, then write).
Now it crosses a run of equal values in steps that double while they stay in the
run, then halve.

**Why exact.** The column is sorted, so if the entry a step ahead has the same
bits, so has every entry between.

**Result.** Kept. C4.5 at depth 10 is 6-9% faster on epyc and 11-18% on dell,
where memory bandwidth is the limit. CART does not run this code. 15 net lines.

## 2. Presort: vectorized statistics, two sets of counters

**What.** The first read of a big column (range, all integers, varying key bits)
had float min/max and a branch, so GCC did not vectorize it. It now works on the
bits as integers. The key counts go to two sets of counters for alternate rows,
because a run of equal values made each increment wait for the one before.

**Why exact.** The statistics are the same numbers and the counts the same sums,
so the key plans and the sorted columns do not change.

**Result.** Kept. Depth 1 (presort and the root's sweep), CART; this was the
prototype, where each half could be switched on alone:

| Case | Node | Reference | Vectorized | Two counters | Both | Runs |
|---|---|--:|--:|--:|--:|--:|
| ECBDL | epyc | 980 [971-998] | 876 [860-881] -10.6% | 963 [952-996] -1.7% | 868 [863-870] -11.4% | 9 |
| ECBDL | dell | 2257 [2232-2438] | 2203 [2123-2297] -2.4% | 2242 [2165-2329] -0.6% | 2205 [2164-2274] -2.3% | 9 |
| SOREL | epyc | 1288 [1280-1290] | 1128 [1121-1130] -12.4% | 1222 [1216-1227] -5.1% | 1068 [1059-1073] -17.0% | 9 |
| SOREL | dell | 2690 [2671-2776] | 2555 [2508-2642] -5.0% | 2596 [2572-2659] -3.5% | 2493 [2472-2602] -7.3% | 9 |
| MNIST8M | epyc | 667 [662-672] | 551 [550-569] -17.4% | 628 [618-636] -5.8% | 528 [523-540] -20.9% | 9 |
| MNIST8M | dell | 1471 [1462-1568] | 1369 [1360-1422] -7.0% | 1392 [1388-1444] -5.4% | 1333 [1322-1404] -9.4% | 9 |

At depth 10 that is 2-4% of CART on epyc and within the noise on dell. 24 net
lines.

## 3. N3: sweep right after the partition in place

**What.** Nodes below 2^15 rows are partitioned in place. If such a node has 2^18+
entries (rows x features), its children are swept right after each column's
partition, and the results go where the out-of-place path puts its own
(`Subtree::cuts`).

**Why exact.** The same sweep runs over the same entries, only earlier.

**Result.** Kept, mostly for deep trees: 5-12% with no depth limit. At depth 10 it
adds 2-3% on dell (SOREL and MNIST8M CART) and about 1% on epyc, below the 2% bar
there. 61 net lines.

**Inlining.** The first version made one-thread HIGGS 12% slower on epyc and 7% on
dell. The disassembly showed why: once `partition()` had grown, GCC 13 stopped
inlining `putEntry()`, so the partition loops made a call per entry. The per-entry
helpers are now `always_inline`. The one-thread MNIST gain is this and the sweeps
together. Changes to this file that once looked like "code placement" may have
had the same cause.

**Threshold.** 2^20 entries instead of 2^18 built alike. With N3 in place, moving the
out-of-place limit (2^15 rows) to 2^14, 2^16 or 2^17 changed nothing beyond
-1.0..+1.6%, so it stays.

## Dropped

**N6: count the top 16 key bits during the first read.** It saves one read of the
values, but the counting itself is the cost, not the read. Alone it changed CART by
-1.4..+0.8% (`ps1-*`). On top of the vectorized read it was slower on ECBDL (depth 1
on epyc: 928 ms against 880) and on SOREL on dell, and faster only on MNIST8M on dell,
where two sets of counters gain as much (`ps3-*`). Computing the prefixes in
vectorized blocks did not help either.

**Write-combining in the scatter** (a cache line per bucket, written with
non-temporal stores). An earlier trial had failed on HIGGS and SUSY; this one was
on wide data. 2-4% faster on dell but 5-7% slower on epyc for CART ("+ distinct
values" is the variant without it):

| Case | Node | Reference | + distinct values | + write-combining | Runs |
|---|---|--:|--:|--:|--:|
| ECBDL CART | epyc | 4002 [3988-4040] | 4055 [4052-4069] +1.3% | 4275 [4263-4278] +6.8% | 4 |
| ECBDL CART | dell | 9498 [9313-9574] | 9389 [9324-9596] -1.1% | 9249 [9214-9322] -2.6% | 4 |
| ECBDL C4.5 | epyc | 4240 [4226-4283] | 3913 [3899-3926] -7.7% | 4137 [4098-4176] -2.4% | 4 |
| ECBDL C4.5 | dell | 11002 [10849-11375] | 9070 [9016-9146] -17.6% | 8817 [8773-8852] -19.9% | 4 |
| SOREL CART | epyc | 4544 [4526-4554] | 4630 [4532-4665] +1.9% | 4784 [4761-4792] +5.3% | 4 |
| SOREL CART | dell | 10227 [10096-10583] | 10138 [10040-10193] -0.9% | 9906 [9792-10126] -3.1% | 4 |
| SOREL C4.5 | epyc | 4577 [4538-4676] | 4408 [4381-4472] -3.7% | 4614 [4604-4680] +0.8% | 4 |
| SOREL C4.5 | dell | 11293 [11127-11422] | 9980 [9896-10174] -11.6% | 9859 [9758-10036] -12.7% | 4 |

**F: more threads for narrow data.** The cheap version splits a big node's column
into two tasks, one per child, each reading the whole column. "Up to half": only
where that still gives at most a task per thread (SUSY, not HIGGS). "Always": for
every node with at most as many features as threads. Neither is faster:

| Case | Node | Reference | Without F | Up to half | Always | Runs |
|---|---|--:|--:|--:|--:|--:|
| HIGGS CART | epyc | 297 [293-299] | 297 [292-301] -0.1% | 295 [293-300] -0.7% | 333 [331-340] +12.3% | 8 |
| HIGGS CART | dell | 534 [529-552] | 530 [522-545] -0.6% | 529 [524-548] -0.9% | 608 [598-613] +13.9% | 12 |
| HIGGS C4.5 | epyc | 325 [322-337] | 333 [326-335] +2.4% | 327 [324-332] +0.6% | 369 [361-374] +13.6% | 8 |
| HIGGS C4.5 | dell | 653 [644-657] | 630 [620-640] -3.6% | 627 [622-641] -4.0% | 685 [673-697] +4.8% | 12 |
| SUSY CART | epyc | 124 [122-127] | 125 [123-130] +0.5% | 125 [123-128] +0.6% | 126 [122-130] +1.4% | 8 |
| SUSY CART | dell | 190 [188-193] | 190 [188-193] +0.2% | 192 [188-195] +0.9% | 192 [190-194] +1.1% | 12 |
| SUSY C4.5 | epyc | 136 [135-140] | 137 [134-141] +0.6% | 142 [141-144] +4.7% | 141 [140-144] +4.0% | 4 |
| SUSY C4.5 | dell | 223 [220-229] | 222 [218-226] -0.4% | 229 [223-235] +2.9% | 229 [225-233] +2.7% | 12 |

A real split into blocks needs the children's fused sweeps in chunks, with the
joins of `sweepInChunks()`. That was judged too much code and not tried.

## Checks

* **Trees.** Byte-identical `--dump` against the reference in every run above. The
  final commit was also compared on prefixes of ECBDL, SOREL, MNIST8M, HIGGS, SUSY
  and covertype (8 settings each: CART and C4.5, depth 10 and no limit, pruned,
  `--min-leaf 3`, `--parallel` and `--optimized`), and with no depth limit on
  ECBDL 15M CART, and pruned C4.5 on ECBDL 15M and SOREL 4M.
* **`tests/check.sh`** passes with `tree_cpu`.
* **Peak RSS** is unchanged (dell, reference and final commit): ECBDL C4.5 111.4 GiB,
  SOREL C4.5 112.2 and 112.3, MNIST8M CART 74.0, HIGGS CART 5.6.
* **Not tested: `--hybrid`.** Its small subtrees run in this builder, so N3 and the
  inlining apply there too, but no GPU build was made or timed on this branch.
* **Caveats.** Chess C4.5 varies by 20-30% from run to run on epyc, so its -12.8% is
  not a result. The no-limit SOREL runs are 2 per variant. One-thread HIGGS 2M
  C4.5 on epyc is 1.2% slower [1452-1482 against 1435-1458 ms] and 1.3% faster on
  dell.
