# Proposal 1: compact presorted entries (4 bytes instead of 8). Rejected at the gate

December 2026, branch `t3/compact-presorted-entries`, base 8060d41b. The gate
was CPU only. The GPU was out of scope for this round, and its gate (G7) was
not measured.

## What was tested

Proposal 1 (PROPOSALS.MD) replaces the 8-byte presorted entry
`{float value; row << classBits | class}` with a 4-byte word
`row << (classBits + 1) | differs << classBits | class`, where `differs`
says whether the entry's value differs from the previous entry's in the
node's column. A stable partition keeps the bit exact: an entry written to a
child gets the OR of the bits of every entry that passed since that child's
previous entry. Thresholds come from the raw column when a cut wins.

The gate asks for the whole fused partition + child sweep with the bit
carried through the partition, against main's 8-byte path, on epyc and dell
with 48 threads, for CART at the shapes of HIGGS, ECBDL'14 15M and chess.

`bench/tools/p01-gate/gate.cpp` is a standalone program built with the
Makefile's flags. It links the repository's loader, presort, `SplitRules` and
thread pool, and grows the top of the real CART tree (depth limit 10) level
by level. It covers every node that main partitions out of place
(at least 2^15 rows) and follows main's rules:

* the root sweeps, in chunks of cuts when there are fewer features than
  threads (`sweepInChunks`, copied from main), otherwise one feature per thread;
* the marks: from the raw values for nodes with at least 1/8 of the rows,
  otherwise from the winner's column;
* nodes of 2^20+ rows with few columns to move (chess): the partition in
  16K-entry blocks on all threads, then the children's sweeps. With 4-byte
  entries the block chain also passes each side's carry bit, and a block
  finds its own trailing carries by scanning back from its end;
* every other node: the fused partition and the children's sweeps through
  the L1 staging buffers (`partitionAndSweep`, `TwoClassSweep`). There is one
  item per (node, column), and all nodes of a level share one `parallelFor`.

The 8-byte side runs main's code, copied (`TwoClassSweep` is used as is). The
4-byte side is the same code with the bit:
* `CompactSweep`: a cut is a threshold when the current entry's bit is set;
  a block of 16 has no threshold when the OR of its bits is 0.
* The moves and staging loops carry two accumulators, one per side.

All variants grow the same splits (feature, left count and threshold of every
simulated split compared in every repetition). There were 257 splits on HIGGS,
256 on ECBDL 15M and 5 on chess. Each repetition presorts again, the
variants' order rotates, and repetition 0 is a discarded warm-up. HIGGS has 7
repetitions, chess_100m 5, chess_1b and ECBDL 15M 3. The whole nodes were
exclusive: epyc1 (EPYC 9255) and dell2 or dell4 (Xeon 6542Y, 512 GB). Times are
medians in ms, [min-max].

## Results

### Final gate run (jobs 728 epyc1, 729 dell2)

`8-byte` = main. `4b-nt4` = the proposal (4-byte non-temporal stores, OR carry).
`8b-fake` = main's 8-byte loops plus the 4-byte variant's carry arithmetic as
dummy work (same entries, same tree). It measures what the carry alone costs.
`4b-count` = the carry as a count of bits (shorter dependency chains).

Time of everything the gate simulates (sweeps + marks + partitions):

| node | dataset | 8-byte | 8b-fake | 4b-nt4 | 4b-nt4 / 8-byte | 4b-count / 8-byte |
|---|---|---|---|---|---|---|
| epyc1 | HIGGS (10.5M x 28) | 245.4 [243.6-250.5] | 360.1 | 315.7 [314.7-317.7] | **1.286** | 1.584 |
| epyc1 | ECBDL'14 15M (x 631) | 3163.6 [3162.9-3167.1] | 4670.3 | 3892.0 [3890.1-3899.0] | **1.230** | 1.348 |
| epyc1 | chess 100M (x 2) | 50.9 [50.6-51.4] | 51.1 | 54.9 [51.5-58.4] | 1.080 | 0.980 |
| epyc1 | chess 1B (x 2) | 913.5 [901.6-952.5] | 897.2 | 924.0 [877.0-926.2] | 1.012 | 1.003 |
| dell2 | HIGGS | 467.1 [452.8-477.9] | 538.0 | 425.1 [414.8-431.2] | 0.910 | 1.285 |
| dell2 | ECBDL'14 15M | 8504.1 [8492.4-8511.5] | 8838.6 | 5416.9 [5369.6-5428.3] | **0.637** | 0.715 |
| dell2 | chess 100M | 163.6 [154.7-219.6] | 156.4 | 135.5 [131.3-176.6] | 0.828 | 0.835 |
| dell2 | chess 1B | 2273.5 [2169.7-2379.5] | 2184.2 | 1772.3 [1754.9-2771.7] | 0.780 | 0.778 |

The fused partition + sweep phase alone (HIGGS, ECBDL), as a ratio to 8-byte:

| node | dataset | 8b-fake | 4b-nt4 | 4b-count |
|---|---|---|---|---|
| epyc1 | HIGGS | 1.522 | 1.331 | 1.661 |
| epyc1 | ECBDL 15M | 1.508 | 1.271 | 1.395 |
| dell2 | HIGGS | 1.182 | 0.917 | 1.366 |
| dell2 | ECBDL 15M | 1.043 | 0.637 | 0.720 |

The sweeps alone (root and unfused) are faster with 4-byte entries
everywhere: 0.57-0.86 on epyc and 0.63-0.76 on dell.

### Store variants (jobs 717 epyc1, 718 dell4)

The first epyc run (job 704) was 1.26-1.34x slower, so the 4-byte stores were
the first suspect. Three ways to write the 4-byte entries were compared:
`4b-nt4` (movnti, 4 bytes), `4b-line` (a 64-byte line buffer per side,
written as 16-byte non-temporal stores) and `4b-plain` (ordinary stores).
Total time as a ratio to 8-byte:

| node | dataset | 4b-nt4 | 4b-line | 4b-plain |
|---|---|---|---|---|
| epyc1 | HIGGS | 1.313 | 1.274 | 1.305 |
| epyc1 | ECBDL 15M | 1.239 | 1.140 | 1.184 |
| epyc1 | chess 1B | 0.921 | 1.014 | 0.938 |
| dell4 | HIGGS | 0.872 | 0.859 | 0.927 |
| dell4 | ECBDL 15M | 0.615 | 0.589 | 0.805 |
| dell4 | chess 1B | 0.779 | 0.897 | 0.789 |

(chess_100m crashed in this run: the line buffer underflowed an index, which
was fixed for the final run.) No store variant makes epyc faster.

## Why epyc loses

On epyc the fused path does not wait for memory. With only the carry
arithmetic added, main's 8-byte loop is already 1.51-1.52x slower on HIGGS and
ECBDL (`8b-fake`), and halving the bytes wins back only part of that (1.27-1.33x).
The carry is two dependent operations per entry on each side's accumulator,
plus the select. It is inherent in keeping the `differs` bit exact through a
stable partition. The count-based formulation (one add, two selects, one
compare) is slower still.

On dell the same loop is bound by memory bandwidth, and half the bytes win
clearly: ECBDL 15M 0.64, chess 1B 0.78, HIGGS 0.86-0.92 of main's time for
the big-node work. On chess, the blocked partition is neutral on epyc and
faster on dell (0.76-0.96).

## Verdict

**Rejected at the gate.** The proposal required the prototype to be
"clearly faster on epyc and dell". It is clearly faster on dell but 23-29%
slower on epyc for the cases that dominate CART's CPU time there (HIGGS and
ECBDL 15M at depth 10), and neutral on chess. The full implementation would
need two entry types in every sweep, partition, presort and hand-off. It was
not started. Per the experiment rules, the memory saving would count only if
time stayed the same. With 4 instead of 8 bytes per entry, the presorted
columns would shrink by `4 · (F + spare) · n`: about 2.3 GB on HIGGS and
41 GB on ECBDL 15M. The saving does not count, because epyc gets slower.

A machine-dependent choice (4-byte entries on bandwidth-bound Xeons only)
would keep both code paths and is not recommended under the "simple code"
rule.

Tree identity: no change was made to `src/`, so the trees are main's. The
gate checks that its 4-byte variants pick the same splits as main's 8-byte
code (all 257 / 256 / 5 splits, every repetition, every variant).

## Data

`docs/experiments/data/p01/`: the job script (`gate.sh`) and all gate
logs (per-repetition phase times, RESULT lines with medians and ranges).
* `gate-dell-699` and `gate-dell-707` are the first dell runs. 699 used the
  first blocked-partition carry, which put the carry logic in the count loop
  (chess blocked 1.04-1.07x on dell).
* `gate-epyc-704` is the first epyc run.
* `gate2-*` are the store variants.
* `gate3-*` are the final runs.

The source is `bench/tools/p01-gate/gate.cpp`.
