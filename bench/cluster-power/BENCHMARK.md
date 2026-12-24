# Energy per tree: ./tree's backends on epyc1 and hopper

How much energy one tree costs on each of ./tree's backends, measured for the
whole server at the power supply (PSU). There are two measurements, with one
folder each, both with the same method:

- **Serial-Opt, Multicore, GPU and Hybrid** ran on 38f78b59, the build of the
  papers' timing runs (2026-12-23/24).
- **Serial-Simple** (ECBDL'14 only) ran on 81bf6e6c (2026-11-20/22); its code
  has not changed since.

The GPU set-up is timed in both, as in the timing runs.

| Measurement | Folder | What | Servers | Jobs |
|---|---|---|---|---|
| [ECBDL'14 15M, depth ≤ 10](#ecbdl14-15m-depth--10-all-five-backends) | [`ecbdl_15m-depth10/`](ecbdl_15m-depth10/summary.md) | all five backends, CART and C4.5 | epyc1, hopper | 1090 + 528 + 560 + 657 (epyc1), 1075 + 559 + 562 + 616 (hopper), 549 (warm-up check) |
| [MNIST8M, no depth limit](#mnist8m-no-depth-limit-where---hybrid-gains) | [`mnist8m-nodepth/`](mnist8m-nodepth/summary.md) | Multicore (epyc1 and hopper), GPU and Hybrid, CART and C4.5 | epyc1, hopper | 1093 (epyc1), 1091 (hopper) |

**The paper's figure**, Fig. `energy` (`paper/figs/results-energy.pdf`, C4.5):
(a) ECBDL'14 15M at depth ≤ 10 and (b) MNIST8M without a depth limit, the CPU
backends on epyc1 and GPU and Hybrid on hopper, all on hopper **without its
three unused GPUs** (see "Without the unused GPUs" below); (b) also shows
Multicore on hopper, whose CPUs build Hybrid's subtrees. Its times are the
papers' timing runs', its energies adjusted to them
([The paper's numbers](#the-papers-numbers-at-the-timing-runs-times)).
`paper/tools/charts.py energy` draws it and writes a copy here:
[paper-fig-energy.pdf](paper-fig-energy.pdf), [.png](paper-fig-energy.png)
(shown below).

**Two servers: epyc1 and hopper.** The power benchmark needs one CPU server
and one GPU server, and uses our best of each: epyc1 (2× EPYC 9255) and
hopper (H100 PCIe + 2× Xeon Gold 6444Y). Since 2026-11-19 it no longer runs
on ampere or dell ([why](#why-not-ampere-and-dell)). Their last results
(2026-11-16, jobs 170, 172, 173) are kept in
[ampere-dell-2026-11-16](ampere-dell-2026-11-16/BENCHMARK.md).

**Energy** is the whole server's, at the PSU, over the training windows only
(the data load, the gaps between trees and the evaluation are left out). It
comes from each server's meter, modelled from the fast sensors
([Method](#method)). **Above idle** subtracts what the idle server would have
used in the same time.

**Without the unused GPUs** (the paper's numbers): hopper holds four H100s and
a GPU backend uses one, GPU 2. The other three idle at about 51 W each (155 W
together), whatever runs. "One GPU" below is the energy minus their NVML
energy: hopper as if it held only GPU 2. This applies to every backend alike,
so a CPU backend on hopper keeps GPU 2, idle. The paper states it once (Section
4, "we subtract 155 W for three idle GPUs") and reports hopper this way
throughout; epyc1 has no GPU.

## The paper's numbers: at the timing runs' times

The power runs' mean times differ from the papers' timing runs by up to 12%
([Time check](#time-check)). So that a case has one training time everywhere,
the paper gives the timing runs' time and the energy **at that time** (since
2026-12-22): `analyze.py` fits a straight line to the energy of every measured
tree against its time and reads it at the timing runs' mean time
(`summary.csv`, `at_timing_*`; `summary.md`, Time check, last column). Power is
that energy over that time. All with one GPU on hopper:

| Case | CART: t | E | measured | C4.5: t | E | measured |
|---|---|---|---|---|---|---|
| ECBDL'14 15M, Serial-Simple, epyc1 | 2,316 s | 609 kJ | 605 kJ | 2,628 s | 690 kJ | 684 kJ |
| ECBDL'14 15M, Serial-Opt, epyc1 | 148 s | 39.0 kJ | 39.2 kJ | 145 s | 38.5 kJ | 38.5 kJ |
| ECBDL'14 15M, Multicore, epyc1 | 3.90 s | 2.33 kJ | 2.33 kJ | 3.78 s | 2.24 kJ | 2.24 kJ |
| ECBDL'14 15M, GPU, hopper | 2.05 s | 1.23 kJ | 1.29 kJ | 2.32 s | **1.39 kJ** | 1.47 kJ |
| ECBDL'14 15M, Hybrid, hopper | 2.07 s | 1.28 kJ | 1.33 kJ | 2.43 s | 1.45 kJ | 1.49 kJ |
| MNIST8M, GPU, hopper | 10.3 s | 5.44 kJ | 5.43 kJ | 14.1 s | 7.19 kJ | 7.25 kJ |
| MNIST8M, Hybrid, hopper | 7.10 s | 6.02 kJ | 6.00 kJ | 8.33 s | **7.00 kJ** | 6.99 kJ |

- **Not adjusted:** Multicore on MNIST8M has no timing runs; the paper gives
  its measured time and energy.
- **Why a line and not constant power:** the extra time does not cost the mean
  power. On ECBDL'14 it is mostly a slower upload, at about 300–370 W against a
  mean of 570–600 W. On MNIST8M, GPU's slower C4.5 trees even use *less*
  energy (in the December runs hopper's CPUs drew less in them, at low
  clocks).
- **How far the line reaches:** every Multicore time and all GPU and Hybrid
  times but one lie within the measured trees' range. The exception is GPU,
  C4.5, on ECBDL'14: the timing runs' 2.32 s is 1.0% below the fastest of the
  150 measured trees (2.34 s), because the power runs had only hopper's slower
  upload. The fast ECBDL'14 trees are few (27 of 624 at or below the timing
  runs' time). Three one-thread times lie just outside their range (by at most
  0.9%).
- **With these numbers (C4.5):** GPU needs 38% less energy than Multicore on
  epyc1 on ECBDL'14 (CART 47%). On MNIST8M Hybrid is 1.69× faster than GPU at
  1.65× the power, so a tree costs 2.7% less (CART: 1.45× faster at 1.61× the
  power, 10.6% more).

The rest of this page gives the power runs as measured.

## ECBDL'14 15M, depth ≤ 10: all five backends

ECBDL'14 15M is the first 15M rows of ECBDL'14's training set, with 631
attributes. The trees are built to depth ≤ 10 without pruning, CART and C4.5.

**Jobs:**
- **Serial-Opt, Multicore, GPU and Hybrid (38f78b59):**
  - hopper: job 1075 (2026-12-23 19:44 – 2026-12-24 00:22,
    `hopper-2026-12-22/`), `--hybrid` at its swept `--handoff-rows`, 4096;
  - epyc1: job 1090 (2026-12-24 00:06–02:08, `epyc1-2026-12-22/`).
  - They replace the November and December processes of these backends,
    listed in `superseded.txt` in each older job folder (jobs 20, 22, 528,
    559, 560, 562, 793, 954), which `analyze.py` leaves out.
- **Serial-Simple (81bf6e6c):** 10 processes of one tree a case over three
  jobs per server:
  - hopper: 559 (2026-11-20 18:14–22:07), 562 (2026-11-21 02:09–06:55,
    `hopper-2/`), 616 (2026-11-21 15:54 – 2026-11-22 03:00, `hopper-3/`);
  - epyc1: 528 (2026-11-20 11:03–13:29), 560 (2026-11-20 23:25 – 2026-11-21
    03:02, `epyc1-2/`), 657 (2026-11-21 15:02 – 2026-11-22 01:10, `epyc1-3/`).
- **Warm-up check:** job 549 (hopper, 2026-11-20 15:08–15:41, 81bf6e6c,
  warm-ups of 0, 2, 5 and 15 s, 20 trees each; `check-hopper/`).

In the folder:
- every table, with more columns: [summary.md](ecbdl_15m-depth10/summary.md);
- every process: [runs.csv](ecbdl_15m-depth10/runs.csv);
- the meter models: [meter.csv](ecbdl_15m-depth10/meter.csv).

![the paper's figure: time, power and energy of one C4.5 tree](paper-fig-energy.png)

Energy per tree (± one standard deviation over the processes; "one GPU":
without hopper's three unused GPUs):

| Backend | Node | CART: t | E | above idle | one GPU | C4.5: t | E | above idle | one GPU |
|---|---|---|---|---|---|---|---|---|---|
| Serial-Simple | epyc1 | 2,298 s | 605 kJ ± 0.4% | 299 kJ | | 2,599 s | 684 kJ ± 0.2% | 338 kJ | |
| Serial-Simple | hopper | 2,550 s | 1.38 MJ ± 0.1% | 350 kJ | 988 kJ | 2,785 s | 1.51 MJ ± 0.1% | 382 kJ | 1.08 MJ |
| Serial-Opt | epyc1 | 147 s | 39.2 kJ ± 0.5% | 19.7 kJ | | 144 s | 38.5 kJ ± 0.4% | 19.4 kJ | |
| Serial-Opt | hopper | 252 s | 136 kJ ± 0.3% | 34.9 kJ | 97.6 kJ | 250 s | 135 kJ ± 0.7% | 34.6 kJ | 96.8 kJ |
| Multicore | epyc1 | 3.91 s | 2.33 kJ ± 0.4% | 1.82 kJ | | 3.78 s | 2.24 kJ ± 0.1% | 1.74 kJ | |
| Multicore | hopper | 8.27 s | 7.49 kJ ± 0.3% | 4.16 kJ | 6.22 kJ | 8.13 s | 7.36 kJ ± 0.3% | 4.08 kJ | 6.10 kJ |
| GPU | hopper (H100) | 2.21 s | 1.63 kJ ± 1.4% | 740 J | **1.29 kJ** | 2.59 s | 1.87 kJ ± 1.4% | 829 J | **1.47 kJ** |
| Hybrid | hopper (H100) | 2.21 s | 1.67 kJ ± 1.8% | 777 J | 1.33 kJ | 2.53 s | 1.88 kJ ± 0.5% | 861 J | 1.49 kJ |

Runs × trees:
- **Serial-Simple and Serial-Opt:** 10 × 1, each tree its own process, as in
  the timing runs' 10 runs.
- **The others:** 3 processes of 16–55 trees (about 120 s of training each).

![energy per tree](ecbdl_15m-depth10/chart-energy.png)

What it shows:

- **The H100 server uses the least energy per tree.** With one GPU, GPU takes
  1.29 and 1.47 kJ: 45% (CART) and 34% (C4.5) less than Multicore on epyc1
  (2.33 and 2.24 kJ). With all four GPUs (1.63 and 1.87 kJ) it is 30% and 17%
  less. Above idle, 0.74 and 0.83 kJ against 1.82 and 1.74 kJ.
- **Hybrid costs 1–3% more energy than GPU** (one GPU: 1.33 against 1.29 kJ,
  1.49 against 1.47 kJ) at about the same speed (2.21 s both, 2.53 against
  2.59 s). At depth ≤ 10 it hands almost nothing to the CPU threads, but its
  CPU packages draw 224–230 W against GPU's 208–216 W.
- **Serial-Opt uses 15–18× less energy than Serial-Simple**, and Multicore
  another 17× less than Serial-Opt. Serial-Simple on epyc1 uses 469× (CART)
  and 464× (C4.5) the energy of GPU with one GPU.
- **Idle power weighs on hopper's one-thread runs.** hopper idles at
  403–404 W (249–250 W without the unused GPUs), epyc1 at 133 W, so a Serial
  run costs 1.6–2.5× as much on hopper as on epyc1 with one GPU (2.2–3.5×
  with four).
- **The GPU and Hybrid trees take 4–12% longer than in the papers' timing runs**
  (Table 1, [Time check](#time-check)), on the same code:
  - Most of it is the host-to-device upload: the last tree of each process
    uploaded in 0.85–0.92 s, the timing runs in 0.75–0.86 s on average.
  - hopper's upload is bimodal (about 0.7 or 0.9 s, cause unknown; see
    [cluster-final-2026-12](../cluster-final-2026-12/BENCHMARK.md)), and the
    power job had almost only the slow mode. The test-set runs of
    2026-12-22/23 (`cluster-ecbdl`, job 655) took 2.22 and 2.56 s with GPU,
    as long as the power runs' 2.21 and 2.59 s.
  - At the timing runs' time a tree costs 2.4–5.7% less with one GPU
    (2.7–6.9% with four): [the paper's numbers](#the-papers-numbers-at-the-timing-runs-times).
  - Not rerun: a rerun cannot choose the upload's mode, and the measured
    trees are a valid sample of the slower one.
- **epyc1's meter idles differently in every job:** 119 W in job 528, 132 W
  in 560, 137 W in 657, 143 W in 22, 140 W in 23, 131 W in 1090 and 118 W in
  1093 (the pooled model: 133–138 W), and each job had the node to itself (`--exclusive`).
  - The pooled model gives Serial-Simple the same energy in all three jobs
    (within 0.5%), while the meter's own readings over
    the same trees differ by up to 2.8% between jobs (job 528 lowest).
  - The cause is outside the runs (no root access to the BMC or fans); a
    one-thread tree's energy on epyc1 is therefore known to ±2%. No
    conclusion depends on it.
- **Multicore on hopper** (not in the timing runs): its first tree of each
  process is 2% slower than the rest.

![power while training](ecbdl_15m-depth10/chart-power.png)

More charts:
- per node, CPU, GPU and PSU energy and power side by side, CART above C4.5:
  [epyc1](ecbdl_15m-depth10/chart-cpu-gpu-epyc.png),
  [hopper](ecbdl_15m-depth10/chart-cpu-gpu-hopper.png);
- power over time of each case's first process:
  [chart-traces.png](ecbdl_15m-depth10/chart-traces.png);
- the meter against the model: [chart-meter.png](ecbdl_15m-depth10/chart-meter.png).

## MNIST8M, no depth limit: where `--hybrid` gains

At depth ≤ 10 (above) the hybrid hands almost nothing to the CPU and is as
fast as GPU only. On MNIST8M without a depth limit it is 1.5–1.7× faster
([hybrid-vs-gpu-only](../hybrid-vs-gpu-only/BENCHMARK.md)). The question is
whether that speedup saves energy, given that the hybrid keeps every CPU core
busy next to the GPU.

MNIST8M has 8.1M samples × 784 attributes (25 GB as `.f32`). The trees have
no depth limit and no pruning, CART and C4.5. Every case builds the same tree:
CART 301,939 nodes, C4.5 218,325 nodes.

**Where:** the whole node (`--exclusive`) each time:
- hopper: Supermicro SYS-741GE-TNRT, 2× Xeon Gold 6444Y (32 cores), 4× H100
  PCIe, 1 TB;
- epyc1, for Multicore only (so that the paper's figure shows every CPU
  backend on epyc1, as for ECBDL'14): Dell PowerEdge R6725, 2× EPYC 9255 (48
  cores), 512 GB.

**Backends:**
- `--parallel` (`./tree_cpu`, all 32 CPUs on hopper, all 48 on epyc1);
- `--gpu-only` and `--hybrid` (GPU 2; NUMA node 1's CPUs first, 32 threads;
  `--handoff-rows 8192`, hopper's MNIST8M no-limit value in
  `bench/tools/handoff/handoff_rows.json`).

**When** (38f78b59, the data in `/dev/shm`, six rounds):
- **hopper:** job 1091, 2026-12-24 00:27–02:50, all three backends;
- **epyc1:** job 1093, 2026-12-24 02:13–03:09, Multicore.
- They replace jobs 21 (hopper) and 23 (epyc1) of 2026-12-15/16 (8e83e7b0),
  still in the folder and in the meter model but listed in `superseded.txt`.

| Backend | Node | CART: t | P | E | one GPU | C4.5: t | P | E | one GPU |
|---|---|---|---|---|---|---|---|---|---|
| Multicore | epyc1 | 13.7 s | 615 W | 8.44 kJ ± 1.6% | | 16.3 s | 613 W | 9.99 kJ ± 1.1% | |
| Multicore | hopper | 27.7 s | 908 W | 25.1 kJ ± 0.3% | 20.8 kJ | 32.3 s | 909 W | 29.3 kJ ± 0.2% | 24.4 kJ |
| GPU | hopper | 10.4 s | 675 W | 7.04 kJ ± 0.4% | **5.43 kJ** | 14.0 s | 674 W | 9.42 kJ ± 0.5% | 7.25 kJ |
| Hybrid | hopper | 6.85 s | 1,030 W | 7.06 kJ ± 0.1% | 6.00 kJ | 8.28 s | 1,000 W | 8.27 kJ ± 0.2% | **6.99 kJ** |

Columns:
- **t:** time per tree.
- **P:** mean power of the whole server while training.
- **E:** energy per tree (± standard deviation over the six rounds).
- **One GPU:** E without hopper's three unused GPUs (the paper's numbers).

Above idle, peaks, the split into CPU sockets, memory, GPU, unused GPUs and
the rest, and the model checks are in [summary.md](mnist8m-nodepth/summary.md);
every process is in [runs.csv](mnist8m-nodepth/runs.csv).

- **Hybrid's speedup offsets its higher power for C4.5, not for CART.** It is
  1.52× (CART) and 1.69× (C4.5) faster than GPU. With one GPU it draws 1.68×
  and 1.63× the power (876 against 520 W, 845 against 519 W). So a tree costs
  10.6% more (CART: 6.00 against 5.43 kJ) and 3.6% less (C4.5: 6.99 against
  7.25 kJ).
  - With all four GPUs, idle power weighs more: Hybrid needs as much energy as
    GPU for CART and 12% less for C4.5.
  - Above idle Hybrid costs more: 4.27 against 2.80 kJ (CART, +53%) and 4.91
    against 3.74 kJ (C4.5, +31%).
- **Where the power goes:**
  - GPU only keeps the CPU packages at 191 W (their idle: 116 W) and the
    H100 at 228 W.
  - Hybrid's 32 CPU threads build the small subtrees, so the CPU packages draw
    432–480 W (2.3–2.5× as much), with the H100 at 245–273 W.
- **Both GPU backends need less energy than Multicore on epyc1.** With one GPU
  (the paper's figure), GPU needs 36% (CART) and 27% (C4.5) less, and Hybrid
  29% and 30% less. With all four GPUs, GPU needs 17% and 6% less, Hybrid 16%
  and 17% less.
- **Multicore on epyc1 is twice as fast as on hopper** (13.7 against 27.7 s,
  16.3 against 32.3 s) at two thirds of the power. With one GPU on hopper it
  needs 2.5× (CART) and 2.4× (C4.5) less energy (3.0× and 2.9× with four).
  - Its six rounds vary more than hopper's (CART ± 1.6%, C4.5 ± 1.1%).
- **The times match the timing runs**
  ([hybrid-vs-gpu-only](../hybrid-vs-gpu-only/BENCHMARK.md), hopper, the same
  `--handoff-rows`, 30 runs a case): GPU +1.2% and −0.8%, Hybrid −3.4% and
  −0.7%. Multicore without a depth limit has no timing runs on either node.

Choices for this run:

- **Six rounds**, round-robin over the cases, each a process of 5–19 trees
  (30–114 trees a case).
- **A 2 s warm-up, as on ECBDL'14:** each GPU tree's child keeps its CPU
  threads busy for 2 s before its timer, as a single run's data load does.
- **The data in /dev/shm** (`SHM=1`): ./tree drops its input from the page
  cache, so without it each of the 42 processes would have read 25 GB from NFS
  again. Loading is outside the windows either way; this keeps the job short
  and the NFS out of it.
- **Long trees, so the meter itself checks the model.** The trees take
  6.9–32 s, several meter refreshes each (epyc1's meter: 2–3 a tree). The
  meter's own readings over the same windows give an energy within 2.2% of
  the model's for every case (the most: Multicore on epyc1, CART, −2.2%, and
  Hybrid CART, −2.0%).

More charts: [chart-energy.png](mnist8m-nodepth/chart-energy.png),
[chart-power.png](mnist8m-nodepth/chart-power.png),
[chart-cpu-gpu-epyc.png](mnist8m-nodepth/chart-cpu-gpu-epyc.png),
[chart-cpu-gpu-hopper.png](mnist8m-nodepth/chart-cpu-gpu-hopper.png),
[chart-traces.png](mnist8m-nodepth/chart-traces.png) (power over the first
process of each case), [chart-meter.png](mnist8m-nodepth/chart-meter.png) (the
meter against the model over the whole job).

## The meter model

![meter model, ECBDL'14 jobs](ecbdl_15m-depth10/chart-meter.png)

| Node | meter refresh | readings | delay D, window W | model (W) | rms of a reading | idle: model / meter |
|---|---|---|---|---|---|---|
| epyc1 (job 528) | 6.3 s | 893 | 1.5 s, 2 s | 34 + 1.37·CPU | 14 W | 134 / 119 W |
| epyc1 (job 560) | 6.3 s | 1,248 | 1.4 s, 2.5 s | 34 + 1.37·CPU | 8 W | 133 / 132 W |
| epyc1 (job 657) | 6.3 s | 2,755 | 1.5 s, 2 s | 34 + 1.37·CPU | 5 W | 133 / 137 W |
| epyc1 (job 22, superseded) | 6.3 s | 558 | 2.2 s, 1.5 s | 34 + 1.37·CPU | 17 W | 138 / 143 W |
| epyc1 (job 1090) | 6.3 s | 932 | 1.5 s, 2.5 s | 34 + 1.37·CPU | 14 W | 133 / 131 W |
| epyc1 (job 23, MNIST8M, superseded) | 6.3 s | 520 | 1.2 s, 3 s | 34 + 1.37·CPU | 19 W | 134 / 140 W |
| epyc1 (job 1093, MNIST8M) | 6.3 s | 537 | 1.4 s, 3 s | 34 + 1.37·CPU | 19 W | 133 / 118 W |
| hopper (job 559) | 1.0 s | 9,782 | 0.5 s, 1 s | 54 + 154 + 1.03·CPU + GPU | 14 W | 405 / 404 W |
| hopper (job 562) | 1.0 s | 9,540 | 0.5 s, 1 s | 54 + 154 + 1.03·CPU + GPU | 3 W | 404 / 404 W |
| hopper (job 616) | 1.0 s | 21,160 | 0.5 s, 1 s | 54 + 154 + 1.03·CPU + GPU | 3 W | 404 / 403 W |
| hopper (job 20, superseded) | 1.0 s | 5,682 | 0.4 s, 1 s | 54 + 155 + 1.03·CPU + GPU | 15 W | 404 / 404 W |
| hopper (job 1075) | 1.0 s | 11,617 | 0.5 s, 1 s | 54 + 154 + 1.03·CPU + GPU | 12 W | 403 / 401 W |
| hopper (job 21, MNIST8M, superseded) | 1.0 s | 7,858 | 0.4 s, 1.25 s | 54 + 155 + 1.03·CPU + GPU | 17 W | 405 / 405 W |
| hopper (job 1091, MNIST8M) | 1.0 s | 7,730 | 0.4 s, 1.25 s | 54 + 155 + 1.03·CPU + GPU | 16 W | 407 / 406 W |

a and b are pooled per server over every job of both measurements (one
`analyze.py` call on both folders), the superseded jobs (also 793 and 954, hopper)
included, whose readings still serve the fit; D and W are each job's own. The
paper quotes these two models.

The terms of the model:
- **CPU** = RAPL packages + DRAM (epyc1: packages only).
- **GPU** = the GPU the GPU backends use (NVML), counted as measured (× 1).
- **154–155 W = G_idle**, the mean NVML power of hopper's three unused GPUs
  over the job (measured, not fitted), so the constant (54 W) is the server
  without them.

Checks of the model (the largest difference over the cases of both
measurements; each `summary.md` lists them under "Largest difference over the
cases"):
- **Mean residual inside the training windows:** the readings whose averaging
  window lies inside a case's trees differ from the model by at most 1.0% of
  the power on average (Multicore and Serial-Opt on epyc1, C4.5, ECBDL'14:
  the model is slightly low). The paper quotes this as "within 1.0% on
  average".
- **The meter's own energy** over the same windows (readings held, shifted
  back by D + W/2) is within 2.2% of the model's on every tree of 7 s or
  longer (Multicore on epyc1, MNIST8M, CART, −2.2%; the paper's second
  number; hopper's trees that long: within 1.4%). On shorter trees the held
  readings straddle the gaps between trees: Hybrid on ECBDL'14 2.4–3.2% low,
  GPU 1.2–1.8%, Multicore on epyc1 0.8–1.6% (4 s trees, a 6.3 s meter).
- **Leaving a case out** moves its energy by ≤ 0.3%.
- **Halves:** the model fitted on either half of the readings gives the same
  energy per tree within 0.5%.
- **Idle power:** the model's matches the meter's within 2 W on every hopper
  job and within 6 W on epyc1, except jobs 528 and 1093 (+15 W; their meters
  idled lowest, see above).
- **What the model replaces:** the meter's own reading of a short window. On
  the November 8 hopper job it was 3–5% low on the 3 s GPU trees.

## Time check

Each case's time per tree is checked against the timing runs the paper's
training times come from; `analyze.py` (TIME_BENCHES) flags any gap above 3%,
and `summary.md` lists the source, the upload times and the energy per tree at
the timing runs' time, which the paper gives.

- **ECBDL'14 15M** (the sources of the paper's Table 1):
  - **epyc1: within 1.1%** on every backend: Serial-Simple −0.8% and −1.1%
    (`cluster-ecbdl/simple-epyc-ecbdl_15m`), Serial-Opt −0.7% and −0.6%
    (`cluster-final-2026-12/serial-epyc-ecbdl_15m`, epyc2, the same
    hardware), Multicore +0.2% and +0.1% (`cluster-ecbdl/cpu-epyc-ecbdl_15m`).
  - **hopper's GPU and Hybrid: 4–12% slower**
    (`cluster-final-2026-12/vs-hopper-ecbdl_15m`): GPU 2.21 and 2.59 s against
    2.05 and 2.32 s (+7.8%, +11.8%), Hybrid 2.21 and 2.53 s against 2.07 and
    2.43 s (+6.5%, +4.1%): the upload, [above](#ecbdl14-15m-depth--10-all-five-backends).
  - **Multicore on hopper** and the hopper Serial runs are not in the timing
    runs.
- **MNIST8M** (`hybrid-vs-gpu-only`, the paper's Fig. `depth`): GPU +1.2% and
  −0.8%, Hybrid −3.4% and −0.7%. Multicore without a depth limit has no timing
  runs on either node.

So outside ECBDL'14's GPU backends every timed case is within 3.4% of its
timing runs.

## Warm-up check

GPU and Hybrid trees need their CPU threads busy before the timer starts
(`--repeat-warmup`). Without it their CPU clocks are low (hopper schedutil)
and the trees set up slower.

Mean time of trees 3 onwards of one process per warm-up, CART, ECBDL'14 15M
(job 549: 20 trees each; job 171: 10; every tree in
[warmup.csv](ecbdl_15m-depth10/warmup.csv) and
[summary.md](ecbdl_15m-depth10/summary.md#warm-up-check)):

| Job | warm-up | GPU | Hybrid | time benchmark then (GPU / Hybrid) |
|---|---|---|---|---|
| 549 (2026-11-20, 81bf6e6c) | 0 s | 2.87 s | 3.02 s | 2.81 / 2.94 s |
| 549 | **2 s** | 2.82 s | 2.93 s | |
| 549 | 5 s | 2.54 s | 2.64 s | |
| 549 | 15 s | 2.57 s | 2.65 s | |
| 171 (2026-11-16, f53347a9) | 0 s | 2.77 s | 2.81 s | 2.47 / 2.42 s |
| 171 | 2 s | 2.70 s | 2.57 s | |
| 171 | 5 s | 2.48 s | 2.45 s | |
| 171 | 15 s | 2.46 s | 2.47 s | |

The measured runs use 2 s (bold), the warm-up of the timing runs' 2 s CPU
load before every run. On 81bf6e6c it gave the time benchmark's times
(+0.4% GPU, −0.4% Hybrid); with none the trees were 2–3% slower, and from 5 s
on 9–10% faster. The check was not repeated on later builds.

## Notes

- Hybrid on ECBDL'14 uses its swept `--handoff-rows`, 4096 (hopper's
  `depth10` value in `bench/tools/handoff/handoff_rows.json`), like the timing
  runs.
- Serial-Simple: ten processes per case (38–47 min each); Serial-Opt: ten
  (2.5–4.4 min).
- epyc1 has no DRAM sensor (AMD): its memory is in "rest of the server".
  hopper's three unused H100s (~51 W each, 154–155 W together: G_idle in the
  model) are their own component, "unused GPUs", not part of the rest.

## Why not ampere and dell

Until 2026-11-16 the benchmark also ran on ampere (A100 80 GB + 2× EPYC 7402)
and dell4 (2× Xeon Gold 6542Y). Both were dropped on 2026-11-19:

- **ampere's meter is too slow to keep.** Its PSU meter is the BMC over IPMI
  DCMI (`/run/power/psu_W`), which gives one point reading (a ~2.5 s average)
  only every ~59 s.
  - The model still worked (rms 23 W, leave-one-case-out ≤ 1.1%), but only
    with special handling: 240 s processes, 240 s staircase steps and 600 s
    idle periods (16 h jobs).
  - It also needed a separate "slow meter" path in `analyze.py`: readings
    spread over the refreshes, a 70 s delay grid, and the meter check from
    5–9 point readings per case.
  - We did not want that in the paper, and the code is gone.
- **One CPU server and one GPU server are enough.** The comparison the paper
  needs is the best CPU server against the best GPU server: epyc1 and hopper
  (the H100).
  - On 2026-11-16 (f53347a9), dell4 and the A100 were the slower of each kind
    and added no conclusion: dell4's Multicore took 7.18 kJ against epyc1's
    2.70 kJ, and the A100's GPU 2.94 kJ against the H100's 1.81 kJ.
  - dell1, where dell's Multicore time benchmark ran, is retired.

Their last results are in [ampere-dell-2026-11-16](ampere-dell-2026-11-16/BENCHMARK.md).

## Method

### The problem: the whole-server meters are slow

The number that compares a CPU server with a GPU server is the energy of the
whole server, measured at the power supply (PSU). Each node has such a
meter, but neither is fast enough for a tree that takes 2.2–2.6 s (H100)
or 4 s (Multicore on epyc1):

| Node | PSU meter | refresh | what a reading is |
|---|---|---|---|
| hopper | ACPI power meter (Intel Node Manager) | 1 s | an average over ~1.25 s |
| epyc1 | ACPI power meter (iDRAC) | 4–10 s (median 6.3 s) | an average over ~2.5 s |

(The averaging windows are fitted, see below.) The fast sensors, RAPL
(CPU packages and, on hopper, DRAM) and NVML (each GPU's energy
counter), cover only parts of the server. They miss the fans, disks, network,
board, the other GPUs and the PSU's own losses (on hopper about 30% of the
energy of a GPU tree).

### The solution: model the meter from the fast sensors

`pwrlog.py` reads every sensor every 0.1 s for the whole job. For each server,
`analyze.py` fits one pooled linear model across all jobs of that node:

    reading(t) = mean over [t − D − W, t − D] of  a + G_idle + b·CPU + GPU

The terms:
- **CPU** = RAPL packages + DRAM (W).
- **GPU** = the NVML power of the GPU in use (W, as measured).
- **G_idle** = the mean NVML power of the node's other GPUs over the whole job
  (hopper's three idle H100s, ~154 W; none on epyc1). It is measured, not
  fitted, so a is the server without them.
- **D** is the meter's delay and **W** its averaging window.

How it is fitted:
- a and b come from least squares over **every reading across all jobs of the server**: idle, a
  staircase of CPU load, every run, the gaps.
- D and W come from a per-job grid search (D from 0 to 12 s in 0.1 s steps; W from 0.1
  to 10 s).

The PSU energy of a tree is then the integral of a + G_idle + b·CPU + GPU over
its training window, at 0.1 s resolution, whatever the meter's refresh. Why
this form, and the other models tried: [The simpler model](#the-simpler-model-2026-11-19).

The energy is split into components: "unused GPUs" is the NVML energy of the
node's other GPUs (all four for a CPU backend); "rest of the server" is PSU −
CPU packages − DRAM − every GPU.

The model is needed even on epyc1: its meter (~6 s) is slower than its
Multicore trees (~4 s), and the meter's own readings over short windows
include the gaps between trees (earlier meter-only runs were 3–5% low on short
GPU trees).

**Without the unused GPUs.** hopper holds four GPUs; a GPU backend uses one
(GPU 2), and the other three idle at ~51 W each. So ~155 W of every tree's
power on hopper (~20% of a GPU tree's energy) is cards no backend uses.
- `summary.md` ("E without the unused GPUs"), `summary.csv`
  (`energy_wo_unused_gpus_J`, `power_wo_unused_gpus_W`,
  `idle_wo_unused_gpus_W`) and `chart-energy.png` (dashed) give the energy
  minus the NVML energy of every GPU but GPU 2: hopper with GPU 2 alone. A CPU
  backend keeps GPU 2, idle. Until 2026-12-19 `summary.md` removed all four
  GPUs for a CPU backend, and the paper's figure kept a quarter of the four
  cards' energy, within 0.5% of GPU 2's own.
- The paper reports hopper this way (Fig. `energy` and Section 5.6). The model
  counts a GPU watt once at the PSU, so this removes only the cards' own
  power, not their share of the PSU's losses or fans: a counterfactual for
  comparing a GPU server with a CPU server. The whole-server numbers stay in
  `summary.md` beside it.

The job gives the fit the range of loads it needs:
- idle;
- a staircase of 1, 2, 4, …, all CPUs busy (60 s per step);
- every backend it runs (all five on hopper for ECBDL'14, three on epyc1);
- on hopper, GPU and Hybrid runs with their CPU warm-ups.

**Checks** (`summary.md`, `chart-meter.png`):

1. The coefficients fitted on the first and on the second half of the job
   alone, and the energy each half's model gives.
2. The mean residual (reading − model) of the readings whose averaging
   window lies inside a case's training windows: a bias of the model during
   that backend's trees would show here.
3. The meter's own energy over the same windows (readings held, shifted back
   by D + W/2).
   - It needs windows much longer than the meter's refresh: it agrees with
     the model within 2.2% on every tree of 7 s or longer.
   - On 2–3 s GPU trees it is 3–5% low (re-analysis of the 2026-11-08 hopper
     job), which is the error the model removes.
4. **Leave the case out:** the model fitted without any reading of the case's
   own processes (its warm-ups and checks too), so it predicts a load it has
   never seen; and the held-out readings' mean residual. The energy per tree
   moves by ≤ 0.3%, so no case's number depends on its own readings.

### The simpler model (2026-11-19)

Until 2026-11-19 the model was a + b·CPU + c·GPU + d·busy (busy = the number
of busy CPUs, `/proc/stat`), with hopper's three unused GPUs inside a:
- epyc1: 39 + 1.36·CPU − 0.10·busy;
- hopper: 209 + 1.03·CPU + 0.99·GPU − 0.12·busy.

The busy term had been added for the 2026-11-07 epyc job, where the model
without it was 1.5–2.3% low on single-thread runs; on the 2026-11-16 jobs it
no longer mattered. Each candidate was fitted (with its own D and W) on the
three jobs (epyc1 169, hopper 174, MNIST8M hopper 415); the ranges are over
all 22 cases:

| model | rms epyc1 / hopper / MNIST8M | E vs the old model | meter vs model | mean residual inside | leave the case out |
|---|---|---|---|---|---|
| old: a + b·CPU + c·GPU + d·busy | 13.2 / 12.3 / 18.7 W | – | ≤ 1.6% | ≤ 0.9% | ≤ 0.7% |
| no busy: a + b·CPU + c·GPU | 13.2 / 12.3 / 18.9 W | −0.35 … +0.09% | ≤ 1.4% | ≤ 1.0% | ≤ 0.5% |
| **no busy, c = 1: a + G_idle + b·CPU + GPU** | 13.2 / 12.3 / 18.9 W | −0.32 … +0.18% | ≤ 1.3% | ≤ 0.9% | ≤ 0.5% |
| no busy, c = 1, every GPU's NVML power as measured | 13.2 / 12.3 / 18.8 W | −0.36 … +0.26% | ≤ 1.3% | ≤ 0.9% | ≤ 0.5% |
| no busy, one c for all four GPUs | 13.2 / 12.3 / 18.8 W | −0.35 … +0.09% | ≤ 1.4% | ≤ 1.0% | ≤ 0.5% |
| b = c = 1: a + CPU + every GPU | 36.0 / 12.4 / 19.5 W | −13.4 … +1.3% | ≤ 14% | ≤ 13% | ≤ 1.2% |

The chosen model (bold):
- **It drops the busy term.**
- **It counts the GPU in use at its NVML power.** When fitted, c was 0.99 on
  both hopper jobs.
- **It makes the unused GPUs an explicit measured constant**, G_idle: their
  mean NVML power over the job (154.3 W in job 174, 154.7 W in job 415; 154.1 W
  in the idle windows alone, so nearly constant). As a constant it only splits
  a, so its fit is the same as a + b·CPU + GPU.

How it compares with the old model:
- its rms is within 0.2 W of the old model's;
- every other check is as good or better;
- no energy per tree moved by more than 0.32%.

b cannot be fixed to 1:
- epyc1 has no DRAM sensor, so b (1.34) carries its memory and more; without it
  the model is 13% off;
- on hopper alone b = 1 fits (rms 12.4 W) but moves the MNIST8M energies by up
  to 1.1%.

(The comparison was a one-off script, not kept.)

### The runs

Each measured process is `./tree --repeat K`.
- It loads the data once, then trains K trees, each in its own forked child,
  so every tree is a fresh process's only tree. It prints each tree's
  training window as Unix times.
- K = ceil(TARGET / t) + 1, with t from a warm-up run: about 120 s of training
  per process.
- There are 3 processes per case, round-robin, with 20 s of idle before each
  (MNIST8M: 6). The exceptions (`REPS_BY`): Serial-Opt runs 10 processes of
  one tree (2.5–4.4 min); Serial-Simple runs 10 (38–47 min).
- The mean energy per tree is reported.

**Warm-up of the GPU backends.** A GPU or Hybrid tree whose CPU threads were
idle before it sets up slower (the CPU clocks are low: hopper schedutil):
trees 3–12 of a process took 2.8 s instead of 2.5 s.
- A timing run's tree follows a 2 s CPU load and the data load. So with
  `--repeat-warmup S`, each child spins its threads for S s before its timer.
- The measured runs use 2 s ([Warm-up check](#warm-up-check)). 5 s or more
  made the trees ~10% faster than a single run.
- The warm-up is outside the training window, so it is never counted. It does
  not inflate the window either: in the warm-up checks (2026-11-16) the CPU
  packages + GPU used 1–4% *less* energy per tree after 15 s of warm-up than
  after none (hopper GPU: 1,165 against 1,217 J), because the tree is faster.
- What it must match is the timing runs (the time check).

**Placement**, as in the timing runs (`bench/tools/cluster/job.sh`,
`bench/tools/run.py`):
- Serial-Simple and Serial-Opt on CPU 0;
- Multicore on every CPU;
- GPU and Hybrid on hopper's GPU 2 (NUMA node 1), with every CPU of that node
  first and first-touch memory.

**Time check:** every case's time per tree against the timing runs the paper's
training times come from (`analyze.py` TIME_BENCHES: for ECBDL'14 15M Table 1's
sources in `cluster-ecbdl` and `cluster-final-2026-12`, for MNIST8M without a
depth limit `hybrid-vs-gpu-only`). If the paper's timing source of a case
changes, change TIME_BENCHES and rerun `analyze.py`.

### Run it

Run from the repository root (`~/dt`), on the login node, with ./tree and
./tree_cpu built by `bench/tools/cluster/build.sh`. One folder per measurement
(`submit.sh -o`, default `bench/cluster-power/ecbdl_15m-depth10`); a job
writes `<folder>/<node>[-SUFFIX]/`.

**ECBDL'14 15M**, a fresh run of everything: about 15 h on epyc1 and 18 h on
hopper with 10 Serial-Opt and 10 Serial-Simple trees a case (`submit.sh -t`
for a longer time limit), plus 35 min for the warm-up check:

    bench/tools/power/submit.sh -c hopper           # the warm-up check (0, 2, 5, 15 s)
    bench/tools/power/submit.sh epyc1 hopper        # one job per node

Some backends again on a new build, into a new job folder of the node; the
old processes are then listed in the old job folder's `superseded.txt`
(implementation names, e.g. `parallel gpuonly cuda`), which `analyze.py` leaves
out. The jobs of 2026-12-23/24 had these settings (their machine.txt; 2 h on
epyc1, 4.6 h on hopper; `bench/tools/cluster/rerun.py` queues them):

    TREE_GIT_DESCRIBE=38f78b59 bench/tools/power/submit.sh -s 2026-12-22 epyc1 "IMPLS=serial parallel"
    TREE_GIT_DESCRIBE=38f78b59 bench/tools/power/submit.sh -s 2026-12-22 hopper \
      "IMPLS=serial parallel gpuonly cuda" HANDOFF=4096

**MNIST8M**, about 2.4 h on hopper and 1 h on epyc1 (the settings of
2026-12-24):

    TREE_GIT_DESCRIBE=38f78b59 bench/tools/power/submit.sh -s 2026-12-22 \
      -o bench/cluster-power/mnist8m-nodepth hopper DATA=$HOME/datasets/mnist8m/train.f32 \
      SHM=1 DEPTH=-1 HANDOFF=8192 "IMPLS=parallel gpuonly cuda" "ALGOS=cart c45" REPS=6
    TREE_GIT_DESCRIBE=38f78b59 bench/tools/power/submit.sh -s 2026-12-22 \
      -o bench/cluster-power/mnist8m-nodepth epyc1 DATA=$HOME/datasets/mnist8m/train.f32 \
      SHM=1 DEPTH=-1 IMPLS=parallel "ALGOS=cart c45" REPS=6

Analyze both folders together so each server gets one pooled meter model
(about a minute on the login node):

    bench/tools/.venv/bin/python bench/tools/power/analyze.py bench/cluster-power/ecbdl_15m-depth10 bench/cluster-power/mnist8m-nodepth

It prints a warning for every time-check gap above 3% (today: hopper's GPU
and Hybrid on ECBDL'14, [above](#time-check), and the first tree of some
processes). `bench/tools/cluster/charts.sh` redraws both folders' charts and
the paper's figure (with its copy here; it needs LaTeX with cm-super,
`bench/tools/cluster/README.md`).

## Files

- `ecbdl_15m-depth10/`, `mnist8m-nodepth/`: one measurement each.
  - **The jobs:** `epyc1-2026-12-22/` (1090), `hopper-2026-12-22/` (1075);
    `epyc1/` (528), `epyc1-2/` (560), `hopper/` (559), `hopper-2/` (562), each
    with `superseded.txt`, `epyc1-3/` (657), `hopper-3/` (616); `epyc1-opt/`
    (22), `hopper-opt/` (20), `hopper-4/` (793) and `hopper-5/` (954),
    superseded whole; `check-hopper/` (549); MNIST8M `epyc1-2026-12-22/`
    (1093), `hopper-2026-12-22/` (1091), `epyc1/` (23) and `hopper/` (21),
    superseded whole. Each holds machine.txt,
    markers.txt, samples.csv.gz and out/ (./tree's output of every process).
  - **analyze.py's output:** `summary.md`, `summary.csv`, `runs.csv`,
    `meter.csv`, `warmup.csv` and the charts:
    - `chart-energy.png`, `chart-power.png`;
    - `chart-cpu-gpu-<node>.png`;
    - `chart-traces.png`;
    - `chart-meter.png`.
- `paper-fig-energy.{pdf,png}`: the paper's energy figure (both measurements).
- `ampere-dell-2026-11-16/`: the last run on four servers (history).
- `probe-2026-11-04/`: the first probes of each node's power sensors (history).

### Earlier runs

- **December results before 38f78b59** (Multicore, GPU, Hybrid on 8e83e7b0,
  jobs 20–23, 2026-12-15/16; their folders are kept, the analysis is in git at
  11028a41). At the timing runs' time, one GPU, C4.5: ECBDL'14 Serial-Opt
  39.8 kJ, Multicore 2.54 kJ, GPU 1.42 kJ (44% less), Hybrid 1.46 kJ; MNIST8M
  Multicore 10.2 kJ, GPU 7.35 kJ, Hybrid 7.21 kJ. The new CPU code gained more
  on C4.5 than the GPU's, so the GPU's lead in energy fell from 44% to 38%.
- **November results of the replaced backends** (ECBDL'14 15M: Multicore on
  81bf6e6c, jobs 528 and 559; GPU on 7f98876f, job 793; Hybrid on cfd18321,
  job 954; MNIST8M jobs 792 and 226; all in git before 785f2f42). Per tree,
  whole server:
  - ECBDL'14 CART / C4.5: Multicore on epyc1 4.56 / 4.79 s, 2.72 / 2.86 kJ;
    GPU 2.80 / 2.84 s, 1.98 / 2.03 kJ; Hybrid 2.92 / 2.93 s, 2.09 / 2.10 kJ.
  - MNIST8M CART / C4.5: Multicore on epyc1 14.6 / 17.4 s, 8.99 / 10.7 kJ;
    GPU 12.0 / 15.1 s, 8.15 / 9.98 kJ; Hybrid 7.89 / 9.56 s, 7.83 / 8.93 kJ.
  - The December code is faster (the December CPU and GPU changes,
    [bench/README.md](../README.md)).
- Jobs 84–86 (2026-11-05) and 217, 218, 223, 300 (2026-11-07/08) measured the
  code of that week with the meters' own readings over the tree windows (long
  windows of many trees, readings shifted by a step-measured delay). They are
  in the git history.
- Also in the git history:
  - the 2026-11-16 run of this benchmark on f53347a9 (jobs 169 epyc1, 174
    hopper);
  - job 519 (hopper, 81bf6e6c with a 15 s warm-up; its GPU trees were 11–12%
    faster than with 2 s);
  - MNIST8M jobs 415 (15 s warm-up) and 561 (81bf6e6c, at 2c9ff876).
- The 2026-11-16 run on four servers (with ampere and dell4) is in
  [ampere-dell-2026-11-16](ampere-dell-2026-11-16/BENCHMARK.md).
