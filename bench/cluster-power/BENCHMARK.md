# Energy per tree: ./tree's backends on epyc1 and hopper

How much energy one tree costs on each of ./tree's backends, measured for the
whole server at the power supply (PSU). There are two measurements, with one
folder each, both with the same method:

- **Multicore, GPU and Hybrid** ran on 8e83e7b0 (2026-12-15/16). Its `src/` is
  the same as 76aaaabc's, the build of the papers' timing runs.
- **Serial-Simple and Serial-Opt** (ECBDL'14 only) ran on 81bf6e6c
  (2026-11-20/22). Their times are within 1.4% of the papers' timing runs
  ([Time check](#time-check)), so they were not run again.

The GPU set-up is timed in both, as in the timing runs.

| Measurement | Folder | What | Servers | Jobs |
|---|---|---|---|---|
| [ECBDL'14 15M, depth ≤ 10](#ecbdl14-15m-depth--10-all-five-backends) | [`ecbdl_15m-depth10/`](ecbdl_15m-depth10/summary.md) | all five backends, CART and C4.5 | epyc1, hopper | 22 + 528 + 560 + 657 (epyc1), 20 + 559 + 562 + 616 (hopper), 549 (warm-up check) |
| [MNIST8M, no depth limit](#mnist8m-no-depth-limit-where---hybrid-gains) | [`mnist8m-nodepth/`](mnist8m-nodepth/summary.md) | Multicore (epyc1 and hopper), GPU and Hybrid, CART and C4.5 | epyc1, hopper | 23 (epyc1), 21 (hopper) |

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

The power runs' mean times differ from the papers' timing runs by up to 8%
([Time check](#time-check)). So that a case has one training time everywhere,
the paper gives the timing runs' time and the energy **at that time** (since
2026-12-22): `analyze.py` fits a straight line to the energy of every measured
tree against its time and reads it at the timing runs' mean time
(`summary.csv`, `at_timing_*`; `summary.md`, Time check, last column). Power is
that energy over that time. All with one GPU on hopper:

| Case | CART: t | E | measured | C4.5: t | E | measured |
|---|---|---|---|---|---|---|
| ECBDL'14 15M, Serial-Simple, epyc1 | 2,316 s | 610 kJ | 606 kJ | 2,628 s | 692 kJ | 685 kJ |
| ECBDL'14 15M, Serial-Opt, epyc1 | 147 s | 39.5 kJ | 39.3 kJ | 148 s | 39.8 kJ | 40.2 kJ |
| ECBDL'14 15M, Multicore, epyc1 | 4.03 s | 2.40 kJ | 2.41 kJ | 4.25 s | 2.54 kJ | 2.56 kJ |
| ECBDL'14 15M, GPU, hopper | 2.38 s | 1.41 kJ | 1.47 kJ | 2.40 s | **1.42 kJ** | 1.48 kJ |
| ECBDL'14 15M, Hybrid, hopper | 2.40 s | 1.46 kJ | 1.50 kJ | 2.46 s | 1.46 kJ | 1.50 kJ |
| MNIST8M, GPU, hopper | 11.8 s | 6.11 kJ | 6.16 kJ | 14.9 s | 7.35 kJ | 7.47 kJ |
| MNIST8M, Hybrid, hopper | 7.39 s | 6.43 kJ | 6.45 kJ | 8.77 s | **7.21 kJ** | 7.23 kJ |

- **Not adjusted:** Multicore on MNIST8M has no timing runs; the paper gives
  its measured time and energy.
- **Why a line and not constant power:** the extra time does not cost the mean
  power. On ECBDL'14 it is mostly a slower upload, at about 285–350 W against a
  mean of 570–590 W. On MNIST8M, GPU's slower trees even use *less* energy:
  hopper's CPUs draw about 166 W in them (14.9–15.0 s, C4.5) against about
  208 W in the fast ones (14.2 s), at low and high clocks.
- **How far the line reaches:** every GPU and Multicore time lies within the
  measured trees' range. The fast ECBDL'14 trees are few (27 of 537). Three
  one-thread times lie just outside it (by at most 0.9%).
- **With these numbers (C4.5):** GPU needs 44% less energy than Multicore on
  epyc1 on ECBDL'14 (CART 41%). On MNIST8M Hybrid is 1.70× faster than GPU at
  1.67× the power, so a tree costs 1.9% less (CART: 1.60× faster, 5.3% more).

The rest of this page gives the power runs as measured.

## ECBDL'14 15M, depth ≤ 10: all five backends

ECBDL'14 15M is the first 15M rows of ECBDL'14's training set, with 631
attributes. The trees are built to depth ≤ 10 without pruning, CART and C4.5.

**Jobs:**
- **Multicore, GPU and Hybrid (8e83e7b0):**
  - hopper: job 20 (2026-12-16 11:54–13:40, `hopper-opt/`), `--hybrid` at its
    swept `--handoff-rows`, 4096;
  - epyc1: job 22 (2026-12-15 20:40–21:42, `epyc1-opt/`).
  - They replace the November processes of these backends, listed in
    `superseded.txt` (`hopper/`: job 559; `hopper-4/`: job 793; `hopper-5/`:
    job 954; `epyc1/`: job 528), which `analyze.py` leaves out.
- **Serial-Simple and Serial-Opt (81bf6e6c):** 10 processes of one tree a case
  over three jobs per server:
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
| Serial-Simple | epyc1 | 2,298 s | 606 kJ ± 0.4% | 297 kJ | | 2,599 s | 685 kJ ± 0.2% | 336 kJ | |
| Serial-Simple | hopper | 2,550 s | 1.38 MJ ± 0.1% | 350 kJ | 988 kJ | 2,785 s | 1.51 MJ ± 0.1% | 382 kJ | 1.08 MJ |
| Serial-Opt | epyc1 | 147 s | 39.3 kJ ± 0.7% | 19.6 kJ | | 150 s | 40.2 kJ ± 0.8% | 20.0 kJ | |
| Serial-Opt | hopper | 251 s | 136 kJ ± 0.7% | 34.3 kJ | 97.2 kJ | 259 s | 140 kJ ± 0.9% | 35.4 kJ | 100 kJ |
| Multicore | epyc1 | 4.04 s | 2.41 kJ ± 0.7% | 1.85 kJ | | 4.28 s | 2.56 kJ ± 0.2% | 1.96 kJ | |
| Multicore | hopper | 8.53 s | 7.71 kJ ± 0.3% | 4.27 kJ | 6.40 kJ | 9.11 s | 8.23 kJ ± 0.4% | 4.56 kJ | 6.82 kJ |
| GPU | hopper (H100) | 2.56 s | 1.86 kJ ± 0.3% | 830 J | **1.47 kJ** | 2.60 s | 1.88 kJ ± 0.2% | 831 J | **1.48 kJ** |
| Hybrid | hopper (H100) | 2.54 s | 1.89 kJ ± 0.4% | 867 J | 1.50 kJ | 2.58 s | 1.90 kJ ± 0.3% | 859 J | 1.50 kJ |

Runs × trees:
- **Serial-Simple and Serial-Opt:** 10 × 1, each tree its own process, as in
  the timing runs' 10 runs.
- **The others:** 3 processes of 14–46 trees (about 120 s of training each).

![energy per tree](ecbdl_15m-depth10/chart-energy.png)

What it shows:

- **The H100 server uses the least energy per tree.** With one GPU, GPU takes
  1.47 and 1.48 kJ: 39% (CART) and 42% (C4.5) less than Multicore on epyc1
  (2.41 and 2.56 kJ). With all four GPUs (1.86 and 1.88 kJ) it is 23% and 26%
  less. Above idle, 0.83 kJ against 1.85 and 1.96 kJ.
- **Hybrid costs 1–2% more energy than GPU** (one GPU: 1.50 against 1.47 and
  1.48 kJ) at the same speed (2.54 against 2.56 s, 2.58 against 2.60 s). At
  depth ≤ 10 it hands almost nothing to the CPU threads, but its CPU packages
  draw 217–222 W against GPU's 207–210 W.
- **Serial-Opt uses 15–17× less energy than Serial-Simple**, and Multicore
  another 16× less than Serial-Opt. Serial-Simple on epyc1 uses 413× (CART)
  and 464× (C4.5) the energy of GPU with one GPU.
- **Idle power weighs on hopper's one-thread runs.** hopper idles at
  403–404 W (250 W without the unused GPUs), epyc1 at 134–140 W, so a Serial
  run costs 1.6–2.5× as much on hopper as on epyc1 with one GPU (2.3–3.5×
  with four).
- **The GPU and Hybrid trees take 4–8% longer than in the papers' timing runs**
  (Table 1, [Time check](#time-check)), on the same code:
  - Their GPU set-up, mostly the host-to-device upload, is 0.1–0.2 s longer:
    the last tree of each process uploaded in 0.89–0.93 s, the timing runs in
    0.78–0.87 s on average. The build itself takes as long (within 0.03 s).
  - hopper's upload is bimodal (about 0.7 or 0.9 s, cause unknown; see
    [cluster-final-2026-12](../cluster-final-2026-12/BENCHMARK.md)): 27 of
    the 537 measured GPU and Hybrid trees took under 2.45 s (the fast mode),
    against 10–21 of the 30 runs a case in the papers' timing runs. The
    timing runs of the same day (2026-12-16, `cluster-ecbdl`) took 2.58 and
    2.62 s with GPU, within 0.7% of the power runs (Hybrid 2.43 and 2.46 s).
  - At the timing runs' time a tree costs 2.6–3.9% less with one GPU
    (3.2–4.8% with four): [the paper's numbers](#the-papers-numbers-at-the-timing-runs-times).
  - Not rerun: a rerun cannot choose the upload's mode, and the measured
    trees are a valid sample of the slower one.
- **epyc1's meter idles differently in every job:** 119 W in job 528, 132 W
  in 560, 137 W in 657, 143 W in 22 and 140 W in 23 (the pooled model: 134–140
  W), and each job had the node to itself (`--exclusive`).
  - The pooled model gives Serial-Simple the same energy in all three jobs
    (605–606 kJ CART, 685–686 kJ C4.5), while the meter's own readings over
    the same trees differ by up to 2.8% between jobs (job 528 lowest).
  - The cause is outside the runs (no root access to the BMC or fans); a
    one-thread tree's energy on epyc1 is therefore known to ±2%. No
    conclusion depends on it.
- **Multicore on hopper** (not in the timing runs): its first tree of each
  process is 3% slower than the rest (CART).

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
fast as GPU only. On MNIST8M without a depth limit it is 1.6× faster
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

**When** (8e83e7b0, the data in `/dev/shm`, six rounds):
- **hopper:** job 21, 2026-12-16 13:40–16:04, all three backends;
- **epyc1:** job 23, 2026-12-15 21:45–22:42, Multicore.
- They replace jobs 792 (hopper, 7f98876f) and 226 (epyc1, 81bf6e6c),
  in git before 785f2f42.

| Backend | Node | CART: t | P | E | one GPU | C4.5: t | P | E | one GPU |
|---|---|---|---|---|---|---|---|---|---|
| Multicore | epyc1 | 13.8 s | 613 W | 8.48 kJ ± 1.3% | | 16.7 s | 611 W | 10.2 kJ ± 0.7% | |
| Multicore | hopper | 27.8 s | 908 W | 25.2 kJ ± 0.3% | 20.9 kJ | 33.1 s | 907 W | 30.0 kJ ± 0.3% | 24.9 kJ |
| GPU | hopper | 11.7 s | 682 W | 7.97 kJ ± 0.5% | **6.16 kJ** | 14.6 s | 668 W | 9.74 kJ ± 0.6% | 7.47 kJ |
| Hybrid | hopper | 7.43 s | 1,023 W | 7.60 kJ ± 0.4% | 6.45 kJ | 8.86 s | 971 W | 8.60 kJ ± 0.2% | **7.23 kJ** |

Columns:
- **t:** time per tree.
- **P:** mean power of the whole server while training.
- **E:** energy per tree (± standard deviation over the six rounds).
- **One GPU:** E without hopper's three unused GPUs (the paper's numbers).

Above idle, peaks, the split into CPU sockets, memory, GPU, unused GPUs and
the rest, and the model checks are in [summary.md](mnist8m-nodepth/summary.md);
every process is in [runs.csv](mnist8m-nodepth/runs.csv).

- **Hybrid's speedup roughly offsets its higher power.** It is 1.57× (CART)
  and 1.65× (C4.5) faster than GPU. With one GPU it draws 1.65× and 1.59× the
  power (868 against 527 W, 816 against 513 W). So a tree costs 4.8% more
  (CART: 6.45 against 6.16 kJ) and 3.3% less (C4.5: 7.23 against 7.47 kJ).
  - With all four GPUs, idle power weighs more and Hybrid needs 4.6% (CART)
    and 11.7% (C4.5) less energy than GPU.
  - Above idle Hybrid costs more: 4.59 against 3.24 kJ (CART, +42%) and 5.01
    against 3.83 kJ (C4.5, +31%).
- **Where the power goes:**
  - GPU only keeps the CPU packages at 186–192 W (their idle: 116 W) and the
    H100 at 228–235 W.
  - Hybrid's 32 CPU threads build the small subtrees, so the CPU packages draw
    412–460 W (2.2–2.4× as much), with the H100 at 262–267 W.
- **Both GPU backends need less energy than Multicore on epyc1.** With one GPU
  (the paper's figure), GPU needs 27% less for both algorithms, and Hybrid 24%
  (CART) and 29% (C4.5) less. With all four GPUs, GPU needs 6% and 4% less,
  Hybrid 10% and 16% less.
- **Multicore on epyc1 is twice as fast as on hopper** (13.8 against 27.8 s,
  16.7 against 33.1 s) at two thirds of the power. With one GPU on hopper it
  needs 2.5× (CART) and 2.4× (C4.5) less energy (3.0× with four).
  - Its six rounds vary more than hopper's (CART ± 1.3%, C4.5 ± 0.7%).
- **The times match the timing runs**
  ([hybrid-vs-gpu-only](../hybrid-vs-gpu-only/BENCHMARK.md), hopper, the same
  `--handoff-rows`, 30 runs a case): GPU −1.2% and −2.1%, Hybrid +0.6% and
  +1.0%. Multicore without a depth limit has no timing runs on either node.

Choices for this run:

- **Six rounds**, round-robin over the cases, each a process of 5–18 trees
  (30–108 trees a case).
- **A 2 s warm-up, as on ECBDL'14:** each GPU tree's child keeps its CPU
  threads busy for 2 s before its timer, as a single run's data load does.
- **The data in /dev/shm** (`SHM=1`): ./tree drops its input from the page
  cache, so without it each of the 42 processes would have read 25 GB from NFS
  again. Loading is outside the windows either way; this keeps the job short
  and the NFS out of it.
- **Long trees, so the meter itself checks the model.** The trees take
  7.4–33 s, several meter refreshes each (epyc1's meter: 2–3 a tree). The
  meter's own readings over the same windows give an energy within 1.3% of
  the model's for every case (the most: Hybrid CART, −1.3%).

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
| epyc1 (job 528) | 6.3 s | 893 | 1.5 s, 2 s | 36 + 1.36·CPU | 14 W | 135 / 119 W |
| epyc1 (job 560) | 6.3 s | 1,248 | 1.4 s, 2.5 s | 36 + 1.36·CPU | 8 W | 134 / 132 W |
| epyc1 (job 657) | 6.3 s | 2,755 | 1.5 s, 2 s | 36 + 1.36·CPU | 5 W | 134 / 137 W |
| epyc1 (job 22) | 6.3 s | 558 | 2.2 s, 1.5 s | 36 + 1.36·CPU | 17 W | 140 / 143 W |
| epyc1 (job 23, MNIST8M) | 6.3 s | 520 | 1.2 s, 3 s | 36 + 1.36·CPU | 19 W | 135 / 140 W |
| hopper (job 559) | 1.0 s | 9,782 | 0.5 s, 1 s | 54 + 154 + 1.03·CPU + GPU | 14 W | 405 / 404 W |
| hopper (job 562) | 1.0 s | 9,540 | 0.5 s, 1 s | 54 + 154 + 1.03·CPU + GPU | 3 W | 404 / 404 W |
| hopper (job 616) | 1.0 s | 21,160 | 0.5 s, 1 s | 54 + 154 + 1.03·CPU + GPU | 2 W | 404 / 403 W |
| hopper (job 20) | 1.0 s | 5,682 | 0.4 s, 1 s | 54 + 155 + 1.03·CPU + GPU | 15 W | 403 / 404 W |
| hopper (job 21, MNIST8M) | 1.0 s | 7,858 | 0.4 s, 1.25 s | 54 + 155 + 1.03·CPU + GPU | 17 W | 405 / 405 W |

a and b are pooled per server over every job of both measurements (one
`analyze.py` call on both folders), the superseded jobs 793 and 954 (hopper)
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
  window lies inside a case's trees differ from the model by at most 1.1% of
  the power on average (GPU and Hybrid CART on ECBDL'14, +1.1%: the model is
  slightly low on 2.5 s H100 trees). The paper quotes this as "at most 1.1%
  on average".
- **The meter's own energy** over the same windows (readings held, shifted
  back by D + W/2) is within 1.3% of the model's on every tree of 7 s or
  longer (Multicore on hopper and Hybrid on MNIST8M, CART, −1.3%; the paper's
  second number). On shorter trees the held readings straddle the gaps
  between trees: Hybrid on ECBDL'14 2.2% low, GPU 0.7%, Multicore on epyc1
  1.0–1.5% (4 s trees, a 6.3 s meter).
- **Leaving a case out** moves its energy by ≤ 0.3%.
- **Halves:** the model fitted on either half of the readings gives the same
  energy per tree within 0.9%.
- **Idle power:** the model's matches the meter's within 1 W on every hopper
  job and within 5 W on epyc1, except job 528 (+16 W; that job's meter idled
  lowest, see above).
- **What the model replaces:** the meter's own reading of a short window. On
  the November 8 hopper job it was 3–5% low on the 3 s GPU trees.

## Time check

Each case's time per tree is checked against the timing runs the paper's
training times come from; `analyze.py` (TIME_BENCHES) flags any gap above 3%,
and `summary.md` lists the source, the upload times and the energy per tree at
the timing runs' time, which the paper gives.

- **ECBDL'14 15M** (the sources of the paper's Table 1):
  - **epyc1: within 1.4%** on every backend: Serial-Simple −0.8% and −1.1%
    (`cluster-ecbdl/simple-epyc-ecbdl_15m`), Serial-Opt −0.6% and +1.4%
    (`cluster-final-2026-12/serial-epyc-ecbdl_15m`, epyc2, the same
    hardware), Multicore +0.4% and +0.5% (`cluster-ecbdl/cpu-epyc-ecbdl_15m`).
  - **hopper's GPU and Hybrid: 4–8% slower**
    (`cluster-final-2026-12/vs-hopper-ecbdl_15m`): GPU 2.56 and 2.60 s against
    2.41 and 2.40 s (+6.2%, +8.5%), Hybrid 2.54 and 2.58 s against 2.42 and
    2.48 s (+5.0%, +4.2%): the upload, [above](#ecbdl14-15m-depth--10-all-five-backends).
  - **Multicore on hopper** and the hopper Serial runs are not in the timing
    runs.
- **MNIST8M** (`hybrid-vs-gpu-only`, the paper's Fig. `depth`): GPU −1.2% and
  −2.1%, Hybrid +0.6% and +1.0%. Multicore without a depth limit has no timing
  runs on either node.

So outside ECBDL'14's GPU backends every timed case is within 2.1% of its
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
on 9–10% faster. The check was not repeated on 8e83e7b0.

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
meter, but neither is fast enough for a tree that takes 2.6 s (H100)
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
     the model within 1.3% on every tree of 7 s or longer.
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
out. The December jobs had these settings (their machine.txt; about 1 h on
epyc1, 1.8 h on hopper):

    TREE_GIT_DESCRIBE=8e83e7b09be7 bench/tools/power/submit.sh -s opt epyc1 IMPLS=parallel
    TREE_GIT_DESCRIBE=8e83e7b09be7 bench/tools/power/submit.sh -s opt hopper \
      "IMPLS=parallel gpuonly cuda" HANDOFF=4096

**MNIST8M**, about 2.4 h on hopper and 1 h on epyc1 (the December jobs'
settings):

    TREE_GIT_DESCRIBE=8e83e7b09be7 bench/tools/power/submit.sh \
      -o bench/cluster-power/mnist8m-nodepth hopper DATA=$HOME/datasets/mnist8m/train.f32 \
      SHM=1 DEPTH=-1 HANDOFF=8192 "IMPLS=parallel gpuonly cuda" "ALGOS=cart c45" REPS=6
    TREE_GIT_DESCRIBE=8e83e7b09be7 bench/tools/power/submit.sh \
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
  - **The jobs:** `epyc1-opt/` (22), `hopper-opt/` (20); `epyc1/` (528, with
    `superseded.txt`), `epyc1-2/` (560), `epyc1-3/` (657), `hopper/` (559,
    with `superseded.txt`), `hopper-2/` (562), `hopper-3/` (616); `hopper-4/`
    (793) and `hopper-5/` (954), superseded whole; `check-hopper/` (549);
    MNIST8M `epyc1/` (23) and `hopper/` (21). Each holds machine.txt,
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
