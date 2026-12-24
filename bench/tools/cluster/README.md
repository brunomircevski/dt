# ./tree on the mordor3 cluster

Scripts that build, prepare and benchmark ./tree on the faculty's mordor3
cluster (Politechnika Białostocka, SLURM), and tune it there. The results and
what each benchmark shows: [bench/](../../README.md).

**The GPU nodes (hopper, ampere) run CUDA only, the CPU nodes (epyc1, dell4)
parallel only:** a GPU node's CPU is there to feed the GPU and is not
benchmarked on its own. epyc2 is the same as epyc1 (within 2%) and takes the
long one-thread runs. **The dell is a 512 GB node (dell2–4, from 2026-11-17):**
dell2, dell3 and dell4 are the same (8 × 64 GB in 8 of the 16 memory channels;
STREAM triad 210–212 GB/s with 48 threads, 17.2–17.4 GB/s with one), and take
every dell run. dell1 (1 TB, 16 × 64 GB, every channel: 379 GB/s, up to 1.46×
faster `--parallel`) is not used; its results count as out of date
(`benchlib.RETIRED_HOSTS`). Logs: `bench/dell-nodes/`. turing (RTX
2080 Ti) is not used.

| Node | CPU | RAM | GPU (GPU used: hopper 2, ampere 0) |
|---|---|---|---|
| hopper | 2× Xeon Gold 6444Y (Sapphire Rapids), 32 cores | 1 TB DDR5-4800 | 4× H100 PCIe 80 GB |
| ampere | 2× EPYC 7402 (Zen 2), 48 cores | 1 TB DDR4-3200 | 2× A100 80 GB + 2× A100 40 GB PCIe (GPU 0, an 80 GB; job.sh never runs on a GPU under 80 GB) |
| epyc1 | 2× EPYC 9255 (Zen 5), 48 cores | 512 GB DDR5-6400 | – |
| dell2–4 | 2× Xeon Gold 6542Y (Emerald Rapids), 48 cores | 512 GB DDR5-5200 (8 × 64 GB) | – |

## Run it

On mordor3, in a clone of this repository. Nothing heavy runs on the login
node: every step is a SLURM job. SLURM's commands are in `/opt/slurm-25.05.8/bin`
(`/etc/profile.d/slurm.sh`), and the partitions are hidden (`sinfo -a`).

```bash
# once: the Python venv (python3-venv is missing there; virtualenv is installed)
virtualenv -p python3 bench/tools/.venv && bench/tools/.venv/bin/pip install -r bench/tools/requirements.txt
# once: the downloads, see "Data" below, into each dataset's ~/datasets/<name>/
sbatch --export=ALL,TREE_GIT_DESCRIBE="$(git describe --always --dirty --abbrev=12)" \
    bench/tools/cluster/build.sh       # on hopper: ./tree for sm_75 + sm_80 + sm_90, ./tree_cpu, rusage
sbatch bench/tools/cluster/prepare.sh  # on a dell node: the datasets (checked by SHA-256), HIGGS prepared
```

### The final rerun

`final.sh` queues the runs of the benchmarks in bench (all but the
power benchmark) on one build: one chain of jobs per node, each a `batch.sh`
plan file (`bench/tools/cluster/plans/final-<node>-<n>.txt`, its log next to it) run
line by line, or `hybrid_vs_gpu_only.sh`, the most important first. `-m` sets
the runs per case, `-k` the kinds of runs (`gpu`, `cpu`, `scaling`, `serial`,
`simple`, `vs`, `gpulibs`, `profiling`, `hybrid`; default all), `-N`
the nodes whose chains are submitted (default all seven). Every run is one
fresh process that trains one tree (`bench/tools/README.md`, "How time
is measured"), since 2026-12-16 from `/dev/shm` after a 2 s CPU warm-up; 30 runs
a case since 2026-12-16 (10 for the one-thread runs of minutes to hours; until
then 10, and until 2026-11-21 3 where one run took over an hour). The
libraries of `vs` share one `run.py` per dataset, and so do ./tree's GPU
backends, cuML and XGBoost on hopper (`gpulibs`; the libraries in
`~/gpu-dt-bench/venv`), so their runs interleave. It runs from `~/dt` at the commit to measure, with
a clean tree; don't edit, pull or stash there until the jobs finish (until
2026-12-19 it ran from a separate clone, `~/dt-final`, which the older
results name).

```bash
cd ~/dt   # first time only: the two data links below
ln -s ~/datasets bench/tools/data; ln -s ~/datasets datasets
sbatch -p dell ... bench/tools/setup.sh   # R and the JDK: ~/micromamba/envs/dtbench/bin on PATH (job.sh adds it)
TREE_GIT_DESCRIBE="$(git describe --always --abbrev=12)" sbatch bench/tools/cluster/build.sh
bench/tools/cluster/final.sh -t   # the check: one run of each kind of job, into bench/cluster-test/
bench/tools/cluster/final.sh -n   # the plans only; then move the old run folders they name out of bench
bench/tools/cluster/final.sh      # submit (-N epyc1,epyc2,dell2,dell3,dell4: the CPU nodes only)
```

The compute nodes lack `python3-venv`: create the venv there with
`python3 -m venv --without-pip` and install with another venv's pip
(`pip --python bench/tools/.venv/bin/python install -r ...`).

**2026-11-15 rerun** (f53347a9: d2957ff2's `src`): every ./tree backend but
`--baseline`, which did not change, 5 runs a case:
`final.sh -m 5 -k gpu,cpu,scaling,serial,profiling,hybrid`. scikit-learn, J48,
cuML and XGBoost did not change either and keep their 2026-11-09 runs; so do
`--baseline`'s.

Every kind's jobs per node (this rerun left out `simple`, `vs` and `gpulibs`):

| Node | Jobs, in order |
|---|---|
| hopper | `--hybrid` and `--gpu-only` on SUSY, HIGGS, MNIST8M, ECBDL'14 15M, SOREL 4M, chess 1M–1000M; hybrid-vs-gpu-only; cluster-profiling (`--hybrid`, `--gpu-only`); cuML and XGBoost, and the warm variant of cuML, XGBoost and ./tree (`gpulibs`) |
| ampere | the same `--hybrid` and `--gpu-only` runs; hybrid-vs-gpu-only; cuML and XGBoost |
| epyc1 | `--parallel` 48 threads on every dataset, thread scaling (HIGGS, MNIST8M), cluster-profiling, `--optimized` on MNIST8M and SOREL 4M, `--baseline` on all but ECBDL'14, SOREL and SOREL 4M |
| epyc2 | scikit-learn and Weka J48 (`vs`), `--optimized` on the other datasets, `--baseline` on ECBDL'14, SOREL and SOREL 4M |
| dell1 (dell-long) | `--parallel`, thread scaling, cluster-profiling, `--optimized` on full ECBDL'14 and SOREL (226 and 354 GiB), `--baseline` on full SOREL |
| dell2 (dell-long) | `--optimized` on ECBDL'14 15M and SOREL 4M, `--baseline` on ECBDL'14, ECBDL'14 15M and SOREL 4M |
| dell3 (dell-long) | `--optimized` and `--baseline` on MNIST8M, chess, HIGGS and SUSY |

dell2 and dell3 have half of dell1's memory channels, but one thread does not
use the bandwidth: on 2026-11-09/10 `--optimized` and `--baseline` on SUSY and HIGGS
(10 and 3 runs each, CART and C4.5) took 0.9–1.2% longer on dell2 than on dell1
(one 5% case: a single slow run), so they take one-thread runs only. Full
ECBDL'14 and SOREL stay on dell1: their peaks are more than dell2's NUMA node 0
has free (dell1's has twice that).

**From 2026-11-17 dell1 is not used** (final.sh): dell4 (partition
dell-512GB, one day a job) takes `--parallel`, thread scaling and
cluster-profiling; dell3 takes `--optimized` on full ECBDL'14 and SOREL and
`--baseline` on full SOREL after its own runs. Their peaks (243, 380 and 132 GB)
fit in 512 GB; one-thread first-touch spreads them over more NUMA nodes than
on dell1.

How it went: submitted on 2026-11-15 at 09:3x (jobs 20–31), done on 2026-11-16
at 05:22; the GPU nodes and dell1 took longest (hybrid-vs-gpu-only about 20 h
per GPU node, mostly reading the data once per run: 30–120 s against a few
seconds of training). Three things were redone:
- **dell3 out of idle:** `serial-dell-susy`'s first 1–3 runs were 10–30% slower
  with as much more CPU time (the powersave governor coming out of idle); rerun
  on dell3 (job 117, with `serial-dell-chess_100m`). `batch.sh` now keeps every
  CPU busy for 30 s before its first run.
- **dell1, slow minutes:** the HIGGS thread scaling (job 161) and `--parallel`
  on chess 1M and 10M (2026-11-16) were rerun after dell1 had a few slow
  minutes, presort included; the rejected folders are not kept.
- **SOREL 4M's `--handoff-rows` sweep** was cut short (jobs 162–165): ampere
  skipped 1024 and 2048, hopper 2048, and the resubmitted job kept the values
  already measured. Resubmitting by hand needs `TREE_GIT_DESCRIBE` set (hopper
  has no git); without it `job.sh` stops at once.

### The rerun on 38f78b59 (2026-12-22 to 24)

38f78b59 (2026-12-22) made the split search and the presort faster
([docs/experiments/2026-12-presorted-joined.md](../../../docs/experiments/2026-12-presorted-joined.md)); the trees
are the same, so accuracies stand, but every time and energy of ./tree but
`--baseline`'s was out of date (`benchlib.FINAL_SINCE`). `rerun.py` planned exactly
those runs, each as it was run before, and submitted them one job per node at a time
(89 jobs, 2026-12-22 21:55 to 2026-12-24 08:50; 18,600 timed runs in 171 run folders, and the power jobs):

```bash
bench/tools/cluster/rerun.py            # the plan: every job, its node and hours (plans/rerun-*.txt)
bench/tools/cluster/rerun.py --submit   # submit; again whenever jobs finish (one job per node at a time; --nodes a,b: only those)
```

Settings: 30 runs a case (10 where one tree takes minutes, and on SOREL-20M scaling), each a
fresh process, the data in `/dev/shm` (full ECBDL'14 and SOREL-20M from NFS), a 2 s CPU
warm-up before every run, `evict_cache.py` first in every CPU job. Not rerun: `--baseline`, the CPU
libraries, the accuracies, the `--handoff-rows` sweep, the 10-tree library runs, cluster-mgpu
(multi-GPU). Which job ran what (`cuda` = `--hybrid`; "scaling" = cluster-cpu-scaling, pN = part N):

| Node | Job | Runs |
|---|---|---|
| hopper | 634 | cluster-final-2026-12 `vs-hopper-{higgs,mnist8m,ecbdl_15m,higgs-depth30}` |
| hopper | 641 | `vs-hopper-{susy,sorel_4m}`; `cuda` and `gpuonly` on SUSY, HIGGS, MNIST8M |
| hopper | 655 | `cuda` and `gpuonly` on ECBDL'14 15M, SOREL 4M, chess 1M–1000M |
| hopper | 702, 706 | hybrid-vs-gpu-only, MNIST8M profile: `cuda`, `gpuonly` |
| hopper | 709, 1074 | cluster-profiling, profiled and plain |
| hopper | 1075, 1091 | cluster-power: ECBDL'14 15M, MNIST8M |
| hopper | 1095, 1096 | hybrid-vs-gpu-only, both modes interleaved: HIGGS and MNIST8M, SOREL 4M (in place of 655, 666, 675, see below) |
| ampere | 635 | `cuda` and `gpuonly` on every test set and chess; hybrid-vs-gpu-only `cuda` HIGGS |
| ampere | 637, 647, 652 | hybrid-vs-gpu-only: `cuda` MNIST8M and SOREL 4M; `gpuonly` HIGGS and MNIST8M; `gpuonly` SOREL 4M |
| ampere | 661, 662 | hybrid-vs-gpu-only, MNIST8M profile: `cuda`, `gpuonly` |
| epyc1 | 630 | scaling MNIST8M p1 (CART) |
| epyc1 | 640, 644, 649, 654, 659, 665, 670, 674, 701, 712, 1063 | scaling SOREL-20M p1, p2, p4, p6, p8, p10, p12, p14, p16, p18, p20 |
| epyc1 | 1063 | also `--parallel` and `--optimized` on SUSY, `--optimized` on HIGGS |
| epyc1 | 1069, 1081 | `--optimized` on SOREL-20M (p1, p2); 1081 also `--parallel` on chess, `--optimized` on chess 10M and 100M |
| epyc1 | 1087 | cluster-profiling, plain |
| epyc1 | 1090, 1093 | cluster-power: ECBDL'14 15M, MNIST8M |
| epyc2 | 629 | cluster-final-2026-12 `serial-epyc-{ecbdl,ecbdl_15m}` |
| epyc2 | 642 | `serial-epyc-sorel_4m`; scaling HIGGS |
| epyc2 | 648 | scaling MNIST8M p2 (C4.5) |
| epyc2 | 657, 663, 669, 673, 700, 718, 1065, 1068, 1071 | scaling SOREL-20M p3, p5, p7, p9, p11, p13, p15, p17, p19 |
| epyc2 | 1080, 1086 | `--parallel` on ECBDL'14 and its 15M; on SOREL-20M and its 4M |
| epyc2 | 1094 | `--optimized` on chess 1M and 1000M; ./tree in cluster-cpu-vs-others `vs-epyc-{higgs,mnist8m}`; cluster-profiling, profiled |
| dell2 | 631 | scaling HIGGS |
| dell2 | 636; 643, 650, 656, 664, 671, 697, 715 | scaling MNIST8M p3; SOREL-20M p2, p5, p8, p11, p14, p17, p20 |
| dell2 | 715 | also `--parallel` and `--optimized` on SUSY and HIGGS |
| dell2 | 1067, 1073, 1083 | `--optimized` on ECBDL'14 (p2), SOREL-20M (p2, p4) |
| dell2 | 1089 | cluster-profiling, plain: HIGGS, ECBDL'14 15M |
| dell3 | 632, 638; 646, 653, 660, 668, 687, 705 | scaling MNIST8M p1, p4; SOREL-20M p4, p7, p10, p13, p16, p19 |
| dell3 | 1064, 1072 | `--parallel` on ECBDL'14 and its 15M; `--optimized` on its 15M |
| dell3 | 1082, 1085 | `--optimized` on SOREL-20M (p1, p3) |
| dell3 | 1092 | `--optimized` on chess 1M and 1000M; cluster-profiling, profiled, and plain on chess |
| dell4 | 633; 639, 645, 651, 658, 667, 672, 699 | scaling MNIST8M p2; SOREL-20M p1, p3, p6, p9, p12, p15, p18 |
| dell4 | 716 | `--parallel` and `--optimized` on MNIST8M |
| dell4 | 1066, 1070 | `--optimized` on ECBDL'14 (p1); `--parallel` on SOREL-20M and its 4M |
| dell4 | 1088 | `--optimized` on SOREL 4M, chess 10M and 100M; `--parallel` on chess |

**Checks** (every new row against the one it replaced): every status `ok`, every row
38f78b59, the same number of runs, one tree hash per dataset and protocol, equal to the old
one, the same nodes and depth; every power process finished.

**What went wrong or was repeated:**
- The first 7 jobs (615–621) stopped within minutes: `evict_cache.py` needs numpy, which the
  CPU nodes' python3 lacks. It now runs with the venv's Python (11028a41). No row of theirs is kept.
- hybrid-vs-gpu-only on hopper ran first with one job per mode (655, 666, 675). The GPU-only
  jobs met hopper's slow memory state (staging buffers 25 instead of 17 ms, slower uploads), so
  the hybrid looked 8–16% faster at depths 5 and 10, where both do the same work. All three datasets ran
  again with both modes interleaved in one `run.py` (1095, 1096); that was decided from the
  protocol, before the new times were seen. The December runs of MNIST8M and SOREL 4M had been
  separate as well.
- Slow single runs are kept: cuML on SUSY 0.368 s (others 0.225–0.245 s); `--optimized` on
  SOREL-20M, CART, 623.5 s (others 595–600 s, a slower presort on epyc2).

**How the results got into bench** (for the next time): `merge_parts.py` on every folder with
`parts/`; `cluster-cpu-vs-others/vs-epyc-*` took ./tree's rows only (`merge_runs.py --replace`), and
`have_results.py split` copied them to the test-set folders; every other folder replaced the
old one; `cluster-final-2026-12/serial-epyc-*` also replaced `cluster-{ecbdl,sorel}/serial-epyc-*`
(measured once); the replaced implementations of the old power jobs went into their
`superseded.txt`, then `analyze.py`; then `charts.sh`. The old results are in git at 11028a41.

### The 2026-12-16/17 rerun (76aaaabc, 30 runs a case)

Every ./tree benchmark but `--baseline` and the long one-thread runs, on
76aaaabc (`src/` as 8e83e7b0: the December CPU and GPU changes), 30 runs a
case, the data staged in `/dev/shm` and a 2 s CPU warm-up before every run
(`run.py --shm --per-run-spin 2`, the defaults of `job.sh`), from `~/dt`:

| Node | Job | Runs |
|---|---|---|
| hopper | 341 | `--hybrid` and `--gpu-only` on every test set and chess; cluster-gpu-vs-others `one-tree/` (removed 2026-12-19, in git at 9ca7d60d) |
| hopper | 342, 343 | hybrid-vs-gpu-only (MNIST8M, SOREL 4M; HIGGS), cluster-profiling (343) |
| ampere | 344, 345 | `--hybrid` and `--gpu-only` on every test set and chess; hybrid-vs-gpu-only |
| epyc1 | 346 | `--parallel` on every dataset, thread scaling (HIGGS, MNIST8M) |
| epyc2 | 347 | `--optimized` on SUSY, HIGGS, chess 1000M, cluster-profiling |
| epyc1, epyc2 | 353–367 | cluster-cpu-vs-others, in parts (`plans/sk-*.txt`; [its benchmark](../../cluster-cpu-vs-others/BENCHMARK.md)) |
| dell4 | 348 | `--parallel` on every dataset, HIGGS thread scaling |
| dell3 | 349 | MNIST8M thread scaling |
| dell2 | 350 | `--optimized` on SUSY, HIGGS, chess 1000M, cluster-profiling |

Not rerun, as before: `--baseline` (its code has not changed since
2026-11-02), `--optimized` on chess 1M–100M, MNIST8M, ECBDL'14, SOREL and
their samples (one thread, minutes to hours; 10 runs, the December changes
do not touch it: MNIST8M 115.3 s in November against 111.0 s now, the rest
identical), SOREL-20M thread scaling (8e83e7b0, 2026-12-01, 10 runs) and the
power benchmark. Full ECBDL'14 and SOREL-20M are read from NFS: staged, their
copy in RAM would add its full size to the peak. The dell4 HIGGS runs with a
0.25 s warm-up (job 395) are kept in
`bench/cluster-cpu-scaling/dell-warmup-0.25s-2026-12-17/`. The 10-run results
these runs replaced are in git at bc69f7ed.

### The 2026-12-19 GPU rerun (continuous timer, matched staging)

./tree's `train total` became one continuous interval and the libraries' uploader got ./tree's staging (one huge-page block, 18–26 ms instead of 52–58 ms of set-up); XGBoost runs with its default histogram cache on MNIST8M. On hopper (`--exclusive`, ./tree built at 700de5b7, rows `TREE_GIT_DESCRIBE=78835ff2`, the same `src/`): job 507, `cluster-final-2026-12/vs-hopper-*` (all five GPU datasets and HIGGS at depth ≤ 30, 30 runs a case, the protocol of jobs 420–421); job 508, `cluster-gpu-vs-others/identical-forest/{higgs,mnist8m}` (10 runs). Older GPU runs whose timeline was recorded got their continuous time from it (`bench/tools/continuous_train.py`); the CPU runs were kept ([cluster-timer-gap](../../cluster-timer-gap/BENCHMARK.md): 0.3–1 ms, at most 0.35% of a paper cell). Jobs 501/502 (epyc1, dell2) measured that gap; 503/504 probed the libraries' settings; 506 validated the harness.

### The 2026-12-18 runs for the papers (`bench/cluster-final-2026-12/`)

One `run.py` per dataset on hopper with ./tree `--gpu-only` and `--hybrid`,
cuML and XGBoost interleaved, 30 runs a case (jobs 420, 421; replaced on
2026-12-19 by job 507, above, in git at 9ca7d60d); `--optimized` on full ECBDL'14, ECBDL'14
15M and SOREL 4M on epyc2 (jobs 422, 423, 10 runs); rpart on SUSY into
`cluster-cpu-vs-others/vs-epyc-susy` (job 423). Plans:
`plans/final-2026-12-*.txt` (git-ignored); [the benchmark](../../cluster-final-2026-12/BENCHMARK.md).

### The 2026-11-19 rerun

Every result that `benchlib.out_of_date` still marked, except ampere's (the
node was unavailable from 2026-11-19; its runs stayed faded placeholders
until [2026-11-23](#the-2026-11-23-gpu-rerun-7f98876f)): ./tree 81bf6e6c, built once (job 425), the same tree code as
the CPU runs of 2026-11-17. `final.sh` planned it; the runs it kept are in
`plans/kept.txt` (153 at the end). What changed for it (81bf6e6c):
- **`--baseline` stands** (`benchlib.SIMPLE_SINCE`: its code has not changed
  since 2026-11-02), except on full SOREL-20M, whose dell run was on dell1:
  3 runs a case on epyc and dell.
- **3 runs** where one process trains for over an hour, or for over 30 min
  on one thread (`--optimized`, `--baseline`: `LONG_SECONDS=1800`); 10 otherwise.
  Since [2026-11-21](#the-2026-11-21-top-up-to-10-runs) every case has 10.
- **Parts:** a run longer than about 4 h is split into SLURM jobs of under
  4 h (`run.py --run-id <dir>/<name>/parts/pN`, explicit repetitions), merged
  with `merge_parts.py <dir>/<name>` (rows in the order measured, repetitions
  renumbered, `machine.json` lists every part's host, start and command). So
  the shared nodes are never held for a day, and a part can go to whichever
  of two identical nodes is free.
- **Etiquette:** never long jobs (over 4 h) on epyc1 and epyc2 at once, and
  one dell with short jobs only; at most one job running and one waiting per
  node (a feeder script on the login node submitted the next job with
  `--dependency=afterany` on the running one, so the node never sat idle
  between them and the queue never held more than a few of ours).
- **Data check once:** `benchlib.verify_dataset` keeps its result next to the
  data (`.verified-<dataset>.json`, keyed by size, mtime and inode), so the
  27 min check of full SOREL runs once, not in every part.

Which node ran what (jobs 426–528; parts in brackets):

| Node | Jobs, in order |
|---|---|
| hopper | `--hybrid` and `--gpu-only` on SUSY, HIGGS, MNIST8M (470), ECBDL'14 15M, SOREL 4M, chess 1M–1000M (479); hybrid-vs-gpu-only HIGGS and SOREL 4M (485), MNIST8M with its profile (488); cluster-profiling `--hybrid` and `--gpu-only` (502); cluster-power (519) |
| epyc1 | J48 on MNIST8M (`vs-epyc-mnist8m` p4–p6: 426, 493, 521); `--baseline` on full SOREL (p1–p3: 480, 503, 522); `--optimized` on full ECBDL'14 (p1: 517); cluster-power (528) |
| epyc2 | `vs-epyc-higgs` (p1–p2: 435, 496); `vs-epyc-mnist8m` without J48 (p1–p3: 481, 505, 520); `--optimized` on full SOREL (p1–p3: 486, 512, 523); thread scaling MNIST8M (p1–p2: 491, 518) and HIGGS, `--optimized` on SOREL 4M (516); cluster-profiling and its plain runs (524, 525); `--optimized` on full ECBDL'14 (p2: 526); `--baseline` on full SOREL (p4: 527) |
| dell2 | `--parallel` on SUSY, HIGGS, MNIST8M, ECBDL'14 15M and full (449), SOREL 4M and chess 1M–1000M, thread scaling HIGGS (487); thread scaling MNIST8M (p1–p3: 482, 492, 494); cluster-profiling and its plain runs (499, 509); `--optimized` on full SOREL (p3–p4: 514, 515) |
| dell3 | `--baseline` on full SOREL (p1, p3, p5: 457, 489, 511); `--optimized` on full SOREL (p1–p2: 483, 497) |
| dell4 | `--baseline` on full SOREL (p2, p4, p6: 464, 490, 510); `--optimized` on full ECBDL'14 (p1–p2: 484, 513); `--parallel` on full SOREL (495) |

Submitted from 2026-11-19 08:33, done on 2026-11-20 at 13:30 (epyc1's
power job last). Every tree hash matches the runs before. Moved out of
bench and replaced (not in git after the commit, in git before it): the old
run folders; also the 2026-11-09 per-library folders of
cluster-cpu-vs-others (`vs-epyc-<data>-<tool>-<algorithm>`, superseded by
`vs-epyc-<data>`) and the Airline folders of cluster-profiling (its data is
gone; the chart has left it out since b9395c7f).

Thread scaling after this rerun (see [cluster-cpu-scaling](../../cluster-cpu-scaling/BENCHMARK.md)): SOREL-20M on
2026-11-30/12-01 in parts on dell2–4 (jobs 231–264), and on epyc the three datasets again on
2026-12-01 (jobs 272–519, epyc1 and epyc2), each job running `evict_cache.py` first: other jobs'
page cache fragmented the memory, and SOREL-20M, which fills a NUMA node, stalled in compaction.

To add runs later (e.g. 5 more, to 10), run the same command into a fresh
clone's empty bench and append its folders with `bench/tools/merge_runs.py`.

Runs per case: `-m`, by default 10 (`-l` for the cases where one process takes over an hour, by default the same). Parallel runs
use every CPU (both sockets), one-thread runs the first CPU, memory
first-touch; CUDA runs one GPU and every CPU, the GPU's socket first. Every
run records its test accuracy and the SHA-256 of its tree. The datasets the
GPUs cannot hold (full ECBDL'14 and SOREL) run on the CPU nodes only.

When a chain is done, copy its run folders into this repository's
bench (on mordor3 they are written there already) and redraw every chart:

```bash
bench/tools/cluster/charts.sh             # --no-paper: without paper/figs
```

A result measured before the final protocol (`FINAL_SINCE` in
`bench/tools/benchlib.py`, by each row's commit, else its machine.json's:
./tree's `--gpu-only` and `--hybrid` before 7f98876f, other runs on the GPU nodes
before 17d8b2f3, cuML and XGBoost before 7c39d6a3, CPU runs before 03c4e2d2) is drawn faded and labelled "out of
date", with a banner over the chart naming how many of its marks are; once the
rerun's results replace it, the next `charts.sh` drops the marks and the banner
by themselves. The power charts and paper/figs carry the banner only.
paper/tools/charts.py needs LaTeX with cm-super (not on mordor3's login node:
unzip CTAN's `fonts/ps-type1/cm-super.zip` into a scratch `TEXMFHOME` with its
`pfb`, `afm`, `dvips/*.map`, `*.enc` and `type1ec.sty`, set `TEXMFVAR` and
`TEXMFCONFIG` beside it, and `updmap-user --enable Map=cm-super-t1.map` and
`Map=cm-super-ts1.map`).

- **`build.sh`** runs on hopper because the CPU nodes have no CUDA toolkit. It
  builds with `NVCC=/usr/local/cuda/bin/nvcc` and `-gencode` for sm_75, sm_80
  and sm_90, so one binary serves the A100, the H100 and turing's RTX 2080 Ti, and
  rebuilds the CUDA object when that list changes. Log: `build.log` (not in git).
- **`final.sh`** queues every final run, above.
- **`submit.sh`** queues one job per node (`job.sh`) with `--exclusive` and
  `--hold`, then releases them together, so on idle nodes they start in the
  same second. Each job runs
  `bench/tools/run.py <dataset> --protocols <-p> --impls tree|tree_cuda --threads all --cpus 0-<cores-1> --reps <-m> --run-id cluster-<…>/<run> --train-accuracy-only`
  and `report.py`: `tree_cuda` on the GPU nodes, `tree` (parallel) on the
  CPU nodes. Its log is `<run>/run.log`. With `-P <plan>` it writes a run's line
  to a plan file instead, and `batch.sh <plan>` (one SLURM job per node) runs the
  lines one after another, going on when one fails: that is how long reruns go.
- **`profile.sh`** queues the same job with `run.py --profile` on hopper,
  ampere and epyc1, then (one after the other on each node) again without it
  into `plain/`, to see what profiling costs.
- **`scaling.sh`** queues the same job on epyc1 and dell3 (by hand; final.sh does it too) with the thread list
  `1,2,4,8,12,…,48` (1 thread: `--optimized`); `run.log` records the CPU order
  the threads take (`lscpu`).
- **`tune.sh`** runs a list of ./tree command lines on one node, interleaved
  and repeated, and prints ./tree's phase times with the CPU time, page faults
  and context switches of every run. The default settings were tuned
  with it ([docs/PERFORMANCE.md](../../../docs/PERFORMANCE.md)).

### The 2026-11-23 GPU rerun (7f98876f)

7f98876f needs less RAM for `--hybrid` and less VRAM for `--gpu-only` and grows
the same trees ([docs/PERFORMANCE.md](../../../docs/PERFORMANCE.md#november-2026-less-memory-for---hybrid-and---gpu-only));
the CPU backends did not change. So every `--gpu-only` and `--hybrid` result was
measured again on both GPU nodes, from a clone built once at 7f98876f (sm_75,
sm_80, sm_90), with the settings of the 2026-11-19 rerun and 10 runs a case:

| Node | Job | What | When |
|---|---|---|---|
| hopper | 789 | `--hybrid` and `--gpu-only` on every test-set benchmark (cluster-susy … cluster-chess); cluster-gpu-vs-others (./tree, cuML and XGBoost, one tree; replaced on 2026-11-30, below) | 2026-11-22 23:10 – 2026-11-23 01:50 |
| hopper | 790 | hybrid-vs-gpu-only, the depth runs and the MNIST8M profile (no sweep: `handoff_rows.json`) | 2026-11-23 01:50 – 09:34 |
| hopper | 791 | cluster-profiling `--hybrid` and `--gpu-only`, profiled and plain | 2026-11-23 09:34 – 11:45 |
| hopper | 792, 793 | cluster-power: MNIST8M no depth (all three backends), ECBDL'14 15M GPU and Hybrid (`hopper-4/`) | 2026-11-23 11:47 – 16:01 |
| ampere | 806 | `--hybrid` and `--gpu-only` on every test-set benchmark | 2026-11-23 12:04 – 13:39 |
| ampere | 807 | hybrid-vs-gpu-only, the depth runs and the MNIST8M profile | 2026-11-23 13:39 – 22:23 |

Every tree hash matches the runs before. ampere was free again, so its
`--hybrid` and `--gpu-only` results, out of date since 2026-11-19, are current
again too. The old folders are in git at 2c9ff876. Speed against the build
before: same-node A/B jobs (805 hopper, 813 ampere), in
[docs/PERFORMANCE.md](../../../docs/PERFORMANCE.md#november-2026-less-memory-for---hybrid-and---gpu-only).

### The 2026-11-30 cluster-gpu-vs-others rerun (6febb630)

6febb630 changed the libraries' runner: `gpubench.py` reads the training data
straight into a column-major array (before: row-major, then
`np.asfortranarray`, two copies at the peak, which the libraries' peak RAM
counted: 47.4 GiB on MNIST8M against ./tree's 24.1 GiB) and reports the peak
RAM up to the finished tree, before evaluation. So cluster-gpu-vs-others was
measured again on hopper's GPU 2, from a clone `~/dt-r30` built at 6febb630,
10 runs a case; `--hybrid` at the swept hand-off sizes (`handoff_rows.json`):

| Node | Job | What | When |
|---|---|---|---|
| hopper | 240 | cluster-gpu-vs-others: HIGGS and MNIST8M at depth ≤ 10, HIGGS at depth ≤ 30 | 2026-11-30 15:06 – 17:02 |
| hopper | 248 | HIGGS at depth ≤ 10, 10 more runs a tool, merged (20) | 2026-11-30 17:41 – 17:47 |

Every tree matches job 789's (./tree's hashes; the libraries' nodes, root
split and accuracy). The folders of job 789 are in git at dcae0de6.

### The 2026-11-21 top-up to 10 runs

Until 2026-11-21 a case where one process trains for over an hour (or over
30 min on one thread) had 3 runs. Since then every case has 10: the short
cases had them already, so only these got 7 more, from `~/dt-final` (./tree
81bf6e6c, the build of the 2026-11-19 rerun; `--baseline`'s code unchanged since
2026-11-02), one SLURM job a run, fed one after the other by a small feeder
(at most one epyc node and two dells at a time), each run its own part
(`parts/pN`) merged with `merge_parts.py`:

| Node | Jobs | What | When |
|---|---|---|---|
| epyc1 | 617–970 (14) | `--baseline` on full ECBDL'14 (`simple-epyc-ecbdl`), 7 runs a case | 2026-11-21 – 2026-11-26 |
| epyc1 | 696–972 (14) | `--baseline` on full SOREL-20M (`simple-epyc-sorel`), 7 runs a case | 2026-11-22 – 2026-11-26 |
| epyc1 | 674–823 (7) | Weka J48 on MNIST8M (`vs-epyc-mnist8m`), 4.7 h a run | 2026-11-21 – 2026-11-24 |
| epyc1 | 657 | cluster-power ECBDL'14 15M: Serial-Simple, 7 trees a protocol (`epyc1-3/`) | 2026-11-21 – 2026-11-22 |
| dell2 | 619–726 (14) | `--baseline` on full ECBDL'14 (`simple-dell-ecbdl`) | 2026-11-21 – 2026-11-22 |
| dell4 | 621–785 (11) | `--baseline` on full SOREL-20M (`simple-dell-sorel`, parts p7–p17) | 2026-11-21 – 2026-11-23 |
| dell2 | 768–782 (3) | the same, parts p18–p20 | 2026-11-22 – 2026-11-23 |
| hopper | 616 | cluster-power ECBDL'14 15M: Serial-Simple (`hopper-3/`) | 2026-11-21 – 2026-11-22 |

Every new run grew the same tree as the first 3. Times against them:
`--baseline` ECBDL'14 −0.6 to −1.7% on epyc and −0.2 to −0.7% on dell (the first runs read the CSV, these
`train.f32`; reading is outside the timed part), J48 −0.3 to +0.2%, SOREL
−0.5 to +0.4% on epyc and −2.2 to +0.7% on dell. On dell, SOREL's node shows: dell2 is 1.9–2.6% faster than dell4
(CART 13,054 against 13,401 s, C4.5 13,185 against 13,453 s) and the old dell3
runs about 0.6%; under 5%, so the dells are pooled as for every other dell
result. Each folder's `machine.json` lists its parts with host and job. Not
topped up: the hand-off sweeps (`hybrid-vs-gpu-only/sweep*`, 5 and 3 runs,
tuning only) and the power benchmark's GPU, Hybrid and Multicore cases (3 jobs
of 13–45 trees each).

## Test-set benchmarks

Since 2026-10-23 every dataset has a fixed training and test set, and these
benchmarks train ./tree on the training rows and score the tree on the test
rows (`submit.sh -e`: `run.py --test-accuracy`, the test rows predicted from
each `--dump`; the training accuracy is ./tree's own):

| Dataset | Training rows | Test rows |
|---|---|---|
| HIGGS | the first 10.5M | the last 500,000 (UCI's test set) |
| SUSY | the first 4.5M | the last 500,000 (UCI's test set) |
| ECBDL'14 | all 31,992,921 (`ecbdl`, CPU nodes only); the first 15M (`ecbdl_15m`, every node: the most an 80 GB GPU holds) | the competition's 2,897,917 |
| MNIST8M | infinite MNIST's 8,100,000 (LIBSVM `mnist8m`, 784 features, 10 classes) | the original MNIST test set, 10,000 (LIBSVM `mnist.t`) |
| SOREL-20M | its training set, 12,699,013 (`sorel`, 2381 features; CPU nodes only, about 120 GB as float32); the first 4M (`sorel_4m`, every node: the most an 80 GB GPU holds) | its test set, 4,195,042 |

Two protocols, depth ≤ 10, no pruning: `cart_depth10` and
`c45_depth10_unpruned`. (Until 2026-10-27 also `cart_depth10_alpha`, α = 1e-5,
and `c45_depth10`, CF 0.25; those runs are in git at 96705a7.) Every dataset
runs CUDA hybrid (`cuda-*`) and GPU only (`gpuonly-*`) on hopper and ampere, and
on epyc and dell `--parallel` with 48 threads on both sockets (`cpu-*`),
`--optimized` (`serial-*`) and `--baseline` (`simple-*`); the chess sets too. Not
run: the GPUs on full SOREL and full ECBDL (they do not fit in 80 GB of VRAM;
the GPUs get `sorel_4m` and `ecbdl_15m`). Runs per case: 30 since 2026-12-16,
10 for the long one-thread runs (before: 10; until 2026-11-21 3 where one
process took over an hour). Until 2026-11-09 there were also
one-socket runs (`socket-*`), dell2 (`cpu-dell512-*`, chess) and airline; they
are in git at 3354a8a. `testset_chart.py` groups the bars
by backend, the nodes under each, and draws the means on a log scale with
whiskers from the fastest to the slowest run (training time ± standard
deviation, the number of runs, peak RAM and VRAM as numbers, the tree's
accuracy, nodes and depth); `--table` prints the same as Markdown. It marks
potential problems from `cluster-<dataset>/problems.json` and runs over twice
the mean of the other runs (none now).

### Which build ran

Since 2026-12-24 every ./tree run in bench is 38f78b59 (above) but `--baseline`: f1fe270e on
epyc and ce907ddf on dell (2026-11-10/12), 81bf6e6c on full SOREL-20M and in the top-up of
full ECBDL'14 (2026-11-19/26), 8fe0c73d on SUSY and HIGGS (2026-11-17). Each run's `machine.json` and every row of
`results.jsonl` name its commit. History: the 2026-11-15/16 runs were
f53347a9, and after them (commit after 3e9c767a) `--hybrid`'s default `--handoff-rows`
changed from rows / 8192 or / 4096 (1,024–4,096) to 10 × features
(512–16,384); those `--hybrid` results were on the old default, except
hybrid-vs-gpu-only, which set the value from its own sweep. From the next
rerun on, every `--hybrid` run takes the value measured best for its node,
dataset and depth limit from `bench/tools/handoff/handoff_rows.json` (`bench/tools/handoff/handoff_sweep.sh`;
[bench/tools/README.md](../README.md#the-hybrids-hand-off-size)).

## Settings specific to the cluster

The data and measurements are those of the other benchmarks
([bench/tools/README.md](../README.md)), with every CPU of each node:

| Backend | Command | Threads |
|---|---|---|
| Parallel (epyc1, dell4) | `./tree_cpu --parallel --threads N` | N = every CPU (48) |
| CUDA (hopper, ampere) | `./tree --hybrid --threads N` | one GPU, plus N CPU threads on both sockets (hopper 32, ampere 48) for the small subtrees and pruning |

- **Whole nodes.** SLURM on mordor3 hands out cores only: it tracks no GPUs
  (no GRES) and no memory. Every job therefore takes its node with
  `--exclusive`, so no other job shares its cores, memory bandwidth or GPUs.
  `run.log` records the load average and the GPU processes at the start.
- **One GPU, every CPU.** job.sh takes the NUMA node with a GPU and the most
  free memory and the first GPU on it (`CUDA_DEVICE_ORDER=PCI_BUS_ID`,
  `CUDA_VISIBLE_DEVICES`): hopper GPU 2 on node 1 (another user's /dev/shm
  fills node 0), ampere GPU 0 on node 0, an A100 80 GB. The threads take that
  node's CPUs first, then the other socket's (hopper 16–31, 0–15; ampere
  0–23, 24–47), and the memory is not bound: binding it to the GPU's node was
  slower in every deep case. On ampere, CUDA hybrid at no depth limit was
  1.2–1.5× faster on both sockets than on the GPU's (HIGGS, SUSY, airline
  CART), and within ±6% at depth 10 (2026-11-06). `run.py` samples that
  GPU's memory (`gpu_index` in `machine.json`). The other GPUs sit idle.
  The depth-10 runs of ec77727 predate this and ran on the GPU's socket
  only (`machine.json` and `run.log` record the CPUs); the final rerun does not.
- **CPU governors are as the admins set them.** epyc1 `performance`, dell
  `powersave` (intel_pstate, which still boosts), hopper
  `schedutil`, ampere `ondemand`. A user can't change them; `machine.json`
  records them. All four dell nodes are set alike (checked on 2026-10-14:
  `powersave` on all 48 CPUs, intel_pstate, energy-performance preference
  `balance_performance`, turbo on). With
  intel_pstate, `powersave` is the dynamic governor that still reaches turbo,
  not acpi-cpufreq's `powersave`, which holds the lowest frequency.
- **dell is noisy at 2–12 threads** (CV 13–17% at 4 threads, cause unknown), and
  its batches differ by up to 35%; epyc is steady
  ([docs/PERFORMANCE.md](../../../docs/PERFORMANCE.md)). Compare low thread counts
  on epyc, and on dell only interleaved in one job.
- **Hopper's CPU times drift** over a day by up to 40% (the same binary: CART
  parallel 2.2 s at 12:45, 3.2 s at 15:15, with no other process on the node).
  Comparisons of two versions there are therefore made in one job, the runs
  interleaved (`tune.sh`).
- **Hopper has no git.** `submit.sh` records the commit on the login node, and
  `run.py` takes it from `TREE_GIT_DESCRIBE`.
- **Data over NFS.** /home is mordor3's RAID, NFS-mounted on every node; SLURM
  copies nothing. Reading the CSV is not timed, so this only lengthens the
  wall time.
- **The datasets leave the page cache before every run** (`run.py
  --drop-cache`, from `job.sh`). The cached CSVs of earlier jobs pile up on
  one NUMA node: on 2026-10-20 they held 236 of the 252 GiB of epyc1's node 1,
  so a 48-thread run's pages went to node 0 and half the threads read across
  the sockets (ECBDL presort 1.6 → 2.3 s). Each run records its free memory
  per node in `results.jsonl` (`mem_free_node*_kb`).
- **Every run records why it might have been slow** (`results.jsonl`, outside
  the timed part, since 2026-11-17): the run's CPUs' clock over the run
  (`cpu_mhz_mean`, `cpu_mhz_min`: `scaling_cur_freq` every 0.25 s), thermal
  throttling events (`throttle_events`, Intel nodes), the load before it
  (`loadavg_before`), free memory per NUMA node (`mem_free_node*_kb`) and the
  node's counters over the run (`vmstat_*`: pages placed on another NUMA node
  (`numa_other`, `numa_miss`), huge pages got or refused (`thp_fault_alloc`,
  `thp_fault_fallback`), memory reclaim and compaction). Unexplained slow runs
  (dell3's job 297, hopper's drift) can then be traced.
- **Jobs leave nothing on the node.** The datasets live only in
  `~/datasets` on the login node's /home (every checkout links to it). `job.sh`
  and `build.sh` point `TMPDIR` at a folder of the job (`/tmp/dt-<job>.*`;
  /tmp is tmpfs, so leftovers hold RAM) and at exit, also a failed or
  timed-out one, `cleanup.sh` removes it and drops the datasets from the
  node's page cache.
- **RAM in the chart** is the kernel's MemTotal with the module type and
  speed. udev's DMI list, the usual source, is cut short on these boards
  (11–15 of 16 modules).

## Data

On mordor3 every dataset lives once, in `~/datasets`, outside the clones
(since 2026-11-13), one folder per dataset with everything it needs, its
prepared files and its originals side by side (since 2026-11-16). A checkout
links to it twice: `datasets -> ~/datasets` and `bench/tools/data -> ~/datasets`.

```
~/datasets/<name>/      meta.json, train.f32, train.y.i32, test.f32, test.y.i32, train.csv,
                        yadt.names, train.yadt.csv, test.yadt.csv (bench/tools/prepare.py's output),
                        and the originals:
  higgs/                higgs.csv, higgs_openml_45570.pq
  susy/                 supersymmetry.csv, susy.zip, susy_order.u64, susy_delta.i8,
                        supersymmetry_20k.csv (the golden tests' sample, tests/check.sh)
  covertype/            covertype.csv, covertype.zip
  mnist8m/              mnist8m.csv, mnist8m_test.csv
  ecbdl/                ecbdl.csv (training set), ecbdl_test.csv (the competition's test set),
                        training_set.arff (a link to /home/Datasets/ECBDL),
                        ecbdl_15m.meta.json (its first 15M rows)
  sorel/                sorel_full.csv (training set), sorel_test.csv,
                        sorel_4m.meta.json (its first 4M rows)
  chess/                every chess set, each file named after its set (datasets.toml
                        folder = "chess"): chess_2b.{meta.json,f32,y.i32,csv},
                        chess_1b.{meta.json,f32,y.i32,csv}, and chess_1m, 10m, 50m,
                        100m, 500m.meta.json (chess_2b's first rows); no test sets
  _baseline/            the tiny synthetic set (each tool's runtime footprint)
```

`prepare.py` replaces only the prepared files; `prepare.py --yadt <names>` adds
YaDT's files to a prepared set from its binary files. ./tree reads `X.f32`
with `X.y.i32` and `X.meta.json` beside it, or the folder's `meta.json`.
Airline was dropped for good on 2026-11-16 (data and code).

A prepared folder holds the split in each tool's format; its `train.csv` is a
link to the source CSV when the set takes all of the CSV's rows in the CSV's own
format (ecbdl, sorel, mnist8m; a chess set's `chess_*.csv` is its source). A set
that is another set's first rows (`prefix_of` in `datasets.toml`: `ecbdl_15m`,
`sorel_4m`, and `chess_1m` to `chess_500m` of `chess_2b`) is only
`<name>.meta.json` in its parent's folder: every tool reads
the first N rows of the parent's binary files (./tree: the parent's `train.f32`
with `--rows N`), and `run.py` hashes and checks just those bytes. Since
2026-11-16 the benchmarks give ./tree `train.f32` rather than `train.csv` (the
same values; the load is 3–5× faster, the trees identical). So
no rows are stored twice; until 2026-11-13 these sets were copies (165 GB).

HIGGS and SUSY are in UCI's row order, so their last 500,000 rows are the
published test set: `datasets.toml` takes them with `split = "tail"`, and
./tree reads the CSV directly with `--test-last 500000`.

The cluster gets its data from the internet, not from the desktop (whose
upload is slow). `make_datasets.py` (run by `prepare.sh`) rebuilds
`covertype.csv` and `higgs.csv` byte for byte as the desktop copies, makes the
others, and stops on any SHA-256 difference:

| File | Source | SHA-256 (= desktop; ecbdl, chess: first build) |
|---|---|---|
| `covertype.csv` | UCI 31 `covertype.zip` (same rows and order; `Id`, header and class names added) | `fd7a387d…` |
| `higgs.csv` | OpenML 45570 parquet: UCI HIGGS, same rows and order. UCI's own zip downloads at 0.5 MB/s, OpenML's at 19 MB/s. The parquet's doubles are slightly off the float32 values, so they are rounded back to float32 and printed as UCI does (`%.18e`, CRLF line ends, `Id`, label last as signal/background) | `71f566a2…` |
| `supersymmetry.csv` | UCI 279 `susy.zip`: UCI's rows, order and text (since 2026-10-23; `Id` first, the label last as signal/background), so the last 500,000 rows are the published test set. Until then it was the desktop copy: the same float32 values and labels, but its rows shuffled (no common seed reproduces the order) and its doubles UCI's text read by an unknown parser, 0–6 ulps off (whole file `85ecf105…`). The benchmarks on SUSY before 2026-10-23 used that order | `d152c759…` |
| `supersymmetry_20k.csv` (in `susy/`) | The desktop copy's first 20,000 rows, the sample of the golden trees in `tests/golden/` (`tests/check.sh`). Two files made from the desktop copy carry what is not public: `susy_order.u64` (40 MB, a hash of every row in the desktop's order) and `susy_delta.i8` (90 MB, every value's offset in float64 ulps; 21 MB zstd) | `4563a738…` |

`ecbdl.csv` is ECBDL'14 (protein contact-map prediction, the GECCO 2014 big
data competition) from the ARFF in mordor3's `/home/Datasets/ECBDL` (60.8 GB):
31,992,921 rows, 631 features, label 0/1 (about 2% contacts). The 539 real
attributes become float32; the 92 nominal ones (predicted secondary structure
H/E/C, solvent accessibility 0–4, X where the window runs past the chain) become
integer codes in sorted order. Its 20.2 G values are 65×
HIGGS's (81 GB as float32). Since 2026-10-23 `datasets.toml`'s `ecbdl` is the
competition's split: every training row (`train.csv` is a link to `ecbdl.csv`,
which keeps its own feature names and labels 0/1; `prepare.py` records them in
`meta.json` as `csv_features`/`csv_classes`) and `ecbdl_test.csv` as the test
set. It writes no YaDT files. The CUDA backend needs 8 bytes per value
(one copy of the presorted columns, plus one spare column), about 160 GB for the
full set, so the GPUs get `ecbdl_15m`: the first 15M training rows (9.5 G
values, about 72 GiB of GPU memory; until 2026-10-23 a random 15M). `ecbdl.csv`: 59,533,971,938 bytes, SHA-256
`5bc39aec…` (first build). The pre-converted `.bin` files under
`/home/Datasets/IMM` lack the label and the nominal attributes.

`ecbdl/ecbdl_test.csv` is the competition's own test set, with the labels
published after it closed (2014-07-07): `test_set.arff.xz` from
<http://cruncher.ico2s.org/bdcomp/> (121 MB, SHA-256 `ac26c4cf…`; not kept,
download it again to rebuild). It has 2,897,917 rows
(label 1: 48,637, 1.68%) and the same ARFF header as the training set.
`bench/tools/cluster/ecbdl_test.py` converts it with `make_datasets.py`'s encoding,
taking the nominal codes from the training ARFF's header (checked: it turns the
training ARFF's first 1,000 rows into `ecbdl.csv`'s exact bytes). The result has
5,423,008,790 bytes, SHA-256 `3d838532…`, and the same header as `ecbdl.csv`. To rebuild it:
`xz -dk test_set.arff.xz`, then `bench/tools/.venv/bin/python -I
bench/tools/cluster/ecbdl_test.py /home/Datasets/ECBDL/training_set.arff
test_set.arff datasets/ecbdl/ecbdl_test.csv` on a compute node. It is the test set of `ecbdl` and `ecbdl_15m`.

The **chess** sets are a 3×3 checkerboard: x and y uniform on a grid of 32,768
values in [0, 3] (3k/32767 for k = 0..32767 to six decimals, a C `rand()` with
`RAND_MAX` 32767; both 0 and 3 occur, no inner square boundary does), the class
alternating over the nine unit squares (`B` on 5 of them, 55.5% of the rows), no
noise; a tree of 9 leaves and depth 4 is exact. They came as C4.5 files
(`.names`, `.data`, `.test`) in mordor3's `~/chess`, not public:
`chess3x3x001M`, `010M`, `100M` and `001MM` (1M, 10M, 100M and 1000M rows).
`make_datasets.py` turned them into `datasets/chess/chess_*.csv` and `chess_*_test.csv`
(the class without C4.5's closing period; the test files are deleted since
2026-11-13: synthetic data needs no test set, and the accuracies were 100% or close). The sources were uneven: 10M and up
had CRLF line ends, 100M ended with DOS's Ctrl-Z (byte 0x1a, which ./tree cannot
parse), and their shared test file spaced its fields (`0.182, 0.025, B.`). The
sizes nest: 1M is the first million rows of 10M, 10M the first 10M of 100M, and
**1000M is the 100M file ten times over** (with its Ctrl-Z after each copy), so
it has only 100M distinct rows. 1M and 1000M share one test file (1,000 rows,
the generator's), 10M and 100M another (4,500 rows on a grid of 3 decimals).
The originals were deleted after the conversion (2026-10-19): the CSVs are the
only copies.

Since 2026-10-22 the CSVs are in ./tree's format, the bytes `prepare.py` writes
as `train.csv` (header `"f0","f1","class"`, classes `c0` = A and `c1` = B,
values as float32's shortest text), so `prepare.py` links a set's `train.csv` to
its CSV when the set takes all of the CSV's rows, instead of a second copy (the
sets prepared before keep `x`, `y`, `A`, `B` in `meta.json`). `make_datasets.py` also **generates chess_2b** (2,000,000,000
rows; ./tree's limit for two classes is 2^31): the 100M rows of `chess_100m`,
then 1.9G rows drawn the same way (k uniform on the grid, numpy's
`default_rng([20261022, chunk])` per 10M rows), after checking that every row of
`chess_100m` is on the grid and follows the squares' rule. So `chess_2b.csv`
begins with `chess_100m.csv`, which begins with `chess_10m.csv` and
`chess_1m.csv` (checked byte for byte on 2026-11-13): since then 1M, 10M, 50M,
100M and 500M are `prefix_of` sets of `chess_2b` in `datasets.toml`, and their
own CSVs are deleted (`chess_100m.csv` stays until the A/B kits of 2026-11
that run binaries without `--rows` are done). No chess set has a test set or
YaDT files.
CSVs: about 20.8 bytes per row, 20.8 GB for 1000M, 41.6 GB for 2b (generated in 164 s on dell1).
