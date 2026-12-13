# Proposal 14: socket-affine column slots and a NUMA-aware pool (December 2026)

`--parallel` on the two-socket CPU nodes (epyc: 2x EPYC 9255, one NUMA node per
socket; dell2-4: 2x Xeon Gold 6542Y, sub-NUMA clustering, two nodes per socket).
Branch `t3/proposal-14-socket-affine-numa`, measured build 45232f6d21c4 against
`ref` (main 8060d41b). **Every tree is the same as ref's** and peak RSS does not
change. Trees are 2–36% faster on both nodes, with no case slower.

## The premise (gate, jobs 613/614)

* ref's pool threads are not pinned, and `work_`'s pages go wherever the thread
  that touches them first runs. Raw training values on epyc: 89% on node 0 (the
  loader); `numa_balancing` is 1 on both nodes.
* `numactl --interleave=all` is no faster (+0–5%; chess 500M on dell +27%).
* Upper bound: 24 threads on one socket with only local memory are 53–78%
  slower than 48 unpinned threads on epyc (dell 25–59%). Two sockets each
  working on their own share would then take half of that: 11–24% (epyc) and
  23–35% (dell) faster than today. That left room to try the change.

## What changed

* `ThreadPool(…, numa)` (only for `--parallel`; `DT_NUMA=0` turns it off,
  `DT_NUMA=node` makes each NUMA node a domain instead of each socket): threads are
  split over the sockets in proportion to their CPUs and pinned to their
  socket's CPUs (the calling thread as thread 0). Each socket has its own queue
  for helpers. `parallelForDomains(count, domainOf, body)` runs item i on
  domain domainOf(i)'s threads. Once a domain runs out of items, its threads
  take other domains' items (the caller always does, so no one waits for an
  item that has not started). `processCpus()` keeps the process's CPU mask from
  before pinning, for forked `--repeat` children and `threadCount()`.
* Slot s belongs to domain `s % domains`. The presort writes column f
  (`chunks == 1`) or all its chunks and buckets (`chunks > 1`, if
  features >= 2 x domains) on f's domain, so its pages are local there. The
  spare slots are first written by out-of-place partitions on their domain.
* Big nodes' out-of-place partitions (`partition()`, with the fused sweeps)
  keep one free-slot list per domain. A column moves into a free slot of its
  own domain, and its domain's threads move it. If its domain has no slot that
  is free now and another domain has one, it moves there instead (without
  this, SUSY's 18 columns waited for one another: +5–38%). The wide nodes'
  feature sweeps run on the domain of each column's slot.
* Small depth-first subtrees, the blocked partition (few columns) and the
  chunked sweeps are unchanged (global queue, any thread).

Tried on the way: a domain per NUMA node on dell (4 domains of 12 threads):
SUSY C4.5 9–15% slower than ref (more idle time: a node's items waited for
their domain's busy threads), ECBDL 15M CART −8% against −12% per socket
(job 665). Per socket is the default.

## Tree identity

`ab.sh` hashed every run's `--dump`. The same SHA-256 for ref and new in every
run of: SUSY, HIGGS, ECBDL'14 15M, SOREL 4M, MNIST8M, chess 100M and 500M ×
CART and C4.5 × depth 10 and unlimited (unpruned), on epyc2 and dell2; full
ECBDL'14 CART and C4.5 depth 10 (epyc2). `tests/check.sh` passes with
`tree_cpu` (epyc2, dell2) and with `tree` on ampere (job 726). Pruning is not
affected (it runs after the build on the same tree).

## Timing

Train ms (presort + build), medians; 48 threads, whole node, ref and new
interleaved, order reversed every round. Depth 10: 5 rounds × 2 trees (10
runs); unlimited: 3 rounds × 1 tree. Jobs 674 (epyc2), 675 (dell2), 710
(epyc2, full ECBDL'14, 3 runs). Spread is min–max.

| case | epyc ref | epyc new | Δ | dell ref | dell new | Δ |
|---|--:|--:|--:|--:|--:|--:|
| SUSY CART d10 | 128 [122–143] | 125 [121–128] | −2.1% | 218 [208–238] | 205 [192–219] | −5.8% |
| SUSY C4.5 d10 | 137 [133–147] | 135 [132–139] | −1.8% | 263 [256–270] | 256 [239–264] | −2.9% |
| HIGGS CART d10 | 300 [294–320] | 295 [289–303] | −1.8% | 596 [574–624] | 554 [544–572] | −7.1% |
| HIGGS C4.5 d10 | 335 [329–354] | 329 [325–335] | −1.8% | 719 [698–748] | 691 [672–711] | −3.9% |
| ECBDL 15M CART d10 | 4456 [4418–4600] | 3981 [3962–4043] | −10.7% | 11249 [10879–11432] | 9551 [9370–9840] | −15.1% |
| ECBDL 15M C4.5 d10 | 4702 [4615–4731] | 4274 [4241–4360] | −9.1% | 13320 [13040–13486] | 11177 [10885–11519] | −16.1% |
| SOREL 4M CART d10 | 4997 [4938–5042] | 4539 [4506–4585] | −9.2% | 11613 [11460–11897] | 10531 [10164–10802] | −9.3% |
| SOREL 4M C4.5 d10 | 4965 [4845–5082] | 4617 [4558–4677] | −7.0% | 13047 [12711–13584] | 11618 [11387–11840] | −10.9% |
| MNIST8M CART d10 | 3119 [3083–3213] | 2968 [2947–3041] | −4.8% | 7531 [7380–7681] | 6756 [6579–6913] | −10.3% |
| MNIST8M C4.5 d10 | 3305 [3261–3364] | 3100 [3064–3126] | −6.2% | 8455 [8364–8739] | 7676 [7382–7924] | −9.2% |
| chess 100M CART d10 | 129 [117–207] | 120 [116–125] | −6.4% | 352 [338–529] | 319 [310–327] | −9.4% |
| chess 100M C4.5 d10 | 174 [135–241] | 150 [131–170] | −13.5% | 416 [371–468] | 376 [352–406] | −9.7% |
| chess 500M CART d10 | 796 [762–897] | 762 [748–801] | −4.3% | 2079 [1993–2231] | 1867 [1835–1895] | −10.2% |
| chess 500M C4.5 d10 | 998 [835–1154] | 922 [821–1078] | −7.6% | 2344 [2052–2579] | 2178 [2036–2364] | −7.1% |
| ECBDL full CART d10 | 9291 [9278–9440] | 8536 [8478–8601] | −8.1% | | | |
| ECBDL full C4.5 d10 | 9793 [9761–10155] | 9163 [9130–9187] | −6.4% | | | |
| SUSY CART none | 361 [324–377] | 288 [274–292] | −20.3% | 451 [436–500] | 401 [398–500] | −11.0% |
| SUSY C4.5 none | 371 [288–396] | 271 [258–291] | −26.9% | 536 [436–610] | 475 [433–480] | −11.4% |
| HIGGS CART none | 886 [843–949] | 805 [804–814] | −9.2% | 1370 [1319–1425] | 1256 [1195–1345] | −8.4% |
| HIGGS C4.5 none | 969 [963–1012] | 901 [887–904] | −7.1% | 1670 [1536–1708] | 1520 [1449–1562] | −8.9% |
| ECBDL 15M CART none | 22793 [22790–23176] | 21117 [21092–21120] | −7.4% | 57146 [55507–57167] | 51810 [51610–52654] | −9.3% |
| ECBDL 15M C4.5 none | 43364 [43327–43492] | 38546 [38522–38661] | −11.1% | 107688 [106628–109043] | 92710 [92594–92924] | −13.9% |
| SOREL 4M CART none | 47480 [47403–47768] | 42921 [42851–42957] | −9.6% | 118180 [117755–118204] | 106628 [102750–108012] | −9.8% |
| SOREL 4M C4.5 none | 109443 [109141–109839] | 95671 [95665–95710] | −12.6% | 272904 [269813–273550] | 232236 [228857–236519] | −14.9% |
| MNIST8M CART none | 15372 [14737–15734] | 14074 [14046–14085] | −8.4% | 33140 [32285–33272] | 29750 [29728–29948] | −10.2% |
| MNIST8M C4.5 none | 18307 [17376–18516] | 16920 [16859–17002] | −7.6% | 39318 [39125–40118] | 36040 [35841–36687] | −8.3% |
| chess 100M CART none | 280 [257–350] | 227 [197–234] | −18.8% | 504 [412–511] | 323 [320–355] | −35.8% |
| chess 100M C4.5 none | 275 [189–406] | 238 [150–246] | −13.5% | 613 [519–621] | 394 [359–396] | −35.8% |
| chess 500M CART none | 1020 [961–1179] | 777 [772–803] | −23.8% | 2092 [1942–2112] | 1821 [1799–2026] | −12.9% |
| chess 500M C4.5 none | 1219 [1162–2298] | 856 [845–982] | −29.7% | 2526 [2399–2535] | 2362 [2278–2428] | −6.5% |

Where it comes from (single-tree runs printed by the RSS pass, CART d10): the
presort is faster on epyc (ECBDL 15M 1152 → 869 ms, MNIST8M 816 → 595 ms),
and the build is faster on both nodes (ECBDL 15M epyc 3718 → 3155 ms, dell
8811 → 7564 ms). On SUSY and HIGGS, short runs with `--profile` showed the
same thread-seconds of sweep and partition work in both builds, with less idle
time.

## Memory

Peak RSS (`/usr/bin/time %M`, one tree, no fork), KiB:

| node | case | ref | new |
|---|---|--:|--:|
| epyc2 | ECBDL 15M CART d10 | 116 821 640 | 116 825 208 |
| epyc2 | MNIST8M CART d10 | 77 616 376 | 77 617 580 |
| epyc2 | SOREL 4M CART none | 113 730 588 | 113 689 868 |
| epyc2 | chess 500M C4.5 d10 | 21 344 096 | 21 288 324 |
| epyc2 | ECBDL full CART d10 | 249 133 528 | 249 134 984 |
| dell2 | ECBDL 15M CART d10 | 116 823 792 | 116 823 460 |
| dell2 | MNIST8M CART d10 | 77 615 976 | 77 617 616 |
| dell2 | SOREL 4M CART none | 113 664 004 | 113 698 448 |
| dell2 | chess 500M C4.5 d10 | 21 280 240 | 21 298 300 |

The same within 0.3%.

## Verdict

Merge. Same trees, same memory, and faster on every measured case on both
CPU nodes. The gain is largest on the wide sets (ECBDL, SOREL: 7–16%) and on
chess at full depth (up to 36%). About 300 lines in `thread_pool.*`, `presort.cpp`
and `cpu_builder.cpp`. The GPU backends' pool is unchanged (`numa` is off
there).

Caveats: dell1 (1 TB, twice the memory channels) was not measured. The epyc
numbers come from epyc2 and the dell numbers from dell2, each in one job.
Single-tree SUSY runs spread ±15% from job to job, so the SUSY rows rely on
the 10-run medians above. Raw data: `docs/experiments/data/p14/` (`times.csv`
per job, `rss.txt`, `summ.py`).
