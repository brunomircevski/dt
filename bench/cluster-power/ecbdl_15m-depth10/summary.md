### CART (gini), ECBDL'14 15M, depth ≤ 10, no pruning

| Implementation | Node | runs × trees | t per tree | mean P | P above idle | peak P | E per tree | E above idle | E without the unused GPUs | split of E |
|---|---|---|---|---|---|---|---|---|---|---|
| Serial-Simple | epyc | 10 × 1 | 2,298 s ± 0.4% | 263 W | 130 W | 293 W | 605 kJ ± 0.4% | 298 kJ | – | CPU socket 0 213 kJ, CPU socket 1 172 kJ, Rest of the server 220 kJ |
| Serial-Opt | epyc | 10 × 1 | 147 s ± 0.3% | 267 W | 134 W | 299 W | 39.2 kJ ± 0.7% | 19.6 kJ | – | CPU socket 0 14.1 kJ, CPU socket 1 11 kJ, Rest of the server 14.2 kJ |
| Multicore | epyc | 3 × 28 | 4.56 s ± 0.3% | 598 W | 463 W | 695 W | 2.73 kJ ± 0.3% | 2.11 kJ | – | CPU socket 0 973 J, CPU socket 1 914 J, Rest of the server 842 J |
| Serial-Simple | hopper | 10 × 1 | 2,550 s ± 0.1% | 541 W | 137 W | 554 W | 1.38 MJ ± 0.1% | 350 kJ | 862 kJ (-37.4%) | CPU socket 0 344 kJ, CPU socket 1 264 kJ, Memory 98.3 kJ, Unused GPUs 516 kJ, Rest of the server 156 kJ |
| Serial-Opt | hopper | 10 × 1 | 251 s ± 0.7% | 540 W | 136 W | 556 W | 136 kJ ± 0.7% | 34.2 kJ | 84.8 kJ (-37.5%) | CPU socket 0 33.4 kJ, CPU socket 1 25.8 kJ, Memory 10.2 kJ, Unused GPUs 50.9 kJ, Rest of the server 15.4 kJ |
| Multicore | hopper | 3 × 15 | 9.13 s ± 0.3% | 909 W | 505 W | 959 W | 8.3 kJ ± 0.2% | 4.61 kJ | 6.45 kJ (-22.3%) | CPU socket 0 2.45 kJ, CPU socket 1 2.36 kJ, Memory 1 kJ, Unused GPUs 1.85 kJ, Rest of the server 643 J |
| GPU | hopper | 3 × 45 | 2.8 s ± 1.6% | 707 W | 305 W | 844 W | 1.98 kJ ± 0.9% | 855 J | 1.55 kJ (-21.7%) | CPU socket 0 281 J, CPU socket 1 285 J, Memory 142 J, GPU in use 676 J, Unused GPUs 430 J, Rest of the server 167 J |
| Hybrid | hopper | 3 × 41 | 2.92 s ± 0.3% | 714 W | 309 W | 813 W | 2.09 kJ ± 0.3% | 904 J | 1.64 kJ (-21.6%) | CPU socket 0 319 J, CPU socket 1 311 J, Memory 151 J, GPU in use 679 J, Unused GPUs 450 J, Rest of the server 176 J |

### C4.5 (gain ratio), ECBDL'14 15M, depth ≤ 10, no pruning

| Implementation | Node | runs × trees | t per tree | mean P | P above idle | peak P | E per tree | E above idle | E without the unused GPUs | split of E |
|---|---|---|---|---|---|---|---|---|---|---|
| Serial-Simple | epyc | 10 × 1 | 2,599 s ± 0.2% | 263 W | 129 W | 291 W | 684 kJ ± 0.2% | 336 kJ | – | CPU socket 0 241 kJ, CPU socket 1 194 kJ, Rest of the server 249 kJ |
| Serial-Opt | epyc | 10 × 1 | 150 s ± 0.5% | 267 W | 133 W | 297 W | 40.1 kJ ± 0.8% | 20.1 kJ | – | CPU socket 0 14.4 kJ, CPU socket 1 11.2 kJ, Rest of the server 14.5 kJ |
| Multicore | epyc | 3 × 26 | 4.79 s ± 0.2% | 597 W | 463 W | 691 W | 2.86 kJ ± 0.6% | 2.22 kJ | – | CPU socket 0 1.01 kJ, CPU socket 1 972 J, Rest of the server 884 J |
| Serial-Simple | hopper | 10 × 1 | 2,785 s ± 0.1% | 541 W | 137 W | 555 W | 1.51 MJ ± 0.1% | 382 kJ | 941 kJ (-37.5%) | CPU socket 0 376 kJ, CPU socket 1 288 kJ, Memory 107 kJ, Unused GPUs 564 kJ, Rest of the server 170 kJ |
| Serial-Opt | hopper | 10 × 1 | 259 s ± 0.9% | 540 W | 136 W | 552 W | 140 kJ ± 0.9% | 35.3 kJ | 87.5 kJ (-37.5%) | CPU socket 0 34.5 kJ, CPU socket 1 26.6 kJ, Memory 10.5 kJ, Unused GPUs 52.5 kJ, Rest of the server 15.8 kJ |
| Multicore | hopper | 3 × 13 | 10.1 s ± 0.3% | 901 W | 496 W | 952 W | 9.13 kJ ± 0.2% | 5.03 kJ | 7.07 kJ (-22.5%) | CPU socket 0 2.69 kJ, CPU socket 1 2.57 kJ, Memory 1.11 kJ, Unused GPUs 2.05 kJ, Rest of the server 712 J |
| GPU | hopper | 3 × 44 | 2.84 s ± 1.2% | 714 W | 311 W | 855 W | 2.03 kJ ± 0.9% | 884 J | 1.59 kJ (-21.6%) | CPU socket 0 298 J, CPU socket 1 287 J, Memory 145 J, GPU in use 691 J, Unused GPUs 437 J, Rest of the server 169 J |
| Hybrid | hopper | 3 × 41 | 2.93 s ± 0.2% | 715 W | 310 W | 814 W | 2.1 kJ ± 0.3% | 911 J | 1.65 kJ (-21.5%) | CPU socket 0 318 J, CPU socket 1 310 J, Memory 149 J, GPU in use 692 J, Unused GPUs 451 J, Rest of the server 177 J |

### The meter model

One linear model per server, fitted across every reading of that node's jobs: reading(t) = mean over [t − D − W, t − D] of a + G_idle + b × CPU + GPU, where CPU = RAPL packages + DRAM (W), GPU = the NVML power of the GPU in use (W, counted once) and G_idle = the mean NVML power of the node's other GPUs over the job (measured, not fitted; none on epyc). Halves: the same pooled fit on the first and second halves of the server's chronological readings.

| Node | job | meter | refresh | readings | D | W | model | first half | second half | rms | idle: model / meter |
|---|---|---|---|---|---|---|---|---|---|---|---|
| epyc1 | 528 | sys_W | 6.3 s | 893 | 1.5 s | 2 s | 35 W + 1.36·CPU | 32 W + 1.36·CPU | 36 W + 1.37·CPU | 14.0 W | 134 / 119 W |
| epyc1 | 560 | sys_W | 6.3 s | 1248 | 1.4 s | 2.5 s | 35 W + 1.36·CPU | 32 W + 1.36·CPU | 36 W + 1.37·CPU | 8.0 W | 133 / 132 W |
| epyc1 | 657 | sys_W | 6.3 s | 2755 | 1.5 s | 2 s | 35 W + 1.36·CPU | 32 W + 1.36·CPU | 36 W + 1.37·CPU | 4.9 W | 134 / 137 W |
| hopper | 559 | sys_W | 1.0 s | 9782 | 0.5 s | 1 s | 54 W + 154 W + 1.03·CPU + GPU | 56 W + 154 W + 1.02·CPU + GPU | 53 W + 154 W + 1.03·CPU + GPU | 14.1 W | 405 / 404 W |
| hopper | 562 | sys_W | 1.0 s | 9540 | 0.5 s | 1 s | 54 W + 154 W + 1.03·CPU + GPU | 56 W + 154 W + 1.02·CPU + GPU | 53 W + 154 W + 1.03·CPU + GPU | 2.8 W | 403 / 404 W |
| hopper | 616 | sys_W | 1.0 s | 21160 | 0.5 s | 1 s | 54 W + 154 W + 1.03·CPU + GPU | 56 W + 154 W + 1.02·CPU + GPU | 53 W + 154 W + 1.03·CPU + GPU | 2.2 W | 403 / 403 W |
| hopper | 793 | sys_W | 1.0 s | 4897 | 0.4 s | 1.25 s | 54 W + 154 W + 1.03·CPU + GPU | 56 W + 154 W + 1.02·CPU + GPU | 53 W + 154 W + 1.03·CPU + GPU | 15.2 W | 402 / 401 W |
| hopper | 954 | sys_W | 1.0 s | 2926 | 0.3 s | 1.25 s | 54 W + 154 W + 1.03·CPU + GPU | 56 W + 154 W + 1.02·CPU + GPU | 53 W + 154 W + 1.03·CPU + GPU | 14.6 W | 405 / 405 W |

### PSU energy: the model against the meter

E per tree from the model (used everywhere above) against: the model with each half's coefficients; the model fitted without any reading of this case's processes (held out: a load the model has not seen) and those held-out readings' mean residual ± its standard error; the meter's own readings over the same windows (held, shifted by D + W/2), which is exact only for windows much longer than the meter's refresh; and the mean residual (reading − model) of the readings whose averaging window lies inside the training windows, ± its standard error, relative to the mean power.

| Implementation | Node | Algorithm | E per tree (model) | halves | held out | held-out readings: mean residual | meter | readings inside | mean residual inside |
|---|---|---|---|---|---|---|---|---|---|
| Serial-Simple | epyc | CART | 605 kJ | -1.0% / +1.0% | -0.3% | 1697: +2.6 ± 0.1 W | 609 kJ (+0.7%) | 1633 | +1.8 ± 0.1 W (+0.7%) |
| Serial-Simple | epyc | C4.5 | 684 kJ | -1.0% / +1.0% | -0.4% | 1907: +2.8 ± 0.1 W | 688 kJ (+0.7%) | 1856 | +1.7 ± 0.1 W (+0.7%) |
| Serial-Opt | epyc | CART | 39.2 kJ | -0.9% / +1.0% | +0.0% | 250: -2.5 ± 0.5 W | 39 kJ (-0.6%) | 184 | -1.5 ± 0.3 W (-0.5%) |
| Serial-Opt | epyc | C4.5 | 40.1 kJ | -0.9% / +1.0% | +0.0% | 217: -2.5 ± 0.6 W | 39.9 kJ (-0.6%) | 162 | -1.8 ± 0.3 W (-0.7%) |
| Multicore | epyc | CART | 2.73 kJ | -0.4% / +0.8% | -0.3% | 84: +4.6 ± 2.6 W | 2.68 kJ (-1.7%) | 34 | -3.8 ± 1.8 W (-0.6%) |
| Multicore | epyc | C4.5 | 2.86 kJ | -0.4% / +0.8% | +0.0% | 81: +0.3 ± 1.3 W | 2.79 kJ (-2.6%) | 35 | -4.4 ± 2.0 W (-0.7%) |
| Serial-Simple | hopper | CART | 1.38 MJ | -0.1% / +0.0% | +0.1% | 13782: -1.4 ± 0.0 W | 1.38 MJ (-0.2%) | 13342 | -1.2 ± 0.0 W (-0.2%) |
| Serial-Simple | hopper | C4.5 | 1.51 MJ | -0.1% / +0.0% | +0.1% | 14678: -1.1 ± 0.0 W | 1.5 MJ (-0.2%) | 14240 | -1.0 ± 0.0 W (-0.2%) |
| Serial-Opt | hopper | CART | 136 kJ | -0.1% / +0.0% | +0.0% | 1748: -0.4 ± 0.1 W | 135 kJ (-0.4%) | 1303 | -1.8 ± 0.1 W (-0.3%) |
| Serial-Opt | hopper | C4.5 | 140 kJ | -0.1% / +0.0% | +0.0% | 1797: -0.6 ± 0.1 W | 139 kJ (-0.4%) | 1367 | -1.9 ± 0.1 W (-0.3%) |
| Multicore | hopper | CART | 8.3 kJ | -0.4% / +0.2% | -0.1% | 454: -0.0 ± 0.8 W | 8.21 kJ (-1.1%) | 339 | -2.0 ± 0.5 W (-0.2%) |
| Multicore | hopper | C4.5 | 9.13 kJ | -0.4% / +0.2% | -0.1% | 451: +1.0 ± 0.7 W | 9.05 kJ (-0.9%) | 338 | -1.4 ± 0.5 W (-0.2%) |
| GPU | hopper | CART | 1.98 kJ | -0.0% / +0.0% | -0.0% | 886: -0.0 ± 0.6 W | 1.96 kJ (-1.1%) | 212 | -1.9 ± 0.6 W (-0.3%) |
| GPU | hopper | C4.5 | 2.03 kJ | -0.0% / +0.0% | -0.0% | 867: +1.5 ± 0.6 W | 2.02 kJ (-0.5%) | 220 | +0.4 ± 0.7 W (+0.1%) |
| Hybrid | hopper | CART | 2.09 kJ | -0.0% / +0.0% | -0.0% | 808: -0.3 ± 0.7 W | 2.04 kJ (-2.2%) | 217 | +2.6 ± 1.0 W (+0.4%) |
| Hybrid | hopper | C4.5 | 2.1 kJ | -0.0% / +0.0% | -0.0% | 826: +0.9 ± 0.7 W | 2.06 kJ (-1.6%) | 230 | +3.1 ± 0.8 W (+0.4%) |

### Time check

Time per tree (./tree's train time) against the first tree of each process and the time benchmark (cluster-ecbdl, ecbdl_15m, cart_depth10 and c45_depth10_unpruned). Flagged (!) above 3%.

| Implementation | Node | Algorithm | t per tree | first tree | time benchmark |
|---|---|---|---|---|---|
| Serial-Simple | epyc | CART | 2,298 s | 2,298 s (+0.0%) | 2,316 s (-0.8%) |
| Serial-Simple | epyc | C4.5 | 2,599 s | 2,599 s (+0.0%) | 2,628 s (-1.1%) |
| Serial-Opt | epyc | CART | 147 s | 147 s (+0.0%) | 148 s (-1.0%) |
| Serial-Opt | epyc | C4.5 | 150 s | 150 s (+0.0%) | 149 s (+1.2%) |
| Multicore | epyc | CART | 4.56 s | 4.5 s (+1.5%) | 4.47 s (+2.2%) |
| Multicore | epyc | C4.5 | 4.79 s | 4.82 s (-0.6%) | 4.73 s (+1.2%) |
| Serial-Simple | hopper | CART | 2,550 s | 2,550 s (+0.0%) | – |
| Serial-Simple | hopper | C4.5 | 2,785 s | 2,785 s (+0.0%) | – |
| Serial-Opt | hopper | CART | 251 s | 251 s (+0.0%) | – |
| Serial-Opt | hopper | C4.5 | 259 s | 259 s (+0.0%) | – |
| Multicore | hopper | CART | 9.13 s | 9.35 s (-2.4%) | – |
| Multicore | hopper | C4.5 | 10.1 s | 10.3 s (-2.0%) | – |
| GPU | hopper | CART | 2.8 s | 2.64 s (+6.2%) ! | 2.83 s (-1.1%) |
| GPU | hopper | C4.5 | 2.84 s | 2.9 s (-2.2%) | 2.86 s (-0.7%) |
| Hybrid | hopper | CART | 2.92 s | 2.94 s (-0.6%) | 2.94 s (-0.5%) |
| Hybrid | hopper | C4.5 | 2.93 s | 2.97 s (-1.1%) | 2.97 s (-1.2%) |

### Warm-up check

GPU and Hybrid, CART, one process per warm-up (--repeat-warmup S: each tree's child keeps its CPU threads busy S s before its timer). Mean of trees 1–2 and of the rest.

| Node | Implementation | warm-up | trees | trees 1–2 | trees 3– | slowest |
|---|---|---|---|---|---|---|
| hopper | GPU | 0 s | 20 | 2.936 s | 2.868 s | 2.989 s |
| hopper | GPU | 2 s | 20 | 2.869 s | 2.818 s | 2.889 s |
| hopper | GPU | 5 s | 20 | 2.539 s | 2.539 s | 2.590 s |
| hopper | GPU | 15 s | 20 | 2.542 s | 2.567 s | 2.669 s |
| hopper | Hybrid | 0 s | 20 | 3.077 s | 3.017 s | 3.126 s |
| hopper | Hybrid | 2 s | 20 | 2.948 s | 2.927 s | 3.018 s |
| hopper | Hybrid | 5 s | 20 | 2.650 s | 2.635 s | 2.727 s |
| hopper | Hybrid | 15 s | 20 | 2.716 s | 2.646 s | 2.849 s |
