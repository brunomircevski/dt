### CART (gini), ECBDL'14 15M, depth ≤ 10, no pruning

| Implementation | Node | runs × trees | t per tree | mean P | P above idle | peak P | E per tree | E above idle | E without the unused GPUs | split of E |
|---|---|---|---|---|---|---|---|---|---|---|
| Serial-Simple | epyc | 10 × 1 | 2,298 s ± 0.4% | 263 W | 130 W | 293 W | 605 kJ ± 0.4% | 299 kJ | – | CPU socket 0 213 kJ, CPU socket 1 172 kJ, Rest of the server 220 kJ |
| Serial-Opt | epyc | 10 × 1 | 147 s ± 0.1% | 267 W | 134 W | 297 W | 39.2 kJ ± 0.5% | 19.7 kJ | – | CPU socket 0 14.1 kJ, CPU socket 1 10.9 kJ, Rest of the server 14.2 kJ |
| Multicore | epyc | 3 × 33 | 3.91 s ± 0.1% | 597 W | 464 W | 685 W | 2.33 kJ ± 0.4% | 1.82 kJ | – | CPU socket 0 821 J, CPU socket 1 789 J, Rest of the server 724 J |
| Serial-Simple | hopper | 10 × 1 | 2,550 s ± 0.1% | 541 W | 137 W | 554 W | 1.38 MJ ± 0.1% | 350 kJ | 988 kJ (-28.4%) | CPU socket 0 344 kJ, CPU socket 1 264 kJ, Memory 98.3 kJ, Unused GPUs 516 kJ, Rest of the server 157 kJ |
| Serial-Opt | hopper | 10 × 1 | 252 s ± 0.3% | 541 W | 138 W | 550 W | 136 kJ ± 0.3% | 34.9 kJ | 97.6 kJ (-28.5%) | CPU socket 0 33.6 kJ, CPU socket 1 25.9 kJ, Memory 10.2 kJ, Unused GPUs 51.2 kJ, Rest of the server 15.5 kJ |
| Multicore | hopper | 3 × 16 | 8.27 s ± 0.3% | 905 W | 503 W | 948 W | 7.49 kJ ± 0.3% | 4.16 kJ | 6.22 kJ (-17.0%) | CPU socket 0 2.22 kJ, CPU socket 1 2.14 kJ, Memory 864 J, Unused GPUs 1.68 kJ, Rest of the server 586 J |
| GPU | hopper | 3 × 54 | 2.21 s ± 2.0% | 738 W | 335 W | 863 W | 1.63 kJ ± 1.4% | 740 J | 1.29 kJ (-20.9%) | CPU socket 0 238 J, CPU socket 1 239 J, Memory 121 J, GPU in use 557 J, Unused GPUs 341 J, Rest of the server 134 J |
| Hybrid | hopper | 3 × 55 | 2.21 s ± 2.7% | 755 W | 352 W | 867 W | 1.67 kJ ± 1.8% | 777 J | 1.33 kJ (-20.5%) | CPU socket 0 255 J, CPU socket 1 253 J, Memory 124 J, GPU in use 559 J, Unused GPUs 341 J, Rest of the server 135 J |

### C4.5 (gain ratio), ECBDL'14 15M, depth ≤ 10, no pruning

| Implementation | Node | runs × trees | t per tree | mean P | P above idle | peak P | E per tree | E above idle | E without the unused GPUs | split of E |
|---|---|---|---|---|---|---|---|---|---|---|
| Serial-Simple | epyc | 10 × 1 | 2,599 s ± 0.2% | 263 W | 130 W | 291 W | 684 kJ ± 0.2% | 338 kJ | – | CPU socket 0 241 kJ, CPU socket 1 194 kJ, Rest of the server 249 kJ |
| Serial-Opt | epyc | 10 × 1 | 144 s ± 0.2% | 267 W | 135 W | 296 W | 38.5 kJ ± 0.4% | 19.4 kJ | – | CPU socket 0 13.8 kJ, CPU socket 1 10.7 kJ, Rest of the server 13.9 kJ |
| Multicore | epyc | 3 × 33 | 3.78 s ± 0.0% | 593 W | 461 W | 687 W | 2.24 kJ ± 0.1% | 1.74 kJ | – | CPU socket 0 789 J, CPU socket 1 758 J, Rest of the server 697 J |
| Serial-Simple | hopper | 10 × 1 | 2,785 s ± 0.1% | 541 W | 137 W | 555 W | 1.51 MJ ± 0.1% | 382 kJ | 1.08 MJ (-28.4%) | CPU socket 0 376 kJ, CPU socket 1 288 kJ, Memory 107 kJ, Unused GPUs 564 kJ, Rest of the server 171 kJ |
| Serial-Opt | hopper | 10 × 1 | 250 s ± 0.6% | 541 W | 138 W | 550 W | 135 kJ ± 0.7% | 34.6 kJ | 96.8 kJ (-28.5%) | CPU socket 0 33.3 kJ, CPU socket 1 25.7 kJ, Memory 10.2 kJ, Unused GPUs 50.7 kJ, Rest of the server 15.4 kJ |
| Multicore | hopper | 3 × 16 | 8.13 s ± 0.4% | 905 W | 502 W | 954 W | 7.36 kJ ± 0.3% | 4.08 kJ | 6.1 kJ (-17.0%) | CPU socket 0 2.18 kJ, CPU socket 1 2.1 kJ, Memory 849 J, Unused GPUs 1.65 kJ, Rest of the server 575 J |
| GPU | hopper | 3 × 50 | 2.59 s ± 2.1% | 722 W | 320 W | 876 W | 1.87 kJ ± 1.4% | 829 J | 1.47 kJ (-21.3%) | CPU socket 0 272 J, CPU socket 1 269 J, Memory 135 J, GPU in use 641 J, Unused GPUs 400 J, Rest of the server 157 J |
| Hybrid | hopper | 3 × 49 | 2.53 s ± 0.3% | 744 W | 341 W | 927 W | 1.88 kJ ± 0.5% | 861 J | 1.49 kJ (-20.7%) | CPU socket 0 288 J, CPU socket 1 279 J, Memory 134 J, GPU in use 633 J, Unused GPUs 389 J, Rest of the server 156 J |

### The meter model

One linear model per server, fitted across every reading of that node's jobs: reading(t) = mean over [t − D − W, t − D] of a + G_idle + b × CPU + GPU, where CPU = RAPL packages + DRAM (W), GPU = the NVML power of the GPU in use (W, counted once) and G_idle = the mean NVML power of the node's other GPUs over the job (measured, not fitted; none on epyc). Halves: the same pooled fit on the first and second halves of the server's chronological readings.

| Node | job | meter | refresh | readings | D | W | model | first half | second half | rms | idle: model / meter |
|---|---|---|---|---|---|---|---|---|---|---|---|
| epyc1 | 528 | sys_W | 6.3 s | 893 | 1.5 s | 2 s | 34 W + 1.37·CPU | 34 W + 1.36·CPU | 35 W + 1.37·CPU | 13.9 W | 134 / 119 W |
| epyc1 | 560 | sys_W | 6.3 s | 1248 | 1.4 s | 2.5 s | 34 W + 1.37·CPU | 34 W + 1.36·CPU | 35 W + 1.37·CPU | 8.0 W | 133 / 132 W |
| epyc1 | 1090 | sys_W | 6.3 s | 932 | 1.5 s | 2.5 s | 34 W + 1.37·CPU | 34 W + 1.36·CPU | 35 W + 1.37·CPU | 14.0 W | 133 / 131 W |
| epyc1 | 657 | sys_W | 6.3 s | 2755 | 1.5 s | 2 s | 34 W + 1.37·CPU | 34 W + 1.36·CPU | 35 W + 1.37·CPU | 5.0 W | 133 / 137 W |
| epyc1 | 22 | sys_W | 6.3 s | 558 | 2.2 s | 1.5 s | 34 W + 1.37·CPU | 34 W + 1.36·CPU | 35 W + 1.37·CPU | 16.7 W | 138 / 143 W |
| hopper | 559 | sys_W | 1.0 s | 9782 | 0.5 s | 1 s | 54 W + 154 W + 1.03·CPU + GPU | 56 W + 154 W + 1.02·CPU + GPU | 55 W + 154 W + 1.03·CPU + GPU | 14.1 W | 405 / 404 W |
| hopper | 562 | sys_W | 1.0 s | 9540 | 0.5 s | 1 s | 54 W + 154 W + 1.03·CPU + GPU | 56 W + 154 W + 1.02·CPU + GPU | 55 W + 154 W + 1.03·CPU + GPU | 3.0 W | 404 / 404 W |
| hopper | 1075 | sys_W | 1.0 s | 11617 | 0.5 s | 1 s | 54 W + 154 W + 1.03·CPU + GPU | 56 W + 154 W + 1.02·CPU + GPU | 55 W + 154 W + 1.03·CPU + GPU | 12.1 W | 403 / 401 W |
| hopper | 616 | sys_W | 1.0 s | 21160 | 0.5 s | 1 s | 54 W + 154 W + 1.03·CPU + GPU | 56 W + 154 W + 1.02·CPU + GPU | 55 W + 154 W + 1.03·CPU + GPU | 2.5 W | 404 / 403 W |
| hopper | 793 | sys_W | 1.0 s | 4897 | 0.4 s | 1.25 s | 54 W + 154 W + 1.03·CPU + GPU | 56 W + 154 W + 1.02·CPU + GPU | 55 W + 154 W + 1.03·CPU + GPU | 15.2 W | 403 / 401 W |
| hopper | 954 | sys_W | 1.0 s | 2926 | 0.3 s | 1.25 s | 54 W + 154 W + 1.03·CPU + GPU | 56 W + 154 W + 1.02·CPU + GPU | 55 W + 154 W + 1.03·CPU + GPU | 14.6 W | 405 / 405 W |
| hopper | 20 | sys_W | 1.0 s | 5682 | 0.4 s | 1 s | 54 W + 155 W + 1.03·CPU + GPU | 56 W + 155 W + 1.02·CPU + GPU | 55 W + 155 W + 1.03·CPU + GPU | 15.4 W | 404 / 404 W |

### PSU energy: the model against the meter

E per tree from the model (used everywhere above) against: the model with each half's coefficients; the model fitted without any reading of this case's processes (held out: a load the model has not seen) and those held-out readings' mean residual ± its standard error; the meter's own readings over the same windows (held, shifted by D + W/2), which is exact only for windows much longer than the meter's refresh; and the mean residual (reading − model) of the readings whose averaging window lies inside the training windows, ± its standard error, relative to the mean power.

| Implementation | Node | Algorithm | E per tree (model) | halves | held out | held-out readings: mean residual | meter | readings inside | mean residual inside |
|---|---|---|---|---|---|---|---|---|---|
| Serial-Simple | epyc | CART | 605 kJ | -0.3% / +0.3% | -0.2% | 1697: +2.2 ± 0.1 W | 609 kJ (+0.7%) | 1633 | +1.8 ± 0.1 W (+0.7%) |
| Serial-Simple | epyc | C4.5 | 684 kJ | -0.3% / +0.3% | -0.2% | 1907: +2.3 ± 0.1 W | 688 kJ (+0.7%) | 1856 | +1.7 ± 0.1 W (+0.6%) |
| Serial-Opt | epyc | CART | 39.2 kJ | -0.3% / +0.3% | +0.0% | 256: +1.8 ± 0.6 W | 39.5 kJ (+0.9%) | 166 | +1.9 ± 0.4 W (+0.7%) |
| Serial-Opt | epyc | C4.5 | 38.5 kJ | -0.3% / +0.3% | +0.0% | 237: +1.7 ± 0.5 W | 38.9 kJ (+0.9%) | 145 | +2.7 ± 0.4 W (+1.0%) |
| Multicore | epyc | CART | 2.33 kJ | -0.3% / +0.1% | -0.2% | 95: +4.8 ± 1.9 W | 2.3 kJ (-1.6%) | 26 | +2.2 ± 1.9 W (+0.4%) |
| Multicore | epyc | C4.5 | 2.24 kJ | -0.3% / +0.1% | -0.3% | 98: +9.2 ± 1.5 W | 2.23 kJ (-0.8%) | 20 | +6.1 ± 1.4 W (+1.0%) |
| Serial-Simple | hopper | CART | 1.38 MJ | -0.2% / +0.2% | +0.1% | 13782: -1.9 ± 0.0 W | 1.38 MJ (-0.3%) | 13342 | -1.7 ± 0.0 W (-0.3%) |
| Serial-Simple | hopper | C4.5 | 1.51 MJ | -0.2% / +0.2% | +0.1% | 14678: -1.6 ± 0.0 W | 1.5 MJ (-0.3%) | 14240 | -1.4 ± 0.0 W (-0.3%) |
| Serial-Opt | hopper | CART | 136 kJ | -0.2% / +0.2% | +0.0% | 2012: -0.1 ± 0.1 W | 136 kJ (-0.5%) | 1265 | -2.4 ± 0.1 W (-0.5%) |
| Serial-Opt | hopper | C4.5 | 135 kJ | -0.2% / +0.2% | +0.0% | 2018: -0.5 ± 0.1 W | 134 kJ (-0.6%) | 1290 | -3.0 ± 0.1 W (-0.6%) |
| Multicore | hopper | CART | 7.49 kJ | -0.5% / +0.1% | -0.0% | 668: -0.3 ± 0.5 W | 7.38 kJ (-1.4%) | 334 | -5.1 ± 0.7 W (-0.6%) |
| Multicore | hopper | C4.5 | 7.36 kJ | -0.5% / +0.1% | -0.1% | 559: -0.6 ± 0.6 W | 7.25 kJ (-1.4%) | 325 | -4.3 ± 0.6 W (-0.5%) |
| GPU | hopper | CART | 1.63 kJ | -0.1% / +0.1% | -0.0% | 1018: -0.1 ± 0.5 W | 1.6 kJ (-1.8%) | 188 | +0.9 ± 0.9 W (+0.1%) |
| GPU | hopper | C4.5 | 1.87 kJ | -0.1% / +0.1% | -0.0% | 1073: +1.2 ± 0.5 W | 1.85 kJ (-1.2%) | 230 | -0.5 ± 0.8 W (-0.1%) |
| Hybrid | hopper | CART | 1.67 kJ | -0.2% / +0.1% | -0.0% | 1043: -0.2 ± 0.6 W | 1.61 kJ (-3.2%) | 196 | +4.0 ± 0.9 W (+0.5%) |
| Hybrid | hopper | C4.5 | 1.88 kJ | -0.1% / +0.1% | -0.0% | 1039: -1.0 ± 0.6 W | 1.83 kJ (-2.4%) | 223 | +1.9 ± 0.9 W (+0.3%) |

Largest difference over the cases (what a text may quote for the model's agreement):

- mean residual of the readings inside the training windows (reading − model, relative to the mean power): +1.0% (Multicore · epyc, C4.5);
- the meter's own energy against the model's, trees of 7 s or longer: -1.4% (Multicore · hopper, CART); every case: -3.2% (Hybrid · hopper, CART);
- the model fitted without the case's readings: -0.3% (Multicore · epyc, C4.5);
- the model fitted on either half of the readings: -0.5% (Multicore · hopper, CART).

### Time check

Time per tree (./tree's train time) against the first tree of each process and the timing runs the paper's training times come from (`analyze.py` TIME_BENCHES). GPU backends: the host-to-device upload (`setup upload`) of the last tree of each process (./tree prints only that tree's phases) against the timing runs' mean. Last column: the energy per tree at the timing runs' mean time, from a straight line fitted to the energy of every measured tree against its time (E per tree / E without the unused GPUs; in brackets against the measured mean). The paper gives these times and energies. Flagged (!) above 3%.

| Implementation | Node | Algorithm | t per tree | first tree | timing runs | runs | source | upload: last trees / timing runs | E at the timing runs' time |
|---|---|---|---|---|---|---|---|---|---|
| Serial-Simple | epyc | CART | 2,298 s | 2,298 s (+0.0%) | 2,316 s (-0.8%) | 10 | `cluster-ecbdl/simple-epyc-ecbdl_15m` | – | 609 kJ (+0.7%) / 609 kJ (+0.7%) |
| Serial-Simple | epyc | C4.5 | 2,599 s | 2,599 s (+0.0%) | 2,628 s (-1.1%) | 10 | `cluster-ecbdl/simple-epyc-ecbdl_15m` | – | 690 kJ (+0.9%) / 690 kJ (+0.9%) |
| Serial-Opt | epyc | CART | 147 s | 147 s (+0.0%) | 148 s (-0.7%) | 10 | `cluster-final-2026-12/serial-epyc-ecbdl_15m` | – | 39 kJ (-0.5%) / 39 kJ (-0.5%) |
| Serial-Opt | epyc | C4.5 | 144 s | 144 s (+0.0%) | 145 s (-0.6%) | 10 | `cluster-final-2026-12/serial-epyc-ecbdl_15m` | – | 38.5 kJ (-0.1%) / 38.5 kJ (-0.1%) |
| Multicore | epyc | CART | 3.91 s | 3.93 s (-0.5%) | 3.9 s (+0.2%) | 30 | `cluster-ecbdl/cpu-epyc-ecbdl_15m` | – | 2.33 kJ (-0.3%) / 2.33 kJ (-0.3%) |
| Multicore | epyc | C4.5 | 3.78 s | 3.77 s (+0.3%) | 3.78 s (+0.1%) | 30 | `cluster-ecbdl/cpu-epyc-ecbdl_15m` | – | 2.24 kJ (-0.1%) / 2.24 kJ (-0.1%) |
| Serial-Simple | hopper | CART | 2,550 s | 2,550 s (+0.0%) | – | – | – | – | – |
| Serial-Simple | hopper | C4.5 | 2,785 s | 2,785 s (+0.0%) | – | – | – | – | – |
| Serial-Opt | hopper | CART | 252 s | 252 s (+0.0%) | – | – | – | – | – |
| Serial-Opt | hopper | C4.5 | 250 s | 250 s (+0.0%) | – | – | – | – | – |
| Multicore | hopper | CART | 8.27 s | 8.47 s (-2.4%) | – | – | – | – | – |
| Multicore | hopper | C4.5 | 8.13 s | 8.32 s (-2.2%) | – | – | – | – | – |
| GPU | hopper | CART | 2.21 s | 2.03 s (+8.7%) ! | 2.05 s (+7.8%) ! | 30 | `cluster-final-2026-12/vs-hopper-ecbdl_15m` | 0.87 s / 0.79 s | 1.54 kJ (-5.2%) / 1.23 kJ (-4.6%) |
| GPU | hopper | C4.5 | 2.59 s | 2.55 s (+1.8%) | 2.32 s (+11.8%) ! | 30 | `cluster-final-2026-12/vs-hopper-ecbdl_15m` | 0.90 s / 0.75 s | 1.74 kJ (-6.9%) / 1.39 kJ (-5.7%) |
| Hybrid | hopper | CART | 2.21 s | 2.25 s (-2.0%) | 2.07 s (+6.5%) ! | 30 | `cluster-final-2026-12/vs-hopper-ecbdl_15m` | 0.85 s / 0.83 s | 1.6 kJ (-4.0%) / 1.28 kJ (-3.5%) |
| Hybrid | hopper | C4.5 | 2.53 s | 2.47 s (+2.1%) | 2.43 s (+4.1%) ! | 30 | `cluster-final-2026-12/vs-hopper-ecbdl_15m` | 0.92 s / 0.86 s | 1.83 kJ (-2.7%) / 1.45 kJ (-2.4%) |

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
