### CART (gini), ECBDL'14 15M, depth ≤ 10, no pruning

| Implementation | Node | runs × trees | t per tree | mean P | P above idle | peak P | E per tree | E above idle | E without the unused GPUs | split of E |
|---|---|---|---|---|---|---|---|---|---|---|
| Serial-Simple | epyc | 10 × 1 | 2,298 s ± 0.4% | 264 W | 129 W | 293 W | 606 kJ ± 0.4% | 297 kJ | – | CPU socket 0 213 kJ, CPU socket 1 172 kJ, Rest of the server 221 kJ |
| Serial-Opt | epyc | 10 × 1 | 147 s ± 0.3% | 268 W | 134 W | 299 W | 39.3 kJ ± 0.7% | 19.6 kJ | – | CPU socket 0 14.1 kJ, CPU socket 1 11 kJ, Rest of the server 14.3 kJ |
| Multicore | epyc | 3 × 31 | 4.04 s ± 0.1% | 597 W | 457 W | 669 W | 2.41 kJ ± 0.7% | 1.85 kJ | – | CPU socket 0 848 J, CPU socket 1 819 J, Rest of the server 746 J |
| Serial-Simple | hopper | 10 × 1 | 2,550 s ± 0.1% | 541 W | 137 W | 554 W | 1.38 MJ ± 0.1% | 350 kJ | 988 kJ (-28.4%) | CPU socket 0 344 kJ, CPU socket 1 264 kJ, Memory 98.3 kJ, Unused GPUs 516 kJ, Rest of the server 157 kJ |
| Serial-Opt | hopper | 10 × 1 | 251 s ± 0.7% | 540 W | 136 W | 557 W | 136 kJ ± 0.7% | 34.3 kJ | 97.2 kJ (-28.4%) | CPU socket 0 33.4 kJ, CPU socket 1 25.8 kJ, Memory 10.2 kJ, Unused GPUs 50.9 kJ, Rest of the server 15.4 kJ |
| Multicore | hopper | 3 × 16 | 8.53 s ± 0.4% | 904 W | 501 W | 952 W | 7.71 kJ ± 0.3% | 4.27 kJ | 6.4 kJ (-17.0%) | CPU socket 0 2.29 kJ, CPU socket 1 2.2 kJ, Memory 875 J, Unused GPUs 1.74 kJ, Rest of the server 607 J |
| GPU | hopper | 3 × 45 | 2.56 s ± 1.3% | 727 W | 324 W | 851 W | 1.86 kJ ± 0.3% | 830 J | 1.47 kJ (-21.3%) | CPU socket 0 272 J, CPU socket 1 267 J, Memory 134 J, GPU in use 638 J, Unused GPUs 397 J, Rest of the server 155 J |
| Hybrid | hopper | 3 × 44 | 2.54 s ± 0.7% | 745 W | 342 W | 868 W | 1.89 kJ ± 0.4% | 867 J | 1.5 kJ (-20.8%) | CPU socket 0 283 J, CPU socket 1 282 J, Memory 135 J, GPU in use 643 J, Unused GPUs 393 J, Rest of the server 154 J |

### C4.5 (gain ratio), ECBDL'14 15M, depth ≤ 10, no pruning

| Implementation | Node | runs × trees | t per tree | mean P | P above idle | peak P | E per tree | E above idle | E without the unused GPUs | split of E |
|---|---|---|---|---|---|---|---|---|---|---|
| Serial-Simple | epyc | 10 × 1 | 2,599 s ± 0.2% | 264 W | 129 W | 292 W | 685 kJ ± 0.2% | 336 kJ | – | CPU socket 0 241 kJ, CPU socket 1 194 kJ, Rest of the server 250 kJ |
| Serial-Opt | epyc | 10 × 1 | 150 s ± 0.5% | 268 W | 133 W | 297 W | 40.2 kJ ± 0.8% | 20 kJ | – | CPU socket 0 14.4 kJ, CPU socket 1 11.2 kJ, Rest of the server 14.6 kJ |
| Multicore | epyc | 3 × 30 | 4.28 s ± 0.1% | 598 W | 458 W | 690 W | 2.56 kJ ± 0.2% | 1.96 kJ | – | CPU socket 0 898 J, CPU socket 1 868 J, Rest of the server 790 J |
| Serial-Simple | hopper | 10 × 1 | 2,785 s ± 0.1% | 541 W | 137 W | 555 W | 1.51 MJ ± 0.1% | 382 kJ | 1.08 MJ (-28.4%) | CPU socket 0 376 kJ, CPU socket 1 288 kJ, Memory 107 kJ, Unused GPUs 564 kJ, Rest of the server 171 kJ |
| Serial-Opt | hopper | 10 × 1 | 259 s ± 0.9% | 541 W | 137 W | 552 W | 140 kJ ± 0.9% | 35.4 kJ | 100 kJ (-28.4%) | CPU socket 0 34.5 kJ, CPU socket 1 26.6 kJ, Memory 10.5 kJ, Unused GPUs 52.5 kJ, Rest of the server 15.9 kJ |
| Multicore | hopper | 3 × 14 | 9.11 s ± 0.5% | 904 W | 500 W | 953 W | 8.23 kJ ± 0.4% | 4.56 kJ | 6.82 kJ (-17.2%) | CPU socket 0 2.43 kJ, CPU socket 1 2.34 kJ, Memory 949 J, Unused GPUs 1.87 kJ, Rest of the server 640 J |
| GPU | hopper | 3 × 44 | 2.6 s ± 0.5% | 723 W | 319 W | 859 W | 1.88 kJ ± 0.2% | 831 J | 1.48 kJ (-21.4%) | CPU socket 0 269 J, CPU socket 1 270 J, Memory 135 J, GPU in use 647 J, Unused GPUs 403 J, Rest of the server 157 J |
| Hybrid | hopper | 3 × 46 | 2.58 s ± 0.2% | 736 W | 333 W | 852 W | 1.9 kJ ± 0.3% | 859 J | 1.5 kJ (-20.9%) | CPU socket 0 279 J, CPU socket 1 281 J, Memory 134 J, GPU in use 651 J, Unused GPUs 398 J, Rest of the server 159 J |

### The meter model

One linear model per server, fitted across every reading of that node's jobs: reading(t) = mean over [t − D − W, t − D] of a + G_idle + b × CPU + GPU, where CPU = RAPL packages + DRAM (W), GPU = the NVML power of the GPU in use (W, counted once) and G_idle = the mean NVML power of the node's other GPUs over the job (measured, not fitted; none on epyc). Halves: the same pooled fit on the first and second halves of the server's chronological readings.

| Node | job | meter | refresh | readings | D | W | model | first half | second half | rms | idle: model / meter |
|---|---|---|---|---|---|---|---|---|---|---|---|
| epyc1 | 528 | sys_W | 6.3 s | 893 | 1.5 s | 2 s | 36 W + 1.36·CPU | 33 W + 1.36·CPU | 39 W + 1.35·CPU | 14.2 W | 135 / 119 W |
| epyc1 | 560 | sys_W | 6.3 s | 1248 | 1.4 s | 2.5 s | 36 W + 1.36·CPU | 33 W + 1.36·CPU | 39 W + 1.35·CPU | 8.0 W | 134 / 132 W |
| epyc1 | 657 | sys_W | 6.3 s | 2755 | 1.5 s | 2 s | 36 W + 1.36·CPU | 33 W + 1.36·CPU | 39 W + 1.35·CPU | 4.7 W | 134 / 137 W |
| epyc1 | 22 | sys_W | 6.3 s | 558 | 2.2 s | 1.5 s | 36 W + 1.36·CPU | 33 W + 1.36·CPU | 39 W + 1.35·CPU | 16.6 W | 140 / 143 W |
| hopper | 559 | sys_W | 1.0 s | 9782 | 0.5 s | 1 s | 54 W + 154 W + 1.03·CPU + GPU | 56 W + 154 W + 1.02·CPU + GPU | 54 W + 154 W + 1.03·CPU + GPU | 14.1 W | 405 / 404 W |
| hopper | 562 | sys_W | 1.0 s | 9540 | 0.5 s | 1 s | 54 W + 154 W + 1.03·CPU + GPU | 56 W + 154 W + 1.02·CPU + GPU | 54 W + 154 W + 1.03·CPU + GPU | 2.9 W | 404 / 404 W |
| hopper | 616 | sys_W | 1.0 s | 21160 | 0.5 s | 1 s | 54 W + 154 W + 1.03·CPU + GPU | 56 W + 154 W + 1.02·CPU + GPU | 54 W + 154 W + 1.03·CPU + GPU | 2.4 W | 404 / 403 W |
| hopper | 793 | sys_W | 1.0 s | 4897 | 0.4 s | 1.25 s | 54 W + 154 W + 1.03·CPU + GPU | 56 W + 154 W + 1.02·CPU + GPU | 54 W + 154 W + 1.03·CPU + GPU | 15.2 W | 402 / 401 W |
| hopper | 954 | sys_W | 1.0 s | 2926 | 0.3 s | 1.25 s | 54 W + 154 W + 1.03·CPU + GPU | 56 W + 154 W + 1.02·CPU + GPU | 54 W + 154 W + 1.03·CPU + GPU | 14.6 W | 405 / 405 W |
| hopper | 20 | sys_W | 1.0 s | 5682 | 0.4 s | 1 s | 54 W + 155 W + 1.03·CPU + GPU | 56 W + 155 W + 1.02·CPU + GPU | 54 W + 155 W + 1.03·CPU + GPU | 15.4 W | 403 / 404 W |

### PSU energy: the model against the meter

E per tree from the model (used everywhere above) against: the model with each half's coefficients; the model fitted without any reading of this case's processes (held out: a load the model has not seen) and those held-out readings' mean residual ± its standard error; the meter's own readings over the same windows (held, shifted by D + W/2), which is exact only for windows much longer than the meter's refresh; and the mean residual (reading − model) of the readings whose averaging window lies inside the training windows, ± its standard error, relative to the mean power.

| Implementation | Node | Algorithm | E per tree (model) | halves | held out | held-out readings: mean residual | meter | readings inside | mean residual inside |
|---|---|---|---|---|---|---|---|---|---|
| Serial-Simple | epyc | CART | 606 kJ | -0.8% / +0.9% | -0.2% | 1697: +1.6 ± 0.1 W | 609 kJ (+0.5%) | 1633 | +1.2 ± 0.1 W (+0.5%) |
| Serial-Simple | epyc | C4.5 | 685 kJ | -0.8% / +0.9% | -0.2% | 1907: +1.7 ± 0.1 W | 688 kJ (+0.5%) | 1856 | +1.2 ± 0.1 W (+0.4%) |
| Serial-Opt | epyc | CART | 39.3 kJ | -0.8% / +0.9% | +0.0% | 250: -3.0 ± 0.5 W | 39 kJ (-0.8%) | 184 | -2.0 ± 0.3 W (-0.7%) |
| Serial-Opt | epyc | C4.5 | 40.2 kJ | -0.8% / +0.9% | +0.0% | 217: -3.0 ± 0.6 W | 39.9 kJ (-0.8%) | 162 | -2.3 ± 0.3 W (-0.9%) |
| Multicore | epyc | CART | 2.41 kJ | -0.3% / +0.1% | -0.3% | 148: +2.2 ± 2.0 W | 2.39 kJ (-1.0%) | 55 | -0.5 ± 1.4 W (-0.1%) |
| Multicore | epyc | C4.5 | 2.56 kJ | -0.3% / +0.1% | -0.3% | 156: +6.8 ± 1.0 W | 2.52 kJ (-1.5%) | 46 | +3.0 ± 1.3 W (+0.5%) |
| Serial-Simple | hopper | CART | 1.38 MJ | -0.1% / +0.1% | +0.1% | 13782: -1.8 ± 0.0 W | 1.38 MJ (-0.3%) | 13342 | -1.6 ± 0.0 W (-0.3%) |
| Serial-Simple | hopper | C4.5 | 1.51 MJ | -0.1% / +0.1% | +0.1% | 14678: -1.5 ± 0.0 W | 1.5 MJ (-0.2%) | 14240 | -1.3 ± 0.0 W (-0.2%) |
| Serial-Opt | hopper | CART | 136 kJ | -0.1% / +0.1% | +0.0% | 1748: -0.7 ± 0.1 W | 135 kJ (-0.4%) | 1303 | -2.2 ± 0.1 W (-0.4%) |
| Serial-Opt | hopper | C4.5 | 140 kJ | -0.1% / +0.1% | +0.0% | 1797: -0.9 ± 0.1 W | 139 kJ (-0.4%) | 1367 | -2.2 ± 0.1 W (-0.4%) |
| Multicore | hopper | CART | 7.71 kJ | -0.5% / +0.2% | -0.0% | 456: -2.0 ± 0.8 W | 7.61 kJ (-1.3%) | 344 | -3.9 ± 0.5 W (-0.4%) |
| Multicore | hopper | C4.5 | 8.23 kJ | -0.5% / +0.2% | -0.1% | 448: +3.5 ± 0.8 W | 8.17 kJ (-0.8%) | 328 | +0.5 ± 0.5 W (+0.1%) |
| GPU | hopper | CART | 1.86 kJ | -0.1% / +0.1% | -0.0% | 815: +2.6 ± 0.6 W | 1.85 kJ (-0.7%) | 211 | +7.9 ± 0.9 W (+1.1%) |
| GPU | hopper | C4.5 | 1.88 kJ | -0.1% / +0.1% | -0.0% | 785: +2.2 ± 0.6 W | 1.87 kJ (-0.7%) | 213 | +6.2 ± 0.8 W (+0.9%) |
| Hybrid | hopper | CART | 1.89 kJ | -0.1% / +0.1% | -0.0% | 800: +3.3 ± 0.7 W | 1.85 kJ (-2.2%) | 204 | +8.5 ± 0.9 W (+1.1%) |
| Hybrid | hopper | C4.5 | 1.9 kJ | -0.1% / +0.1% | -0.0% | 829: -1.1 ± 0.6 W | 1.86 kJ (-2.2%) | 226 | +2.5 ± 0.8 W (+0.3%) |

Largest difference over the cases (what a text may quote for the model's agreement):

- mean residual of the readings inside the training windows (reading − model, relative to the mean power): +1.1% (Hybrid · hopper, CART);
- the meter's own energy against the model's, trees of 7 s or longer: -1.3% (Multicore · hopper, CART); every case: -2.2% (Hybrid · hopper, CART);
- the model fitted without the case's readings: -0.3% (Multicore · epyc, C4.5);
- the model fitted on either half of the readings: +0.9% (Serial-Simple · epyc, C4.5).

### Time check

Time per tree (./tree's train time) against the first tree of each process and the timing runs the paper's training times come from (`analyze.py` TIME_BENCHES). GPU backends: the host-to-device upload (`setup upload`) of the last tree of each process (./tree prints only that tree's phases) against the timing runs' mean. Last column: the energy per tree at the timing runs' mean time, from a straight line fitted to the energy of every measured tree against its time (E per tree / E without the unused GPUs; in brackets against the measured mean). The paper gives these times and energies. Flagged (!) above 3%.

| Implementation | Node | Algorithm | t per tree | first tree | timing runs | runs | source | upload: last trees / timing runs | E at the timing runs' time |
|---|---|---|---|---|---|---|---|---|---|
| Serial-Simple | epyc | CART | 2,298 s | 2,298 s (+0.0%) | 2,316 s (-0.8%) | 10 | `cluster-ecbdl/simple-epyc-ecbdl_15m` | – | 610 kJ (+0.7%) / 610 kJ (+0.7%) |
| Serial-Simple | epyc | C4.5 | 2,599 s | 2,599 s (+0.0%) | 2,628 s (-1.1%) | 10 | `cluster-ecbdl/simple-epyc-ecbdl_15m` | – | 692 kJ (+0.9%) / 692 kJ (+0.9%) |
| Serial-Opt | epyc | CART | 147 s | 147 s (+0.0%) | 147 s (-0.6%) | 10 | `cluster-final-2026-12/serial-epyc-ecbdl_15m` | – | 39.5 kJ (+0.6%) / 39.5 kJ (+0.6%) |
| Serial-Opt | epyc | C4.5 | 150 s | 150 s (+0.0%) | 148 s (+1.4%) | 10 | `cluster-final-2026-12/serial-epyc-ecbdl_15m` | – | 39.8 kJ (-1.1%) / 39.8 kJ (-1.1%) |
| Multicore | epyc | CART | 4.04 s | 4.03 s (+0.3%) | 4.03 s (+0.4%) | 30 | `cluster-ecbdl/cpu-epyc-ecbdl_15m` | – | 2.4 kJ (-0.3%) / 2.4 kJ (-0.3%) |
| Multicore | epyc | C4.5 | 4.28 s | 4.24 s (+0.7%) | 4.25 s (+0.5%) | 30 | `cluster-ecbdl/cpu-epyc-ecbdl_15m` | – | 2.54 kJ (-0.4%) / 2.54 kJ (-0.4%) |
| Serial-Simple | hopper | CART | 2,550 s | 2,550 s (+0.0%) | – | – | – | – | – |
| Serial-Simple | hopper | C4.5 | 2,785 s | 2,785 s (+0.0%) | – | – | – | – | – |
| Serial-Opt | hopper | CART | 251 s | 251 s (+0.0%) | – | – | – | – | – |
| Serial-Opt | hopper | C4.5 | 259 s | 259 s (+0.0%) | – | – | – | – | – |
| Multicore | hopper | CART | 8.53 s | 8.82 s (-3.3%) ! | – | – | – | – | – |
| Multicore | hopper | C4.5 | 9.11 s | 9.34 s (-2.5%) | – | – | – | – | – |
| GPU | hopper | CART | 2.56 s | 2.65 s (-3.4%) ! | 2.38 s (+7.5%) ! | 30 | `cluster-final-2026-12/vs-hopper-ecbdl_15m` | 0.90 s / 0.78 s | 1.78 kJ (-4.5%) / 1.41 kJ (-3.8%) |
| GPU | hopper | C4.5 | 2.6 s | 2.63 s (-1.1%) | 2.4 s (+8.5%) ! | 30 | `cluster-final-2026-12/vs-hopper-ecbdl_15m` | 0.93 s / 0.78 s | 1.79 kJ (-4.8%) / 1.42 kJ (-3.9%) |
| Hybrid | hopper | CART | 2.54 s | 2.6 s (-2.6%) | 2.4 s (+5.6%) ! | 30 | `cluster-final-2026-12/vs-hopper-ecbdl_15m` | 0.89 s / 0.80 s | 1.83 kJ (-3.2%) / 1.46 kJ (-2.6%) |
| Hybrid | hopper | C4.5 | 2.58 s | 2.67 s (-3.2%) ! | 2.46 s (+4.9%) ! | 30 | `cluster-final-2026-12/vs-hopper-ecbdl_15m` | 0.93 s / 0.85 s | 1.84 kJ (-3.2%) / 1.46 kJ (-2.8%) |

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
