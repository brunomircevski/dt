### CART (gini), MNIST8M, no depth limit, no pruning

| Implementation | Node | runs × trees | t per tree | mean P | P above idle | peak P | E per tree | E above idle | E without the unused GPUs | split of E |
|---|---|---|---|---|---|---|---|---|---|---|
| Multicore | epyc | 6 × 10 | 13.7 s ± 0.3% | 615 W | 482 W | 694 W | 8.44 kJ ± 1.6% | 6.61 kJ | – | CPU socket 0 2.97 kJ, CPU socket 1 2.86 kJ, Rest of the server 2.61 kJ |
| Multicore | hopper | 6 × 6 | 27.7 s ± 0.3% | 908 W | 502 W | 956 W | 25.1 kJ ± 0.3% | 13.9 kJ | 20.8 kJ (-17.1%) | CPU socket 0 7.45 kJ, CPU socket 1 7.36 kJ, Memory 2.68 kJ, Unused GPUs 5.69 kJ, Rest of the server 1.95 kJ |
| GPU | hopper | 6 × 13 | 10.4 s ± 0.5% | 675 W | 268 W | 880 W | 7.04 kJ ± 0.4% | 2.8 kJ | 5.43 kJ (-22.9%) | CPU socket 0 1.07 kJ, CPU socket 1 924 J, Memory 427 J, GPU in use 2.38 kJ, Unused GPUs 1.61 kJ, Rest of the server 630 J |
| Hybrid | hopper | 6 × 19 | 6.85 s ± 0.2% | 1030 W | 623 W | 1231 W | 7.06 kJ ± 0.1% | 4.27 kJ | 6 kJ (-15.0%) | CPU socket 0 1.68 kJ, CPU socket 1 1.61 kJ, Memory 557 J, GPU in use 1.68 kJ, Unused GPUs 1.06 kJ, Rest of the server 476 J |

### C4.5 (gain ratio), MNIST8M, no depth limit, no pruning

| Implementation | Node | runs × trees | t per tree | mean P | P above idle | peak P | E per tree | E above idle | E without the unused GPUs | split of E |
|---|---|---|---|---|---|---|---|---|---|---|
| Multicore | epyc | 6 × 9 | 16.3 s ± 0.1% | 613 W | 480 W | 694 W | 9.99 kJ ± 1.1% | 7.82 kJ | – | CPU socket 0 3.51 kJ, CPU socket 1 3.39 kJ, Rest of the server 3.09 kJ |
| Multicore | hopper | 6 × 5 | 32.3 s ± 0.2% | 909 W | 502 W | 955 W | 29.3 kJ ± 0.2% | 16.2 kJ | 24.4 kJ (-17.0%) | CPU socket 0 8.69 kJ, CPU socket 1 8.62 kJ, Memory 3.11 kJ, Unused GPUs 6.64 kJ, Rest of the server 2.29 kJ |
| GPU | hopper | 6 × 10 | 14 s ± 0.8% | 674 W | 267 W | 869 W | 9.42 kJ ± 0.5% | 3.74 kJ | 7.25 kJ (-23.0%) | CPU socket 0 1.45 kJ, CPU socket 1 1.23 kJ, Memory 557 J, GPU in use 3.18 kJ, Unused GPUs 2.17 kJ, Rest of the server 838 J |
| Hybrid | hopper | 6 × 16 | 8.28 s ± 0.6% | 1000 W | 593 W | 1215 W | 8.27 kJ ± 0.2% | 4.91 kJ | 6.99 kJ (-15.5%) | CPU socket 0 1.87 kJ, CPU socket 1 1.7 kJ, Memory 602 J, GPU in use 2.26 kJ, Unused GPUs 1.28 kJ, Rest of the server 556 J |

### The meter model

One linear model per server, fitted across every reading of that node's jobs: reading(t) = mean over [t − D − W, t − D] of a + G_idle + b × CPU + GPU, where CPU = RAPL packages + DRAM (W), GPU = the NVML power of the GPU in use (W, counted once) and G_idle = the mean NVML power of the node's other GPUs over the job (measured, not fitted; none on epyc). Halves: the same pooled fit on the first and second halves of the server's chronological readings.

| Node | job | meter | refresh | readings | D | W | model | first half | second half | rms | idle: model / meter |
|---|---|---|---|---|---|---|---|---|---|---|---|
| epyc1 | 23 | sys_W | 6.3 s | 520 | 1.2 s | 3 s | 34 W + 1.37·CPU | 34 W + 1.36·CPU | 35 W + 1.37·CPU | 19.0 W | 134 / 140 W |
| epyc1 | 1093 | sys_W | 6.3 s | 537 | 1.4 s | 3 s | 34 W + 1.37·CPU | 34 W + 1.36·CPU | 35 W + 1.37·CPU | 19.4 W | 133 / 118 W |
| hopper | 21 | sys_W | 1.0 s | 7858 | 0.4 s | 1.25 s | 54 W + 155 W + 1.03·CPU + GPU | 56 W + 155 W + 1.02·CPU + GPU | 55 W + 155 W + 1.03·CPU + GPU | 16.8 W | 405 / 405 W |
| hopper | 1091 | sys_W | 1.0 s | 7730 | 0.4 s | 1.25 s | 54 W + 155 W + 1.03·CPU + GPU | 56 W + 155 W + 1.02·CPU + GPU | 55 W + 155 W + 1.03·CPU + GPU | 16.2 W | 407 / 406 W |

### PSU energy: the model against the meter

E per tree from the model (used everywhere above) against: the model with each half's coefficients; the model fitted without any reading of this case's processes (held out: a load the model has not seen) and those held-out readings' mean residual ± its standard error; the meter's own readings over the same windows (held, shifted by D + W/2), which is exact only for windows much longer than the meter's refresh; and the mean residual (reading − model) of the readings whose averaging window lies inside the training windows, ± its standard error, relative to the mean power.

| Implementation | Node | Algorithm | E per tree (model) | halves | held out | held-out readings: mean residual | meter | readings inside | mean residual inside |
|---|---|---|---|---|---|---|---|---|---|
| Multicore | epyc | CART | 8.44 kJ | -0.3% / +0.1% | -0.2% | 156: +0.7 ± 1.5 W | 8.26 kJ (-2.2%) | 120 | -2.8 ± 0.9 W (-0.4%) |
| Multicore | epyc | C4.5 | 9.99 kJ | -0.3% / +0.1% | -0.3% | 164: +0.5 ± 1.8 W | 9.83 kJ (-1.6%) | 126 | -0.7 ± 0.5 W (-0.1%) |
| Multicore | hopper | CART | 25.1 kJ | -0.5% / +0.1% | -0.0% | 827: +3.8 ± 0.4 W | 25.2 kJ (+0.2%) | 765 | +4.0 ± 0.2 W (+0.4%) |
| Multicore | hopper | C4.5 | 29.3 kJ | -0.5% / +0.1% | -0.1% | 765: +3.5 ± 0.5 W | 29.4 kJ (+0.2%) | 708 | +3.1 ± 0.2 W (+0.3%) |
| GPU | hopper | CART | 7.04 kJ | -0.1% / +0.1% | -0.0% | 1058: +0.9 ± 0.4 W | 7.03 kJ (-0.2%) | 706 | +0.5 ± 0.3 W (+0.1%) |
| GPU | hopper | C4.5 | 9.42 kJ | -0.1% / +0.1% | -0.0% | 1019: +3.0 ± 0.4 W | 9.43 kJ (+0.1%) | 746 | +3.1 ± 0.3 W (+0.5%) |
| Hybrid | hopper | CART | 7.06 kJ | -0.4% / +0.1% | +0.0% | 1134: -3.1 ± 0.8 W | 6.92 kJ (-2.0%) | 632 | -3.3 ± 0.7 W (-0.3%) |
| Hybrid | hopper | C4.5 | 8.27 kJ | -0.3% / +0.1% | -0.0% | 1099: +4.7 ± 0.7 W | 8.24 kJ (-0.4%) | 675 | +4.6 ± 0.8 W (+0.5%) |

Largest difference over the cases (what a text may quote for the model's agreement):

- mean residual of the readings inside the training windows (reading − model, relative to the mean power): +0.5% (Hybrid · hopper, C4.5);
- the meter's own energy against the model's, trees of 7 s or longer: -2.2% (Multicore · epyc, CART); every case: -2.2% (Multicore · epyc, CART);
- the model fitted without the case's readings: -0.3% (Multicore · epyc, C4.5);
- the model fitted on either half of the readings: -0.5% (Multicore · hopper, CART).

### Time check

Time per tree (./tree's train time) against the first tree of each process and the timing runs the paper's training times come from (`analyze.py` TIME_BENCHES). GPU backends: the host-to-device upload (`setup upload`) of the last tree of each process (./tree prints only that tree's phases) against the timing runs' mean. Last column: the energy per tree at the timing runs' mean time, from a straight line fitted to the energy of every measured tree against its time (E per tree / E without the unused GPUs; in brackets against the measured mean). The paper gives these times and energies. Flagged (!) above 3%.

| Implementation | Node | Algorithm | t per tree | first tree | timing runs | runs | source | upload: last trees / timing runs | E at the timing runs' time |
|---|---|---|---|---|---|---|---|---|---|
| Multicore | epyc | CART | 13.7 s | 13.7 s (+0.4%) | – | – | – | – | – |
| Multicore | epyc | C4.5 | 16.3 s | 16.3 s (+0.1%) | – | – | – | – | – |
| Multicore | hopper | CART | 27.7 s | 27.7 s (-0.3%) | – | – | – | – | – |
| Multicore | hopper | C4.5 | 32.3 s | 32.3 s (+0.2%) | – | – | – | – | – |
| GPU | hopper | CART | 10.4 s | 10.3 s (+1.2%) | 10.3 s (+1.2%) | 30 | `hybrid-vs-gpu-only/gpuonly-hopper-mnist8m` | 0.59 s / 0.58 s | 7.03 kJ (-0.2%) / 5.44 kJ (+0.1%) |
| GPU | hopper | C4.5 | 14 s | 14 s (-0.3%) | 14.1 s (-0.8%) | 30 | `hybrid-vs-gpu-only/gpuonly-hopper-mnist8m` | 0.54 s / 0.61 s | 9.38 kJ (-0.4%) / 7.19 kJ (-0.8%) |
| Hybrid | hopper | CART | 6.85 s | 7 s (-2.0%) | 7.1 s (-3.4%) ! | 30 | `hybrid-vs-gpu-only/cuda-hopper-mnist8m` | 0.47 s / 0.63 s | 7.11 kJ (+0.7%) / 6.02 kJ (+0.2%) |
| Hybrid | hopper | C4.5 | 8.28 s | 8.28 s (-0.0%) | 8.33 s (-0.7%) | 30 | `hybrid-vs-gpu-only/cuda-hopper-mnist8m` | 0.55 s / 0.65 s | 8.29 kJ (+0.2%) / 7 kJ (+0.2%) |
