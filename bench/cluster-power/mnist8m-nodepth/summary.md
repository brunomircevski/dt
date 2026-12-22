### CART (gini), MNIST8M, no depth limit, no pruning

| Implementation | Node | runs × trees | t per tree | mean P | P above idle | peak P | E per tree | E above idle | E without the unused GPUs | split of E |
|---|---|---|---|---|---|---|---|---|---|---|
| Multicore | epyc | 6 × 10 | 13.8 s ± 0.2% | 613 W | 478 W | 694 W | 8.48 kJ ± 1.3% | 6.61 kJ | – | CPU socket 0 2.99 kJ, CPU socket 1 2.88 kJ, Rest of the server 2.61 kJ |
| Multicore | hopper | 6 × 6 | 27.8 s ± 0.2% | 908 W | 503 W | 952 W | 25.2 kJ ± 0.3% | 14 kJ | 20.9 kJ (-17.0%) | CPU socket 0 7.49 kJ, CPU socket 1 7.39 kJ, Memory 2.68 kJ, Unused GPUs 5.71 kJ, Rest of the server 1.97 kJ |
| GPU | hopper | 6 × 12 | 11.7 s ± 0.8% | 682 W | 277 W | 861 W | 7.97 kJ ± 0.5% | 3.24 kJ | 6.16 kJ (-22.7%) | CPU socket 0 1.21 kJ, CPU socket 1 1.03 kJ, Memory 474 J, GPU in use 2.74 kJ, Unused GPUs 1.81 kJ, Rest of the server 701 J |
| Hybrid | hopper | 6 × 18 | 7.43 s ± 0.5% | 1023 W | 618 W | 1283 W | 7.6 kJ ± 0.4% | 4.59 kJ | 6.45 kJ (-15.1%) | CPU socket 0 1.75 kJ, CPU socket 1 1.66 kJ, Memory 578 J, GPU in use 1.95 kJ, Unused GPUs 1.15 kJ, Rest of the server 508 J |

### C4.5 (gain ratio), MNIST8M, no depth limit, no pruning

| Implementation | Node | runs × trees | t per tree | mean P | P above idle | peak P | E per tree | E above idle | E without the unused GPUs | split of E |
|---|---|---|---|---|---|---|---|---|---|---|
| Multicore | epyc | 6 × 9 | 16.7 s ± 0.1% | 611 W | 476 W | 696 W | 10.2 kJ ± 0.7% | 7.94 kJ | – | CPU socket 0 3.59 kJ, CPU socket 1 3.46 kJ, Rest of the server 3.14 kJ |
| Multicore | hopper | 6 × 5 | 33.1 s ± 0.3% | 907 W | 502 W | 955 W | 30 kJ ± 0.3% | 16.6 kJ | 24.9 kJ (-17.1%) | CPU socket 0 8.88 kJ, CPU socket 1 8.8 kJ, Memory 3.19 kJ, Unused GPUs 6.83 kJ, Rest of the server 2.34 kJ |
| GPU | hopper | 6 × 10 | 14.6 s ± 0.6% | 668 W | 263 W | 894 W | 9.74 kJ ± 0.6% | 3.83 kJ | 7.47 kJ (-23.2%) | CPU socket 0 1.47 kJ, CPU socket 1 1.24 kJ, Memory 578 J, GPU in use 3.32 kJ, Unused GPUs 2.26 kJ, Rest of the server 869 J |
| Hybrid | hopper | 6 × 15 | 8.86 s ± 0.6% | 971 W | 566 W | 1267 W | 8.6 kJ ± 0.2% | 5.01 kJ | 7.23 kJ (-15.9%) | CPU socket 0 1.92 kJ, CPU socket 1 1.73 kJ, Memory 624 J, GPU in use 2.36 kJ, Unused GPUs 1.37 kJ, Rest of the server 594 J |

### The meter model

One linear model per server, fitted across every reading of that node's jobs: reading(t) = mean over [t − D − W, t − D] of a + G_idle + b × CPU + GPU, where CPU = RAPL packages + DRAM (W), GPU = the NVML power of the GPU in use (W, counted once) and G_idle = the mean NVML power of the node's other GPUs over the job (measured, not fitted; none on epyc). Halves: the same pooled fit on the first and second halves of the server's chronological readings.

| Node | job | meter | refresh | readings | D | W | model | first half | second half | rms | idle: model / meter |
|---|---|---|---|---|---|---|---|---|---|---|---|
| epyc1 | 23 | sys_W | 6.3 s | 520 | 1.2 s | 3 s | 36 W + 1.36·CPU | 33 W + 1.36·CPU | 39 W + 1.35·CPU | 18.9 W | 135 / 140 W |
| hopper | 21 | sys_W | 1.0 s | 7858 | 0.4 s | 1.25 s | 54 W + 155 W + 1.03·CPU + GPU | 56 W + 155 W + 1.02·CPU + GPU | 54 W + 155 W + 1.03·CPU + GPU | 16.8 W | 405 / 405 W |

### PSU energy: the model against the meter

E per tree from the model (used everywhere above) against: the model with each half's coefficients; the model fitted without any reading of this case's processes (held out: a load the model has not seen) and those held-out readings' mean residual ± its standard error; the meter's own readings over the same windows (held, shifted by D + W/2), which is exact only for windows much longer than the meter's refresh; and the mean residual (reading − model) of the readings whose averaging window lies inside the training windows, ± its standard error, relative to the mean power.

| Implementation | Node | Algorithm | E per tree (model) | halves | held out | held-out readings: mean residual | meter | readings inside | mean residual inside |
|---|---|---|---|---|---|---|---|---|---|
| Multicore | epyc | CART | 8.48 kJ | -0.2% / +0.1% | -0.3% | 161: +5.5 ± 1.5 W | 8.37 kJ (-1.2%) | 120 | +2.3 ± 0.9 W (+0.4%) |
| Multicore | epyc | C4.5 | 10.2 kJ | -0.2% / +0.1% | -0.3% | 169: +4.5 ± 1.8 W | 10.1 kJ (-1.0%) | 133 | +3.1 ± 0.7 W (+0.5%) |
| Multicore | hopper | CART | 25.2 kJ | -0.5% / +0.2% | -0.0% | 841: +3.5 ± 0.5 W | 25.3 kJ (+0.2%) | 770 | +3.6 ± 0.3 W (+0.4%) |
| Multicore | hopper | C4.5 | 30 kJ | -0.5% / +0.2% | -0.1% | 798: +6.8 ± 0.5 W | 30.2 kJ (+0.6%) | 739 | +6.1 ± 0.2 W (+0.7%) |
| GPU | hopper | CART | 7.97 kJ | -0.0% / +0.1% | -0.0% | 1058: +3.3 ± 0.4 W | 7.99 kJ (+0.2%) | 739 | +3.7 ± 0.3 W (+0.5%) |
| GPU | hopper | C4.5 | 9.74 kJ | -0.0% / +0.1% | -0.0% | 1062: +4.8 ± 0.4 W | 9.77 kJ (+0.4%) | 788 | +5.2 ± 0.3 W (+0.8%) |
| Hybrid | hopper | CART | 7.6 kJ | -0.3% / +0.1% | -0.0% | 1145: +3.0 ± 0.8 W | 7.5 kJ (-1.3%) | 668 | +3.3 ± 0.7 W (+0.3%) |
| Hybrid | hopper | C4.5 | 8.6 kJ | -0.3% / +0.1% | +0.0% | 1082: +2.7 ± 0.6 W | 8.54 kJ (-0.6%) | 688 | +1.0 ± 0.7 W (+0.1%) |

Largest difference over the cases (what a text may quote for the model's agreement):

- mean residual of the readings inside the training windows (reading − model, relative to the mean power): +0.8% (GPU · hopper, C4.5);
- the meter's own energy against the model's, trees of 7 s or longer: -1.3% (Hybrid · hopper, CART); every case: -1.3% (Hybrid · hopper, CART);
- the model fitted without the case's readings: -0.3% (Multicore · epyc, C4.5);
- the model fitted on either half of the readings: -0.5% (Multicore · hopper, CART).

### Time check

Time per tree (./tree's train time) against the first tree of each process and the timing runs the paper's training times come from (`analyze.py` TIME_BENCHES). GPU backends: the host-to-device upload (`setup upload`) of the last tree of each process (./tree prints only that tree's phases) against the timing runs' mean. Last column: the energy per tree at the timing runs' mean time, from a straight line fitted to the energy of every measured tree against its time (E per tree / E without the unused GPUs; in brackets against the measured mean). The paper gives these times and energies. Flagged (!) above 3%.

| Implementation | Node | Algorithm | t per tree | first tree | timing runs | runs | source | upload: last trees / timing runs | E at the timing runs' time |
|---|---|---|---|---|---|---|---|---|---|
| Multicore | epyc | CART | 13.8 s | 13.9 s (-0.3%) | – | – | – | – | – |
| Multicore | epyc | C4.5 | 16.7 s | 16.7 s (+0.1%) | – | – | – | – | – |
| Multicore | hopper | CART | 27.8 s | 27.8 s (+0.1%) | – | – | – | – | – |
| Multicore | hopper | C4.5 | 33.1 s | 33.1 s (+0.1%) | – | – | – | – | – |
| GPU | hopper | CART | 11.7 s | 11.7 s (+0.1%) | 11.8 s (-1.3%) | 30 | `hybrid-vs-gpu-only/gpuonly-hopper-mnist8m` | 0.50 s / 0.66 s | 7.94 kJ (-0.3%) / 6.11 kJ (-0.8%) |
| GPU | hopper | C4.5 | 14.6 s | 14.3 s (+1.6%) | 14.9 s (-2.1%) | 30 | `hybrid-vs-gpu-only/gpuonly-hopper-mnist8m` | 0.53 s / 0.69 s | 9.66 kJ (-0.8%) / 7.35 kJ (-1.6%) |
| Hybrid | hopper | CART | 7.43 s | 7.42 s (+0.1%) | 7.39 s (+0.6%) | 30 | `hybrid-vs-gpu-only/cuda-hopper-mnist8m` | 0.47 s / 0.51 s | 7.58 kJ (-0.3%) / 6.43 kJ (-0.3%) |
| Hybrid | hopper | C4.5 | 8.86 s | 8.85 s (+0.0%) | 8.77 s (+1.0%) | 30 | `hybrid-vs-gpu-only/cuda-hopper-mnist8m` | 0.59 s / 0.52 s | 8.57 kJ (-0.3%) / 7.21 kJ (-0.2%) |
