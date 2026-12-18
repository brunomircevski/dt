## vs-hopper-ecbdl_15m

**vs-hopper-ecbdl_15m**: Intel(R) Xeon(R) Gold 6444Y, 32 logical CPUs (P-cores None, E-cores None), 1008 GiB, Linux 7.0.0-44-generic #44~24.04.1-Ubuntu SMP PREEMPT_DYNAMIC Tue Nov 10 20:33:11 UTC 2 x86_64, governor schedutil, turbo on, ./tree 76aaaabcfe23, CPUs in order of use 16-31,0-15, 30 run(s) per case, every run a fresh process, no warm-up

Runtime footprint (peak RSS on the 200-row _baseline dataset): ./tree Hybrid 383 MiB, ./tree GPU 383 MiB

### ecbdl_15m (15,000,000 train / 2,897,917 test rows, 631 features, 2 classes)

**CART, grown to depth 10, no pruning** (`cart_depth10`), 32 threads

| Implementation | Train time (median) | min–max | × ./tree | Peak RSS | RSS − footprint | Nodes | Leaves | Depth | Train acc. | Test acc. |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ./tree Hybrid | 2.37 s | 2.27 s–2.62 s |  | 35.63 GiB (+ GPU 72.56 GiB) | 35.26 GiB | 1,863 | 932 | 10 | 97.92% | 98.31% |
| ./tree GPU | 2.31 s | 2.29 s–2.64 s |  | 35.73 GiB (+ GPU 72.06 GiB) | 35.35 GiB | 1,863 | 932 | 10 | 97.92% | 98.31% |
| cuML | 4.66 s | 4.39 s–4.82 s |  | 36.36 GiB (+ GPU 36.16 GiB) |  | 1,957 |  | 10 | 97.92% | 98.23% |
| XGBoost | 4.67 s | 4.49 s–4.81 s |  | 36.26 GiB (+ GPU 53.66 GiB) |  | 1,883 |  | 10 | 97.92% | 98.30% |

**C4.5, grown to depth 10, unpruned (only C4.5's collapse of useless splits)** (`c45_depth10_unpruned`), 32 threads

| Implementation | Train time (median) | min–max | × ./tree | Peak RSS | RSS − footprint | Nodes | Leaves | Depth | Train acc. | Test acc. |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ./tree Hybrid | 2.56 s | 2.29 s–2.64 s |  | 35.63 GiB (+ GPU 72.56 GiB) | 35.26 GiB | 725 | 363 | 10 | 97.92% | 98.32% |
| ./tree GPU | 2.33 s | 2.3 s–2.71 s |  | 35.71 GiB (+ GPU 72.06 GiB) | 35.33 GiB | 725 | 363 | 10 | 97.92% | 98.32% |

Test accuracy is measured on 2,897,917 rows: its 95% interval is ±0.02 percentage points at most.
