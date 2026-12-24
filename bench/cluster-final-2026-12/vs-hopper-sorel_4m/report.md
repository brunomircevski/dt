## vs-hopper-sorel_4m

**vs-hopper-sorel_4m**: Intel(R) Xeon(R) Gold 6444Y, 32 logical CPUs (P-cores None, E-cores None), 1008 GiB, Linux 7.0.0-44-generic #44~24.04.1-Ubuntu SMP PREEMPT_DYNAMIC Tue Nov 10 20:33:11 UTC 2 x86_64, governor schedutil, turbo on, ./tree 38f78b59, CPUs in order of use 16-31,0-15, 30 run(s) per case, every run a fresh process, no warm-up

Runtime footprint (peak RSS on the 200-row _baseline dataset): ./tree Hybrid 384 MiB, ./tree GPU 390 MiB

### sorel_4m (4,000,000 train / 4,195,042 test rows, 2381 features, 2 classes)

**CART, grown to depth 10, no pruning** (`cart_depth10`), 32 threads

| Implementation | Train time (median) | min–max | × ./tree | Peak RSS | RSS − footprint | Nodes | Leaves | Depth | Train acc. | Test acc. |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ./tree Hybrid | 2.11 s | 1.93 s–2.45 s |  | 35.84 GiB (+ GPU 72.37 GiB) | 35.46 GiB | 1,619 | 810 | 10 | 91.92% | 92.57% |
| ./tree GPU | 2.32 s | 1.95 s–2.44 s |  | 35.98 GiB (+ GPU 72.09 GiB) | 35.60 GiB | 1,619 | 810 | 10 | 91.92% | 92.57% |
| cuML | 4.99 s | 4.73 s–5.14 s |  | 36.63 GiB (+ GPU 36.18 GiB) |  | 1,673 |  | 10 | 91.84% | 92.63% |
| XGBoost | 5.71 s | 5.57 s–5.83 s |  | 36.35 GiB (+ GPU 53.82 GiB) |  | 1,645 |  | 10 | 91.93% | 92.75% |

**C4.5, grown to depth 10, unpruned (only C4.5's collapse of useless splits)** (`c45_depth10_unpruned`), 32 threads

| Implementation | Train time (median) | min–max | × ./tree | Peak RSS | RSS − footprint | Nodes | Leaves | Depth | Train acc. | Test acc. |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ./tree Hybrid | 2.86 s | 2.54 s–3.03 s |  | 35.83 GiB (+ GPU 72.50 GiB) | 35.45 GiB | 299 | 150 | 10 | 81.92% | 78.30% |
| ./tree GPU | 2.77 s | 2.58 s–3.02 s |  | 39.74 GiB (+ GPU 72.00 GiB) | 39.36 GiB | 299 | 150 | 10 | 81.92% | 78.30% |

Test accuracy is measured on 4,195,042 rows: its 95% interval is ±0.04 percentage points at most.
