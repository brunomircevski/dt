## vs-hopper-mnist8m

**vs-hopper-mnist8m**: Intel(R) Xeon(R) Gold 6444Y, 32 logical CPUs (P-cores None, E-cores None), 1008 GiB, Linux 7.0.0-44-generic #44~24.04.1-Ubuntu SMP PREEMPT_DYNAMIC Tue Nov 10 20:33:11 UTC 2 x86_64, governor schedutil, turbo on, ./tree 76aaaabcfe23, CPUs in order of use 16-31,0-15, 30 run(s) per case, every run a fresh process, no warm-up

Runtime footprint (peak RSS on the 200-row _baseline dataset): ./tree Hybrid 383 MiB, ./tree GPU 383 MiB

### mnist8m (8,100,000 train / 10,000 test rows, 784 features, 10 classes)

**CART, grown to depth 10, no pruning** (`cart_depth10`), 32 threads

| Implementation | Train time (median) | min–max | × ./tree | Peak RSS | RSS − footprint | Nodes | Leaves | Depth | Train acc. | Test acc. |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ./tree Hybrid | 1.87 s | 1.82 s–2.13 s |  | 24.01 GiB (+ GPU 48.74 GiB) | 23.64 GiB | 2,047 | 1,024 | 10 | 80.77% | 84.51% |
| ./tree GPU | 1.84 s | 1.82 s–2.08 s |  | 24.13 GiB (+ GPU 48.58 GiB) | 23.75 GiB | 2,047 | 1,024 | 10 | 80.77% | 84.51% |
| cuML | 5.33 s | 5.2 s–5.63 s |  | 24.73 GiB (+ GPU 24.72 GiB) |  | 2,047 |  | 10 | 80.76% | 84.55% |
| XGBoost | 7.37 s | 7.16 s–7.59 s |  | 25.37 GiB (+ GPU 66.97 GiB) |  | 2,047 |  | 10 | 80.77% | 84.51% |

**C4.5, grown to depth 10, unpruned (only C4.5's collapse of useless splits)** (`c45_depth10_unpruned`), 32 threads

| Implementation | Train time (median) | min–max | × ./tree | Peak RSS | RSS − footprint | Nodes | Leaves | Depth | Train acc. | Test acc. |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ./tree Hybrid | 1.92 s | 1.79 s–2.1 s |  | 24.01 GiB (+ GPU 48.70 GiB) | 23.64 GiB | 1,453 | 727 | 10 | 70.96% | 74.65% |
| ./tree GPU | 1.83 s | 1.81 s–2.11 s |  | 24.10 GiB (+ GPU 48.55 GiB) | 23.73 GiB | 1,453 | 727 | 10 | 70.96% | 74.65% |

Test accuracy is measured on 10,000 rows: its 95% interval is ±0.85 percentage points at most.
