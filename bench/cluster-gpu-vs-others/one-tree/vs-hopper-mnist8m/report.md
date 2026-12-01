## vs-hopper-mnist8m

**vs-hopper-mnist8m**: Intel(R) Xeon(R) Gold 6444Y, 32 logical CPUs (P-cores None, E-cores None), 1008 GiB, Linux 7.0.0-44-generic #44~24.04.1-Ubuntu SMP PREEMPT_DYNAMIC Tue Nov 10 20:33:11 UTC 2 x86_64, governor schedutil, turbo on, ./tree 6febb6309a49, CPUs in order of use 16-31,0-15, 10 run(s) per case, every run a fresh process, no warm-up

Runtime footprint (peak RSS on the 200-row _baseline dataset): ./tree Hybrid 639 MiB, ./tree GPU 383 MiB

### mnist8m (8,100,000 train / 10,000 test rows, 784 features, 10 classes)

**CART, grown to depth 10, no pruning** (`cart_depth10`), 32 threads

| Implementation | Train time (median) | min–max | × ./tree | Peak RSS | RSS − footprint | Nodes | Leaves | Depth | Train acc. | Test acc. |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ./tree Hybrid | 2.36 s | 2.33 s–2.39 s |  | 24.26 GiB (+ GPU 48.88 GiB) | 23.64 GiB | 2,047 | 1,024 | 10 | 80.77% | 84.51% |
| ./tree GPU | 2.26 s | 2.2 s–2.27 s |  | 24.13 GiB (+ GPU 48.72 GiB) | 23.75 GiB | 2,047 | 1,024 | 10 | 80.77% | 84.51% |
| cuML | 5.43 s | 5.37 s–5.59 s |  | 24.72 GiB (+ GPU 24.72 GiB) |  | 2,047 |  | 10 | 80.76% | 84.55% |
| XGBoost | 7.45 s | 7.42 s–7.5 s |  | 25.37 GiB (+ GPU 66.97 GiB) |  | 2,047 |  | 10 | 80.77% | 84.51% |

Test accuracy is measured on 10,000 rows: its 95% interval is ±0.71 percentage points at most.
