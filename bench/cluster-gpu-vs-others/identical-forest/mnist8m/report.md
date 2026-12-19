## mnist8m

**mnist8m**: Intel(R) Xeon(R) Gold 6444Y, 32 logical CPUs (P-cores None, E-cores None), 1008 GiB, Linux 7.0.0-44-generic #44~24.04.1-Ubuntu SMP PREEMPT_DYNAMIC Tue Nov 10 20:33:11 UTC 2 x86_64, governor schedutil, turbo on, ./tree 78835ff2, CPUs in order of use 16-31,0-15, 10 run(s) per case, every run a fresh process, no warm-up

Runtime footprint (peak RSS on the 200-row _baseline dataset): 

### mnist8m (8,100,000 train / 10,000 test rows, 784 features, 10 classes)

**CART, grown to depth 10, no pruning** (`cart_depth10`), 32 threads

| Implementation | Train time (median) | min–max | × ./tree | Peak RSS | RSS − footprint | Nodes | Leaves | Depth | Train acc. | Test acc. |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| cuML | 5.28 s | 5.17 s–5.4 s |  | 24.73 GiB (+ GPU 24.72 GiB) |  | 2,047 |  | 10 | 80.76% | 84.55% |
| XGBoost | 6.6 s | 6.45 s–6.7 s |  | 25.37 GiB (+ GPU 73.42 GiB) |  | 2,047 |  | 10 | 80.77% | 84.51% |

**CART, 10 identical trees in one fit, grown to depth 10, no pruning** (`cart_depth10_trees10`), 32 threads

| Implementation | Train time (median) | min–max | × ./tree | Peak RSS | RSS − footprint | Nodes | Leaves | Depth | Train acc. | Test acc. |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| cuML | 45.6 s | 45.6 s–45.8 s |  | 24.75 GiB (+ GPU 26.34 GiB) |  | 2,047 |  | 10 | 80.76% | 84.55% |
| XGBoost | 34.2 s | 33.8 s–34.3 s |  | 25.38 GiB (+ GPU 73.42 GiB) |  | 2,047 |  | 10 | 80.77% | 84.51% |

Test accuracy is measured on 10,000 rows: its 95% interval is ±0.71 percentage points at most.
