## higgs

**higgs**: Intel(R) Xeon(R) Gold 6444Y, 32 logical CPUs (P-cores None, E-cores None), 1008 GiB, Linux 7.0.0-44-generic #44~24.04.1-Ubuntu SMP PREEMPT_DYNAMIC Tue Nov 10 20:33:11 UTC 2 x86_64, governor schedutil, turbo on, ./tree 944571d7b342, CPUs in order of use 16-31,0-15, 10 run(s) per case, every run a fresh process, no warm-up

Runtime footprint (peak RSS on the 200-row _baseline dataset): 

### higgs (10,500,000 train / 500,000 test rows, 28 features, 2 classes)

**CART, grown to depth 10, no pruning** (`cart_depth10`), 32 threads

| Implementation | Train time (median) | min–max | × ./tree | Peak RSS | RSS − footprint | Nodes | Leaves | Depth | Train acc. | Test acc. |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| cuML | 574 ms | 554 ms–589 ms |  | 2.17 GiB (+ GPU 1.87 GiB) |  | 2,039 |  | 10 | 70.59% | 70.48% |
| XGBoost | 513 ms | 452 ms–526 ms |  | 2.02 GiB (+ GPU 2.73 GiB) |  | 2,031 |  | 10 | 70.63% | 70.53% |

**CART, 10 identical trees in one fit, grown to depth 10, no pruning** (`cart_depth10_trees10`), 32 threads

| Implementation | Train time (median) | min–max | × ./tree | Peak RSS | RSS − footprint | Nodes | Leaves | Depth | Train acc. | Test acc. |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| cuML | 2.82 s | 2.79 s–2.85 s |  | 2.18 GiB (+ GPU 2.60 GiB) |  | 2,039 |  | 10 | 70.59% | 70.48% |
| XGBoost | 824 ms | 763 ms–842 ms |  | 2.03 GiB (+ GPU 2.73 GiB) |  | 2,031 |  | 10 | 70.63% | 70.53% |

Test accuracy is measured on 500,000 rows: its 95% interval is ±0.13 percentage points at most.
