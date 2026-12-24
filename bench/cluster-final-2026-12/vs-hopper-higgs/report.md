## vs-hopper-higgs

**vs-hopper-higgs**: Intel(R) Xeon(R) Gold 6444Y, 32 logical CPUs (P-cores None, E-cores None), 1008 GiB, Linux 7.0.0-44-generic #44~24.04.1-Ubuntu SMP PREEMPT_DYNAMIC Tue Nov 10 20:33:11 UTC 2 x86_64, governor schedutil, turbo on, ./tree 38f78b59, CPUs in order of use 16-31,0-15, 30 run(s) per case, every run a fresh process, no warm-up

Runtime footprint (peak RSS on the 200-row _baseline dataset): ./tree Hybrid 389 MiB, ./tree GPU 384 MiB

### higgs (10,500,000 train / 500,000 test rows, 28 features, 2 classes)

**CART, grown to depth 10, no pruning** (`cart_depth10`), 32 threads

| Implementation | Train time (median) | min–max | × ./tree | Peak RSS | RSS − footprint | Nodes | Leaves | Depth | Train acc. | Test acc. |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ./tree Hybrid | 134 ms | 111 ms–146 ms |  | 1.46 GiB (+ GPU 3.28 GiB) | 1.08 GiB | 2,029 | 1,015 | 10 | 70.63% | 70.52% |
| ./tree GPU | 134 ms | 106 ms–146 ms |  | 1.50 GiB (+ GPU 2.78 GiB) | 1.13 GiB | 2,029 | 1,015 | 10 | 70.63% | 70.52% |
| cuML | 436 ms | 429 ms–493 ms |  | 2.27 GiB (+ GPU 1.87 GiB) |  | 2,039 |  | 10 | 70.59% | 70.48% |
| XGBoost | 417 ms | 410 ms–458 ms |  | 2.06 GiB (+ GPU 2.73 GiB) |  | 2,031 |  | 10 | 70.63% | 70.53% |

**C4.5, grown to depth 10, unpruned (only C4.5's collapse of useless splits)** (`c45_depth10_unpruned`), 32 threads

| Implementation | Train time (median) | min–max | × ./tree | Peak RSS | RSS − footprint | Nodes | Leaves | Depth | Train acc. | Test acc. |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ./tree Hybrid | 163 ms | 136 ms–174 ms |  | 1.47 GiB (+ GPU 3.28 GiB) | 1.09 GiB | 935 | 468 | 10 | 63.76% | 63.73% |
| ./tree GPU | 167 ms | 136 ms–174 ms |  | 1.54 GiB (+ GPU 2.81 GiB) | 1.17 GiB | 935 | 468 | 10 | 63.76% | 63.73% |

Test accuracy is measured on 500,000 rows: its 95% interval is ±0.13 percentage points at most.
