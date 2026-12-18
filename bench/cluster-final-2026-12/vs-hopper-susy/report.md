## vs-hopper-susy

**vs-hopper-susy**: Intel(R) Xeon(R) Gold 6444Y, 32 logical CPUs (P-cores None, E-cores None), 1008 GiB, Linux 7.0.0-44-generic #44~24.04.1-Ubuntu SMP PREEMPT_DYNAMIC Tue Nov 10 20:33:11 UTC 2 x86_64, governor schedutil, turbo on, ./tree 76aaaabcfe23, CPUs in order of use 16-31,0-15, 30 run(s) per case, every run a fresh process, no warm-up

Runtime footprint (peak RSS on the 200-row _baseline dataset): ./tree Hybrid 383 MiB, ./tree GPU 383 MiB

### susy (4,500,000 train / 500,000 test rows, 18 features, 2 classes)

**CART, grown to depth 10, no pruning** (`cart_depth10`), 32 threads

| Implementation | Train time (median) | min–max | × ./tree | Peak RSS | RSS − footprint | Nodes | Leaves | Depth | Train acc. | Test acc. |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ./tree Hybrid | 80 ms | 62 ms–102 ms |  | 667 MiB (+ GPU 1.64 GiB) | 284 MiB | 1,959 | 980 | 10 | 79.16% | 79.01% |
| ./tree GPU | 83 ms | 62 ms–97 ms |  | 705 MiB (+ GPU 1.14 GiB) | 322 MiB | 1,959 | 980 | 10 | 79.16% | 79.01% |
| cuML | 275 ms | 262 ms–318 ms |  | 1.37 GiB (+ GPU 967 MiB) |  | 2,019 |  | 10 | 79.21% | 79.09% |
| XGBoost | 329 ms | 318 ms–362 ms |  | 1.14 GiB (+ GPU 1.88 GiB) |  | 2,015 |  | 10 | 79.17% | 79.07% |

**C4.5, grown to depth 10, unpruned (only C4.5's collapse of useless splits)** (`c45_depth10_unpruned`), 32 threads

| Implementation | Train time (median) | min–max | × ./tree | Peak RSS | RSS − footprint | Nodes | Leaves | Depth | Train acc. | Test acc. |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ./tree Hybrid | 90 ms | 71 ms–105 ms |  | 667 MiB (+ GPU 1.64 GiB) | 284 MiB | 743 | 372 | 10 | 78.74% | 78.65% |
| ./tree GPU | 96 ms | 71 ms–109 ms |  | 793 MiB (+ GPU 1.20 GiB) | 410 MiB | 743 | 372 | 10 | 78.74% | 78.65% |

Test accuracy is measured on 500,000 rows: its 95% interval is ±0.11 percentage points at most.
