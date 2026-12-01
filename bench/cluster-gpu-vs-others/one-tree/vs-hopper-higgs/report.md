## vs-hopper-higgs

**vs-hopper-higgs**: Intel(R) Xeon(R) Gold 6444Y, 32 logical CPUs (P-cores None, E-cores None), 1008 GiB, Linux 7.0.0-44-generic #44~24.04.1-Ubuntu SMP PREEMPT_DYNAMIC Tue Nov 10 20:33:11 UTC 2 x86_64, governor schedutil, turbo on, ./tree 6febb6309a49, CPUs in order of use 16-31,0-15, 20 run(s) per case, every run a fresh process, no warm-up

Runtime footprint (peak RSS on the 200-row _baseline dataset): ./tree Hybrid 639 MiB, ./tree GPU 383 MiB

### higgs (10,500,000 train / 500,000 test rows, 28 features, 2 classes)

**CART, grown to depth 10, no pruning** (`cart_depth10`), 32 threads

| Implementation | Train time (median) | min–max | × ./tree | Peak RSS | RSS − footprint | Nodes | Leaves | Depth | Train acc. | Test acc. |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| ./tree Hybrid | 325 ms | 307 ms–331 ms |  | 1.71 GiB (+ GPU 3.33 GiB) | 1.08 GiB | 2,029 | 1,015 | 10 | 70.63% | 70.52% |
| ./tree GPU | 220 ms | 196 ms–228 ms |  | 1.49 GiB (+ GPU 2.83 GiB) | 1.12 GiB | 2,029 | 1,015 | 10 | 70.63% | 70.52% |
| cuML | 662 ms | 563 ms–1.4 s |  | 2.17 GiB (+ GPU 1.87 GiB) |  | 2,039 |  | 10 | 70.59% | 70.48% |
| XGBoost | 529 ms | 496 ms–571 ms |  | 2.02 GiB (+ GPU 2.73 GiB) |  | 2,031 |  | 10 | 70.63% | 70.53% |

Test accuracy is measured on 500,000 rows: its 95% interval is ±0.13 percentage points at most.
