# Multi-GPU subtree parallelism (`--mgpu-subtree N`): tried and dropped

December 2026, hopper (4× H100 PCIe 80 GB). The code was never committed and was
removed on 2026-12-22; this page and its data are the record. The other three
multi-GPU backends stay: `--mgpu`, `--mgpu-stream` and `--mgpu-compact`
([benchmark](../../bench/cluster-mgpu/BENCHMARK.md)).

## What it did

- Every GPU held all presorted columns. GPUs that can reach each other directly
  (NVLink pairs) each sorted half of the features and copied the columns to
  their partner.
- The GPUs shared the split search of the top levels, by feature, until the
  level had at least N nodes. Those nodes were then assigned to the GPUs,
  largest first by rows × features, and each GPU grew its subtrees without
  further synchronization.

## Results

Training time in seconds, mean of 3 runs, depth ≤ 10, unpruned, MNIST8M
(8.1M × 784, 10 classes). "First" is the run of 2026-12-20, "optimized" the rerun
of 2026-12-21 with the optimized multi-GPU code.

| GPUs | CART first | CART optimized | `--mgpu` CART | C4.5 first | C4.5 optimized | `--mgpu` C4.5 |
|--:|--:|--:|--:|--:|--:|--:|
| 2 | 1.683 | 1.348 | **1.070** | 1.657 | 1.292 | **1.117** |
| 3 | 1.772 | 1.698 | **0.906** | 1.903 | 1.838 | **0.902** |
| 4 | 1.859 | 1.443 | **0.774** | 2.038 | 1.707 | **0.780** |

(The `--mgpu` columns are from the optimized run. `--gpu-only` on one GPU: 1.850 s CART, 1.833 s C4.5.)

- **ECBDL'14 and SOREL-20M do not fit**, with any number of GPUs: one GPU would
  need about 151 GiB and 226 GiB.
- The trees were identical to those of every other backend.

## Why it was dropped

- **Slower than `--mgpu` in every case:** 1.16–1.26× its time on 2 GPUs, 1.9–2.2×
  on 3 and 4.
- **It does not scale:** 3 and 4 GPUs were slower than 2. Every GPU needs the whole
  dataset (last run's upload and sort: 0.39–0.41 s on 2 GPUs, 0.55–0.99 s on 3 and 4),
  while the build stayed at 0.69–0.85 s.
- **It adds no memory:** the data must fit in one GPU, so it cannot train the large
  sets that multiple GPUs are needed for.

Raw results (one JSON line per case, with the three times, phases and tree hash):
`data/mgpu-subtree/results.jsonl` (optimized) and `results.baseline.jsonl` (first).
