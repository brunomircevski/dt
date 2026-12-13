# Proposal 13: radix bit range and packed integer values in the GPU upload (December 2026)

**Verdict: do not merge.** Same trees everywhere. Neither part makes a GPU
build faster on both GPUs. (c) shortens the radix sort, but the sort runs
under the upload and train time does not change (+0–2%). (a) saves 14% on
MNIST8M on the A100. It costs 17% on MNIST8M on the H100 and 2–8% on every
other dataset on both GPUs. (b) was not built.

Branch `t3/gpu-staging-pack-bit-range`, commits 56a2e540 (first version),
219102dd, 0e3ee1c1 and 3a38b6a7 (final, measured). Reference: main 8060d41b
(`jobs/proposals/ref`). The code sits behind experiment toggles
`DT_P13_BITS=1` (c) and `DT_P13_PACK=1` (a); without them the binary behaves
as main.

## What was changed (`src/build/gpu_grower.cu`, `gpu_kernels.cuh`)

* **(c) Exact bit range for `cub::DeviceRadixSort`.** The staging copy of the
  raw values (`uploadStaged` → `copyValues`) is a fused loop that copies
  each float and folds its radix key into per-feature AND and OR. The key is
  cub's float twiddle after gatherKernel's -0.0 → +0.0. `presortFeature`
  sorts only bits `[ctz(AND^OR), 32-clz(AND^OR))`. When no bit varies, it
  skips the sort. The other bits are equal in every key, so the stable LSD
  sort gives the same order.
* **(a) Packed integer parts.** Each copier's part of a 32 MiB chunk (about
  1 MiB) goes as uint8 or uint16 when all of its values are integers in
  range. Otherwise it goes as float. The packed chunk is one DMA into a
  32 MiB device buffer, and `unpackKernel` expands it into the raw-value
  slots; `gatherKernel` is unchanged. Three versions:
  1. scan, then write (scalar): the scan loop did not vectorize, and the
     host copy took 3× the CPU time;
  2. scan, then write (SSE2 intrinsics): a win on the A100 for MNIST8M, a
     loss on the H100 (the second pass over each part doubles the copiers'
     CPU time);
  3. **one pass (measured below):** a format guess per feature (starts at
     uint8). The part is packed while it is checked, into a cache-hot
     scratch area, then copied into the chunk. The first non-integer
     value stops the try (checked every 1024 values), and the part is then
     copied as floats with the fused key loop; the feature stays float.
* **(b) Zero-compression: not built.** The H100 upload is limited by the host
  copy, not by PCIe (see below), so fewer bytes over PCIe do not help there.
  Only about 3% of SOREL's bytes and 11% of ECBDL's are integer parts. A
  bitmask format would add more code than (a) did. The user's rule (small
  gains that add a lot of code: no) rules it out.

## How much the upload and presort take (profiles in `bench/`, H100)

| dataset | train (s) | upload copies (s) | presortSort (s, overlapped) |
|---|--:|--:|--:|
| MNIST8M CART d10 | 2.31 | 0.65 | 0.38 |
| ECBDL 15M C4.5 d10 | 2.96 | 0.93 | 0.49 |
| chess 2B C4.5 d10 | 1.53 | 0.42 | 0.17 |
| HIGGS | 0.22 | 0.03 | 0.02 |

The presort runs on `stream_` under the upload, so a shorter sort can only
shorten the tail after the last chunk.

## Tree identity

* `tests/check.sh` passes with `DT_P13_BITS=1`, `DT_P13_PACK=1` and both, on
  the H100 and the A100, for every build.
* Depth 10, `--gpu-only`: ref, c and ca on MNIST8M, ECBDL'14 15M, SOREL 4M,
  chess 2B and HIGGS, CART and C4.5. These are the timing runs, 9 trees per
  variant, on hopper and ampere: one SHA per case.
* Depth 10, `--hybrid`: ref and ca, same datasets (profile passes on hopper;
  on ampere all but HIGGS): identical.
* Unlimited depth (plus SUSY and chess 100M at depth 10), ref vs ca,
  `--gpu-only` and `--hybrid`, CART and C4.5, on SUSY, HIGGS, MNIST8M,
  ECBDL'14 15M, SOREL 4M, chess 100M and chess 2B: 36 of 36 groups
  identical (`data/p13/times-hopper-identity-nodepth.csv`).

Full ECBDL'14 and full SOREL were not run. The change affects only the
upload and presort, which work the same way at any size.

## Timing (train ms, median of 9 = 3 interleaved rounds × 3 trees, `--gpu-only --threads 16`, depth 10)

c = bit range only; ca = bit range + one-pass packing.

| node | case | ref | c | Δ | ca | Δ | ref min–max | ca min–max |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| H100 | MNIST8M CART | 2169 | 2187 | +0.8% | 2536 | **+16.9%** | 2147–2179 | 2518–2555 |
| H100 | MNIST8M C4.5 | 2196 | 2209 | +0.6% | 2567 | **+16.9%** | 2179–2202 | 2539–2582 |
| H100 | ECBDL 15M CART | 2749 | 2797 | +1.8% | 2846 | +3.5% | 2737–2767 | 2798–2871 |
| H100 | ECBDL 15M C4.5 | 2786 | 2836 | +1.8% | 2892 | +3.8% | 2783–2806 | 2867–2905 |
| H100 | SOREL 4M CART | 2868 | 2874 | +0.2% | 2940 | +2.5% | 2852–2879 | 2923–2953 |
| H100 | SOREL 4M C4.5 | 3192 | 3195 | +0.1% | 3274 | +2.6% | 3181–3206 | 3239–3292 |
| H100 | chess 2B CART | 1426 | 1443 | +1.2% | 1539 | +7.9% | 1406–1431 | 1522–1544 |
| H100 | chess 2B C4.5 | 1527 | 1535 | +0.5% | 1591 | +4.2% | 1513–1536 | 1582–1601 |
| H100 | HIGGS CART | 175 | 177 | +0.9% | 182 | +3.8% | 172–180 | 178–222 |
| H100 | HIGGS C4.5 | 196 | 198 | +1.1% | 202 | +2.8% | 192–198 | 195–204 |
| A100 | MNIST8M CART | 3136 | 3119 | −0.5% | 2702 | **−13.8%** | 3066–3167 | 2609–2791 |
| A100 | MNIST8M C4.5 | 3128 | 3130 | +0.1% | 2672 | **−14.6%** | 3088–3186 | 2624–2703 |
| A100 | ECBDL 15M CART | 4700 | 4735 | +0.8% | 4802 | +2.2% | 4155–4790 | 4186–4841 |
| A100 | ECBDL 15M C4.5 | 4772 | 4748 | −0.5% | 4705 | −1.4% | 4174–4825 | 4146–4765 |
| A100 | SOREL 4M CART | 4767 | 4772 | +0.1% | 4895 | +2.7% | 4087–4810 | 4222–4958 |
| A100 | SOREL 4M C4.5 | 5135 | 5139 | +0.1% | 5221 | +1.7% | 4491–5168 | 4513–5290 |
| A100 | chess 2B CART | 2120 | 2110 | −0.5% | 2258 | +6.5% | 2085–2149 | 2202–2280 |
| A100 | chess 2B C4.5 | 2258 | 2259 | +0.1% | 2307 | +2.2% | 2235–2297 | 2282–2334 |
| A100 | HIGGS CART | 225 | 229 | +1.7% | 235 | +4.2% | 222–229 | 230–241 |
| A100 | HIGGS C4.5 | 252 | 252 | +0.3% | 256 | +1.9% | 248–270 | 249–257 |

### Why (`--profile`, CART depth 10, one tree each; `data/p13/profile-*.txt`)

| node | dataset | variant | upload wall (s) | copier CPU (s) | H2D bytes (GB) | upload copies (s) | presortSort (s) |
|---|---|---|--:|--:|--:|--:|--:|
| H100 | MNIST8M | ref | 0.74 | 6.4 | 25.4 | 0.65 | 0.38 |
| H100 | MNIST8M | c | 0.76 | 6.8 | 25.4 | 0.66 | 0.23 |
| H100 | MNIST8M | ca | 1.17 | 10.8 | 6.4 | 0.41 | 0.19 |
| A100 | MNIST8M | ref | 1.15 | 10.9 | 25.4 | 1.15 | 0.45 |
| A100 | MNIST8M | ca | 0.70 | 7.6 | 6.4 | 0.40 | 0.25 |
| H100 | ECBDL 15M | ref / ca | 1.02 / 1.21 | 9.2 / 10.7 | 37.9 / 33.7 | 0.91 / 0.85 | 0.47 / 0.44 |
| H100 | SOREL 4M | ref / ca | 1.15 / 1.27 | 10.1 / 10.6 | 38.1 / 37.1 | 1.06 / 0.98 | 0.71 / 0.67 |
| H100 | chess 2B | ref / ca | 0.49 / 0.64 | 5.0 / 5.2 | 16.0 / 16.0 | 0.44 / 0.46 | 0.18 / 0.18 |

* **(c):** the bit range halves MNIST8M's sort (byte values: 15 varying
  bits, 2 radix passes instead of 4). ECBDL and SOREL save 5–10%, and
  chess and HIGGS nothing: their keys vary in all 32 bits. The sort is
  hidden under the upload, so train time does not move. The fused
  copy+fold loop costs a little more than `memcpy` (+0.2–1.8% on the H100).
* **(a):** on the A100, PCIe (about 22 GB/s) is the limit, and 4× fewer
  bytes saves 0.45 s on MNIST8M. On the H100 (about 39 GB/s) the copier
  threads are the limit. Packing (cvttps2dq, compare, narrow, scratch copy)
  costs about 1.7× a plain copy, so the upload is longer even though PCIe
  carries 4× less. Only MNIST8M is integer-valued throughout: 11% of
  ECBDL's bytes pack, 3% of SOREL's, none of chess's or HIGGS's. Those sets
  pay the unpack kernel and the per-part overheads and gain nothing. (These
  jobs had 16 CPUs on a shared node; with more copier threads the H100 loss
  could be smaller, but it would not become a gain.)

## Memory

* Host peak RSS: equal within 0.1% (e.g. MNIST8M 25.30 GB ref and ca on
  the H100; SOREL 4M 37.74 GB both).
* Pinned memory: unchanged (same 4 × 32 MiB staging buffers).
* GPU memory: (c) none. (a) adds a 32 MiB device buffer from the stream pool
  for the upload, freed afterwards, plus 16 MiB of host scratch.

## Notes

* GPU jobs shared hopper and ampere with other agents' jobs (`-c 16
  --oversubscribe`, one GPU each; hopper GPU 0, ampere GPU 0, an A100
  80 GB). In one early ampere run another job took the same A100, and two
  runs failed with "Not enough GPU memory"; those runs are not used.
* Proposal 5 (`t3/reuse-upload-staging-handoff`) changes the staging buffers'
  allocation. This experiment only changes what the copiers write into
  them, so the two would merge without conflict in logic (both touch
  `uploadStaged`).
* Raw data: `docs/experiments/data/p13/` (times CSVs, medians, profile
  summaries, variants/cases/job script).
