### MNIST8M (8.1M rows × 784 features, 10 classes)

| Backend | GPUs | CART mean ± std (s) | CART vs epyc | C4.5 mean ± std (s) | C4.5 vs epyc |
|---|--:|--:|--:|--:|--:|
| epyc `--parallel` (48 threads) | – | 3.005 ± 0.044 | 1.00× | 3.118 ± 0.041 | 1.00× |
| `--gpu-only` | 1 | 1.850 ± 0.010 | 1.62× | 1.833 ± 0.009 | 1.70× |
| `--mgpu` | 1 | 2.087 ± 0.184 | 1.44× | 1.847 ± 0.032 | 1.69× |
| `--mgpu-stream` | 1 | 1.860 ± 0.037 | 1.62× | 1.836 ± 0.006 | 1.70× |
| `--mgpu-compact` | 1 | 7.082 ± 0.050 | 0.42× | 6.858 ± 0.016 | 0.45× |
| `--mgpu` | 2 | 1.070 ± 0.016 | 2.81× | 1.117 ± 0.119 | 2.79× |
| `--mgpu-stream` | 2 | 1.058 ± 0.020 | 2.84× | 1.114 ± 0.082 | 2.80× |
| `--mgpu-compact` | 2 | 3.773 ± 0.027 | 0.80× | 3.853 ± 0.043 | 0.81× |
| `--mgpu` | 3 | 0.906 ± 0.030 | 3.32× | 0.902 ± 0.046 | 3.46× |
| `--mgpu-stream` | 3 | 0.898 ± 0.015 | 3.35× | 0.945 ± 0.040 | 3.30× |
| `--mgpu-compact` | 3 | 2.691 ± 0.039 | 1.12× | 2.931 ± 0.007 | 1.06× |
| `--mgpu` | 4 | 0.774 ± 0.070 | 3.88× | 0.780 ± 0.022 | 4.00× |
| `--mgpu-stream` | 4 | 0.746 ± 0.052 | 4.03× | 0.736 ± 0.022 | 4.23× |
| `--mgpu-compact` | 4 | 2.211 ± 0.055 | 1.36× | 2.410 ± 0.015 | 1.29× |

CART (depth ≤ 10): 13 GPU cases, identical, same as epyc (SHA-256 `68704f653e0057e6…`).

C4.5 (depth ≤ 10): 13 GPU cases, identical, same as epyc (SHA-256 `5638c03fef59ad96…`).

### ECBDL'14 (32.0M rows × 631 features, 2 classes)

| Backend | GPUs | CART mean ± std (s) | CART vs epyc | C4.5 mean ± std (s) | C4.5 vs epyc |
|---|--:|--:|--:|--:|--:|
| epyc `--parallel` (48 threads) | – | 8.555 ± 0.054 | 1.00× | 9.137 ± 0.043 | 1.00× |
| `--gpu-only` | 1 | OOM |  | OOM |  |
| `--mgpu` | 1 | OOM |  | OOM |  |
| `--mgpu-stream` | 1 | 27.032 ± 0.109 | 0.32× | 27.452 ± 0.056 | 0.33× |
| `--mgpu-compact` | 1 | 25.434 ± 0.024 | 0.34× | 20.148 ± 0.007 | 0.45× |
| `--mgpu` | 2 | 2.850 ± 0.245 | 3.00× | 2.857 ± 0.247 | 3.20× |
| `--mgpu-stream` | 2 | 2.833 ± 0.236 | 3.02× | 2.864 ± 0.230 | 3.19× |
| `--mgpu-compact` | 2 | 12.955 ± 0.046 | 0.66× | 10.342 ± 0.264 | 0.88× |
| `--mgpu` | 3 | 2.261 ± 0.019 | 3.78× | 2.279 ± 0.050 | 4.01× |
| `--mgpu-stream` | 3 | 2.187 ± 0.046 | 3.91× | 2.173 ± 0.026 | 4.20× |
| `--mgpu-compact` | 3 | 8.972 ± 0.033 | 0.95× | 7.270 ± 0.021 | 1.26× |
| `--mgpu` | 4 | 1.820 ± 0.118 | 4.70× | 1.751 ± 0.068 | 5.22× |
| `--mgpu-stream` | 4 | 1.794 ± 0.058 | 4.77× | 1.778 ± 0.062 | 5.14× |
| `--mgpu-compact` | 4 | 6.903 ± 0.064 | 1.24× | 5.795 ± 0.047 | 1.58× |

CART (depth ≤ 10): 11 GPU cases, identical, same as epyc (SHA-256 `a32d4652c7aee236…`).

C4.5 (depth ≤ 10): 11 GPU cases, identical, same as epyc (SHA-256 `afff578b474ee0b2…`).

### SOREL-20M (12.7M rows × 2,381 features, 2 classes)

| Backend | GPUs | CART mean ± std (s) | CART vs epyc | C4.5 mean ± std (s) | C4.5 vs epyc |
|---|--:|--:|--:|--:|--:|
| epyc `--parallel` (48 threads) | – | 14.445 ± 0.098 | 1.00× | 14.954 ± 0.058 | 1.00× |
| `--gpu-only` | 1 | OOM |  | OOM |  |
| `--mgpu` | 1 | OOM |  | OOM |  |
| `--mgpu-stream` | 1 | 49.973 ± 0.106 | 0.29× | 50.317 ± 0.072 | 0.30× |
| `--mgpu-compact` | 1 | OOM |  | OOM |  |
| `--mgpu` | 2 | OOM |  | OOM |  |
| `--mgpu-stream` | 2 | 19.059 ± 0.400 | 0.76× | 19.143 ± 0.318 | 0.78× |
| `--mgpu-compact` | 2 | 17.714 ± 0.024 | 0.82× | 14.583 ± 0.194 | 1.03× |
| `--mgpu` | 3 | 3.363 ± 0.106 | 4.30× | 3.566 ± 0.068 | 4.19× |
| `--mgpu-stream` | 3 | 3.388 ± 0.068 | 4.26× | 3.560 ± 0.094 | 4.20× |
| `--mgpu-compact` | 3 | 12.260 ± 0.067 | 1.18× | 10.174 ± 0.083 | 1.47× |
| `--mgpu` | 4 | 2.688 ± 0.010 | 5.37× | 2.736 ± 0.075 | 5.47× |
| `--mgpu-stream` | 4 | 2.578 ± 0.036 | 5.60× | 2.798 ± 0.080 | 5.34× |
| `--mgpu-compact` | 4 | 9.261 ± 0.055 | 1.56× | 7.679 ± 0.018 | 1.95× |

CART (depth ≤ 10): 9 GPU cases, identical, same as epyc (SHA-256 `2121eba4ef674bd1…`).

C4.5 (depth ≤ 10): 9 GPU cases, identical, same as epyc (SHA-256 `c37f682cd50646e8…`).

