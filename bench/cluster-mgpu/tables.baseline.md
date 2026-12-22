### MNIST8M (8.1M rows × 784 features, 10 classes)

| Backend | GPUs | CART mean ± std (s) | CART vs epyc | C4.5 mean ± std (s) | C4.5 vs epyc |
|---|--:|--:|--:|--:|--:|
| epyc `--parallel` (48 threads) | – | 3.005 ± 0.044 | 1.00× | 3.118 ± 0.041 | 1.00× |
| `--gpu-only` | 1 | 1.836 ± 0.005 | 1.64× | 1.854 ± 0.014 | 1.68× |
| `--mgpu` | 1 | 1.884 ± 0.009 | 1.60× | 1.840 ± 0.007 | 1.69× |
| `--mgpu-stream` | 1 | 1.863 ± 0.010 | 1.61× | 2.115 ± 0.196 | 1.47× |
| `--mgpu-compact` | 1 | 10.712 ± 0.010 | 0.28× | 9.778 ± 0.021 | 0.32× |
| `--mgpu` | 2 | 1.058 ± 0.013 | 2.84× | 1.062 ± 0.015 | 2.94× |
| `--mgpu-stream` | 2 | 1.139 ± 0.142 | 2.64× | 1.083 ± 0.030 | 2.88× |
| `--mgpu-compact` | 2 | 5.613 ± 0.040 | 0.54× | 5.095 ± 0.030 | 0.61× |
| `--mgpu` | 3 | 0.905 ± 0.027 | 3.32× | 0.918 ± 0.031 | 3.40× |
| `--mgpu-stream` | 3 | 0.961 ± 0.027 | 3.13× | 0.924 ± 0.021 | 3.37× |
| `--mgpu-compact` | 3 | 3.920 ± 0.024 | 0.77× | 3.599 ± 0.015 | 0.87× |
| `--mgpu` | 4 | 0.775 ± 0.027 | 3.87× | 0.822 ± 0.063 | 3.79× |
| `--mgpu-stream` | 4 | 0.796 ± 0.025 | 3.77× | 0.811 ± 0.042 | 3.85× |
| `--mgpu-compact` | 4 | 3.074 ± 0.053 | 0.98× | 2.820 ± 0.038 | 1.11× |

CART (depth ≤ 10): 13 GPU cases, identical, same as epyc (SHA-256 `68704f653e0057e6…`).

C4.5 (depth ≤ 10): 13 GPU cases, identical, same as epyc (SHA-256 `5638c03fef59ad96…`).

### ECBDL'14 (32.0M rows × 631 features, 2 classes)

| Backend | GPUs | CART mean ± std (s) | CART vs epyc | C4.5 mean ± std (s) | C4.5 vs epyc |
|---|--:|--:|--:|--:|--:|
| epyc `--parallel` (48 threads) | – | 8.555 ± 0.054 | 1.00× | 9.137 ± 0.043 | 1.00× |
| `--gpu-only` | 1 | OOM |  | OOM |  |
| `--mgpu` | 1 | OOM |  | OOM |  |
| `--mgpu-stream` | 1 | 33.451 ± 0.195 | 0.26× | 33.423 ± 0.199 | 0.27× |
| `--mgpu-compact` | 1 | 28.733 ± 0.220 | 0.30× | 22.718 ± 0.056 | 0.40× |
| `--mgpu` | 2 | 2.817 ± 0.221 | 3.04× | 2.718 ± 0.229 | 3.36× |
| `--mgpu-stream` | 2 | 2.832 ± 0.243 | 3.02× | 2.847 ± 0.215 | 3.21× |
| `--mgpu-compact` | 2 | 14.161 ± 0.072 | 0.60× | 11.066 ± 0.041 | 0.83× |
| `--mgpu` | 3 | 2.167 ± 0.024 | 3.95× | 2.178 ± 0.030 | 4.20× |
| `--mgpu-stream` | 3 | 2.202 ± 0.023 | 3.89× | 2.181 ± 0.042 | 4.19× |
| `--mgpu-compact` | 3 | 9.836 ± 0.028 | 0.87× | 7.794 ± 0.050 | 1.17× |
| `--mgpu` | 4 | 1.785 ± 0.065 | 4.79× | 1.797 ± 0.048 | 5.08× |
| `--mgpu-stream` | 4 | 1.768 ± 0.053 | 4.84× | 1.782 ± 0.032 | 5.13× |
| `--mgpu-compact` | 4 | 7.518 ± 0.055 | 1.14× | 5.980 ± 0.050 | 1.53× |

CART (depth ≤ 10): 11 GPU cases, identical, same as epyc (SHA-256 `a32d4652c7aee236…`).

C4.5 (depth ≤ 10): 11 GPU cases, identical, same as epyc (SHA-256 `afff578b474ee0b2…`).

### SOREL-20M (12.7M rows × 2,381 features, 2 classes)

| Backend | GPUs | CART mean ± std (s) | CART vs epyc | C4.5 mean ± std (s) | C4.5 vs epyc |
|---|--:|--:|--:|--:|--:|
| epyc `--parallel` (48 threads) | – | 14.445 ± 0.098 | 1.00× | 14.954 ± 0.058 | 1.00× |
| `--gpu-only` | 1 | OOM |  | OOM |  |
| `--mgpu` | 1 | OOM |  | OOM |  |
| `--mgpu-stream` | 1 | 62.487 ± 0.230 | 0.23× | 66.184 ± 0.049 | 0.23× |
| `--mgpu-compact` | 1 | OOM |  | OOM |  |
| `--mgpu` | 2 | OOM |  | OOM |  |
| `--mgpu-stream` | 2 | 19.066 ± 0.101 | 0.76× | 23.359 ± 0.540 | 0.64× |
| `--mgpu-compact` | 2 | 19.659 ± 0.075 | 0.73× | 21.643 ± 0.253 | 0.69× |
| `--mgpu` | 3 | 3.419 ± 0.048 | 4.23× | 7.195 ± 0.283 | 2.08× |
| `--mgpu-stream` | 3 | 3.552 ± 0.057 | 4.07× | 7.966 ± 0.992 | 1.88× |
| `--mgpu-compact` | 3 | 13.451 ± 0.033 | 1.07× | 15.351 ± 0.145 | 0.97× |
| `--mgpu` | 4 | 2.647 ± 0.065 | 5.46× | 7.054 ± 0.870 | 2.12× |
| `--mgpu-stream` | 4 | 2.700 ± 0.088 | 5.35× | 6.739 ± 0.406 | 2.22× |
| `--mgpu-compact` | 4 | 10.276 ± 0.028 | 1.41× | 12.615 ± 0.460 | 1.19× |

CART (depth ≤ 10): 9 GPU cases, identical, same as epyc (SHA-256 `2121eba4ef674bd1…`).

C4.5 (depth ≤ 10): 9 GPU cases, identical, same as epyc (SHA-256 `c37f682cd50646e8…`).

