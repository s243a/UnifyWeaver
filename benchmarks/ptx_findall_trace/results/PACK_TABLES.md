# Stable packing, store against select: GPU tables

- Commit tested: `376590c186ce772a550a6677741650e791f96942` (branch `feat/ptx-findall-stable-pack`, draft #4596)
- GPU: NVIDIA GeForce GTX 1660 SUPER (6 GB), WSL2; driver 591.74 (CUDA 13.1)
- torch 2.13.0+cu130 13.0; Python 3.10.12; ptxas from /usr/local/cuda-12.6
- Correctness first: `examples/ptx_rows/gpu_check.py` → `PTX_ROWS_GPU PASS 26/26`; `tests.test_ptx_rows.PtxasTest` 5/5 OK
- Every config: 0 wrong rows in every role (count, store, select, at both JIT levels run), outcome ok, nothing capped
- Wall: pack_smoke 19.4 s, pack_public 322.7 s, pack_matched 37.9 s; no other GPU work running
- In the tables, `findall` / `store` is the stored form and `select` the old one. Where select is over 2,000 IR ops, its automatic level resolved to 1 (recorded `jit_opt_level` 1), so the harness ran it once and only the level-1 row appears

Commands (repo root, as in README "Step 4"):

```bash
T=benchmarks/ptx_findall_trace/findall_trace.py; O=~/.cache/ptx_findall_trace
H=benchmarks/ptx_findall_trace/results/stats_bins.json
python3 $T gpu --synthetic powerlaw:2000 --preds kids --M 4,full --R 1024 \
  --compare --jit-levels auto,1 --out $O/pack_smoke.jsonl
python3 $T gpu --synthetic powerlaw:6000 --preds kids,ups --M 4,full --R 1024,16384,262144 \
  --compare --jit-levels auto,1 --cold-alone --out $O/pack_public.jsonl
python3 $T gpu --synthetic matched:6000 --histogram $H --preds kids --M 4,full \
  --R 1024,16384,262144 --compare --jit-levels auto,1 --cold-alone --out $O/pack_matched.jsonl
python3 benchmarks/ptx_findall_trace/report.py $O/pack_smoke.jsonl $O/pack_public.jsonl $O/pack_matched.jsonl
```

## Report output

| workload | pred | M | findall ops | outcome | JIT s findall / count | peak RSS MB | R | kernel ms findall / count | op ms findall / count | e2e ms findall / count | dense / CSR bytes |
|---|---|---:|---:|---|---|---:|---:|---|---|---|---|
| powerlaw:2000 | kids | 4 | 692 | ok | 0.333/0.077 | 878.9 | 1024 | 0.090 / 0.060 | 0.511 / 0.484 | 0.990 / 0.995 | 28,672 / 14,328 |
| powerlaw:2000 | kids | 97 | 689 | ok | 0.3/0.081 | 1299.2 | 1024 | 0.112 / 0.062 | 0.506 / 0.500 | 1.104 / 0.991 | 409,600 / 16,248 |
| powerlaw:6000 | kids | 4 | 1238 | ok | 0.467/0.128 | 1284.8 | 1024 | 0.128 / 0.082 | 0.536 / 0.522 | 1.064 / 1.028 | 28,672 / 14,268 |
| powerlaw:6000 | kids | 4 | 1238 | ok | 0.467/0.128 | 1284.8 | 16384 | 0.710 / 0.243 | 1.095 / 0.600 | 1.763 / 1.165 | 458,752 / 228,036 |
| powerlaw:6000 | kids | 4 | 1238 | ok | 0.467/0.128 | 1284.8 | 262144 | 31.666 / 12.971 | 32.502 / 13.459 | 37.124 / 16.245 | 7,340,032 / 3,648,236 |
| powerlaw:6000 | kids | 175 | 1235 | ok | 0.377/0.202 | 3250.5 | 1024 | 0.178 / 0.084 | 0.575 / 0.559 | 1.262 / 1.081 | 729,088 / 15,624 |
| powerlaw:6000 | kids | 175 | 1235 | ok | 0.377/0.202 | 3250.5 | 16384 | 1.000 / 0.215 | 1.612 / 0.607 | 4.143 / 1.200 | 11,665,408 / 262,236 |
| powerlaw:6000 | kids | 175 | 1235 | ok | 0.377/0.202 | 3250.5 | 262144 | 38.202 / 12.805 | 42.768 / 13.130 | 129.658 / 16.114 | 186,646,528 / 4,193,996 |
| powerlaw:6000 | ups | 4 | 170 | ok | 0.136/0.031 | 784.2 | 1024 | 0.059 / 0.059 | 0.520 / 0.511 | 1.045 / 1.047 | 28,672 / 14,604 |
| powerlaw:6000 | ups | 4 | 170 | ok | 0.136/0.031 | 784.2 | 16384 | 0.068 / 0.067 | 0.535 / 0.526 | 1.134 / 1.074 | 458,752 / 235,024 |
| powerlaw:6000 | ups | 4 | 170 | ok | 0.136/0.031 | 784.2 | 262144 | 0.185 / 0.177 | 0.762 / 0.647 | 2.714 / 1.981 | 7,340,032 / 3,759,004 |
| powerlaw:6000 | ups | 16 | 167 | ok | 0.125/0.031 | 804.7 | 1024 | 0.058 / 0.057 | 0.520 / 0.512 | 1.004 / 0.992 | 77,824 / 39,520 |
| powerlaw:6000 | ups | 16 | 167 | ok | 0.125/0.031 | 804.7 | 16384 | 0.091 / 0.065 | 0.525 / 0.498 | 1.256 / 1.038 | 1,245,184 / 632,088 |
| powerlaw:6000 | ups | 16 | 167 | ok | 0.125/0.031 | 804.7 | 262144 | 0.513 / 0.176 | 1.393 / 0.643 | 5.285 / 1.962 | 19,922,944 / 10,111,128 |
| matched:6000 | kids | 4 | 237 | ok | 0.174/0.031 | 887.3 | 1024 | 0.067 / 0.057 | 0.507 / 0.513 | 1.011 / 1.003 | 28,672 / 14,844 |
| matched:6000 | kids | 4 | 237 | ok | 0.174/0.031 | 887.3 | 16384 | 0.119 / 0.088 | 0.524 / 0.519 | 1.114 / 1.055 | 458,752 / 236,452 |
| matched:6000 | kids | 4 | 237 | ok | 0.174/0.031 | 887.3 | 262144 | 1.015 / 0.457 | 1.587 / 0.914 | 3.672 / 2.330 | 7,340,032 / 3,780,868 |
| matched:6000 | kids | 32 | 234 | ok | 0.128/0.026 | 902.3 | 1024 | 0.074 / 0.057 | 0.514 / 0.508 | 1.029 / 1.003 | 143,360 / 16,520 |
| matched:6000 | kids | 32 | 234 | ok | 0.128/0.026 | 902.3 | 16384 | 0.192 / 0.088 | 0.593 / 0.511 | 1.486 / 1.065 | 2,293,760 / 262,392 |
| matched:6000 | kids | 32 | 234 | ok | 0.128/0.026 | 902.3 | 262144 | 1.985 / 0.455 | 3.223 / 0.936 | 20.544 / 2.478 | 36,700,160 / 4,194,180 |

| workload | pred | M | role | IR ops | JIT level | JIT s alone | RSS MB alone | R | kernel ms | op ms | e2e ms |
|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| powerlaw:2000 | kids | 4 | count | 498 | default | - | - | 1024 | 0.060 | 0.484 | 0.995 |
| powerlaw:2000 | kids | 4 | count | 498 | 1 | - | - | 1024 | 0.061 | 0.502 | 0.987 |
| powerlaw:2000 | kids | 4 | store | 692 | default | - | - | 1024 | 0.090 | 0.511 | 0.990 |
| powerlaw:2000 | kids | 4 | store | 692 | 1 | - | - | 1024 | 0.092 | 0.506 | 1.005 |
| powerlaw:2000 | kids | 4 | select | 1569 | default | - | - | 1024 | 0.081 | 0.508 | 0.995 |
| powerlaw:2000 | kids | 4 | select | 1569 | 1 | - | - | 1024 | 0.085 | 0.509 | 0.990 |
| powerlaw:2000 | kids | 97 | count | 498 | default | - | - | 1024 | 0.062 | 0.500 | 0.991 |
| powerlaw:2000 | kids | 97 | count | 498 | 1 | - | - | 1024 | 0.060 | 0.497 | 0.997 |
| powerlaw:2000 | kids | 97 | store | 689 | default | - | - | 1024 | 0.112 | 0.506 | 1.104 |
| powerlaw:2000 | kids | 97 | store | 689 | 1 | - | - | 1024 | 0.115 | 0.510 | 1.077 |
| powerlaw:2000 | kids | 97 | select | 19701 | 1 | - | - | 1024 | 0.363 | 0.701 | 1.334 |
| powerlaw:6000 | kids | 4 | count | 888 | default | 0.23 | 889.9 | 1024 | 0.082 | 0.522 | 1.028 |
| powerlaw:6000 | kids | 4 | count | 888 | 1 | 0.233 | 890.6 | 1024 | 0.082 | 0.531 | 1.050 |
| powerlaw:6000 | kids | 4 | store | 1238 | default | 0.327 | 892.9 | 1024 | 0.128 | 0.536 | 1.064 |
| powerlaw:6000 | kids | 4 | store | 1238 | 1 | 0.36 | 893.3 | 1024 | 0.131 | 0.555 | 1.024 |
| powerlaw:6000 | kids | 4 | select | 2817 | 1 | 0.856 | 895.8 | 1024 | 0.193 | 0.558 | 1.084 |
| powerlaw:6000 | kids | 4 | count | 888 | default | 0.23 | 889.9 | 16384 | 0.243 | 0.600 | 1.165 |
| powerlaw:6000 | kids | 4 | count | 888 | 1 | 0.233 | 890.6 | 16384 | 0.237 | 0.582 | 1.188 |
| powerlaw:6000 | kids | 4 | store | 1238 | default | 0.327 | 892.9 | 16384 | 0.710 | 1.095 | 1.763 |
| powerlaw:6000 | kids | 4 | store | 1238 | 1 | 0.36 | 893.3 | 16384 | 0.583 | 0.927 | 1.617 |
| powerlaw:6000 | kids | 4 | select | 2817 | 1 | 0.856 | 895.8 | 16384 | 0.660 | 1.004 | 1.727 |
| powerlaw:6000 | kids | 4 | count | 888 | default | 0.23 | 889.9 | 262144 | 12.971 | 13.459 | 16.245 |
| powerlaw:6000 | kids | 4 | count | 888 | 1 | 0.233 | 890.6 | 262144 | 12.622 | 12.987 | 15.328 |
| powerlaw:6000 | kids | 4 | store | 1238 | default | 0.327 | 892.9 | 262144 | 31.666 | 32.502 | 37.124 |
| powerlaw:6000 | kids | 4 | store | 1238 | 1 | 0.36 | 893.3 | 262144 | 33.969 | 34.603 | 39.438 |
| powerlaw:6000 | kids | 4 | select | 2817 | 1 | 0.856 | 895.8 | 262144 | 8.738 | 9.197 | 12.333 |
| powerlaw:6000 | kids | 175 | count | 888 | default | 0.251 | 969.0 | 1024 | 0.084 | 0.559 | 1.081 |
| powerlaw:6000 | kids | 175 | count | 888 | 1 | 0.235 | 970.4 | 1024 | 0.086 | 0.539 | 1.051 |
| powerlaw:6000 | kids | 175 | store | 1235 | default | 0.446 | 973.2 | 1024 | 0.178 | 0.575 | 1.262 |
| powerlaw:6000 | kids | 175 | store | 1235 | 1 | 0.446 | 967.7 | 1024 | 0.183 | 0.575 | 1.263 |
| powerlaw:6000 | kids | 175 | select | 62835 | 1 | 85.012 | 2965.2 | 1024 | 1.522 | 1.913 | 2.787 |
| powerlaw:6000 | kids | 175 | count | 888 | default | 0.251 | 969.0 | 16384 | 0.215 | 0.607 | 1.200 |
| powerlaw:6000 | kids | 175 | count | 888 | 1 | 0.235 | 970.4 | 16384 | 0.209 | 0.575 | 1.186 |
| powerlaw:6000 | kids | 175 | store | 1235 | default | 0.446 | 973.2 | 16384 | 1.000 | 1.612 | 4.143 |
| powerlaw:6000 | kids | 175 | store | 1235 | 1 | 0.446 | 967.7 | 16384 | 1.971 | 2.610 | 5.401 |
| powerlaw:6000 | kids | 175 | select | 62835 | 1 | 85.012 | 2965.2 | 16384 | 7.702 | 8.273 | 11.658 |
| powerlaw:6000 | kids | 175 | count | 888 | default | 0.251 | 969.0 | 262144 | 12.805 | 13.130 | 16.114 |
| powerlaw:6000 | kids | 175 | count | 888 | 1 | 0.235 | 970.4 | 262144 | 12.207 | 13.230 | 15.717 |
| powerlaw:6000 | kids | 175 | store | 1235 | default | 0.446 | 973.2 | 262144 | 38.202 | 42.768 | 129.658 |
| powerlaw:6000 | kids | 175 | store | 1235 | 1 | 0.446 | 967.7 | 262144 | 45.351 | 50.100 | 136.888 |
| powerlaw:6000 | kids | 175 | select | 62835 | 1 | 85.012 | 2965.2 | 262144 | 142.658 | 147.273 | 244.064 |
| powerlaw:6000 | ups | 4 | count | 138 | default | 0.115 | 755.5 | 1024 | 0.059 | 0.511 | 1.047 |
| powerlaw:6000 | ups | 4 | count | 138 | 1 | 0.11 | 739.7 | 1024 | 0.057 | 0.515 | 1.033 |
| powerlaw:6000 | ups | 4 | store | 170 | default | 0.128 | 743.8 | 1024 | 0.059 | 0.520 | 1.045 |
| powerlaw:6000 | ups | 4 | store | 170 | 1 | 0.116 | 740.8 | 1024 | 0.058 | 0.523 | 1.053 |
| powerlaw:6000 | ups | 4 | select | 293 | default | 0.132 | 755.8 | 1024 | 0.059 | 0.524 | 1.047 |
| powerlaw:6000 | ups | 4 | select | 293 | 1 | 0.15 | 740.3 | 1024 | 0.059 | 0.521 | 1.046 |
| powerlaw:6000 | ups | 4 | count | 138 | default | 0.115 | 755.5 | 16384 | 0.067 | 0.526 | 1.074 |
| powerlaw:6000 | ups | 4 | count | 138 | 1 | 0.11 | 739.7 | 16384 | 0.066 | 0.520 | 1.077 |
| powerlaw:6000 | ups | 4 | store | 170 | default | 0.128 | 743.8 | 16384 | 0.068 | 0.535 | 1.134 |
| powerlaw:6000 | ups | 4 | store | 170 | 1 | 0.116 | 740.8 | 16384 | 0.071 | 0.535 | 1.133 |
| powerlaw:6000 | ups | 4 | select | 293 | default | 0.132 | 755.8 | 16384 | 0.070 | 0.535 | 1.131 |
| powerlaw:6000 | ups | 4 | select | 293 | 1 | 0.15 | 740.3 | 16384 | 0.074 | 0.526 | 1.125 |
| powerlaw:6000 | ups | 4 | count | 138 | default | 0.115 | 755.5 | 262144 | 0.177 | 0.647 | 1.981 |
| powerlaw:6000 | ups | 4 | count | 138 | 1 | 0.11 | 739.7 | 262144 | 0.176 | 0.653 | 1.985 |
| powerlaw:6000 | ups | 4 | store | 170 | default | 0.128 | 743.8 | 262144 | 0.185 | 0.762 | 2.714 |
| powerlaw:6000 | ups | 4 | store | 170 | 1 | 0.116 | 740.8 | 262144 | 0.212 | 0.787 | 2.765 |
| powerlaw:6000 | ups | 4 | select | 293 | default | 0.132 | 755.8 | 262144 | 0.247 | 0.843 | 2.807 |
| powerlaw:6000 | ups | 4 | select | 293 | 1 | 0.15 | 740.3 | 262144 | 0.238 | 0.815 | 2.800 |
| powerlaw:6000 | ups | 16 | count | 138 | default | 0.114 | 739.2 | 1024 | 0.057 | 0.512 | 0.992 |
| powerlaw:6000 | ups | 16 | count | 138 | 1 | 0.109 | 790.1 | 1024 | 0.057 | 0.513 | 0.987 |
| powerlaw:6000 | ups | 16 | store | 167 | default | 0.126 | 739.5 | 1024 | 0.058 | 0.520 | 1.004 |
| powerlaw:6000 | ups | 16 | store | 167 | 1 | 0.123 | 739.5 | 1024 | 0.058 | 0.529 | 1.021 |
| powerlaw:6000 | ups | 16 | select | 662 | default | 0.178 | 741.5 | 1024 | 0.061 | 0.521 | 1.004 |
| powerlaw:6000 | ups | 16 | select | 662 | 1 | 0.152 | 793.5 | 1024 | 0.061 | 0.515 | 1.005 |
| powerlaw:6000 | ups | 16 | count | 138 | default | 0.114 | 739.2 | 16384 | 0.065 | 0.498 | 1.038 |
| powerlaw:6000 | ups | 16 | count | 138 | 1 | 0.109 | 790.1 | 16384 | 0.065 | 0.512 | 1.032 |
| powerlaw:6000 | ups | 16 | store | 167 | default | 0.126 | 739.5 | 16384 | 0.091 | 0.525 | 1.256 |
| powerlaw:6000 | ups | 16 | store | 167 | 1 | 0.123 | 739.5 | 16384 | 0.094 | 0.534 | 1.250 |
| powerlaw:6000 | ups | 16 | select | 662 | default | 0.178 | 741.5 | 16384 | 0.101 | 0.537 | 1.239 |
| powerlaw:6000 | ups | 16 | select | 662 | 1 | 0.152 | 793.5 | 16384 | 0.104 | 0.518 | 1.242 |
| powerlaw:6000 | ups | 16 | count | 138 | default | 0.114 | 739.2 | 262144 | 0.176 | 0.643 | 1.962 |
| powerlaw:6000 | ups | 16 | count | 138 | 1 | 0.109 | 790.1 | 262144 | 0.178 | 0.623 | 1.990 |
| powerlaw:6000 | ups | 16 | store | 167 | default | 0.126 | 739.5 | 262144 | 0.513 | 1.393 | 5.285 |
| powerlaw:6000 | ups | 16 | store | 167 | 1 | 0.123 | 739.5 | 262144 | 0.559 | 1.441 | 5.501 |
| powerlaw:6000 | ups | 16 | select | 662 | default | 0.178 | 741.5 | 262144 | 0.512 | 1.378 | 5.437 |
| powerlaw:6000 | ups | 16 | select | 662 | 1 | 0.152 | 793.5 | 262144 | 0.510 | 1.379 | 5.299 |
| matched:6000 | kids | 4 | count | 173 | default | 0.111 | 762.8 | 1024 | 0.057 | 0.513 | 1.003 |
| matched:6000 | kids | 4 | count | 173 | 1 | 0.114 | 761.6 | 1024 | 0.055 | 0.499 | 0.993 |
| matched:6000 | kids | 4 | store | 237 | default | 0.125 | 761.8 | 1024 | 0.067 | 0.507 | 1.011 |
| matched:6000 | kids | 4 | store | 237 | 1 | 0.129 | 852.0 | 1024 | 0.069 | 0.508 | 1.012 |
| matched:6000 | kids | 4 | select | 529 | default | 0.151 | 758.4 | 1024 | 0.063 | 0.499 | 1.002 |
| matched:6000 | kids | 4 | select | 529 | 1 | 0.135 | 762.3 | 1024 | 0.064 | 0.510 | 1.019 |
| matched:6000 | kids | 4 | count | 173 | default | 0.111 | 762.8 | 16384 | 0.088 | 0.519 | 1.055 |
| matched:6000 | kids | 4 | count | 173 | 1 | 0.114 | 761.6 | 16384 | 0.087 | 0.493 | 1.051 |
| matched:6000 | kids | 4 | store | 237 | default | 0.125 | 761.8 | 16384 | 0.119 | 0.524 | 1.114 |
| matched:6000 | kids | 4 | store | 237 | 1 | 0.129 | 852.0 | 16384 | 0.121 | 0.512 | 1.119 |
| matched:6000 | kids | 4 | select | 529 | default | 0.151 | 758.4 | 16384 | 0.125 | 0.527 | 1.114 |
| matched:6000 | kids | 4 | select | 529 | 1 | 0.135 | 762.3 | 16384 | 0.123 | 0.520 | 1.123 |
| matched:6000 | kids | 4 | count | 173 | default | 0.111 | 762.8 | 262144 | 0.457 | 0.914 | 2.330 |
| matched:6000 | kids | 4 | count | 173 | 1 | 0.114 | 761.6 | 262144 | 0.451 | 0.899 | 2.321 |
| matched:6000 | kids | 4 | store | 237 | default | 0.125 | 761.8 | 262144 | 1.015 | 1.587 | 3.672 |
| matched:6000 | kids | 4 | store | 237 | 1 | 0.129 | 852.0 | 262144 | 1.020 | 1.587 | 3.651 |
| matched:6000 | kids | 4 | select | 529 | default | 0.151 | 758.4 | 262144 | 0.883 | 1.478 | 3.688 |
| matched:6000 | kids | 4 | select | 529 | 1 | 0.135 | 762.3 | 262144 | 0.876 | 1.433 | 3.440 |
| matched:6000 | kids | 32 | count | 173 | default | 0.108 | 764.3 | 1024 | 0.057 | 0.508 | 1.003 |
| matched:6000 | kids | 32 | count | 173 | 1 | 0.105 | 765.3 | 1024 | 0.057 | 0.513 | 1.003 |
| matched:6000 | kids | 32 | store | 234 | default | 0.122 | 796.9 | 1024 | 0.074 | 0.514 | 1.029 |
| matched:6000 | kids | 32 | store | 234 | 1 | 0.125 | 767.0 | 1024 | 0.076 | 0.517 | 1.033 |
| matched:6000 | kids | 32 | select | 2346 | 1 | 0.272 | 772.3 | 1024 | 0.093 | 0.513 | 1.019 |
| matched:6000 | kids | 32 | count | 173 | default | 0.108 | 764.3 | 16384 | 0.088 | 0.511 | 1.065 |
| matched:6000 | kids | 32 | count | 173 | 1 | 0.105 | 765.3 | 16384 | 0.088 | 0.509 | 1.066 |
| matched:6000 | kids | 32 | store | 234 | default | 0.122 | 796.9 | 16384 | 0.192 | 0.593 | 1.486 |
| matched:6000 | kids | 32 | store | 234 | 1 | 0.125 | 767.0 | 16384 | 0.264 | 0.662 | 1.582 |
| matched:6000 | kids | 32 | select | 2346 | 1 | 0.272 | 772.3 | 16384 | 0.223 | 0.614 | 1.532 |
| matched:6000 | kids | 32 | count | 173 | default | 0.108 | 764.3 | 262144 | 0.455 | 0.936 | 2.478 |
| matched:6000 | kids | 32 | count | 173 | 1 | 0.105 | 765.3 | 262144 | 0.453 | 0.936 | 2.498 |
| matched:6000 | kids | 32 | store | 234 | default | 0.122 | 796.9 | 262144 | 1.985 | 3.223 | 20.544 |
| matched:6000 | kids | 32 | store | 234 | 1 | 0.125 | 767.0 | 262144 | 2.794 | 4.031 | 21.474 |
| matched:6000 | kids | 32 | select | 2346 | 1 | 0.272 | 772.3 | 262144 | 1.992 | 3.265 | 20.506 |
