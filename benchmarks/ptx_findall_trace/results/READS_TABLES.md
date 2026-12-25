# Second GPU run: guarded reads, two by two

- Commit tested: `a3ffc6bb63f9002af77b36348b8db86364994aa5` (branch `feat/ptx-findall-stable-pack`, draft #4596)
- GPU: NVIDIA GeForce GTX 1660 SUPER (6 GB), WSL2; driver 591.74 (CUDA 13.1)
- torch 2.13.0+cu130; Python 3.10.12; ptxas: Build cuda_12.6.r12.6/compiler.35059454_0
- Correctness first: `examples/ptx_rows/gpu_check.py` → `PTX_ROWS_GPU PASS 26/26` (5:47); `tests.test_ptx_rows.PtxasTest` 5/5 OK (42 s)
- Every config: 0 wrong rows in every role (count, store, store with all reads, select, select with all reads, at each JIT level run), outcome ok. No run reached the 600 s or 6 GB cap, so no record is censored
- Wall (no other GPU work running): powerlaw:6000 M=4 71.6 s; matched:6000 full 30.5 s; dense:6000:32 full 31.4 s; powerlaw:6000 full 463.3 s (peak RSS 3.72 GB)
- In the report, `store` and `select` are the guarded forms, and `, all reads` the same packing with every value cell loaded. As before, select over 2,000 IR ops resolves its automatic JIT level to 1 and is run once

## Machine-code loads (`sass_loads.py powerlaw:6000 4`)

| role | ptxas | LDG | predicated LDG | BRA |
|---|---|---:|---:|---:|
| findall | -O3 | 351 | 175 | 4 |
| findall | -O1 | 351 | 175 | 2 |
| count | -O3 | 176 | 0 | 1 |
| count | -O1 | 176 | 0 | 1 |
| select | -O3 | 351 | 175 | 1 |
| select | -O1 | 351 | 175 | 1 |
| findall_all | -O3 | 351 | 0 | 4 |
| findall_all | -O1 | 351 | 0 | 2 |
| select_all | -O3 | 351 | 0 | 1 |
| select_all | -O1 | 351 | 0 | 1 |

**Predicated or branched?** Predicated. In the guarded listings (`findall_O3/O1`, `select_O3/O1`), 175 of the 351 global loads carry a guard predicate (`@P0`–`@P6 LDG.E.SYS ...`). The other 176 are plain: the flag loads and the per-row input. There is no branch around them. The few `BRA` in each kernel sit in its last stretch (for example lines 9557–9643 of about 9,650 in `findall_O3.sass`): the loop back and the trailing self-branch, not a jump over a value load. The `_all` listings have the same 351 loads with 0 predicated, and the count kernel has 176 plain loads. So ptxas kept the guard as predication at both -O3 and -O1. A predicated-off load issues no memory request, which matches the timings. The listings stay in `~/.cache/ptx_findall_trace/sass/` and are not committed.

## Commands (repo root, as in README "Second GPU run: guarded reads, two by two")

```bash
T=benchmarks/ptx_findall_trace/findall_trace.py; O=~/.cache/ptx_findall_trace
H=benchmarks/ptx_findall_trace/results/stats_bins.json
B="--preds kids --R 1024,16384,262144 --compare --reads both --jit-levels auto,1 --cold-alone"
python3 examples/ptx_rows/gpu_check.py
python3 benchmarks/ptx_findall_trace/sass_loads.py powerlaw:6000 4 $O/sass
python3 $T gpu --synthetic powerlaw:6000 --M 4 $B --out $O/reads.jsonl
python3 $T gpu --synthetic matched:6000 --histogram $H --M full $B --out $O/reads.jsonl
python3 $T gpu --synthetic dense:6000:32 --M full $B --out $O/reads.jsonl
python3 $T gpu --synthetic powerlaw:6000 --M full $B --out $O/reads.jsonl
python3 benchmarks/ptx_findall_trace/report.py $O/reads.jsonl
python3 -m unittest tests.test_ptx_rows.PtxasTest -v
```

## Report output

| workload | pred | M | findall ops | outcome | JIT s findall / count | peak RSS MB | R | kernel ms findall / count | op ms findall / count | e2e ms findall / count | dense / CSR bytes |
|---|---|---:|---:|---|---|---:|---:|---|---|---|---|
| powerlaw:6000 | kids | 4 | 1238 | ok | 0.542/0.259 | 1587.3 | 1024 | 0.128 / 0.086 | 0.544 / 0.540 | 1.011 / 1.009 | 28,672 / 14,268 |
| powerlaw:6000 | kids | 4 | 1238 | ok | 0.542/0.259 | 1587.3 | 16384 | 0.216 / 0.215 | 0.555 / 0.556 | 1.098 / 1.032 | 458,752 / 228,036 |
| powerlaw:6000 | kids | 4 | 1238 | ok | 0.542/0.259 | 1587.3 | 262144 | 12.075 / 12.422 | 12.649 / 13.362 | 15.045 / 15.082 | 7,340,032 / 3,648,236 |
| matched:6000 | kids | 32 | 234 | ok | 0.128/0.026 | 961.9 | 1024 | 0.073 / 0.057 | 0.517 / 0.511 | 0.949 / 0.929 | 143,360 / 16,520 |
| matched:6000 | kids | 32 | 234 | ok | 0.128/0.026 | 961.9 | 16384 | 0.163 / 0.087 | 0.556 / 0.504 | 1.355 / 0.973 | 2,293,760 / 262,392 |
| matched:6000 | kids | 32 | 234 | ok | 0.128/0.026 | 961.9 | 262144 | 1.338 / 0.455 | 2.575 / 0.931 | 17.771 / 2.263 | 36,700,160 / 4,194,180 |
| dense:6000:32 | kids | 32 | 234 | ok | 0.121/0.024 | 992.6 | 1024 | 0.066 / 0.054 | 0.517 / 0.515 | 0.957 / 0.934 | 143,360 / 143,364 |
| dense:6000:32 | kids | 32 | 234 | ok | 0.121/0.024 | 992.6 | 16384 | 0.296 / 0.059 | 0.689 / 0.509 | 1.486 / 0.987 | 2,293,760 / 2,293,764 |
| dense:6000:32 | kids | 32 | 234 | ok | 0.121/0.024 | 992.6 | 262144 | 4.099 / 0.117 | 5.359 / 0.599 | 21.250 / 1.980 | 36,700,160 / 36,700,164 |
| powerlaw:6000 | kids | 175 | 1235 | ok | 0.395/0.256 | 3630.2 | 1024 | 0.153 / 0.082 | 0.569 / 0.518 | 1.123 / 1.021 | 729,088 / 15,624 |
| powerlaw:6000 | kids | 175 | 1235 | ok | 0.395/0.256 | 3630.2 | 16384 | 0.753 / 0.221 | 1.390 / 0.611 | 3.781 / 1.121 | 11,665,408 / 262,236 |
| powerlaw:6000 | kids | 175 | 1235 | ok | 0.395/0.256 | 3630.2 | 262144 | 16.585 / 12.609 | 21.246 / 13.554 | 103.342 / 15.150 | 186,646,528 / 4,193,996 |

| workload | pred | M | role | IR ops | JIT level | JIT s alone | RSS MB alone | R | kernel ms | op ms | e2e ms |
|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| powerlaw:6000 | kids | 4 | count | 888 | default | 0.216 | 930.5 | 1024 | 0.086 | 0.540 | 1.009 |
| powerlaw:6000 | kids | 4 | count | 888 | 1 | 0.206 | 930.9 | 1024 | 0.083 | 0.536 | 0.954 |
| powerlaw:6000 | kids | 4 | store | 1238 | default | 0.428 | 929.4 | 1024 | 0.128 | 0.544 | 1.011 |
| powerlaw:6000 | kids | 4 | store | 1238 | 1 | 0.375 | 928.3 | 1024 | 0.144 | 0.520 | 1.042 |
| powerlaw:6000 | kids | 4 | store, all reads | 1238 | default | 0.312 | 931.2 | 1024 | 0.139 | 0.546 | 1.016 |
| powerlaw:6000 | kids | 4 | store, all reads | 1238 | 1 | 0.334 | 931.3 | 1024 | 0.131 | 0.523 | 1.039 |
| powerlaw:6000 | kids | 4 | select | 2817 | 1 | 0.983 | 949.7 | 1024 | 0.187 | 0.547 | 1.073 |
| powerlaw:6000 | kids | 4 | select, all reads | 2817 | 1 | 0.767 | 943.3 | 1024 | 0.198 | 0.575 | 1.054 |
| powerlaw:6000 | kids | 4 | count | 888 | default | 0.216 | 930.5 | 16384 | 0.215 | 0.556 | 1.032 |
| powerlaw:6000 | kids | 4 | count | 888 | 1 | 0.206 | 930.9 | 16384 | 0.206 | 0.531 | 1.038 |
| powerlaw:6000 | kids | 4 | store | 1238 | default | 0.428 | 929.4 | 16384 | 0.216 | 0.555 | 1.098 |
| powerlaw:6000 | kids | 4 | store | 1238 | 1 | 0.375 | 928.3 | 16384 | 0.216 | 0.564 | 1.101 |
| powerlaw:6000 | kids | 4 | store, all reads | 1238 | default | 0.312 | 931.2 | 16384 | 0.682 | 1.023 | 1.594 |
| powerlaw:6000 | kids | 4 | store, all reads | 1238 | 1 | 0.334 | 931.3 | 16384 | 0.537 | 0.859 | 1.432 |
| powerlaw:6000 | kids | 4 | select | 2817 | 1 | 0.983 | 949.7 | 16384 | 0.632 | 0.972 | 1.535 |
| powerlaw:6000 | kids | 4 | select, all reads | 2817 | 1 | 0.767 | 943.3 | 16384 | 0.592 | 0.920 | 1.493 |
| powerlaw:6000 | kids | 4 | count | 888 | default | 0.216 | 930.5 | 262144 | 12.422 | 13.362 | 15.082 |
| powerlaw:6000 | kids | 4 | count | 888 | 1 | 0.206 | 930.9 | 262144 | 12.667 | 13.401 | 15.305 |
| powerlaw:6000 | kids | 4 | store | 1238 | default | 0.428 | 929.4 | 262144 | 12.075 | 12.649 | 15.045 |
| powerlaw:6000 | kids | 4 | store | 1238 | 1 | 0.375 | 928.3 | 262144 | 12.343 | 13.010 | 15.419 |
| powerlaw:6000 | kids | 4 | store, all reads | 1238 | default | 0.312 | 931.2 | 262144 | 31.778 | 32.335 | 34.968 |
| powerlaw:6000 | kids | 4 | store, all reads | 1238 | 1 | 0.334 | 931.3 | 262144 | 33.989 | 34.590 | 37.164 |
| powerlaw:6000 | kids | 4 | select | 2817 | 1 | 0.983 | 949.7 | 262144 | 9.409 | 9.848 | 12.281 |
| powerlaw:6000 | kids | 4 | select, all reads | 2817 | 1 | 0.767 | 943.3 | 262144 | 8.669 | 9.323 | 11.678 |
| matched:6000 | kids | 32 | count | 173 | default | 0.104 | 821.6 | 1024 | 0.057 | 0.511 | 0.929 |
| matched:6000 | kids | 32 | count | 173 | 1 | 0.103 | 818.5 | 1024 | 0.057 | 0.509 | 0.930 |
| matched:6000 | kids | 32 | store | 234 | default | 0.121 | 869.7 | 1024 | 0.073 | 0.517 | 0.949 |
| matched:6000 | kids | 32 | store | 234 | 1 | 0.125 | 869.3 | 1024 | 0.074 | 0.511 | 0.960 |
| matched:6000 | kids | 32 | store, all reads | 234 | default | 0.109 | 869.7 | 1024 | 0.074 | 0.512 | 0.960 |
| matched:6000 | kids | 32 | store, all reads | 234 | 1 | 0.119 | 870.5 | 1024 | 0.075 | 0.519 | 0.949 |
| matched:6000 | kids | 32 | select | 2346 | 1 | 0.283 | 786.0 | 1024 | 0.087 | 0.519 | 0.950 |
| matched:6000 | kids | 32 | select, all reads | 2346 | 1 | 0.257 | 875.1 | 1024 | 0.093 | 0.510 | 0.950 |
| matched:6000 | kids | 32 | count | 173 | default | 0.104 | 821.6 | 16384 | 0.087 | 0.504 | 0.973 |
| matched:6000 | kids | 32 | count | 173 | 1 | 0.103 | 818.5 | 16384 | 0.088 | 0.492 | 0.971 |
| matched:6000 | kids | 32 | store | 234 | default | 0.121 | 869.7 | 16384 | 0.163 | 0.556 | 1.355 |
| matched:6000 | kids | 32 | store | 234 | 1 | 0.125 | 869.3 | 16384 | 0.201 | 0.612 | 1.419 |
| matched:6000 | kids | 32 | store, all reads | 234 | default | 0.109 | 869.7 | 16384 | 0.191 | 0.585 | 1.382 |
| matched:6000 | kids | 32 | store, all reads | 234 | 1 | 0.119 | 870.5 | 16384 | 0.265 | 0.649 | 1.438 |
| matched:6000 | kids | 32 | select | 2346 | 1 | 0.283 | 786.0 | 16384 | 0.240 | 0.644 | 1.442 |
| matched:6000 | kids | 32 | select, all reads | 2346 | 1 | 0.257 | 875.1 | 16384 | 0.221 | 0.620 | 1.420 |
| matched:6000 | kids | 32 | count | 173 | default | 0.104 | 821.6 | 262144 | 0.455 | 0.931 | 2.263 |
| matched:6000 | kids | 32 | count | 173 | 1 | 0.103 | 818.5 | 262144 | 0.456 | 0.928 | 2.258 |
| matched:6000 | kids | 32 | store | 234 | default | 0.121 | 869.7 | 262144 | 1.338 | 2.575 | 17.771 |
| matched:6000 | kids | 32 | store | 234 | 1 | 0.125 | 869.3 | 262144 | 1.484 | 2.738 | 17.963 |
| matched:6000 | kids | 32 | store, all reads | 234 | default | 0.109 | 869.7 | 262144 | 1.990 | 3.264 | 18.500 |
| matched:6000 | kids | 32 | store, all reads | 234 | 1 | 0.119 | 870.5 | 262144 | 2.775 | 4.025 | 19.288 |
| matched:6000 | kids | 32 | select | 2346 | 1 | 0.283 | 786.0 | 262144 | 2.533 | 3.812 | 19.023 |
| matched:6000 | kids | 32 | select, all reads | 2346 | 1 | 0.257 | 875.1 | 262144 | 2.003 | 3.253 | 18.574 |
| dense:6000:32 | kids | 32 | count | 173 | default | 0.102 | 811.6 | 1024 | 0.054 | 0.515 | 0.934 |
| dense:6000:32 | kids | 32 | count | 173 | 1 | 0.099 | 858.3 | 1024 | 0.054 | 0.510 | 0.930 |
| dense:6000:32 | kids | 32 | store | 234 | default | 0.123 | 790.4 | 1024 | 0.066 | 0.517 | 0.957 |
| dense:6000:32 | kids | 32 | store | 234 | 1 | 0.121 | 790.7 | 1024 | 0.070 | 0.519 | 0.962 |
| dense:6000:32 | kids | 32 | store, all reads | 234 | default | 0.113 | 791.4 | 1024 | 0.061 | 0.518 | 0.953 |
| dense:6000:32 | kids | 32 | store, all reads | 234 | 1 | 0.117 | 803.5 | 1024 | 0.065 | 0.519 | 0.956 |
| dense:6000:32 | kids | 32 | select | 2346 | 1 | 0.301 | 805.3 | 1024 | 0.076 | 0.520 | 0.954 |
| dense:6000:32 | kids | 32 | select, all reads | 2346 | 1 | 0.26 | 804.3 | 1024 | 0.075 | 0.530 | 0.957 |
| dense:6000:32 | kids | 32 | count | 173 | default | 0.102 | 811.6 | 16384 | 0.059 | 0.509 | 0.987 |
| dense:6000:32 | kids | 32 | count | 173 | 1 | 0.099 | 858.3 | 16384 | 0.060 | 0.490 | 0.980 |
| dense:6000:32 | kids | 32 | store | 234 | default | 0.123 | 790.4 | 16384 | 0.296 | 0.689 | 1.486 |
| dense:6000:32 | kids | 32 | store | 234 | 1 | 0.121 | 790.7 | 16384 | 0.299 | 0.695 | 1.494 |
| dense:6000:32 | kids | 32 | store, all reads | 234 | default | 0.113 | 791.4 | 16384 | 0.240 | 0.645 | 1.437 |
| dense:6000:32 | kids | 32 | store, all reads | 234 | 1 | 0.117 | 803.5 | 16384 | 0.286 | 0.679 | 1.495 |
| dense:6000:32 | kids | 32 | select | 2346 | 1 | 0.301 | 805.3 | 16384 | 0.200 | 0.604 | 1.389 |
| dense:6000:32 | kids | 32 | select, all reads | 2346 | 1 | 0.26 | 804.3 | 16384 | 0.193 | 0.587 | 1.383 |
| dense:6000:32 | kids | 32 | count | 173 | default | 0.102 | 811.6 | 262144 | 0.117 | 0.599 | 1.980 |
| dense:6000:32 | kids | 32 | count | 173 | 1 | 0.099 | 858.3 | 262144 | 0.106 | 0.604 | 1.955 |
| dense:6000:32 | kids | 32 | store | 234 | default | 0.123 | 790.4 | 262144 | 4.099 | 5.359 | 21.250 |
| dense:6000:32 | kids | 32 | store | 234 | 1 | 0.121 | 790.7 | 262144 | 4.155 | 5.419 | 21.058 |
| dense:6000:32 | kids | 32 | store, all reads | 234 | default | 0.113 | 791.4 | 262144 | 3.831 | 5.107 | 20.791 |
| dense:6000:32 | kids | 32 | store, all reads | 234 | 1 | 0.117 | 803.5 | 262144 | 4.199 | 5.457 | 21.257 |
| dense:6000:32 | kids | 32 | select | 2346 | 1 | 0.301 | 805.3 | 262144 | 1.678 | 2.940 | 18.247 |
| dense:6000:32 | kids | 32 | select, all reads | 2346 | 1 | 0.26 | 804.3 | 262144 | 1.704 | 2.985 | 18.603 |
| powerlaw:6000 | kids | 175 | count | 888 | default | 0.223 | 1086.7 | 1024 | 0.082 | 0.518 | 1.021 |
| powerlaw:6000 | kids | 175 | count | 888 | 1 | 0.207 | 1086.0 | 1024 | 0.083 | 0.530 | 0.998 |
| powerlaw:6000 | kids | 175 | store | 1235 | default | 0.527 | 1080.3 | 1024 | 0.153 | 0.569 | 1.123 |
| powerlaw:6000 | kids | 175 | store | 1235 | 1 | 0.468 | 1085.2 | 1024 | 0.160 | 0.534 | 1.161 |
| powerlaw:6000 | kids | 175 | store, all reads | 1235 | default | 0.314 | 1085.3 | 1024 | 0.151 | 0.539 | 1.106 |
| powerlaw:6000 | kids | 175 | store, all reads | 1235 | 1 | 0.395 | 1088.8 | 1024 | 0.156 | 0.534 | 1.140 |
| powerlaw:6000 | kids | 175 | select | 62835 | 1 | 76.335 | 3086.6 | 1024 | 1.200 | 1.578 | 2.145 |
| powerlaw:6000 | kids | 175 | select, all reads | 62835 | 1 | 81.309 | 3081.6 | 1024 | 1.224 | 1.614 | 2.222 |
| powerlaw:6000 | kids | 175 | count | 888 | default | 0.223 | 1086.7 | 16384 | 0.221 | 0.611 | 1.121 |
| powerlaw:6000 | kids | 175 | count | 888 | 1 | 0.207 | 1086.0 | 16384 | 0.206 | 0.592 | 1.147 |
| powerlaw:6000 | kids | 175 | store | 1235 | default | 0.527 | 1080.3 | 16384 | 0.753 | 1.390 | 3.781 |
| powerlaw:6000 | kids | 175 | store | 1235 | 1 | 0.468 | 1085.2 | 16384 | 1.890 | 2.526 | 5.039 |
| powerlaw:6000 | kids | 175 | store, all reads | 1235 | default | 0.314 | 1085.3 | 16384 | 1.007 | 1.648 | 4.048 |
| powerlaw:6000 | kids | 175 | store, all reads | 1235 | 1 | 0.395 | 1088.8 | 16384 | 1.944 | 2.556 | 5.004 |
| powerlaw:6000 | kids | 175 | select | 62835 | 1 | 76.335 | 3086.6 | 16384 | 7.704 | 8.369 | 11.129 |
| powerlaw:6000 | kids | 175 | select, all reads | 62835 | 1 | 81.309 | 3081.6 | 16384 | 7.793 | 8.308 | 11.062 |
| powerlaw:6000 | kids | 175 | count | 888 | default | 0.223 | 1086.7 | 262144 | 12.609 | 13.554 | 15.150 |
| powerlaw:6000 | kids | 175 | count | 888 | 1 | 0.207 | 1086.0 | 262144 | 12.371 | 12.948 | 14.723 |
| powerlaw:6000 | kids | 175 | store | 1235 | default | 0.527 | 1080.3 | 262144 | 16.585 | 21.246 | 103.342 |
| powerlaw:6000 | kids | 175 | store | 1235 | 1 | 0.468 | 1085.2 | 262144 | 24.950 | 29.453 | 111.472 |
| powerlaw:6000 | kids | 175 | store, all reads | 1235 | default | 0.314 | 1085.3 | 262144 | 38.291 | 43.019 | 125.257 |
| powerlaw:6000 | kids | 175 | store, all reads | 1235 | 1 | 0.395 | 1088.8 | 262144 | 45.651 | 50.152 | 132.559 |
| powerlaw:6000 | kids | 175 | select | 62835 | 1 | 76.335 | 3086.6 | 262144 | 132.365 | 136.525 | 218.841 |
| powerlaw:6000 | kids | 175 | select, all reads | 62835 | 1 | 81.309 | 3081.6 | 262144 | 139.453 | 144.985 | 228.687 |
