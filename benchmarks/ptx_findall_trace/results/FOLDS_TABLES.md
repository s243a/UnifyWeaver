# Lists of pairs and a fold: GPU run

GPU: NVIDIA GeForce GTX 1660 SUPER, driver 591.74 (CUDA 13.1), under WSL2. Commit tested: 7797cd0193bcc3fa132d52ca071c0560fce174ad. Synthetic data only. Output of `report.py results/folds.jsonl`, unchanged below.

| workload | pred | M | findall ops | outcome | JIT s findall / count | peak RSS MB | R | kernel ms findall / count | op ms findall / count | e2e ms findall / count | dense / CSR bytes |
|---|---|---:|---:|---|---|---:|---:|---|---|---|---|
| powerlaw:6000 | kids | 4 | 1238 | ok | 0.629/0.175 | 2111.2 | 1024 | 0.144 / 0.088 | 0.563 / 0.545 | 1.116 / 1.085 | 28,672 / 14,268 |
| powerlaw:6000 | kids | 4 | 1238 | ok | 0.629/0.175 | 2111.2 | 16384 | 0.220 / 0.228 | 0.617 / 0.606 | 1.293 / 1.242 | 458,752 / 228,036 |
| powerlaw:6000 | kids | 4 | 1238 | ok | 0.629/0.175 | 2111.2 | 262144 | 12.460 / 12.662 | 12.852 / 12.940 | 16.134 / 16.222 | 7,340,032 / 3,648,236 |
| matched:6000 | kids | 32 | 234 | ok | 0.238/0.128 | 1146.4 | 1024 | 0.074 / 0.057 | 0.553 / 0.537 | 1.082 / 1.042 | 143,360 / 16,520 |
| matched:6000 | kids | 32 | 234 | ok | 0.238/0.128 | 1146.4 | 16384 | 0.164 / 0.086 | 0.607 / 0.542 | 1.560 / 1.098 | 2,293,760 / 262,392 |
| matched:6000 | kids | 32 | 234 | ok | 0.238/0.128 | 1146.4 | 262144 | 1.333 / 0.458 | 2.614 / 0.963 | 19.547 / 2.372 | 36,700,160 / 4,194,180 |
| dense:6000:32 | kids | 32 | 234 | ok | 0.134/0.026 | 1272.3 | 1024 | 0.069 / 0.055 | 0.537 / 0.528 | 1.076 / 1.048 | 143,360 / 143,364 |
| dense:6000:32 | kids | 32 | 234 | ok | 0.134/0.026 | 1272.3 | 16384 | 0.306 / 0.060 | 0.735 / 0.544 | 1.658 / 1.094 | 2,293,760 / 2,293,764 |
| dense:6000:32 | kids | 32 | 234 | ok | 0.134/0.026 | 1272.3 | 262144 | 4.619 / 0.119 | 5.577 / 0.637 | 24.213 / 2.078 | 36,700,160 / 36,700,164 |

| workload | pred | M | role | IR ops | JIT level | JIT s alone | RSS MB alone | R | kernel ms | op ms | e2e ms |
|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| powerlaw:6000 | kids | 4 | count | 888 | default | 0.257 | 1019.2 | 1024 | 0.088 | 0.545 | 1.085 |
| powerlaw:6000 | kids | 4 | count | 888 | 1 | 0.243 | 1019.6 | 1024 | 0.088 | 0.563 | 1.093 |
| powerlaw:6000 | kids | 4 | store | 1238 | default | 0.672 | 1016.5 | 1024 | 0.144 | 0.563 | 1.116 |
| powerlaw:6000 | kids | 4 | store | 1238 | 1 | 0.527 | 1015.4 | 1024 | 0.155 | 0.580 | 1.138 |
| powerlaw:6000 | kids | 4 | nearest, by foldl over pairs | 5268 | 1 | 11.678 | 1284.3 | 1024 | 0.475 | 0.886 | 1.483 |
| powerlaw:6000 | kids | 4 | store, pairs | 1413 | default | 1.164 | 1059.7 | 1024 | 0.148 | 0.564 | 1.097 |
| powerlaw:6000 | kids | 4 | store, pairs | 1413 | 1 | 0.985 | 1064.0 | 1024 | 0.168 | 0.569 | 1.128 |
| powerlaw:6000 | kids | 4 | sum, by aggregate_all | 1586 | default | 0.569 | 1057.5 | 1024 | 0.119 | 0.552 | 1.108 |
| powerlaw:6000 | kids | 4 | sum, by aggregate_all | 1586 | 1 | 0.357 | 1065.2 | 1024 | 0.115 | 0.550 | 1.118 |
| powerlaw:6000 | kids | 4 | sum, by foldl over pairs | 2457 | 1 | 4.473 | 1069.3 | 1024 | 0.256 | 0.658 | 1.213 |
| powerlaw:6000 | kids | 4 | count | 888 | default | 0.257 | 1019.2 | 16384 | 0.228 | 0.606 | 1.242 |
| powerlaw:6000 | kids | 4 | count | 888 | 1 | 0.243 | 1019.6 | 16384 | 0.214 | 0.599 | 1.206 |
| powerlaw:6000 | kids | 4 | store | 1238 | default | 0.672 | 1016.5 | 16384 | 0.220 | 0.617 | 1.293 |
| powerlaw:6000 | kids | 4 | store | 1238 | 1 | 0.527 | 1015.4 | 16384 | 0.228 | 0.616 | 1.278 |
| powerlaw:6000 | kids | 4 | nearest, by foldl over pairs | 5268 | 1 | 11.678 | 1284.3 | 16384 | 1.630 | 2.002 | 2.821 |
| powerlaw:6000 | kids | 4 | store, pairs | 1413 | default | 1.164 | 1059.7 | 16384 | 0.245 | 0.634 | 1.347 |
| powerlaw:6000 | kids | 4 | store, pairs | 1413 | 1 | 0.985 | 1064.0 | 16384 | 0.227 | 0.659 | 1.423 |
| powerlaw:6000 | kids | 4 | sum, by aggregate_all | 1586 | default | 0.569 | 1057.5 | 16384 | 0.373 | 0.760 | 1.422 |
| powerlaw:6000 | kids | 4 | sum, by aggregate_all | 1586 | 1 | 0.357 | 1065.2 | 16384 | 0.371 | 0.759 | 1.400 |
| powerlaw:6000 | kids | 4 | sum, by foldl over pairs | 2457 | 1 | 4.473 | 1069.3 | 16384 | 0.657 | 1.053 | 1.740 |
| powerlaw:6000 | kids | 4 | count | 888 | default | 0.257 | 1019.2 | 262144 | 12.662 | 12.940 | 16.222 |
| powerlaw:6000 | kids | 4 | count | 888 | 1 | 0.243 | 1019.6 | 262144 | 12.454 | 12.859 | 15.721 |
| powerlaw:6000 | kids | 4 | store | 1238 | default | 0.672 | 1016.5 | 262144 | 12.460 | 12.852 | 16.134 |
| powerlaw:6000 | kids | 4 | store | 1238 | 1 | 0.527 | 1015.4 | 262144 | 12.481 | 13.018 | 16.447 |
| powerlaw:6000 | kids | 4 | nearest, by foldl over pairs | 5268 | 1 | 11.678 | 1284.3 | 262144 | 24.388 | 25.374 | 28.467 |
| powerlaw:6000 | kids | 4 | store, pairs | 1413 | default | 1.164 | 1059.7 | 262144 | 15.032 | 15.690 | 20.136 |
| powerlaw:6000 | kids | 4 | store, pairs | 1413 | 1 | 0.985 | 1064.0 | 262144 | 12.188 | 12.944 | 17.060 |
| powerlaw:6000 | kids | 4 | sum, by aggregate_all | 1586 | default | 0.569 | 1057.5 | 262144 | 30.421 | 31.232 | 35.392 |
| powerlaw:6000 | kids | 4 | sum, by aggregate_all | 1586 | 1 | 0.357 | 1065.2 | 262144 | 4.840 | 5.284 | 7.371 |
| powerlaw:6000 | kids | 4 | sum, by foldl over pairs | 2457 | 1 | 4.473 | 1069.3 | 262144 | 9.786 | 10.313 | 12.662 |
| matched:6000 | kids | 32 | count | 173 | default | 0.141 | 821.0 | 1024 | 0.057 | 0.537 | 1.042 |
| matched:6000 | kids | 32 | count | 173 | 1 | 0.115 | 821.0 | 1024 | 0.058 | 0.540 | 1.039 |
| matched:6000 | kids | 32 | store | 234 | default | 0.485 | 821.2 | 1024 | 0.074 | 0.553 | 1.082 |
| matched:6000 | kids | 32 | store | 234 | 1 | 0.145 | 821.3 | 1024 | 0.075 | 0.550 | 1.084 |
| matched:6000 | kids | 32 | nearest, by foldl over pairs | 978 | default | 0.665 | 837.1 | 1024 | 0.081 | 0.537 | 1.066 |
| matched:6000 | kids | 32 | nearest, by foldl over pairs | 978 | 1 | 0.368 | 786.0 | 1024 | 0.083 | 0.541 | 1.044 |
| matched:6000 | kids | 32 | store, pairs | 266 | default | 0.195 | 828.8 | 1024 | 0.083 | 0.562 | 1.112 |
| matched:6000 | kids | 32 | store, pairs | 266 | 1 | 0.168 | 827.8 | 1024 | 0.086 | 0.537 | 1.109 |
| matched:6000 | kids | 32 | sum, by aggregate_all | 299 | default | 0.149 | 828.6 | 1024 | 0.063 | 0.530 | 1.026 |
| matched:6000 | kids | 32 | sum, by aggregate_all | 299 | 1 | 0.117 | 828.8 | 1024 | 0.062 | 0.543 | 1.042 |
| matched:6000 | kids | 32 | sum, by foldl over pairs | 455 | default | 0.193 | 828.3 | 1024 | 0.065 | 0.539 | 1.049 |
| matched:6000 | kids | 32 | sum, by foldl over pairs | 455 | 1 | 0.187 | 828.4 | 1024 | 0.070 | 0.543 | 1.073 |
| matched:6000 | kids | 32 | count | 173 | default | 0.141 | 821.0 | 16384 | 0.086 | 0.542 | 1.098 |
| matched:6000 | kids | 32 | count | 173 | 1 | 0.115 | 821.0 | 16384 | 0.088 | 0.540 | 1.100 |
| matched:6000 | kids | 32 | store | 234 | default | 0.485 | 821.2 | 16384 | 0.164 | 0.607 | 1.560 |
| matched:6000 | kids | 32 | store | 234 | 1 | 0.145 | 821.3 | 16384 | 0.209 | 0.643 | 1.601 |
| matched:6000 | kids | 32 | nearest, by foldl over pairs | 978 | default | 0.665 | 837.1 | 16384 | 0.206 | 0.568 | 1.168 |
| matched:6000 | kids | 32 | nearest, by foldl over pairs | 978 | 1 | 0.368 | 786.0 | 16384 | 0.216 | 0.585 | 1.171 |
| matched:6000 | kids | 32 | store, pairs | 266 | default | 0.195 | 828.8 | 16384 | 0.244 | 0.732 | 1.978 |
| matched:6000 | kids | 32 | store, pairs | 266 | 1 | 0.168 | 827.8 | 16384 | 0.472 | 0.961 | 2.205 |
| matched:6000 | kids | 32 | sum, by aggregate_all | 299 | default | 0.149 | 828.6 | 16384 | 0.121 | 0.537 | 1.111 |
| matched:6000 | kids | 32 | sum, by aggregate_all | 299 | 1 | 0.117 | 828.8 | 16384 | 0.120 | 0.527 | 1.106 |
| matched:6000 | kids | 32 | sum, by foldl over pairs | 455 | default | 0.193 | 828.3 | 16384 | 0.109 | 0.542 | 1.099 |
| matched:6000 | kids | 32 | sum, by foldl over pairs | 455 | 1 | 0.187 | 828.4 | 16384 | 0.123 | 0.527 | 1.086 |
| matched:6000 | kids | 32 | count | 173 | default | 0.141 | 821.0 | 262144 | 0.458 | 0.963 | 2.372 |
| matched:6000 | kids | 32 | count | 173 | 1 | 0.115 | 821.0 | 262144 | 0.456 | 0.961 | 2.337 |
| matched:6000 | kids | 32 | store | 234 | default | 0.485 | 821.2 | 262144 | 1.333 | 2.614 | 19.547 |
| matched:6000 | kids | 32 | store | 234 | 1 | 0.145 | 821.3 | 262144 | 1.482 | 2.752 | 19.395 |
| matched:6000 | kids | 32 | nearest, by foldl over pairs | 978 | default | 0.665 | 837.1 | 262144 | 1.995 | 2.495 | 4.085 |
| matched:6000 | kids | 32 | nearest, by foldl over pairs | 978 | 1 | 0.368 | 786.0 | 262144 | 2.082 | 2.611 | 4.314 |
| matched:6000 | kids | 32 | store, pairs | 266 | default | 0.195 | 828.8 | 262144 | 2.271 | 4.295 | 36.634 |
| matched:6000 | kids | 32 | store, pairs | 266 | 1 | 0.168 | 827.8 | 262144 | 3.320 | 5.350 | 37.733 |
| matched:6000 | kids | 32 | sum, by aggregate_all | 299 | default | 0.149 | 828.6 | 262144 | 0.882 | 1.363 | 2.872 |
| matched:6000 | kids | 32 | sum, by aggregate_all | 299 | 1 | 0.117 | 828.8 | 262144 | 0.903 | 1.376 | 2.844 |
| matched:6000 | kids | 32 | sum, by foldl over pairs | 455 | default | 0.193 | 828.3 | 262144 | 0.555 | 1.043 | 2.471 |
| matched:6000 | kids | 32 | sum, by foldl over pairs | 455 | 1 | 0.187 | 828.4 | 262144 | 0.638 | 1.121 | 2.576 |
| dense:6000:32 | kids | 32 | count | 173 | default | 0.122 | 909.5 | 1024 | 0.055 | 0.528 | 1.048 |
| dense:6000:32 | kids | 32 | count | 173 | 1 | 0.111 | 909.7 | 1024 | 0.055 | 0.543 | 1.055 |
| dense:6000:32 | kids | 32 | store | 234 | default | 0.174 | 909.6 | 1024 | 0.069 | 0.537 | 1.076 |
| dense:6000:32 | kids | 32 | store | 234 | 1 | 0.136 | 909.0 | 1024 | 0.069 | 0.542 | 1.083 |
| dense:6000:32 | kids | 32 | nearest, by foldl over pairs | 978 | default | 0.429 | 925.8 | 1024 | 0.078 | 0.527 | 1.033 |
| dense:6000:32 | kids | 32 | nearest, by foldl over pairs | 978 | 1 | 0.351 | 925.8 | 1024 | 0.084 | 0.549 | 1.049 |
| dense:6000:32 | kids | 32 | store, pairs | 266 | default | 0.155 | 917.2 | 1024 | 0.072 | 0.550 | 1.099 |
| dense:6000:32 | kids | 32 | store, pairs | 266 | 1 | 0.163 | 917.4 | 1024 | 0.076 | 0.543 | 1.100 |
| dense:6000:32 | kids | 32 | sum, by aggregate_all | 299 | default | 0.123 | 917.1 | 1024 | 0.057 | 0.538 | 1.055 |
| dense:6000:32 | kids | 32 | sum, by aggregate_all | 299 | 1 | 0.124 | 917.3 | 1024 | 0.057 | 0.531 | 1.050 |
| dense:6000:32 | kids | 32 | sum, by foldl over pairs | 455 | default | 0.166 | 917.9 | 1024 | 0.063 | 0.546 | 1.074 |
| dense:6000:32 | kids | 32 | sum, by foldl over pairs | 455 | 1 | 0.19 | 917.9 | 1024 | 0.068 | 0.533 | 1.048 |
| dense:6000:32 | kids | 32 | count | 173 | default | 0.122 | 909.5 | 16384 | 0.060 | 0.544 | 1.094 |
| dense:6000:32 | kids | 32 | count | 173 | 1 | 0.111 | 909.7 | 16384 | 0.061 | 0.546 | 1.100 |
| dense:6000:32 | kids | 32 | store | 234 | default | 0.174 | 909.6 | 16384 | 0.306 | 0.735 | 1.658 |
| dense:6000:32 | kids | 32 | store | 234 | 1 | 0.136 | 909.0 | 16384 | 0.309 | 0.725 | 1.652 |
| dense:6000:32 | kids | 32 | nearest, by foldl over pairs | 978 | default | 0.429 | 925.8 | 16384 | 0.195 | 0.574 | 1.150 |
| dense:6000:32 | kids | 32 | nearest, by foldl over pairs | 978 | 1 | 0.351 | 925.8 | 16384 | 0.184 | 0.561 | 1.162 |
| dense:6000:32 | kids | 32 | store, pairs | 266 | default | 0.155 | 917.2 | 16384 | 0.613 | 1.087 | 2.422 |
| dense:6000:32 | kids | 32 | store, pairs | 266 | 1 | 0.163 | 917.4 | 16384 | 0.707 | 1.177 | 2.497 |
| dense:6000:32 | kids | 32 | sum, by aggregate_all | 299 | default | 0.123 | 917.1 | 16384 | 0.065 | 0.549 | 1.108 |
| dense:6000:32 | kids | 32 | sum, by aggregate_all | 299 | 1 | 0.124 | 917.3 | 16384 | 0.065 | 0.536 | 1.085 |
| dense:6000:32 | kids | 32 | sum, by foldl over pairs | 455 | default | 0.166 | 917.9 | 16384 | 0.090 | 0.540 | 1.090 |
| dense:6000:32 | kids | 32 | sum, by foldl over pairs | 455 | 1 | 0.19 | 917.9 | 16384 | 0.098 | 0.531 | 1.095 |
| dense:6000:32 | kids | 32 | count | 173 | default | 0.122 | 909.5 | 262144 | 0.119 | 0.637 | 2.078 |
| dense:6000:32 | kids | 32 | count | 173 | 1 | 0.111 | 909.7 | 262144 | 0.117 | 0.626 | 2.023 |
| dense:6000:32 | kids | 32 | store | 234 | default | 0.174 | 909.6 | 262144 | 4.619 | 5.577 | 24.213 |
| dense:6000:32 | kids | 32 | store | 234 | 1 | 0.136 | 909.0 | 262144 | 5.151 | 6.036 | 23.489 |
| dense:6000:32 | kids | 32 | nearest, by foldl over pairs | 978 | default | 0.429 | 925.8 | 262144 | 1.843 | 2.371 | 4.022 |
| dense:6000:32 | kids | 32 | nearest, by foldl over pairs | 978 | 1 | 0.351 | 925.8 | 262144 | 1.838 | 2.364 | 4.149 |
| dense:6000:32 | kids | 32 | store, pairs | 266 | default | 0.155 | 917.2 | 262144 | 11.588 | 14.386 | 48.023 |
| dense:6000:32 | kids | 32 | store, pairs | 266 | 1 | 0.163 | 917.4 | 262144 | 13.673 | 15.845 | 49.392 |
| dense:6000:32 | kids | 32 | sum, by aggregate_all | 299 | default | 0.123 | 917.1 | 262144 | 0.258 | 0.734 | 2.163 |
| dense:6000:32 | kids | 32 | sum, by aggregate_all | 299 | 1 | 0.124 | 917.3 | 262144 | 0.186 | 0.682 | 2.162 |
| dense:6000:32 | kids | 32 | sum, by foldl over pairs | 455 | default | 0.166 | 917.9 | 262144 | 0.516 | 1.003 | 2.466 |
| dense:6000:32 | kids | 32 | sum, by foldl over pairs | 455 | 1 | 0.19 | 917.9 | 262144 | 0.614 | 1.098 | 2.505 |
