# Trying a list's items: GPU run

GPU: NVIDIA GeForce GTX 1660 SUPER, driver 591.74 (CUDA 13.1), under WSL2. Commit tested: bb515bc2c3f9c236b1eae179553e00f13024b279. Synthetic data only. Output of `report.py results/items.jsonl`, unchanged below.

| workload | pred | M | findall ops | outcome | JIT s findall / count | peak RSS MB | R | kernel ms findall / count | op ms findall / count | e2e ms findall / count | dense / CSR bytes |
|---|---|---:|---:|---|---|---:|---:|---|---|---|---|
| powerlaw:6000 | kids | 4 | 1238 | ok | 0.553/0.134 | 1799.7 | 1024 | 0.129 / 0.082 | 0.547 / 0.538 | 1.041 / 1.035 | 28,672 / 14,268 |
| powerlaw:6000 | kids | 4 | 1238 | ok | 0.553/0.134 | 1799.7 | 16384 | 0.236 / 0.233 | 0.611 / 0.625 | 1.311 / 1.194 | 458,752 / 228,036 |
| powerlaw:6000 | kids | 4 | 1238 | ok | 0.553/0.134 | 1799.7 | 262144 | 13.313 / 12.965 | 13.715 / 13.075 | 17.268 / 16.157 | 7,340,032 / 3,648,236 |
| matched:6000 | kids | 32 | 234 | ok | 0.241/0.038 | 1054.6 | 1024 | 0.075 / 0.057 | 0.537 / 0.519 | 1.050 / 1.028 | 143,360 / 16,520 |
| matched:6000 | kids | 32 | 234 | ok | 0.241/0.038 | 1054.6 | 16384 | 0.167 / 0.090 | 0.596 / 0.536 | 1.528 / 1.091 | 2,293,760 / 262,392 |
| matched:6000 | kids | 32 | 234 | ok | 0.241/0.038 | 1054.6 | 262144 | 1.339 / 0.463 | 2.617 / 0.969 | 19.634 / 2.465 | 36,700,160 / 4,194,180 |
| dense:6000:32 | kids | 32 | 234 | ok | 0.142/0.032 | 1064.5 | 1024 | 0.067 / 0.056 | 0.531 / 0.512 | 1.055 / 1.026 | 143,360 / 143,364 |
| dense:6000:32 | kids | 32 | 234 | ok | 0.142/0.032 | 1064.5 | 16384 | 0.301 / 0.060 | 0.711 / 0.521 | 1.627 / 1.065 | 2,293,760 / 2,293,764 |
| dense:6000:32 | kids | 32 | 234 | ok | 0.142/0.032 | 1064.5 | 262144 | 4.256 / 0.119 | 5.687 / 0.596 | 22.609 / 1.964 | 36,700,160 / 36,700,164 |

| workload | pred | M | role | IR ops | JIT level | JIT s alone | RSS MB alone | R | kernel ms | op ms | e2e ms |
|---|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|
| powerlaw:6000 | kids | 4 | count | 888 | default | 0.266 | 979.8 | 1024 | 0.082 | 0.538 | 1.035 |
| powerlaw:6000 | kids | 4 | count | 888 | 1 | 0.238 | 978.0 | 1024 | 0.083 | 0.537 | 1.044 |
| powerlaw:6000 | kids | 4 | store | 1238 | default | 0.494 | 976.3 | 1024 | 0.129 | 0.547 | 1.041 |
| powerlaw:6000 | kids | 4 | store | 1238 | 1 | 0.438 | 974.9 | 1024 | 0.136 | 0.544 | 1.047 |
| powerlaw:6000 | kids | 4 | first under 0, by member/2 | 2641 | 1 | 3.006 | 1050.9 | 1024 | 0.229 | 0.583 | 1.128 |
| powerlaw:6000 | kids | 4 | under 0, by member/2 | 2113 | 1 | 1.404 | 1033.6 | 1024 | 0.165 | 0.543 | 1.061 |
| powerlaw:6000 | kids | 4 | under 0, from the facts | 1938 | default | 0.568 | 1023.3 | 1024 | 0.105 | 0.532 | 1.033 |
| powerlaw:6000 | kids | 4 | under 0, from the facts | 1938 | 1 | 0.401 | 1025.0 | 1024 | 0.109 | 0.538 | 1.058 |
| powerlaw:6000 | kids | 4 | count | 888 | default | 0.266 | 979.8 | 16384 | 0.233 | 0.625 | 1.194 |
| powerlaw:6000 | kids | 4 | count | 888 | 1 | 0.238 | 978.0 | 16384 | 0.214 | 0.604 | 1.202 |
| powerlaw:6000 | kids | 4 | store | 1238 | default | 0.494 | 976.3 | 16384 | 0.236 | 0.611 | 1.311 |
| powerlaw:6000 | kids | 4 | store | 1238 | 1 | 0.438 | 974.9 | 16384 | 0.229 | 0.620 | 1.260 |
| powerlaw:6000 | kids | 4 | first under 0, by member/2 | 2641 | 1 | 3.006 | 1050.9 | 16384 | 0.817 | 1.192 | 1.853 |
| powerlaw:6000 | kids | 4 | under 0, by member/2 | 2113 | 1 | 1.404 | 1033.6 | 16384 | 0.430 | 0.803 | 1.408 |
| powerlaw:6000 | kids | 4 | under 0, from the facts | 1938 | default | 0.568 | 1023.3 | 16384 | 0.380 | 0.761 | 1.409 |
| powerlaw:6000 | kids | 4 | under 0, from the facts | 1938 | 1 | 0.401 | 1025.0 | 16384 | 0.386 | 0.777 | 1.400 |
| powerlaw:6000 | kids | 4 | count | 888 | default | 0.266 | 979.8 | 262144 | 12.965 | 13.075 | 16.157 |
| powerlaw:6000 | kids | 4 | count | 888 | 1 | 0.238 | 978.0 | 262144 | 13.687 | 13.962 | 16.567 |
| powerlaw:6000 | kids | 4 | store | 1238 | default | 0.494 | 976.3 | 262144 | 13.313 | 13.715 | 17.268 |
| powerlaw:6000 | kids | 4 | store | 1238 | 1 | 0.438 | 974.9 | 262144 | 13.029 | 13.679 | 17.032 |
| powerlaw:6000 | kids | 4 | first under 0, by member/2 | 2641 | 1 | 3.006 | 1050.9 | 262144 | 17.606 | 17.832 | 21.110 |
| powerlaw:6000 | kids | 4 | under 0, by member/2 | 2113 | 1 | 1.404 | 1033.6 | 262144 | 5.612 | 6.373 | 8.669 |
| powerlaw:6000 | kids | 4 | under 0, from the facts | 1938 | default | 0.568 | 1023.3 | 262144 | 28.715 | 28.498 | 33.288 |
| powerlaw:6000 | kids | 4 | under 0, from the facts | 1938 | 1 | 0.401 | 1025.0 | 262144 | 4.735 | 5.353 | 7.789 |
| matched:6000 | kids | 32 | count | 173 | default | 0.124 | 804.6 | 1024 | 0.057 | 0.519 | 1.028 |
| matched:6000 | kids | 32 | count | 173 | 1 | 0.119 | 803.8 | 1024 | 0.058 | 0.515 | 1.015 |
| matched:6000 | kids | 32 | store | 234 | default | 0.201 | 804.8 | 1024 | 0.075 | 0.537 | 1.050 |
| matched:6000 | kids | 32 | store | 234 | 1 | 0.17 | 804.1 | 1024 | 0.076 | 0.546 | 1.053 |
| matched:6000 | kids | 32 | first under 0, by member/2 | 496 | default | 0.206 | 808.1 | 1024 | 0.060 | 0.528 | 1.016 |
| matched:6000 | kids | 32 | first under 0, by member/2 | 496 | 1 | 0.185 | 766.0 | 1024 | 0.065 | 0.521 | 1.012 |
| matched:6000 | kids | 32 | under 0, by member/2 | 397 | default | 0.17 | 811.9 | 1024 | 0.059 | 0.528 | 1.010 |
| matched:6000 | kids | 32 | under 0, by member/2 | 397 | 1 | 0.155 | 810.2 | 1024 | 0.063 | 0.522 | 1.031 |
| matched:6000 | kids | 32 | under 0, from the facts | 365 | default | 0.138 | 811.8 | 1024 | 0.062 | 0.513 | 1.026 |
| matched:6000 | kids | 32 | under 0, from the facts | 365 | 1 | 0.148 | 806.8 | 1024 | 0.065 | 0.507 | 1.011 |
| matched:6000 | kids | 32 | count | 173 | default | 0.124 | 804.6 | 16384 | 0.090 | 0.536 | 1.091 |
| matched:6000 | kids | 32 | count | 173 | 1 | 0.119 | 803.8 | 16384 | 0.090 | 0.528 | 1.082 |
| matched:6000 | kids | 32 | store | 234 | default | 0.201 | 804.8 | 16384 | 0.167 | 0.596 | 1.528 |
| matched:6000 | kids | 32 | store | 234 | 1 | 0.17 | 804.1 | 16384 | 0.207 | 0.632 | 1.526 |
| matched:6000 | kids | 32 | first under 0, by member/2 | 496 | default | 0.206 | 808.1 | 16384 | 0.104 | 0.538 | 1.086 |
| matched:6000 | kids | 32 | first under 0, by member/2 | 496 | 1 | 0.185 | 766.0 | 16384 | 0.114 | 0.535 | 1.085 |
| matched:6000 | kids | 32 | under 0, by member/2 | 397 | default | 0.17 | 811.9 | 16384 | 0.094 | 0.537 | 1.090 |
| matched:6000 | kids | 32 | under 0, by member/2 | 397 | 1 | 0.155 | 810.2 | 16384 | 0.095 | 0.525 | 1.071 |
| matched:6000 | kids | 32 | under 0, from the facts | 365 | default | 0.138 | 811.8 | 16384 | 0.123 | 0.526 | 1.098 |
| matched:6000 | kids | 32 | under 0, from the facts | 365 | 1 | 0.148 | 806.8 | 16384 | 0.124 | 0.521 | 1.065 |
| matched:6000 | kids | 32 | count | 173 | default | 0.124 | 804.6 | 262144 | 0.463 | 0.969 | 2.465 |
| matched:6000 | kids | 32 | count | 173 | 1 | 0.119 | 803.8 | 262144 | 0.455 | 0.951 | 2.373 |
| matched:6000 | kids | 32 | store | 234 | default | 0.201 | 804.8 | 262144 | 1.339 | 2.617 | 19.634 |
| matched:6000 | kids | 32 | store | 234 | 1 | 0.17 | 804.1 | 262144 | 1.493 | 2.811 | 19.971 |
| matched:6000 | kids | 32 | first under 0, by member/2 | 496 | default | 0.206 | 808.1 | 262144 | 0.489 | 0.991 | 2.512 |
| matched:6000 | kids | 32 | first under 0, by member/2 | 496 | 1 | 0.185 | 766.0 | 262144 | 0.580 | 1.076 | 2.538 |
| matched:6000 | kids | 32 | under 0, by member/2 | 397 | default | 0.17 | 811.9 | 262144 | 0.469 | 0.945 | 2.348 |
| matched:6000 | kids | 32 | under 0, by member/2 | 397 | 1 | 0.155 | 810.2 | 262144 | 0.479 | 0.957 | 2.385 |
| matched:6000 | kids | 32 | under 0, from the facts | 365 | default | 0.138 | 811.8 | 262144 | 1.015 | 1.479 | 2.992 |
| matched:6000 | kids | 32 | under 0, from the facts | 365 | 1 | 0.148 | 806.8 | 262144 | 0.893 | 1.379 | 2.903 |
| dense:6000:32 | kids | 32 | count | 173 | default | 0.113 | 815.7 | 1024 | 0.056 | 0.512 | 1.026 |
| dense:6000:32 | kids | 32 | count | 173 | 1 | 0.106 | 815.9 | 1024 | 0.056 | 0.519 | 1.027 |
| dense:6000:32 | kids | 32 | store | 234 | default | 0.138 | 816.0 | 1024 | 0.067 | 0.531 | 1.055 |
| dense:6000:32 | kids | 32 | store | 234 | 1 | 0.133 | 815.9 | 1024 | 0.071 | 0.513 | 1.067 |
| dense:6000:32 | kids | 32 | first under 0, by member/2 | 496 | default | 0.202 | 823.4 | 1024 | 0.062 | 0.510 | 1.022 |
| dense:6000:32 | kids | 32 | first under 0, by member/2 | 496 | 1 | 0.188 | 823.3 | 1024 | 0.066 | 0.522 | 1.013 |
| dense:6000:32 | kids | 32 | under 0, by member/2 | 397 | default | 0.153 | 823.1 | 1024 | 0.057 | 0.509 | 1.019 |
| dense:6000:32 | kids | 32 | under 0, by member/2 | 397 | 1 | 0.152 | 821.5 | 1024 | 0.063 | 0.519 | 1.028 |
| dense:6000:32 | kids | 32 | under 0, from the facts | 365 | default | 0.141 | 822.1 | 1024 | 0.059 | 0.524 | 1.044 |
| dense:6000:32 | kids | 32 | under 0, from the facts | 365 | 1 | 0.14 | 822.8 | 1024 | 0.058 | 0.511 | 1.024 |
| dense:6000:32 | kids | 32 | count | 173 | default | 0.113 | 815.7 | 16384 | 0.060 | 0.521 | 1.065 |
| dense:6000:32 | kids | 32 | count | 173 | 1 | 0.106 | 815.9 | 16384 | 0.059 | 0.511 | 1.062 |
| dense:6000:32 | kids | 32 | store | 234 | default | 0.138 | 816.0 | 16384 | 0.301 | 0.711 | 1.627 |
| dense:6000:32 | kids | 32 | store | 234 | 1 | 0.133 | 815.9 | 16384 | 0.305 | 0.719 | 1.610 |
| dense:6000:32 | kids | 32 | first under 0, by member/2 | 496 | default | 0.202 | 823.4 | 16384 | 0.082 | 0.514 | 1.048 |
| dense:6000:32 | kids | 32 | first under 0, by member/2 | 496 | 1 | 0.188 | 823.3 | 16384 | 0.094 | 0.509 | 1.050 |
| dense:6000:32 | kids | 32 | under 0, by member/2 | 397 | default | 0.153 | 823.1 | 16384 | 0.068 | 0.500 | 1.049 |
| dense:6000:32 | kids | 32 | under 0, by member/2 | 397 | 1 | 0.152 | 821.5 | 16384 | 0.077 | 0.504 | 1.046 |
| dense:6000:32 | kids | 32 | under 0, from the facts | 365 | default | 0.141 | 822.1 | 16384 | 0.064 | 0.504 | 1.044 |
| dense:6000:32 | kids | 32 | under 0, from the facts | 365 | 1 | 0.14 | 822.8 | 16384 | 0.070 | 0.511 | 1.049 |
| dense:6000:32 | kids | 32 | count | 173 | default | 0.113 | 815.7 | 262144 | 0.119 | 0.596 | 1.964 |
| dense:6000:32 | kids | 32 | count | 173 | 1 | 0.106 | 815.9 | 262144 | 0.127 | 0.606 | 1.976 |
| dense:6000:32 | kids | 32 | store | 234 | default | 0.138 | 816.0 | 262144 | 4.256 | 5.687 | 22.609 |
| dense:6000:32 | kids | 32 | store | 234 | 1 | 0.133 | 815.9 | 262144 | 4.341 | 5.716 | 22.729 |
| dense:6000:32 | kids | 32 | first under 0, by member/2 | 496 | default | 0.202 | 823.4 | 262144 | 0.299 | 0.798 | 2.330 |
| dense:6000:32 | kids | 32 | first under 0, by member/2 | 496 | 1 | 0.188 | 823.3 | 262144 | 0.481 | 0.970 | 2.345 |
| dense:6000:32 | kids | 32 | under 0, by member/2 | 397 | default | 0.153 | 823.1 | 262144 | 0.293 | 0.772 | 2.217 |
| dense:6000:32 | kids | 32 | under 0, by member/2 | 397 | 1 | 0.152 | 821.5 | 262144 | 0.309 | 0.781 | 2.136 |
| dense:6000:32 | kids | 32 | under 0, from the facts | 365 | default | 0.141 | 822.1 | 262144 | 0.239 | 0.707 | 2.086 |
| dense:6000:32 | kids | 32 | under 0, from the facts | 365 | 1 | 0.14 | 822.8 | 262144 | 0.186 | 0.655 | 2.013 |
