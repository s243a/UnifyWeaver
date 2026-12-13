### Precompute

| Graph | N | Method | k | Device | Host prep ms | Upload ms | Compile ms | Solve ms | Residual | Z upload ms | Stored bytes | Error median | Error p95 | Error max |
|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| random tree | 100,000 | lca table (exact d_ud) | — | cpu | 79.0 | 0.743 | — | — | — | — | 13,600,000 | exact |  |  |
| random tree | 100,000 | lca table (exact d_ud) | — | gpu | 92.5 | 1.116 | — | — | — | — | 13,600,000 | exact |  |  |
| random tree | 100,000 | potentials (approx. resistance) | 64 | cpu | — | — | loaded | loaded | — | 135.6 | 25,600,000 | 0.120 | 0.343 | 0.940 |
| random tree | 100,000 | potentials (approx. resistance) | 64 | gpu | 91.9 | 85.5 | 458.2 | 6,879.8 | 1.3e-05 | 59.4 | 25,600,000 | 0.120 | 0.343 | 0.940 |
| random tree | 100,000 | potentials (approx. resistance) | 256 | cpu | — | — | loaded | loaded | — | 184.2 | 102,400,000 | 0.056 | 0.164 | 0.383 |
| random tree | 100,000 | potentials (approx. resistance) | 256 | gpu | 2,181.5 | 607.3 | 640.3 | 31,335.7 | 1.4e-05 | 165.6 | 102,400,000 | 0.056 | 0.164 | 0.383 |
| DAG, 10% two parents | 100,000 | potentials (approx. resistance) | 64 | cpu | 62.7 | 35.8 | 267.0 | 20,826.8 | 1.0e-05 | 12.8 | 25,600,000 | 0.112 | 0.329 | 0.813 |
| DAG, 10% two parents | 100,000 | potentials (approx. resistance) | 64 | gpu | 133.6 | 140.4 | 482.5 | 1,047.3 | 1.0e-05 | 12.7 | 25,600,000 | 0.112 | 0.329 | 0.813 |
| DAG, 10% two parents | 100,000 | potentials (approx. resistance) | 256 | cpu | 423.9 | 53.0 | 194.8 | 110,790.0 | 1.0e-05 | 67.6 | 102,400,000 | 0.057 | 0.162 | 0.366 |
| DAG, 10% two parents | 100,000 | potentials (approx. resistance) | 256 | gpu | 581.2 | 80.9 | 507.4 | 3,338.7 | 1.0e-05 | 39.0 | 102,400,000 | 0.057 | 0.162 | 0.366 |
| DAG, 1–3 parents | 100,000 | potentials (approx. resistance) | 64 | cpu | 315.8 | 80.1 | 204.7 | 5,504.6 | 1.0e-05 | 15.4 | 25,600,000 | 0.108 | 0.315 | 0.970 |
| DAG, 1–3 parents | 100,000 | potentials (approx. resistance) | 64 | gpu | 815.9 | 1,318.3 | 647.9 | 418.1 | 1.0e-05 | 13.3 | 25,600,000 | 0.108 | 0.315 | 0.970 |
| DAG, 1–3 parents | 100,000 | potentials (approx. resistance) | 256 | cpu | 768.6 | 66.4 | 209.4 | 25,412.2 | 1.0e-05 | 66.6 | 102,400,000 | 0.054 | 0.159 | 0.402 |
| DAG, 1–3 parents | 100,000 | potentials (approx. resistance) | 256 | gpu | 2,377.9 | 308.3 | 516.7 | 1,118.8 | 1.0e-05 | 36.1 | 102,400,000 | 0.054 | 0.159 | 0.402 |

### Lookup (warm, ids resident on the device)

| Graph | Method | k | Shape | CPU ms | GPU ms | CPU pairs/s | GPU pairs/s |
|---|---|---:|---|---:|---:|---:|---:|
| random tree | potentials (approx. resistance) | 64 | pairs 1 | 0.009 | 0.166 | 1.12e+05 | 6.03e+03 |
| random tree | potentials (approx. resistance) | 256 | pairs 1 | 0.009 | 0.161 | 1.06e+05 | 6.22e+03 |
| random tree | lca table (exact d_ud) | — | pairs 1 | 0.009 | 0.171 | 1.09e+05 | 5.86e+03 |
| random tree | potentials (approx. resistance) | 64 | pairs 16 | 0.085 | 0.164 | 1.88e+05 | 9.74e+04 |
| random tree | potentials (approx. resistance) | 256 | pairs 16 | 0.092 | 0.168 | 1.75e+05 | 9.51e+04 |
| random tree | lca table (exact d_ud) | — | pairs 16 | 0.074 | 0.147 | 2.15e+05 | 1.09e+05 |
| random tree | potentials (approx. resistance) | 64 | pairs 64 | 0.092 | 0.160 | 6.96e+05 | 4e+05 |
| random tree | potentials (approx. resistance) | 256 | pairs 64 | 0.099 | 0.161 | 6.45e+05 | 3.97e+05 |
| random tree | lca table (exact d_ud) | — | pairs 64 | 0.092 | 0.159 | 6.95e+05 | 4.02e+05 |
| random tree | potentials (approx. resistance) | 64 | pairs 256 | 0.100 | 0.163 | 2.55e+06 | 1.57e+06 |
| random tree | potentials (approx. resistance) | 256 | pairs 256 | 0.098 | 0.122 | 2.62e+06 | 2.09e+06 |
| random tree | lca table (exact d_ud) | — | pairs 256 | 0.098 | 0.168 | 2.62e+06 | 1.52e+06 |
| random tree | potentials (approx. resistance) | 64 | pairs 4096 | 0.278 | 0.123 | 1.47e+07 | 3.33e+07 |
| random tree | potentials (approx. resistance) | 256 | pairs 4096 | 0.743 | 0.200 | 5.51e+06 | 2.04e+07 |
| random tree | lca table (exact d_ud) | — | pairs 4096 | 0.202 | 0.117 | 2.02e+07 | 3.5e+07 |
| random tree | potentials (approx. resistance) | 64 | block 1000x1000 | 0.769 | 1.398 | 1.3e+09 | 7.15e+08 |
| random tree | potentials (approx. resistance) | 256 | block 1000x1000 | 1.246 | 1.404 | 8.02e+08 | 7.12e+08 |
| random tree | lca table (exact d_ud) | — | block 1000x1000 | 9.458 | 1.559 | 1.06e+08 | 6.41e+08 |
| random tree | potentials (approx. resistance) | 64 | block 4096x4096 | 13.4 | 1.454 | 1.25e+09 | 1.15e+10 |
| random tree | potentials (approx. resistance) | 256 | block 4096x4096 | 25.1 | 3.678 | 6.69e+08 | 4.56e+09 |
| random tree | lca table (exact d_ud) | — | block 4096x4096 | 250.4 | 14.2 | 6.7e+07 | 1.18e+09 |
| DAG, 10% two parents | potentials (approx. resistance) | 64 | pairs 1 | 0.010 | 0.151 | 1.05e+05 | 6.64e+03 |
| DAG, 10% two parents | potentials (approx. resistance) | 256 | pairs 1 | 0.010 | 0.170 | 1.02e+05 | 5.87e+03 |
| DAG, 10% two parents | potentials (approx. resistance) | 64 | pairs 16 | 0.088 | 0.167 | 1.82e+05 | 9.59e+04 |
| DAG, 10% two parents | potentials (approx. resistance) | 256 | pairs 16 | 0.091 | 0.165 | 1.75e+05 | 9.71e+04 |
| DAG, 10% two parents | potentials (approx. resistance) | 64 | pairs 64 | 0.092 | 0.167 | 6.99e+05 | 3.83e+05 |
| DAG, 10% two parents | potentials (approx. resistance) | 256 | pairs 64 | 0.100 | 0.164 | 6.37e+05 | 3.9e+05 |
| DAG, 10% two parents | potentials (approx. resistance) | 64 | pairs 256 | 0.101 | 0.167 | 2.53e+06 | 1.53e+06 |
| DAG, 10% two parents | potentials (approx. resistance) | 256 | pairs 256 | 0.098 | 0.164 | 2.61e+06 | 1.57e+06 |
| DAG, 10% two parents | potentials (approx. resistance) | 64 | pairs 4096 | 0.299 | 0.110 | 1.37e+07 | 3.72e+07 |
| DAG, 10% two parents | potentials (approx. resistance) | 256 | pairs 4096 | 0.670 | 0.159 | 6.12e+06 | 2.57e+07 |
| DAG, 10% two parents | potentials (approx. resistance) | 64 | block 1000x1000 | 0.589 | 1.368 | 1.7e+09 | 7.31e+08 |
| DAG, 10% two parents | potentials (approx. resistance) | 256 | block 1000x1000 | 1.221 | 1.406 | 8.19e+08 | 7.11e+08 |
| DAG, 10% two parents | potentials (approx. resistance) | 64 | block 4096x4096 | 12.9 | 1.400 | 1.3e+09 | 1.2e+10 |
| DAG, 10% two parents | potentials (approx. resistance) | 256 | block 4096x4096 | 25.0 | 3.779 | 6.71e+08 | 4.44e+09 |
| DAG, 1–3 parents | potentials (approx. resistance) | 64 | pairs 1 | 0.009 | 0.159 | 1.06e+05 | 6.27e+03 |
| DAG, 1–3 parents | potentials (approx. resistance) | 256 | pairs 1 | 0.010 | 0.160 | 1e+05 | 6.25e+03 |
| DAG, 1–3 parents | potentials (approx. resistance) | 64 | pairs 16 | 0.079 | 0.157 | 2.03e+05 | 1.02e+05 |
| DAG, 1–3 parents | potentials (approx. resistance) | 256 | pairs 16 | 0.092 | 0.163 | 1.73e+05 | 9.81e+04 |
| DAG, 1–3 parents | potentials (approx. resistance) | 64 | pairs 64 | 0.093 | 0.171 | 6.89e+05 | 3.74e+05 |
| DAG, 1–3 parents | potentials (approx. resistance) | 256 | pairs 64 | 0.100 | 0.161 | 6.41e+05 | 3.96e+05 |
| DAG, 1–3 parents | potentials (approx. resistance) | 64 | pairs 256 | 0.101 | 0.163 | 2.54e+06 | 1.57e+06 |
| DAG, 1–3 parents | potentials (approx. resistance) | 256 | pairs 256 | 0.100 | 0.159 | 2.56e+06 | 1.61e+06 |
| DAG, 1–3 parents | potentials (approx. resistance) | 64 | pairs 4096 | 0.258 | 0.118 | 1.59e+07 | 3.47e+07 |
| DAG, 1–3 parents | potentials (approx. resistance) | 256 | pairs 4096 | 0.652 | 0.243 | 6.28e+06 | 1.68e+07 |
| DAG, 1–3 parents | potentials (approx. resistance) | 64 | block 1000x1000 | 0.589 | 1.386 | 1.7e+09 | 7.22e+08 |
| DAG, 1–3 parents | potentials (approx. resistance) | 256 | block 1000x1000 | 1.282 | 1.392 | 7.8e+08 | 7.18e+08 |
| DAG, 1–3 parents | potentials (approx. resistance) | 64 | block 4096x4096 | 13.0 | 1.430 | 1.29e+09 | 1.17e+10 |
| DAG, 1–3 parents | potentials (approx. resistance) | 256 | block 4096x4096 | 25.4 | 6.069 | 6.59e+08 | 2.76e+09 |
