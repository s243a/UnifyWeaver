† Elapsed time only: at least one device stopped with a true residual more than
10× above the requested tolerance, so the two times are not for the same answer.

| dtype | Graph | N | k | Problem | CPU solve ms | GPU solve ms | GPU speedup | CPU residual | GPU residual | GPU col. error | GPU check | GPU upload ms | GPU compile ms |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| float32 | random tree | 1,000 | 1 | grounded | 0.22 | 1.35 | 0.2× | 1.4e-06 | 1.2e-06 | 7.2e-08 | hops ±4.8e-07 | 50.6 | 339.1 |
| float32 | random tree | 1,000 | 16 | grounded | 19.9 | 17.1 | 1.2× | 5.9e-05 | 5.2e-05 | 3.4e-06 | hops ±5.5e-05 | 2.10 | 416.4 |
| float32 | random tree | 1,000 | 128 | grounded | 196.4 | 30.8 | 6.4× | 7.3e-05 | 7.5e-05 | 6.5e-06 | hops ±6.9e-05 | 2.70 | 454.0 |
| float32 | random tree | 1,000 | 1 | leaky g=0.01 | 0.70 | 9.06 | 0.1× | 1.1e-05 | 1.3e-05 | 1.6e-05 |  | 2.05 | 0.25 |
| float32 | random tree | 1,000 | 16 | leaky g=0.01 | 11.7 | 9.99 | 1.2× | 1.6e-05 | 1.3e-05 | 2.6e-05 |  | 2.11 | 0.25 |
| float32 | random tree | 1,000 | 128 | leaky g=0.01 | 113.8 | 17.6 | 6.5× | 1.4e-05 | 1.6e-05 | 2.8e-05 |  | 8.23 | 0.28 |
| float32 | random tree | 1,000 | 1 | leaky g=1 | 0.27 | 1.71 | 0.2× | 7.8e-06 | 7.8e-06 | 7.6e-06 |  | 47.8 | 321.5 |
| float32 | random tree | 1,000 | 16 | leaky g=1 | 1.75 | 1.60 | 1.1× | 9.3e-06 | 9.3e-06 | 1.5e-05 |  | 2.23 | 443.5 |
| float32 | random tree | 1,000 | 128 | leaky g=1 | 15.4 | 2.42 | 6.4× | 1.0e-05 | 1.0e-05 | 1.3e-05 |  | 2.85 | 426.4 |
| float32 | random tree | 1,000 | 1 | lca lookup (exact d_ud, reference) | 0.05 | 0.16 | 0.3× | — | — | — | exact | 0.79 | 70.1 |
| float32 | random tree | 1,000 | 16 | lca lookup (exact d_ud, reference) | 0.22 | 0.40 | 0.6× | — | — | — | exact | 0.60 | 82.7 |
| float32 | random tree | 1,000 | 128 | lca lookup (exact d_ud, reference) | 0.65 | 2.70 | 0.2× | — | — | — | exact | 0.60 | 97.2 |
| float32 | random tree | 10,000 | 1 | grounded | 11.4 | 12.4 | 0.9× | 2.0e-05 | 2.4e-05 | 1.8e-06 | hops ±2.2e-05 | 52.7 | 351.5 |
| float32 | random tree | 10,000 | 16 | grounded | 886.3 | 122.1 | 7.3×† | 4.4e-04 | 4.4e-04 | 7.3e-06 | hops ±1.3e-04 | 2.60 | 464.6 |
| float32 | random tree | 10,000 | 128 | grounded | 7,675.8 | 541.3 | 14.2×† | 4.6e-04 | 4.4e-04 | 1.4e-05 | hops ±1.7e-04 | 21.0 | 481.3 |
| float32 | random tree | 10,000 | 1 | leaky g=0.01 | 9.73 | 10.7 | 0.9× | 1.1e-05 | 1.2e-05 | 1.8e-05 |  | 2.41 | 0.26 |
| float32 | random tree | 10,000 | 16 | leaky g=0.01 | 137.2 | 16.2 | 8.5× | 1.3e-05 | 1.2e-05 | 2.5e-05 |  | 4.17 | 0.31 |
| float32 | random tree | 10,000 | 128 | leaky g=0.01 | 1,169.2 | 80.9 | 14.5× | 1.4e-05 | 1.4e-05 | 4.1e-05 |  | 8.58 | 0.33 |
| float32 | random tree | 10,000 | 1 | leaky g=1 | 1.51 | 1.46 | 1.0× | 6.7e-06 | 6.7e-06 | 7.7e-06 |  | 51.1 | 351.4 |
| float32 | random tree | 10,000 | 16 | leaky g=1 | 19.7 | 2.48 | 8.0× | 1.0e-05 | 1.0e-05 | 1.1e-05 |  | 4.34 | 430.4 |
| float32 | random tree | 10,000 | 128 | leaky g=1 | 162.8 | 10.8 | 15.0× | 9.9e-06 | 9.9e-06 | 1.4e-05 |  | 6.71 | 425.8 |
| float32 | random tree | 10,000 | 1 | lca lookup (exact d_ud, reference) | 0.29 | 0.31 | 0.9× | — | — | — | exact | 0.90 | 75.4 |
| float32 | random tree | 10,000 | 16 | lca lookup (exact d_ud, reference) | 1.41 | 0.84 | 1.7× | — | — | — | exact | 0.70 | 102.0 |
| float32 | random tree | 10,000 | 128 | lca lookup (exact d_ud, reference) | 13.4 | 1.87 | 7.2× | — | — | — | exact | 4.76 | 97.4 |
| float32 | random tree | 100,000 | 1 | grounded | 1,186.3 | 140.5 | 8.4×† | 7.0e-04 | 7.0e-04 | 8.4e-06 | hops ±2.2e-04 | 54.4 | 339.5 |
| float32 | random tree | 100,000 | 16 | grounded | 41,170.6 | 2,032.2 | 20.3×† | 3.4e-03 | 2.8e-03 | 2.3e-05 | hops ±4.5e-04 | 9.00 | 464.8 |
| float32 | random tree | 100,000 | 128 | grounded | — | 13,826.5 | — | — | 2.8e-03 | 2.8e-05 | hops ±3.9e-04 | 225.2 | 499.8 |
| float32 | random tree | 100,000 | 1 | leaky g=0.01 | 97.0 | 15.3 | 6.4× | 1.1e-05 | 1.1e-05 | 1.6e-05 |  | 4.99 | 0.29 |
| float32 | random tree | 100,000 | 16 | leaky g=0.01 | 1,517.1 | 126.2 | 12.0× | 1.4e-05 | 1.2e-05 | 2.5e-05 |  | 9.46 | 0.46 |
| float32 | random tree | 100,000 | 128 | leaky g=0.01 | — | 779.0 | — | — | 1.4e-05 | 3.3e-05 |  | 25.9 | 0.37 |
| float32 | random tree | 100,000 | 1 | leaky g=1 | 18.4 | 2.83 | 6.5× | 4.8e-06 | 4.8e-06 | 3.7e-06 |  | 56.6 | 345.1 |
| float32 | random tree | 100,000 | 16 | leaky g=1 | 189.8 | 15.4 | 12.3× | 9.7e-06 | 9.7e-06 | 1.1e-05 |  | 8.35 | 447.7 |
| float32 | random tree | 100,000 | 128 | leaky g=1 | — | 96.2 | — | — | 9.9e-06 | 1.6e-05 |  | 39.0 | 503.7 |
| float32 | random tree | 100,000 | 1 | lca lookup (exact d_ud, reference) | 1.98 | 0.71 | 2.8× | — | — | — | exact | 32.6 | 79.6 |
| float32 | random tree | 100,000 | 16 | lca lookup (exact d_ud, reference) | 25.7 | 3.26 | 7.9× | — | — | — | exact | 5.65 | 90.8 |
| float32 | random tree | 100,000 | 128 | lca lookup (exact d_ud, reference) | — | 14.7 | — | — | — | — | exact | 3.69 | 88.7 |
| float32 | random tree | 1,000,000 | 1 | grounded | 148,461.4 | 18,823.0 | 7.9×† | 4.9e-03 | 4.6e-03 | 2.1e-05 | hops ±1.9e-04 | 105.9 | 434.9 |
| float32 | random tree | 1,000,000 | 16 | grounded | — | 70,669.4 | — | — | 1.1e-02 | 7.3e-05 | hops ±6.4e-04 | 56.7 | 495.3 |
| float32 | random tree | 1,000,000 | 1 | leaky g=0.01 | 1,435.1 | 315.8 | 4.5× | 1.1e-05 | 1.1e-05 | 2.5e-05 |  | 41.1 | 0.33 |
| float32 | random tree | 1,000,000 | 16 | leaky g=0.01 | — | 1,178.1 | — | — | 1.3e-05 | 2.7e-05 |  | 53.5 | 0.54 |
| float32 | random tree | 1,000,000 | 1 | leaky g=1 | 228.9 | 44.5 | 5.1× | 6.0e-06 | 6.0e-06 | 4.6e-06 |  | 90.9 | 372.1 |
| float32 | random tree | 1,000,000 | 16 | leaky g=1 | — | 152.3 | — | — | 8.2e-06 | 1.1e-05 |  | 59.0 | 488.4 |
| float32 | random tree | 1,000,000 | 1 | lca lookup (exact d_ud, reference) | 6.65 | 3.34 | 2.0× | — | — | — | exact | 132.1 | 134.6 |
| float32 | random tree | 1,000,000 | 16 | lca lookup (exact d_ud, reference) | — | 30.9 | — | — | — | — | exact | 22.7 | 146.2 |
| float32 | DAG, ~5% two parents | 1,000 | 1 | grounded | 0.88 | 11.7 | 0.1× | 1.2e-05 | 1.4e-05 | 9.7e-06 | pinv ±3.2e-05 | 49.2 | 313.9 |
| float32 | DAG, ~5% two parents | 1,000 | 16 | grounded | 15.1 | 15.6 | 1.0× | 1.7e-05 | 1.6e-05 | 1.7e-05 | pinv ±4.0e-05 | 2.26 | 410.6 |
| float32 | DAG, ~5% two parents | 1,000 | 128 | grounded | 142.8 | 35.1 | 4.1× | 2.0e-05 | 1.9e-05 | 2.7e-05 | pinv ±4.7e-05 | 3.64 | 432.3 |
| float32 | DAG, ~5% two parents | 1,000 | 1 | leaky g=0.01 | 0.68 | 8.80 | 0.1× | 1.1e-05 | 1.0e-05 | 1.4e-05 |  | 2.06 | 0.26 |
| float32 | DAG, ~5% two parents | 1,000 | 16 | leaky g=0.01 | 10.4 | 12.8 | 0.8× | 1.1e-05 | 1.1e-05 | 2.0e-05 |  | 2.14 | 0.26 |
| float32 | DAG, ~5% two parents | 1,000 | 128 | leaky g=0.01 | 101.8 | 19.4 | 5.3× | 1.2e-05 | 1.2e-05 | 2.4e-05 |  | 7.37 | 0.35 |
| float32 | DAG, ~5% two parents | 1,000 | 1 | leaky g=1 | 0.24 | 1.44 | 0.2× | 5.7e-06 | 5.7e-06 | 6.2e-06 |  | 52.9 | 323.5 |
| float32 | DAG, ~5% two parents | 1,000 | 16 | leaky g=1 | 1.83 | 2.32 | 0.8× | 9.9e-06 | 9.9e-06 | 1.3e-05 |  | 7.60 | 410.8 |
| float32 | DAG, ~5% two parents | 1,000 | 128 | leaky g=1 | 16.9 | 3.31 | 5.1× | 1.0e-05 | 1.0e-05 | 2.8e-05 |  | 2.45 | 452.1 |
| float32 | DAG, ~5% two parents | 10,000 | 1 | grounded | 17.3 | 23.8 | 0.7× | 3.2e-05 | 3.1e-05 | 4.3e-06 |  | 52.8 | 333.2 |
| float32 | DAG, ~5% two parents | 10,000 | 16 | grounded | 226.6 | 44.3 | 5.1× | 3.4e-05 | 3.1e-05 | 7.8e-06 |  | 3.00 | 460.6 |
| float32 | DAG, ~5% two parents | 10,000 | 128 | grounded | 1,821.1 | 149.6 | 12.2× | 4.1e-05 | 3.3e-05 | 1.9e-05 |  | 5.04 | 438.9 |
| float32 | DAG, ~5% two parents | 10,000 | 1 | leaky g=0.01 | 9.57 | 10.3 | 0.9× | 9.5e-06 | 9.9e-06 | 7.3e-06 |  | 2.40 | 0.26 |
| float32 | DAG, ~5% two parents | 10,000 | 16 | leaky g=0.01 | 125.5 | 19.0 | 6.6× | 1.2e-05 | 1.2e-05 | 3.2e-05 |  | 2.81 | 0.30 |
| float32 | DAG, ~5% two parents | 10,000 | 128 | leaky g=0.01 | 976.7 | 74.6 | 13.1× | 1.3e-05 | 1.4e-05 | 4.0e-05 |  | 6.64 | 0.32 |
| float32 | DAG, ~5% two parents | 10,000 | 1 | leaky g=1 | 1.60 | 1.72 | 0.9× | 7.2e-06 | 7.2e-06 | 5.7e-06 |  | 50.9 | 510.0 |
| float32 | DAG, ~5% two parents | 10,000 | 16 | leaky g=1 | 19.9 | 4.00 | 5.0× | 9.9e-06 | 9.9e-06 | 1.3e-05 |  | 3.87 | 436.4 |
| float32 | DAG, ~5% two parents | 10,000 | 128 | leaky g=1 | 148.9 | 11.8 | 12.6× | 1.0e-05 | 1.0e-05 | 1.8e-05 |  | 7.35 | 427.1 |
| float32 | DAG, ~5% two parents | 100,000 | 1 | grounded | 304.2 | 33.7 | 9.0× | 3.3e-05 | 2.7e-05 | 7.7e-06 |  | 52.6 | 349.5 |
| float32 | DAG, ~5% two parents | 100,000 | 16 | grounded | 4,000.3 | 243.3 | 16.4× | 5.6e-05 | 4.5e-05 | 7.1e-06 |  | 8.62 | 446.0 |
| float32 | DAG, ~5% two parents | 100,000 | 128 | grounded | — | 1,693.0 | — | — | 4.7e-05 | 8.1e-06 |  | 46.7 | 481.8 |
| float32 | DAG, ~5% two parents | 100,000 | 1 | leaky g=0.01 | 95.1 | 24.0 | 4.0× | 9.3e-06 | 9.7e-06 | 1.4e-05 |  | 5.33 | 0.27 |
| float32 | DAG, ~5% two parents | 100,000 | 16 | leaky g=0.01 | 1,282.3 | 112.9 | 11.4× | 1.1e-05 | 1.1e-05 | 4.2e-05 |  | 8.63 | 0.31 |
| float32 | DAG, ~5% two parents | 100,000 | 128 | leaky g=0.01 | — | 686.6 | — | — | 1.3e-05 | 5.6e-05 |  | 25.4 | 0.42 |
| float32 | DAG, ~5% two parents | 100,000 | 1 | leaky g=1 | 15.8 | 2.53 | 6.3× | 5.5e-06 | 5.5e-06 | 5.3e-06 |  | 57.0 | 365.6 |
| float32 | DAG, ~5% two parents | 100,000 | 16 | leaky g=1 | 198.4 | 15.7 | 12.7× | 8.7e-06 | 8.7e-06 | 1.6e-05 |  | 10.1 | 436.6 |
| float32 | DAG, ~5% two parents | 100,000 | 128 | leaky g=1 | — | 113.8 | — | — | 9.9e-06 | 1.6e-05 |  | 27.3 | 557.2 |
| float32 | DAG, 1–3 parents | 1,000 | 1 | grounded | 0.43 | 4.30 | 0.1× | 6.3e-06 | 6.3e-06 | 2.3e-06 | pinv ±2.0e-06 | 56.2 | 328.0 |
| float32 | DAG, 1–3 parents | 1,000 | 16 | grounded | 4.31 | 6.00 | 0.7× | 1.0e-05 | 1.0e-05 | 3.8e-06 | pinv ±3.8e-06 | 2.19 | 549.3 |
| float32 | DAG, 1–3 parents | 1,000 | 128 | grounded | 39.8 | 8.99 | 4.4× | 1.0e-05 | 1.0e-05 | 4.3e-06 | pinv ±4.8e-06 | 3.70 | 458.4 |
| float32 | DAG, 1–3 parents | 1,000 | 1 | leaky g=0.01 | 0.36 | 3.67 | 0.1× | 7.4e-06 | 7.4e-06 | 9.6e-06 |  | 2.50 | 0.29 |
| float32 | DAG, 1–3 parents | 1,000 | 16 | leaky g=0.01 | 8.33 | 4.81 | 1.7× | 1.0e-05 | 9.9e-06 | 9.9e-06 |  | 6.88 | 0.40 |
| float32 | DAG, 1–3 parents | 1,000 | 128 | leaky g=0.01 | 42.5 | 8.71 | 4.9× | 1.0e-05 | 1.0e-05 | 1.1e-05 |  | 3.22 | 0.35 |
| float32 | DAG, 1–3 parents | 1,000 | 1 | leaky g=1 | 0.21 | 1.93 | 0.1× | 9.2e-06 | 9.2e-06 | 9.7e-06 |  | 71.6 | 340.4 |
| float32 | DAG, 1–3 parents | 1,000 | 16 | leaky g=1 | 2.07 | 2.47 | 0.8× | 1.0e-05 | 1.0e-05 | 1.4e-05 |  | 4.10 | 450.5 |
| float32 | DAG, 1–3 parents | 1,000 | 128 | leaky g=1 | 18.5 | 3.71 | 5.0× | 1.0e-05 | 1.0e-05 | 1.6e-05 |  | 4.18 | 441.2 |
| float32 | DAG, 1–3 parents | 10,000 | 1 | grounded | 5.18 | 15.5 | 0.3× | 9.4e-06 | 9.4e-06 | 2.9e-06 |  | 52.0 | 334.9 |
| float32 | DAG, 1–3 parents | 10,000 | 16 | grounded | 55.6 | 10.9 | 5.1× | 9.9e-06 | 1.0e-05 | 2.7e-06 |  | 3.84 | 465.6 |
| float32 | DAG, 1–3 parents | 10,000 | 128 | grounded | 462.3 | 65.5 | 7.1× | 1.0e-05 | 1.0e-05 | 3.1e-06 |  | 6.20 | 479.4 |
| float32 | DAG, 1–3 parents | 10,000 | 1 | leaky g=0.01 | 4.47 | 13.6 | 0.3× | 6.5e-06 | 6.5e-06 | 8.6e-06 |  | 2.97 | 0.30 |
| float32 | DAG, 1–3 parents | 10,000 | 16 | leaky g=0.01 | 47.0 | 9.84 | 4.8× | 9.8e-06 | 9.8e-06 | 1.5e-05 |  | 4.11 | 0.30 |
| float32 | DAG, 1–3 parents | 10,000 | 128 | leaky g=0.01 | 404.7 | 56.4 | 7.2× | 1.0e-05 | 1.0e-05 | 1.5e-05 |  | 5.93 | 0.45 |
| float32 | DAG, 1–3 parents | 10,000 | 1 | leaky g=1 | 2.25 | 2.37 | 1.0× | 4.9e-06 | 4.9e-06 | 3.7e-06 |  | 52.8 | 352.4 |
| float32 | DAG, 1–3 parents | 10,000 | 16 | leaky g=1 | 22.2 | 5.08 | 4.4× | 1.0e-05 | 1.0e-05 | 1.7e-05 |  | 9.30 | 470.6 |
| float32 | DAG, 1–3 parents | 10,000 | 128 | leaky g=1 | 181.9 | 22.3 | 8.2× | 1.0e-05 | 1.0e-05 | 1.8e-05 |  | 7.17 | 496.6 |
| float32 | DAG, 1–3 parents | 100,000 | 1 | grounded | 60.2 | 8.18 | 7.4× | 1.3e-05 | 1.3e-05 | 1.2e-06 |  | 126.0 | 370.5 |
| float32 | DAG, 1–3 parents | 100,000 | 16 | grounded | 699.6 | 63.7 | 11.0× | 1.3e-05 | 1.3e-05 | 2.7e-06 |  | 56.5 | 497.2 |
| float32 | DAG, 1–3 parents | 100,000 | 128 | grounded | — | 372.6 | — | — | 1.3e-05 | 3.9e-06 |  | 358.7 | 499.5 |
| float32 | DAG, 1–3 parents | 100,000 | 1 | leaky g=0.01 | 46.8 | 6.86 | 6.8× | 8.0e-06 | 8.0e-06 | 1.4e-05 |  | 7.26 | 0.28 |
| float32 | DAG, 1–3 parents | 100,000 | 16 | leaky g=0.01 | 561.1 | 63.8 | 8.8× | 9.9e-06 | 9.9e-06 | 3.8e-05 |  | 12.5 | 0.28 |
| float32 | DAG, 1–3 parents | 100,000 | 128 | leaky g=0.01 | — | 316.8 | — | — | 1.0e-05 | 3.3e-05 |  | 31.0 | 0.37 |
| float32 | DAG, 1–3 parents | 100,000 | 1 | leaky g=1 | 22.9 | 3.16 | 7.2× | 4.3e-06 | 4.3e-06 | 4.0e-06 |  | 112.5 | 368.1 |
| float32 | DAG, 1–3 parents | 100,000 | 16 | leaky g=1 | 246.4 | 33.9 | 7.3× | 9.4e-06 | 9.4e-06 | 1.9e-05 |  | 12.1 | 449.7 |
| float32 | DAG, 1–3 parents | 100,000 | 128 | leaky g=1 | — | 145.3 | — | — | 1.0e-05 | 2.0e-05 |  | 39.1 | 445.8 |
| float32 | chain | 1,000 | 1 | grounded | 5.56 | 171.7 | 0.0×† | 6.7e-04 | 6.3e-04 | 1.3e-05 | hops ±2.4e-03 | 50.2 | 359.2 |
| float32 | chain | 1,000 | 16 | grounded | 218.2 | 141.8 | 1.5×† | 2.2e-02 | 1.0e-02 | 3.7e-05 | hops ±6.6e-02 | 2.32 | 442.7 |
| float32 | chain | 1,000 | 128 | grounded | 2,095.1 | 252.4 | 8.3×† | 3.2e-02 | 3.5e-02 | 1.0e-04 | hops ±7.6e-02 | 3.29 | 439.8 |
| float32 | chain | 1,000 | 1 | leaky g=0.01 | 0.82 | 27.7 | 0.0× | 1.3e-05 | 1.4e-05 | 1.0e-05 |  | 2.25 | 0.33 |
| float32 | chain | 1,000 | 16 | leaky g=0.01 | 13.4 | 11.4 | 1.2× | 1.5e-05 | 1.7e-05 | 1.1e-05 |  | 2.14 | 0.26 |
| float32 | chain | 1,000 | 128 | leaky g=0.01 | 132.2 | 17.4 | 7.6× | 1.7e-05 | 1.8e-05 | 1.2e-05 |  | 8.82 | 0.28 |
| float32 | chain | 1,000 | 1 | leaky g=1 | 0.23 | 2.53 | 0.1× | 5.2e-06 | 5.2e-06 | 5.2e-06 |  | 49.3 | 327.2 |
| float32 | chain | 1,000 | 16 | leaky g=1 | 1.80 | 1.54 | 1.2× | 5.2e-06 | 5.2e-06 | 5.2e-06 |  | 2.26 | 418.5 |
| float32 | chain | 1,000 | 128 | leaky g=1 | 14.9 | 2.09 | 7.1× | 5.2e-06 | 5.2e-06 | 5.2e-06 |  | 8.55 | 441.5 |
| float32 | chain | 10,000 | 1 | grounded | 2,912.2 | 1,737.0 | 1.7×† | 2.1e+00 | 1.7e-01 | 1.3e-05 | hops ±3.4e-01 | 54.1 | 339.4 |
| float32 | chain | 10,000 | 16 | grounded | 48,414.8 | 3,193.1 | 15.2×† | 3.9e+00 | 9.6e-01 | 8.2e-04 | hops ±4.9e+00 | 2.67 | 454.6 |
| float32 | chain | 10,000 | 128 | grounded | — | 14,423.2 | — | — | 2.9e+00 | 1.0e-03 | hops ±7.4e+00 | 6.27 | 440.7 |
| float32 | chain | 10,000 | 1 | leaky g=0.01 | 11.7 | 15.6 | 0.8× | 1.1e-05 | 1.2e-05 | 9.7e-06 |  | 2.34 | 0.31 |
| float32 | chain | 10,000 | 16 | leaky g=0.01 | 156.0 | 18.9 | 8.2× | 1.2e-05 | 1.4e-05 | 9.7e-06 |  | 2.66 | 0.29 |
| float32 | chain | 10,000 | 128 | leaky g=0.01 | — | 91.6 | — | — | 1.6e-05 | 1.0e-05 |  | 7.56 | 0.32 |
| float32 | chain | 10,000 | 1 | leaky g=1 | 1.66 | 1.86 | 0.9× | 5.2e-06 | 5.2e-06 | 5.2e-06 |  | 50.4 | 354.8 |
| float32 | chain | 10,000 | 16 | leaky g=1 | 18.1 | 2.48 | 7.3× | 5.2e-06 | 5.2e-06 | 5.2e-06 |  | 2.71 | 444.1 |
| float32 | chain | 10,000 | 128 | leaky g=1 | — | 10.9 | — | — | 5.2e-06 | 5.2e-06 |  | 5.17 | 458.8 |
