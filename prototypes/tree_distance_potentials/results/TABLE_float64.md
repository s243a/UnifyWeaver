† Elapsed time only: at least one device stopped with a true residual more than
10× above the requested tolerance, so the two times are not for the same answer.

| dtype | Graph | N | k | Problem | CPU solve ms | GPU solve ms | GPU speedup | CPU residual | GPU residual | GPU col. error | GPU check | GPU upload ms | GPU compile ms |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|
| float64 | random tree | 100,000 | 1 | grounded | 1,272.3 | 188.5 | 6.7× | 1.0e-05 | 9.3e-06 | 8.2e-06 | hops ±2.2e-04 | 64.2 | 354.6 |
| float64 | random tree | 100,000 | 16 | grounded | 54,503.9 | 4,429.1 | 12.3× | 9.9e-06 | 1.0e-05 | 2.0e-05 | hops ±3.7e-04 | 6.91 | 479.9 |
| float64 | random tree | 100,000 | 1 | leaky g=0.01 | 135.1 | 20.7 | 6.5× | 8.9e-06 | 8.9e-06 | 1.6e-05 |  | 4.86 | 0.30 |
| float64 | random tree | 100,000 | 16 | leaky g=0.01 | 3,082.6 | 187.5 | 16.4× | 9.9e-06 | 9.9e-06 | 2.5e-05 |  | 6.94 | 0.33 |
| float64 | random tree | 100,000 | 1 | leaky g=1 | 20.1 | 3.24 | 6.2× | 4.8e-06 | 4.8e-06 | 3.7e-06 |  | 51.8 | 368.1 |
| float64 | random tree | 100,000 | 16 | leaky g=1 | 380.0 | 25.2 | 15.1× | 9.7e-06 | 9.7e-06 | 1.1e-05 |  | 7.20 | 465.5 |
| float64 | random tree | 100,000 | 1 | lca lookup (exact d_ud, reference) | 1.94 | 1.48 | 1.3× | — | — | — | exact | 105.1 | 91.0 |
| float64 | random tree | 100,000 | 16 | lca lookup (exact d_ud, reference) | 24.0 | 2.65 | 9.1× | — | — | — | exact | 2.72 | 96.0 |
| float64 | chain | 1,000 | 1 | grounded | 7.36 | 92.2 | 0.1× | 1.2e-12 | 1.2e-12 | 3.1e-13 | hops ±4.8e-12 | 77.1 | 453.9 |
| float64 | chain | 1,000 | 16 | grounded | 172.0 | 121.8 | 1.4× | 1.9e-11 | 4.4e-11 | 5.0e-13 | hops ±1.2e-10 | 2.43 | 516.0 |
| float64 | chain | 1,000 | 1 | leaky g=0.01 | 0.97 | 10.9 | 0.1× | 9.8e-06 | 9.8e-06 | 1.0e-05 |  | 2.25 | 0.31 |
| float64 | chain | 1,000 | 16 | leaky g=0.01 | 21.3 | 14.3 | 1.5× | 1.0e-05 | 1.0e-05 | 1.1e-05 |  | 2.37 | 0.26 |
| float64 | chain | 1,000 | 1 | leaky g=1 | 0.19 | 1.66 | 0.1× | 5.2e-06 | 5.2e-06 | 5.2e-06 |  | 51.9 | 379.6 |
| float64 | chain | 1,000 | 16 | leaky g=1 | 2.63 | 1.96 | 1.3× | 5.2e-06 | 5.2e-06 | 5.2e-06 |  | 2.17 | 456.5 |
| float64 | chain | 10,000 | 1 | grounded | 1,247.3 | 1,157.3 | 1.1× | 3.8e-10 | 3.5e-10 | 4.8e-12 | hops ±2.3e-09 | 47.7 | 301.4 |
| float64 | chain | 10,000 | 16 | grounded | 16,187.2 | 2,620.2 | 6.2× | 6.1e-09 | 2.1e-08 | 5.5e-12 | hops ±1.1e-08 | 4.19 | 504.5 |
| float64 | chain | 10,000 | 1 | leaky g=0.01 | 15.1 | 13.9 | 1.1× | 9.7e-06 | 9.7e-06 | 9.7e-06 |  | 2.42 | 0.28 |
| float64 | chain | 10,000 | 16 | leaky g=0.01 | 197.3 | 31.8 | 6.2× | 1.0e-05 | 1.0e-05 | 9.7e-06 |  | 4.82 | 0.51 |
| float64 | chain | 10,000 | 1 | leaky g=1 | 2.01 | 1.85 | 1.1× | 5.2e-06 | 5.2e-06 | 5.2e-06 |  | 49.3 | 287.0 |
| float64 | chain | 10,000 | 16 | leaky g=1 | 23.9 | 4.27 | 5.6× | 5.2e-06 | 5.2e-06 | 5.2e-06 |  | 2.77 | 490.6 |
