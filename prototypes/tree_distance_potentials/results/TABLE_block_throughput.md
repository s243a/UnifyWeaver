### GPU

| Graph | Method | k | Block | ms per call (back to back) | pairs/s |
|---|---|---:|---|---:|---:|
| tree | potentials | 64 | 1000x1000 | 0.128 | 7.82e+09 |
| tree | potentials | 64 | 4096x4096 | 2.169 | 7.73e+09 |
| tree | potentials | 256 | 1000x1000 | 0.238 | 4.21e+09 |
| tree | potentials | 256 | 4096x4096 | 2.670 | 6.28e+09 |
| tree | lca table (exact) | — | 1000x1000 | 1.097 | 9.11e+08 |
| tree | lca table (exact) | — | 4096x4096 | 13.131 | 1.28e+09 |
| dag10 | potentials | 64 | 1000x1000 | 0.124 | 8.08e+09 |
| dag10 | potentials | 64 | 4096x4096 | 1.206 | 1.39e+10 |
| dag10 | potentials | 256 | 1000x1000 | 0.212 | 4.72e+09 |
| dag10 | potentials | 256 | 4096x4096 | 2.696 | 6.22e+09 |
| dag13 | potentials | 64 | 1000x1000 | 0.112 | 8.92e+09 |
| dag13 | potentials | 64 | 4096x4096 | 1.193 | 1.41e+10 |
| dag13 | potentials | 256 | 1000x1000 | 0.236 | 4.24e+09 |
| dag13 | potentials | 256 | 4096x4096 | 3.127 | 5.37e+09 |

### CPU

| Graph | Method | k | Block | ms per call (back to back) | pairs/s |
|---|---|---:|---|---:|---:|
| tree | potentials | 64 | 1000x1000 | 0.989 | 1.01e+09 |
| tree | potentials | 64 | 4096x4096 | 13.282 | 1.26e+09 |
| tree | potentials | 256 | 1000x1000 | 1.382 | 7.24e+08 |
| tree | potentials | 256 | 4096x4096 | 24.225 | 6.93e+08 |
| tree | lca table (exact) | — | 1000x1000 | 10.752 | 9.3e+07 |
| tree | lca table (exact) | — | 4096x4096 | 267.056 | 6.28e+07 |
| dag10 | potentials | 64 | 1000x1000 | 0.767 | 1.3e+09 |
| dag10 | potentials | 64 | 4096x4096 | 10.410 | 1.61e+09 |
| dag10 | potentials | 256 | 1000x1000 | 1.323 | 7.56e+08 |
| dag10 | potentials | 256 | 4096x4096 | 22.031 | 7.62e+08 |
| dag13 | potentials | 64 | 1000x1000 | 0.762 | 1.31e+09 |
| dag13 | potentials | 64 | 4096x4096 | 10.891 | 1.54e+09 |
| dag13 | potentials | 256 | 1000x1000 | 1.300 | 7.69e+08 |
| dag13 | potentials | 256 | 4096x4096 | 21.562 | 7.78e+08 |
