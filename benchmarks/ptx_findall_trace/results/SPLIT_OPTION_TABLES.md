powerlaw:6000, S = 175, M = 4, seed 0, v0.1-11528-gabfb23e9580ea4015502622ad45278053ce02e1b; 3 processes a kernel, 20 trials each; NVIDIA GeForce GTX 1660 SUPER, torch 2.13.0+cu130, driver 591.74. Each time is the median over the processes' medians (lowest to highest of those medians, not of the trials).

**Device ms of the launch sequence, buffers made beforehand**

| condition | count | sum | scan |
|---|---:|---:|---:|
| one:262144 | 12.233 (11.676 to 12.524) | 31.212 (30.616 to 31.579) | 26.997 (26.903 to 27.414) |
| split:16384 | 2.776 (2.773 to 2.829) | 5.311 (5.277 to 5.318) | 5.155 (5.094 to 5.170) |
| sorted | 0.215 (0.215 to 0.222) | 0.380 (0.373 to 0.382) | 0.705 (0.701 to 0.705) |
| compact:750 | 2.026 (2.016 to 2.031) | 3.689 (3.671 to 3.741) | 3.115 (3.111 to 3.129) |
| spread:750 | 12.554 (12.184 to 13.029) | 34.280 (34.098 to 34.316) | 28.435 (27.970 to 28.740) |

**Device ms of the launch sequence through the op**

| condition | count | sum | scan |
|---|---:|---:|---:|
| one:262144 | 11.779 (11.678 to 12.102) | 31.414 (31.015 to 31.745) | 27.055 (25.430 to 27.786) |
| split:16384 | 2.825 (2.820 to 2.881) | 5.372 (5.344 to 5.400) | 5.131 (5.129 to 5.386) |
| sorted | 0.223 (0.221 to 0.224) | 0.389 (0.386 to 0.390) | 0.706 (0.705 to 0.709) |
| compact:750 | 2.036 (2.024 to 2.040) | 3.684 (3.674 to 3.724) | 3.119 (3.110 to 3.129) |
| spread:750 | 12.928 (12.548 to 13.142) | 34.323 (34.308 to 34.503) | 27.887 (25.866 to 29.083) |

**Host wall ms, submit to finish**

| condition | count | sum | scan |
|---|---:|---:|---:|
| one:262144 | 12.422 (12.078 to 12.489) | 31.662 (31.450 to 31.673) | 27.393 (26.915 to 27.424) |
| split:16384 | 2.852 (2.849 to 2.859) | 5.402 (5.351 to 5.412) | 5.230 (5.180 to 5.305) |
| sorted | 0.249 (0.243 to 0.253) | 0.416 (0.415 to 0.438) | 0.741 (0.736 to 0.770) |
| compact:750 | 2.086 (2.075 to 2.089) | 3.758 (3.740 to 3.787) | 3.199 (3.189 to 3.206) |
| spread:750 | 13.172 (13.107 to 13.265) | 34.433 (34.271 to 34.464) | 27.969 (25.410 to 27.987) |

| condition | rows | launches | distinct keys | live answers mean / p99 / max | share empty | share over M |
|---|---:|---:|---:|---|---:|---:|
| one:262144 | 262,144 | 1 | 6,000 | 1.0 / 13 / 175 | 0.6637 | 0.04782 |
| split:16384 | 262,144 | 16 | 6,000 | 1.0 / 13 / 175 | 0.6637 | 0.04782 |
| sorted | 262,144 | 1 | 6,000 | 1.0 / 13 / 175 | 0.6637 | 0.04782 |
| compact:750 | 262,144 | 1 | 750 | 0.956 / 13 / 37 | 0.664 | 0.04798 |
| spread:750 | 262,144 | 1 | 750 | 0.956 / 13 / 37 | 0.664 | 0.04798 |

| kernel | IR ops | JIT level | registers | local bytes |
|---|---:|---|---:|---:|
| count | 888 | default | 50 | 0 |
| sum | 1586 | default | 235 | 0 |
| scan | 1938 | default | 190 | 0 |
