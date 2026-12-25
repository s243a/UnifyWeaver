Device: NVIDIA GeForce GTX 1660 SUPER, driver API 13010, sm_75

## Single instructions

| case | result | needed |
|---|---|---|
| add.ftz of a subnormal and 0 | 0.0 = 0x00000000 | 0.0: ok |
| add.ftz with a subnormal sum | 0.0 = 0x00000000 | 0.0: ok |
| mul.rn, 2^-126 * (1 - 2^-24) | 1.1754943508222875e-38 = 0x00800000 | 1.1754943508222875e-38: ok |
| mul.rn.ftz, the same | 0.0 = 0x00000000 |  |
| div.rn, 2^-126 / (1 + 2^-23) | 1.1754942106924411e-38 = 0x007fffff |  |
| ex2 of 0 | 1.0 = 0x3f800000 |  |
| ex2 of a subnormal | 1.0 = 0x3f800000 |  |
| ex2 of 1 | 2.0 = 0x40000000 |  |
| ex2 of -126 | 1.1754943508222875e-38 = 0x00800000 |  |
| ex2 of -126.5 (subnormal) | 0.0 = 0x00000000 | 0.0: ok |
| ex2 of -inf | 0.0 = 0x00000000 | 0.0: ok |
| ex2 of 128 | inf = 0x7f800000 | inf: ok |
| lg2 of 1 | 0.0 = 0x00000000 |  |
| lg2 of 2^-126 | -125.99999237060547 = 0xc2fbffff |  |
| lg2 of 2 | 1.0 = 0x3f800000 |  |
| rcp of 1 | 1.0 = 0x3f800000 |  |
| rcp of 2 | 0.5 = 0x3f000000 |  |

## Functions, every 17th operand

| function | accuracy | operands | largest error (ulp) | at | share of the limit | bits differ from the CPU | |
|---|---|---:|---:|---:|---:|---:|---|
| `exp` | full | 190,661,364 | 1 | 5.96046448e-08 | 25% | 0 | ok |
| `exp` | fast | 190,661,364 | 63 | 84.5618286 | 93% |  | ok |
| `expm1` | full | 190,661,364 | 1 | 2.47771754e-06 | 25% | 0 | ok |
| `exp2` | full | 190,964,196 | 1 | 8.34113416e-06 | 25% | 0 | ok |
| `exp2` | fast | 190,964,196 | 2 | -0.00489807222 | 50% |  | ok |
| `log` | full | 125,335,673 | 1 | 1.17551341e-38 | 25% | 0 | ok |
| `log` | fast | 125,335,673 | 1308525 | 1.0000006 | 75% |  | ok |
| `log2` | full | 125,335,673 | 2 | 0.707140386 | 50% | 0 | ok |
| `log2` | fast | 125,335,673 | 1887803 | 1.0000006 | 50% |  | ok |
| `log1p` | full | 187,510,063 | 1 | 4.42201235e-06 | 25% | 0 | ok |
| `sigmoid` | full | 250,671,347 | 2 | -1.09888852 | 17% | 0 | ok |
| `sigmoid` | fast | 250,671,347 | 59 | -66.542778 | 45% |  | ok |
| `softplus` | full | 250,671,347 | 2 | 0.310592741 | 12% | 0 | ok |
| `softplus` | fast | 250,671,347 | 59 | -66.542778 | 43% |  | ok |
| `logit` | full | 62,174,389 | 1 | 1.17554914e-38 | 12% | 0 | ok |

## Time per call

Device time for each function call, less the 6.17 ps of the multiply, add and checks around it (4,194,304 lanes, 16 calls each).

| function | full (ps) | fast (ps) | full / fast | machine instructions, full | fast |
|---|---:|---:|---:|---:|---:|
| `exp` | 1.6 | 2.4 | 0.7 | 18 | 9 |
| `expm1` | 2.7 |  |  | 21 |  |
| `exp2` | 1.2 | 3.0 | 0.4 | 16 | 8 |
| `log` | 2.6 | 0.6 | 4.2 | 22 | 6 |
| `log2` | 2.4 | 0.7 | 3.6 | 22 | 5 |
| `log1p` | 3.9 |  |  | 26 |  |
| `sigmoid` | 5.7 | 2.2 | 2.6 | 141 | 11 |
| `softplus` | 8.3 | 4.9 | 1.7 | 39 | 30 |
| `logit` | 9.1 |  |  | 157 |  |

## Circuits on PTX, one evaluation (ms of device time, by CUDA events)

Up to 64 batch elements of each are checked against the NumPy evaluator: status, validity, and values within twice the declared limit (once for each side). The shares are the largest differences as a part of that.

| circuit | layout | full | fast | share, full | share, fast | |
|---|---|---:|---:|---:|---:|---|
| gate, 100,000 candidates | lane | 0.032 | 0.032 | 0.3% | 0.6% | ok |
| context mix, 10,000 x 32 | row | 0.073 | 0.070 | 0.2% | 0.2% | ok |
| k3 exactly(2) p, 200 x 500 | row | 0.105 | 0.103 | 0.1% | 0.1% | ok |
| k3 exactly(2) p, 20,000 x 500 | row | 0.319 | 0.317 | 0.1% | 0.1% | ok |
| k3 exactly(2) p, 1 x 100,000 | row | 10.087 | 7.737 | 0.0% | 0.0% | ok |

No JAX in this Python environment, so no JAX times.

REAL_PTX_GPU_CHECK engine=cuda PASS
wall 53.82 s
