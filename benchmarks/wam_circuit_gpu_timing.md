# Circuit IR on a GPU: where the time goes

Measured 2026-12-16 on a GTX 1660 SUPER (WSL2) and an i7-10700KF, at main
3c1036a2c, JAX 0.6.2. One machine; treat as order of magnitude. Raw
numbers: `wam_circuit_gpu_timing/results.json`.

**Reading.** The JAX backend's GPU step is launch and synchronization
overhead, not compute. The cause is its design: a scan that interprets one
operation at a time. One fused kernel per step removes it.

## The JAX backend as it is

| Case | Ops | CPU run | GPU run | GPU per op | Compile, CPU / GPU | GPU peak |
|---|---:|---:|---:|---:|---:|---:|
| nested_calls_serial_1 | 3,880 | 6.8 ms | 4.5 s | 1.17 ms | 0.46 / 0.94 s | 4 MiB |
| straight_writes_serial_1 | 6,504 | 13.5 ms | 7.5 s | 1.15 ms | 0.36 / 1.02 s | 6 MiB |
| compound_pdl_serial_1 | 10,441 | 25.5 ms | 12.3 s | 1.18 ms | 0.36 / 1.15 s | 10 MiB |
| nested_calls_serial_2 | 7,760 | 16.5 ms | 9.3 s | 1.20 ms | 0.37 / 1.91 s | 6 MiB |
| straight_writes_serial_2 | 13,008 | 36.1 ms | 14.7 s | 1.13 ms | 0.42 / 0.99 s | 13 MiB |
| compound_pdl_serial_2 | 20,882 | 78.9 ms | 24.4 s | 1.17 ms | 0.43 / 1.11 s | 22 MiB |
| nested_calls_serial_4 | 15,520 | 48.3 ms | 18.0 s | 1.16 ms | 0.40 / 1.01 s | 13 MiB |
| straight_writes_serial_4 | 26,016 | 116.8 ms | 28.7 s | 1.10 ms | 0.45 / 1.09 s | 24 MiB |
| compound_pdl_serial_4 | 41,764 | 321.6 ms | 48.4 s | 1.16 ms | 0.52 / 1.46 s | 44 MiB |
| nested_calls_serial_8 | 31,040 | 167.9 ms | 36.7 s | 1.18 ms | 0.49 / 1.18 s | 25 MiB |
| straight_writes_serial_8 | 52,032 | 533.0 ms | 58.8 s | 1.13 ms | 0.58 / 2.09 s | 47 MiB |
| compound_pdl_serial_8 | 83,528 | 1477.2 ms | 95.3 s | 1.14 ms | 0.75 / 2.23 s | 89 MiB |

Every run matched the expected state. For the first 400 operations of
nested_calls_serial_1 a trace shows 23,589 kernels, 35,597 copies and 6,994
CPU-GPU synchronizations in 620 ms; kernels were busy for 32 ms. A loop
iteration that launches one kernel costs 6 us; one that picks a branch costs
83 us, because the CPU reads the choice back. Each boolean op runs a
64-iteration loop of such choices.

## One step, four ways (nested_calls, 3,880 ops)

| Machine states per call | Backend as is, GPU | Straight-line JAX, GPU | One fused CUDA kernel | Same code in C++, 1 core / 8 threads |
|---:|---:|---:|---:|---:|
| 1 | 4,513 ms | 2.84 ms | 0.078 ms | 0.0007 ms |
| 1,024 | 5,103 ms | 2.88 ms | 0.101 ms | 0.73 / 0.53 ms |
| 16,384 | 17,938 ms | 4.95 ms | 0.40 ms | 12.5 / 3.5 ms |
| 131,072 | not run | 31.0 ms | 3.09 ms | 99 / 21 ms |

Straight-line JAX still needs about 620 to 740 fused kernels and 59 to 93 s to
compile; nvcc took 8 to 37 s across the three circuits. All outputs matched
the NumPy evaluator on up to 12 successive machine states.

The generated code is a scratch experiment (`generate_step.py`), not a
backend: exact mode, single full step, no grid checks, exactness violations
only flagged.
