# WAM Circuit Multi-Tick Capacity (1/2/4/8)

Proposal sketch: `docs/proposals/WAM_CIRCUIT_COMPOSITION_PROPOSAL.md`
section *Multi-tick capacity test sketch (existing backends)*.

## Setup

- Machine: `cursor / Linux-6.18.67+-x86_64-with-glibc2.39 / Python 3.12.3`
- Oracle: serial exact `ref_wam_step/3` reference ticks (not instructions).
- Modes: `serial_unroll` (N concatenated full step lowerings in one call);
  `guarded_bundle_k2` (Prolog A15 only; multipass k=2 window within budget).
- Bundling: **unsupported** on NumPy / JAX / Handwired JS.
- 24 transformer MLP blocks are a **reference budget only** — this report
  does **not** convert IR dependency depth into layer-equivalence.
- Tick columns:
  - `Ticks/inv` = reference ticks completed in **one** compiled invocation
  - `Invocs` / `Compiled ticks` = number of compiled invocations and their
    total reference ticks (e.g. three k=2 passes ⇒ 2 / 3 / 6)
  - `Cont` = continuation ticks still needed after the measured window
  - `Fallback` = host exact-step ticks (never counted as compiled ticks)
- Timing columns:
  - `lower_ms` = shared Prolog IR lowering time
  - `backend_compile_ms` = backend-local compile/load/setup
  - `jit_compile_ms` = JAX compile only (whole-circuit: `.lower(...).compile()`;
    per-primitive: first-call proxy); set for `jax_jit` / `jax_jit_primitives`
  - `warm_ms` = mean of 3 post-compile runs (`block_until_ready` for JAX)
- `Peak cells (static)` = sum of declared table sizes (static footprint).
- JAX labels:
  - `jax_jit` = whole-circuit `jax.jit` of pure array state→state eval
    (op list encoded + `lax.scan` interpreter; compile via `.lower().compile()`)
  - `jax_jit_primitives` = Python op-loop with per-primitive `jax.jit`
  - `jax_eager` = Python op-loop, no JIT
- Timing noise: single-host wall times; treat as order-of-magnitude.

## Results

| Workload | Budget | Mode | Backend | Depth | Ops | Peak cells (static) | lower_ms | backend_compile_ms | jit_compile_ms | warm_ms | Ticks/inv | Invocs | Compiled ticks | Cont | Fallback | Bundling |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| compound_pdl | 1 | serial_unroll | handwired_js | 765 | 10441 | 82 | 1.00 | 11.76 | — | 11.61 | 1 | 1 | 1 | 2 | 0 | unsupported |
| compound_pdl | 1 | serial_unroll | jax_eager | 765 | 10441 | 82 | 1.00 | 1788.54 | — | 1698.01 | 1 | 1 | 1 | 2 | 0 | unsupported |
| compound_pdl | 1 | serial_unroll | jax_jit | 765 | 10441 | 82 | 1.00 | 316.61 | 316.61 | 16.52 | 1 | 1 | 1 | 2 | 0 | unsupported |
| compound_pdl | 1 | serial_unroll | jax_jit_primitives | 765 | 10441 | 82 | 1.00 | 838.90 | 838.90 | 765.47 | 1 | 1 | 1 | 2 | 0 | unsupported |
| compound_pdl | 1 | serial_unroll | numpy | 765 | 10441 | 82 | 1.00 | 0.05 | — | 24.11 | 1 | 1 | 1 | 2 | 0 | unsupported |
| compound_pdl | 1 | serial_unroll | prolog | 765 | 10441 | 82 | 1.37 | 68.31 | — | 840.92 | 1 | 1 | 1 | 2 | 0 | n/a_serial |
| compound_pdl | 2 | serial_unroll | handwired_js | 1523 | 20882 | 82 | 1.94 | 19.24 | — | 18.43 | 2 | 1 | 2 | 1 | 0 | unsupported |
| compound_pdl | 2 | serial_unroll | jax_eager | 1523 | 20882 | 82 | 1.94 | 3374.10 | — | 3396.87 | 2 | 1 | 2 | 1 | 0 | unsupported |
| compound_pdl | 2 | serial_unroll | jax_jit | 1523 | 20882 | 82 | 1.94 | 318.97 | 318.97 | 59.76 | 2 | 1 | 2 | 1 | 0 | unsupported |
| compound_pdl | 2 | serial_unroll | jax_jit_primitives | 1523 | 20882 | 82 | 1.94 | 1521.95 | 1521.95 | 1581.96 | 2 | 1 | 2 | 1 | 0 | unsupported |
| compound_pdl | 2 | serial_unroll | numpy | 1523 | 20882 | 82 | 1.94 | 0.05 | — | 48.34 | 2 | 1 | 2 | 1 | 0 | unsupported |
| compound_pdl | 2 | serial_unroll | prolog | 1523 | 20882 | 82 | 2.86 | 146.76 | — | 1935.89 | 2 | 1 | 2 | 1 | 0 | n/a_serial |
| compound_pdl | 4 | serial_unroll | handwired_js | 3039 | 41764 | 82 | 4.05 | 32.68 | — | 33.21 | 3 | 1 | 3 | 0 | 0 | unsupported |
| compound_pdl | 4 | serial_unroll | jax_eager | 3039 | 41764 | 82 | 4.05 | 6711.44 | — | 6744.93 | 3 | 1 | 3 | 0 | 0 | unsupported |
| compound_pdl | 4 | serial_unroll | jax_jit | 3039 | 41764 | 82 | 4.05 | 337.72 | 337.72 | 233.57 | 3 | 1 | 3 | 0 | 0 | unsupported |
| compound_pdl | 4 | serial_unroll | jax_jit_primitives | 3039 | 41764 | 82 | 4.05 | 3056.23 | 3056.23 | 3112.66 | 3 | 1 | 3 | 0 | 0 | unsupported |
| compound_pdl | 4 | serial_unroll | numpy | 3039 | 41764 | 82 | 4.05 | 0.05 | — | 97.46 | 3 | 1 | 3 | 0 | 0 | unsupported |
| compound_pdl | 4 | serial_unroll | prolog | 3039 | 41764 | 82 | 5.60 | 314.53 | — | 5568.10 | 3 | 1 | 3 | 0 | 0 | n/a_serial |
| compound_pdl | 8 | serial_unroll | handwired_js | 6071 | 83528 | 82 | 10.51 | 60.69 | — | 58.26 | 3 | 1 | 3 | 0 | 0 | unsupported |
| compound_pdl | 8 | serial_unroll | jax_eager | 6071 | 83528 | 82 | 10.51 | 13498.51 | — | 13586.34 | 3 | 1 | 3 | 0 | 0 | unsupported |
| compound_pdl | 8 | serial_unroll | jax_jit | 6071 | 83528 | 82 | 10.51 | 313.19 | 313.19 | 921.84 | 3 | 1 | 3 | 0 | 0 | unsupported |
| compound_pdl | 8 | serial_unroll | jax_jit_primitives | 6071 | 83528 | 82 | 10.51 | 6164.98 | 6164.98 | 6331.36 | 3 | 1 | 3 | 0 | 0 | unsupported |
| compound_pdl | 8 | serial_unroll | numpy | 6071 | 83528 | 82 | 10.51 | 0.05 | — | 198.93 | 3 | 1 | 3 | 0 | 0 | unsupported |
| compound_pdl | 8 | serial_unroll | prolog | 6071 | 83528 | 82 | 12.78 | 691.11 | — | 45274.81 | 3 | 1 | 3 | 0 | 0 | n/a_serial |
| nested_calls | 1 | serial_unroll | handwired_js | 270 | 3880 | 99 | 0.43 | 5.22 | — | 5.30 | 1 | 1 | 1 | 8 | 0 | unsupported |
| nested_calls | 1 | serial_unroll | jax_eager | 270 | 3880 | 99 | 0.43 | 739.66 | — | 621.99 | 1 | 1 | 1 | 8 | 0 | unsupported |
| nested_calls | 1 | serial_unroll | jax_jit | 270 | 3880 | 99 | 0.43 | 324.74 | 324.74 | 1.27 | 1 | 1 | 1 | 8 | 0 | unsupported |
| nested_calls | 1 | serial_unroll | jax_jit_primitives | 270 | 3880 | 99 | 0.43 | 393.57 | 393.57 | 337.16 | 1 | 1 | 1 | 8 | 0 | unsupported |
| nested_calls | 1 | serial_unroll | numpy | 270 | 3880 | 99 | 0.43 | 0.05 | — | 9.16 | 1 | 1 | 1 | 8 | 0 | unsupported |
| nested_calls | 1 | serial_unroll | prolog | 270 | 3880 | 99 | 1.00 | 24.46 | — | 335.02 | 1 | 1 | 1 | 8 | 0 | n/a_serial |
| nested_calls | 2 | serial_unroll | handwired_js | 540 | 7760 | 99 | 0.81 | 9.30 | — | 9.23 | 2 | 1 | 2 | 7 | 0 | unsupported |
| nested_calls | 2 | serial_unroll | jax_eager | 540 | 7760 | 99 | 0.81 | 1241.85 | — | 1231.93 | 2 | 1 | 2 | 7 | 0 | unsupported |
| nested_calls | 2 | serial_unroll | jax_jit | 540 | 7760 | 99 | 0.81 | 322.55 | 322.55 | 7.42 | 2 | 1 | 2 | 7 | 0 | unsupported |
| nested_calls | 2 | serial_unroll | jax_jit_primitives | 540 | 7760 | 99 | 0.81 | 565.75 | 565.75 | 557.09 | 2 | 1 | 2 | 7 | 0 | unsupported |
| nested_calls | 2 | serial_unroll | numpy | 540 | 7760 | 99 | 0.81 | 0.04 | — | 18.05 | 2 | 1 | 2 | 7 | 0 | unsupported |
| nested_calls | 2 | serial_unroll | prolog | 540 | 7760 | 99 | 1.28 | 50.89 | — | 601.70 | 2 | 1 | 2 | 7 | 0 | n/a_serial |
| nested_calls | 4 | serial_unroll | handwired_js | 1080 | 15520 | 99 | 1.52 | 15.55 | — | 15.31 | 4 | 1 | 4 | 5 | 0 | unsupported |
| nested_calls | 4 | serial_unroll | jax_eager | 1080 | 15520 | 99 | 1.52 | 2465.00 | — | 2474.56 | 4 | 1 | 4 | 5 | 0 | unsupported |
| nested_calls | 4 | serial_unroll | jax_jit | 1080 | 15520 | 99 | 1.52 | 328.10 | 328.10 | 34.14 | 4 | 1 | 4 | 5 | 0 | unsupported |
| nested_calls | 4 | serial_unroll | jax_jit_primitives | 1080 | 15520 | 99 | 1.52 | 1120.92 | 1120.92 | 1106.47 | 4 | 1 | 4 | 5 | 0 | unsupported |
| nested_calls | 4 | serial_unroll | numpy | 1080 | 15520 | 99 | 1.52 | 0.04 | — | 36.06 | 4 | 1 | 4 | 5 | 0 | unsupported |
| nested_calls | 4 | serial_unroll | prolog | 1080 | 15520 | 99 | 2.02 | 108.28 | — | 1330.80 | 4 | 1 | 4 | 5 | 0 | n/a_serial |
| nested_calls | 8 | serial_unroll | handwired_js | 2160 | 31040 | 99 | 3.21 | 26.99 | — | 26.80 | 8 | 1 | 8 | 1 | 0 | unsupported |
| nested_calls | 8 | serial_unroll | jax_eager | 2160 | 31040 | 99 | 3.21 | 5018.31 | — | 5002.49 | 8 | 1 | 8 | 1 | 0 | unsupported |
| nested_calls | 8 | serial_unroll | jax_jit | 2160 | 31040 | 99 | 3.21 | 332.41 | 332.41 | 130.65 | 8 | 1 | 8 | 1 | 0 | unsupported |
| nested_calls | 8 | serial_unroll | jax_jit_primitives | 2160 | 31040 | 99 | 3.21 | 2237.74 | 2237.74 | 2308.44 | 8 | 1 | 8 | 1 | 0 | unsupported |
| nested_calls | 8 | serial_unroll | numpy | 2160 | 31040 | 99 | 3.21 | 0.05 | — | 72.90 | 8 | 1 | 8 | 1 | 0 | unsupported |
| nested_calls | 8 | serial_unroll | prolog | 2160 | 31040 | 99 | 4.45 | 223.86 | — | 3411.81 | 8 | 1 | 8 | 1 | 0 | n/a_serial |
| straight_writes | 1 | guarded_bundle_k2 | prolog | 9 | 467 | 153 | 0.21 | 3.23 | — | 2.70 | 0 | 0 | 0 | 6 | 1 | k2_multipass_only |
| straight_writes | 1 | serial_unroll | handwired_js | 382 | 6504 | 153 | 1.61 | 8.47 | — | 8.15 | 1 | 1 | 1 | 6 | 0 | unsupported |
| straight_writes | 1 | serial_unroll | jax_eager | 382 | 6504 | 153 | 1.61 | 1296.83 | — | 1035.55 | 1 | 1 | 1 | 6 | 0 | unsupported |
| straight_writes | 1 | serial_unroll | jax_jit | 382 | 6504 | 153 | 1.61 | 359.00 | 359.00 | 3.03 | 1 | 1 | 1 | 6 | 0 | unsupported |
| straight_writes | 1 | serial_unroll | jax_jit_primitives | 382 | 6504 | 153 | 1.61 | 655.09 | 655.09 | 455.80 | 1 | 1 | 1 | 6 | 0 | unsupported |
| straight_writes | 1 | serial_unroll | numpy | 382 | 6504 | 153 | 1.61 | 0.08 | — | 15.01 | 1 | 1 | 1 | 6 | 0 | unsupported |
| straight_writes | 1 | serial_unroll | prolog | 382 | 6504 | 153 | 1.14 | 50.14 | — | 217.66 | 1 | 1 | 1 | 6 | 0 | n/a_serial |
| straight_writes | 2 | guarded_bundle_k2 | prolog | 9 | 467 | 153 | 0.01 | 2.28 | — | 122.42 | 2 | 1 | 2 | 5 | 0 | k2_multipass_only |
| straight_writes | 2 | serial_unroll | handwired_js | 764 | 13008 | 153 | 0.91 | 13.82 | — | 13.62 | 2 | 1 | 2 | 5 | 0 | unsupported |
| straight_writes | 2 | serial_unroll | jax_eager | 764 | 13008 | 153 | 0.91 | 2065.19 | — | 2080.24 | 2 | 1 | 2 | 5 | 0 | unsupported |
| straight_writes | 2 | serial_unroll | jax_jit | 764 | 13008 | 153 | 0.91 | 337.62 | 337.62 | 25.04 | 2 | 1 | 2 | 5 | 0 | unsupported |
| straight_writes | 2 | serial_unroll | jax_jit_primitives | 764 | 13008 | 153 | 0.91 | 915.20 | 915.20 | 915.44 | 2 | 1 | 2 | 5 | 0 | unsupported |
| straight_writes | 2 | serial_unroll | numpy | 764 | 13008 | 153 | 0.91 | 0.06 | — | 30.15 | 2 | 1 | 2 | 5 | 0 | unsupported |
| straight_writes | 2 | serial_unroll | prolog | 764 | 13008 | 153 | 0.91 | 94.99 | — | 540.45 | 2 | 1 | 2 | 5 | 0 | n/a_serial |
| straight_writes | 4 | guarded_bundle_k2 | prolog | 9 | 467 | 153 | 0.02 | 2.28 | — | 242.29 | 2 | 2 | 4 | 3 | 0 | k2_multipass_only |
| straight_writes | 4 | serial_unroll | handwired_js | 1528 | 26016 | 153 | 1.83 | 24.58 | — | 23.40 | 4 | 1 | 4 | 3 | 0 | unsupported |
| straight_writes | 4 | serial_unroll | jax_eager | 1528 | 26016 | 153 | 1.83 | 4236.76 | — | 4318.16 | 4 | 1 | 4 | 3 | 0 | unsupported |
| straight_writes | 4 | serial_unroll | jax_jit | 1528 | 26016 | 153 | 1.83 | 350.65 | 350.65 | 94.71 | 4 | 1 | 4 | 3 | 0 | unsupported |
| straight_writes | 4 | serial_unroll | jax_jit_primitives | 1528 | 26016 | 153 | 1.83 | 2041.52 | 2041.52 | 1874.27 | 4 | 1 | 4 | 3 | 0 | unsupported |
| straight_writes | 4 | serial_unroll | numpy | 1528 | 26016 | 153 | 1.83 | 0.05 | — | 60.28 | 4 | 1 | 4 | 3 | 0 | unsupported |
| straight_writes | 4 | serial_unroll | prolog | 1528 | 26016 | 153 | 1.87 | 200.59 | — | 3208.69 | 4 | 1 | 4 | 3 | 0 | n/a_serial |
| straight_writes | 8 | guarded_bundle_k2 | prolog | 9 | 467 | 153 | 0.02 | 2.24 | — | 361.83 | 2 | 3 | 6 | 0 | 1 | k2_multipass_only |
| straight_writes | 8 | serial_unroll | handwired_js | 3056 | 52032 | 153 | 4.62 | 41.64 | — | 47.39 | 7 | 1 | 7 | 0 | 0 | unsupported |
| straight_writes | 8 | serial_unroll | jax_eager | 3056 | 52032 | 153 | 4.62 | 8601.27 | — | 8674.23 | 7 | 1 | 7 | 0 | 0 | unsupported |
| straight_writes | 8 | serial_unroll | jax_jit | 3056 | 52032 | 153 | 4.62 | 348.84 | 348.84 | 368.11 | 7 | 1 | 7 | 0 | 0 | unsupported |
| straight_writes | 8 | serial_unroll | jax_jit_primitives | 3056 | 52032 | 153 | 4.62 | 3804.91 | 3804.91 | 3892.77 | 7 | 1 | 7 | 0 | 0 | unsupported |
| straight_writes | 8 | serial_unroll | numpy | 3056 | 52032 | 153 | 4.62 | 0.06 | — | 121.86 | 7 | 1 | 7 | 0 | 0 | unsupported |
| straight_writes | 8 | serial_unroll | prolog | 3056 | 52032 | 153 | 4.74 | 421.06 | — | 12979.97 | 7 | 1 | 7 | 0 | 0 | n/a_serial |

## Caveats

- `lower_ms` is shared Prolog lowering; backends reuse the exported op list.
- `guarded_bundle_k2` at budgets 4/8 is multipass over a compiled k=2 window,
  not a single compiled 4/8-tick parallel bundle. Report ticks/inv = 2 with
  Invocs = N, not N×2 as one forward pass.
- Full `cir_lower_step` mux dominates op count/depth; specialization is a
  separate A15 Slice 1 result (`benchmarks/wam_circuit_bundle_k2_slice1.md`).
- Peak cells (static) is declared table footprint, not measured live occupancy.

## Re-run

```bash
python3 scripts/benchmark_wam_circuit_capacity.py
swipl -q -g run_tests -t halt tests/test_wam_circuit_capacity.pl
python3 -m unittest tests.test_wam_circuit_capacity_backends -v
```
